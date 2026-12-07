"""Package the Android model: PlantVillage ResNet18 INT8 fused with the PlantDoc fine-tune.

No training. The frozen source INT8 model stays byte-identical and is combined with the
existing fold_0 supervised fine-tune (same ResNet18, same 38-class head) into ONE static
ONNX graph so the app keeps a single session:

    p = 0.4 * softmax(source) + 0.6 * softmax(finetune)      output = log(max(p, 1e-12))

The app already applies a stable softmax to the model output, so softmax(output) == p and
no inference code changes are needed. The fusion weight and the low-score threshold were
chosen by 5-fold cross-validation (see docs/Android端侧模型接入.md).

Run from the repository with its torch/onnxruntime environment:
    python scripts/prepare_android_fused_model.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))
from data import build_transforms  # noqa: E402
from finetune_plantdoc import PlantDocDataset, make_stratified_folds, validate_items  # noqa: E402
from models import build_model  # noqa: E402

_spec = importlib.util.spec_from_file_location("pack", ROOT / "scripts/prepare_android_model.py")
pack = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pack)

SOURCE_DIR = ROOT / "ml/artifacts/deployment_resnet18_source_cpu_v3"
FINETUNE = ROOT / "ml/runs/resnet18_224_15ep/plantdoc_ft_weights/fold_0_final.pt"
PLANTDOC = ROOT / "ml/data/raw/plantdoc"
OUT = ROOT / "ml/artifacts/deployment_resnet18_fused_v1"
ASSETS = ROOT / "app/app/src/main/assets/models"

MODEL_ID = "resnet18-pv-plantdoc-fused-int8-v1"
MODEL_NAME = "ResNet18 融合 INT8"
ASSET_NAME = "resnet18_fused.int8.onnx"
W_SOURCE, W_FINETUNE, EPS = 0.4, 0.6, 1e-12
FOLD, N_FOLDS, SEED, PER_CLASS_CALIB = 0, 5, 42, 3


def sha256(path: Path) -> str:
    return pack.sha256(path)


def session(path: Path, threads: int = 8) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def load(path: Path, transform) -> torch.Tensor:
    with Image.open(path) as image:
        return transform(image.convert("RGB"))


def logits(sess: ort.InferenceSession, x: torch.Tensor) -> np.ndarray:
    return sess.run(None, {sess.get_inputs()[0].name: x.unsqueeze(0).numpy()})[0][0].astype(np.float64)


def softmax(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - v.max())
    return e / e.sum()


def evaluate(xs: list[torch.Tensor], ys: np.ndarray, predictors: dict) -> dict:
    result = {}
    cache = {}
    for name, fn in predictors.items():
        pred = cache[name] = np.stack([softmax(fn(x)) for x in xs])
        order = np.argsort(-pred, axis=1)
        result[name] = {"top1": float((order[:, 0] == ys).mean()),
                        "top3": float((order[:, :3] == ys[:, None]).any(1).mean()),
                        "mean_top1_confidence": float(pred.max(1).mean())}
    for new, base in (("finetune_int8", "finetune_fp32"), ("fused_int8", "fused_reference")):
        if new in cache and base in cache:
            result[new]["top1_agreement_vs_" + base] = float((cache[new].argmax(1) == cache[base].argmax(1)).mean())
            result[new]["mean_abs_prob_diff_vs_" + base] = float(np.abs(cache[new] - cache[base]).mean())
    return result


def prefix_subgraph(model: onnx.ModelProto, prefix: str) -> tuple[list, list, str]:
    """Rename every internal name with a prefix; the single graph input keeps its name."""
    graph = model.graph
    assert len(graph.input) == 1, "each component must have exactly one input"
    internal = {o.name for o in graph.output} | {t.name for t in graph.initializer}
    for node in graph.node:
        internal.update(x for x in node.input if x and x != graph.input[0].name)
        internal.update(x for x in node.output if x)
    rename = {name: prefix + name for name in internal}
    nodes = []
    for k, node in enumerate(graph.node):
        copy = onnx.NodeProto()
        copy.CopyFrom(node)
        for i, name in enumerate(copy.input):
            copy.input[i] = rename.get(name, name)
        for i, name in enumerate(copy.output):
            copy.output[i] = rename.get(name, name)
        copy.name = f"{prefix}node_{k}"
        nodes.append(copy)
    initializers = []
    for tensor in graph.initializer:
        copy = onnx.TensorProto()
        copy.CopyFrom(tensor)
        copy.name = rename[tensor.name]
        initializers.append(copy)
    assert len(graph.output) == 1
    return nodes, initializers, rename[graph.output[0].name]


def fuse(source: onnx.ModelProto, finetune: onnx.ModelProto, classes: int) -> onnx.ModelProto:
    assert [(o.domain, o.version) for o in source.opset_import] == [(o.domain, o.version) for o in finetune.opset_import]
    src_nodes, src_init, src_out = prefix_subgraph(source, "source/")
    ft_nodes, ft_init, ft_out = prefix_subgraph(finetune, "finetune/")
    scalar = lambda name, value: onnx.numpy_helper.from_array(np.array([value], dtype=np.float32), name)  # noqa: E731
    tail = [
        onnx.helper.make_node("Softmax", [src_out], ["source/probs"], name="fusion/softmax_source", axis=1),
        onnx.helper.make_node("Softmax", [ft_out], ["finetune/probs"], name="fusion/softmax_finetune", axis=1),
        onnx.helper.make_node("Mul", ["source/probs", "fusion/weight_source"], ["source/weighted"], name="fusion/weight_source_mul"),
        onnx.helper.make_node("Mul", ["finetune/probs", "fusion/weight_finetune"], ["finetune/weighted"], name="fusion/weight_finetune_mul"),
        onnx.helper.make_node("Add", ["source/weighted", "finetune/weighted"], ["fusion/probs"], name="fusion/weighted_sum"),
        onnx.helper.make_node("Max", ["fusion/probs", "fusion/eps"], ["fusion/probs_clipped"], name="fusion/clip"),
        onnx.helper.make_node("Log", ["fusion/probs_clipped"], ["logits"], name="fusion/log"),
    ]
    graph = onnx.helper.make_graph(
        src_nodes + ft_nodes + tail, "resnet18_pv_plantdoc_fused",
        [source.graph.input[0]], [onnx.helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, classes])],
        src_init + ft_init + [scalar("fusion/weight_source", W_SOURCE), scalar("fusion/weight_finetune", W_FINETUNE),
                              scalar("fusion/eps", EPS)])
    fused = onnx.helper.make_model(graph, opset_imports=list(source.opset_import), producer_name="prepare_android_fused_model.py")
    fused.ir_version = source.ir_version
    fused.doc_string = (f"log(max({W_SOURCE}*softmax(PlantVillage ResNet18 INT8) + {W_FINETUNE}*softmax(PlantDoc fold_0 "
                        "fine-tune INT8), 1e-12)); softmax(output) is the fused probability.")
    onnx.checker.check_model(fused)
    return fused


def main() -> None:
    started = time.time()
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite artifact directory: {OUT}")
    source_path = SOURCE_DIR / "model.int8.onnx"
    if sha256(source_path) != pack.EXPECTED_SHA:
        raise ValueError("Frozen source model SHA-256 mismatch")
    source_report = json.loads((SOURCE_DIR / "deployment_report.json").read_text(encoding="utf-8"))
    classes = json.loads((ROOT / "server/models/classes.json").read_text(encoding="utf-8"))
    folders = [row["folder"] for row in classes]
    checkpoint = torch.load(FINETUNE, map_location="cpu", weights_only=True)
    training = checkpoint["training"]
    assert list(checkpoint["classes"]) == folders, "fine-tune class order differs from the packaged labels"
    assert training["protocol"] == "plantdoc_supervised_domain_adaptation_v1" and training["fold"] == FOLD
    assert training["config"]["head_classes"] == len(folders) and training["config"]["seed"] == SEED
    assert training["source_checkpoint_sha256"] == source_report["checkpoint"]["sha256"], "fine-tune did not start from the frozen source"
    OUT.mkdir(parents=True)
    transform = build_transforms(224, train=False)

    # ---- 1. export the fine-tune exactly like the frozen source export -------------------------------
    torch.set_num_threads(8)
    model, _ = build_model("resnet18", len(folders), pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    fp32 = OUT / "finetune.fp32.onnx"
    with torch.inference_mode():
        torch.onnx.export(model, torch.zeros(1, 3, 224, 224), str(fp32), input_names=["input"], output_names=["logits"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
    print(f"[1] exported {fp32.name}", flush=True)

    # ---- 2. static QDQ INT8 with a mixed calibration set --------------------------------------------
    # PlantVillage calibration images (the frozen source set) + PlantDoc images OUTSIDE fold_0's
    # validation split, so fold_0's held-out photos stay untouched by quantization.
    pv_root = Path(source_report["data_roots"]["calibration"])
    pv_rows = json.loads((SOURCE_DIR / "calibration_manifest.json").read_text(encoding="utf-8"))["items"]
    pv_paths = [pv_root / row["relative_path"] for row in pv_rows]
    catalog = PlantDocDataset(PLANTDOC, "all", folders, transform)
    items, bad = validate_items(catalog.items)
    fold_of = make_stratified_folds(items, N_FOLDS, SEED)
    val_items = [it for it, f in zip(items, fold_of) if f == FOLD]
    assert len(val_items) == training["n_val"], "fold split no longer reproduces the checkpoint's validation size"
    per_class: dict[str, list] = {}
    for it, f in zip(items, fold_of):
        if f != FOLD:
            per_class.setdefault(it[2], []).append(it[0])
    plantdoc_paths = list(dict.fromkeys(
        sorted(paths)[i] for paths in per_class.values()
        for i in np.linspace(0, len(paths) - 1, PER_CLASS_CALIB).round().astype(int)))
    calibration_paths = pv_paths + plantdoc_paths
    assert not {str(Path(it[0]).resolve()) for it in val_items} & {str(Path(p).resolve()) for p in calibration_paths}, \
        "a fold_0 validation photo leaked into the quantization calibration set"
    calibration = [load(p, transform) for p in calibration_paths]
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    prepared = OUT / "finetune.preprocessed.onnx"
    quant_pre_process(fp32, prepared, skip_symbolic_shape=True)
    prepared_model = onnx.load(str(prepared))  # ModelProto: avoids ORT appending to a non-ASCII path

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rows, self.consumed = iter(calibration), 0

        def get_next(self):
            row = next(self.rows, None)
            if row is None:
                return None
            self.consumed += 1
            return {"input": np.ascontiguousarray(row.unsqueeze(0).numpy())}

    reader = Reader()
    ft_int8 = OUT / "finetune.int8.onnx"
    quantize_static(prepared_model, str(ft_int8), reader, quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv", "Gemm", "MatMul"],
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, calibration_providers=["CPUExecutionProvider"],
                    extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
    if reader.consumed != len(calibration):
        raise ValueError("quantizer did not consume exactly the frozen calibration set")
    print(f"[2] quantized with {reader.consumed} calibration images", flush=True)

    # ---- 3. one fused graph --------------------------------------------------------------------------
    fused = fuse(onnx.load(str(source_path)), onnx.load(str(ft_int8)), len(folders))
    fused_path = OUT / "model.int8.onnx"
    onnx.save(fused, str(fused_path))
    src_sess, fp32_sess, int8_sess, fused_sess = (session(source_path, 2), session(fp32, 2), session(ft_int8, 2), session(fused_path, 2))

    def reference(x: torch.Tensor) -> np.ndarray:
        p = W_SOURCE * softmax(logits(src_sess, x)) + W_FINETUNE * softmax(logits(fp32_sess, x))
        return np.log(np.maximum(p, EPS))

    predictors = {"source_int8": lambda x: logits(src_sess, x), "finetune_fp32": lambda x: logits(fp32_sess, x),
                  "finetune_int8": lambda x: logits(int8_sess, x), "fused_reference": reference,
                  "fused_int8": lambda x: logits(fused_sess, x)}
    atlas = sorted((ROOT / "app/app/src/main/res/drawable-nodpi").glob("atlas_*.jpg"))
    sets = {
        "atlas_clean_38": ([load(p, transform) for p in atlas], np.array([int(p.stem.split("_")[1]) - 1 for p in atlas])),
        "plantvillage_test_76": ([load(Path(source_report["data_roots"]["evaluation"]) / row["relative_path"], transform)
                                  for row in json.loads((SOURCE_DIR / "evaluation_manifest.json").read_text(encoding="utf-8"))["items"]],
                                 np.array([row["true_index"] for row in json.loads(
                                     (SOURCE_DIR / "evaluation_manifest.json").read_text(encoding="utf-8"))["items"]])),
        "plantdoc_fold0_heldout_589": ([load(Path(it[0]), transform) for it in val_items], np.array([it[1] for it in val_items])),
    }
    results = {name: evaluate(xs, ys, predictors) for name, (xs, ys) in sets.items()}
    for name, res in results.items():
        print(f"[3] {name}: " + "  ".join(f"{k}={v['top1']:.4f}" for k, v in res.items()), flush=True)

    # ---- 4. 5-fold CV of the FP32 design (every sample scored by the fold model that never saw it) -----
    src_probs = np.stack([softmax(logits(src_sess, x)) for x in (load(Path(it[0]), transform) for it in items)])
    cv = {w: [] for w in (0.5, 0.6, 0.7, 1.0)}
    for k in range(N_FOLDS):
        ck = torch.load(ROOT / f"ml/runs/resnet18_224_15ep/plantdoc_ft_weights/fold_{k}_final.pt", map_location="cpu", weights_only=True)
        m, _ = build_model("resnet18", len(folders), pretrained=False)
        m.load_state_dict(ck["model"], strict=True)
        m.eval()
        idx = [i for i, f in enumerate(fold_of) if f == k]
        with torch.inference_mode():
            ftp = np.concatenate([m(torch.stack([load(Path(items[i][0]), transform) for i in idx[j:j + 64]])).softmax(1).numpy()
                                  for j in range(0, len(idx), 64)])
        y = np.array([items[i][1] for i in idx])
        for w in cv:
            predicted = ((1 - w) * src_probs[idx] + w * ftp).argmax(1)
            cv[w].append(float((predicted == y).mean()))
    cv_mean = {str(w): float(np.mean(v)) for w, v in cv.items()}
    print(f"[4] 5-fold CV top1 by fusion weight: {cv_mean}", flush=True)

    latency = {}
    probe = load(atlas[0], transform).unsqueeze(0).numpy()
    for name, sess in (("source_int8", src_sess), ("fused_int8", fused_sess)):
        for _ in range(5):
            sess.run(None, {sess.get_inputs()[0].name: probe})
        ticks = []
        for _ in range(30):
            t0 = time.perf_counter()
            sess.run(None, {sess.get_inputs()[0].name: probe})
            ticks.append(time.perf_counter() - t0)
        latency[name] = {"median_ms": float(np.median(ticks) * 1000), "p90_ms": float(np.percentile(ticks, 90) * 1000)}

    report = {
        "schema_version": 1, "status": "completed",
        "model": {"id": MODEL_ID, "name": MODEL_NAME, "asset": ASSET_NAME, "path": str(fused_path),
                  "bytes": fused_path.stat().st_size, "sha256": sha256(fused_path), "ir_version": fused.ir_version,
                  "opset_import": [{"domain": o.domain, "version": o.version} for o in fused.opset_import],
                  "input": {"name": "input", "shape": [1, 3, 224, 224], "type": "float32"},
                  "output": {"name": "logits", "shape": [1, len(folders)], "type": "float32",
                             "meaning": "log of the fused probability; softmax(output) is the fused probability"},
                  "preprocess": pack.PREPROCESS},
        "fusion": {"formula": f"log(max({W_SOURCE}*softmax(source) + {W_FINETUNE}*softmax(finetune), {EPS}))",
                   "weight_source": W_SOURCE, "weight_finetune": W_FINETUNE, "clip": EPS,
                   "low_score_threshold": 0.40,
                   "design_5fold_cv_top1_by_weight_finetune": cv_mean,
                   "design_note": "Weights compared on 2920 PlantDoc images, each scored by the fold model that never trained on it; "
                                  "0.6 kept all 38 atlas photos correct while recovering most of the field accuracy. The threshold 0.40 "
                                  "separates field photos into ~82% correct above and ~44% correct below (CV, FP32 design)."},
        "components": {
            "source": {"path": str(source_path), "sha256": pack.EXPECTED_SHA, "report": "ml/artifacts/deployment_resnet18_source_cpu_v3/deployment_report.json",
                       "checkpoint_sha256": source_report["checkpoint"]["sha256"], "training": "PlantVillage only"},
            "finetune": {"checkpoint": str(FINETUNE), "checkpoint_sha256": sha256(FINETUNE), "training": training,
                         "fp32_onnx_sha256": sha256(fp32), "int8_onnx_sha256": sha256(ft_int8),
                         "quantization": {"strategy": "static_qdq", "op_types": ["Conv", "Gemm", "MatMul"], "activation_type": "QUInt8",
                                          "weight_type": "QInt8", "per_channel": True, "calibration_method": "MinMax",
                                          "calibration_samples_consumed": reader.consumed,
                                          "plantvillage_calibration": "ml/artifacts/deployment_resnet18_source_cpu_v3/calibration_manifest.json",
                                          "plantdoc_calibration": f"{PER_CLASS_CALIB} per class from folds != {FOLD} (fold_0 validation excluded)",
                                          "calibration_files_sha256": hashlib.sha256("\n".join(
                                              f"{sha256(Path(p))}  {Path(p).relative_to(ROOT).as_posix()}" for p in calibration_paths).encode()).hexdigest()}},
        },
        "evaluation": {"note": "Real images through the exact packaged INT8 graph on desktop CPU; not Android results.",
                       "sets": results, "latency_desktop_2_threads_batch1": latency},
        "limits": [
            "The fine-tune used PlantDoc labels (supervised domain adaptation); this is not zero-shot generalization and it was not evaluated on PlantWild or the user's own photos.",
            "plantdoc_fold0_heldout_589 is the only field set here that the fold_0 fine-tune and its calibration never saw; plantdoc_fold0_heldout accuracy does not include calibration overlap by construction.",
            "Accuracy on clean PlantVillage-style photos drops slightly (76-image check) because the fine-tune was pulled toward field imagery.",
            "Android CPU compatibility, memory and latency require device validation; no NNAPI/GPU claim."],
    }
    (OUT / "deployment_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # ---- 5. package -----------------------------------------------------------------------------------
    target = ASSETS / ASSET_NAME
    shutil.copyfile(fused_path, target)
    old = ASSETS / "resnet18.int8.onnx"
    if old.exists():
        old.unlink()
    translated = [(en, crop, disease) for en, crop, diseases in pack.CROPS for disease in diseases]
    lines = ["# Exact model index order; UTF-8. Generated by scripts/prepare_android_fused_model.py",
             f"model.id={MODEL_ID}", f"model.sha256={report['model']['sha256']}", f"preprocess={pack.PREPROCESS}", "classes.count=38"]
    for i, (row, (english, crop, disease)) in enumerate(zip(classes, translated)):
        assert row["index"] == i and row["folder"].startswith(f"{i:02d}_{english}_"), (i, row)
        lines.extend([f"class.{i}.folder={row['folder']}", f"class.{i}.crop={crop}", f"class.{i}.disease={disease}"])
    (ASSETS / "classes.properties").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    shutil.copyfile(ROOT / "server/models/classes.json", ASSETS / "classes.json")
    metadata = {
        "model_id": MODEL_ID, "name": MODEL_NAME, "asset": ASSET_NAME, "sha256": report["model"]["sha256"],
        "bytes": target.stat().st_size, "classes_sha256": sha256(ASSETS / "classes.properties"),
        "source_classes_sha256": sha256(ROOT / "server/models/classes.json"), "preprocess": pack.PREPROCESS,
        "input": report["model"]["input"], "output": report["model"]["output"],
        "fusion": report["fusion"], "components": report["components"],
        "report": "ml/artifacts/deployment_resnet18_fused_v1/deployment_report.json", "limits": report["limits"],
    }
    (ASSETS / "deployment.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for junk in (fp32, prepared):
        junk.unlink()
    print(json.dumps({"asset": str(target), "bytes": target.stat().st_size, "sha256": report["model"]["sha256"],
                      "classes_sha256": metadata["classes_sha256"], "seconds": round(time.time() - started)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
