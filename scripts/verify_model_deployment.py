"""Strict real-image CPU deployment experiment; no training or random-input acceptance.

Run from the repository root, for example::

    python scripts/verify_model_deployment.py --checkpoint ml/runs/resnet18_224_15ep/best.pt \
        --data-root ml/data/processed/plantvillage --output-dir ml/artifacts/deployment_r18 \
        --eval-per-class 2 --calibration-per-class 3 --no-dynamic --threads 1

Explicit manifests use schema_version=1, ordered classes and items containing
relative_path, true_index, true_class, file_sha256, pixel_sha256, split and
optionally group. Pixel hashes follow sha256_rgb_v1 used by the dataset audit.
Target checkpoint training.manifest_file/manifest_sha256 are enforced. Metrics
on historical source splits are explicitly not evidence of a proven holdout.
All output directories must be new; failures return nonzero and write failure.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import platform
import struct
import sys
import time
import traceback
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "ml" / "src"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PREPROCESS = {
    "implementation": "ml/src/data.py:build_transforms(img_size, train=False)",
    "resize": "int(img_size * 256 / 224), shorter side, BICUBIC, torchvision default antialias",
    "crop": "CenterCrop(img_size)", "color": "PIL convert RGB, no EXIF transpose",
    "tensor": "float32 CHW / 255", "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pixel_sha256(path: Path) -> str:
    from PIL import Image
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return hashlib.sha256(b"RGB\0" + struct.pack("<II", *rgb.size) + rgb.tobytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    # Exclusive creation also protects unrelated concurrent work and prior experiments.
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def checked_classes(value: Any) -> list[str]:
    if (not isinstance(value, list) or len(value) < 2
            or not all(isinstance(c, str) and c.strip() for c in value)
            or len(set(value)) != len(value)):
        raise ValueError("checkpoint/manifest classes must be an ordered list of unique nonempty strings")
    return value


def safe_image_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError(f"invalid manifest relative_path: {relative!r}")
    posix = PurePosixPath(relative)
    if (posix.is_absolute() or posix.as_posix() != relative
            or any(p in ("..", ".") or ":" in p for p in posix.parts)):
        raise ValueError(f"unsafe or noncanonical manifest relative_path: {relative!r}")
    result = (root / relative).resolve(strict=True)
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise ValueError(f"manifest image escapes data root or is not a file: {relative}")
    return result


def audit_rows(rows: list[dict], root: Path, classes: list[str], *, require_hashes: bool) -> list[dict]:
    if not rows:
        raise ValueError("empty image manifest/selection")
    result, seen_paths = [], set()
    for source in rows:
        row = dict(source)
        relative = row.get("relative_path")
        path = safe_image_path(root, relative)
        if relative in seen_paths:
            raise ValueError(f"duplicate manifest path: {relative}")
        seen_paths.add(relative)
        label = row.get("true_index")
        if type(label) is not int or not 0 <= label < len(classes):
            raise ValueError(f"invalid true_index for {relative}")
        if row.get("true_class") != classes[label]:
            raise ValueError(f"class order/label mismatch for {relative}")
        if not isinstance(row.get("split"), str):
            raise ValueError(f"missing split for {relative}")
        for key, actual in (("file_sha256", file_sha256(path)), ("pixel_sha256", pixel_sha256(path))):
            expected = row.get(key)
            if require_hashes and (not isinstance(expected, str) or len(expected) != 64):
                raise ValueError(f"manifest requires {key} for {relative}")
            if expected is not None and expected != actual:
                raise ValueError(f"{key} mismatch for {relative}: expected {expected}, actual {actual}")
            row[key] = actual
        result.append(row)
    return result


def read_manifest(path: Path, root: Path, classes: list[str]) -> tuple[list[dict], dict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("manifest must use schema_version=1")
    if checked_classes(value.get("classes")) != classes:
        raise ValueError("manifest classes/order differ from checkpoint")
    if not isinstance(value.get("items"), list):
        raise ValueError("manifest items must be a list")
    rows = audit_rows(value["items"], root, classes, require_hashes=True)
    return rows, {"path": str(path.resolve()), "sha256": file_sha256(path), "n": len(rows)}


def select_rows(rows: list[dict], per_class: int, seed: int, role: str) -> list[dict]:
    # No predictions or metric values enter selection; a limit is stratified by labels.
    ordered = sorted(rows, key=lambda r: (r["true_index"], hashlib.sha256(
        f"{seed}:{role}:{r['relative_path']}".encode("utf-8")).hexdigest(), r["relative_path"]))
    counts: Counter = Counter()
    selected = []
    for row in ordered:
        label = row["true_index"]
        if per_class == 0 or counts[label] < per_class:
            selected.append(row)
            counts[label] += 1
    if not selected:
        raise ValueError(f"no {role} samples selected")
    return selected


def scan_split(root: Path, split: str, classes: list[str], per_class: int, seed: int, role: str) -> list[dict]:
    split_dir = root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"missing ImageFolder split: {split_dir}")
    folders = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
    if folders != sorted(classes):
        raise ValueError(f"ImageFolder class names differ from checkpoint in {split_dir}")
    rows = []
    for label, name in enumerate(classes):
        paths = sorted(p for p in (split_dir / name).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"class has no real images: {name}")
        rows.extend({"relative_path": p.relative_to(root).as_posix(), "true_index": label,
                     "true_class": name, "split": split} for p in paths)
    # Select before decoding, then freeze and hash every selected image before inference.
    return audit_rows(select_rows(rows, per_class, seed, role), root, classes, require_hashes=False)


def reject_overlap(calibration: list[dict], evaluation: list[dict], *, same_root: bool = True) -> None:
    for key in ("file_sha256", "pixel_sha256", "group"):
        left = {str(r[key]) for r in calibration if r.get(key) is not None}
        right = {str(r[key]) for r in evaluation if r.get(key) is not None}
        if left & right:
            raise ValueError(f"calibration/evaluation overlap by {key}: {len(left & right)} identities")
    if same_root and {r["relative_path"] for r in calibration} & {r["relative_path"] for r in evaluation}:
        raise ValueError("calibration/evaluation overlap by relative_path")


def load_checkpoint(path: Path, expected_model: str | None = None,
                    expected_img_size: int | None = None) -> tuple[Any, dict, dict]:
    import torch
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from models import build_model
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a dictionary")
    classes = checked_classes(checkpoint.get("classes"))
    config = checkpoint.get("args")
    if not isinstance(config, dict) or not isinstance(config.get("model"), str):
        raise ValueError("checkpoint requires args.model; architecture is never inferred from directory names")
    model_name = config["model"]
    img_size = config.get("img_size")
    if type(img_size) is not int or img_size <= 0:
        raise ValueError("checkpoint requires positive integer args.img_size")
    if expected_model is not None and expected_model != model_name:
        raise ValueError(f"architecture mismatch: CLI {expected_model}, checkpoint {model_name}")
    if expected_img_size is not None and expected_img_size != img_size:
        raise ValueError(f"img_size mismatch: CLI {expected_img_size}, checkpoint {img_size}")
    state_keys = [key for key in ("model", "state_dict") if key in checkpoint]
    if len(state_keys) != 1 or not isinstance(checkpoint[state_keys[0]], dict):
        raise ValueError("checkpoint must contain exactly one state dictionary: model or state_dict")
    model, meta = build_model(model_name, len(classes), pretrained=False)
    model.load_state_dict(checkpoint[state_keys[0]], strict=True)
    model.cpu().eval()
    return model, {"path": str(path.resolve()), "sha256": file_sha256(path),
                   "state_key": state_keys[0], "model": model_name, "img_size": img_size,
                   "classes": classes, "classes_sha256": canonical_sha256(classes),
                   "family": meta.family, "epoch": checkpoint.get("epoch")}, checkpoint


def validate_membership(checkpoint: dict, checkpoint_path: Path, data_root: Path,
                        classes: list[str], override: Path | None) -> tuple[list[dict] | None, dict]:
    training = checkpoint.get("training")
    if training is None:
        if override is not None:
            raise ValueError("membership override requires checkpoint training metadata binding its hash")
        return None, {"available": False, "holdout_proven": False,
                      "limitation": "Historical source checkpoint has no hashed training membership; historical split independence is not proven."}
    if not isinstance(training, dict) or training.get("protocol") != "plantwild_target_delivery_v1":
        raise ValueError("unsupported checkpoint training provenance protocol")
    filename, expected_hash = training.get("manifest_file"), training.get("manifest_sha256")
    if not isinstance(filename, str) or Path(filename).name != filename or not isinstance(expected_hash, str):
        raise ValueError("invalid checkpoint training manifest binding")
    manifest_path = override if override is not None else checkpoint_path.parent / filename
    if file_sha256(manifest_path) != expected_hash:
        raise ValueError("checkpoint training manifest_sha256 mismatch")
    rows, provenance = read_manifest(manifest_path, data_root, classes)
    mode = training.get("mode")
    if mode not in ("grouped-cv", "full-refit"):
        raise ValueError("unknown target training mode")
    if any(r["split"] not in ("train", "eval") for r in rows):
        raise ValueError("target membership split must be train or eval")
    train, evaluation = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "eval"]
    if len(train) != training.get("n_train") or len(evaluation) != training.get("n_eval"):
        raise ValueError("checkpoint training membership counts mismatch")
    if not train or (mode == "grouped-cv" and not evaluation) or (mode == "full-refit" and evaluation):
        raise ValueError("training mode incompatible with membership splits")
    if mode == "grouped-cv" and any(r.get("group") is None for r in rows):
        raise ValueError("grouped-cv membership requires every image group")
    reject_overlap(train, evaluation)
    return rows, {"available": True, "mode": mode, "fold": training.get("fold"),
                  "holdout_proven": mode == "grouped-cv", "manifest": provenance,
                  "group_manifest_sha256": training.get("group_manifest_sha256"),
                  "source_checkpoint_sha256": training.get("source_checkpoint_sha256"),
                  "all_membership_images_rehashed": True}


def enforce_membership(selected: list[dict], membership: list[dict], split: str) -> None:
    canonical = {r["relative_path"]: r for r in membership if r["split"] == split}
    for row in selected:
        bound = canonical.get(row["relative_path"])
        if bound is None or any(row.get(k) != bound.get(k) for k in
                                ("true_index", "true_class", "file_sha256", "pixel_sha256", "group")):
            raise ValueError(f"selected image is not a checkpoint-bound {split} member: {row['relative_path']}")


def transform_for(img_size: int):
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from data import build_transforms
    return build_transforms(img_size, train=False)


def image_tensor(root: Path, row: dict, transform):
    from PIL import Image
    path = safe_image_path(root, row["relative_path"])
    # Re-check raw bytes to catch changes after manifest freeze and before model input.
    if file_sha256(path) != row["file_sha256"]:
        raise ValueError(f"image changed after manifest freeze: {row['relative_path']}")
    with Image.open(path) as image:
        return transform(image.convert("RGB"))


def export_model(model, example, path: Path, opset: int, dynamic_batch: bool) -> None:
    import onnx
    import torch
    if path.exists():
        raise FileExistsError(f"refusing to overwrite ONNX artifact: {path}")
    kwargs = {"input_names": ["input"], "output_names": ["logits"], "opset_version": opset,
              "do_constant_folding": True, "dynamo": False}
    if dynamic_batch:
        kwargs["dynamic_axes"] = {"input": {0: "batch"}, "logits": {0: "batch"}}
    with torch.inference_mode():
        torch.onnx.export(model, example, str(path), **kwargs)
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    shape = graph.graph.input[0].type.tensor_type.shape.dim
    if not dynamic_batch and shape[0].dim_value != 1:
        raise ValueError("static graph input must have batch=1")


def ort_session(path: Path, threads: int):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def quantize_model(fp32: Path, output: Path, strategy: str, calibration: list[dict],
                   root: Path, transform) -> dict:
    import numpy as np
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                         QuantType, quantize_dynamic, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    prepared = output.parent / "model.preprocessed.onnx"
    quant_pre_process(fp32, prepared, skip_symbolic_shape=True)
    # ModelProto input makes ORT infer_shapes_path use its ASCII temporary
    # directory instead of appending '-inferred.onnx' to a Unicode project path.
    prepared_model = onnx.load(str(prepared))
    if strategy == "dynamic":
        quantize_dynamic(prepared_model, output, op_types_to_quantize=["MatMul"], per_channel=True,
                         weight_type=QuantType.QInt8, extra_options={"MatMulConstBOnly": True})
        details = {"strategy": "dynamic", "op_types": ["MatMul"], "weight_type": "QInt8",
                   "per_channel": True, "calibration_samples_consumed": 0,
                   "limitation": "Only constant-weight MatMul is quantized; activations are quantized dynamically at inference. Conv, attention-variable MatMul, LayerNorm, Softmax and other operators remain FP32. Real calibration manifest is audited but no offline activation ranges are fitted."}
    else:
        class Reader(CalibrationDataReader):
            def __init__(self):
                self.rows = iter(calibration)
                self.consumed = 0
            def get_next(self):
                row = next(self.rows, None)
                if row is None:
                    return None
                self.consumed += 1
                return {"input": np.ascontiguousarray(image_tensor(root, row, transform).unsqueeze(0).numpy())}
        reader = Reader()
        quantize_static(prepared_model, output, reader, quant_format=QuantFormat.QDQ,
                        op_types_to_quantize=["Conv", "Gemm", "MatMul"], per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax,
                        calibration_providers=["CPUExecutionProvider"],
                        # ORT 1.29 clears collected ranges without merging when
                        # CalibMaxIntermediateOutputs is set. MinMax collects
                        # reduced scalars; leave this option unset, keep all images.
                        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
        if reader.consumed != len(calibration):
            raise ValueError("quantizer did not consume exactly the frozen calibration set")
        details = {"strategy": "static_qdq", "op_types": ["Conv", "Gemm", "MatMul"],
                   "activation_type": "QUInt8", "weight_type": "QInt8", "per_channel": True,
                   "calibration_method": "MinMax", "calibration_samples_consumed": reader.consumed,
                   "limitation": "ORT CPU QDQ only; nonselected/unsupported operators remain FP32. This is not evidence of Android/NNAPI or other device support."}
    graph = onnx.load(str(output))
    onnx.checker.check_model(graph)
    counts = Counter(node.op_type for node in graph.graph.node)
    int8_initializers = sum(t.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8)
                            for t in graph.graph.initializer)
    if not int8_initializers or not any(counts[k] for k in ("QuantizeLinear", "MatMulInteger", "ConvInteger")):
        raise ValueError("INT8 graph has no effective quantization operators/weights")
    return {**details, "quantized_initializer_count": int8_initializers, "operator_counts": dict(sorted(counts.items())),
            "preprocessed_onnx_sha256": file_sha256(prepared)}


def task_metrics(labels, logits, classes: list[str]) -> dict:
    import numpy as np
    predictions = logits.argmax(axis=1)
    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(cm, (labels, predictions), 1)
    tp = np.diag(cm).astype(np.float64)
    denominator = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    present = cm.sum(axis=1) > 0
    return {"n": int(len(labels)), "accuracy": float((predictions == labels).mean()),
            "macro_f1_present": float(f1[present].mean()), "macro_f1_all_classes": float(f1.mean()),
            "classes_present": int(present.sum()), "prediction_space": len(classes),
            "confusion_matrix": cm.tolist(), "per_class": [
                {"class": name, "support": int(cm[i].sum()), "f1": float(f1[i])}
                for i, name in enumerate(classes)]}


def compare_logits(reference, actual, atol: float, rtol: float) -> dict:
    import numpy as np
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("inference logits have wrong shape or contain NaN/Inf")
    difference = np.abs(reference.astype(np.float64) - actual.astype(np.float64))
    return {"max_abs_diff": float(difference.max()), "mean_abs_diff": float(difference.mean()),
            "rmse": float(np.sqrt(np.mean(difference ** 2))),
            "allclose": bool(np.allclose(reference, actual, atol=atol, rtol=rtol)),
            "atol": atol, "rtol": rtol,
            "argmax_agreement": float((reference.argmax(1) == actual.argmax(1)).mean())}


def acceptance(metrics: dict, comparisons: dict, args) -> dict:
    fp32 = comparisons["fp32_vs_pytorch"]
    checks = {"fp32_logits_allclose": fp32["allclose"], "fp32_argmax_identical": fp32["argmax_agreement"] == 1.0}
    if "onnx_int8" in metrics:
        checks.update({"int8_accuracy_drop": metrics["pytorch"]["accuracy"] - metrics["onnx_int8"]["accuracy"] <= args.max_accuracy_drop + 1e-12,
                       "int8_macro_f1_drop": metrics["pytorch"]["macro_f1_present"] - metrics["onnx_int8"]["macro_f1_present"] <= args.max_f1_drop + 1e-12,
                       "int8_argmax_agreement": comparisons["int8_vs_pytorch"]["argmax_agreement"] >= args.min_int8_agreement})
    return {"passed": all(checks.values()), "checks": checks,
            "thresholds": {"fp32_atol": args.atol, "fp32_rtol": args.rtol,
                           "max_accuracy_drop": args.max_accuracy_drop, "max_macro_f1_present_drop": args.max_f1_drop,
                           "min_int8_argmax_agreement": args.min_int8_agreement},
            "scope": "Numerical/deployment regression on the frozen real-image selection; not an absolute model-quality or target-deployment claim."}


def benchmark(function, inputs: list, warmup: int, runs: int) -> dict:
    import numpy as np
    for i in range(warmup):
        function(inputs[i % len(inputs)])
    durations = []
    for i in range(runs):
        start = time.perf_counter_ns()
        function(inputs[i % len(inputs)])
        durations.append((time.perf_counter_ns() - start) / 1e6)
    return {"warmup": warmup, "runs": runs, "batch_size": 1, "scope": "CPU inference only; predecoded/preprocessed inputs, no IO or preprocessing",
            "mean_ms": float(np.mean(durations)), "median_ms": float(np.median(durations)),
            "p95_ms": float(np.percentile(durations, 95)), "min_ms": float(min(durations)),
            "max_ms": float(max(durations)), "images_per_second": float(1000 / np.mean(durations)),
            "samples_ms": durations}


def dependencies() -> dict:
    versions = {}
    for name in ("torch", "torchvision", "numpy", "PIL", "onnx", "onnxruntime"):
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError) as error:
            raise RuntimeError(f"required deployment dependency unavailable: {name}: {error}") from error
        versions[name] = getattr(module, "__version__", "unknown")
    importlib.import_module("onnxruntime.quantization")
    return versions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify-report", type=Path, help="read-only: rehash artifacts/images and recompute real-image checkpoint/ONNX logits and metrics")
    checkpoint = parser.add_mutually_exclusive_group(required=False)
    checkpoint.add_argument("--checkpoint", type=Path)
    checkpoint.add_argument("--run-dir", type=Path, help="legacy checkpoint directory")
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--eval-root", type=Path, help="external evaluation image root; default data-root")
    parser.add_argument("--calibration-root", type=Path, help="calibration image root; default data-root")
    parser.add_argument("--output-dir", type=Path, help="must not already exist")
    parser.add_argument("--eval-manifest", type=Path)
    parser.add_argument("--calibration-manifest", type=Path)
    parser.add_argument("--membership-manifest", type=Path, help="relocated file still checked against checkpoint manifest_sha256")
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--calibration-split", default="train")
    parser.add_argument("--evaluation-domain", choices=("source-history-unverified", "checkpoint-holdout", "external"), default="source-history-unverified")
    parser.add_argument("--eval-per-class", type=int, default=0, help="0=all; deterministic hash selection before inference")
    parser.add_argument("--calibration-per-class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", help="assert checkpoint architecture")
    parser.add_argument("--img-size", type=int, help="assert checkpoint args.img_size")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-dynamic", action="store_true", help="static batch=1")
    parser.add_argument("--batch-size", type=int, default=1, help="evaluation batch; latency always batch=1")
    parser.add_argument("--quantization", choices=("auto", "static", "dynamic", "none"), default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--max-accuracy-drop", type=float, default=0.02)
    parser.add_argument("--max-f1-drop", type=float, default=0.02)
    parser.add_argument("--min-int8-agreement", type=float, default=0.98)
    return parser


def validate_options(args) -> None:
    if args.threads < 1 or args.warmup < 1 or args.runs < 3 or args.batch_size < 1:
        raise ValueError("threads/batch-size/warmup must be >=1 and runs >=3")
    if args.no_dynamic and args.batch_size != 1:
        raise ValueError("--no-dynamic requires --batch-size 1")
    if args.eval_per_class < 0 or args.calibration_per_class < 0:
        raise ValueError("sample limits must be nonnegative")
    if args.calibration_split != "train":
        raise ValueError("calibration split must be train; evaluation/selection data cannot fit PTQ")
    if args.eval_split in ("train", "val", "validation"):
        raise ValueError("evaluation must not use training or model-selection validation split")
    if args.atol < 0 or args.rtol < 0 or not all(0 <= x <= 1 for x in
            (args.max_accuracy_drop, args.max_f1_drop, args.min_int8_agreement)):
        raise ValueError("invalid numerical/regression thresholds")


def run_experiment(args, output: Path) -> dict:
    versions = dependencies()
    import numpy as np
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    checkpoint_path = (args.checkpoint if args.checkpoint is not None else args.run_dir / args.ckpt).resolve()
    data_root = args.data_root.resolve()
    eval_root = (args.eval_root or data_root).resolve()
    cal_root = (args.calibration_root or data_root).resolve()
    model, checkpoint_info, checkpoint = load_checkpoint(checkpoint_path, args.model, args.img_size)
    classes, img_size = checkpoint_info["classes"], checkpoint_info["img_size"]
    membership, provenance = validate_membership(checkpoint, checkpoint_path, data_root, classes, args.membership_manifest)
    if membership is None and args.evaluation_domain == "checkpoint-holdout":
        raise ValueError("checkpoint-holdout requires hashed checkpoint training membership")
    manifests = {}
    if args.eval_manifest is not None:
        candidates, manifests["evaluation_input"] = read_manifest(args.eval_manifest, eval_root, classes)
        candidates = [r for r in candidates if r["split"] in ("eval", "test", "external")]
        evaluation = select_rows(candidates, args.eval_per_class, args.seed, "evaluation")
    elif membership is not None and provenance["mode"] == "grouped-cv" and eval_root == data_root:
        evaluation = select_rows([r for r in membership if r["split"] == "eval"], args.eval_per_class, args.seed, "evaluation")
    else:
        evaluation = scan_split(eval_root, args.eval_split, classes, args.eval_per_class, args.seed, "evaluation")
    if args.calibration_manifest is not None:
        candidates, manifests["calibration_input"] = read_manifest(args.calibration_manifest, cal_root, classes)
        candidates = [r for r in candidates if r["split"] == "train"]
        calibration = select_rows(candidates, args.calibration_per_class, args.seed, "calibration")
    elif membership is not None and cal_root == data_root:
        calibration = select_rows([r for r in membership if r["split"] == "train"], args.calibration_per_class, args.seed, "calibration")
    else:
        calibration = scan_split(cal_root, args.calibration_split, classes, args.calibration_per_class, args.seed, "calibration")
    if membership is not None:
        if cal_root != data_root:
            raise ValueError("target calibration root must be the checkpoint membership data root")
        enforce_membership(calibration, membership, "train")
        if args.evaluation_domain == "external":
            reject_overlap([r for r in membership if r["split"] == "train"], evaluation, same_root=eval_root == data_root)
            provenance["holdout_proven"] = False
            provenance["external_hash_disjoint_from_training"] = True
        elif provenance["mode"] == "full-refit":
            raise ValueError("full-refit checkpoint has no independent evaluation set; supply an explicitly external disjoint evaluation manifest/root")
        else:
            if eval_root != data_root:
                raise ValueError("checkpoint holdout must use the membership data root")
            enforce_membership(evaluation, membership, "eval")
    reject_overlap(calibration, evaluation, same_root=cal_root == eval_root)
    for role, rows in (("evaluation", evaluation), ("calibration", calibration)):
        path = output / f"{role}_manifest.json"
        write_json(path, {"schema_version": 1, "classes": classes, "role": role,
                          "selection": {"seed": args.seed, "method": "per-class SHA256(seed:role:relative_path), no model outputs",
                                        "per_class": args.eval_per_class if role == "evaluation" else args.calibration_per_class},
                          "items": rows})
        manifests[role] = {"file": path.name, "sha256": file_sha256(path), "n": len(rows),
                           "class_counts": dict(sorted(Counter(r["true_class"] for r in rows).items()))}
    print(f"[data] model={checkpoint_info['model']} evaluation={len(evaluation)} calibration={len(calibration)}; manifests frozen", flush=True)
    transform = transform_for(img_size)
    example = image_tensor(eval_root, evaluation[0], transform).unsqueeze(0)
    fp32_path = output / "model.fp32.onnx"
    start = time.perf_counter()
    export_model(model, example, fp32_path, args.opset, not args.no_dynamic)
    export_seconds = time.perf_counter() - start
    fp32 = ort_session(fp32_path, args.threads)
    expected_shape = [1, 3, img_size, img_size]
    if args.no_dynamic and fp32.get_inputs()[0].shape != expected_shape:
        raise ValueError("static ONNX input shape does not match batch=1 checkpoint preprocessing")
    strategy = args.quantization
    if strategy == "auto":
        strategy = "dynamic" if checkpoint_info["family"] == "Transformer" else "static"
    if strategy == "dynamic" and checkpoint_info["family"] != "Transformer":
        raise ValueError("dynamic MatMul policy is reserved for Transformer models; CNNs require static real-image QDQ")
    if strategy == "static" and checkpoint_info["family"] == "Transformer":
        raise ValueError("static CNN QDQ policy is not validated for Transformer; use dynamic MatMul")
    int8, quantization, int8_path = None, {"strategy": "none"}, None
    if strategy != "none":
        int8_path = output / "model.int8.onnx"
        start = time.perf_counter()
        quantization = quantize_model(fp32_path, int8_path, strategy, calibration, cal_root, transform)
        quantization["seconds"] = time.perf_counter() - start
        int8 = ort_session(int8_path, args.threads)
        print(f"[quantization] {quantization['strategy']} complete", flush=True)
    logits: dict[str, list] = {"pytorch": [], "onnx_fp32": []}
    if int8 is not None:
        logits["onnx_int8"] = []
    with torch.inference_mode():
        for offset in range(0, len(evaluation), args.batch_size):
            rows = evaluation[offset:offset + args.batch_size]
            tensor = torch.stack([image_tensor(eval_root, row, transform) for row in rows])
            array = np.ascontiguousarray(tensor.numpy())
            logits["pytorch"].append(model(tensor).cpu().numpy())
            logits["onnx_fp32"].append(fp32.run(["logits"], {"input": array})[0])
            if int8 is not None:
                logits["onnx_int8"].append(int8.run(["logits"], {"input": array})[0])
    arrays = {key: np.concatenate(parts, axis=0) for key, parts in logits.items()}
    labels = np.asarray([r["true_index"] for r in evaluation], dtype=np.int64)
    if arrays["pytorch"].shape != (len(evaluation), len(classes)):
        raise ValueError("checkpoint output dimension differs from ordered classes")
    comparisons = {"fp32_vs_pytorch": compare_logits(arrays["pytorch"], arrays["onnx_fp32"], args.atol, args.rtol)}
    if int8 is not None:
        comparisons["int8_vs_pytorch"] = compare_logits(arrays["pytorch"], arrays["onnx_int8"], args.atol, args.rtol)
        comparisons["int8_vs_fp32"] = compare_logits(arrays["onnx_fp32"], arrays["onnx_int8"], args.atol, args.rtol)
    metrics = {key: task_metrics(labels, value, classes) for key, value in arrays.items()}
    if int8 is not None:
        comparisons["int8_vs_pytorch"]["accuracy_drop"] = metrics["pytorch"]["accuracy"] - metrics["onnx_int8"]["accuracy"]
        comparisons["int8_vs_pytorch"]["macro_f1_present_drop"] = metrics["pytorch"]["macro_f1_present"] - metrics["onnx_int8"]["macro_f1_present"]
    prediction_path = output / "predictions.npz"
    np.savez_compressed(prediction_path, true_index=labels, classes=np.asarray(classes),
                        relative_path=np.asarray([r["relative_path"] for r in evaluation]),
                        file_sha256=np.asarray([r["file_sha256"] for r in evaluation]), **arrays)
    csv_path = output / "predictions.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["relative_path", "true_index", "true_class", *[f"{key}_argmax" for key in arrays]])
        for i, row in enumerate(evaluation):
            writer.writerow([row["relative_path"], row["true_index"], row["true_class"],
                             *[int(value[i].argmax()) for value in arrays.values()]])
    latency = {}
    tensors = [image_tensor(eval_root, r, transform).unsqueeze(0) for r in evaluation[:8]]
    numpy_inputs = [np.ascontiguousarray(t.numpy()) for t in tensors]
    with torch.inference_mode():
        latency["pytorch"] = benchmark(model, tensors, args.warmup, args.runs)
    latency["onnx_fp32"] = benchmark(lambda x: fp32.run(["logits"], {"input": x}), numpy_inputs, args.warmup, args.runs)
    if int8 is not None:
        latency["onnx_int8"] = benchmark(lambda x: int8.run(["logits"], {"input": x}), numpy_inputs, args.warmup, args.runs)
    artifacts = {"onnx_fp32": {"file": fp32_path.name, "bytes": fp32_path.stat().st_size, "sha256": file_sha256(fp32_path)}}
    if int8_path is not None:
        artifacts["onnx_int8"] = {"file": int8_path.name, "bytes": int8_path.stat().st_size, "sha256": file_sha256(int8_path),
                                   "size_ratio_to_fp32": int8_path.stat().st_size / fp32_path.stat().st_size}
    artifacts["predictions"] = {"file": prediction_path.name, "sha256": file_sha256(prediction_path)}
    artifacts["predictions_csv"] = {"file": csv_path.name, "sha256": file_sha256(csv_path)}
    domain = "checkpoint-holdout" if provenance.get("holdout_proven") else args.evaluation_domain
    return {"schema_version": 1, "status": "completed", "checkpoint": checkpoint_info,
            "data_roots": {"training": str(data_root), "evaluation": str(eval_root), "calibration": str(cal_root)},
            "evaluation": {"domain": domain, "training_provenance": provenance,
                           "n": len(evaluation), "is_full_manifest": args.eval_per_class == 0,
                           "selection_used_for_model_or_quantization_tuning": False,
                           "metric_definition": "accuracy over all samples; macro_f1_present over ground-truth-present labels; macro_f1_all_classes over all ordered checkpoint classes; zero-denominator F1=0; predictions always over full checkpoint classes"},
            "manifests": manifests, "preprocessing": {**PREPROCESS, "img_size": img_size,
                                                        "source_sha256": file_sha256(SRC / "data.py")},
            "onnx": {"opset": args.opset, "dynamic_batch": not args.no_dynamic, "evaluation_batch_size": args.batch_size,
                     "input_shape": fp32.get_inputs()[0].shape, "export_seconds": export_seconds,
                     "exporter": "torch.onnx legacy, dynamo=False, real evaluation image as trace input"},
            "quantization": quantization, "metrics": metrics, "comparisons": comparisons,
            "latency": latency, "artifacts": artifacts, "acceptance": acceptance(metrics, comparisons, args),
            "environment": {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                            "machine": platform.machine(), "cpu_count": os.cpu_count(), "dependencies": versions,
                            "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
                            "ort_intra_op_threads": args.threads, "ort_inter_op_threads": 1,
                            "ort_execution_mode": "ORT_SEQUENTIAL", "ort_provider": "CPUExecutionProvider",
                            "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
            "reproducibility": {"argv": sys.argv, "seed": args.seed, "tool_sha256": file_sha256(Path(__file__)),
                                "models_py_sha256": file_sha256(SRC / "models.py"),
                                "sample_manifest_frozen_before_inference": True, "timing_is_machine_specific": True}}


def verify_report(report_path: Path) -> dict:
    """Reopen all bound inputs and recompute metrics; never modifies the report."""
    import numpy as np
    import onnx
    import torch
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema_version") != 1 or report.get("status") != "completed":
        raise ValueError("not a completed deployment schema_version=1 report")
    directory = report_path.resolve().parent
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(report["environment"]["torch_num_threads"])
    torch.set_num_threads(report["environment"]["torch_num_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = {}
    for key, artifact in report["artifacts"].items():
        path = safe_image_path(directory, artifact["file"])
        if file_sha256(path) != artifact["sha256"]:
            raise ValueError(f"artifact sha256 mismatch: {key}")
        if "bytes" in artifact and path.stat().st_size != artifact["bytes"]:
            raise ValueError(f"artifact byte count mismatch: {key}")
        paths[key] = path
    checkpoint_path = Path(report["checkpoint"]["path"])
    if file_sha256(checkpoint_path) != report["checkpoint"]["sha256"]:
        raise ValueError("checkpoint sha256 mismatch")
    model, checkpoint_info, checkpoint = load_checkpoint(checkpoint_path, report["checkpoint"]["model"], report["checkpoint"]["img_size"])
    if checkpoint_info != report["checkpoint"]:
        raise ValueError("checkpoint metadata/classes mismatch")
    classes = checkpoint_info["classes"]
    roots = {key: Path(value) for key, value in report["data_roots"].items()}
    selected = {}
    for role in ("evaluation", "calibration"):
        info = report["manifests"][role]
        path = safe_image_path(directory, info["file"])
        if file_sha256(path) != info["sha256"]:
            raise ValueError(f"{role} manifest sha256 mismatch")
        rows, _ = read_manifest(path, roots[role], classes)
        if len(rows) != info["n"] or dict(sorted(Counter(r["true_class"] for r in rows).items())) != info["class_counts"]:
            raise ValueError(f"{role} manifest count mismatch")
        selected[role] = rows
    evaluation, calibration = selected["evaluation"], selected["calibration"]
    if any(r["split"] != "train" for r in calibration) or any(r["split"] not in ("eval", "test", "external") for r in evaluation):
        raise ValueError("frozen manifest uses training/selection evaluation data or nontrain calibration")
    provenance = report["evaluation"]["training_provenance"]
    override = Path(provenance["manifest"]["path"]) if provenance.get("available") else None
    membership, verified_provenance = validate_membership(checkpoint, checkpoint_path, roots["training"], classes, override)
    if membership is not None:
        enforce_membership(calibration, membership, "train")
        if report["evaluation"]["domain"] == "external":
            reject_overlap([r for r in membership if r["split"] == "train"], evaluation,
                           same_root=roots["training"].resolve() == roots["evaluation"].resolve())
        elif verified_provenance["mode"] == "full-refit":
            raise ValueError("full-refit report claims nonexternal evaluation")
        else:
            enforce_membership(evaluation, membership, "eval")
    elif report["evaluation"]["domain"] == "checkpoint-holdout":
        raise ValueError("source checkpoint report claims proven holdout")
    reject_overlap(calibration, evaluation, same_root=roots["calibration"].resolve() == roots["evaluation"].resolve())
    sessions = {}
    for key in ("onnx_fp32", "onnx_int8"):
        if key in paths:
            graph = onnx.load(str(paths[key]))
            onnx.checker.check_model(graph)
            if key == "onnx_int8":
                if not any(t.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8) for t in graph.graph.initializer):
                    raise ValueError("reported INT8 graph has no quantized weights")
            sessions[key] = ort_session(paths[key], report["environment"]["ort_intra_op_threads"])
    if "onnx_fp32" not in sessions or (report["quantization"]["strategy"] != "none" and "onnx_int8" not in sessions):
        raise ValueError("report is missing a required ONNX artifact")
    transform = transform_for(checkpoint_info["img_size"])
    accumulated = {"pytorch": [], **{key: [] for key in sessions}}
    batch_size = report["onnx"]["evaluation_batch_size"]
    if type(batch_size) is not int or batch_size < 1 or (not report["onnx"]["dynamic_batch"] and batch_size != 1):
        raise ValueError("invalid report batch shape")
    with torch.inference_mode():
        for offset in range(0, len(evaluation), batch_size):
            tensor = torch.stack([image_tensor(roots["evaluation"], r, transform) for r in evaluation[offset:offset + batch_size]])
            array = np.ascontiguousarray(tensor.numpy())
            accumulated["pytorch"].append(model(tensor).numpy())
            for key, session in sessions.items():
                accumulated[key].append(session.run(["logits"], {"input": array})[0])
    arrays = {key: np.concatenate(value) for key, value in accumulated.items()}
    labels = np.asarray([r["true_index"] for r in evaluation], dtype=np.int64)
    with np.load(paths["predictions"], allow_pickle=False) as stored:
        if not np.array_equal(stored["true_index"], labels) or stored["classes"].tolist() != classes:
            raise ValueError("NPZ labels/classes differ from frozen manifest")
        if stored["relative_path"].tolist() != [r["relative_path"] for r in evaluation] or stored["file_sha256"].tolist() != [r["file_sha256"] for r in evaluation]:
            raise ValueError("NPZ sample identities differ from frozen manifest")
        for key, value in arrays.items():
            if value.shape != stored[key].shape or not np.allclose(value, stored[key], atol=1e-6, rtol=1e-6):
                raise ValueError(f"recomputed logits differ from archived NPZ: {key}")
    metrics = {key: task_metrics(labels, value, classes) for key, value in arrays.items()}
    if metrics != report["metrics"]:
        raise ValueError("recomputed task metrics differ from report")
    thresholds = report["acceptance"]["thresholds"]
    args = argparse.Namespace(atol=thresholds["fp32_atol"], rtol=thresholds["fp32_rtol"],
                              max_accuracy_drop=thresholds["max_accuracy_drop"], max_f1_drop=thresholds["max_macro_f1_present_drop"],
                              min_int8_agreement=thresholds["min_int8_argmax_agreement"])
    comparisons = {"fp32_vs_pytorch": compare_logits(arrays["pytorch"], arrays["onnx_fp32"], args.atol, args.rtol)}
    if "onnx_int8" in arrays:
        comparisons["int8_vs_pytorch"] = compare_logits(arrays["pytorch"], arrays["onnx_int8"], args.atol, args.rtol)
        comparisons["int8_vs_fp32"] = compare_logits(arrays["onnx_fp32"], arrays["onnx_int8"], args.atol, args.rtol)
        comparisons["int8_vs_pytorch"]["accuracy_drop"] = metrics["pytorch"]["accuracy"] - metrics["onnx_int8"]["accuracy"]
        comparisons["int8_vs_pytorch"]["macro_f1_present_drop"] = metrics["pytorch"]["macro_f1_present"] - metrics["onnx_int8"]["macro_f1_present"]
    # Error summaries may vary in the last floating point bits across library builds;
    # booleans/rates/gates must agree and NPZ logits above have a much tighter tolerance.
    for key, values in comparisons.items():
        for field, actual in values.items():
            expected = report["comparisons"][key][field]
            if isinstance(actual, bool):
                same = actual == expected
            else:
                same = bool(np.isclose(actual, expected, atol=1e-8, rtol=1e-6))
            if not same:
                raise ValueError(f"recomputed comparison differs: {key}.{field}")
    gates = acceptance(metrics, comparisons, args)
    if gates != report["acceptance"]:
        raise ValueError("recomputed acceptance differs from report")
    for entry, path in (("source_sha256", SRC / "data.py"),):
        if file_sha256(path) != report["preprocessing"][entry]:
            raise ValueError("preprocessing source hash differs from report")
    if file_sha256(SRC / "models.py") != report["reproducibility"]["models_py_sha256"]:
        raise ValueError("model factory source hash differs from report")
    return {"schema_version": 1, "verification": "recomputed", "report": str(report_path.resolve()),
            "report_sha256": file_sha256(report_path), "passed": gates["passed"],
            "checks": gates["checks"], "n_evaluation": len(evaluation), "n_calibration": len(calibration),
            "checkpoint_sha256": checkpoint_info["sha256"], "metrics": metrics,
            "timing": "Original timing is hashed evidence only; latency is machine-specific and is not rerun by read-only verification."}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_report is not None:
        try:
            if any(v is not None for v in (args.checkpoint, args.run_dir, args.data_root, args.output_dir)):
                raise ValueError("--verify-report is an independent read-only mode; do not pass checkpoint/data/output options")
            result = verify_report(args.verify_report.resolve())
            print(json.dumps(result, ensure_ascii=False), flush=True)
            return 0 if result["passed"] else 3
        except Exception as error:
            print(json.dumps({"verification": "failed", "passed": False, "error_type": type(error).__name__,
                              "error": str(error)}, ensure_ascii=False), file=sys.stderr, flush=True)
            return 2
    if args.output_dir is None or args.data_root is None or (args.checkpoint is None and args.run_dir is None):
        print("[failed] export mode requires --checkpoint/--run-dir, --data-root and --output-dir", file=sys.stderr)
        return 2
    output = args.output_dir.expanduser().resolve()
    try:
        validate_options(args)
        # Set before dependency imports so fixed-thread CPU timing is reproducible.
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = str(args.threads)
        output.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as error:
        print(f"[failed] {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    try:
        report = run_experiment(args, output)
        write_json(output / "deployment_report.json", report)
        print(json.dumps({"report": str(output / "deployment_report.json"), "passed": report["acceptance"]["passed"],
                          "checks": report["acceptance"]["checks"]}, ensure_ascii=False), flush=True)
        return 0 if report["acceptance"]["passed"] else 3
    except Exception as error:
        failure = {"schema_version": 1, "status": "failed", "passed": False,
                   "error_type": type(error).__name__, "error": str(error), "argv": sys.argv,
                   "traceback": traceback.format_exc()}
        write_json(output / "failure.json", failure)
        print(f"[failed] {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
