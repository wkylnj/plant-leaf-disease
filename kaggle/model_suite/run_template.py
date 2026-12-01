"""Kaggle-only fixed PlantVillage experiment batch; rendered by prepare_model_suite.py.

Images and downloaded parquet/source files stay outside /kaggle/working.
Only model checkpoints, predictions, manifests and experiment records are exported.
A completed Kaggle kernel may contain failed runs: acceptance checks execution.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from collections import Counter
from pathlib import Path

BATCH = json.loads(r'''__BATCH_JSON__''')
RAW = "https://raw.githubusercontent.com/wkylnj/plant-leaf-disease"
SOURCES = ("train.py", "data.py", "models.py", "prepare_data.py")
PINNED_REVISION = "5230f0d2a37d244367566395c57574fba0251565"
PINNED_PLAN_SHA256 = "3a508013837b83cb2fbd63571d3edcf1fa47e4306c4702bf98840014315f5b6c"
SOURCE_SHA256 = {
    "train.py": "c365a2db370a281512e2870aa933820814d616443e0d7a6df644b40b1b1fb4c0",
    "data.py": "37e403e6526fed7a364d6674c533463788aa49e73f9c532bec9513c8b3648883",
    "models.py": "c2e007ec95df0b0b944322939d826ce401ee35fd7a4dcc62d6c4bb439622d20d",
    "prepare_data.py": "3c891275a06b82e4376084824536bfda980c01474482143d62ee44d7ba1ebb23",
}
MODEL_FAMILIES = {"resnet18": "CNN", "resnet50": "CNN", "swin_t": "Transformer",
                  "mobilenet_v3_large": "轻量CNN", "efficientnet_b0": "轻量CNN",
                  "shufflenet_v2_x1_0": "轻量CNN"}


def validate_batch(batch):
    if batch["source_revision"] != PINNED_REVISION or batch["plan_sha256"] != PINNED_PLAN_SHA256:
        raise ValueError("Source revision or experiment plan is not the reviewed version")
    if batch["suite"] != "model_completion_v1" or not re.fullmatch(r"[a-z0-9_]+", batch["name"]):
        raise ValueError("Unexpected suite or unsafe batch name")
    dataset = batch["dataset"]
    expected = {"repo_id": "GVJahnavi/PlantVillage_dataset",
                "revision": "b145ef8c3e36ef8ed9e5fcc6ae53f2347e1074dc",
                "parquet_files": ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet", "data/test-00000-of-00001.parquet"],
                "split_seed": 42, "validation_ratio": 0.1,
                "expected_counts": {"train": 39170, "val": 4333, "test": 10878}, "classes": 38}
    if any(dataset.get(key) != value for key, value in expected.items()):
        raise ValueError("Dataset revision, split or counts differ from the reviewed plan")
    identifiers = [job["id"] for job in batch["jobs"]]
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("Empty batch or duplicate run IDs")
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]+", name) for name in identifiers):
        raise ValueError("Unsafe run ID")
    if any(job["model"] not in MODEL_FAMILIES for job in batch["jobs"]):
        raise ValueError("Unreviewed model architecture")
    common = {"epochs": 15, "warmup_epochs": 2, "batch_size": 32, "num_workers": 2,
              "weight_decay": 0.05, "label_smoothing": 0.1, "strong_aug": True, "balanced_sampling": False}
    for job in batch["jobs"]:
        if any(job.get(key) != value for key, value in common.items()):
            raise ValueError("Job training budget/augmentation differs from the fixed plan")
        if (job["seed"] not in (42, 43, 44) or type(job["pretrained"]) is not bool
                or job["lr"] not in (0.0001, 0.0003, 0.001) or job["img_size"] not in (224, 288)):
            raise ValueError("Job seed, initialisation or sensitivity setting is not reviewed")
        if job["model"] != "resnet18" and (job["lr"] != 0.0003 or job["img_size"] != 224 or not job["pretrained"]):
            raise ValueError("Sensitivity/scratch controls are only defined for ResNet18")


def verify_batch(output, batch=None):
    """Re-read exported provenance and manifest without images or training."""
    output = Path(output)
    batch = BATCH if batch is None else batch
    validate_batch(batch)
    frozen = json.loads((output / "frozen_batch.json").read_text(encoding="utf-8"))
    execution = json.loads((output / "execution.json").read_text(encoding="utf-8"))
    audit = json.loads((output / "dataset_audit.json").read_text(encoding="utf-8"))
    if frozen != batch or execution["batch"] != batch["name"]:
        raise ValueError("Exported batch identity differs from the fixed plan")
    if execution["source_revision"] != PINNED_REVISION or execution["source_sha256"] != SOURCE_SHA256:
        raise ValueError("Downloaded source hashes differ from the reviewed modules")
    if audit["dataset"] != batch["dataset"] or audit["counts"] != batch["dataset"]["expected_counts"]:
        raise ValueError("Dataset audit differs from the fixed dataset/split")
    manifest_hash = digest(output / "dataset_manifest.csv")
    if audit["manifest_sha256"] != manifest_hash or execution["dataset_manifest_sha256"] != manifest_hash:
        raise ValueError("Dataset manifest hash differs from audit/execution")
    parquet = audit["downloaded_parquet_sha256"]
    if set(parquet) != set(batch["dataset"]["parquet_files"]) or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in parquet.values()):
        raise ValueError("Missing or malformed downloaded parquet fingerprints")
    classes = audit["classes"]
    if len(classes) != 38 or classes != sorted(set(classes)) or any(not name.startswith(f"{i:02d}_") for i, name in enumerate(classes)):
        raise ValueError("Invalid 38-class manifest identity/order")
    counts, seen, seen_paths, overlaps = Counter(), {}, set(), Counter()
    test_paths = []
    with (output / "dataset_manifest.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["split", "relative_path", "class_index", "class_name", "file_sha256"]:
            raise ValueError("Unexpected dataset manifest columns")
        for row in reader:
            split, relative, name = row["split"], row["relative_path"], row["class_name"]
            parts = relative.split("/")
            if (split not in ("train", "val", "test") or len(parts) != 3 or parts[:2] != [split, name]
                    or parts[-1] in ("", ".", "..") or "\\" in relative or relative in seen_paths
                    or not re.fullmatch(r"[0-9a-f]{64}", row["file_sha256"])):
                raise ValueError("Invalid or repeated manifest sample identity")
            index = int(row["class_index"])
            if not 0 <= index < 38 or classes[index] != name:
                raise ValueError("Manifest class index/name mismatch")
            seen_paths.add(relative)
            counts[split] += 1
            previous = seen.setdefault(row["file_sha256"], [])
            for prior_split, prior_class in previous:
                overlaps[f"{prior_split}:{split}"] += 1
                if prior_class != name:
                    overlaps["cross_label_pairs"] += 1
            previous.append((split, name))
            if split == "test":
                test_paths.append(relative)
    if dict(counts) != audit["counts"] or test_paths != sorted(test_paths) or dict(overlaps) != audit["exact_file_duplicate_pairs"]:
        raise ValueError("Manifest counts/order/duplicate audit differs")
    provenance = {"suite": batch["suite"], "batch": batch["name"], "plan_sha256": batch["plan_sha256"],
                  "source_revision": PINNED_REVISION, "source_sha256": SOURCE_SHA256,
                  "dataset": batch["dataset"], "downloaded_parquet_sha256": parquet,
                  "batch_artifact_sha256": {name: digest(output / name) for name in ("frozen_batch.json", "dataset_audit.json", "dataset_manifest.csv")}}
    return audit, test_paths, provenance


def verify_checkpoint(checkpoint, model_name, classes):
    """Instantiate only an untrained CPU model; require every declared weight."""
    import torch
    from torchvision import models

    if model_name not in MODEL_FAMILIES or not isinstance(checkpoint, dict):
        raise ValueError("Unreviewed architecture or invalid checkpoint container")
    state = checkpoint.get("model")
    if not isinstance(state, dict) or not state:
        raise ValueError("Checkpoint has no model state_dict")
    with torch.device("cpu"):
        model = getattr(models, model_name)(weights=None)
        if model_name in ("resnet18", "resnet50", "shufflenet_v2_x1_0"):
            model.fc = torch.nn.Linear(model.fc.in_features, 38)
        elif model_name == "swin_t":
            model.head = torch.nn.Linear(model.head.in_features, 38)
        else:
            model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 38)
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError("Checkpoint state_dict keys differ from declared architecture")
    for name, value in state.items():
        reference = expected[name]
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.shape != reference.shape or value.dtype != reference.dtype):
            raise ValueError(f"Checkpoint tensor shape/dtype differs: {name}")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"Checkpoint contains non-finite tensor: {name}")
    params_m = sum(parameter.numel() for parameter in model.parameters()) / 1e6
    meta = checkpoint.get("meta", {})
    if (meta.get("name") != model_name or meta.get("family") != MODEL_FAMILIES[model_name]
            or meta.get("params_m") != params_m or len(classes) != 38):
        raise ValueError("Checkpoint architecture metadata or class head differs")
    return params_m


def log(message):
    print(f"[model-suite] {message}", flush=True)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fetch(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "plant-leaf-model-suite/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
                expected = response.headers.get("Content-Length")
                copied = 0
                for block in iter(lambda: response.read(8 << 20), b""):
                    handle.write(block)
                    copied += len(block)
            if expected is not None and copied != int(expected):
                raise OSError(f"Incomplete download: {copied}/{expected}")
            partial.replace(path)
            return path
        except Exception as exc:
            log(f"download attempt {attempt + 1} {path.name}: {exc}")
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def dataset_manifest(root, output, dataset_info, source_hashes):
    """Fingerprint actual post-split JPEGs, not prepare_data's pre-split manifest."""
    counts, seen = Counter(), {}
    classes = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
    if len(classes) != dataset_info["classes"]:
        raise ValueError(f"Unexpected class count: {len(classes)}")
    test_paths, overlaps = [], Counter()
    target = output / "dataset_manifest.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "relative_path", "class_index", "class_name", "file_sha256"])
        for split in ("train", "val", "test"):
            actual = sorted(p.name for p in (root / split).iterdir() if p.is_dir())
            if actual != classes:
                raise ValueError(f"Class order differs in {split}")
            for class_index, name in enumerate(classes):
                for image in sorted((root / split / name).glob("*.jpg")):
                    relative = image.relative_to(root).as_posix()
                    image_hash = digest(image)
                    previous = seen.setdefault(image_hash, [])
                    for prior_split, prior_class in previous:
                        overlaps[f"{prior_split}:{split}"] += 1
                        if prior_class != name:
                            overlaps["cross_label_pairs"] += 1
                    previous.append((split, name))
                    writer.writerow([split, relative, class_index, name, image_hash])
                    counts[split] += 1
                    if split == "test":
                        test_paths.append(relative)
    if dict(counts) != dataset_info["expected_counts"]:
        raise ValueError(f"Unexpected split counts: {dict(counts)}")
    result = {"dataset": dataset_info, "counts": dict(counts), "classes": classes,
              "manifest_sha256": digest(target), "downloaded_parquet_sha256": source_hashes,
              "exact_file_duplicate_pairs": dict(overlaps),
              "limitation": "Official source split retained. Exact file overlap is recorded, not silently removed. This audit does not establish independence of near-duplicate or same-plant images."}
    write_json(output / "dataset_audit.json", result)
    return result, test_paths


def verify_run(run_dir, job, audit, test_paths, *, write=True, provenance=None):
    """Recompute metrics and inspect real CPU weights; never trains or evaluates images."""
    import math
    import numpy as np
    import torch
    from sklearn.metrics import f1_score

    run_dir = Path(run_dir)
    if provenance is None:
        checked_audit, checked_paths, provenance = verify_batch(run_dir.parent.parent)
        if checked_audit != audit or checked_paths != test_paths:
            raise ValueError("Run inputs differ from the verified dataset manifest")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    for key in ("model", "epochs", "batch_size", "img_size", "lr", "weight_decay",
                "label_smoothing", "seed", "warmup_epochs", "num_workers"):
        if config[key] != job[key]:
            raise ValueError(f"Config mismatch: {key}")
    if (config["no_pretrained"] != (not job["pretrained"])
            or config["weak_aug"] != (not job["strong_aug"])
            or config["balanced_sampling"] != job["balanced_sampling"]):
        raise ValueError("Initialisation or augmentation differs from frozen plan")
    if config.get("limit_batches") or config.get("resume") or config["run_name"] != job["id"] or run_dir.name != job["id"]:
        raise ValueError("Smoke/resumed/misidentified runs are not accepted as new formal runs")
    for key in ("model", "epochs", "img_size", "seed", "pretrained", "strong_aug", "balanced_sampling"):
        if summary[key] != job[key]:
            raise ValueError(f"Summary identity/protocol mismatch: {key}")
    if summary["family"] != MODEL_FAMILIES[job["model"]]:
        raise ValueError("Summary model family mismatch")
    with np.load(run_dir / "test_predictions.npz", allow_pickle=False) as arrays:
        y, probs, preds = arrays["labels"], arrays["probs"], arrays["preds"]
        classes = arrays["classes"].tolist()
    n = audit["counts"]["test"]
    if (classes != audit["classes"] or len(classes) != 38 or probs.shape != (n, 38)
            or y.shape != (n,) or preds.shape != (n,) or len(test_paths) != n or len(set(test_paths)) != n
            or not np.issubdtype(y.dtype, np.integer) or not np.issubdtype(preds.dtype, np.integer)):
        raise ValueError("Test sample identity/count, output channels or class order differs")
    if not np.isfinite(probs).all() or np.min(probs) < 0 or np.max(probs) > 1 or not np.allclose(probs.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError("Invalid test probabilities")
    expected_y = np.asarray([classes.index(path.split("/")[1]) for path in test_paths])
    if not np.array_equal(expected_y, y) or not np.array_equal(probs.argmax(1), preds):
        raise ValueError("Test path/label/prediction alignment failure")
    acc = float(np.mean(y == preds))
    f1 = float(f1_score(y, preds, labels=np.arange(38), average="macro", zero_division=0))
    for key, recomputed in (("test_acc", acc), ("test_macro_f1", f1)):
        if not math.isfinite(summary[key]) or abs(summary[key] - recomputed) > 5.1e-7:
            raise ValueError(f"Rounded summary metric mismatch: {key}")
    if not math.isfinite(summary["test_loss"]) or summary["test_loss"] < 0:
        raise ValueError("Invalid summary test loss")
    with (run_dir / "history.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "lr", "secs"]:
            raise ValueError("Unexpected training history columns")
        history = list(reader)
    if len(history) != job["epochs"] or [int(row["epoch"]) for row in history] != list(range(job["epochs"])):
        raise ValueError("Missing or repeated training epochs")
    for row in history:
        for key in ("train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1", "lr", "secs"):
            value = float(row[key])
            if not math.isfinite(value) or value < 0 or (key.endswith("acc") or key == "val_macro_f1") and value > 1:
                raise ValueError(f"Invalid history value: {key}")
    # Accuracy is an integer count / fixed validation size: recover it from the
    # six-decimal CSV, so genuine ties must select the first strictly-best epoch.
    n_val = audit["counts"]["val"]
    val_scores = [round(float(row["val_acc"]) * n_val) / n_val for row in history]
    if any(abs(score - float(row["val_acc"])) > 5.1e-7 for score, row in zip(val_scores, history)):
        raise ValueError("History validation accuracy is incompatible with the fixed split")
    best_epoch = max(range(len(history)), key=val_scores.__getitem__)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["classes"] != classes or checkpoint["args"] != config:
        raise ValueError("Checkpoint class order/config mismatch")
    if type(checkpoint["epoch"]) is not int or checkpoint["epoch"] != best_epoch:
        raise ValueError("Checkpoint not selected by first best validation accuracy")
    if not math.isfinite(checkpoint["val_acc"]) or abs(checkpoint["val_acc"] - val_scores[best_epoch]) > 1e-12:
        raise ValueError("Checkpoint validation metric differs from history")
    if not math.isfinite(summary["best_val_acc"]) or abs(checkpoint["val_acc"] - summary["best_val_acc"]) > 5.1e-7:
        raise ValueError("Checkpoint validation metric differs from summary")
    params_m = verify_checkpoint(checkpoint, job["model"], classes)
    if not math.isfinite(summary["params_m"]) or summary["params_m"] != round(params_m, 3):
        raise ValueError("Summary parameter count differs from actual architecture")
    paths_file = run_dir / "test_paths.json"
    if write:
        write_json(paths_file, test_paths)
    elif json.loads(paths_file.read_text(encoding="utf-8")) != test_paths:
        raise ValueError("Exported test paths differ from the manifest")
    artifacts = {name: digest(run_dir / name) for name in ("best.pt", "config.json", "summary.json", "history.csv", "test_predictions.npz", "test_paths.json")}
    report = {"schema_version": 2, "status": "passed", "test_acc": acc, "test_macro_f1": f1,
              "test_top3_acc": float(np.mean(np.any(np.argsort(-probs, axis=1, kind="stable")[:, :3] == y[:, None], axis=1))),
              "best_val_acc": checkpoint["val_acc"], "best_epoch": best_epoch, "params_m": params_m,
              "n_test": n, "epochs_verified": len(history), "dataset_manifest_sha256": audit["manifest_sha256"],
              "checkpoint_sha256": artifacts["best.pt"], "artifact_sha256": artifacts,
              "provenance": provenance, "job": job}
    if write:
        write_json(run_dir / "verification.json", report)
    return report


def main():
    started = time.monotonic()
    import numpy as np
    import torch
    import torchvision

    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("This batch requires Kaggle GPU; local/CPU training is disabled.")
    validate_batch(BATCH)
    torch.set_num_threads(2)
    output = Path("/kaggle/working") / BATCH["name"]
    if output.exists():
        raise FileExistsError(f"Refusing to retrain into an existing batch output: {output}")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "frozen_batch.json", BATCH)
    environment = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "torchvision": str(torchvision.__version__), "numpy": str(np.__version__),
                   "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    execution = {"status": "preparing", "batch": BATCH["name"], "environment": environment,
                 "source_revision": BATCH["source_revision"], "runs": [], "errors": []}
    write_json(output / "execution.json", execution)
    log(f"batch={BATCH['name']} jobs={len(BATCH['jobs'])} gpu={environment['gpu']}")
    temp_parent = "/kaggle/temp" if Path("/kaggle/temp").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="pv_model_suite_", dir=temp_parent) as temporary:
        root = Path(temporary)
        src = root / "src"
        for name in SOURCES:
            fetch(f"{RAW}/{BATCH['source_revision']}/ml/src/{name}", src / name)
        execution["source_sha256"] = {name: digest(src / name) for name in SOURCES}
        if execution["source_sha256"] != SOURCE_SHA256:
            raise ValueError("Downloaded source bytes differ from the reviewed pinned modules")
        dataset = BATCH["dataset"]
        parquet_hashes = {}
        for name in dataset["parquet_files"]:
            target = root / "raw" / Path(name).name
            fetch(f"https://huggingface.co/datasets/{dataset['repo_id']}/resolve/{dataset['revision']}/{name}", target)
            parquet_hashes[name] = digest(target)
        data_root = root / "plantvillage"
        environment_vars = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONUNBUFFERED="1")
        subprocess.run([sys.executable, "-u", str(src / "prepare_data.py"), "--raw-dir", str(root / "raw"),
                        "--out-dir", str(data_root), "--seed", str(dataset["split_seed"]),
                        "--val-ratio", str(dataset["validation_ratio"])], check=True, env=environment_vars, timeout=1800)
        audit, test_paths = dataset_manifest(data_root, output, dataset, parquet_hashes)
        execution["dataset_manifest_sha256"] = audit["manifest_sha256"]
        execution["status"] = "running"
        write_json(output / "execution.json", execution)
        runs = output / "runs"
        for job in BATCH["jobs"]:
            record = {"id": job["id"], "status": "running"}
            execution["runs"].append(record)
            write_json(output / "execution.json", execution)
            if time.monotonic() - started > 10.5 * 3600:
                record.update(status="deferred", error="Time budget guard before starting next model")
                execution["errors"].append(record.copy())
                continue
            command = [sys.executable, "-u", str(src / "train.py"), "--data-root", str(data_root),
                       "--out-dir", str(runs), "--run-name", job["id"], "--num-workers", "2"]
            for key in ("model", "epochs", "batch_size", "img_size", "lr", "weight_decay", "label_smoothing", "seed", "warmup_epochs"):
                command += ["--" + key.replace("_", "-"), str(job[key])]
            if not job["pretrained"]:
                command.append("--no-pretrained")
            log("START " + job["id"])
            t0 = time.monotonic()
            try:
                subprocess.run(command, check=True, cwd=str(src), env=environment_vars, timeout=3 * 3600)
                run_dir = runs / job["id"]
                verification = verify_run(run_dir, job, audit, test_paths)
                record.update(status="passed", verification=verification, seconds=round(time.monotonic() - t0, 2))
                # Only the redundant optimizer state at this exact owned path is removed.
                last = (run_dir / "last.pt").resolve()
                if last.name != "last.pt" or last.parent != run_dir.resolve() or not last.is_relative_to(output.resolve()):
                    raise ValueError("Unexpected optimizer-state cleanup path")
                if last.is_file():
                    last.unlink()
                log(f"PASS {job['id']} acc={verification['test_acc']:.6f}")
            except Exception as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
                execution["errors"].append(record.copy())
                log(f"FAIL {job['id']}: {exc}")
            write_json(output / "execution.json", execution)
    execution["status"] = "passed" if not execution["errors"] else "partial"
    execution["seconds"] = round(time.monotonic() - started, 2)
    write_json(output / "execution.json", execution)
    log(f"BATCH {execution['status']}: accepted {sum(r['status'] == 'passed' for r in execution['runs'])}/{len(BATCH['jobs'])}")


if __name__ == "__main__":
    main()
