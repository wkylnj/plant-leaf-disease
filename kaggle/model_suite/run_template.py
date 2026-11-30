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


def verify_run(run_dir, job, audit, test_paths):
    """Independent numpy/sklearn recomputation; never calls trainer.evaluate."""
    import numpy as np
    import torch
    from sklearn.metrics import f1_score

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    for key in ("model", "epochs", "batch_size", "img_size", "lr", "weight_decay",
                "label_smoothing", "seed", "warmup_epochs"):
        if config[key] != job[key]:
            raise ValueError(f"Config mismatch: {key}")
    if config["no_pretrained"] != (not job["pretrained"]) or config["weak_aug"] or config["balanced_sampling"]:
        raise ValueError("Initialisation or augmentation differs from frozen plan")
    if config.get("limit_batches") or config.get("resume"):
        raise ValueError("Smoke/resumed runs are not accepted as new formal runs")
    with np.load(run_dir / "test_predictions.npz", allow_pickle=False) as arrays:
        y, probs, preds = arrays["labels"], arrays["probs"], arrays["preds"]
        classes = arrays["classes"].tolist()
    n = audit["counts"]["test"]
    if classes != audit["classes"] or probs.shape != (n, len(classes)) or y.shape != (n,) or preds.shape != (n,):
        raise ValueError("Test sample count, output channels or class order differs")
    if not np.isfinite(probs).all() or np.min(probs) < 0 or np.max(probs) > 1 or not np.allclose(probs.sum(1), 1, atol=1e-5, rtol=0):
        raise ValueError("Invalid test probabilities")
    expected_y = np.asarray([classes.index(path.split("/")[1]) for path in test_paths])
    if not np.array_equal(expected_y, y) or not np.array_equal(probs.argmax(1), preds):
        raise ValueError("Test path/label/prediction alignment failure")
    acc = float(np.mean(y == preds))
    f1 = float(f1_score(y, preds, labels=np.arange(len(classes)), average="macro", zero_division=0))
    for key, recomputed in (("test_acc", acc), ("test_macro_f1", f1)):
        if abs(summary[key] - recomputed) > 5.1e-7:
            raise ValueError(f"Rounded summary metric mismatch: {key}")
    with (run_dir / "history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    if len(history) != job["epochs"] or [int(row["epoch"]) for row in history] != list(range(job["epochs"])):
        raise ValueError("Missing or repeated training epochs")
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    if checkpoint["classes"] != classes or checkpoint["args"] != config:
        raise ValueError("Checkpoint class order/config mismatch")
    if checkpoint["epoch"] != max(range(len(history)), key=lambda i: float(history[i]["val_acc"])):
        # CSV metrics are rounded; accept a tied first maximum only within 1e-6.
        if abs(float(history[checkpoint["epoch"]]["val_acc"]) - max(float(row["val_acc"]) for row in history)) > 1e-6:
            raise ValueError("Checkpoint not selected by validation accuracy")
    if abs(checkpoint["val_acc"] - summary["best_val_acc"]) > 5.1e-7:
        raise ValueError("Checkpoint validation metric differs from summary")
    report = {"status": "passed", "test_acc": acc, "test_macro_f1": f1,
              "test_top3_acc": float(np.mean(np.any(np.argsort(-probs, axis=1, kind="stable")[:, :3] == y[:, None], axis=1))),
              "n_test": n, "epochs_verified": len(history), "dataset_manifest_sha256": audit["manifest_sha256"],
              "checkpoint_sha256": digest(run_dir / "best.pt"), "job": job}
    write_json(run_dir / "verification.json", report)
    write_json(run_dir / "test_paths.json", test_paths)
    return report


def main():
    started = time.monotonic()
    import numpy as np
    import torch
    import torchvision

    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("This batch requires Kaggle GPU; local/CPU training is disabled.")
    if not re.fullmatch(r"[0-9a-f]{40}", BATCH["source_revision"]) or not BATCH["jobs"]:
        raise ValueError("Unpinned source revision or empty experiment batch")
    torch.set_num_threads(2)
    output = Path("/kaggle/working") / BATCH["name"]
    output.mkdir(parents=True, exist_ok=True)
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
