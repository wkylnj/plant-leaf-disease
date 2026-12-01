"""Independent verifier for the frozen PlantWild supervised five-fold results.

Usage: python -B scripts/verify_plantwild_cv.py RESULT_DIR [--out report.json]
       python -B scripts/verify_plantwild_cv.py SMOKE_DIR --allow-smoke

Uses numpy/sklearn only; never imports training/evaluation project modules.
Requires combined oof.csv, probabilities.npz, summary.json, folds.csv,
data_audit.json and classes.json. The reviewed expected_manifest.json must be
in RESULT_DIR, its parent, or this repository's ml/artifacts/plantwild_cv_protocol.
Its SHA256 is pinned below, and all 7453 raw audit records are checked against it.
Default mode requires exactly the frozen formal protocol, 7182 unique OOF rows
and five complete folds. --allow-smoke only relaxes formal size/protocol/source
checks, retaining alignment, deduplication, probability and metric checks.

Prints one compact JSON object containing checks/errors/recomputed. Any failed
check exits 1; success exits 0. Absolute tolerance is 1e-6 with no relative term.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

TOL = 1e-6
MANIFEST_CANONICAL_SHA256 = "5a1f0d191262aff50d225580161b419b0c4c83402958648490af54e4e01e17b5"
MANIFEST_BYTE_SHA256 = {
    "33b13d898c087ddc117a60f4096a9ec1818b47d2c58961587dce5bfe66903404",  # CRLF
    "3bf8f912d527cb618d70f38097a61e272c51050fd5f3892218ceca5109026b60",  # Git LF
}
SOURCE_CANONICAL_SHA256 = "8e06b02bd77cb36f86f0ccd3ab17e204294b8b78d17d476d35135a02d2eaac2b"
SOURCE_BYTE_SHA256 = {
    "db7b36146c91bd6b7470fbcd7ae4d6283ff8c0fbd6b4d2d29968afb55d01bd3c",
    "c1c1d95279b5ff351bcbb40e102928eea1e3619c859cf4f818bc76643aac11e4",
}
# Pin provenance by architecture and arm; a well-formed but unreviewed digest
# must never authenticate a run, including random-initialisation controls.
CHECKPOINT_SHA256 = "4931e6761a8d24caa8dc817c59d030fd2f04d13041c8c2d165268ddd09609a59"
TRAINING_SCRIPT_SHA256 = "afb2e9f651e35b3d1c06bce6f82efede36445c281e191d5bace9eb6df78057bd"
LEGACY_SCRATCH_SCRIPT_SHA256 = "298223218494f501eb42569b7c4fc67816de3491d3344b358baa1ff850df2857"
# Reviewed commit 5230f0d2a37d244367566395c57574fba0251565, actual Git-LF bytes.
RESNET_PROTOCOL_SCRIPT_SHA256 = "f160a1c657cb950241c3b47248da42988ef81082700cf290bc37a89966159ccd"
MODEL_PROVENANCE = {
    "swin_t": {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "pv_scripts": {TRAINING_SCRIPT_SHA256, RESNET_PROTOCOL_SCRIPT_SHA256},
        "scratch_scripts": {LEGACY_SCRATCH_SCRIPT_SHA256, RESNET_PROTOCOL_SCRIPT_SHA256},
    },
    "resnet18": {
        "checkpoint_sha256": "828087b7184c1034b960b683946e255776583a6182f003f62ee22041335e51b9",
        "pv_scripts": {RESNET_PROTOCOL_SCRIPT_SHA256},
        "scratch_scripts": {RESNET_PROTOCOL_SCRIPT_SHA256},
    },
}
FORMAL_FOLD_SIZES = [1435, 1437, 1434, 1438, 1438]
CLASSES = [
    "00_Apple_Apple_scab", "01_Apple_Black_rot", "02_Apple_Cedar_apple_rust",
    "03_Apple_healthy", "04_Blueberry_healthy",
    "05_Cherry_including_sour_Powdery_mildew", "06_Cherry_including_sour_healthy",
    "07_Corn_maize_Cercospora_leaf_spot_Gray_leaf_spot", "08_Corn_maize_Common_rust",
    "09_Corn_maize_Northern_Leaf_Blight", "10_Corn_maize_healthy", "11_Grape_Black_rot",
    "12_Grape_Esca_Black_Measles", "13_Grape_Leaf_blight_Isariopsis_Leaf_Spot",
    "14_Grape_healthy", "15_Orange_Haunglongbing_Citrus_greening", "16_Peach_Bacterial_spot",
    "17_Peach_healthy", "18_Pepper_bell_Bacterial_spot", "19_Pepper_bell_healthy",
    "20_Potato_Early_blight", "21_Potato_Late_blight", "22_Potato_healthy",
    "23_Raspberry_healthy", "24_Soybean_healthy", "25_Squash_Powdery_mildew",
    "26_Strawberry_Leaf_scorch", "27_Strawberry_healthy", "28_Tomato_Bacterial_spot",
    "29_Tomato_Early_blight", "30_Tomato_Late_blight", "31_Tomato_Leaf_Mold",
    "32_Tomato_Septoria_leaf_spot", "33_Tomato_Spider_mites_Two_spotted_spider_mite",
    "34_Tomato_Target_Spot", "35_Tomato_Tomato_Yellow_Leaf_Curl_Virus",
    "36_Tomato_Tomato_mosaic_virus", "37_Tomato_healthy",
]
METRICS = ("top1_acc", "top3_acc", "macro_f1", "crop_acc", "mean_conf")
ROW_FIELDS = ("relative_path", "sample_id", "pixel_sha256", "fold", "true_index", "true_class", "healthy")
OOF_FIELDS = ROW_FIELDS + ("zs_pred", "zs_conf", "zs_top3", "ft_pred", "ft_conf", "ft_top3")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"{Path(path).name}: absent or duplicate header")
        require(set(fields) <= set(reader.fieldnames), f"{Path(path).name}: required columns missing")
        return list(reader)


def crop_of_class(name):
    # Independent crop parsing: strip numeric index, then match one of 14 crops.
    body = name.split("_", 1)[1]
    for crop in ("Cherry_including_sour", "Corn_maize", "Pepper_bell", "Apple", "Blueberry",
                 "Grape", "Orange", "Peach", "Potato", "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato"):
        if body.startswith(crop + "_"):
            return crop
    raise ValueError(f"Unrecognised crop in {name}")


CROPS = np.asarray([crop_of_class(name) for name in CLASSES])
HEALTHY = np.asarray(["healthy" in name.lower() for name in CLASSES])


def basic_metrics(probs, y):
    n = len(y)
    if not n:
        return {"n": 0, "correct": 0, "crop_correct": 0,
                **{key: None for key in METRICS}, "true_class_indices": []}
    order = np.argsort(-probs, axis=1, kind="stable")[:, :3]
    pred = order[:, 0]
    correct = int(np.count_nonzero(pred == y))
    crop_correct = int(np.count_nonzero(CROPS[pred] == CROPS[y]))
    return {
        "n": n, "correct": correct, "crop_correct": crop_correct,
        "top1_acc": correct / n,
        "top3_acc": float(np.mean(np.any(order == y[:, None], axis=1))),
        "macro_f1": float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0)),
        "crop_acc": crop_correct / n,
        "mean_conf": float(probs[np.arange(n), pred].astype(np.float64).mean()),
        "true_class_indices": np.unique(y).tolist(),
    }


def metrics(probs, y):
    result = basic_metrics(probs, y)
    mask = HEALTHY[y]
    result["healthy"] = basic_metrics(probs[mask], y[mask])
    result["diseased"] = basic_metrics(probs[~mask], y[~mask])
    return result


def fold_stats(values):
    means, stds = {}, {}
    for metric in METRICS:
        data = [row[metric] for row in values if row[metric] is not None]
        means[metric] = float(np.mean(data)) if data else None
        stds[metric] = float(np.std(data, ddof=1)) if len(data) > 1 else 0.0 if data else None
    for group in ("healthy", "diseased"):
        means[group], stds[group] = fold_stats_groups([v[group] for v in values])
    return means, stds


def fold_stats_groups(values):
    means, stds = {}, {}
    for metric in METRICS:
        data = [row[metric] for row in values if row[metric] is not None]
        means[metric] = float(np.mean(data)) if data else None
        stds[metric] = float(np.std(data, ddof=1)) if len(data) > 1 else 0.0 if data else None
    return means, stds


def delta(ft, zs):
    result = {key: ft[key] - zs[key] if ft[key] is not None and zs[key] is not None else None for key in METRICS}
    for group in ("healthy", "diseased"):
        if group in ft:
            result[group] = delta(ft[group], zs[group])
    return result


def compare(actual, expected, label):
    """Compare every independently recomputed field, including group counts."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"{label}: expected object")
        for key, value in expected.items():
            require(key in actual, f"{label}.{key}: missing")
            compare(actual[key], value, f"{label}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"{label}: list length/type mismatch")
        for index, (reported, value) in enumerate(zip(actual, expected)):
            compare(reported, value, f"{label}[{index}]")
    elif expected is None:
        require(actual is None, f"{label}: expected null, got {actual}")
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)) and not isinstance(actual, bool)
                and math.isfinite(actual) and abs(actual - expected) <= TOL,
                f"{label}: reported={actual}, recomputed={expected}, tolerance={TOL}")
    else:
        require(actual == expected, f"{label}: reported={actual}, recomputed={expected}")


def verify(result_dir, allow_smoke=False):
    root = Path(result_dir).resolve()
    report = {"checks": {}, "errors": [], "recomputed": {}}

    def check(name, function):
        try:
            value = function()
            report["checks"][name] = True
            return value
        except Exception as exc:
            report["checks"][name] = False
            report["errors"].append(f"{name}: {type(exc).__name__}: {exc}")
            return None

    def load():
        summary = read_json(root / "summary.json")
        audit = read_json(root / "data_audit.json")
        folds = read_csv(root / "folds.csv", ROW_FIELDS)
        oof = read_csv(root / "oof.csv", OOF_FIELDS)
        classes = read_json(root / "classes.json")
        with np.load(root / "probabilities.npz", allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        return summary, audit, folds, oof, classes, arrays

    loaded = check("read_artifacts", load)
    if loaded is None:
        return report
    summary, audit, folds, oof, classes, arrays = loaded

    def class_order():
        require(classes == CLASSES == summary["classes"] == audit["classes"] == arrays["classes"].tolist(),
                "Class order differs from the 38 reviewed PV output channels")
        require(summary["config"]["head_classes"] == 38, "head_classes must be 38")
    check("38_class_order", class_order)

    def artifact_hashes():
        for key, name in (("data_audit_sha256", "data_audit.json"), ("folds_csv_sha256", "folds.csv"),
                          ("classes_json_sha256", "classes.json")):
            require(summary["hashes"][key] == sha256_file(root / name), f"{name}: SHA256 mismatch")
        require(summary["hashes"]["pixel_hash_algorithm"] == audit["pixel_hash_algorithm"] == "sha256_rgb_v1",
                "Unexpected pixel hash algorithm")
        model = summary["model"]
        require(model in MODEL_PROVENANCE, f"Unreviewed model: {model}")
        is_scratch = summary["experiment"] == "scratch_control"
        require(summary["experiment"] in ("scratch_control", "supervised_domain_adaptation"),
                "Unreviewed experiment")
        provenance = MODEL_PROVENANCE[model]
        arm = "scratch" if is_scratch else "pv"
        script_hash = summary["hashes"]["script_sha256"]
        require(script_hash in provenance[arm + "_scripts"],
                f"Unreviewed training script hash for {model}/{arm}")
        source = summary["source_checkpoint"]
        if is_scratch:
            compare(source, {"dataset": "none", "init": "torchvision default", "name": None,
                             "run_name": None, "sha256": None, "epoch": None, "pv_val_acc": None},
                    "source_checkpoint")
        else:
            require(source["dataset"] == "PlantVillage"
                    and source["sha256"] == provenance["checkpoint_sha256"],
                    f"Unexpected PV checkpoint for {model}")
        report["recomputed"]["provenance"] = {
            "model": model, "init": arm, "head_classes": summary["config"]["head_classes"],
            "script_sha256": script_hash, "checkpoint_sha256": source["sha256"],
        }
    check("artifact_hashes", artifact_hashes)

    def frozen_file(name, canonical_sha, byte_hashes):
        candidates = (root / name, root.parent / name,
                      Path(__file__).resolve().parents[1] / "ml/artifacts/plantwild_cv_protocol" / name)
        path = next((p for p in candidates if p.is_file()), None)
        require(path is not None, f"Reviewed {name} is unavailable")
        data = read_json(path)
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        require(hashlib.sha256(encoded).hexdigest() == canonical_sha, f"{name}: frozen semantic SHA256 differs")
        require(sha256_file(path) in byte_hashes, f"{name}: unknown byte SHA256 (only reviewed CRLF/LF accepted)")
        return data

    def manifest():
        frozen = frozen_file("expected_manifest.json", MANIFEST_CANONICAL_SHA256, MANIFEST_BYTE_SHA256)
        wanted = frozen["items"]
        require(frozen["n"] == len(wanted) == 7453, "Manifest must contain 7453 raw mapped files")
        by_path = {r["relative_path"]: r for r in wanted}
        actual = {r["relative_path"]: r for r in audit["items"]}
        require(len(by_path) == len(actual) == len(audit["items"]) == 7453 and by_path.keys() == actual.keys(),
                "Raw audit paths differ from frozen manifest")
        for relative, expected in by_path.items():
            row = actual[relative]
            require(expected["file_sha256"] == row["file_sha256"] == row["sample_id"], f"Raw file hash mismatch: {relative}")
            require(expected["pixel_sha256"] == row["pixel_sha256"], f"Raw pixel hash mismatch: {relative}")
            label = CLASSES.index(relative.split("/", 1)[0])
            require(row["true_index"] == label and row["true_class"] == CLASSES[label], f"Raw label mismatch: {relative}")
            require(row["healthy"] == int(HEALTHY[label]), f"Raw healthy flag mismatch: {relative}")
        reported = summary["expected_manifest_check"]
        full = audit["expected_manifest"]
        # The summary intentionally carries only the headline fields; compare the
        # shared subset and take the mismatch lists from the full audit record.
        require(all(full.get(k) == v for k, v in reported.items()),
                "Summary/audit manifest check differs")
        for info in (reported, full):
            if not allow_smoke or info.get("enabled"):
                require(info.get("enabled") is True and info.get("matched") is True
                        and info.get("file_sha256") in MANIFEST_BYTE_SHA256
                        and info.get("n_expected") == 7453, "Reported manifest check is absent or inconsistent")
        require(all(full.get(k) == [] for k in ("missing", "unexpected", "hash_mismatches")),
                "Reported manifest mismatches are nonempty")
        report["recomputed"]["manifest_canonical_sha256"] = MANIFEST_CANONICAL_SHA256
    check("frozen_manifest", manifest)

    def protocol():
        is_scratch = summary["experiment"] == "scratch_control"
        expected_experiment = "scratch_control" if is_scratch else "supervised_domain_adaptation"
        require(summary["experiment"] == expected_experiment and summary["dataset"] == "PlantWild v1 mapped subset"
                and summary["model"] in MODEL_PROVENANCE and summary["status"] == "completed", "Wrong experiment/model/status")
        require(summary["config"]["folds"] == 5, "Data split must have five folds")
        require(summary["n"] == summary["n_oof"] == len(oof), "Reported OOF sample count mismatch")
        require(summary["n_available"] == len(folds) == audit["n_retained"], "Retained dataset count mismatch")
        if not allow_smoke:
            require(summary.get("is_smoke") is False and summary.get("smoke_reasons") == [], "Smoke result rejected")
            require(summary["folds_ran"] == 5 and summary["fold_indices_ran"] == list(range(5)), "Incomplete five-fold evaluation")
            require(summary["n"] == summary["n_available"] == 7182, "Formal result must contain 7182 OOF samples")
            fixed = {"folds": 5, "epochs": 4, "batch_size": 64, "img_size": 224, "backbone_lr": 1e-4,
                     "head_lr": 1e-3, "weight_decay": 1e-4, "label_smoothing": 0.1, "seed": 42,
                     "folds_to_run": 0, "limit_per_class": 0, "limit_batches": 0,
                     "optimizer": "AdamW", "scheduler": "CosineAnnealingLR per epoch",
                     "cosine_eta_min": 1e-4 * 0.01,
                     "train_transform": "build_transforms(img_size, train=True, strong=False)",
                     "val_transform": "build_transforms(img_size, train=False)",
                     "fold_seed": "seed + zero-based fold index",
                     "selection": "Fixed final epoch; no early stopping or validation tuning",
                     "deterministic_algorithms": True}
            for key, value in fixed.items():
                require(summary["config"][key] == value, f"Nonstandard config: {key}")
            require(summary["config"].get("init", "pv") == ("scratch" if is_scratch else "pv"),
                    "Init mode does not match the declared experiment")
            require(summary["epochs_ran"] == 4, "Final model must be evaluated after four epochs")
            frozen_source = frozen_file("source_overlap_hashes.json", SOURCE_CANONICAL_SHA256, SOURCE_BYTE_SHA256)
            reported = summary["source_overlap_check"]
            full = audit["source_hashes"]
            # As with the manifest check, the summary keeps only headline fields and
            # drops "provenance"; compare the shared subset, then check the full record.
            require(all(full.get(k) == v for k, v in reported.items()),
                    "Summary/audit source-overlap check differs")
            for info in (reported, full):
                require(info.get("enabled") is True and info.get("file_sha256") in SOURCE_BYTE_SHA256
                        and info.get("n_hashes") == 0, "Frozen source-overlap audit missing or inconsistent")
            require(full.get("provenance") == frozen_source["provenance"]
                    and reported.get("pixel_hash_algorithm") == frozen_source["pixel_hash_algorithm"],
                    "Source-overlap provenance differs from the frozen scan")
    check("formal_protocol" if not allow_smoke else "allow_smoke_protocol", protocol)

    def dataset_and_split():
        require(audit["n_scanned_mapped"] == len(audit["items"]) == 7453
                and audit["n_retained_before_smoke_limit"] == 7182, "Wrong raw/clean dataset count")
        statuses = Counter(r["status"] for r in audit["items"])
        require(dict(statuses) == audit["status_counts"], "Audit exclusion counts disagree with records")
        require(statuses["cross_label_duplicate"] == 248 and statuses["same_label_duplicate"] == 23,
                "Unexpected exact-duplicate exclusion counts")
        require(audit["source_overlap_matches"] == 0, "Unexpected source-domain overlap")
        retained = {r["relative_path"]: r for r in audit["items"] if r["status"] == "retained"}
        require(len(retained) == len(folds) == statuses["retained"], "Retained audit/fold membership mismatch")
        for key in ("relative_path", "sample_id", "pixel_sha256"):
            require(len({r[key] for r in folds}) == len(folds), f"Duplicate {key} in folds.csv")
        for row in folds:
            reference = retained.get(row["relative_path"])
            require(reference is not None, "folds.csv contains an excluded image")
            for key in ROW_FIELDS:
                expected = reference[key]
                require(row[key] == str(expected), f"folds.csv/audit {key} mismatch at {row['relative_path']}")
            require(0 <= int(row["true_index"]) < 38 and row["true_class"] == CLASSES[int(row["true_index"])], "Invalid fold class")
            require(int(row["healthy"]) == int(HEALTHY[int(row["true_index"])]), "Invalid healthy flag")
            require(re.fullmatch(r"[0-9a-f]{64}", row["sample_id"]) and re.fullmatch(r"[0-9a-f]{64}", row["pixel_sha256"]), "Invalid hash format")
        labels = Counter(r["true_class"] for r in folds)
        require(len(labels) == 32 and all(labels.get(c, 0) == n for c, n in audit["per_class_retained"].items()), "Retained class counts mismatch")
        require(dict(summary["data"]["status_counts"]) == dict(statuses)
                and summary["data"]["per_class_retained"] == audit["per_class_retained"], "Summary/audit class or exclusion counts differ")
        for fold in range(5):
            train = [r for r in folds if int(r["fold"]) != fold]
            val = [r for r in folds if int(r["fold"]) == fold]
            for key in ("sample_id", "pixel_sha256"):
                require({r[key] for r in train}.isdisjoint(r[key] for r in val), f"Fold {fold} train/val {key} leakage")
            plan = next(p for p in summary["fold_plan"] if p["fold"] == fold)
            compare(plan, {"n_train": len(train), "n_val": len(val),
                           "n_train_classes": len({r['true_index'] for r in train}),
                           "n_val_classes": len({r['true_index'] for r in val})}, f"fold_plan[{fold}]")
        fold_counts = Counter(int(r["fold"]) for r in folds)
        require(set(fold_counts) == set(range(5)), "folds.csv does not cover exactly folds 0..4")
        if not allow_smoke:
            require([fold_counts[f] for f in range(5)] == FORMAL_FOLD_SIZES, "Frozen validation fold sizes differ")
            require(min(labels.values()) >= 5 and len(labels) == 32, "Missing or undersized true class")
        report["recomputed"]["data"] = {"raw_n": 7453, "retained_n": len(folds), "oof_n": len(oof),
                                           "n_classes": len(labels), "fold_sizes": [fold_counts[f] for f in range(5)]}
    check("dataset_and_train_val_disjoint", dataset_and_split)

    def alignment():
        require(len(oof) > 0, "OOF must not be empty")
        for key in ("relative_path", "sample_id", "pixel_sha256"):
            require(len({r[key] for r in oof}) == len(oof), f"Duplicate {key} in oof.csv")
        fold_by_path = {row["relative_path"]: row for row in folds}
        for row in oof:
            reference = fold_by_path.get(row["relative_path"])
            require(reference is not None, "OOF image absent from folds.csv")
            require(all(row[k] == reference[k] for k in ROW_FIELDS),
                    f"OOF/folds metadata mismatch: {row['relative_path']}")
        ran = sorted({int(row["fold"]) for row in oof})
        require(summary["fold_indices_ran"] == ran and summary["folds_ran"] == len(ran), "Observed fold coverage differs from summary")
        expected_order = [row["relative_path"] for fold in ran for row in folds if int(row["fold"]) == fold]
        require([row["relative_path"] for row in oof] == expected_order,
                "OOF is incomplete or differs from fold/loader order")
        for key in ("relative_path", "sample_id", "pixel_sha256", "fold", "true_index"):
            require(arrays[key].shape == (len(oof),), f"NPZ {key}: expected vector of OOF length")
            if key in ("fold", "true_index"):
                require(arrays[key].dtype.kind in "iu", f"NPZ {key}: expected integer labels")
                expected = np.asarray([int(row[key]) for row in oof], dtype=np.int64)
            else:
                expected = np.asarray([row[key] for row in oof])
            require(np.array_equal(arrays[key], expected), f"NPZ/CSV row alignment differs: {key}")
        require(np.all((arrays["true_index"] >= 0) & (arrays["true_index"] < 38)), "True class index out of range")
        return ran
    ran = check("oof_npz_csv_alignment", alignment)

    def probabilities_and_predictions():
        # The scratch control has no zero-shot stage, so only "ft" exists there.
        prefixes = ("ft",) if summary["experiment"] == "scratch_control" else ("zs", "ft")
        if summary["experiment"] == "scratch_control":
            require("zs_probs" not in arrays,
                    "Scratch control must not carry zero-shot probabilities")
            require(summary["zeroshot"] is None and summary["paired_delta"] is None,
                    "Scratch control must not report a zero-shot baseline or paired delta")
        for prefix in prefixes:
            probs = arrays[prefix + "_probs"]
            require(probs.shape == (len(oof), 38) and probs.dtype.kind == "f", f"{prefix}: expected floating N x 38 probabilities")
            require(np.all(np.isfinite(probs)) and np.all(probs >= 0) and np.all(probs <= 1 + TOL),
                    f"{prefix}: probabilities must be finite, nonnegative and at most one")
            error = float(np.max(np.abs(probs.astype(np.float64).sum(axis=1) - 1)))
            require(error <= TOL, f"{prefix}: probability rows do not sum to one (max error {error})")
            top3 = np.argsort(-probs, axis=1, kind="stable")[:, :3]
            pred = top3[:, 0]
            require(np.array_equal(np.asarray([int(row[prefix + '_pred']) for row in oof]), pred),
                    f"{prefix}: CSV pred differs from NPZ argmax")
            conf = np.asarray([float(row[prefix + "_conf"]) for row in oof])
            expected_conf = probs[np.arange(len(oof)), pred].astype(np.float64)
            require(np.all(np.isfinite(conf)) and np.all(np.abs(conf - expected_conf) <= TOL),
                    f"{prefix}: CSV conf differs from NPZ max probability")
            expected_top3 = [";".join(map(str, indices)) for indices in top3]
            require([row[prefix + "_top3"] for row in oof] == expected_top3,
                    f"{prefix}: CSV top3 differs from stable descending NPZ order")
    probs_valid = check("probabilities_and_csv_predictions", probabilities_and_predictions)

    def recompute():
        require(ran is not None and report["checks"].get("probabilities_and_csv_predictions"),
                "Metric recomputation requires valid row alignment and probabilities")
        y = arrays["true_index"].astype(np.int64)
        fold_index = arrays["fold"]
        require(allow_smoke or len(np.unique(y)) == 32, "Formal OOF must contain 32 true classes")
        computed = {}
        arms = (("ft", "finetuned"),) if summary["experiment"] == "scratch_control" else (("zs", "zeroshot"), ("ft", "finetuned"))
        for prefix, name in arms:
            probs = arrays[prefix + "_probs"]
            per_fold = [{"fold": fold, **metrics(probs[fold_index == fold], y[fold_index == fold])} for fold in ran]
            means, stds = fold_stats(per_fold)
            computed[name] = {"per_fold": per_fold, "fold_mean": means, "fold_std": stds,
                              "std_ddof": 1, "overall_oof": metrics(probs, y)}
        if "zeroshot" in computed:
            diffs = [{"fold": fold, **delta(ft, zs)} for fold, ft, zs in
                     zip(ran, computed["finetuned"]["per_fold"], computed["zeroshot"]["per_fold"])]
            means, stds = fold_stats(diffs)
            computed["paired_delta"] = {
                "direction": "finetuned minus zeroshot on identical held-out samples",
                "per_fold": diffs, "fold_mean": means, "fold_std": stds, "std_ddof": 1,
                "folds_better_top1": sum(row["top1_acc"] > 0 for row in diffs), "n_folds": len(ran),
                "overall_oof": delta(computed["finetuned"]["overall_oof"], computed["zeroshot"]["overall_oof"]),
            }
        # Retain small independent results, even when a reported metric fails.
        report["recomputed"].update(computed)
        for name, value in computed.items():
            compare(summary[name], value, name)
        training = summary["training_folds"]
        require([row["fold"] for row in training] == ran, "Training fold coverage differs")
        for index, fold in enumerate(ran):
            record = training[index]
            for name in computed:
                if name == "paired_delta":
                    continue
                values = {key: value for key, value in computed[name]["per_fold"][index].items() if key != "fold"}
                compare(record[name], values, f"training_folds[{fold}].{name}")
            compare(record, {"seed": summary["config"]["seed"] + fold,
                             "n_train": len(folds) - int(np.count_nonzero(fold_index == fold)),
                             "n_val": int(np.count_nonzero(fold_index == fold)),
                             "epochs_ran": summary["config"]["epochs"]}, f"training_folds[{fold}]")
    check("independent_metrics_and_paired_delta", recompute)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", type=Path, help="Directory containing combined PlantWild result artifacts")
    parser.add_argument("--out", type=Path, help="Also write the compact verification JSON here")
    parser.add_argument("--allow-smoke", action="store_true", help="Test existing smoke only; relax formal protocol/size checks")
    args = parser.parse_args(argv)
    report = verify(args.result_dir, allow_smoke=args.allow_smoke)
    if args.out:
        try:
            target = args.out.resolve()
            reserved = {"summary.json", "data_audit.json", "folds.csv", "oof.csv", "probabilities.npz", "classes.json"}
            require(not (target.parent == args.result_dir.resolve() and target.name in reserved), "--out must not overwrite a result artifact")
            require(not target.exists(), "--out must be a new file")
            with target.open("x", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        except Exception as exc:
            report["checks"]["write_report"] = False
            report["errors"].append(f"write_report: {type(exc).__name__}: {exc}")
    print(json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False), flush=True)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
