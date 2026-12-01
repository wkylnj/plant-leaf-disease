"""M-11: compare PlantWild supervised adaptation from PlantVillage weights vs random init.

Both runs use the same reviewed architecture (Swin-T or ResNet18), 38-class head,
folds, epochs, optimiser and data. Initialisation is the experimental difference.
Each arm must independently pass verify_plantwild_cv.py's frozen formal protocol,
provenance, audit, probability, identity and reported-metric checks before pairing.
This module additionally recomputes comparison metrics without training imports.

Usage:
    python -B scripts/compare_plantwild_init.py PV_RUN_DIR SCRATCH_RUN_DIR --out report.json

The PV run must contain zs_probs; the scratch run has no zero-shot stage.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

try:  # Support both the historical script CLI and package/module imports.
    from . import verify_plantwild_cv as verifier
except ImportError:
    import verify_plantwild_cv as verifier

TOL = verifier.TOL
METRICS = ("top1_acc", "top3_acc", "macro_f1", "crop_top1_acc", "mean_confidence")
SUMMARY_METRICS = {"crop_top1_acc": "crop_acc", "mean_confidence": "mean_conf"}


def fail(message):
    raise SystemExit(f"ERROR: {message}")


def require(condition, message):
    if not condition:
        fail(message)


def read_csv(path: Path) -> list[dict]:
    import csv

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"{path.name}: absent or duplicate header")
        require(set(verifier.ROW_FIELDS) <= set(reader.fieldnames), f"{path.name}: identity columns missing")
        return list(reader)


def load_run(run_dir: Path) -> dict:
    verification = verifier.verify(run_dir)
    require(not verification["errors"] and verification["checks"]
            and all(verification["checks"].values()),
            f"{run_dir}: independent verification failed: {'; '.join(verification['errors'])}")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8-sig"))
    with np.load(run_dir / "probabilities.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    return {"dir": run_dir, "summary": summary, "arrays": arrays,
            "oof": read_csv(run_dir / "oof.csv"), "folds": read_csv(run_dir / "folds.csv"),
            "verification": verification}


def metrics_from_probs(probs: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    require(len(y) > 0, "cannot compare an empty evaluated set")
    order = np.argsort(-probs, axis=1, kind="stable")
    top1 = order[:, 0]
    top3 = order[:, :3]
    present = sorted(set(int(v) for v in y))
    f1s = []
    for cls in present:
        tp = int(np.sum((top1 == cls) & (y == cls)))
        fp = int(np.sum((top1 == cls) & (y != cls)))
        fn = int(np.sum((top1 != cls) & (y == cls)))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    crops = np.asarray([verifier.crop_of_class(name) for name in classes])
    correct = int(np.count_nonzero(top1 == y))
    crop_correct = int(np.count_nonzero(crops[top1] == crops[y]))
    conf = probs[np.arange(len(y)), top1].astype(np.float64)
    return {
        "top1_acc": correct / len(y),
        "top3_acc": float(np.mean(np.any(top3 == y[:, None], axis=1))),
        "macro_f1": float(np.mean(f1s)),
        "crop_top1_acc": crop_correct / len(y),
        "mean_confidence": float(np.mean(conf)),
        "n": int(len(y)), "correct": correct, "crop_correct": crop_correct,
        "n_classes_present": len(present),
    }


def crosscheck_metrics(actual: dict, run: dict, location: str, fold=None, group=None):
    """Tie the comparison's numpy F1/counts to each summary and sklearn verifier."""
    summary = run["summary"]["finetuned"]
    independent = run["verification"]["recomputed"]["finetuned"]
    for source_name, source in (("summary", summary), ("independent", independent)):
        expected = (source["overall_oof"] if fold is None else
                    next(row for row in source["per_fold"] if row["fold"] == fold))
        if group is not None:
            expected = expected[group]
        label = f"{run['dir']} {source_name}.{location}"
        for key in ("n", "correct", "crop_correct"):
            require(actual[key] == expected[key], f"{label}: {key} differs")
        require(actual["n_classes_present"] == len(expected["true_class_indices"]),
                f"{label}: number of true classes differs")
        for key in METRICS:
            reported = expected[SUMMARY_METRICS.get(key, key)]
            require(isinstance(reported, (int, float)) and not isinstance(reported, bool)
                    and math.isfinite(reported) and abs(actual[key] - reported) <= TOL,
                    f"{label}: {key} differs from comparison recomputation")


def align_runs(pv: dict, scratch: dict):
    """Require the same architecture, complete protocol, data and paired identities."""
    pv_summary, sc_summary = pv["summary"], scratch["summary"]
    require(pv_summary["model"] == sc_summary["model"], "model differs between runs")
    require(pv_summary["config"]["head_classes"] == sc_summary["config"]["head_classes"] == 38,
            "head_classes differs between runs or is not 38")
    # Historical PV runs predate --init; absence means PV, never scratch.
    pv_config, sc_config = dict(pv_summary["config"]), dict(sc_summary["config"])
    require(pv_config.pop("init", "pv") == "pv", "first run is not --init pv")
    require(sc_config.pop("init", None) == "scratch", "second run is not --init scratch")
    require(pv_config == sc_config, "config differs between runs beyond initialisation")
    require(pv_summary["experiment"] == "supervised_domain_adaptation",
            "first run is not the supervised-adaptation experiment")
    require(sc_summary["experiment"] == "scratch_control", "second run is not the scratch control")
    for key in ("dataset", "classes", "n", "n_oof", "n_available", "folds_ran", "fold_indices_ran",
                "epochs_ran", "fold_plan", "data", "expected_manifest_check", "source_overlap_check"):
        require(pv_summary[key] == sc_summary[key], f"summary differs between runs: {key}")
    for key in ("pixel_hash_algorithm", "data_audit_sha256", "folds_csv_sha256", "classes_json_sha256"):
        require(pv_summary["hashes"][key] == sc_summary["hashes"][key], f"data artifact hash differs: {key}")
    # CSV identity includes raw-file hash, RGB hash, true class and healthy flag.
    # Full folds.csv is checked as well as the observed OOF loader ordering.
    for artifact in ("folds", "oof"):
        require(len(pv[artifact]) == len(scratch[artifact]), f"{artifact}: sample counts differ")
        for index, (a, b) in enumerate(zip(pv[artifact], scratch[artifact])):
            for key in verifier.ROW_FIELDS:
                require(a[key] == b[key], f"{artifact} row {index}: identity differs: {key}")
    for key in ("classes", "relative_path", "sample_id", "pixel_sha256", "fold", "true_index"):
        require(np.array_equal(pv["arrays"][key], scratch["arrays"][key]), f"NPZ identity differs: {key}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="M-11 pretraining vs random-init comparison")
    parser.add_argument("pv_dir", type=Path, help="PlantWild CV run from PlantVillage weights")
    parser.add_argument("scratch_dir", type=Path, help="PlantWild CV run from random init")
    parser.add_argument("--out", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args(argv)

    if args.out.exists():
        fail(f"--out must be a new file: {args.out}")

    pv, scratch = load_run(args.pv_dir), load_run(args.scratch_dir)
    align_runs(pv, scratch)
    classes = pv["arrays"]["classes"].tolist()
    y = pv["arrays"]["true_index"].astype(np.int64)
    folds = pv["arrays"]["fold"]
    pv_ft = pv["arrays"]["ft_probs"].astype(np.float64)
    sc_ft = scratch["arrays"]["ft_probs"].astype(np.float64)
    require(pv_ft.shape == sc_ft.shape == (len(y), len(classes)), "probability shapes differ")
    for name, probs in (("pv", pv_ft), ("scratch", sc_ft)):
        require(np.isfinite(probs).all() and np.all(probs >= 0) and np.all(probs <= 1 + TOL),
                f"{name}: invalid probabilities")
        require(np.max(np.abs(probs.sum(axis=1) - 1)) <= TOL, f"{name}: unnormalised probabilities")

    pv_all = metrics_from_probs(pv_ft, y, classes)
    sc_all = metrics_from_probs(sc_ft, y, classes)
    crosscheck_metrics(pv_all, pv, "overall_oof")
    crosscheck_metrics(sc_all, scratch, "overall_oof")

    healthy = np.asarray(["healthy" in classes[int(v)].lower() for v in y])
    per_fold = []
    for fold in sorted(set(int(v) for v in folds)):
        mask = folds == fold
        pv_m = metrics_from_probs(pv_ft[mask], y[mask], classes)
        sc_m = metrics_from_probs(sc_ft[mask], y[mask], classes)
        for run, computed, probs in ((pv, pv_m, pv_ft), (scratch, sc_m, sc_ft)):
            crosscheck_metrics(computed, run, f"per_fold[{fold}]", fold=fold)
            for group, group_mask in (("healthy", healthy), ("diseased", ~healthy)):
                subset = mask & group_mask
                if subset.any():
                    group_metrics = metrics_from_probs(probs[subset], y[subset], classes)
                    crosscheck_metrics(group_metrics, run, f"per_fold[{fold}].{group}", fold=fold, group=group)
        per_fold.append({
            "fold": fold, "n": int(mask.sum()),
            "pv_top1": pv_m["top1_acc"], "scratch_top1": sc_m["top1_acc"],
            "delta_top1": pv_m["top1_acc"] - sc_m["top1_acc"],
            "pv_top3": pv_m["top3_acc"], "scratch_top3": sc_m["top3_acc"],
            "pv_macro_f1": pv_m["macro_f1"], "scratch_macro_f1": sc_m["macro_f1"],
        })

    deltas = [f["delta_top1"] for f in per_fold]
    delta_mean = float(np.mean(deltas))
    delta_std = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
    groups = {}
    for name, mask in (("healthy", healthy), ("diseased", ~healthy)):
        if not mask.any():
            continue
        pv_m = metrics_from_probs(pv_ft[mask], y[mask], classes)
        sc_m = metrics_from_probs(sc_ft[mask], y[mask], classes)
        crosscheck_metrics(pv_m, pv, f"overall_oof.{name}", group=name)
        crosscheck_metrics(sc_m, scratch, f"overall_oof.{name}", group=name)
        groups[name] = {
            "n": int(mask.sum()),
            "pv_top1": pv_m["top1_acc"], "scratch_top1": sc_m["top1_acc"],
            "delta_top1": pv_m["top1_acc"] - sc_m["top1_acc"],
        }

    report = {
        "schema_version": 1,
        "experiment": "M-11 pretraining contribution (PlantWild supervised CV)",
        "question": "How much of the supervised-adaptation gain comes from PlantVillage pretraining?",
        "setting_note": ("Both arms use the same reviewed architecture and head, identical folds/epochs/optimiser "
                         "and the same target-domain labels. The experimental difference is initialisation. "
                         "The difference between the arms is the measured contribution of PlantVillage pretraining "
                         "under this protocol; it does not generalise to other protocols without further experiments."),
        "pv_run": str(args.pv_dir), "scratch_run": str(args.scratch_dir),
        "model": pv["summary"]["model"], "head_classes": 38,
        "verification": {name: {"checks": run["verification"]["checks"],
                                  "provenance": run["verification"]["recomputed"]["provenance"],
                                  "comparison_summary_metric_crosscheck": True}
                         for name, run in (("pv", pv), ("scratch", scratch))},
        "metric_tolerance": TOL,
        "n": int(len(y)), "classes": classes,
        "overall": {"pv": pv_all, "scratch": sc_all,
                    "delta_top1": pv_all["top1_acc"] - sc_all["top1_acc"],
                    "delta_top3": pv_all["top3_acc"] - sc_all["top3_acc"],
                    "delta_macro_f1": pv_all["macro_f1"] - sc_all["macro_f1"]},
        "per_fold": per_fold,
        "delta_top1_fold_mean": delta_mean,
        "delta_top1_fold_std": delta_std,
        "std_ddof": 1,
        "folds_pv_better": sum(d > 0 for d in deltas),
        "n_folds": len(deltas), "groups": groups,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    print(f"n={len(y)} folds={len(per_fold)}")
    print(f"PV     top1={pv_all['top1_acc']:.6f} top3={pv_all['top3_acc']:.6f} f1={pv_all['macro_f1']:.6f}")
    print(f"Scratch top1={sc_all['top1_acc']:.6f} top3={sc_all['top3_acc']:.6f} f1={sc_all['macro_f1']:.6f}")
    print(f"Delta  top1={pv_all['top1_acc'] - sc_all['top1_acc']:+.6f} "
          f"(fold mean {delta_mean:+.6f} ± {delta_std:.6f}, PV better in {report['folds_pv_better']}/{len(deltas)})")
    for name, g in groups.items():
        print(f"  {name:9s} n={g['n']:5d} PV={g['pv_top1']:.6f} Scratch={g['scratch_top1']:.6f} "
              f"delta={g['delta_top1']:+.6f}")
    print(f"report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
