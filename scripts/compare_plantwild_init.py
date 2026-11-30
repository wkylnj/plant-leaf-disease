"""M-11: compare PlantWild supervised adaptation from PlantVillage weights vs random init.

Both runs use identical folds, epochs, optimiser and data. The only difference is
whether the Swin-T backbone starts from PlantVillage weights or from torchvision's
default random initialisation. This isolates the contribution of pretraining from
the contribution of the target-domain labels.

Usage:
    python -B scripts/compare_plantwild_init.py PV_RUN_DIR SCRATCH_RUN_DIR --out report.json

Both directories must be PlantWild CV outputs (finetune_plantwild.py). The PV run
must additionally contain zs_probs; the scratch run has no zero-shot stage.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TOL = 1e-9
METRICS = ("top1_acc", "top3_acc", "macro_f1", "crop_top1_acc", "mean_confidence")


def fail(message):
    raise SystemExit(f"ERROR: {message}")


def require(condition, message):
    if not condition:
        fail(message)


def read_csv(path: Path) -> list[dict]:
    import csv

    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_run(run_dir: Path) -> dict:
    summary_path = run_dir / "summary.json"
    npz_path = run_dir / "probabilities.npz"
    oof_path = run_dir / "oof.csv"
    for path in (summary_path, npz_path, oof_path):
        require(path.is_file(), f"missing {path.name} in {run_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    arrays = np.load(npz_path, allow_pickle=False)
    oof = read_csv(oof_path)
    return {"dir": run_dir, "summary": summary, "arrays": arrays, "oof": oof}


def metrics_from_probs(probs: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    order = np.argsort(-probs, axis=1, kind="stable")
    top1 = order[:, 0]
    top3 = order[:, :3]
    top1_acc = float(np.mean(top1 == y))
    top3_acc = float(np.mean(np.any(top3 == y[:, None], axis=1)))
    present = sorted(set(int(v) for v in y))
    f1s = []
    for cls in present:
        tp = int(np.sum((top1 == cls) & (y == cls)))
        fp = int(np.sum((top1 == cls) & (y != cls)))
        fn = int(np.sum((top1 != cls) & (y == cls)))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    conf = probs[np.arange(len(y)), top1]
    return {
        "top1_acc": top1_acc,
        "top3_acc": top3_acc,
        "macro_f1": macro_f1,
        "mean_confidence": float(np.mean(conf)),
        "n": int(len(y)),
        "n_classes_present": len(present),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="M-11 pretraining vs random-init comparison")
    parser.add_argument("pv_dir", type=Path, help="PlantWild CV run from PlantVillage weights")
    parser.add_argument("scratch_dir", type=Path, help="PlantWild CV run from random init")
    parser.add_argument("--out", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args(argv)

    if args.out.exists():
        fail(f"--out must be a new file: {args.out}")

    pv, scratch = load_run(args.pv_dir), load_run(args.scratch_dir)

    # Protocol identity: the two runs must differ only in initialisation.
    for key in ("folds", "epochs", "batch_size", "img_size", "backbone_lr", "head_lr",
                "weight_decay", "label_smoothing", "seed"):
        require(pv["summary"]["config"][key] == scratch["summary"]["config"][key],
                f"config differs between runs: {key}")
    # Runs produced before --init existed carry no "init" key; absent means PV weights.
    require(pv["summary"]["config"].get("init", "pv") == "pv", "first run is not --init pv")
    require(scratch["summary"]["config"].get("init") == "scratch", "second run is not --init scratch")
    require(pv["summary"]["experiment"] == "supervised_domain_adaptation",
            "first run is not the supervised-adaptation experiment")
    require(scratch["summary"]["experiment"] == "scratch_control",
            "second run is not the scratch control")

    # Identical samples in identical order: the comparison is paired.
    pv_rows, sc_rows = pv["oof"], scratch["oof"]
    require(len(pv_rows) == len(sc_rows), "runs evaluated different sample counts")
    for i, (a, b) in enumerate(zip(pv_rows, sc_rows)):
        require(a["relative_path"] == b["relative_path"],
                f"row {i}: sample order differs ({a['relative_path']} vs {b['relative_path']})")
        require(a["fold"] == b["fold"], f"row {i}: fold assignment differs")
        require(a["true_index"] == b["true_index"], f"row {i}: label differs")

    classes = [str(c) for c in pv["arrays"]["classes"]]
    require(classes == [str(c) for c in scratch["arrays"]["classes"]], "class order differs")
    y = np.asarray([int(r["true_index"]) for r in pv_rows], dtype=np.int64)
    folds = np.asarray([int(r["fold"]) for r in pv_rows], dtype=np.int64)

    pv_ft = np.asarray(pv["arrays"]["ft_probs"], dtype=np.float64)
    sc_ft = np.asarray(scratch["arrays"]["ft_probs"], dtype=np.float64)
    require(pv_ft.shape == sc_ft.shape == (len(y), len(classes)), "probability shapes differ")
    for name, probs in (("pv", pv_ft), ("scratch", sc_ft)):
        require(np.isfinite(probs).all(), f"{name}: nonfinite probabilities")
        require(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5), f"{name}: unnormalised probabilities")

    pv_all = metrics_from_probs(pv_ft, y, classes)
    sc_all = metrics_from_probs(sc_ft, y, classes)

    per_fold = []
    for fold in sorted(set(int(v) for v in folds)):
        mask = folds == fold
        pv_m = metrics_from_probs(pv_ft[mask], y[mask], classes)
        sc_m = metrics_from_probs(sc_ft[mask], y[mask], classes)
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

    # Healthy/diseased split, same rule as the main experiment.
    healthy = np.asarray(["healthy" in classes[int(v)].lower() for v in y])
    groups = {}
    for name, mask in (("healthy", healthy), ("diseased", ~healthy)):
        if not mask.any():
            continue
        pv_m = metrics_from_probs(pv_ft[mask], y[mask], classes)
        sc_m = metrics_from_probs(sc_ft[mask], y[mask], classes)
        groups[name] = {
            "n": int(mask.sum()),
            "pv_top1": pv_m["top1_acc"], "scratch_top1": sc_m["top1_acc"],
            "delta_top1": pv_m["top1_acc"] - sc_m["top1_acc"],
        }

    report = {
        "schema_version": 1,
        "experiment": "M-11 pretraining contribution (PlantWild supervised CV)",
        "question": "How much of the supervised-adaptation gain comes from PlantVillage pretraining?",
        "setting_note": ("Both arms use identical folds/epochs/optimiser and the same target-domain labels. "
                         "The only difference is initialisation. The difference between the arms is the "
                         "measured contribution of PlantVillage pretraining under this protocol; it does not "
                         "generalise to other protocols without further experiments."),
        "pv_run": str(args.pv_dir), "scratch_run": str(args.scratch_dir),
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
        "n_folds": len(deltas),
        "groups": groups,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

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
