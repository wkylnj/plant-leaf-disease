"""Unit tests for scripts/verify_target_plantwild.py.

Run: python -B scripts/test_verify_target_plantwild.py -v

Fixtures are synthetic, tiny (38 classes x 5 images) and tagged with
--allow-test-fixture so the frozen 7182/32-class/state-dict pins are relaxed.
Every meaningful acceptance rule keeps its production strength; tamper tests
prove the verifier rejects altered memberships, splits, checkpoints, histories,
probabilities and metrics. The production pins are exercised by
test_production_mode_rejects_fixture.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_plantwild_cv as base  # noqa: E402
import verify_target_plantwild as target  # noqa: E402

CLASSES = base.CLASSES
TOL = base.TOL


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    import csv
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def top3(probs):
    order = np.argsort(-probs, axis=1, kind="stable")[:, :3]
    return order, order[:, 0]


def write_oof(out, stem, rows, zs, ft):
    ft_order, ft_pred = top3(ft)
    zs_order, zs_pred = top3(zs)
    csv_rows = []
    for index, row in enumerate(rows):
        record = {key: row[key] for key in base.ROW_FIELDS}
        record.update({"zs_pred": int(zs_pred[index]), "zs_conf": float(zs[index, zs_pred[index]]),
                       "zs_top3": ";".join(str(int(k)) for k in zs_order[index]),
                       "ft_pred": int(ft_pred[index]), "ft_conf": float(ft[index, ft_pred[index]]),
                       "ft_top3": ";".join(str(int(k)) for k in ft_order[index])})
        csv_rows.append(record)
    name = "oof.csv" if not stem else f"{stem}_oof.csv"
    write_csv(out / name, base.OOF_FIELDS, csv_rows)
    payload = {"classes": np.asarray(CLASSES),
               "relative_path": np.asarray([r["relative_path"] for r in rows]),
               "sample_id": np.asarray([r["sample_id"] for r in rows]),
               "pixel_sha256": np.asarray([r["pixel_sha256"] for r in rows]),
               "fold": np.asarray([int(r["fold"]) for r in rows], dtype=np.int64),
               "true_index": np.asarray([int(r["true_index"]) for r in rows], dtype=np.int64),
               "zs_probs": zs.astype(np.float64), "ft_probs": ft.astype(np.float64)}
    np.savez_compressed(out / ("probabilities.npz" if not stem else f"{stem}_probabilities.npz"), **payload)


def membership_payload(rows, classes, evals):
    items = [{"relative_path": row["relative_path"], "file_sha256": row["file_sha256"],
              "pixel_sha256": row["pixel_sha256"], "true_index": int(row["true_index"]),
              "true_class": row["true_class"], "group": row["group"],
              "split": "eval" if row["relative_path"] in evals else "train"}
             for row in rows]
    return {"schema_version": 1, "classes": list(classes), "items": items}


def save_checkpoint(path, membership, state):
    torch.save({"model": state, "classes": list(CLASSES), "epoch": 4,
                "args": {"model": "swin_t", "img_size": 224}, "training": membership,
                "selection": "Fixed final epoch; validation never used for selection"}, path)


def build_fixture(root: Path):
    """Write a complete, internally consistent 'both' delivery artifact set."""
    rows, groups = [], []
    for class_index, name in enumerate(CLASSES):
        for image_index in range(5):
            relative = f"{name}/img_{image_index}.jpg"
            file_sha = hashlib.sha256(f"file:{relative}".encode()).hexdigest()
            pixel = hashlib.sha256(f"pixel:{relative}".encode()).hexdigest()
            rows.append({"relative_path": relative, "sample_id": file_sha, "file_sha256": file_sha,
                         "pixel_sha256": pixel, "true_index": class_index, "true_class": name,
                         "healthy": int("healthy" in name.lower()), "fold": image_index,
                         "group": f"g{class_index}_{image_index}"})
    rows.sort(key=lambda row: row["relative_path"])
    expected_manifest = root / "expected_manifest.json"
    write_json(expected_manifest, {"items": [], "n": 0})
    source_hashes = root / "source_overlap_hashes.json"
    write_json(source_hashes, {"pixel_hash_algorithm": "sha256_rgb_v1", "provenance": {"scan": "fixture"}})
    folds_csv = root / "folds.csv"
    write_csv(folds_csv, (*base.ROW_FIELDS, "group"), rows)
    audit = {
        "dataset": "PlantWild v1 mapped subset", "schema_version": 1,
        "pixel_hash_algorithm": "sha256_rgb_v1", "deduplication": "fixture",
        "limitation": "fixture", "source_overlap_matches": 0, "n_scanned_mapped": len(rows),
        "n_retained": len(rows), "status_counts": {"retained": len(rows)},
        "classes": list(CLASSES), "expected_target_classes": list(CLASSES),
        "n_target_classes": len(CLASSES), "per_class_retained": {name: 5 for name in CLASSES},
        "classes_below_folds": {}, "duplicate_groups": [],
        "items": [{**row, "status": "retained", "width": 224, "height": 224} for row in rows],
    }
    write_json(root / "data_audit.json", audit)
    write_json(root / "classes.json", list(CLASSES))
    group_manifest = root / "group_manifest.json"
    write_json(group_manifest, {"base_manifest_sha256": sha(expected_manifest),
                                "folds": [{key: value for key, value in row.items()
                                           if key in ("relative_path", "file_sha256", "pixel_sha256",
                                                      "true_index", "true_class", "fold", "group")}
                                          for row in rows]})
    group_sha = sha(group_manifest)

    def make_meta(fold):
        return {"protocol": target.PROTOCOL, "mode": "grouped-cv", "fold": fold,
                "source_checkpoint_sha256": target.SOURCE_SHA256, "manifest_file": f"fold_{fold}_membership.json",
                "manifest_sha256": "", "n_train": sum(int(r["fold"]) != fold for r in rows),
                "n_eval": sum(int(r["fold"]) == fold for r in rows), "group_manifest_sha256": group_sha}

    rng = np.random.default_rng(7)
    state = {"head.weight": torch.randn(38, 8), "head.bias": torch.zeros(38),
             "features.0.0.weight": torch.randn(96, 3, 4, 4)}
    results = []
    fold_probs = {}
    for fold in range(5):
        fold_rows = [row for row in rows if int(row["fold"]) == fold]
        evals = {row["relative_path"] for row in fold_rows}
        payload = membership_payload(rows, CLASSES, evals)
        membership_file = root / f"fold_{fold}_membership.json"
        write_json(membership_file, payload)
        meta = make_meta(fold)
        meta["manifest_sha256"] = sha(membership_file)
        zs = rng.random((len(fold_rows), 38))
        zs = zs / zs.sum(axis=1, keepdims=True)
        ft = rng.random((len(fold_rows), 38))
        ft = ft / ft.sum(axis=1, keepdims=True)
        fold_probs[fold] = (zs, ft)
        write_oof(root, f"fold_{fold}", fold_rows, zs, ft)
        history = [{"epoch": epoch, "n_train_seen": len(rows) - len(fold_rows), "batches": 3,
                    "train_loss": 1.0 / epoch, "lr_backbone": 1e-4, "lr_head": 1e-3}
                   for epoch in range(1, 5)]
        write_json(root / f"fold_{fold}_history.json", history)
        checkpoint = root / f"fold_{fold}_final.pt"
        save_checkpoint(checkpoint, meta, copy.deepcopy(state))
        y = np.asarray([row["true_index"] for row in fold_rows], dtype=np.int64)
        results.append({"fold": fold, "seed": 42 + fold, "n_train": len(rows) - len(fold_rows),
                        "n_val": len(fold_rows), "epochs_ran": 4, "init": "pv",
                        "selection": "Fixed final epoch; validation never used for selection",
                        "training_s": 1.0, "history": history,
                        "zeroshot": base.metrics(zs, y), "finetuned": base.metrics(ft, y),
                        "checkpoint": {"file": checkpoint.name, "sha256": sha(checkpoint),
                                       "membership_sha256": sha(membership_file)}})
        write_json(root / f"fold_{fold}_summary.json", results[-1])

    full_rows = [row for row in rows]
    full_payload = {"schema_version": 1, "classes": list(CLASSES),
                    "items": [{key: (row[key] if key != "fold" else row["fold"]) for key in
                               ("relative_path", "file_sha256", "pixel_sha256", "true_index", "true_class",
                                "group", "fold")} | {"split": "train"} for row in full_rows]}
    for item in full_payload["items"]:
        item.pop("fold", None)
    full_file = root / "full_membership.json"
    write_json(full_file, full_payload)
    full_meta = {"protocol": target.PROTOCOL, "mode": "full-refit", "fold": None,
                 "source_checkpoint_sha256": target.SOURCE_SHA256, "manifest_file": "full_membership.json",
                 "manifest_sha256": sha(full_file), "n_train": len(rows), "n_eval": 0,
                 "group_manifest_sha256": group_sha}
    write_json(root / "full_history.json",
               [{"epoch": epoch, "n_train_seen": len(rows), "train_loss": 0.5 / epoch,
                 "lr_backbone": 1e-4, "lr_head": 1e-3} for epoch in range(1, 5)])
    full_ckpt = root / "swin_t_plantwild_full_refit.pt"
    save_checkpoint(full_ckpt, full_meta, copy.deepcopy(state))

    order = [row for fold in range(5) for row in rows if int(row["fold"]) == fold]
    zs_all = np.concatenate([fold_probs[fold][0] for fold in range(5)])
    ft_all = np.concatenate([fold_probs[fold][1] for fold in range(5)])
    write_oof(root, "", order, zs_all, ft_all)
    y_all = np.asarray([row["true_index"] for row in order], dtype=np.int64)
    fold_index = np.asarray([int(row["fold"]) for row in order], dtype=np.int64)
    metrics = {}
    for prefix, name in (("zs", "zeroshot"), ("ft", "finetuned")):
        probs = zs_all if prefix == "zs" else ft_all
        per_fold = [{"fold": fold, **base.metrics(probs[fold_index == fold], y_all[fold_index == fold])}
                    for fold in range(5)]
        means, stds = base.fold_stats(per_fold)
        metrics[name] = {"per_fold": per_fold, "fold_mean": means, "fold_std": stds,
                        "std_ddof": 1, "std_note": "fixture",
                        "overall_oof": base.metrics(probs, y_all)}
    diffs = [{"fold": fold, **base.delta(ft, zs)} for fold, ft, zs in
             zip(range(5), metrics["finetuned"]["per_fold"], metrics["zeroshot"]["per_fold"])]
    means, stds = base.fold_stats(diffs)
    metrics["paired_delta"] = {"direction": "finetuned minus zeroshot on identical held-out samples",
                               "per_fold": diffs, "fold_mean": means, "fold_std": stds, "std_ddof": 1,
                               "folds_better_top1": sum(row["top1_acc"] > 0 for row in diffs), "n_folds": 5,
                               "overall_oof": base.delta(metrics["finetuned"]["overall_oof"],
                                                         metrics["zeroshot"]["overall_oof"])}
    summary = {"schema_version": 1, "protocol": target.PROTOCOL, "mode": "both",
               "status": "completed", "model": "swin_t", "classes": list(CLASSES),
               "config": dict(target.FIXED), "source_checkpoint_sha256": target.SOURCE_SHA256,
               "group_manifest_sha256": group_sha, "expected_manifest_sha256": sha(expected_manifest),
               "source_overlap_sha256": sha(source_hashes),
               "script_sha256": sha(Path(target.__file__).resolve().parents[1] / "ml/src/train_target_plantwild.py"),
               "base_script_sha256": target.BASE_SCRIPT_SHA256, "n_retained": len(rows),
               "grouped_cv": {"n_oof": len(order), "metrics": metrics, "folds": results},
               "full_refit": {"file": full_ckpt.name, "sha256": sha(full_ckpt), "n_train": len(rows),
                              "epochs": 4, "training_s": 9.0, "holdout_metrics": None,
                              "warning": "Full-data refit has no independent test estimate."},
               "limitations": ["fixture"]}
    write_json(root / "summary.json", summary)
    return summary


class TargetVerifierTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "out"
        self.root.mkdir()
        build_fixture(self.root)
        self.summary = json.loads((self.root / "summary.json").read_text(encoding="utf-8"))

    def verify(self, **kwargs):
        return target.verify(self.root, allow_test_fixture=True, **kwargs)

    def assert_rejected(self, report, check_name, needle=None):
        self.assertIn(check_name, report["checks"])
        self.assertFalse(report["checks"][check_name])
        text = "\n".join(report["errors"])
        if needle:
            self.assertIn(needle, text)
        self.assertTrue(report["errors"])

    def rewrite_summary(self, mutate):
        value = copy.deepcopy(self.summary)
        mutate(value)
        write_json(self.root / "summary.json", value)
        return value

    def test_valid_fixture_passes(self):
        report = self.verify()
        self.assertEqual(report["errors"], [])
        self.assertTrue(all(report["checks"].values()), report["errors"])

    def test_prepared_only_rejected(self):
        self.rewrite_summary(lambda s: s.update(status="prepared_only", grouped_cv=None, full_refit=None))
        report = self.verify()
        self.assert_rejected(report, "status_and_protocol", "prepared_only")

    def test_production_mode_rejects_fixture(self):
        report = target.verify(self.root)  # no fixture relaxation: 7182/spec pins must fire
        self.assertTrue(report["errors"])
        self.assertFalse(report["checks"].get("status_and_protocol", True))

    def test_group_crosses_folds(self):
        path = self.root / "group_manifest.json"
        group = json.loads(path.read_text(encoding="utf-8"))
        other = next(entry for entry in group["folds"] if entry["fold"] != group["folds"][0]["fold"])
        group["folds"][0]["group"] = other["group"]
        write_json(path, group)
        self.assert_rejected(self.verify(), "grouped_plan_identity_and_disjointness")

    def test_checkpoint_membership_tamper(self):
        path = self.root / "fold_2_membership.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["items"][0]["split"] = "eval" if payload["items"][0]["split"] == "train" else "train"
        write_json(path, payload)
        report = self.verify()
        self.assert_rejected(report, "fold_memberships" if "fold_memberships" in report["checks"]
                             else "fold_membership_binding_and_coverage")

    def test_membership_hash_not_bound(self):
        path = self.root / "fold_1_membership.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["items"].pop()
        write_json(path, payload)
        report = self.verify()
        self.assert_rejected(report, "fold_membership_binding_and_coverage")

    def test_checkpoint_training_disagrees(self):
        path = self.root / "fold_3_final.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        checkpoint["training"] = dict(checkpoint["training"], n_train=checkpoint["training"]["n_train"] + 1)
        torch.save(checkpoint, path)
        report = self.verify()
        self.assert_rejected(report, "fold_checkpoints_strict_and_finite", "membership")

    def test_nonfinite_weights_rejected(self):
        path = self.root / "fold_3_final.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["model"]
        state["features.0.0.weight"] = state["features.0.0.weight"].clone()
        state["features.0.0.weight"][0, 0, 0, 0] = float("inf")
        checkpoint["model"] = state
        torch.save(checkpoint, path)
        self.assert_rejected(self.verify(), "fold_checkpoints_strict_and_finite", "non-finite")

    def test_oof_row_permutation_rejected(self):
        path = self.root / "fold_0_oof.csv"
        import csv
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        rows[0], rows[1] = rows[1], rows[0]
        write_csv(path, base.OOF_FIELDS, rows)
        self.assert_rejected(self.verify(), "fold_npz_csv_alignment")

    def test_metric_tamper_rejected(self):
        self.rewrite_summary(lambda s: s["grouped_cv"]["metrics"]["finetuned"]["overall_oof"].update(
            top1_acc=s["grouped_cv"]["metrics"]["finetuned"]["overall_oof"]["top1_acc"] + 0.01))
        self.assert_rejected(self.verify(), "merged_alignment_and_recomputed_metrics")

    def test_merged_probability_tamper_rejected(self):
        path = self.root / "probabilities.npz"
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["ft_probs"] = arrays["ft_probs"].copy()
        arrays["ft_probs"][0, 0] += 0.2
        np.savez_compressed(path, **arrays)
        self.assert_rejected(self.verify(), "merged_alignment_and_recomputed_metrics")

    def test_history_truncated_rejected(self):
        path = self.root / "fold_4_history.json"
        history = json.loads(path.read_text(encoding="utf-8"))[:3]
        write_json(path, history)
        self.assert_rejected(self.verify(), "fold_summaries_and_metrics")

    def test_missing_full_refit_rejected(self):
        self.rewrite_summary(lambda s: s.update(full_refit=None))
        self.assert_rejected(self.verify(), "status_and_protocol", "full_refit")

    def test_holdout_claim_rejected(self):
        self.rewrite_summary(lambda s: s["full_refit"].update(holdout_metrics={"top1_acc": 0.99}))
        self.assert_rejected(self.verify(), "full_refit_trains_all_without_holdout", "holdout")

    def test_group_base_hash_tamper_rejected(self):
        path = self.root / "group_manifest.json"
        group = json.loads(path.read_text(encoding="utf-8"))
        group["base_manifest_sha256"] = "0" * 64
        write_json(path, group)
        self.assert_rejected(self.verify(), "grouped_plan_identity_and_disjointness")


if __name__ == "__main__":
    unittest.main(verbosity=2)
