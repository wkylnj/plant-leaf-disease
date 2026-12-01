"""Independent verifier for the PlantWild target-domain delivery artifacts.

Usage:
    python -B scripts/verify_target_plantwild.py RESULT_DIR
    python -B scripts/verify_target_plantwild.py RESULT_DIR --out report.json
    python -B scripts/verify_target_plantwild.py RESULT_DIR --expected-manifest M --source-hashes S

Read-only: never imports the training scripts, never loads the dataset and never
trains. It trusts nothing in summary.json and recomputes classes, dataset audit,
grouped split, per-fold/merged alignment, probabilities and all metrics from the
CSV/NPZ/checkpoint bytes. The only shared code is the deliberately independent
metric implementation in verify_plantwild_cv.py.

Checked artifacts (produced by ml/src/train_target_plantwild.py):
    summary.json, classes.json, folds.csv, data_audit.json, group_manifest.json,
    fold_{0..4}_membership.json, full_membership.json,
    fold_{0..4}_history.json, fold_{0..4}_summary.json,
    fold_{0..4}_probabilities.npz, fold_{0..4}_oof.csv,
    probabilities.npz, oof.csv, fold_{0..4}_final.pt,
    swin_t_plantwild_full_refit.pt, full_history.json

`status` must be "completed": "prepared_only" is rejected explicitly. Checkpoints
are read with ``torch.load(weights_only=True)`` and must match the frozen Swin-T
(38-way head) state-dict fingerprint. The full refit must report NO holdout
metric: any numeric validation/test/accuracy claim is a verification failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_plantwild_cv as base  # noqa: E402

PROTOCOL = "plantwild_target_delivery_v1"
SOURCE_SHA256 = "4931e6761a8d24caa8dc817c59d030fd2f04d13041c8c2d165268ddd09609a59"
BASE_SCRIPT_SHA256 = "6ba27f2fa00055f53c365b8b092eaf3866b931908235eda39af331bd38920c37"
# Frozen fingerprint of build_model("swin_t", 38, pretrained=False).state_dict():
# canonical "key:(shape)" lines, sorted, joined by "\n", SHA256. Reject anything
# else so a resnet18/vit checkpoint can never masquerade as the Swin-T delivery.
SWIN_T_SPEC_SHA256 = "ccbe769bcb990e7f02dbadc53f6fe53d4429701b282fe8a2d59b7f7670f079de"
SWIN_T_N_KEYS = 185
SWIN_T_PARAMS = 27577388
FORMAL_N = 7182
FORMAL_TARGET_CLASSES = 32
MODES = ("grouped-cv", "full-refit", "both")
FIXED = {"folds": 5, "epochs": 4, "img_size": 224, "batch_size": 64,
         "backbone_lr": 1e-4, "head_lr": 1e-3, "weight_decay": 1e-4,
         "label_smoothing": 0.1, "seed": 42, "num_workers": 2, "threads": 4,
         "limit_per_class": 0, "limit_batches": 0, "folds_to_run": 0,
         "is_smoke": False, "init": "pv"}
LOCAL_TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "ml/src/train_target_plantwild.py"
HOLDOUT_KEY = re.compile(r"(val|valid|test|holdout|acc|accurac|top1|top3|f1|score|metric)", re.I)


def require(condition, message):
    base.require(condition, message)


def state_spec(state):
    lines = [f"{name}:{tuple(value.shape)}" for name, value in state.items()]
    digest = hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()
    return digest, len(lines), sum(int(value.numel()) for value in state.values())


def load_checkpoint(path):
    """Strict weights-only load; explains the dataclass failure explicitly."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"{Path(path).name}: not weights_only-loadable ({type(exc).__name__}); the checkpoint "
            "contains non-tensor objects (e.g. a ModelMeta dataclass) - store meta as a dict") from exc


def check_state(state, path, allow_test_fixture):
    """Architecture identity, finite weights and the 38-way output head."""
    require(isinstance(state, dict) and state, f"{path.name}: empty/non-dict state")
    require("head.weight" in state and tuple(state["head.weight"].shape)[0] == 38,
            f"{path.name}: checkpoint head is not a 38-way classifier")
    for name, value in state.items():
        if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
            require(bool(torch.isfinite(value).all()), f"{path.name}: non-finite tensor {name}")
    if allow_test_fixture:
        return
    digest, n_keys, params = state_spec(state)
    require(digest == SWIN_T_SPEC_SHA256, f"{path.name}: state-dict layout differs from frozen Swin-T")
    require(n_keys == SWIN_T_N_KEYS and params == SWIN_T_PARAMS,
            f"{path.name}: Swin-T parameter count differs ({n_keys} tensors, {params} values)")


def verify(result_dir, expected_manifest=None, source_hashes=None, group_manifest=None,
           allow_test_fixture=False):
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
            if os.environ.get("TARGET_VERIFY_DEBUG"):
                import traceback
                report.setdefault("tracebacks", {})[name] = traceback.format_exc()
            return None

    def load():
        summary = base.read_json(root / "summary.json")
        audit = base.read_json(root / "data_audit.json")
        classes = base.read_json(root / "classes.json")
        folds = base.read_csv(root / "folds.csv", base.ROW_FIELDS)
        arts = {"summary": summary, "audit": audit, "classes": classes, "folds": folds,
                "group": None, "memberships": {}, "fold_ck": {}, "full_ck": None,
                "full_membership": None,
                "histories": {}, "fold_summaries": {}, "fold_npz": {}, "fold_oof": {}}
        gp = root / "group_manifest.json"
        if gp.is_file():
            arts["group"] = base.read_json(gp)
        for fold in range(5):
            mp = root / f"fold_{fold}_membership.json"
            if mp.is_file():
                arts["memberships"][fold] = base.read_json(mp)
            cp = root / f"fold_{fold}_final.pt"
            if cp.is_file():
                # The membership meta (protocol/fold/n_train/...) is only persisted
                # inside the checkpoint; the JSON manifest is the bound item list.
                arts["fold_ck"][fold] = load_checkpoint(cp)
            if (root / f"fold_{fold}_history.json").is_file():
                arts["histories"][fold] = base.read_json(root / f"fold_{fold}_history.json")
            if (root / f"fold_{fold}_summary.json").is_file():
                arts["fold_summaries"][fold] = base.read_json(root / f"fold_{fold}_summary.json")
            p = root / f"fold_{fold}_probabilities.npz"
            if p.is_file():
                with np.load(p, allow_pickle=False) as data:
                    arts["fold_npz"][fold] = {key: data[key] for key in data.files}
            o = root / f"fold_{fold}_oof.csv"
            if o.is_file():
                arts["fold_oof"][fold] = base.read_csv(o, base.OOF_FIELDS)
        if (root / "full_membership.json").is_file():
            arts["full_membership"] = base.read_json(root / "full_membership.json")
        if (root / "swin_t_plantwild_full_refit.pt").is_file():
            arts["full_ck"] = load_checkpoint(root / "swin_t_plantwild_full_refit.pt")
        if (root / "probabilities.npz").is_file():
            with np.load(root / "probabilities.npz", allow_pickle=False) as data:
                arts["merged_npz"] = {key: data[key] for key in data.files}
        else:
            arts["merged_npz"] = {}
        if (root / "oof.csv").is_file():
            arts["merged_oof"] = base.read_csv(root / "oof.csv", base.OOF_FIELDS)
        else:
            arts["merged_oof"] = []
        return arts

    loaded = check("read_artifacts", load)
    if loaded is None:
        return report
    summary, audit, classes, folds = loaded["summary"], loaded["audit"], loaded["classes"], loaded["folds"]
    mode = summary.get("mode")

    def status_and_protocol():
        require(summary.get("schema_version") == 1, "summary schema_version must be 1")
        status = summary.get("status")
        require(status != "prepared_only",
                "status is prepared_only: no model was trained or exported, nothing can be accepted")
        require(status == "completed", f"status must be completed, got {status!r}")
        require(summary.get("protocol") == PROTOCOL, "unexpected delivery protocol")
        require(summary.get("model") == "swin_t", "delivery model must be the frozen Swin-T")
        require(mode in MODES, f"unexpected mode {mode!r}")
        require(summary.get("config") == FIXED, f"config differs from the frozen delivery protocol: {summary.get('config')}")
        require(summary.get("n_retained") == (len(folds) if allow_test_fixture else FORMAL_N),
                "reported retained count differs from folds.csv")
        grouped = summary.get("grouped_cv")
        fr = summary.get("full_refit")
        if mode != "full-refit":
            require(isinstance(grouped, dict), "grouped_cv block missing for a grouped delivery")
            require(isinstance(grouped.get("folds"), list) and len(grouped["folds"]) == 5,
                    "grouped_cv must expose five verified folds")
        if mode != "grouped-cv":
            require(isinstance(fr, dict), "full_refit block missing for a full-refit delivery")
        if mode == "full-refit":
            require(grouped is None, "full-refit-only output must not fake a grouped CV block")
        report["recomputed"]["mode"] = mode
    check("status_and_protocol", status_and_protocol)

    def provenance():
        require(summary.get("source_checkpoint_sha256") == SOURCE_SHA256,
                "source checkpoint is not the frozen Swin-T PV best.pt")
        require(summary.get("base_script_sha256") == BASE_SCRIPT_SHA256,
                "base finetune_plantwild.py hash is not the reviewed revision")
        digest = summary.get("script_sha256")
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "invalid script_sha256")
        if LOCAL_TRAIN_SCRIPT.is_file():
            require(digest == base.sha256_file(LOCAL_TRAIN_SCRIPT),
                    "summary script_sha256 differs from ml/src/train_target_plantwild.py")
        for key in ("expected_manifest_sha256", "source_overlap_sha256"):
            value = summary.get(key)
            require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), f"invalid {key}")
        if expected_manifest is not None:
            require(summary["expected_manifest_sha256"] == base.sha256_file(expected_manifest),
                    "summary expected_manifest_sha256 differs from the supplied manifest")
        if source_hashes is not None:
            require(summary["source_overlap_sha256"] == base.sha256_file(source_hashes),
                    "summary source_overlap_sha256 differs from the supplied source hash file")
        if group_manifest is not None:
            require(summary.get("group_manifest_sha256") == base.sha256_file(group_manifest),
                    "summary group_manifest_sha256 differs from the supplied grouped plan")
        require(summary.get("group_manifest_sha256") == (
            base.sha256_file(root / "group_manifest.json") if loaded["group"] is not None else None),
            "group manifest hash differs from the file on disk")
        report["recomputed"]["provenance"] = {"source": SOURCE_SHA256, "script": digest}
    check("provenance_and_source_hashes", provenance)

    def class_order():
        require(classes == base.CLASSES, "classes.json is not the frozen 38-channel PV order")
        require(summary.get("classes") == classes and audit.get("classes") == classes,
                "38-channel order disagrees across summary/audit/classes.json")
        require(len(classes) == 38 and len(set(classes)) == 38, "output head must have 38 unique classes")
    check("classes_and_output_order", class_order)

    def dataset_audit():
        require(audit.get("schema_version") == 1, "audit schema_version must be 1")
        require(audit.get("dataset") == "PlantWild v1 mapped subset", "unexpected audit dataset")
        require(audit.get("pixel_hash_algorithm") == "sha256_rgb_v1", "unexpected pixel hash algorithm")
        require(audit.get("source_overlap_matches") == 0, "target set overlaps PlantVillage pixels")
        require(audit.get("n_retained") == len(folds), "audit retained count differs from folds.csv")
        items = audit.get("items") or []
        require(len(items) == audit.get("n_scanned_mapped"), "audit item count mismatch")
        statuses = Counter(row["status"] for row in items)
        require(dict(statuses) == audit.get("status_counts"), "audit status counts disagree with records")
        require(statuses["retained"] == len(folds), "retained records differ from folds.csv")
        retained = [row for row in items if row["status"] == "retained"]
        require(len(retained) == len(folds), "retained filter length mismatch")
        # prepare_data keeps one shared row per kept image, so the grouped rewrite
        # must leave folds.csv and the audit in the exact same order and identity.
        for fold_row, ref in zip(folds, retained):
            for key in ("relative_path", "sample_id", "pixel_sha256", "true_index", "true_class", "healthy"):
                require(str(fold_row[key]) == str(ref[key]), f"folds.csv/audit {key} mismatch at {fold_row['relative_path']}")
            require(int(fold_row["true_index"]) == int(ref["true_index"]), "class index mismatch in audit")
            require(fold_row["true_class"] == base.CLASSES[int(fold_row["true_index"])],
                    f"invalid class order at {fold_row['relative_path']}")
            require(int(fold_row["healthy"]) == int(base.HEALTHY[int(fold_row["true_index"])]),
                    f"invalid healthy flag at {fold_row['relative_path']}")
            require(re.fullmatch(r"[0-9a-f]{64}", str(fold_row["sample_id"]))
                    and re.fullmatch(r"[0-9a-f]{64}", str(fold_row["pixel_sha256"])), "invalid image hash format")
            require(ref.get("sample_id") == ref.get("file_sha256"), "sample_id must equal file SHA256")
        labels = Counter(row["true_class"] for row in folds)
        require(len(labels) == (FORMAL_TARGET_CLASSES if not allow_test_fixture else len(labels)),
                "retained set must contain exactly 32 true target classes")
        require(labels == Counter(audit.get("per_class_retained", {})), "per-class retained counts mismatch")
        require(set(labels) | set(audit.get("per_class_retained", {})) == set(labels),
                "audit declares classes that are absent from folds.csv")
        expected_labels = [row["true_index"] for row in folds]
        require(set(int(value) for value in expected_labels)
                == {base.CLASSES.index(name) for name in labels},
                "folds true_index does not match true_class names")
        if mode != "full-refit":
            require(audit.get("n_target_classes") == len(labels), "audit target class count mismatch")
            require(audit.get("classes_below_folds") == {}, "audit class coverage below five folds")
            for row, ref in zip(folds, retained):
                require(str(row["fold"]) == str(ref.get("fold")), f"audit fold differs at {row['relative_path']}")
                require(row.get("group") == ref.get("group"), f"audit group differs at {row['relative_path']}")
        report["recomputed"]["data"] = {"retained": len(folds), "classes": len(labels),
                                        "statuses": dict(statuses)}
    check("dataset_audit", dataset_audit)

    def group_plan():
        group = loaded["group"]
        if mode == "full-refit":
            require(group is None, "full-refit-only delivery must not carry a grouped plan")
            return
        require(group is not None, "group_manifest.json is missing")
        require(group.get("base_manifest_sha256") == summary.get("expected_manifest_sha256"),
                "grouped plan does not bind the frozen expected manifest")
        entries = group.get("folds")
        require(isinstance(entries, list) and len(entries) == len(folds),
                "grouped plan coverage differs from folds.csv")
        group_fold, seen, planned = {}, [set() for _ in range(5)], set()
        for fold_row, entry in zip(folds, entries):
            path = fold_row["relative_path"]
            require(entry.get("relative_path") == path, f"grouped plan order/path differs at {path}")
            require(path not in planned, f"duplicate grouped path {path}")
            planned.add(path)
            for key in ("pixel_sha256", "true_class"):
                require(str(entry.get(key)) == str(fold_row[key]), f"grouped {key} differs at {path}")
            require(str(entry.get("file_sha256")) == str(fold_row["sample_id"]),
                    f"grouped file hash differs at {path}")
            label = entry.get("true_index", entry.get("label"))
            require(type(label) is int and label == int(fold_row["true_index"]), f"grouped class index differs at {path}")
            fold = entry.get("fold")
            group_name = entry.get("group")
            require(type(fold) is int and 0 <= fold < 5 and int(fold_row["fold"]) == fold,
                    f"grouped fold differs from folds.csv at {path}")
            require(isinstance(group_name, str) and group_name, f"empty group at {path}")
            require(group_fold.setdefault(group_name, fold) == fold, f"group {group_name} crosses folds")
            seen[fold].add(int(fold_row["true_index"]))
        require(set(group_fold.values()) == set(range(5)), "grouped plan misses a fold")
        require(set(planned) == {row["relative_path"] for row in folds}, "grouped plan paths differ")
        labels = {int(row["true_index"]) for row in folds}
        require(all(values == labels for values in seen),
                "every grouped validation fold must contain all retained classes")
        report["recomputed"]["groups"] = {"n": len(group_fold), "fold_sizes": Counter(int(r["fold"]) for r in folds)}
    check("grouped_plan_identity_and_disjointness", group_plan)

    def fold_memberships():
        ckpts = loaded["fold_ck"]
        if mode == "full-refit":
            require(not loaded["memberships"], "full-refit-only delivery must not fabricate fold memberships")
            return
        require(set(ckpts) == set(range(5)), "five fold membership manifests/checkpoints are required")
        coverage = Counter()
        for fold in range(5):
            payload = loaded["memberships"].get(fold)
            require(payload is not None, f"fold {fold} membership manifest missing")
            m = ckpts[fold].get("training")
            require(isinstance(m, dict), f"fold {fold} checkpoint lacks training membership")
            sha_file = base.sha256_file(root / f"fold_{fold}_membership.json")
            require(payload.get("schema_version") == 1 and payload.get("classes") == base.CLASSES,
                    f"fold {fold} membership schema/classes differ")
            require(m.get("protocol") == PROTOCOL and m.get("mode") == "grouped-cv", f"fold {fold} membership protocol")
            require(m.get("fold") == fold, f"fold {fold} membership fold id")
            require(m.get("source_checkpoint_sha256") == SOURCE_SHA256, f"fold {fold} membership source")
            require(m.get("group_manifest_sha256") == summary.get("group_manifest_sha256"),
                    f"fold {fold} membership does not bind the grouped plan")
            require(m.get("manifest_sha256") == sha_file,
                    f"fold {fold} membership file hash is not the reported one")
            items = payload["items"]
            expected = [row for row in folds if int(row["fold"]) == fold]
            require(len(items) == len(folds), f"fold {fold} membership must describe all retained images")
            for row, item in zip(folds, items):
                require(item.get("relative_path") == row["relative_path"], "membership order/path differs")
                require(str(item.get("file_sha256")) == str(row["sample_id"]),
                        f"membership file hash differs at {row['relative_path']}")
                for key in ("pixel_sha256", "true_index", "true_class"):
                    require(str(item.get(key)) == str(row[key]), f"membership {key} differs at {row['relative_path']}")
                require(item.get("group") == row.get("group"), "membership group differs")
                expected_split = "eval" if int(row["fold"]) == fold else "train"
                require(item.get("split") == expected_split, f"membership split differs at {row['relative_path']}")
            n_eval = sum(item["split"] == "eval" for item in items)
            require(m.get("n_eval") == len(expected) == n_eval, f"fold {fold} n_eval mismatch")
            require(m.get("n_train") == len(folds) - len(expected), f"fold {fold} n_train mismatch")
            train_ids = {item["pixel_sha256"] for item in items if item["split"] == "train"}
            eval_ids = {item["pixel_sha256"] for item in items if item["split"] == "eval"}
            require(train_ids.isdisjoint(eval_ids), f"fold {fold} train/eval pixel overlap")
            require({item["relative_path"] for item in items if item["split"] == "eval"}
                    == {row["relative_path"] for row in expected}, f"fold {fold} eval set differs from folds.csv")
            for item in items:
                if item["split"] == "eval":
                    coverage[item["relative_path"]] += 1
        require(len(folds) == sum(coverage.values()), "grouped evaluation does not cover every image")
        require(all(count == 1 for count in coverage.values()), "an image is evaluated in more than one fold")
        if loaded["full_membership"] is not None:
            fm = (loaded["full_ck"] or {}).get("training") or {}
            require(fm.get("n_eval") == 0 and fm.get("n_train") == len(folds), "full membership must train only")
            require(fm.get("fold") is None and fm.get("mode") == "full-refit", "full membership mode/fold")
            require(all(item["split"] == "train" for item in loaded["full_membership"]["items"]),
                    "full membership must contain no evaluation split")
            require([item["relative_path"] for item in loaded["full_membership"]["items"]]
                    == [row["relative_path"] for row in folds], "full membership order differs from folds.csv")
        report["recomputed"]["membership"] = {"covered": sum(coverage.values())}
    check("fold_membership_binding_and_coverage", fold_memberships)

    def fold_checkpoints():
        grouped = summary.get("grouped_cv") or {}
        results = grouped.get("folds") or []
        for fold in range(5):
            path = root / f"fold_{fold}_final.pt"
            require(path.is_file(), f"{path.name} missing")
            checkpoint = loaded["fold_ck"].get(fold)
            require(checkpoint is not None, f"{path.name} could not be loaded")
            require(checkpoint.get("epoch") == 4, f"{path.name}: must be the end of four epochs")
            require(checkpoint.get("classes") == base.CLASSES, f"{path.name}: wrong class order")
            require(checkpoint.get("args") == {"model": "swin_t", "img_size": 224},
                    f"{path.name}: unexpected args {checkpoint.get('args')}")
            selection = str(checkpoint.get("selection", ""))
            require("Fixed final epoch" in selection, f"{path.name}: selection must be fixed, not tuned")
            require((checkpoint.get("training") or {}).get("fold") == fold,
                    f"{path.name}: checkpoint training membership does not name this fold")
            check_state(checkpoint.get("model"), path, allow_test_fixture)
            meta = checkpoint.get("meta")
            if isinstance(meta, dict):
                require(meta.get("name") == "swin_t" and meta.get("family") == "Transformer",
                        f"{path.name}: meta is not Swin-T")
            if results:
                result = results[fold]
                recorded = result.get("checkpoint") or {}
                require(recorded.get("file") == path.name, f"{path.name}: summary file name mismatch")
                require(recorded.get("sha256") == base.sha256_file(path),
                        f"{path.name}: checkpoint SHA256 differs from summary")
                require(recorded.get("membership_sha256")
                        == base.sha256_file(root / f"fold_{fold}_membership.json"),
                        f"{path.name}: membership hash is not bound to the checkpoint")
        report["recomputed"]["checkpoint_spec"] = {"sha256": "fixture" if allow_test_fixture else SWIN_T_SPEC_SHA256,
                                                   "n_keys": SWIN_T_N_KEYS, "params": SWIN_T_PARAMS}
    check("fold_checkpoints_strict_and_finite", fold_checkpoints)

    def fold_metrics():
        grouped = summary.get("grouped_cv") or {}
        results = grouped.get("folds") or []
        computed = {}
        for fold in range(5):
            arrays = loaded["fold_npz"][fold]
            expected = [row for row in folds if int(row["fold"]) == fold]
            require(list(arrays["relative_path"]) == [row["relative_path"] for row in expected],
                    f"fold {fold} NPZ order differs from folds.csv")
            require(list(arrays["classes"]) == base.CLASSES, f"fold {fold} NPZ class order")
            y = arrays["true_index"].astype(np.int64)
            zs_probs = arrays["zs_probs"].astype(np.float64)
            ft_probs = arrays["ft_probs"].astype(np.float64)
            fs = loaded["fold_summaries"].get(fold)
            require(fs is not None, f"fold {fold} summary missing")
            for key in ("zeroshot", "finetuned"):
                expected_metrics = base.metrics(zs_probs if key == "zeroshot" else ft_probs, y)
                probe = fs[key]
                base.compare(probe, expected_metrics, f"fold {fold} {key}")
                computed.setdefault(key, []).append({"fold": fold, **expected_metrics})
            base.compare(fs, {"fold": fold, "seed": 42 + fold, "n_train": len(folds) - len(expected),
                              "n_val": len(expected), "epochs_ran": 4, "init": "pv"},
                         f"fold {fold} summary identity")
            require(fs.get("history") == loaded["histories"].get(fold), f"fold {fold} history differs from summary")
            if results:
                base.compare(results[fold], fs, f"grouped_cv.folds[{fold}]")
        # Histories: four complete epochs over the whole training split.
        for fold in range(5):
            history = loaded["histories"].get(fold)
            require(isinstance(history, list) and len(history) == 4, f"fold {fold} must log four epochs")
            n_train = len(folds) - sum(int(row["fold"]) == fold for row in folds)
            for epoch, row in enumerate(history, start=1):
                require(row.get("epoch") == epoch, f"fold {fold} history epoch numbering")
                require(row.get("n_train_seen") == n_train, f"fold {fold} epoch {epoch} did not see the whole train split")
                require(math.isfinite(float(row.get("train_loss"))), f"fold {fold} epoch {epoch} non-finite loss")
        report["recomputed"]["fold_metrics"] = {name: [row["top1_acc"] for row in rows]
                                                for name, rows in computed.items()}
    fold_metric_values = check("fold_summaries_and_metrics", fold_metrics)

    def fold_alignment():
        for fold in range(5):
            arrays = loaded["fold_npz"][fold]
            oof = loaded["fold_oof"][fold]
            expected = [row for row in folds if int(row["fold"]) == fold]
            require(len(oof) == len(expected), f"fold {fold} CSV/NPZ length mismatch")
            for index, (row, csv_row) in enumerate(zip(expected, oof)):
                for key in base.ROW_FIELDS:
                    require(str(csv_row[key]) == str(row[key]), f"fold {fold} CSV metadata differs at {row['relative_path']}")
                for key in ("relative_path", "sample_id", "pixel_sha256"):
                    require(str(csv_row[key]) == str(arrays[key][index]), f"fold {fold} NPZ/CSV {key} differs")
                require(int(csv_row["fold"]) == fold == int(arrays["fold"][index]), f"fold {fold} fold column")
                require(int(csv_row["true_index"]) == int(arrays["true_index"][index]), f"fold {fold} label column")
            for prefix in ("zs", "ft"):
                probs = arrays[prefix + "_probs"]
                require(probs.shape == (len(expected), 38) and probs.dtype.kind == "f",
                        f"fold {fold} {prefix}: expected N x 38 float probabilities")
                require(np.all(np.isfinite(probs)) and np.all(probs >= 0)
                        and np.all(probs <= 1 + base.TOL), f"fold {fold} {prefix}: invalid probability range")
                error = float(np.max(np.abs(probs.astype(np.float64).sum(axis=1) - 1)))
                require(error <= base.TOL, f"fold {fold} {prefix}: rows do not sum to one ({error})")
                top3 = np.argsort(-probs, axis=1, kind="stable")[:, :3]
                pred = top3[:, 0]
                require(np.array_equal(np.asarray([int(r[prefix + "_pred"]) for r in oof]), pred),
                        f"fold {fold} {prefix}: CSV pred differs from NPZ argmax")
                conf = np.asarray([float(r[prefix + "_conf"]) for r in oof])
                expected_conf = probs[np.arange(len(oof)), pred].astype(np.float64)
                require(np.all(np.abs(conf - expected_conf) <= base.TOL),
                        f"fold {fold} {prefix}: CSV conf differs from NPZ probability")
                require([r[prefix + "_top3"] for r in oof]
                        == [";".join(map(str, row)) for row in top3],
                        f"fold {fold} {prefix}: CSV top3 differs from NPZ order")
        return True
    check("fold_npz_csv_alignment", fold_alignment)

    def merged():
        grouped = summary.get("grouped_cv") or {}
        merged_oof = loaded["merged_oof"]
        arrays = loaded["merged_npz"]
        n = len(folds)
        require(grouped.get("n_oof") == len(merged_oof) == n, "reported OOF count differs from folds.csv")
        if not allow_test_fixture:
            require(n == FORMAL_N, "formal delivery must contain exactly 7182 OOF samples")
        order = [row["relative_path"] for fold in range(5) for row in folds if int(row["fold"]) == fold]
        require([row["relative_path"] for row in merged_oof] == order,
                "merged OOF order is not fold-major manifest order")
        for key in ("relative_path", "sample_id", "pixel_sha256", "fold", "true_index"):
            require(arrays[key].shape == (n,), f"merged NPZ {key}: expected vector of OOF length")
            if key in ("fold", "true_index"):
                expected = np.asarray([int(row[key]) for row in merged_oof], dtype=np.int64)
            else:
                expected = np.asarray([row[key] for row in merged_oof])
            require(np.array_equal(arrays[key], expected), f"merged NPZ/CSV alignment differs: {key}")
        require(list(arrays["classes"]) == base.CLASSES, "merged NPZ class order")
        require(len({row["sample_id"] for row in merged_oof}) == n
                and len({row["pixel_sha256"] for row in merged_oof}) == n, "duplicate OOF samples")
        for fold in range(5):
            expected_rows = [row for row in folds if int(row["fold"]) == fold]
            chunk = merged_oof[sum(len([r for r in folds if int(r["fold"]) == k]) for k in range(fold)):][:len(expected_rows)]
            base.compare(chunk, loaded["fold_oof"][fold], f"merged/fold {fold} CSV")
            fold_npz = loaded["fold_npz"][fold]
            for prefix in ("zs_probs", "ft_probs"):
                recomputed = arrays[prefix][
                    sum(len([r for r in folds if int(r["fold"]) == k]) for k in range(fold)):][:len(expected_rows)]
                require(np.array_equal(recomputed, fold_npz[prefix]),
                        f"merged {prefix} fold {fold} differs from the per-fold file")
        y = arrays["true_index"].astype(np.int64)
        fold_index = arrays["fold"]
        require(len(np.unique(y)) == (FORMAL_TARGET_CLASSES if not allow_test_fixture else len(np.unique(y))),
                "OOF must cover exactly 32 target classes")
        computed = {}
        arms = (("zs", "zeroshot"), ("ft", "finetuned"))
        for prefix, name in arms:
            probs = arrays[prefix + "_probs"]
            require(probs.shape == (n, 38) and probs.dtype.kind == "f", f"{name}: merged probabilities shape")
            error = float(np.max(np.abs(probs.astype(np.float64).sum(axis=1) - 1)))
            require(error <= base.TOL, f"{name}: merged rows do not sum to one ({error})")
            per_fold = [{"fold": fold, **base.metrics(probs[fold_index == fold], y[fold_index == fold])}
                        for fold in range(5)]
            means, stds = base.fold_stats(per_fold)
            computed[name] = {"per_fold": per_fold, "fold_mean": means, "fold_std": stds,
                             "std_ddof": 1, "overall_oof": base.metrics(probs, y)}
        diffs = [{"fold": fold, **base.delta(ft, zs)} for fold, ft, zs in
                 zip(range(5), computed["finetuned"]["per_fold"], computed["zeroshot"]["per_fold"])]
        means, stds = base.fold_stats(diffs)
        computed["paired_delta"] = {
            "direction": "finetuned minus zeroshot on identical held-out samples",
            "per_fold": diffs, "fold_mean": means, "fold_std": stds, "std_ddof": 1,
            "folds_better_top1": sum(row["top1_acc"] > 0 for row in diffs), "n_folds": 5,
            "overall_oof": base.delta(computed["finetuned"]["overall_oof"], computed["zeroshot"]["overall_oof"]),
        }
        base.compare(grouped.get("metrics"), computed, "grouped_cv.metrics")
        report["recomputed"]["metrics"] = {name: computed[name]["overall_oof"]["top1_acc"] for name in computed}
    check("merged_alignment_and_recomputed_metrics", merged)

    def full_refit():
        if mode == "grouped-cv":
            require("full_membership" not in loaded or loaded["full_membership"] is None,
                    "grouped-only delivery must not fabricate a full refit")
            require(summary.get("full_refit") is None, "grouped-only summary must not claim a full refit")
            return
        fr = summary.get("full_refit")
        require(isinstance(fr, dict), "full_refit block missing for a full-refit delivery")
        require(fr.get("holdout_metrics") is None,
                "full-refit artifact must not report a holdout metric")
        require(str(fr.get("warning", "")).lower().find("no independent") >= 0,
                "full refit must state that it has no independent estimate")
        for key, value in fr.items():
            if key in ("holdout_metrics", "warning", "file", "sha256"):
                continue
            if HOLDOUT_KEY.search(key) and value is not None:
                raise ValueError(f"full-refit block reports a holdout-like metric: {key}={value!r}")
        require(fr.get("n_train") == len(folds) and fr.get("epochs") == 4, "full refit must train all images for four epochs")
        path = root / str(fr.get("file"))
        require(path.name == "swin_t_plantwild_full_refit.pt" and path.is_file(), "full-refit checkpoint missing")
        require(fr.get("sha256") == base.sha256_file(path), "full-refit checkpoint SHA256 differs")
        full = loaded["full_membership"]
        require(full is not None, "full_membership.json missing")
        full_meta = (loaded["full_ck"] or {}).get("training") or {}
        require(full_meta.get("manifest_sha256") == base.sha256_file(root / "full_membership.json"),
                "full membership file hash mismatch")
        require(full_meta.get("n_eval") == 0, "full refit membership contains an eval split")
        items = full["items"]
        require(len(items) == len(folds), "full refit membership must cover every retained image")
        for row, item in zip(folds, items):
            require(item.get("relative_path") == row["relative_path"], "full membership order")
            require(item.get("split") == "train", "full membership must be all train")
            require(str(item.get("file_sha256")) == str(row["sample_id"]),
                    f"full membership file hash differs at {row['relative_path']}")
            for key in ("pixel_sha256", "true_index", "true_class"):
                require(str(item.get(key)) == str(row[key]), f"full membership {key} differs")
        history = base.read_json(root / "full_history.json")
        require(len(history) == 4 and [row["epoch"] for row in history] == [1, 2, 3, 4],
                "full refit must log four complete epochs")
        for row in history:
            require(row.get("n_train_seen") == len(folds), "full refit epoch did not consume every image")
            require(math.isfinite(float(row.get("train_loss"))), "full refit non-finite loss")
        checkpoint = loaded["full_ck"]
        require(checkpoint is not None, "full-refit checkpoint could not be loaded")
        require(checkpoint.get("epoch") == 4, "full-refit checkpoint is not the end of epoch four")
        require(checkpoint.get("classes") == base.CLASSES, "full-refit class order")
        require(checkpoint.get("args") == {"model": "swin_t", "img_size": 224}, "full-refit args")
        require(checkpoint.get("training") == full_meta,
                "full-refit checkpoint training membership differs from full_membership.json")
        check_state(checkpoint.get("model"), path, allow_test_fixture)
        report["recomputed"]["full_refit"] = {"n_train": len(folds), "holdout": None}
    check("full_refit_trains_all_without_holdout", full_refit)

    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("result_dir", type=Path, help="Target delivery output directory")
    parser.add_argument("--out", type=Path, help="Also write the compact verification JSON here")
    parser.add_argument("--expected-manifest", type=Path, help="Frozen expected_manifest.json for hash re-check")
    parser.add_argument("--source-hashes", type=Path, help="Frozen source_overlap_hashes.json for hash re-check")
    parser.add_argument("--group-manifest", type=Path, help="Frozen group_manifest.json for hash re-check")
    parser.add_argument("--allow-test-fixture", action="store_true",
                        help="Unit-test fixtures only: relax 7182/32-class/state-dict pins")
    args = parser.parse_args(argv)
    report = verify(args.result_dir, args.expected_manifest, args.source_hashes, args.group_manifest,
                    args.allow_test_fixture)
    if args.out:
        try:
            target = args.out.resolve()
            reserved = {"summary.json", "data_audit.json", "folds.csv", "oof.csv", "probabilities.npz",
                        "classes.json", "group_manifest.json"}
            require(not (target.parent == args.result_dir.resolve() and target.name in reserved),
                    "--out must not overwrite a result artifact")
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
