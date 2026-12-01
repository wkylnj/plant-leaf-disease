"""Kaggle-only PlantWild checkpoint delivery and grouped-CV sensitivity.

Uses the original exact-deduplicated 7182 images and the original 38-way head.
Grouped CV evaluates every image once, saving independently held-out checkpoints.
Full refit saves a deployment candidate; it has NO independent accuracy estimate.
No local training is allowed; --prepare-only audits inputs without constructing a model.
"""
from __future__ import annotations

from dataclasses import asdict

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

import finetune_plantwild as base
from data import build_transforms
from finetune_plantdoc import ItemsDataset, seed_everything, split_param_groups
from models import build_model

PROTOCOL = "plantwild_target_delivery_v1"
SOURCE_SHA256 = "4931e6761a8d24caa8dc817c59d030fd2f04d13041c8c2d165268ddd09609a59"
FIXED = {"folds": 5, "epochs": 4, "img_size": 224, "batch_size": 64,
         "backbone_lr": 1e-4, "head_lr": 1e-3, "weight_decay": 1e-4,
         "label_smoothing": 0.1, "seed": 42, "num_workers": 2, "threads": 4,
         "limit_per_class": 0, "limit_batches": 0, "folds_to_run": 0,
         "is_smoke": False, "init": "pv"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check_group_plan(plan, rows, expected_manifest):
    """Strict identity/coverage and group-disjoint fold validation, without images."""
    if plan.get("base_manifest_sha256") != base.file_sha256(expected_manifest):
        raise ValueError("Grouped plan does not bind the supplied frozen base manifest")
    entries = plan.get("folds")
    if not isinstance(entries, list) or len(entries) != len(rows):
        raise ValueError("Grouped plan coverage differs from retained dataset")
    actual = {row["relative_path"]: row for row in rows}
    planned, group_fold, seen_labels = {}, {}, [set() for _ in range(5)]
    for item in entries:
        path = item.get("relative_path", item.get("path"))
        if not isinstance(path, str) or path.startswith("/") or "\\" in path or any(p in ("", ".", "..") for p in path.split("/")):
            raise ValueError("Unsafe grouped-manifest path")
        if path in planned or path not in actual:
            raise ValueError("Duplicate or unexpected grouped-manifest path")
        row = actual[path]
        for key in ("file_sha256", "pixel_sha256", "true_class"):
            if item.get(key) != row[key]:
                raise ValueError(f"Grouped sample identity differs: {path}/{key}")
        label = item.get("label", item.get("true_index"))
        if type(label) is not int or label != row["true_index"]:
            raise ValueError("Grouped class index differs")
        fold, group = item.get("fold"), item.get("group")
        if type(fold) is not int or fold not in range(5) or not isinstance(group, str) or not group:
            raise ValueError("Invalid grouped fold/group")
        if group in group_fold and group_fold[group] != fold:
            raise ValueError("One near-duplicate group crosses folds")
        group_fold[group] = fold
        seen_labels[fold].add(label)
        planned[path] = item
    if set(actual) != set(planned) or set(group_fold.values()) != set(range(5)):
        raise ValueError("Incomplete grouped five-fold assignment")
    labels = {row["true_index"] for row in rows}
    if any(values != labels for values in seen_labels):
        raise ValueError("Every grouped validation fold must contain all 32 target classes")
    return [planned[row["relative_path"]] for row in rows]


def save_membership(out, rows, classes, mode, fold, source_hash, group_hash):
    filename = "full_membership.json" if fold is None else f"fold_{fold}_membership.json"
    entries = [{key: row[key] for key in ("relative_path", "file_sha256", "pixel_sha256", "true_index", "true_class", "group") if key in row}
               | {"split": "eval" if fold is not None and row["fold"] == fold else "train"}
               for row in rows]
    base.write_json(out / filename, {"schema_version": 1, "classes": classes, "items": entries})
    return {"protocol": PROTOCOL, "mode": mode, "fold": fold,
            "source_checkpoint_sha256": source_hash, "manifest_file": filename,
            "manifest_sha256": base.file_sha256(out / filename),
            "n_train": sum(r["split"] == "train" for r in entries),
            "n_eval": sum(r["split"] == "eval" for r in entries),
            "group_manifest_sha256": group_hash}


def full_refit(state, classes, items, args, out, membership, log):
    """Fixed final epoch on every retained image; never computes training accuracy."""
    seed_everything(args.seed)
    np.random.seed(args.seed)
    model, meta = build_model("swin_t", len(classes), pretrained=False)
    model.load_state_dict(state, strict=True)
    model.to("cuda")
    ds = ItemsDataset(items, list(range(len(items))), build_transforms(args.img_size, train=True, strong=False))
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                        shuffle=True, drop_last=False, pin_memory=True,
                        persistent_workers=args.num_workers > 0,
                        generator=torch.Generator().manual_seed(args.seed))
    backbone, head = split_param_groups(model, "swin_t")
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.backbone_lr},
                                   {"params": head, "lr": args.head_lr}], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.backbone_lr * 0.01)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda")
    history, started = [], time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        rates = [g["lr"] for g in optimizer.param_groups]
        for x, y in loader:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = criterion(model(x), y)
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite full-refit training loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(y)
            seen += len(y)
        if seen != len(items):
            raise ValueError("Full refit epoch did not consume every retained sample")
        scheduler.step()
        history.append({"epoch": epoch + 1, "n_train_seen": seen, "train_loss": total / seen,
                        "lr_backbone": rates[0], "lr_head": rates[1]})
        base.write_json(out / "full_history.json", history)
        log(f"full-refit epoch={epoch+1}/{args.epochs}, seen={seen}, loss={total / seen:.6f}")
    path = out / "swin_t_plantwild_full_refit.pt"
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "classes": classes, "args": {"model": "swin_t", "img_size": args.img_size},
                "epoch": args.epochs, "meta": asdict(meta), "training": membership,
                "selection": "Fixed four epochs; all retained target images; no holdout score"}, path)
    del model, optimizer, scheduler, scaler, loader
    torch.cuda.empty_cache()
    return {"file": path.name, "sha256": base.file_sha256(path), "n_train": len(items),
            "epochs": args.epochs, "training_s": time.perf_counter() - started,
            "holdout_metrics": None, "warning": "Full-data refit has no independent test estimate."}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("grouped-cv", "full-refit", "both"), required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--plantwild-root", type=Path, required=True)
    parser.add_argument("--source-hashes", type=Path, required=True)
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument("--group-manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.mode != "full-refit" and not args.group_manifest:
        parser.error("--group-manifest is required for grouped-cv/both")
    for key, value in FIXED.items():
        setattr(args, key, value)
    return args


def main(argv=None):
    args = parse_args(argv)
    # Explicit guard before any model construction/optimisation.
    if not args.prepare_only and (not Path("/kaggle/working").is_dir() or not torch.cuda.is_available()):
        raise RuntimeError("Training is restricted to Kaggle CUDA; use --prepare-only for local data validation")
    for path in (args.ckpt, args.source_hashes, args.expected_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    if base.file_sha256(args.ckpt) != SOURCE_SHA256:
        raise ValueError("Source checkpoint differs from the frozen Swin-T PV reference")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    classes = list(ck["classes"])
    if ck.get("args", {}).get("model") != "swin_t" or len(classes) != 38 or len(set(classes)) != 38:
        raise ValueError("Expected original ordered 38-class Swin-T source checkpoint")
    root, out = args.plantwild_root.resolve(), args.out_dir.resolve()
    if not root.is_dir() or out == root or out.is_relative_to(root):
        raise ValueError("Missing dataset or unsafe output location")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Output must be an unused directory")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.log").open("x", encoding="utf-8") as fh:
        def log(text):
            print(text, flush=True)
            print(text, file=fh, flush=True)
        items, rows, fold_of, audit = base.prepare_data(root, classes, args, out, log)
        if len(rows) != 7182 or len({r["true_index"] for r in rows}) != 32:
            raise ValueError("Frozen target membership must contain exactly 7182 images and 32 target classes")
        group_hash = None
        if args.group_manifest:
            aligned = check_group_plan(read_json(args.group_manifest), rows, args.expected_manifest)
            group_hash = base.file_sha256(args.group_manifest)
            fold_of = [r["fold"] for r in aligned]
            for row, group_row in zip(rows, aligned):
                row.update({"fold": group_row["fold"], "group": group_row["group"]})
            base.write_csv(out / "folds.csv", (*base.FOLD_FIELDS, "group"), rows)
            base.write_json(out / "group_manifest.json", read_json(args.group_manifest))
            # audit and CSV must describe the same actual grouped split.
            base.write_json(out / "data_audit.json", audit)
        memberships = {}
        if args.mode in ("grouped-cv", "both"):
            memberships = {f: save_membership(out, rows, classes, "grouped-cv", f, SOURCE_SHA256, group_hash) for f in range(5)}
        full_membership = (save_membership(out, rows, classes, "full-refit", None, SOURCE_SHA256, group_hash)
                           if args.mode in ("full-refit", "both") else None)
        summary = {"schema_version": 1, "protocol": PROTOCOL, "mode": args.mode,
                   "status": "prepared_only", "model": "swin_t", "classes": classes,
                   "config": FIXED, "source_checkpoint_sha256": SOURCE_SHA256,
                   "group_manifest_sha256": group_hash,
                   "expected_manifest_sha256": base.file_sha256(args.expected_manifest),
                   "source_overlap_sha256": base.file_sha256(args.source_hashes),
                   "script_sha256": base.file_sha256(Path(__file__)),
                   "base_script_sha256": base.file_sha256(Path(base.__file__)),
                   "n_retained": len(rows), "grouped_cv": None, "full_refit": None,
                   "limitations": ["38-way source head; only 32 true target classes are represented.",
                                   "Candidate-group sensitivity covers retrieved edges only.",
                                   "Swin-T is a predeclared historical reference, not selected on these OOF scores.",
                                   "Full-data refit has no independent generalisation estimate."]}
        base.write_json(out / "summary.json", summary)
        if args.prepare_only:
            log("Prepared exact dataset/membership manifests; no model was constructed or trained")
            return 0
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        if memberships:
            args.save_checkpoints, args.checkpoint_membership = True, memberships
            results = [base.run_fold(f, "swin_t", ck["model"], classes, items, rows, fold_of,
                                     args, torch.device("cuda"), out, log) for f in range(5)]
            if any(r is None for r in results):
                raise ValueError("Incomplete grouped CV")
            n, metrics = base.collect_results(results, classes, out)
            if n != len(rows):
                raise ValueError("Incomplete grouped OOF coverage")
            summary["grouped_cv"] = {"n_oof": n, "metrics": metrics, "folds": [r[0] for r in results]}
            base.write_json(out / "summary.json", summary)
        if full_membership:
            summary["full_refit"] = full_refit(ck["model"], classes, items, args, out, full_membership, log)
        summary["status"] = "completed"
        base.write_json(out / "summary.json", summary)
        log("Completed target delivery artifacts; independent revalidation is still required")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
