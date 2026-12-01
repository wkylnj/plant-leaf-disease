"""PlantWild v1 supervised adaptation: fixed five-fold, final-epoch evaluation.

Run from the repository root; relative CLI paths resolve against the current directory.
All artifacts go to the required --out-dir, which must not contain an earlier run.
Default source: ml/runs/swin_t_224_15ep/best.pt; the 38 checkpoint classes keep
exactly their original output order. No pretrained download is performed.

Pixel hash contract (also used by --source-hashes):
  sha256(b"RGB\\0" + struct.pack("<II", width, height) + rgb.tobytes())
where rgb = PIL.Image.open(path).convert("RGB"), with no EXIF transposition.
--source-hashes accepts a JSON list of pixel-hash strings, or
  {"pixel_hash_algorithm": "sha256_rgb_v1", "pixel_sha256": ["..."],
   "provenance": {...}}
The optional provenance is preserved in data_audit.json, not interpreted.
--expected-manifest accepts a JSON list of records, or {"items": [...]}; each
record has relative_path and file_sha256, and optionally pixel_sha256. It is
checked against the complete mapped scan BEFORE exclusions or smoke limits.

Exact file/pixel duplicates are removed BEFORE deterministic stratification.
Conflicting-label groups are entirely excluded; otherwise keep the first
relative path. Source-domain pixel overlaps are excluded if hashes are supplied.
These checks do not identify resized/cropped images or images of the same leaf.

The complete default protocol is five folds, four epochs, 224px, batch 64,
AdamW(backbone_lr=1e-4, head_lr=1e-3, wd=1e-4), epoch cosine, label smoothing
0.1, seed 42, build_transforms(train=True, strong=False). Every fold starts
from the same PV checkpoint. Only the final epoch is evaluated: there is no
validation-based epoch/hyperparameter selection. Changes to protocol settings,
limits, partial folds, or prepare-only are explicitly marked as smoke.

Artifacts: data_audit.json (every mapped file and exclusion), folds.csv,
classes.json, summary.json, run.log, fold_<k>_oof.csv/probabilities.npz and
combined oof.csv/probabilities.npz. CSV/NPZ rows follow unshuffled loader order;
NPZ stores classes, paths, hashes, folds, true_index, zs_probs, ft_probs.
--limit-batches limits training batches only; validation always covers its fold.
"""
from __future__ import annotations

from dataclasses import asdict

import argparse
import csv
import hashlib
import json
import os
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data import build_transforms  # noqa: E402
from eval_crossdomain import crop_of_folder  # noqa: E402
from eval_plantwild import PlantWildDataset, is_healthy  # noqa: E402
from finetune_plantdoc import (  # noqa: E402
    ItemsDataset, make_stratified_folds, mean_std, seed_everything,
    split_param_groups,
)
from models import build_model  # noqa: E402
from plantwild_map import mapped_classes  # noqa: E402

PIXEL_HASH_ALGORITHM = "sha256_rgb_v1"
METRICS = ("top1_acc", "top3_acc", "macro_f1", "crop_acc", "mean_conf")
OOF_FIELDS = (
    "relative_path", "sample_id", "pixel_sha256", "fold", "true_index",
    "true_class", "healthy", "zs_pred", "zs_conf", "zs_top3",
    "ft_pred", "ft_conf", "ft_top3",
)
FOLD_FIELDS = (
    "relative_path", "sample_id", "pixel_sha256", "fold", "true_index",
    "true_class", "healthy",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pixel_sha256(path: Path) -> tuple[str, int, int]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.load()
        w, h = rgb.size
        digest = hashlib.sha256(
            b"RGB\0" + struct.pack("<II", w, h) + rgb.tobytes()
        ).hexdigest()
    return digest, w, h


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, fields, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_source_hashes(path: Path | None) -> tuple[set[str], dict]:
    if path is None:
        return set(), {"enabled": False, "note": "Source-domain overlap not checked."}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, list):
        values, provenance = payload, {}
    elif isinstance(payload, dict):
        algorithm = payload.get("pixel_hash_algorithm", PIXEL_HASH_ALGORITHM)
        if algorithm != PIXEL_HASH_ALGORITHM:
            raise ValueError(f"Unsupported source pixel hash algorithm: {algorithm}")
        values, provenance = payload.get("pixel_sha256"), payload.get("provenance", {})
    else:
        raise ValueError("source-hashes must be a JSON list or object")
    if not isinstance(values, list) or any(
        not isinstance(v, str) or len(v) != 64 or
        any(c not in "0123456789abcdefABCDEF" for c in v) for v in values
    ):
        raise ValueError("source-hashes pixel_sha256 must be a list of SHA256 hex strings")
    hashes = {v.lower() for v in values}
    return hashes, {
        "enabled": True, "name": path.name, "file_sha256": file_sha256(path),
        "pixel_hash_algorithm": PIXEL_HASH_ALGORITHM, "n_hashes": len(hashes),
        "provenance": provenance,
    }


def check_expected_manifest(path: Path | None, rows: list[dict]) -> dict:
    if path is None:
        return {"enabled": False}
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    expected = payload.get("items") if isinstance(payload, dict) else payload
    if not isinstance(expected, list):
        raise ValueError("expected-manifest must be a list or an object with items")
    by_path = {}
    for row in expected:
        if not isinstance(row, dict) or not row.get("relative_path") or not row.get("file_sha256"):
            raise ValueError("Each expected-manifest item requires relative_path and file_sha256")
        rel = row["relative_path"]
        if rel in by_path:
            raise ValueError(f"Duplicate expected-manifest path: {rel}")
        by_path[rel] = row
    actual = {r["relative_path"]: r for r in rows}
    missing, extra = sorted(by_path.keys() - actual.keys()), sorted(actual.keys() - by_path.keys())
    mismatches = []
    for rel in sorted(by_path.keys() & actual.keys()):
        wanted, found = by_path[rel], actual[rel]
        for key in ("file_sha256", "pixel_sha256"):
            if key in wanted and wanted[key] != found.get(key):
                mismatches.append({"relative_path": rel, "field": key,
                                   "expected": wanted[key], "actual": found.get(key)})
    return {
        "enabled": True, "name": path.name, "file_sha256": file_sha256(path),
        "n_expected": len(expected), "matched": not (missing or extra or mismatches),
        "missing": missing, "unexpected": extra, "hash_mismatches": mismatches,
    }


def prepare_data(root: Path, classes: list[str], args, out_dir: Path, log):
    source_hashes, source_info = load_source_hashes(args.source_hashes)
    catalog = PlantWildDataset(root, classes, transform=None)
    rows = []
    for k, (path, label, folder) in enumerate(sorted(catalog.items, key=lambda it: it[0].relative_to(root).as_posix())):
        row = {
            "relative_path": path.relative_to(root).as_posix(),
            "true_index": label, "true_class": folder, "healthy": int(is_healthy(folder)),
            "status": "candidate",
        }
        try:
            row["file_sha256"] = row["sample_id"] = file_sha256(path)
            row["pixel_sha256"], row["width"], row["height"] = pixel_sha256(path)
        except Exception as exc:
            row["status"] = "decode_or_read_error"
            row["error_type"] = type(exc).__name__
        rows.append(row)
        if (k + 1) % 1000 == 0:
            log(f"Audit: hashed/decoded {k + 1}/{len(catalog.items)} mapped images")
    manifest_info = check_expected_manifest(args.expected_manifest, rows)

    # Union both exact-file and exact-RGB matches. This also handles transitive
    # groups before deciding whether a group has conflicting labels.
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(b)] = find(a)

    for key in ("file_sha256", "pixel_sha256"):
        first = {}
        for i, row in enumerate(rows):
            if row["status"] != "candidate":
                continue
            digest = row[key]
            if digest in first:
                union(first[digest], i)
            else:
                first[digest] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["status"] == "candidate":
            groups[find(i)].append(i)
    duplicate_groups = []
    for indices in groups.values():
        # rows are globally sorted by relative path, so the first is canonical.
        group = [rows[i] for i in indices]
        conflict = len({r["true_index"] for r in group}) > 1
        source_match = any(r["pixel_sha256"] in source_hashes for r in group)
        if len(group) > 1:
            duplicate_groups.append({
                "relative_paths": [r["relative_path"] for r in group],
                "true_indices": sorted({r["true_index"] for r in group}),
                "cross_label": conflict,
                "same_file_sha256": len({r["file_sha256"] for r in group}) == 1,
                "same_pixel_sha256": len({r["pixel_sha256"] for r in group}) == 1,
                "source_overlap": source_match,
            })
        for j, row in enumerate(group):
            if conflict:
                row["status"] = "cross_label_duplicate"
            elif source_match:
                row["status"] = "source_pixel_overlap"
            elif j:
                row["status"] = "same_label_duplicate"
                row["duplicate_of"] = group[0]["relative_path"]
            else:
                row["status"] = "retained"
            row["source_pixel_overlap"] = row["pixel_sha256"] in source_hashes

    counts_before_limit = Counter(r["true_class"] for r in rows if r["status"] == "retained")
    limited = Counter()
    for row in rows:
        if row["status"] == "retained":
            label = row["true_class"]
            if args.limit_per_class and limited[label] >= args.limit_per_class:
                row["status"] = "smoke_limit_per_class"
            else:
                limited[label] += 1
    kept = [r for r in rows if r["status"] == "retained"]
    target_classes = [c for c in classes if c in set(mapped_classes())]
    counts = Counter(r["true_class"] for r in kept)
    deficient = {c: counts[c] for c in target_classes if counts[c] < args.folds}
    unexpected = sorted(set(counts) - set(target_classes))
    audit = {
        "dataset": "PlantWild v1 mapped subset", "schema_version": 1,
        "pixel_hash_algorithm": PIXEL_HASH_ALGORITHM,
        "pixel_hash_definition": "sha256(b'RGB\\0'+struct.pack('<II',width,height)+PIL_RGB.tobytes()); no EXIF transpose",
        "deduplication": "Union of exact file SHA256 or exact decoded RGB SHA256; cross-label groups entirely excluded; same-label groups keep lexicographically first relative path.",
        "limitation": "Exact duplicates only; resized/cropped/same-leaf near duplicates are not ruled out.",
        "source_hashes": source_info, "expected_manifest": manifest_info,
        "source_overlap_matches": sum(bool(r.get("source_pixel_overlap")) for r in rows),
        "n_scanned_mapped": len(rows), "n_retained_before_smoke_limit": sum(counts_before_limit.values()),
        "n_retained": len(kept), "status_counts": dict(Counter(r["status"] for r in rows)),
        "unmapped_folders_skipped": catalog.skipped, "missing_pv_classes": catalog.missing,
        "classes": classes, "expected_target_classes": target_classes,
        "n_target_classes": len(counts), "per_class_before_smoke_limit": dict(sorted(counts_before_limit.items())),
        "per_class_retained": {c: counts[c] for c in target_classes},
        "classes_below_folds": deficient, "unexpected_target_classes": unexpected,
        "duplicate_groups": duplicate_groups, "items": rows,
    }
    write_json(out_dir / "data_audit.json", audit)
    if manifest_info.get("matched") is False:
        raise ValueError("Target dataset does not match expected-manifest; see data_audit.json")
    if not kept:
        raise ValueError("No target samples remain after audit/exclusions")
    if unexpected:
        raise ValueError("Unexpected target classes outside PlantWild mapping; see data_audit.json")
    if deficient and not args.is_smoke:
        raise ValueError("Every mapped target class must have >=5 samples before training; see data_audit.json")
    items = [(root / r["relative_path"], r["true_index"], r["true_class"]) for r in kept]
    folds = make_stratified_folds(items, args.folds, args.seed)
    for row, fold in zip(kept, folds):
        row["fold"] = fold
    write_csv(out_dir / "folds.csv", FOLD_FIELDS, kept)
    write_json(out_dir / "classes.json", classes)
    # Include split membership in the full audit as well as folds.csv.
    write_json(out_dir / "data_audit.json", audit)
    log(f"Audit complete: scanned={len(rows)}, retained={len(kept)}, classes={len(counts)}, statuses={audit['status_counts']}")
    return items, kept, folds, audit


def basic_metrics(probs: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    n = len(y)
    if not n:
        return {"n": 0, "correct": 0, "crop_correct": 0,
                **{key: None for key in METRICS}, "true_class_indices": []}
    order = np.argsort(-probs, axis=1, kind="stable")[:, :3]
    pred = order[:, 0]
    labels = np.unique(y)
    f1 = []
    for label in labels:
        tp = int(np.sum((pred == label) & (y == label)))
        fp = int(np.sum((pred == label) & (y != label)))
        fn = int(np.sum((pred != label) & (y == label)))
        f1.append(2 * tp / (2 * tp + fp + fn))
    crops = np.asarray([crop_of_folder(c) for c in classes])
    correct = int(np.sum(pred == y))
    crop_correct = int(np.sum(crops[pred] == crops[y]))
    return {
        "n": n, "correct": correct, "crop_correct": crop_correct,
        "top1_acc": correct / n,
        "top3_acc": float(np.mean(np.any(order == y[:, None], axis=1))),
        "macro_f1": float(np.mean(f1)), "crop_acc": crop_correct / n,
        "mean_conf": float(probs[np.arange(n), pred].astype(np.float64).mean()),
        "true_class_indices": labels.tolist(),
    }


def prediction_metrics(probs: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    result = basic_metrics(probs, y, classes)
    healthy = np.asarray([is_healthy(classes[int(label)]) for label in y], dtype=bool)
    result["healthy"] = basic_metrics(probs[healthy], y[healthy], classes)
    result["diseased"] = basic_metrics(probs[~healthy], y[~healthy], classes)
    return result


@torch.no_grad()
def predict(model, loader, device, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities, labels = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        if logits.ndim != 2 or logits.shape[1] != num_classes:
            raise ValueError("Model output does not match checkpoint class order/dimension")
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels.append(y.numpy())
    probs, y = np.concatenate(probabilities), np.concatenate(labels)
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Nonfinite or unnormalised prediction probabilities")
    return probs, y


def save_oof(out_dir: Path, stem: str, rows: list[dict], zs: np.ndarray | None,
             ft: np.ndarray, classes: list[str]) -> None:
    expected = (len(rows), len(classes))
    if ft.shape != expected or (zs is not None and zs.shape != expected):
        raise ValueError(f"OOF probability shape mismatch: expected {expected}")
    ft_order = np.argsort(-ft, axis=1, kind="stable")[:, :3]
    zs_order = None if zs is None else np.argsort(-zs, axis=1, kind="stable")[:, :3]
    csv_rows = []
    for i, row in enumerate(rows):
        fp = int(ft_order[i, 0])
        record = {**{key: row[key] for key in FOLD_FIELDS}}
        if zs_order is None:
            record.update({"zs_pred": "", "zs_conf": "", "zs_top3": ""})
        else:
            zp = int(zs_order[i, 0])
            record.update({"zs_pred": zp, "zs_conf": float(zs[i, zp]),
                           "zs_top3": ";".join(str(int(k)) for k in zs_order[i])})
        record.update({"ft_pred": fp, "ft_conf": float(ft[i, fp]),
                       "ft_top3": ";".join(str(int(k)) for k in ft_order[i])})
        csv_rows.append(record)
    csv_name = "oof.csv" if not stem else f"{stem}_oof.csv"
    npz_name = "probabilities.npz" if not stem else f"{stem}_probabilities.npz"
    write_csv(out_dir / csv_name, OOF_FIELDS, csv_rows)
    payload = {
        "classes": np.asarray(classes),
        "relative_path": np.asarray([r["relative_path"] for r in rows]),
        "sample_id": np.asarray([r["sample_id"] for r in rows]),
        "pixel_sha256": np.asarray([r["pixel_sha256"] for r in rows]),
        "fold": np.asarray([r["fold"] for r in rows], dtype=np.int64),
        "true_index": np.asarray([r["true_index"] for r in rows], dtype=np.int64),
        "ft_probs": ft,
    }
    if zs is not None:
        payload["zs_probs"] = zs
    np.savez_compressed(out_dir / npz_name, **payload)


def run_fold(fold, model_name, state_dict, classes, items, rows, fold_of,
             args, device, out_dir, log):
    fold_seed = args.seed + fold
    seed_everything(fold_seed)
    np.random.seed(fold_seed)
    tr_idx = [i for i, f in enumerate(fold_of) if f != fold]
    va_idx = [i for i, f in enumerate(fold_of) if f == fold]
    if not tr_idx or not va_idx:
        log(f"Fold {fold}: skipped because train or validation is empty (smoke)")
        return None
    val_rows = [rows[i] for i in va_idx]
    train_ds = ItemsDataset(items, tr_idx, build_transforms(args.img_size, train=True, strong=False))
    val_ds = ItemsDataset(items, va_idx, build_transforms(args.img_size, train=False))
    common = {"batch_size": args.batch_size, "num_workers": args.num_workers,
              "pin_memory": device.type == "cuda"}
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    train_loader = DataLoader(
        train_ds, shuffle=True, drop_last=False,
        generator=torch.Generator().manual_seed(fold_seed),
        persistent_workers=args.num_workers > 0, **common,
    )
    # load_state_dict copies the source tensors; the checkpoint state is never
    # optimised or replaced by a model from an earlier fold.
    model, _meta = build_model(model_name, len(classes), pretrained=False)
    if args.init == "scratch":
        # M-11 control: identical architecture/optimiser/data, but no PlantVillage
        # weights. torchvision's default init is used as-is.
        log(f"Fold {fold}: random init (scratch control); n_train={len(tr_idx)}, "
            f"n_val={len(va_idx)}, seed={fold_seed}")
    else:
        model.load_state_dict(state_dict, strict=True)
        log(f"Fold {fold}: reset PV weights; n_train={len(tr_idx)}, n_val={len(va_idx)}, seed={fold_seed}")
    model.to(device)
    expected_y = np.asarray([r["true_index"] for r in val_rows], dtype=np.int64)
    if args.init == "scratch":
        # A randomly initialised model has no meaningful zero-shot baseline; the
        # "before" reference for this control is the PV-initialised run instead.
        zs = None
        zs_metrics = None
        log(f"Fold {fold}: zeroshot skipped (scratch init has no prior)")
    else:
        zs, y = predict(model, val_loader, device, len(classes))
        if not np.array_equal(y, expected_y):
            raise ValueError("Validation loader order disagrees with manifest order")
        zs_metrics = prediction_metrics(zs, y, classes)
        log(f"Fold {fold}: zeroshot top1={zs_metrics['top1_acc']:.6f} (n={len(y)})")

    backbone, head = split_param_groups(model, model_name)
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.backbone_lr},
         {"params": head, "lr": args.head_lr}], weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.backbone_lr * 0.01,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        loss_sum, n_seen, batches = 0.0, 0, 0
        lr_backbone, lr_head = (group["lr"] for group in optimizer.param_groups)
        for step, (x, target) in enumerate(train_loader):
            if args.limit_batches and step >= args.limit_batches:
                break
            x, target = x.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(x), target)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss at fold={fold}, epoch={epoch + 1}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(target)
            n_seen += len(target)
            batches += 1
        if not n_seen:
            raise ValueError("Training epoch processed no samples")
        scheduler.step()
        row = {"epoch": epoch + 1, "train_loss": loss_sum / n_seen,
               "n_train_seen": n_seen, "batches": batches,
               "lr_backbone": lr_backbone, "lr_head": lr_head}
        history.append(row)
        log(f"Fold {fold} epoch {epoch + 1}/{args.epochs}: loss={row['train_loss']:.6f}, "
            f"seen={n_seen}, batches={batches}, lr_backbone={lr_backbone:.8g}, lr_head={lr_head:.8g}")
        write_json(out_dir / f"fold_{fold}_history.json", history)
    ft, ft_y = predict(model, val_loader, device, len(classes))
    if not np.array_equal(ft_y, expected_y):
        raise ValueError("Finetuned prediction order disagrees with manifest order")
    ft_metrics = prediction_metrics(ft, ft_y, classes)
    result = {"fold": fold, "seed": fold_seed, "n_train": len(tr_idx),
              "n_val": len(va_idx), "epochs_ran": args.epochs,
              "init": args.init,
              "selection": "fixed final epoch; validation never used for selection",
              "training_s": time.perf_counter() - started, "history": history,
              "zeroshot": zs_metrics, "finetuned": ft_metrics}
    write_json(out_dir / f"fold_{fold}_summary.json", result)
    save_oof(out_dir, f"fold_{fold}", val_rows, zs, ft, classes)
    # Optional delivery artifacts do not affect training or epoch selection.
    # The independent target runner supplies a hashed, exact train/holdout manifest.
    if getattr(args, "save_checkpoints", False):
        membership = getattr(args, "checkpoint_membership", {}).get(fold)
        if membership is None:
            raise ValueError("Checkpoint export requires explicit train/holdout membership")
        checkpoint = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      "classes": list(classes), "epoch": args.epochs,
                      "args": {"model": model_name, "img_size": args.img_size},
                      "training": membership, "selection": result["selection"],
                      "meta": asdict(_meta)}
        target = out_dir / f"fold_{fold}_final.pt"
        torch.save(checkpoint, target)
        result["checkpoint"] = {"file": target.name, "sha256": file_sha256(target),
                                "membership_sha256": membership["manifest_sha256"]}
        write_json(out_dir / f"fold_{fold}_summary.json", result)
    zs_text = f"{zs_metrics['top1_acc']:.6f}" if zs_metrics else "n/a"
    log(f"Fold {fold} final: zs_top1={zs_text}, ft_top1={ft_metrics['top1_acc']:.6f}")
    del model, optimizer, scheduler, scaler, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result, val_rows, zs, ft


def fold_statistics(per_fold: list[dict]) -> tuple[dict, dict]:
    means, stds = {}, {}
    for metric in METRICS:
        values = [r[metric] for r in per_fold if r[metric] is not None]
        means[metric], stds[metric] = mean_std(values) if values else (None, None)
    for group in ("healthy", "diseased"):
        if per_fold and group in per_fold[0]:
            means[group], stds[group] = fold_statistics([r[group] for r in per_fold])
    return means, stds


def metric_delta(ft: dict, zs: dict) -> dict:
    delta = {key: ft[key] - zs[key] if ft[key] is not None and zs[key] is not None else None
             for key in METRICS}
    for group in ("healthy", "diseased"):
        if group in ft:
            delta[group] = metric_delta(ft[group], zs[group])
    return delta


def collect_results(results, classes, out_dir):
    all_rows, zs_arrays, ft_arrays = [], [], []
    for result, rows, zs, ft in results:
        all_rows.extend(rows)
        if zs is not None:
            zs_arrays.append(zs)
        ft_arrays.append(ft)
    if len({r["sample_id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate sample_id in combined OOF")
    if len({r["pixel_sha256"] for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate RGB pixels in combined OOF")
    ft = np.concatenate(ft_arrays)
    # Scratch control has no zero-shot stage: keep zs absent rather than inventing one.
    zs = np.concatenate(zs_arrays) if len(zs_arrays) == len(results) else None
    y = np.asarray([r["true_index"] for r in all_rows], dtype=np.int64)
    save_oof(out_dir, "", all_rows, zs, ft, classes)
    summaries = {"zeroshot": None, "paired_delta": None}
    kinds = [("finetuned", ft)] if zs is None else [("zeroshot", zs), ("finetuned", ft)]
    for kind, probs in kinds:
        per_fold = [{"fold": r[0]["fold"], **r[0][kind]} for r in results]
        fold_mean, fold_std = fold_statistics(per_fold)
        summaries[kind] = {"per_fold": per_fold, "fold_mean": fold_mean,
                           "fold_std": fold_std, "std_ddof": 1,
                           "std_note": "One observed fold has undefined sample std; represented as 0, not a variance estimate.",
                           "overall_oof": prediction_metrics(probs, y, classes)}
    if zs is not None:
        deltas = [{"fold": r[0]["fold"], **metric_delta(r[0]["finetuned"], r[0]["zeroshot"])}
                  for r in results]
        delta_mean, delta_std = fold_statistics(deltas)
        summaries["paired_delta"] = {
            "direction": "finetuned minus zeroshot on identical held-out samples",
            "per_fold": deltas, "fold_mean": delta_mean, "fold_std": delta_std,
            "std_ddof": 1, "folds_better_top1": sum(d["top1_acc"] > 0 for d in deltas),
            "n_folds": len(deltas),
            "overall_oof": metric_delta(summaries["finetuned"]["overall_oof"],
                                        summaries["zeroshot"]["overall_oof"]),
        }
    return len(all_rows), summaries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="PlantWild v1 fixed-protocol five-fold supervised adaptation")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ckpt", type=Path, help="PV checkpoint; default Swin-T best.pt")
    source.add_argument("--run-dir", type=Path, help="PV run directory containing best.pt")
    parser.add_argument("--plantwild-root", type=Path, default=ROOT / "data/raw/plantwild_subset")
    parser.add_argument("--out-dir", type=Path, required=True, help="Explicit, unused artifact directory")
    parser.add_argument("--source-hashes", type=Path, help="Optional source-domain RGB hash JSON; see module schema")
    parser.add_argument("--expected-manifest", type=Path, help="Optional strict mapped-dataset path/hash manifest")
    parser.add_argument("--prepare-only", action="store_true", help="Write audit and splits without constructing/training a model")
    parser.add_argument("--folds", type=int, choices=(5,), default=5)
    parser.add_argument("--folds-to-run", type=int, default=0, help="First N folds, 0=all; partial execution is smoke")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init", choices=("pv", "scratch"), default="pv",
                        help="pv=PlantVillage weights (main experiment); scratch=random init (M-11 control)")
    parser.add_argument("--limit-per-class", type=int, default=0, help="Post-audit deterministic first N paths per class; smoke")
    parser.add_argument("--limit-batches", type=int, default=0, help="Max training batches per epoch; validation is never truncated")
    args = parser.parse_args(argv)
    for key in ("epochs", "batch_size", "img_size", "threads"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    for key in ("num_workers", "limit_per_class", "limit_batches", "seed"):
        if getattr(args, key) < 0:
            parser.error(f"--{key.replace('_', '-')} must be nonnegative")
    if not 0 <= args.folds_to_run <= args.folds:
        parser.error("--folds-to-run must be between 0 and 5")
    if not 0 <= args.label_smoothing < 1:
        parser.error("--label-smoothing must be in [0, 1)")
    if not np.isfinite([args.backbone_lr, args.head_lr, args.weight_decay]).all() or min(args.backbone_lr, args.head_lr) <= 0 or args.weight_decay < 0:
        parser.error("Learning rates must be finite/positive; weight decay finite/nonnegative")
    standard = {"folds": 5, "epochs": 4, "img_size": 224, "batch_size": 64,
                "backbone_lr": 1e-4, "head_lr": 1e-3, "weight_decay": 1e-4,
                "label_smoothing": 0.1, "seed": 42}
    # --init is an experimental arm, not a protocol deviation: both "pv" and
    # "scratch" run the identical folds/epochs/optimiser. Do not mark it smoke.
    reasons = [f"nonstandard_{key}" for key, value in standard.items() if getattr(args, key) != value]
    reasons.extend(key for key in ("limit_per_class", "limit_batches", "prepare_only") if getattr(args, key))
    if 0 < args.folds_to_run < args.folds:
        reasons.append("partial_folds")
    args.smoke_reasons, args.is_smoke = reasons, bool(reasons)
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    ckpt = (args.ckpt if args.ckpt else args.run_dir / "best.pt" if args.run_dir
            else ROOT / "runs/swin_t_224_15ep/best.pt").resolve()
    root, out_dir = args.plantwild_root.resolve(), args.out_dir.resolve()
    if not ckpt.is_file() or not root.is_dir():
        raise FileNotFoundError("Checkpoint file or PlantWild root is missing")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError("--out-dir must be empty/new; smoke and full runs must use separate directories")
    if out_dir == root or out_dir.is_relative_to(root):
        raise ValueError("--out-dir must not be inside the raw dataset")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "run.log").open("w", encoding="utf-8") as log_file:
        def log(message):
            print(message, flush=True)
            print(message, file=log_file, flush=True)

        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        seed_everything(args.seed)
        np.random.seed(args.seed)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        classes = list(ck["classes"])
        if len(classes) != 38 or len(set(classes)) != 38 or not all(isinstance(c, str) for c in classes):
            raise ValueError("Checkpoint must have 38 unique ordered class names")
        model_name = str(ck.get("args", {}).get("model") or ckpt.parent.name.rsplit("_", 2)[0]).lower()
        if model_name not in ("swin_t", "resnet18"):
            raise ValueError("This fixed protocol requires a Swin-T or ResNet18 PlantVillage checkpoint")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log(f"PlantWild supervised adaptation: model={model_name}, device={device}, is_smoke={args.is_smoke}, prepare_only={args.prepare_only}")
        log("Exact-file/RGB audit first; no claim to eliminate resized/cropped/same-leaf near duplicates.")
        items, rows, fold_of, audit = prepare_data(root, classes, args, out_dir, log)
        fold_plan = []
        for fold in range(args.folds):
            tr = [i for i, f in enumerate(fold_of) if f != fold]
            va = [i for i, f in enumerate(fold_of) if f == fold]
            fold_plan.append({"fold": fold, "n_train": len(tr), "n_val": len(va),
                              "n_train_classes": len({items[i][1] for i in tr}),
                              "n_val_classes": len({items[i][1] for i in va})})
        config = {key: getattr(args, key) for key in (
            "folds", "epochs", "batch_size", "img_size", "backbone_lr", "head_lr",
            "weight_decay", "label_smoothing", "seed", "num_workers", "threads",
            "folds_to_run", "limit_per_class", "limit_batches",
        )}
        config.update({"optimizer": "AdamW", "scheduler": "CosineAnnealingLR per epoch",
                       "cosine_eta_min": args.backbone_lr * 0.01,
                       "train_transform": "build_transforms(img_size, train=True, strong=False)",
                       "val_transform": "build_transforms(img_size, train=False)",
                       "head_classes": 38, "fold_seed": "seed + zero-based fold index",
                       "selection": "Fixed final epoch; no early stopping or validation tuning",
                       "deterministic_algorithms": True, "cuda_amp": device.type == "cuda",
                       "init": args.init})
        source_info = audit["source_hashes"]
        scratch = args.init == "scratch"
        summary = {
            "schema_version": 1,
            "experiment": "scratch_control" if scratch else "supervised_domain_adaptation",
            "setting_note": ("Random initialisation; PlantVillage weights are NOT used. "
                             "Identical folds/epochs/optimiser to the supervised-adaptation run. "
                             "This is the M-11 control that separates pretraining from target data."
                             if scratch else
                             "Target-domain labels are used in training folds; not zero-shot generalisation. "
                             "Baseline and finetuned predictions use the same held-out samples and 38-class output."),
            "dataset": "PlantWild v1 mapped subset", "model": model_name,
            "status": "prepared_only" if args.prepare_only else "completed",
            "is_smoke": args.is_smoke, "smoke_reasons": args.smoke_reasons,
            "classes": classes, "config": config, "fold_plan": fold_plan,
            "source_checkpoint": ({"dataset": "none", "init": "torchvision default",
                                   "name": None, "run_name": None, "sha256": None,
                                   "epoch": None, "pv_val_acc": None} if scratch else
                                  {"dataset": "PlantVillage", "name": ckpt.name,
                                   "run_name": ckpt.parent.name, "sha256": file_sha256(ckpt),
                                   "epoch": ck.get("epoch"), "pv_val_acc": ck.get("val_acc")}),
            "data": {key: audit[key] for key in (
                "n_scanned_mapped", "n_retained_before_smoke_limit", "n_retained",
                "n_target_classes", "status_counts", "missing_pv_classes",
                "expected_target_classes", "per_class_retained", "classes_below_folds",
                "source_overlap_matches",
            )},
            "source_overlap_check": {k: v for k, v in source_info.items() if k != "provenance"},
            "expected_manifest_check": {k: v for k, v in audit["expected_manifest"].items()
                                        if k in ("enabled", "name", "file_sha256", "n_expected", "matched")},
            "hashes": {"pixel_hash_algorithm": PIXEL_HASH_ALGORITHM,
                       "data_audit_sha256": file_sha256(out_dir / "data_audit.json"),
                       "folds_csv_sha256": file_sha256(out_dir / "folds.csv"),
                       "classes_json_sha256": file_sha256(out_dir / "classes.json"),
                       "script_sha256": file_sha256(Path(__file__))},
            "limitations": [audit["limitation"],
                            "Source-domain exact RGB overlap is checked only if --source-hashes is supplied.",
                            "Historical 7453 mapped files can shrink after exact deduplication and source exclusions.",
                            "Deterministic splits and local algorithms do not guarantee bit-identical predictions across devices/library versions."],
            "metric_definition": {"prediction_space": "All 38 ordered checkpoint classes",
                                  "macro_f1": "Unweighted mean over classes actually present in true labels of the evaluated set; zero-denominator F1=0. Predictions remain 38-class.",
                                  "healthy_diseased": "Groups defined by true class name containing healthy; the same metrics are recomputed within each group.",
                                  "fold_std": "Sample standard deviation ddof=1; one fold represented as 0 with undefined-std note.",
                                  "top3_csv": "Semicolon-separated class indices, descending probability; stable class-index tie break."},
            "environment": {"torch": str(torch.__version__), "numpy": str(np.__version__),
                            "device": device.type},
            "n_available": len(items), "n": 0, "n_oof": 0,
            "folds_ran": 0, "fold_indices_ran": [], "epochs_ran": 0,
            "zeroshot": None, "finetuned": None, "paired_delta": None,
            "artifacts": {"audit": "data_audit.json", "folds": "folds.csv", "classes": "classes.json",
                          "log": "run.log", "summary": "summary.json"},
        }
        if not args.prepare_only:
            n_folds = args.folds_to_run or args.folds
            results = []
            for fold in range(n_folds):
                result = run_fold(fold, model_name, ck["model"], classes, items, rows,
                                  fold_of, args, device, out_dir, log)
                if result is not None:
                    results.append(result)
            if not results:
                raise ValueError("No folds could be evaluated")
            n_oof, metrics = collect_results(results, classes, out_dir)
            summary.update(metrics)
            summary.update({"n": n_oof, "n_oof": n_oof, "folds_ran": len(results),
                            "fold_indices_ran": [r[0]["fold"] for r in results],
                            "epochs_ran": args.epochs,
                            "training_folds": [r[0] for r in results]})
            summary["artifacts"].update({"oof": "oof.csv", "probabilities": "probabilities.npz",
                                         "per_fold_pattern": "fold_<zero_based_fold>_{oof.csv,probabilities.npz,history.json,summary.json}"})
            if not args.is_smoke and (len(results) != args.folds or n_oof != len(items)):
                raise ValueError("Full protocol did not evaluate every retained sample exactly once")
            zs_text = (f"{summary['zeroshot']['overall_oof']['top1_acc']:.6f}"
                       if summary.get("zeroshot") else "n/a")
            log(f"OOF complete: folds={len(results)}, n={n_oof}; "
                f"zs_top1={zs_text}, "
                f"ft_top1={summary['finetuned']['overall_oof']['top1_acc']:.6f}")
        write_json(out_dir / "summary.json", summary)
        log("RESULT_JSON_BEGIN")
        log(json.dumps(summary, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
        log("RESULT_JSON_END")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
