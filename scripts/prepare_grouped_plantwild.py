"""Freeze PlantWild7182 all-retrieved-candidate group sensitivity folds.

No model imports, predictions, accuracy-driven choices, training, or sample removal.
Run from any directory: python -B scripts/prepare_grouped_plantwild.py
Default output: ml/experiments/plantwild_group_sensitivity_v1.json
--check recomputes the protocol and compares it without overwriting anything.
Requires Pillow only for rechecking the current retained image bytes/RGB pixels.

The seeded histogram allocator is an explicitly versioned reproducible alternative
to StratifiedGroupKFold; it is NOT claimed to reproduce sklearn's splitter.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
NAME = "plantwild_group_sensitivity_v1"
ALGORITHM_VERSION = "all_candidate_cc_histogram_greedy_v1"
SEED, N_FOLDS = 42, 5
DATA_ROOT = "ml/data/raw/plantwild_subset"
BASE = "ml/artifacts/plantwild_cv_protocol/expected_manifest.json"
ARCHIVE = "_kaggle_out/plantwild_cv_v1/plantwild_swin_cv"
NEAR = "_kaggle_out/near_duplicate_audit"
OUTPUT = "ml/experiments/plantwild_group_sensitivity_v1.json"
SCHEMA = "ml/experiments/plantwild_group_sensitivity_v1.schema.json"
CHECKPOINT_SHA256 = "4931e6761a8d24caa8dc817c59d030fd2f04d13041c8c2d165268ddd09609a59"
BASE_CANONICAL_SHA256 = "5a1f0d191262aff50d225580161b419b0c4c83402958648490af54e4e01e17b5"
AUDIT_MANIFEST_SHA256 = "1bc91d350d6596002674583f48bd3f50d1af0131a2beac590ccb27dde6167c3a"
EXPECTED_TRAINING = {
    "folds": 5, "epochs": 4, "batch_size": 64, "img_size": 224,
    "backbone_lr": 1e-4, "head_lr": 1e-3, "weight_decay": 1e-4,
    "label_smoothing": 0.1, "seed": 42,
    "optimizer": "AdamW", "scheduler": "CosineAnnealingLR per epoch",
    "train_transform": "build_transforms(img_size, train=True, strong=False)",
    "val_transform": "build_transforms(img_size, train=False)",
    "head_classes": 38, "fold_seed": "seed + zero-based fold index",
    "selection": "Fixed final epoch; no early stopping or validation tuning",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"Missing/duplicate CSV headers: {path}")
        return list(reader)


def clean_relative(path):
    require(isinstance(path, str) and path and "\\" not in path,
            f"Expected nonempty POSIX relative path: {path!r}")
    p = PurePosixPath(path)
    require(not p.is_absolute() and ".." not in p.parts and ":" not in path
            and p.as_posix() == path, f"Unsafe/noncanonical path: {path!r}")
    return path


def unique_rows(rows, key):
    require(isinstance(rows, list), f"Expected list for {key}")
    out = {}
    for row in rows:
        rel = clean_relative(row[key])
        require(rel not in out, f"Duplicate path: {rel}")
        out[rel] = row
    return out


def base_manifest_digest(manifest):
    # Same whole-document semantic identity as verify_plantwild_cv.py.
    return sha256(canonical(manifest))


def connected_groups(paths, edges):
    """Undirected components of every supplied edge, including mixed labels."""
    paths = sorted(paths)
    require(len(paths) == len(set(paths)), "Duplicate component vertices")
    parent = {p: p for p in paths}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    for a, b in sorted(edges):
        require(a in parent and b in parent and a != b, "Invalid candidate endpoint")
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups = defaultdict(list)
    for path in paths:
        groups[find(path)].append(path)
    # Full digest makes group identity independent of pair enumeration and labels.
    return {"candidate_cc_" + sha256("\n".join(members).encode("utf-8")): members
            for members in sorted(groups.values())}


def seeded_key(*parts):
    return sha256((str(SEED) + "\0" + "\0".join(map(str, parts))).encode("utf-8"))


def allocate_folds(groups, labels):
    """Deterministic label-histogram greedy assignment, algorithm v1.

    Order: decreasing sum_c (group_count[c]/total_count[c])**2, decreasing
    group size, then SHA256(seed42 + group_id). For each group choose fold
    minimizing the change in objective
      (1/C)*sum_f,c (n_fc/N_c - 1/5)**2 + sum_f (n_f/N - 1/5)**2.
    Equal scores are broken by SHA256(seed42 + group_id + fold). There is
    one pass, no retries, accuracy inputs, or subsequent best-split selection.
    """
    counts = Counter(labels.values())
    n, c = len(labels), len(counts)
    require(n and c, "Cannot allocate an empty dataset")
    hist = {g: Counter(labels[p] for p in members) for g, members in groups.items()}
    priority = lambda g: (-math.fsum((v / counts[k]) ** 2 for k, v in sorted(hist[g].items())),
                          -len(groups[g]), seeded_key(g))
    totals, per_class, result = [0] * N_FOLDS, [Counter() for _ in range(N_FOLDS)], {}
    for group in sorted(groups, key=priority):
        size = len(groups[group])
        def score(fold):
            class_delta = math.fsum(
                ((per_class[fold][k] + v) ** 2 - per_class[fold][k] ** 2) / counts[k] ** 2
                for k, v in sorted(hist[group].items())) / c
            size_delta = ((totals[fold] + size) ** 2 - totals[fold] ** 2) / n ** 2
            return (class_delta + size_delta, seeded_key(group, fold))
        fold = min(range(N_FOLDS), key=score)
        result[group] = fold
        totals[fold] += size
        per_class[fold].update(hist[group])
    require(all(totals), "Allocator produced an empty fold")
    return result


def current_image_identity(args):
    from PIL import Image
    root, row = args
    path = root / row["relative_path"]
    require(path.resolve().is_relative_to(root.resolve()), "Image path escapes data root")
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.load()
        digest = sha256(b"RGB\0" + struct.pack("<II", *rgb.size) + rgb.tobytes())
    require(file_sha256(path) == row["file_sha256"], f"Current file hash mismatch: {row['relative_path']}")
    require(digest == row["pixel_sha256"], f"Current RGB hash mismatch: {row['relative_path']}")
    return row["relative_path"]


def load_frozen_inputs(repo):
    """Check original raw/retained identities and complete archived edge agreement."""
    expected = load_json(repo / BASE)
    raw_rows = expected["items"]
    require(len(raw_rows) == 7453, "Base manifest must contain all 7453 mapped samples")
    require(base_manifest_digest(expected) == BASE_CANONICAL_SHA256, "Unreviewed base manifest identity")
    raw = unique_rows(raw_rows, "relative_path")
    base = load_json(repo / ARCHIVE / "data_audit.json")
    scanned = unique_rows(base["items"], "relative_path")
    require(set(raw) == set(scanned), "Raw audit and base manifest path sets differ")
    for path, row in raw.items():
        for key in ("file_sha256", "pixel_sha256"):
            require(row[key] == scanned[path][key], f"Raw manifest identity mismatch: {path}:{key}")
    require(base["status_counts"] == {"retained": 7182, "cross_label_duplicate": 248,
                                      "same_label_duplicate": 23}, "Unexpected original deduplication counts")
    retained = {p: r for p, r in scanned.items() if r["status"] == "retained"}
    require(len(retained) == 7182, "Exactly 7182 retained samples are required")
    classes = base["classes"]
    require(len(classes) == 38 and len(set(classes)) == 38, "Preserve 38 checkpoint classes")
    folds = unique_rows(csv_rows(repo / ARCHIVE / "folds.csv"), "relative_path")
    require(set(folds) == set(retained), "Archived folds and retained paths differ")
    near = load_json(repo / NEAR / "plantwild_audit.json")
    summary = load_json(repo / NEAR / "plantwild_summary.json")
    require(near["root"] == DATA_ROOT, "Unexpected near-audit data root")
    records = unique_rows(near["records"], "relative_path")
    require(set(records) == set(retained), "Near audit and retained path sets differ")
    stable = [{k: r[k] for k in ("path", "file_sha256", "pixel_sha256", "fold", "true_class", "phash64", "dhash64")}
              for r in near["records"]]
    require(sha256(canonical(stable)) == near["manifest_sha256"] == AUDIT_MANIFEST_SHA256,
            "Near audit stable manifest identity changed")
    require(summary["manifest_sha256"] == near["manifest_sha256"] and summary["summary"] == near["summary"],
            "Near audit summary mismatch")
    for rel, row in retained.items():
        require(classes[row["true_index"]] == row["true_class"], "Checkpoint label order mismatch")
        require(row["sample_id"] == row["file_sha256"], "Unexpected sample_id definition")
        old, rec = folds[rel], records[rel]
        for key in ("sample_id", "pixel_sha256", "true_class", "true_index", "fold", "healthy"):
            require(str(old[key]) == str(row[key]), f"Archived folds identity mismatch: {rel}:{key}")
            require(rec[key] == row[key], f"Near-audit identity mismatch: {rel}:{key}")
        require(rec["file_sha256"] == row["file_sha256"], f"Near file hash mismatch: {rel}")
        require(rec["path"] == f"{DATA_ROOT}/{rel}", "Near-audit full path mismatch")
    require(len({r["true_index"] for r in retained.values()}) == 32, "Exactly 32 target classes required")
    require(len({r["file_sha256"] for r in retained.values()}) == 7182
            and len({r["pixel_sha256"] for r in retained.values()}) == 7182,
            "Original retained set must be exact-deduplicated")
    for rel, digest in near["provenance"]["source_files"].items():
        require(file_sha256(repo / rel) == digest, f"Near-audit source file changed: {rel}")
    pairs_csv = csv_rows(repo / NEAR / "plantwild_pairs.csv")
    require(len(pairs_csv) == len(near["pairs"]) == near["summary"]["candidate_pairs"] == 208,
            "All 208 retrieved candidate edges must be present")
    by_id = {p["pair_id"]: p for p in near["pairs"]}
    require(len(by_id) == 208 and {p["pair_id"] for p in pairs_csv} == set(by_id), "Candidate IDs differ")
    edges, seen = [], set()
    ordered = near["records"]
    for pair in pairs_csv:
        original = by_id[pair["pair_id"]]
        require(set(pair) == set(original), "Candidate CSV fields differ from audit JSON")
        require(all(pair[k] == str(v) for k, v in original.items()), "Candidate CSV/JSON value mismatch")
        a, b = ordered[original["i"]], ordered[original["j"]]
        require(original["i"] < original["j"], "Candidate endpoints must use unique upper triangle")
        require((a["path"], b["path"]) == (pair["path_a"], pair["path_b"]), "Candidate index/path mismatch")
        for side, row in (("a", a), ("b", b)):
            for key in ("pixel_sha256", "file_sha256"):
                require(pair[f"{key}_{side}"] == row[key], "Candidate endpoint hash mismatch")
            require(pair[f"class_{side}"] == row["true_class"], "Candidate endpoint label mismatch")
            require(int(pair[f"fold_{side}"]) == row["fold"], "Candidate endpoint fold mismatch")
        ph = (int(a["phash64"], 16) ^ int(b["phash64"], 16)).bit_count()
        dh = (int(a["dhash64"], 16) ^ int(b["dhash64"], 16)).bit_count()
        require(ph == int(pair["phash_distance"]) and dh == int(pair["dhash_distance"]), "Candidate Hamming mismatch")
        require(ph <= 8 or dh <= 4, "Edge outside frozen retrieval rule")
        edge = (a["relative_path"], b["relative_path"])
        require(edge not in seen, "Repeated candidate edge")
        seen.add(edge)
        edges.append(edge)
    return base, retained, near, edges


def validate_protocol(protocol):
    rows = protocol["folds"]
    require(protocol["protocol"] == NAME and protocol["algorithm"]["version"] == ALGORITHM_VERSION,
            "Unknown grouped protocol/algorithm")
    require(len(rows) == 7182 and len({r["path"] for r in rows}) == 7182,
            "Each of 7182 samples needs exactly one fold")
    require(len({r["label"] for r in rows}) == 32, "Grouped target class count changed")
    require({r["fold"] for r in rows} == set(range(5)), "Need exactly folds 0..4")
    membership = {}
    for group in protocol["groups"]:
        require(group["group"] not in membership, "Repeated group id")
        membership[group["group"]] = set(group["members"])
    actual = defaultdict(set)
    group_folds = defaultdict(set)
    for row in rows:
        require(row["path"] == row["relative_path"], "path must be data-root relative")
        clean_relative(row["path"])
        require(row["label"] == row["true_index"], "label must retain checkpoint index")
        require(protocol["classes"][row["label"]] == row["true_class"], "Label/class mismatch")
        actual[row["group"]].add(row["path"])
        group_folds[row["group"]].add(row["fold"])
    require(dict(actual) == membership, "Groups and per-sample folds membership differ")
    require(all(len(v) == 1 for v in group_folds.values()), "Group crosses folds")
    for group in protocol["groups"]:
        require(group_folds[group["group"]] == {group["fold"]}, "Group fold disagrees with samples")
    require(all(len({r["label"] for r in rows if r["fold"] == f}) == 32 for f in range(5)),
            "All 32 classes must occur in every held-out fold")
    require(sha256(canonical(rows)) == protocol["assignment_sha256"], "Assignment digest mismatch")
    require(protocol["training"]["model"] == "swin_t" and protocol["training"]["init"] == "pv",
            "Sensitivity is locked to Swin-T PV")
    require(all(protocol["training"][k] == v for k, v in EXPECTED_TRAINING.items()),
            "Inherited training protocol changed")
    return True


def validate_against_inputs(protocol, retained, edges):
    """Fail closed on drift of any retained identity or candidate component."""
    validate_protocol(protocol)
    actual = unique_rows(protocol["folds"], "relative_path")
    require(set(actual) == set(retained), "Grouped paths differ from frozen retained set")
    for path, base in retained.items():
        row = actual[path]
        for key in ("file_sha256", "sample_id", "pixel_sha256", "true_index", "true_class", "healthy"):
            require(row[key] == base[key], f"Grouped retained identity mismatch: {path}:{key}")
        require(row["base_fold"] == base["fold"], "Original fold identity changed")
    expected_groups = connected_groups(retained, edges)
    actual_groups = {g["group"]: g["members"] for g in protocol["groups"]}
    require(actual_groups == expected_groups, "Grouping is not exactly all-candidate components")
    for a, b in edges:
        require(actual[a]["fold"] == actual[b]["fold"], "Retrieved candidate crosses folds")
    for group in protocol["groups"]:
        labels = sorted({retained[p]["true_index"] for p in group["members"]})
        require(group["n"] == len(group["members"]) and group["labels"] == labels
                and group["cross_label"] == (len(labels) > 1), "Group metadata mismatch")
    return True


def build_protocol(repo=REPO, workers=2):
    base, retained, near, edges = load_frozen_inputs(repo)
    labels = {p: r["true_index"] for p, r in retained.items()}
    groups = connected_groups(retained, edges)
    allocation = allocate_folds(groups, labels)
    lookup = {p: g for g, members in groups.items() for p in members}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(current_image_identity,
                                ((repo / DATA_ROOT, retained[p]) for p in sorted(retained))))
    require(len(checked) == 7182, "Current retained file verification incomplete")
    rows = []
    for path, row in sorted(retained.items()):
        group = lookup[path]
        rows.append({"path": path, "relative_path": path, "label": row["true_index"],
                     "true_index": row["true_index"], "true_class": row["true_class"],
                     "healthy": row["healthy"], "file_sha256": row["file_sha256"],
                     "sample_id": row["sample_id"], "pixel_sha256": row["pixel_sha256"],
                     "base_fold": row["fold"], "group": group, "fold": allocation[group]})
    group_rows = [{"group": g, "fold": allocation[g], "n": len(members),
                   "cross_label": len({labels[p] for p in members}) > 1,
                   "labels": sorted({labels[p] for p in members}), "members": members}
                  for g, members in sorted(groups.items())]
    source = load_json(repo / ARCHIVE / "summary.json")
    require(source["model"] == "swin_t" and source["source_checkpoint"]["sha256"] == CHECKPOINT_SHA256,
            "Unexpected historical Swin-T checkpoint identity")
    for key, value in EXPECTED_TRAINING.items():
        require(source["config"][key] == value, f"Historical protocol setting differs: {key}")
    inputs = [BASE, f"{ARCHIVE}/data_audit.json", f"{ARCHIVE}/folds.csv", f"{ARCHIVE}/classes.json",
              f"{ARCHIVE}/summary.json", f"{NEAR}/plantwild_audit.json", f"{NEAR}/plantwild_pairs.csv",
              f"{NEAR}/plantwild_summary.json", f"{NEAR}/plantwild_review_all_manifest.json"]
    training = {**EXPECTED_TRAINING, "model": "swin_t", "init": "pv", "strong_aug": False,
                "fold_seeds": [42, 43, 44, 45, 46], "cosine_eta_min": source["config"]["cosine_eta_min"],
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "checkpoint_path": "ml/runs/swin_t_224_15ep/best.pt",
                "historical_reference": "PlantWild7182 historical 75.38% protocol; sensitivity only, not model selection",
                "epoch_selection": "fixed final epoch 4 only", "no_early_stopping": True,
                "forbid_test_or_oof_model_selection": True, "forbid_accuracy_based_edge_selection": True,
                "execution": "future Kaggle-only five-fold run; not executed by this generator"}
    fold_summary = [{"fold": fold, "n_val": sum(r["fold"] == fold for r in rows),
                     "n_train": sum(r["fold"] != fold for r in rows),
                     "n_groups": sum(g["fold"] == fold for g in group_rows),
                     "class_counts": {str(k): sum(r["fold"] == fold and r["label"] == k for r in rows)
                                      for k in sorted(set(labels.values()))}}
                    for fold in range(5)]
    protocol = {
        "$schema": "./plantwild_group_sensitivity_v1.schema.json", "schema_version": 1,
        "protocol": NAME, "name": "PlantWild7182 all-candidate group-aware leakage sensitivity",
        "status": "prepared_not_trained", "base_manifest_sha256": file_sha256(repo / BASE),
        "base_manifest_sha256_definition": "SHA256 of original raw-7453 expected_manifest.json bytes; retained subset is identified by archived data_audit status",
        "base_manifest_canonical_sha256": BASE_CANONICAL_SHA256,
        "near_audit_manifest_sha256": near["manifest_sha256"],
        "inputs": {p: file_sha256(repo / p) for p in inputs},
        "generator": {"path": "scripts/prepare_grouped_plantwild.py", "sha256": file_sha256(Path(__file__))},
        "dataset_root": DATA_ROOT, "path_basis": "relative to dataset_root; POSIX; identical to finetune_plantwild.prepare_data relative_path",
        "classes": base["classes"], "n_samples": 7182, "n_target_classes": 32,
        "algorithm": {"version": ALGORITHM_VERSION, "n_splits": 5, "seed": 42,
                      "edges": "ALL retrieved pHash<=8 OR dHash<=4 candidate edges, regardless of tier or label",
                      "component": "undirected union-find connected components; singleton samples each get their own group",
                      "group_id": "candidate_cc_ + SHA256 of newline-joined sorted data-root-relative member paths",
                      "allocator": "deterministic class-histogram greedy, not sklearn StratifiedGroupKFold",
                      "order": "descending sum_c(group_count_c / total_class_count_c)^2, descending group size, seeded SHA256 tie-break",
                      "objective": "mean_c sum_f(n_fc/N_c - 1/5)^2 + sum_f(n_f/N - 1/5)^2",
                      "choice": "minimum exact computed objective delta; SHA256('42\\0'+group_id+'\\0'+fold) tie-break; one pass only",
                      "threshold_tuning": "none; thresholds frozen in upstream audit before this sensitivity preparation",
                      "exclude_cross_label_groups": False, "remove_samples": False,
                      "manual_confirmation_required": False,
                      "interpretation": "conservative similarity-group sensitivity; neither confirmed-duplicate removal nor proof that all near duplicates are absent"},
        "training": training,
        "consumer_contract": {"row_list": "folds", "path": "dataset_root / row.path; no basename matching or prefix guessing",
                              "label": "unchanged 0-based index into 38 checkpoint classes, not a remapped 32-class index",
                              "join": "exact relative_path AND file_sha256 AND pixel_sha256 AND true_index AND true_class against retained prepare_data rows",
                              "split": "held-out rows have row.fold==k; training rows have row.fold!=k; never split groups",
                              "required_artifacts": ["protocol snapshot and SHA256", "folds.csv with group", "data_audit.json", "classes.json", "per-fold final-epoch summary/history and OOF", "combined OOF CSV/NPZ", "independent verification JSON"],
                              "evaluation": "all five folds once; same historical metric definitions, OOF coverage, fold mean/std ddof=1, class coverage and group counts; no best-fold/run/model selection",
                              "history": "keep historical folds/results immutable; use a new output directory and this distinct protocol name"},
        "limitations": ["Only retrieved candidate edges are grouped; threshold-outside pairs, crops, rotations, same-leaf/plant acquisitions and cross-dataset overlaps are not guaranteed covered.",
                        "All-candidate grouping deliberately includes possible false positives; transitive components can merge unrelated images. It is a sensitivity analysis, not an unbiased estimate or a guaranteed accuracy lower bound.",
                        "Cross-label candidate edges are merged and every original retained sample/label is preserved; label conflicts are reported, not silently removed.",
                        "review_all_manifest contains contact-sheet pair IDs, not human verdicts; strong candidates are not claimed manually confirmed.",
                        "The archived exact-RGB intersection audit recorded zero matches between PV54381 (all train/val/test splits) and raw PlantWild7453; source_overlap_hashes stores that intersection only. This grouping generator did not independently rescan PV, and cross-dataset near duplicates remain outside its scope."],
        "summary": {"n_candidate_edges": len(edges), "n_cross_label_edges": near["summary"]["cross_label_pairs"],
                    "n_groups": len(groups), "n_non_singleton_groups": sum(len(m) > 1 for m in groups.values()),
                    "n_grouped_samples": sum(len(m) for m in groups.values() if len(m) > 1),
                    "n_singleton_groups": sum(len(m) == 1 for m in groups.values()),
                    "n_cross_label_groups": sum(g["cross_label"] for g in group_rows),
                    "max_group_size": max(map(len, groups.values())), "folds": fold_summary,
                    "current_file_and_rgb_hashes_verified": len(checked),
                    "all_candidate_edges_within_fold": all(allocation[lookup[a]] == allocation[lookup[b]] for a, b in edges)},
        "assignment_sha256": sha256(canonical(rows)), "groups": group_rows, "folds": rows,
    }
    require(protocol["summary"]["all_candidate_edges_within_fold"], "Retrieved edge crosses folds")
    validate_against_inputs(protocol, retained, edges)
    return protocol


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    require(1 <= args.workers <= 8, "workers must be in 1..8")
    repo = args.repo_root.resolve()
    out = args.output or repo / OUTPUT
    protocol = build_protocol(repo, args.workers)
    if args.check:
        require(out.is_file(), "No existing grouped protocol to check")
        require(load_json(out) == protocol, "Existing grouped protocol differs from deterministic regeneration")
    else:
        # Do not silently replace an already-frozen protocol with a new assignment.
        if out.exists():
            require(load_json(out) == protocol, "Refusing to overwrite a different frozen grouped protocol")
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "check_passed" if args.check else "prepared_not_trained",
                      "output": out.relative_to(repo).as_posix() if out.is_relative_to(repo) else out.name,
                      "protocol_sha256": file_sha256(out), "assignment_sha256": protocol["assignment_sha256"],
                      "summary": protocol["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
