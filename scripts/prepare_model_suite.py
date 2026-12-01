"""Render a self-contained Kaggle GPU batch from the frozen model experiment plan.

Examples:
    python -B scripts/prepare_model_suite.py matrix-a
    python -B scripts/prepare_model_suite.py matrix-b
    python -B scripts/prepare_model_suite.py sensitivity-a
    python -B scripts/prepare_model_suite.py seeds-a --matrix-root OUTPUT_A --matrix-root OUTPUT_B
    python -B scripts/prepare_model_suite.py verify --matrix-root DOWNLOADED_OUTPUT

Rendering performs no training or dataset downloads. The emitted run.py embeds all
configuration because Kaggle script submissions do not mount arbitrary local files.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "ml/experiments/model_completion_v1.json"
TEMPLATE = ROOT / "kaggle/model_suite/run_template.py"


def load_verifier():
    """Share the actual Kaggle verifier without executing its training entrypoint."""
    source = TEMPLATE.read_text(encoding="utf-8")
    if source.count("__BATCH_JSON__") != 1:
        raise ValueError("Expected exactly one batch placeholder")
    namespace = {"__name__": "model_suite_independent_verifier", "__file__": str(TEMPLATE)}
    exec(compile(source.replace("__BATCH_JSON__", "{}"), str(TEMPLATE), "exec"), namespace)
    return namespace


def verify_outputs(plan, roots, *, matrix_only=True):
    """Read-only revalidation; selection reads matrix jobs only, never test rankings."""
    if not roots:
        raise ValueError("At least one --matrix-root is required")
    if json.loads(PLAN.read_text(encoding="utf-8")) != plan:
        raise ValueError("Selection plan differs from the fixed on-disk experiment plan")
    verifier = load_verifier()
    if hashlib.sha256(PLAN.read_bytes()).hexdigest() != verifier["PINNED_PLAN_SHA256"]:
        raise ValueError("Experiment plan bytes differ from the reviewed version")
    rows, contexts, visited = {}, {}, set()
    for root in roots:
        if not Path(root).is_dir():
            raise ValueError(f"Missing matrix output directory: {root}")
        for path in sorted(Path(root).rglob("summary.json")):
            prefixes = ("pv6_",) if matrix_only else ("pv6_", "hp_", "scratch_", "seed_")
            if not path.parent.name.startswith(prefixes) or path.resolve() in visited:
                continue
            visited.add(path.resolve())
            run_dir = path.parent
            if run_dir.parent.name != "runs":
                raise ValueError(f"Unexpected matrix run location: {run_dir}")
            output = run_dir.parent.parent
            identity = output.resolve()
            if identity not in contexts:
                frozen = json.loads((output / "frozen_batch.json").read_text(encoding="utf-8"))
                batch_name = frozen["name"].replace("_", "-")
                allowed = set(plan["matrix_batches"])
                if not matrix_only:
                    allowed.update(("sensitivity-a", "sensitivity-b", "seeds-a", "seeds-b"))
                if batch_name not in allowed:
                    raise ValueError(f"Not one of the requested frozen experiment batches: {output}")
                expected_batch = make_batch(plan, batch_name, roots)
                audit, test_paths, provenance = verifier["verify_batch"](output, expected_batch)
                execution = json.loads((output / "execution.json").read_text(encoding="utf-8"))
                contexts[identity] = (expected_batch, audit, test_paths, provenance, execution)
            batch, audit, test_paths, provenance, execution = contexts[identity]
            jobs = [job for job in batch["jobs"] if job["id"] == run_dir.name]
            if len(jobs) != 1:
                raise ValueError(f"Run not declared by fixed matrix batch: {run_dir}")
            job = jobs[0]
            model = job["model"]
            row_key = model if matrix_only else job["id"]
            if row_key in rows:
                raise ValueError(f"Multiple experiment runs for {row_key}")
            previous = json.loads((run_dir / "verification.json").read_text(encoding="utf-8"))
            records = [record for record in execution["runs"] if record["id"] == job["id"]]
            if (previous.get("status") != "passed" or len(records) != 1 or records[0]["status"] != "passed"
                    or records[0]["verification"] != previous):
                raise ValueError(f"Run has no matching completed execution record: {run_dir}")
            # Do not trust the status string: reopen checkpoint/NPZ/config/history
            # and recompute every check using the current verifier, without writes.
            fresh = verifier["verify_run"](run_dir, job, audit, test_paths, write=False, provenance=provenance)
            for key in ("job", "dataset_manifest_sha256", "checkpoint_sha256", "n_test", "epochs_verified"):
                if previous[key] != fresh[key]:
                    raise ValueError(f"Previous verification identity differs: {model}/{key}")
            for key in ("test_acc", "test_macro_f1", "test_top3_acc"):
                if not math.isfinite(previous[key]) or abs(previous[key] - fresh[key]) > 1e-12:
                    raise ValueError(f"Previous recomputation differs: {model}/{key}")
            for key in ("artifact_sha256", "provenance"):
                if key in previous and previous[key] != fresh[key]:
                    raise ValueError(f"Recorded artifact/provenance fingerprint differs: {model}/{key}")
            rows[row_key] = {"model": model, "best_val_acc": fresh["best_val_acc"],
                             "params_m": fresh["params_m"], "best_epoch": fresh["best_epoch"],
                             "dataset_manifest_sha256": fresh["dataset_manifest_sha256"],
                             "checkpoint_sha256": fresh["checkpoint_sha256"],
                             "artifact_sha256": fresh["artifact_sha256"], "provenance": provenance}
            if not matrix_only:
                rows[row_key].update({"job": job, "test_acc": fresh["test_acc"],
                                      "test_macro_f1": fresh["test_macro_f1"],
                                      "test_top3_acc": fresh["test_top3_acc"]})
    if not rows:
        raise ValueError("No fixed matrix runs found under the supplied output roots")
    if len({row["dataset_manifest_sha256"] for row in rows.values()}) != 1:
        raise ValueError("Matrix runs use different dataset manifests")
    parquet_sets = {json.dumps(row["provenance"]["downloaded_parquet_sha256"], sort_keys=True) for row in rows.values()}
    if len(parquet_sets) != 1:
        raise ValueError("Matrix runs use different downloaded parquet bytes")
    return rows


def top_two(plan, roots):
    rows = verify_outputs(plan, roots)
    expected = {model for models in plan["matrix_batches"].values() for model in models}
    if set(rows) != expected:
        raise ValueError("Selection requires all six accepted matrix runs on the identical manifest")
    # Only independently authenticated validation accuracy enters model selection;
    # test metrics are checked above, but are never included in this ranking.
    ranking = sorted(rows.values(), key=lambda row: (-row["best_val_acc"], row["params_m"], row["model"]))
    return [row["model"] for row in ranking[:2]], ranking


def make_batch(plan, name, roots=()):
    common = plan["common"]
    jobs, ranking = [], None

    def job(identifier, model, **overrides):
        return {**common, "id": identifier, "model": model, **overrides}

    if name in plan["matrix_batches"]:
        jobs = [job(f"pv6_{model}_s42", model) for model in plan["matrix_batches"][name]]
    elif name.startswith("sensitivity-"):
        grid = []
        spec = plan["sensitivity"]
        for lr in spec["learning_rates"]:
            for size in spec["image_sizes"]:
                if lr == common["lr"] and size == common["img_size"]:
                    continue
                label = f"{lr:.0e}".replace("e-0", "e-")
                grid.append(job(f"hp_resnet18_lr{label}_sz{size}_s42", "resnet18", lr=lr, img_size=size))
        jobs = grid[0::2] if name.endswith("-a") else grid[1::2]
        if name.endswith("-b"):
            jobs.append(job("scratch_resnet18_s42", "resnet18", pretrained=False))
    elif name.startswith("seeds-"):
        selected, ranking = top_two(plan, roots)
        model = selected[0 if name.endswith("-a") else 1]
        jobs = [job(f"seed_{model}_s{seed}", model, seed=seed) for seed in plan["multiseed"]["seeds"] if seed != 42]
    else:
        raise ValueError(f"Unknown batch {name}")
    identifiers = [j["id"] for j in jobs]
    if not jobs or len(set(identifiers)) != len(jobs):
        raise ValueError("Empty batch or duplicate run IDs")
    return {"name": name.replace("-", "_"), "suite": plan["suite"],
            "source_revision": plan["source_revision"], "dataset": plan["dataset"],
            "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
            "selection_policy": plan["selection_policy"], "validation_ranking": ranking, "jobs": jobs}


def render(batch, output):
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__BATCH_JSON__") != 1:
        raise ValueError("Expected exactly one batch placeholder")
    source = template.replace("__BATCH_JSON__", json.dumps(batch, ensure_ascii=True, separators=(",", ":")))
    ast.parse(source)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"id": f"wangkaiyu66/plant-leaf-suite-{batch['name'].replace('_', '-')}",
                "title": f"plant-leaf-suite-{batch['name'].replace('_', '-')}",
                "code_file": "run.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": True, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
                "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    # Render outputs are generated files, never hand-edited sources.
    for filename, text in (("run.py", source),
                           ("kernel-metadata.json", json.dumps(metadata, indent=2) + "\n"),
                           ("frozen_batch.json", json.dumps(batch, indent=2) + "\n")):
        target = output / filename
        if target.exists() and target.read_text(encoding="utf-8") != text:
            raise ValueError(f"Refusing to overwrite a different existing batch: {target}")
    for filename, text in (("run.py", source),
                           ("kernel-metadata.json", json.dumps(metadata, indent=2) + "\n"),
                           ("frozen_batch.json", json.dumps(batch, indent=2) + "\n")):
        (output / filename).write_text(text, encoding="utf-8", newline="\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=("matrix-a", "matrix-b", "sensitivity-a", "sensitivity-b", "seeds-a", "seeds-b", "verify"))
    parser.add_argument("--matrix-root", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if args.batch == "verify":
        if args.out_dir is not None:
            raise ValueError("verify is read-only and does not accept --out-dir")
        rows = verify_outputs(plan, args.matrix_root, matrix_only=False)
        print(json.dumps({"status": "passed", "runs_verified": sorted(rows), "runs": rows}, indent=2))
        return 0
    batch = make_batch(plan, args.batch, args.matrix_root)
    output = args.out_dir or ROOT / "kaggle" / ("model_suite_" + args.batch.replace("-", "_"))
    render(batch, output)
    print(json.dumps({"batch": batch["name"], "jobs": [j["id"] for j in batch["jobs"]],
                      "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
