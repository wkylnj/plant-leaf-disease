"""Render a self-contained Kaggle GPU batch from the frozen model experiment plan.

Examples:
    python -B scripts/prepare_model_suite.py matrix-a
    python -B scripts/prepare_model_suite.py matrix-b
    python -B scripts/prepare_model_suite.py sensitivity-a
    python -B scripts/prepare_model_suite.py seeds-a --matrix-root OUTPUT_A --matrix-root OUTPUT_B

Rendering performs no training or dataset downloads. The emitted run.py embeds all
configuration because Kaggle script submissions do not mount arbitrary local files.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "ml/experiments/model_completion_v1.json"
TEMPLATE = ROOT / "kaggle/model_suite/run_template.py"


def top_two(plan, roots):
    rows = {}
    for root in roots:
        for path in Path(root).rglob("summary.json"):
            if not path.parent.name.startswith("pv6_"):
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            model = summary["model"]
            if model in rows:
                raise ValueError(f"Multiple matrix runs for {model}")
            verification = json.loads((path.parent / "verification.json").read_text(encoding="utf-8"))
            config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
            if verification["status"] != "passed" or config["seed"] != 42:
                raise ValueError(f"Unaccepted matrix run {path.parent}")
            for key in ("epochs", "batch_size", "lr", "img_size", "weight_decay", "label_smoothing", "warmup_epochs"):
                if config[key] != plan["common"][key]:
                    raise ValueError(f"Matrix protocol differs: {model}/{key}")
            if config["no_pretrained"] or config["weak_aug"] or config["balanced_sampling"]:
                raise ValueError(f"Matrix initialisation/augmentation differs: {model}")
            rows[model] = {"model": model, "best_val_acc": summary["best_val_acc"],
                           "params_m": summary["params_m"],
                           "dataset_manifest_sha256": verification["dataset_manifest_sha256"],
                           "checkpoint_sha256": verification["checkpoint_sha256"]}
    expected = {m for models in plan["matrix_batches"].values() for m in models}
    if set(rows) != expected or len({r["dataset_manifest_sha256"] for r in rows.values()}) != 1:
        raise ValueError("Selection requires all six accepted matrix runs on the identical manifest")
    ranking = sorted(rows.values(), key=lambda r: (-r["best_val_acc"], r["params_m"], r["model"]))
    return [r["model"] for r in ranking[:2]], ranking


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
    parser.add_argument("batch", choices=("matrix-a", "matrix-b", "sensitivity-a", "sensitivity-b", "seeds-a", "seeds-b"))
    parser.add_argument("--matrix-root", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    batch = make_batch(plan, args.batch, args.matrix_root)
    output = args.out_dir or ROOT / "kaggle" / ("model_suite_" + args.batch.replace("-", "_"))
    render(batch, output)
    print(json.dumps({"batch": batch["name"], "jobs": [j["id"] for j in batch["jobs"]],
                      "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
