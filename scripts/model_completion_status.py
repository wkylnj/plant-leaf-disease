"""Build model-only acceptance evidence. Incomplete work exits 2, invalid artifacts 1.

All accepted metrics are recomputed by the independent verifiers. Historical
experiments and the new frozen suite remain separate. No training, submission,
source-image writing, product changes or course-report generation occurs here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_suite():
    spec = importlib.util.spec_from_file_location("frozen_model_suite", ROOT / "scripts/prepare_model_suite.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def invoke(script, args, output):
    command = [sys.executable, "-B", str(ROOT / script), *map(str, args)]
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                             env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=1800)
    try:
        report = json.loads(process.stdout)
    except json.JSONDecodeError:
        report = {"errors": ["Verifier did not return JSON", process.stderr[-4000:]], "exit_code": process.returncode}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"status": "passed" if process.returncode == 0 else "failed", "command": command,
            "report": str(output.relative_to(ROOT)), "sha256": sha(output), "exit_code": process.returncode}


def evidence(result):
    return {key: value for key, value in result.items() if key != "status"}


def aggregate_seeds(rows, selected):
    """Seed42 is reused exactly once; sample standard deviation has ddof=1."""
    result = {}
    for model in selected:
        keys = [f"pv6_{model}_s42", f"seed_{model}_s43", f"seed_{model}_s44"]
        if not all(key in rows for key in keys):
            return None
        metrics = {}
        for name in ("test_acc", "test_macro_f1", "test_top3_acc"):
            values = [rows[key][name] for key in keys]
            metrics[name] = {"seeds": [42, 43, 44], "values": values,
                             "mean": statistics.mean(values), "sample_std": statistics.stdev(values), "ddof": 1}
        result[model] = {"jobs": keys, "metrics": metrics}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, action="append")
    parser.add_argument("--target-root", type=Path, help="Completed target output containing summary.json")
    parser.add_argument("--deployment-report", type=Path, help="Completed real-image deployment report")
    parser.add_argument("--out-dir", type=Path, required=True, help="New evidence directory, never overwrites")
    args = parser.parse_args(argv)
    out = args.out_dir.resolve()
    if out.exists():
        raise FileExistsError("Evidence output must be a new directory")
    if not out.is_relative_to(ROOT):
        raise ValueError("Evidence output must be inside the project")
    out.mkdir(parents=True)
    steps = []
    def add(identifier, status, detail=None):
        steps.append({"id": identifier, "status": status, "evidence": detail or {}})
    plan_path = ROOT / "ml/experiments/model_completion_v1.json"
    plan, suite = read_json(plan_path), load_suite()
    roots = args.suite_root or [ROOT / "_kaggle_out"]
    present = [path for root in roots if root.is_dir() for path in root.rglob("summary.json")
               if path.parent.name.startswith(("pv6_", "hp_", "seed_", "scratch_"))]
    rows, verification_failed = {}, False
    if present:
        try:
            rows = suite.verify_outputs(plan, roots, matrix_only=False)
            (out / "suite_verification.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        except Exception as exc:
            verification_failed = True
            add("suite_artifact_integrity", "failed", {"error": f"{type(exc).__name__}: {exc}"})
    base_names = [model for models in plan["matrix_batches"].values() for model in models]
    matrix_keys = [f"pv6_{name}_s42" for name in base_names]
    matrix_complete = all(key in rows for key in matrix_keys)
    default_status = "failed" if verification_failed else "pending"
    add("M-08_six_models", "passed" if matrix_complete else default_status,
        {"accepted": sorted(key for key in matrix_keys if key in rows), "required": matrix_keys})
    grid_jobs = [suite.make_batch(plan, name)["jobs"] for name in ("sensitivity-a", "sensitivity-b")]
    grid_keys = ["pv6_resnet18_s42", *[job["id"] for jobs in grid_jobs for job in jobs if job["id"].startswith("hp_")]]
    add("M-09_lr_resolution_grid", "passed" if all(key in rows for key in grid_keys) else default_status,
        {"accepted": [key for key in grid_keys if key in rows], "required": grid_keys})
    ranking = sorted([rows[key] for key in matrix_keys if key in rows],
                     key=lambda row: (-row["best_val_acc"], row["params_m"], row["model"])) if matrix_complete else []
    selected = [row["model"] for row in ranking[:2]]
    multi = aggregate_seeds(rows, selected) if len(selected) == 2 else None
    add("M-10_top_two_three_seeds", "passed" if multi is not None else default_status,
        {"selection": "best validation accuracy, fewer parameters, model name; no test ranking", "selected": selected,
         "validation_ranking": ranking, "three_seed_results": multi})
    add("M-11_PV_scratch", "passed" if "scratch_resnet18_s42" in rows else default_status,
        {"accepted": "scratch_resnet18_s42" in rows, "budget_note": "Fixed 15 epochs, not a convergence comparison"})
    historical = {"historical_swin_pv": ROOT / "_kaggle_out/plantwild_cv_v1/plantwild_swin_cv",
                  "historical_swin_scratch": ROOT / "_kaggle_out/plantwild_scratch_v1/plantwild_swin_scratch_cv"}
    for name, path in historical.items():
        if path.is_dir():
            checked = invoke("scripts/verify_plantwild_cv.py", [path], out / f"{name}.json")
            add(name, checked["status"], evidence(checked))
        else:
            add(name, "pending", {"expected_directory": str(path)})
    arms = {}
    for arm in ("pv", "scratch"):
        matches = sorted({path.resolve() for path in (ROOT / "_kaggle_out").rglob(f"plantwild_resnet18_{arm}_cv") if path.is_dir()})
        if len(matches) > 1:
            arms[arm] = {"status": "failed", "error": "Ambiguous multiple result directories"}
        elif matches:
            arms[arm] = invoke("scripts/verify_plantwild_cv.py", [matches[0]], out / f"plantwild_resnet18_{arm}.json")
        else:
            arms[arm] = {"status": "pending"}
    add("PlantWild_ResNet18_initialization", "passed" if all(row["status"] == "passed" for row in arms.values()) else
        ("failed" if any(row["status"] == "failed" for row in arms.values()) else "pending"), arms)
    group_path = ROOT / "ml/experiments/plantwild_group_sensitivity_v1.json"
    group_detail = {"group_protocol_sha256": sha(group_path)} if group_path.is_file() else {}
    target = None
    if args.target_root and args.target_root.is_dir():
        command_args = [args.target_root, "--expected-manifest", ROOT / "ml/artifacts/plantwild_cv_protocol/expected_manifest.json",
                        "--source-hashes", ROOT / "ml/artifacts/plantwild_cv_protocol/source_overlap_hashes.json",
                        "--group-manifest", group_path]
        target = invoke("scripts/verify_target_plantwild.py", command_args, out / "target_verification.json")
        summary = read_json(args.target_root / "summary.json")
        if summary.get("mode") != "both":
            target["status"] = "failed"
            target["error"] = "Full acceptance requires both grouped CV and full refit"
    target_status = target["status"] if target else "pending"
    add("near_duplicate_grouped_sensitivity", target_status, {**group_detail, **(evidence(target) if target else {})})
    add("target_weights_and_membership", target_status, evidence(target) if target else {})
    if args.deployment_report and args.deployment_report.is_file():
        # Pass through the independent deployment verifier, never trust a report's status string.
        checked = invoke("scripts/verify_model_deployment.py", [args.deployment_report], out / "deployment_verification.json")
        add("real_image_ONNX_INT8", checked["status"], evidence(checked))
    else:
        add("real_image_ONNX_INT8", "pending")
    complete = all(step["status"] == "passed" for step in steps)
    failed = any(step["status"] == "failed" for step in steps)
    result = {"schema_version": 1, "suite": plan["suite"], "plan_sha256": sha(plan_path),
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "status": "complete" if complete else ("failed" if failed else "incomplete"),
              "model_work_complete": complete, "steps": steps,
              "policy": "Only independently verified completed artifacts count; prepared code and data are not completed training.",
              "scope": "Model training, evaluation, data audit, checkpoint/export and reproducible acceptance only."}
    target_path = out / "index.json"
    target_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "index": str(target_path),
                      "passed": [s["id"] for s in steps if s["status"] == "passed"],
                      "pending": [s["id"] for s in steps if s["status"] == "pending"],
                      "failed": [s["id"] for s in steps if s["status"] == "failed"]}, ensure_ascii=False, indent=2))
    return 0 if complete else (1 if failed else 2)


if __name__ == "__main__":
    raise SystemExit(main())
