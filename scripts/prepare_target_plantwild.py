"""Render a hash-bound, self-contained Kaggle target-delivery kernel.

Does not train, download a dataset or submit a remote run. Existing different
outputs are refused; choose a new --out-dir after changing any bundled source.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import zlib

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "kaggle/plantwild_target/run_template.py"
ASSETS = (
    "ml/src/train_target_plantwild.py", "ml/src/finetune_plantwild.py",
    "ml/src/finetune_plantdoc.py", "ml/src/eval_plantwild.py", "ml/src/eval_crossdomain.py",
    "ml/src/data.py", "ml/src/models.py", "ml/src/plantwild_map.py",
    "ml/artifacts/plantwild_cv_protocol/expected_manifest.json",
    "ml/artifacts/plantwild_cv_protocol/source_overlap_hashes.json",
    "ml/experiments/plantwild_group_sensitivity_v1.json",
    "kaggle/plantwild_resnet18/run.py", "scripts/verify_target_plantwild.py",
    "scripts/verify_plantwild_cv.py",
)


def render(output: Path):
    assets = {}
    for relative in ASSETS:
        path = ROOT / relative
        data = path.read_bytes()
        if path.suffix == ".py":
            ast.parse(data, filename=relative)
        assets[relative] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                            "zlib_base64": base64.b64encode(zlib.compress(data, 9)).decode("ascii")}
    group = json.loads((ROOT / "ml/experiments/plantwild_group_sensitivity_v1.json").read_text(encoding="utf-8"))
    if len(group.get("folds", ())) != 7182:
        raise ValueError("Grouped plan must cover exactly 7182 retained images")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    bundle = {"schema_version": 1, "protocol": "plantwild_target_delivery_v1", "mode": "both",
              "base_revision": revision,
              "source_policy": "Exact embedded asset bytes, including local changes; revision is context only.",
              "assets": assets}
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__TARGET_BUNDLE_JSON__") != 1:
        raise ValueError("Expected exactly one template placeholder")
    source = template.replace("__TARGET_BUNDLE_JSON__", json.dumps(bundle, separators=(",", ":")))
    ast.parse(source)
    index = {key: value for key, value in bundle.items() if key != "assets"}
    index["assets"] = {key: {k: value[k] for k in ("sha256", "bytes")} for key, value in assets.items()}
    index["template_sha256"] = hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()
    index["run_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
    metadata = {"id": "wangkaiyu66/plant-leaf-plantwild-target-v1", "title": "plant-leaf-plantwild-target-v1",
                "code_file": "run.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": True, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [],
                "kernel_sources": ["wangkaiyu66/plant-leaf-swin-t"],
                "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    encoded = lambda value: json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    files = {"run.py": source, "kernel-metadata.json": encoded(metadata), "bundle_manifest.json": encoded(index)}
    for filename, value in files.items():
        target = output / filename
        if target.exists() and target.read_text(encoding="utf-8") != value:
            raise ValueError(f"Refusing to overwrite different rendered output: {target}")
    output.mkdir(parents=True, exist_ok=True)
    for filename, value in files.items():
        (output / filename).write_text(value, encoding="utf-8", newline="\n")
    return {"output": str(output), "assets": len(assets), "run_sha256": index["run_sha256"],
            "training_started": False, "submitted": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "kaggle/plantwild_target_v1")
    args = parser.parse_args(argv)
    print(json.dumps(render(args.out_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
