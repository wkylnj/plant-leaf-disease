"""Audited, fixed-epoch PlantWild supervised CV on Kaggle.

Only metrics, split/audit records, and out-of-fold predictions are exported.
Downloaded images, source code, and checkpoint stay in temporary storage.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# Pin this to the reviewed source/manifest commit before pushing the kernel.
CODE_REVISION = "9869d2bd9d8cfa0b29be2833081d7fc454cc58c5"
EXPECTED_CKPT_SHA256 = "4931e6761a8d24caa8dc817c59d030fd2f04d13041c8c2d165268ddd09609a59"
REPO_RAW = "https://raw.githubusercontent.com/wkylnj/plant-leaf-disease"
PW_URL = "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip"
SCRIPTS = ["finetune_plantwild.py", "finetune_plantdoc.py", "eval_plantwild.py",
           "eval_crossdomain.py", "data.py", "models.py", "plantwild_map.py"]


def log(message):
    print(f"[pw-cv] {message}", flush=True)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, path, attempts=3):
    """Stream a complete file; partial attempts are never used as valid input."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "plant-leaf-research/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as fh:
                expected = response.headers.get("Content-Length")
                copied = 0
                while True:
                    block = response.read(8 << 20)
                    if not block:
                        break
                    fh.write(block)
                    copied += len(block)
                if expected is not None and copied != int(expected):
                    raise OSError(f"Incomplete download {copied}/{expected}")
            partial.replace(path)
            return path
        except Exception as exc:
            log(f"download {path.name} attempt {attempt+1}: {type(exc).__name__}: {exc}")
            if attempt + 1 == attempts:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def find_checkpoint(temp_root):
    input_root = Path("/kaggle/input")
    # First use the previous kernel's extracted tree if Kaggle exposes one.
    for path in sorted(input_root.rglob("best.pt")):
        if "swin" in str(path).lower() and sha256_file(path) == EXPECTED_CKPT_SHA256:
            log(f"verified checkpoint {path}")
            return path
    # Some Kaggle kernel outputs are mounted as one archive, not a directory.
    for archive in sorted(input_root.rglob("_output_.zip")):
        log(f"inspect mounted archive {archive}")
        with zipfile.ZipFile(archive) as zf:
            candidates = [info for info in zf.infolist()
                          if re.search(r"(?:^|/)runs/swin_t_224_15ep/best\.pt$", info.filename)]
            for index, info in enumerate(candidates):
                target = temp_root / f"source_swin_{index}.pt"
                with zf.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=8 << 20)
                if sha256_file(target) == EXPECTED_CKPT_SHA256:
                    log(f"verified checkpoint from {info.filename}")
                    return target
    raise RuntimeError("No mounted Swin checkpoint matches the audited SHA256; refusing to train.")


def extract_expected(archive, target_root, manifest, mapping):
    expected_by_zip = {}
    for row in manifest["items"]:
        relative = row["relative_path"]
        pv_class, filename = relative.split("/", 1)
        pw_class = mapping.get(pv_class)
        if not pw_class or "/" in filename or filename in (".", ".."):
            raise ValueError(f"Unsafe or unmapped manifest entry: {relative}")
        name = f"plantwild/images/{pw_class}/{filename}"
        if name in expected_by_zip:
            raise ValueError(f"Duplicate manifest zip path {name}")
        expected_by_zip[name] = row
    found = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            row = expected_by_zip.get(info.filename)
            if row is None:
                continue
            data = zf.read(info)
            if hashlib.sha256(data).hexdigest() != row["file_sha256"]:
                raise RuntimeError(f"Dataset hash drift: {row['relative_path']}")
            dest = target_root / row["relative_path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            found += 1
            if found % 1000 == 0:
                log(f"extracted and verified {found}/{manifest['n']}")
    if found != manifest["n"]:
        raise RuntimeError(f"Incomplete frozen subset {found}/{manifest['n']}")
    log(f"frozen dataset verified: {found} images")


def main():
    if not re.fullmatch(r"[0-9a-f]{40}", CODE_REVISION):
        raise RuntimeError("Kernel source revision must be pinned before submission.")
    import numpy as np
    import torch
    import torchvision
    if not torch.cuda.is_available():
        raise RuntimeError("GPU allocation is required; refusing a long CPU run.")
    temp_parent = "/kaggle/temp" if Path("/kaggle/temp").exists() else None
    with tempfile.TemporaryDirectory(prefix="plantwild_cv_", dir=temp_parent) as temp_dir:
        temp_root = Path(temp_dir)
        src = temp_root / "src"
        src.mkdir()
        for name in SCRIPTS:
            fetch(f"{REPO_RAW}/{CODE_REVISION}/ml/src/{name}", src / name)
        protocol_root = f"{REPO_RAW}/{CODE_REVISION}/ml/artifacts/plantwild_cv_protocol"
        manifest_path = fetch(f"{protocol_root}/expected_manifest.json", temp_root / "expected_manifest.json")
        source_hashes = fetch(f"{protocol_root}/source_overlap_hashes.json", temp_root / "source_overlap_hashes.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sys.path.insert(0, str(src))
        from plantwild_map import PLANTWILD_TO_PV
        checkpoint = find_checkpoint(temp_root)
        checkpoint_info = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if checkpoint_info.get("args", {}).get("model") != "swin_t" or len(checkpoint_info["classes"]) != 38:
            raise RuntimeError("Unexpected source checkpoint model/classes.")
        del checkpoint_info
        archive = fetch(PW_URL, temp_root / "plantwild.zip")
        target_root = temp_root / "plantwild_subset"
        extract_expected(archive, target_root, manifest, PLANTWILD_TO_PV)
        archive.unlink()  # Exact known temporary file, not a user file.
        work = Path("/kaggle/working")
        out = work / "plantwild_swin_scratch_cv"
        execution = {"code_revision": CODE_REVISION,
                     "checkpoint_sha256": EXPECTED_CKPT_SHA256,
                     "manifest_sha256": sha256_file(manifest_path),
                     "source_overlap_file_sha256": sha256_file(source_hashes),
                     "python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "numpy": np.__version__,
                     "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                     "dataset_url": PW_URL, "raw_target_n": manifest["n"],
                     "output_policy": "audit, metrics and predictions only; no source images or weights"}
        command = [sys.executable, "-u", str(src / "finetune_plantwild.py"),
                   "--ckpt", str(checkpoint), "--plantwild-root", str(target_root),
                   "--source-hashes", str(source_hashes), "--expected-manifest", str(manifest_path),
                   "--out-dir", str(out), "--folds", "5", "--epochs", "4",
                   "--img-size", "224", "--batch-size", "64", "--num-workers", "2",
                   "--threads", "4", "--backbone-lr", "0.0001", "--head-lr", "0.001",
                   "--weight-decay", "0.0001", "--label-smoothing", "0.1", "--seed", "42",
                   "--init", "scratch"]
        log("begin M-11 scratch control: random init, fixed four-epoch five-fold")
        completed = subprocess.run(command, check=False, cwd=str(temp_root))
        (work / "execution.json").write_text(json.dumps(execution, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"Training failed with exit {completed.returncode}")
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        if summary.get("is_smoke"):
            raise RuntimeError("A smoke result must never be published as the full experiment.")
        log("complete: all outputs are compact result and audit files")
        print("KERNEL_RESULT_JSON_BEGIN", flush=True)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        print("KERNEL_RESULT_JSON_END", flush=True)


if __name__ == "__main__":
    main()
