"""Self-contained target-delivery kernel; generated assets are hash-bound.

Source images/archives and embedded code are temporary. Export only checkpoints,
OOF predictions, frozen memberships, audits and machine-readable verification.
"""
from __future__ import annotations
import base64
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
import zlib

BUNDLE = json.loads(r'''__TARGET_BUNDLE_JSON__''')
SOURCE_CHECKPOINT = "4931e6761a8d24caa8dc817c59d030fd2f04d13041c8c2d165268ddd09609a59"
PW_URL = "https://huggingface.co/datasets/uqtwei2/PlantWild/resolve/main/plantwild.zip"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def unpack_assets(root):
    for relative, entry in BUNDLE["assets"].items():
        if relative.startswith("/") or "\\" in relative or any(p in ("", ".", "..") for p in relative.split("/")):
            raise ValueError("Unsafe embedded asset path")
        data = zlib.decompress(base64.b64decode(entry["zlib_base64"], validate=True))
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("Embedded asset digest mismatch")
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def checkpoint(root):
    input_root = Path("/kaggle/input")
    for path in sorted(input_root.rglob("best.pt")):
        if sha(path) == SOURCE_CHECKPOINT:
            return path
    for archive in sorted(input_root.rglob("_output_.zip")):
        with zipfile.ZipFile(archive) as handle:
            for info in handle.infolist():
                if info.filename.endswith("runs/swin_t_224_15ep/best.pt"):
                    target = root / "source_swin_t.pt"
                    with handle.open(info) as source, target.open("wb") as dest:
                        shutil.copyfileobj(source, dest, 8 << 20)
                    if sha(target) == SOURCE_CHECKPOINT:
                        return target
    raise RuntimeError("Mounted Swin-T PV checkpoint does not match frozen SHA256")


def fetch(path):
    partial = path.with_suffix(".partial")
    for attempt in range(3):
        try:
            request = urllib.request.Request(PW_URL, headers={"User-Agent": "plant-leaf-model-delivery/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
                size, expected = 0, response.headers.get("Content-Length")
                for block in iter(lambda: response.read(8 << 20), b""):
                    handle.write(block)
                    size += len(block)
            if expected is not None and size != int(expected):
                raise OSError("Incomplete target dataset archive")
            partial.replace(path)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def main():
    import torch
    import torchvision
    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("This kernel requires Kaggle CUDA; local training is disabled")
    if BUNDLE["protocol"] != "plantwild_target_delivery_v1":
        raise ValueError("Unexpected delivery protocol")
    out = Path("/kaggle/working") / "plantwild_target_delivery_v1"
    if out.exists():
        raise FileExistsError("Output already exists; refusing to overwrite/retrain")
    out.mkdir()
    execution = {"status": "preparing", "bundle": {key: value for key, value in BUNDLE.items() if key != "assets"},
                 "asset_sha256": {key: entry["sha256"] for key, entry in BUNDLE["assets"].items()},
                 "source_checkpoint_sha256": SOURCE_CHECKPOINT,
                 "dataset_url": PW_URL, "python": platform.python_version(),
                 "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                 "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    write_json(out / "execution.json", execution)
    started = time.monotonic()
    temp_parent = "/kaggle/temp" if Path("/kaggle/temp").is_dir() else None
    try:
        with tempfile.TemporaryDirectory(prefix="plantwild_target_", dir=temp_parent) as temporary:
            root = Path(temporary)
            unpack_assets(root)
            src = root / "ml/src"
            sys.path.insert(0, str(src))
            from plantwild_map import PLANTWILD_TO_PV
            # Pinned extraction helper has no training side effect on import.
            sys.path.insert(0, str(root / "kaggle/plantwild_resnet18"))
            from run import extract_expected
            ckpt = checkpoint(root)
            archive = root / "plantwild.zip"
            fetch(archive)
            manifest = root / "ml/artifacts/plantwild_cv_protocol/expected_manifest.json"
            source_hashes = root / "ml/artifacts/plantwild_cv_protocol/source_overlap_hashes.json"
            target_root = root / "plantwild_subset"
            extract_expected(archive, target_root, json.loads(manifest.read_text(encoding="utf-8")), PLANTWILD_TO_PV)
            archive.unlink()
            run = out / "target"
            command = [sys.executable, "-B", "-u", str(src / "train_target_plantwild.py"),
                       "--mode", "both", "--ckpt", str(ckpt), "--plantwild-root", str(target_root),
                       "--source-hashes", str(source_hashes), "--expected-manifest", str(manifest),
                       "--group-manifest", str(root / "ml/experiments/plantwild_group_sensitivity_v1.json"),
                       "--out-dir", str(run)]
            execution.update(status="training", command=command)
            write_json(out / "execution.json", execution)
            env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
            subprocess.run(command, cwd=root, env=env, check=True, timeout=9 * 3600)
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            if summary["status"] != "completed" or summary["grouped_cv"]["n_oof"] != 7182:
                raise ValueError("Target run did not complete the frozen five-fold protocol")
            execution["status"] = "verifying"
            write_json(out / "execution.json", execution)
            verify = [sys.executable, "-B", str(root / "scripts/verify_target_plantwild.py"), str(run)]
            with (out / "verification.json").open("x", encoding="utf-8") as handle:
                subprocess.run(verify, cwd=root, env=env, check=True, stdout=handle, timeout=900)
            execution["status"] = "passed"
    except Exception as exc:
        execution.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        execution["seconds"] = round(time.monotonic() - started, 2)
        write_json(out / "execution.json", execution)


if __name__ == "__main__":
    main()
