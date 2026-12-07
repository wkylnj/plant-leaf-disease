"""Regenerate numeric fixtures using the actual training validation transform; no training.

Run from the repository with its existing torch/torchvision/Pillow/onnxruntime environment.
Only src/test/resources/inference and src/androidTest/assets/inference are generated.
The JVM tests compare the production Kotlin preprocessor and ORT 1.23.2 to these references.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, __version__ as pillow_version
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.src.data import build_transforms

ASSETS = ROOT / "app/app/src/main/assets/models"
FIXTURES = ROOT / "app/app/src/test/resources/inference"
DEVICE_FIXTURES = ROOT / "app/app/src/androidTest/assets/inference"


def main() -> None:
    # The packaged model is described by the metadata written next to it, so switching models
    # (for example the PlantDoc fused export) only needs this script to be re-run.
    deployment = json.loads((ASSETS / "deployment.json").read_text(encoding="utf-8"))
    model = ASSETS / deployment["asset"]
    model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
    assert model_sha256 == deployment["sha256"], "packaged model differs from deployment.json"
    FIXTURES.mkdir(parents=True, exist_ok=True)
    DEVICE_FIXTURES.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
    transform = build_transforms(224, train=False)
    rng = np.random.default_rng(42)
    leaf = Image.open(ROOT / "app/app/src/main/res/drawable-nodpi/demo_leaf.jpg").convert("RGB")
    yy, xx = np.indices((61, 73))
    gradient = np.stack(((xx * 7 + yy * 3) % 256, (xx * 3 + yy * 13) % 256,
                         (xx * 17 + yy * 11) % 256), axis=-1).astype(np.uint8)
    cases = {
        "red": Image.new("RGB", (256, 256), (255, 0, 0)),
        "gradient_small": Image.fromarray(gradient),
        "wide_odd": Image.fromarray(rng.integers(0, 256, (273, 513, 3), dtype=np.uint8)),
        "tall_odd": Image.fromarray(rng.integers(0, 256, (511, 273, 3), dtype=np.uint8)),
        "downsample": Image.fromarray(rng.integers(0, 256, (777, 1031, 3), dtype=np.uint8)),
        "tiny": Image.fromarray(rng.integers(0, 256, (7, 5, 3), dtype=np.uint8)),
        "leaf": leaf,
        "leaf_odd": leaf.resize((513, 273), Image.Resampling.BICUBIC),
    }
    details = []
    for name, image in cases.items():
        rgb = np.asarray(image, dtype=np.uint8)
        width, height = image.size
        tensor = transform(image).numpy()[None].astype("<f4")
        logits = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
        (FIXTURES / f"{name}.rgb").write_bytes(struct.pack("<II", width, height) + rgb.tobytes())
        (FIXTURES / f"{name}.tensor.f32").write_bytes(tensor.tobytes())
        (FIXTURES / f"{name}.logits.f32").write_bytes(logits.astype("<f4").tobytes())
        details.append({"case": name, "width": width, "height": height,
                        "top3": np.argsort(-logits, kind="stable")[:3].tolist()})
    (FIXTURES / "cases.txt").write_text("\n".join(cases) + "\n", encoding="utf-8")
    # Lossless PNG for future Android JNI/Bitmap/EXIF-path parity tests, independent of JPEG decoders.
    leaf.save(DEVICE_FIXTURES / "leaf.png")
    leaf_logits = session.run(None, {session.get_inputs()[0].name: transform(leaf).numpy()[None]})[0][0]
    scores = np.exp(leaf_logits.astype(np.float64) - leaf_logits.max())
    scores /= scores.sum()
    top = np.argsort(-scores, kind="stable")[:3]
    (DEVICE_FIXTURES / "expected.properties").write_text(
        "\n".join(f"index.{i}={int(index)}\nscore.{i}={scores[index]:.17g}" for i, index in enumerate(top)) + "\n",
        encoding="utf-8")
    report = {"model_id": deployment["model_id"], "model_sha256": model_sha256, "torch": torch.__version__,
              "torchvision": torchvision.__version__, "pillow": pillow_version,
              "onnxruntime_reference": ort.__version__, "cases": details,
              "scope": "Numeric preprocessing/runtime parity, not accuracy or Android latency."}
    (FIXTURES / "reference.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
