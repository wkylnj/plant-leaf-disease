"""Model deployment contract tests; run with python -m unittest discover -s ml/tests.

Fixtures are tiny local images/toy weights, not trained-model evidence. The real
checkpoint acceptance is separately recorded under ml/artifacts/deployment_*.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "ml" / "src"))
import verify_model_deployment as deployment


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="deployment-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.classes = ["apple", "tomato"]

    def row(self, name="train/apple/a.png", color=(10, 40, 80), label=0, split="train", group="a"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (29, 23), color).save(path)
        return {"relative_path": name, "true_index": label, "true_class": self.classes[label],
                "split": split, "group": group, "file_sha256": deployment.file_sha256(path),
                "pixel_sha256": deployment.pixel_sha256(path)}

    def manifest(self, rows, name="members.json"):
        path = self.root / name
        deployment.write_json(path, {"schema_version": 1, "classes": self.classes, "items": rows})
        return path

    def test_manifest_rejects_class_order_and_image_tampering(self):
        row = self.row()
        manifest = self.manifest([row])
        with self.assertRaisesRegex(ValueError, "classes/order"):
            deployment.read_manifest(manifest, self.root, list(reversed(self.classes)))
        Image.new("RGB", (29, 23), (255, 0, 0)).save(self.root / row["relative_path"])
        with self.assertRaisesRegex(ValueError, "file_sha256 mismatch"):
            deployment.read_manifest(manifest, self.root, self.classes)

    def test_manifest_rejects_path_escape_and_missing_hash(self):
        row = self.row()
        for relative in ("../outside.png", "train//apple/a.png", "train/./apple/a.png", "train/apple/a.png/"):
            with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, "unsafe"):
                deployment.safe_image_path(self.root, relative)
        row.pop("pixel_sha256")
        with self.assertRaisesRegex(ValueError, "requires pixel_sha256"):
            deployment.audit_rows([row], self.root, self.classes, require_hashes=True)

    def test_decoded_pixel_overlap_detected_across_encodings(self):
        train = self.row()
        evaluation = self.row("test/apple/a.bmp", split="test", group="b")
        self.assertNotEqual(train["file_sha256"], evaluation["file_sha256"])
        self.assertEqual(train["pixel_sha256"], evaluation["pixel_sha256"])
        with self.assertRaisesRegex(ValueError, "pixel_sha256"):
            deployment.reject_overlap([train], [evaluation])

    def test_group_overlap_detected_even_when_pixels_differ(self):
        train = self.row()
        evaluation = self.row("test/apple/b.png", color=(30, 10, 4), split="test")
        with self.assertRaisesRegex(ValueError, "group"):
            deployment.reject_overlap([train], [evaluation])

    def test_target_membership_hash_counts_and_split_binding(self):
        train = self.row()
        evaluation = self.row("apple/eval.png", color=(2, 8, 6), split="eval", group="b")
        manifest = self.manifest([train, evaluation])
        checkpoint = {"training": {"protocol": "plantwild_target_delivery_v1", "mode": "grouped-cv",
                                    "manifest_file": manifest.name, "manifest_sha256": deployment.file_sha256(manifest),
                                    "n_train": 1, "n_eval": 1, "fold": 0}}
        rows, provenance = deployment.validate_membership(checkpoint, self.root / "fold.pt", self.root, self.classes, None)
        self.assertTrue(provenance["holdout_proven"])
        deployment.enforce_membership([train], rows, "train")
        with self.assertRaisesRegex(ValueError, "not a checkpoint-bound train"):
            deployment.enforce_membership([evaluation], rows, "train")
        checkpoint["training"]["manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "manifest_sha256"):
            deployment.validate_membership(checkpoint, self.root / "fold.pt", self.root, self.classes, None)

    def test_full_refit_cannot_contain_evaluation_members(self):
        train = self.row()
        evaluation = self.row("apple/eval.png", color=(2, 8, 6), split="eval", group="b")
        manifest = self.manifest([train, evaluation])
        checkpoint = {"training": {"protocol": "plantwild_target_delivery_v1", "mode": "full-refit",
                                    "manifest_file": manifest.name, "manifest_sha256": deployment.file_sha256(manifest),
                                    "n_train": 1, "n_eval": 1}}
        with self.assertRaisesRegex(ValueError, "incompatible"):
            deployment.validate_membership(checkpoint, self.root / "full.pt", self.root, self.classes, None)

    def test_schema_model_and_state_dict_strict_architecture(self):
        state = torch.nn.Linear(3, 2).state_dict()
        for key in ("model", "state_dict"):
            with self.subTest(key=key):
                path = self.root / f"{key}.pt"
                torch.save({key: state, "classes": self.classes, "args": {"model": "resnet18", "img_size": 224}}, path)
                with mock.patch("models.build_model", return_value=(torch.nn.Linear(3, 2), SimpleNamespace(family="CNN"))):
                    _, info, _ = deployment.load_checkpoint(path)
                    self.assertEqual(info["state_key"], key)
                    with self.assertRaisesRegex(ValueError, "architecture mismatch"):
                        deployment.load_checkpoint(path, expected_model="swin_t")
                    with self.assertRaisesRegex(ValueError, "img_size mismatch"):
                        deployment.load_checkpoint(path, expected_img_size=256)
                with mock.patch("models.build_model", return_value=(torch.nn.Linear(3, 3), SimpleNamespace(family="CNN"))):
                    with self.assertRaises(RuntimeError):
                        deployment.load_checkpoint(path)

    def test_selection_is_order_invariant_and_stratified(self):
        rows = [{"relative_path": f"a/{i}.jpg", "true_index": i % 2} for i in range(40)]
        selected = deployment.select_rows(rows, 3, 42, "evaluation")
        self.assertEqual(selected, deployment.select_rows(list(reversed(rows)), 3, 42, "evaluation"))
        self.assertEqual([r["true_index"] for r in selected], [0, 0, 0, 1, 1, 1])

    def options(self, *extra):
        return deployment.build_parser().parse_args(["--checkpoint", "dummy.pt", "--data-root", str(self.root),
                                                     "--output-dir", str(self.root / "out"), *extra])

    def test_static_batch_conflict_and_selection_leak_rejected(self):
        with self.assertRaisesRegex(ValueError, "batch-size 1"):
            deployment.validate_options(self.options("--no-dynamic", "--batch-size", "2"))
        with self.assertRaisesRegex(ValueError, "selection"):
            deployment.validate_options(self.options("--eval-split", "val"))
        with self.assertRaisesRegex(ValueError, "calibration split"):
            deployment.validate_options(self.options("--calibration-split", "test"))
        deployment.validate_options(self.options("--no-dynamic"))

    def test_metrics_use_all_output_classes_and_present_label_f1(self):
        logits = np.array([[0, 2, 1], [1, 0, 2]], dtype=np.float32)
        value = deployment.task_metrics(np.array([0, 1]), logits, ["a", "b", "c"])
        self.assertEqual(value["accuracy"], 0)
        self.assertEqual(value["classes_present"], 2)
        self.assertEqual(value["prediction_space"], 3)
        self.assertEqual(value["confusion_matrix"], [[0, 1, 0], [0, 0, 1], [0, 0, 0]])

    def test_failed_acceptance_is_not_silently_passed(self):
        metrics = {"pytorch": {"accuracy": 1, "macro_f1_present": 1},
                   "onnx_int8": {"accuracy": 0.9, "macro_f1_present": 0.9}}
        comparisons = {"fp32_vs_pytorch": {"allclose": True, "argmax_agreement": 1},
                       "int8_vs_pytorch": {"argmax_agreement": 0.9}}
        self.assertFalse(deployment.acceptance(metrics, comparisons, self.options())["passed"])
        with self.assertRaisesRegex(ValueError, "NaN/Inf"):
            deployment.compare_logits(np.zeros((1, 2)), np.array([[np.nan, 0]]), 1e-4, 1e-4)

    def test_missing_dependency_returns_nonzero_and_failure_record(self):
        output = self.root / "missing-dependency"
        process = subprocess.run([sys.executable, "-S", str(REPO / "scripts" / "verify_model_deployment.py"),
                                  "--checkpoint", str(self.root / "dummy.pt"), "--data-root", str(self.root),
                                  "--output-dir", str(output)], capture_output=True, text=True)
        self.assertEqual(process.returncode, 2, process.stderr)
        failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
        self.assertFalse(failure["passed"])
        self.assertIn("required deployment dependency unavailable", failure["error"])

    def test_existing_output_is_not_overwritten(self):
        output = self.root / "existing"
        output.mkdir()
        sentinel = output / "sentinel.txt"
        sentinel.write_text("preserve", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            code = deployment.main(["--checkpoint", "unused.pt", "--data-root", str(self.root), "--output-dir", str(output)])
        self.assertEqual(code, 2)
        self.assertEqual(sentinel.read_text(), "preserve")

    def test_static_qdq_real_calibration_under_unicode_output_path(self):
        row = self.row()
        transform = deployment.transform_for(32)
        example = deployment.image_tensor(self.root, row, transform).unsqueeze(0)
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()).eval()
        with torch.no_grad():
            model[0].weight.fill_(0.125)
            model[0].bias.zero_()
        directory = self.root / "中文量化目录"
        directory.mkdir()
        fp32, int8 = directory / "fp32.onnx", directory / "int8.onnx"
        deployment.export_model(model, example, fp32, 17, False)
        info = deployment.quantize_model(fp32, int8, "static", [row], self.root, transform)
        self.assertEqual(info["calibration_samples_consumed"], 1)
        self.assertGreater(info["quantized_initializer_count"], 0)
        session = deployment.ort_session(int8, 1)
        self.assertTrue(np.isfinite(session.run(["logits"], {"input": example.numpy()})[0]).all())

    def test_readonly_verification_rejects_forged_success_hash(self):
        artifact = self.root / "fake.onnx"
        artifact.write_bytes(b"not an ONNX model")
        report = self.root / "forged.json"
        deployment.write_json(report, {"schema_version": 1, "status": "completed",
                                      "environment": {"torch_num_threads": 1},
                                      "artifacts": {"onnx_fp32": {"file": artifact.name, "sha256": "0" * 64}},
                                      "acceptance": {"passed": True}})
        before = deployment.file_sha256(report)
        process = subprocess.run([sys.executable, str(REPO / "scripts" / "verify_model_deployment.py"),
                                  "--verify-report", str(report)], capture_output=True, text=True)
        self.assertEqual(process.returncode, 2, process.stdout)
        self.assertIn("artifact sha256 mismatch", process.stderr)
        self.assertEqual(before, deployment.file_sha256(report))
        self.assertEqual(set(self.root.iterdir()), {artifact, report})

    def test_real_preprocessing_static_batch_one_export(self):
        row = self.row()
        transform = deployment.transform_for(32)
        tensor = deployment.image_tensor(self.root, row, transform).unsqueeze(0)
        self.assertEqual(list(tensor.shape), [1, 3, 32, 32])
        # Fixed toy weights test the exporter contract; no model is trained here.
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2)).eval()
        with torch.no_grad():
            model[2].weight.copy_(torch.tensor([[1., 0., -1.], [0., 1., 1.]]))
            model[2].bias.zero_()
        path = self.root / "static.onnx"
        deployment.export_model(model, tensor, path, 17, False)
        session = deployment.ort_session(path, 1)
        self.assertEqual(session.get_inputs()[0].shape, [1, 3, 32, 32])
        with torch.inference_mode():
            reference = model(tensor).numpy()
        actual = session.run(["logits"], {"input": tensor.numpy()})[0]
        self.assertTrue(deployment.compare_logits(reference, actual, 1e-5, 1e-5)["allclose"])
        with self.assertRaises(Exception):
            session.run(None, {"input": tensor.repeat(2, 1, 1, 1).numpy()})


if __name__ == "__main__":
    unittest.main()
