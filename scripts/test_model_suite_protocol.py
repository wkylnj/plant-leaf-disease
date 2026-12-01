"""Protocol/selection/render regression tests; no training or network access."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("suite_prepare", ROOT / "scripts/prepare_model_suite.py")
suite = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(suite)


class SuiteProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads(suite.PLAN.read_text(encoding="utf-8"))

    def test_complete_matrix_and_grid_with_one_shared_baseline(self):
        batches = [suite.make_batch(self.plan, name) for name in ("matrix-a", "matrix-b", "sensitivity-a", "sensitivity-b")]
        jobs = [job for batch in batches for job in batch["jobs"]]
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({job["id"] for job in jobs}), 12)
        matrix = [job for job in jobs if job["id"].startswith("pv6_")]
        self.assertEqual(len({job["model"] for job in matrix}), 6)
        grid = [job for job in jobs if job["model"] == "resnet18" and job["pretrained"]]
        self.assertEqual({(job["lr"], job["img_size"]) for job in grid},
                         {(lr, size) for lr in (0.0001, 0.0003, 0.001) for size in (224, 288)})
        scratch = [job for job in jobs if not job["pretrained"]]
        self.assertEqual(len(scratch), 1)
        self.assertEqual(scratch[0]["epochs"], 15)

    def test_selection_uses_validation_and_deterministic_ties(self):
        names = [model for models in self.plan["matrix_batches"].values() for model in models]
        rows = {name: {"model": name, "best_val_acc": 0.5, "params_m": i + 1,
                       "test_acc": 1 - i / 10} for i, name in enumerate(names)}
        rows[names[-1]]["best_val_acc"] = 0.9
        with patch.object(suite, "verify_outputs", return_value=rows):
            selected, _ = suite.top_two(self.plan, [Path("unused")])
            self.assertEqual(selected, [names[-1], names[0]])
            for row in rows.values():
                row["test_acc"] = 0.0
            self.assertEqual(suite.top_two(self.plan, [Path("unused")])[0], selected)

    def test_incomplete_matrix_cannot_choose_seeds(self):
        with patch.object(suite, "verify_outputs", return_value={"resnet18": {}}):
            with self.assertRaisesRegex(ValueError, "all six"):
                suite.top_two(self.plan, [Path("unused")])

    def test_seeds_reuse_42_and_only_add_43_44(self):
        selected = ["resnet18", "swin_t"]
        with patch.object(suite, "top_two", return_value=(selected, [])):
            batches = [suite.make_batch(self.plan, name, [Path("unused")]) for name in ("seeds-a", "seeds-b")]
        jobs = [job for batch in batches for job in batch["jobs"]]
        self.assertEqual({(job["model"], job["seed"]) for job in jobs},
                         {(model, seed) for model in selected for seed in (43, 44)})

    def test_render_round_trip_and_refuse_changed_output(self):
        batch = suite.make_batch(self.plan, "matrix-a")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "render"
            suite.render(batch, out)
            original = (out / "run.py").read_bytes()
            suite.render(batch, out)
            self.assertEqual((out / "run.py").read_bytes(), original)
            changed = dict(batch, suite="different-suite")
            with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
                suite.render(changed, out)
            self.assertEqual((out / "run.py").read_bytes(), original)

    def test_cli_verify_requests_general_revalidation(self):
        with patch.object(suite, "verify_outputs", return_value={"hp_id": {}}) as verify:
            self.assertEqual(suite.main(["verify", "--matrix-root", "unused"]), 0)
            self.assertEqual(verify.call_args.kwargs, {"matrix_only": False})

    def test_rejects_mutated_on_disk_plan_before_outputs(self):
        mutated = dict(self.plan, suite="changed")
        with self.assertRaisesRegex(ValueError, "fixed on-disk"):
            suite.verify_outputs(mutated, [ROOT])


if __name__ == "__main__":
    unittest.main()
