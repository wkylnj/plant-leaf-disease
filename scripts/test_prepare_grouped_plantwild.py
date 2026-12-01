"""Model-free tests for frozen all-candidate group sensitivity preparation.

python -B -m unittest discover -s scripts -p test_prepare_grouped_plantwild.py -v
Tests the real archived inputs/output plus independent exhaustive candidate
retrieval and malicious/accidental identity/fold drift. Does not train models.
"""
from __future__ import annotations

import copy
import json
import random
import unittest
from collections import Counter, defaultdict

import prepare_grouped_plantwild as grouped


class GroupingUnitTests(unittest.TestCase):
    def test_transitive_cross_label_edges_and_singletons_are_preserved(self):
        paths = ["c/a.jpg", "d/b.jpg", "d/c.jpg", "e/single.jpg"]
        edges = [(paths[0], paths[1]), (paths[1], paths[2])]
        groups = grouped.connected_groups(paths, edges)
        self.assertEqual(sorted(map(len, groups.values())), [1, 3])
        self.assertEqual({p for members in groups.values() for p in members}, set(paths))
        self.assertEqual(groups, grouped.connected_groups(reversed(paths), list(reversed(edges))))

    def test_allocator_is_seeded_and_input_order_independent(self):
        labels = {f"class_{i % 4}/{i}.jpg": i % 4 for i in range(160)}
        edges = [("class_0/0.jpg", "class_1/1.jpg"), ("class_1/1.jpg", "class_2/2.jpg")]
        groups = grouped.connected_groups(labels, edges)
        first = grouped.allocate_folds(groups, labels)
        reverse_groups = dict(reversed(list(groups.items())))
        reverse_labels = dict(reversed(list(labels.items())))
        self.assertEqual(first, grouped.allocate_folds(reverse_groups, reverse_labels))
        self.assertEqual(set(first.values()), set(range(5)))

    def test_invalid_endpoints_and_paths_fail_closed(self):
        with self.assertRaises(ValueError):
            grouped.connected_groups(["a/x.jpg"], [("a/x.jpg", "missing/z.jpg")])
        for path in ("../a.jpg", "/a/b.jpg", "C:/a/b.jpg", "a\\b.jpg", "a/../b.jpg", "a//b.jpg"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                grouped.clean_relative(path)


class FrozenDataContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = grouped.REPO
        cls.base, cls.retained, cls.near, cls.edges = grouped.load_frozen_inputs(cls.repo)
        cls.plan = grouped.load_json(cls.repo / grouped.OUTPUT)

    def test_frozen_identities_and_input_byte_hashes(self):
        self.assertTrue(grouped.validate_against_inputs(self.plan, self.retained, self.edges))
        self.assertEqual(self.plan["base_manifest_sha256"], grouped.file_sha256(self.repo / grouped.BASE))
        self.assertEqual(len(self.base["items"]), 7453)
        for relative, digest in self.plan["inputs"].items():
            self.assertEqual(grouped.file_sha256(self.repo / relative), digest, relative)
        self.assertEqual(self.plan["generator"]["sha256"], grouped.file_sha256(self.repo / "scripts/prepare_grouped_plantwild.py"))

    def test_exactly_7182_samples_32_classes_one_fold_each(self):
        rows = self.plan["folds"]
        self.assertEqual(len(rows), 7182)
        self.assertEqual(len({r["relative_path"] for r in rows}), 7182)
        self.assertEqual(len({r["label"] for r in rows}), 32)
        self.assertEqual(len(self.plan["classes"]), 38)
        self.assertEqual(sum(Counter(r["fold"] for r in rows).values()), 7182)
        for fold in range(5):
            self.assertEqual(len({r["label"] for r in rows if r["fold"] == fold}), 32)

    def test_all_candidate_edges_and_groups_stay_within_folds(self):
        rows = {r["path"]: r for r in self.plan["folds"]}
        for a, b in self.edges:
            self.assertEqual(rows[a]["group"], rows[b]["group"])
            self.assertEqual(rows[a]["fold"], rows[b]["fold"])
        group_folds = defaultdict(set)
        for row in rows.values():
            group_folds[row["group"]].add(row["fold"])
        self.assertTrue(all(len(folds) == 1 for folds in group_folds.values()))
        # Cross-label edges are included, never removed as inconvenient conflicts.
        cross_label = [(a, b) for a, b in self.edges if rows[a]["label"] != rows[b]["label"]]
        self.assertEqual(len(cross_label), 88)
        self.assertTrue(all(rows[a]["group"] == rows[b]["group"] for a, b in cross_label))

    def test_independent_complete_hamming_retrieval_equals_all_208_edges(self):
        records = self.near["records"]
        phash = [int(r["phash64"], 16) for r in records]
        dhash = [int(r["dhash64"], 16) for r in records]
        # Independent scalar scan, no audit helper and no NxN matrix.
        found = set()
        for i, (ph, dh) in enumerate(zip(phash, dhash)):
            for j in range(i + 1, len(records)):
                if (ph ^ phash[j]).bit_count() <= 8 or (dh ^ dhash[j]).bit_count() <= 4:
                    found.add((records[i]["relative_path"], records[j]["relative_path"]))
        self.assertEqual(len(found), 208)
        self.assertEqual(found, set(self.edges))

    def test_deterministic_reallocation_matches_frozen_assignment(self):
        groups = {g["group"]: g["members"] for g in self.plan["groups"]}
        labels = {r["path"]: r["label"] for r in self.plan["folds"]}
        items = list(groups.items())
        random.Random(999).shuffle(items)
        recomputed = grouped.allocate_folds(dict(items), labels)
        self.assertEqual(recomputed, {g["group"]: g["fold"] for g in self.plan["groups"]})

    def assert_bad_plan(self, edit):
        altered = copy.deepcopy(self.plan)
        edit(altered)
        # Refresh the digest so tests exercise constraints, not only checksums.
        altered["assignment_sha256"] = grouped.sha256(grouped.canonical(altered["folds"]))
        with self.assertRaises(ValueError):
            grouped.validate_against_inputs(altered, self.retained, self.edges)

    def test_path_label_hash_drift_duplicate_and_cross_fold_split_are_rejected(self):
        mutations = {
            "duplicate_path": lambda p: p["folds"].__setitem__(1, copy.deepcopy(p["folds"][0])),
            "wrong_label": lambda p: p["folds"][0].__setitem__("label", 37),
            "wrong_file_hash": lambda p: p["folds"][0].__setitem__("file_sha256", "0" * 64),
            "wrong_pixel_hash": lambda p: p["folds"][0].__setitem__("pixel_sha256", "0" * 64),
            "path_drift": lambda p: p["folds"][0].__setitem__("path", "other/x.jpg"),
            "base_fold_drift": lambda p: p["folds"][0].__setitem__("base_fold", (p["folds"][0]["base_fold"] + 1) % 5),
        }
        for name, change in mutations.items():
            with self.subTest(name=name):
                self.assert_bad_plan(change)
        a, _ = self.edges[0]
        index = next(i for i, r in enumerate(self.plan["folds"]) if r["path"] == a)
        self.assert_bad_plan(lambda p: p["folds"][index].__setitem__("fold", (p["folds"][index]["fold"] + 1) % 5))

    def test_locked_training_protocol_and_no_model_imports(self):
        training = self.plan["training"]
        self.assertEqual((training["model"], training["init"], training["epochs"], training["strong_aug"]),
                         ("swin_t", "pv", 4, False))
        self.assertTrue(training["forbid_test_or_oof_model_selection"])
        self.assertTrue(training["forbid_accuracy_based_edge_selection"])
        self.assertEqual(training["fold_seeds"], [42, 43, 44, 45, 46])
        import ast
        tree = ast.parse((self.repo / "scripts/prepare_grouped_plantwild.py").read_text(encoding="utf-8"))
        modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        modules |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertFalse(any(m and m.split(".")[0] in {"torch", "torchvision", "finetune_plantwild"} for m in modules))

    def test_json_schema_when_validator_is_available(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("Optional jsonschema unavailable; semantic constraints tested directly")
        schema = grouped.load_json(self.repo / grouped.SCHEMA)
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.Draft202012Validator(schema).validate(self.plan)


if __name__ == "__main__":
    unittest.main(verbosity=2)
