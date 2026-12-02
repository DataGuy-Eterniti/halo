"""BioHaloRa Phase 2B split, freeze, regression and paired-score checks."""

import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from biohalora.compare import PAIR_FIELDS, compare_pair, compare_runs
from biohalora.evaluate import evaluate
from biohalora.experiment import build_script
from biohalora.leakage import audit_splits
from biohalora.prepare import ROOT, build_artifacts, prepare
from biohalora.regression import generate_regression
from biohalora.validate_config import read_config, validate_config
from biohalora.verify import verify_answer


class Phase2BTests(unittest.TestCase):
    def test_delivered_phase2b_files_match_regeneration(self):
        directory = ROOT / "biohalora/data/phase2b"
        for name, expected in build_artifacts().items():
            with self.subTest(file=name):
                self.assertEqual((directory / name).read_bytes(), expected)

    def test_experiment_plan_is_complete_and_quotes_paths(self):
        script = build_script("/scratch/adapter dir", "/scratch/experiment one")
        self.assertEqual(script.count("python -m biohalora.infer --execute"), 18)
        self.assertEqual(script.count("python -m biohalora.compare"), 3)
        self.assertIn("'/scratch/adapter dir'", script)
        self.assertIn("set -euo pipefail", script)
        with self.assertRaises(ValueError):
            build_script("/scratch/adapter", "/workspace/results")

    def test_general_reference_identities(self):
        rows = generate_regression()
        self.assertEqual(len(rows), 100)
        self.assertEqual(set(Counter(row["domain"] for row in rows).values()), {25})
        for row in rows:
            p, value = row["parameters"], row["expected"]["value"]
            with self.subTest(id=row["id"]):
                if row["family"] == "regression_integer_remainders":
                    self.assertEqual((p["a"]*p["b"]-p["c"]-value) % 11, 0)
                    self.assertTrue(0 <= value < 11)
                elif row["family"] == "regression_unit_price":
                    self.assertAlmostEqual(value*p["b"], p["a"]*p["c"], delta=1e-6)
                elif row["family"] == "regression_set_deduction":
                    self.assertEqual(value + p["metal_red"], p["red"])
                else:
                    geometric = (p["factor"]**p["steps"]-1)/(p["factor"]-1)
                    self.assertEqual(value, p["start"]*p["factor"]**p["steps"] + p["offset"]*geometric)
                self.assertTrue(verify_answer(row, json.dumps(row["expected"]))["correct"])

    def test_original_eval_hash_and_cross_split_audit(self):
        original = ROOT / "biohalora/data/eval.jsonl"
        self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(),
                         "e2f301fdc5996a47f760ae82c471bbebbed416c701145c817ac6bbd0c027008c")
        files = build_artifacts()
        manifest = json.loads(files["manifest.json"])
        self.assertEqual(manifest["leakage_audit"]["split_counts"],
                         {"phase2a_train": 200, "frozen_eval": 100, "train_v2": 2000, "challenge": 200, "regression": 100})
        for split, count in (("train", 2000), ("challenge", 200), ("regression", 100)):
            rows = [json.loads(line) for line in files[f"{split}.jsonl"].splitlines()]
            self.assertEqual(len(rows), count)

    def test_leakage_guard_rejects_disguised_numeric_variants(self):
        row = {"id": "x", "family": "one", "template_id": "one", "prompt": "Compute the mass of 25 molecules given the following 6 constants."}
        changed = {**row, "id": "y", "family": "two", "template_id": "two",
                   "prompt": "Compute the mass of 85 molecules given the following 9 constants."}
        with self.assertRaisesRegex(ValueError, "normalized"):
            audit_splits({"train": [row], "test": [changed]})
        changed["prompt"] = "Compute the mass of 85 molecules given the following 9 constants now."
        with self.assertRaisesRegex(ValueError, "Near-duplicate"):
            audit_splits({"train": [row], "test": [changed]})

    def test_new_freeze_reproducible_and_refuses_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            prepare(directory)
            prepare(directory, check=True)
            before = (Path(directory)/"challenge.jsonl").read_bytes()
            with self.assertRaises(ValueError):
                prepare(directory, seed=13)
            self.assertEqual((Path(directory)/"challenge.jsonl").read_bytes(), before)

    def test_recipe_phase_does_not_allow_frozen_data(self):
        config = read_config(ROOT/"biohalora/configs/sft_lora_phase2b.yaml")
        self.assertFalse(validate_config(config, phase="2B")["runtime_validated"])
        config["dataset"] = ["biohalora/data/phase2b/challenge.jsonl"]
        with self.assertRaises(ValueError):
            validate_config(config, phase="2B")

    def test_invalid_tasks_do_not_inflate_unit_accuracy(self):
        rows = [
            {"id": "n", "domain": "test", "difficulty": "basic", "answer_kind": "numeric",
             "expected": {"value": 1, "unit": "mol"}, "rtol": 0, "atol": 0},
            {"id": "i", "domain": "test", "difficulty": "advanced", "answer_kind": "invalid",
             "expected": {"status": "invalid", "reason": "impossible_fraction"}, "rtol": 0, "atol": 0},
        ]
        answers = [{"id": "n", "response": '{"value":1,"unit":"g"}'},
                   {"id": "i", "response": json.dumps(rows[1]["expected"])}]
        report = evaluate(rows, answers)
        self.assertEqual(report["overall"]["unit_correctness"], 0)
        self.assertEqual(report["overall"]["accuracy"], 0.5)
        self.assertIsNone(report["answer_kinds"]["invalid"]["unit_correctness"])
        self.assertEqual(report["difficulties"]["advanced"]["accuracy"], 1)


class PairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.rows = [{"id": "a", "prompt": "One?", "domain": "general", "difficulty": "basic",
                      "expected": {"value": 1, "unit": "1"}, "rtol": 0, "atol": 0}]
        self.prompts = self.directory/"prompts.jsonl"
        self.prompts.write_text('{"id":"a","prompt":"One?"}\n', encoding="utf-8")
        self.dataset = self.directory/"data.jsonl"
        self.dataset.write_text(json.dumps(self.rows[0])+"\n", encoding="utf-8")

    def run_file(self, name, seed, adapter=None, value=1):
        path = self.directory/f"{name}-{seed}.jsonl"
        path.write_text(json.dumps({"id": "a", "response": json.dumps({"value": value, "unit": "1"})})+"\n", encoding="utf-8")
        meta = {key: "fixture" for key in PAIR_FIELDS}
        meta.update(seed=seed, execution_state="executed", adapter=adapter,
                    adapter_sha256="fixture-adapter" if adapter else None,
                    dataset_sha256=hashlib.sha256(self.prompts.read_bytes()).hexdigest(),
                    predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        path.with_suffix(".metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        return path

    def test_three_seed_report_retains_regression(self):
        bases = [self.run_file("base", s) for s in (1, 2, 3)]
        loras = [self.run_file("lora", s, adapter="adapter", value=0) for s in (1, 2, 3)]
        report = compare_runs(self.dataset, self.prompts, bases, loras)
        self.assertEqual(report["accuracy_delta"], -1)
        self.assertTrue(report["regression_detected"])
        self.assertEqual(len(report["pairs"]), 3)

    def test_mismatched_seed_hash_or_adapter_rejected(self):
        base = self.run_file("base", 1)
        for lora in [self.run_file("lora", 2, adapter="adapter"), self.run_file("no-adapter", 1)]:
            with self.assertRaises(ValueError):
                compare_pair(self.rows, self.prompts, base, lora)
        lora = self.run_file("lora", 1, adapter="adapter")
        lora.write_text("\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash"):
            compare_pair(self.rows, self.prompts, base, lora)

    def test_duplicate_seeds_and_omitted_runs_rejected(self):
        base = self.run_file("base", 1)
        lora = self.run_file("lora", 1, adapter="adapter")
        for bases, loras in [([base], [lora]), ([base]*3, [lora]*3)]:
            with self.assertRaises(ValueError):
                compare_runs(self.dataset, self.prompts, bases, loras)


if __name__ == "__main__":
    unittest.main()
