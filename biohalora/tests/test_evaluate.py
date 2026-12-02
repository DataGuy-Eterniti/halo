"""BioHaloRa evaluation denominators, malformed files, and CLI provenance."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from biohalora.evaluate import evaluate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.examples = [
            {"id": "a", "domain": "kinetics", "expected": {"value": 2, "unit": "mM"}, "rtol": 1e-6, "atol": 1e-8},
            {"id": "b", "domain": "acid_base", "expected": {"value": 7, "unit": "pH"}, "rtol": 1e-6, "atol": 1e-8},
        ]
        self.prediction = {"id": "a", "response": '{"value":2000,"unit":"uM"}'}

    def test_missing_answer_keeps_denominator(self):
        report = evaluate(self.examples, [self.prediction])
        self.assertEqual(report["overall"], {"count": 2, "accuracy": 0.5, "unit_correctness": 0.5, "invalid_answer_rate": 0.5})
        self.assertEqual(report["domains"]["kinetics"]["accuracy"], 1.0)
        self.assertEqual(report["per_example"][1]["reason"], "missing_prediction")

    def test_unit_metric_independent_of_value(self):
        report = evaluate(self.examples, [{"id": "a", "response": '{"value":999,"unit":"mM"}'},
                                          {"id": "b", "response": '{"value":7,"unit":"mol"}'}])
        self.assertEqual(report["overall"]["accuracy"], 0.0)
        self.assertEqual(report["overall"]["unit_correctness"], 0.5)
        self.assertEqual(report["overall"]["invalid_answer_rate"], 0.0)

    def test_unknown_duplicates_and_schema_rejected(self):
        for predictions in [[self.prediction, self.prediction], [{**self.prediction, "id": "x"}],
                            [{**self.prediction, "reward": 1}], [{"id": "a", "response": {}}]]:
            with self.assertRaises(ValueError):
                evaluate(self.examples, predictions)
        with self.assertRaises(ValueError):
            evaluate(self.examples + self.examples, [])
        with self.assertRaises(ValueError):
            evaluate([], [])

    def test_cli_records_metadata_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset, predictions, output = root / "eval.jsonl", root / "predictions.jsonl", root / "report.json"
            dataset.write_text("".join(json.dumps(row) + "\n" for row in self.examples), encoding="utf-8")
            predictions.write_text(json.dumps(self.prediction) + "\n", encoding="utf-8")
            command = [sys.executable, "-m", "biohalora.evaluate", "--dataset", str(dataset),
                       "--predictions", str(predictions), "--output", str(output), "--model", "test-fixture",
                       "--revision", "fixture", "--seed", "17"]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["metadata"]["seed"], 17)
            self.assertEqual(len(report["metadata"]["dataset_sha256"]), 64)
            self.assertEqual(report["overall"]["count"], 2)
            predictions.write_text('{"id":"a","id":"b","response":"x"}\n', encoding="utf-8")
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("Duplicate JSON key", completed.stderr)


if __name__ == "__main__":
    unittest.main()
