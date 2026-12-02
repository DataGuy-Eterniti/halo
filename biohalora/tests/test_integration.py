"""BioHaloRa integration checks across generated gold data and scoring."""

import json
import unittest

from biohalora.generate import generate_dataset
from biohalora.verify import verify_answer


class ScientificIntegrationTests(unittest.TestCase):
    def test_all_gold_answers_are_accepted(self):
        train, evaluation = generate_dataset()
        for example in train + evaluation:
            with self.subTest(example=example["id"]):
                result = verify_answer(example, json.dumps(example["expected"]))
                self.assertTrue(result["correct"])
                self.assertTrue(result["unit_correct"])
                self.assertFalse(result["invalid"])
                self.assertEqual(result["reward"], 1.0)

    def test_wrong_answers_cannot_get_format_only_reward(self):
        train, evaluation = generate_dataset()
        for example in train + evaluation:
            wrong = dict(example["expected"])
            wrong["value"] += max(1.0, abs(wrong["value"])) * 10
            with self.subTest(example=example["id"]):
                result = verify_answer(example, json.dumps(wrong))
                self.assertFalse(result["correct"])
                self.assertEqual(result["reward"], 0.0)

    def test_answer_contract_is_explicit_in_every_prompt(self):
        train, evaluation = generate_dataset()
        for example in train + evaluation:
            with self.subTest(example=example["id"]):
                self.assertIn("JSON", example["prompt"])
                self.assertIn("unit", example["prompt"])
                self.assertIn("value", example["prompt"])
                self.assertTrue(example["assumptions"])
                self.assertTrue(example["provenance"])


if __name__ == "__main__":
    unittest.main()
