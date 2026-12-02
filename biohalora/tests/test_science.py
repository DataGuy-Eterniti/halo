"""BioHaloRa Phase 2B generation and scientific limiting-case checks."""

import math
import unittest
from collections import Counter

from biohalora.generate import DOMAINS, generate_dataset
from biohalora.science import generate_science


class ScienceGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training, cls.challenge = generate_science()

    def test_counts_domains_and_difficulty(self):
        self.assertEqual(len(self.training), 2000)
        self.assertEqual(len(self.challenge), 200)
        self.assertEqual(Counter(r["domain"] for r in self.training), dict.fromkeys(DOMAINS, 400))
        self.assertEqual(Counter(r["domain"] for r in self.challenge), dict.fromkeys(DOMAINS, 40))
        self.assertEqual(Counter(r["difficulty"] for r in self.training),
                         {"basic": 500, "intermediate": 500, "advanced": 1000})
        self.assertEqual(Counter(r["answer_kind"] for r in self.training),
                         {"numeric": 1750, "invalid": 250})
        self.assertEqual(Counter(r["answer_kind"] for r in self.challenge),
                         {"numeric": 150, "invalid": 50})

    def test_family_prompt_and_id_separation(self):
        splits = [*generate_dataset(), self.training, self.challenge]
        for index, left in enumerate(splits):
            self.assertEqual(len({row["prompt"] for row in left}), len(left))
            self.assertEqual(len({row["id"] for row in left}), len(left))
            for right in splits[index + 1:]:
                for field in ("prompt", "id", "family", "template_id"):
                    self.assertFalse({r[field] for r in left} & {r[field] for r in right})

    def test_reproducible_separate_random_streams(self):
        self.assertEqual((self.training, self.challenge), generate_science())
        changed, _ = generate_science(seed=123)
        self.assertNotEqual(changed, self.training)

    def test_all_prompts_share_the_validity_contract(self):
        for row in self.training + self.challenge:
            with self.subTest(id=row["id"]):
                self.assertIn('"status": "invalid"', row["prompt"])
                self.assertIn('"value": <finite number>', row["prompt"])
                self.assertTrue(row["solution"] and row["assumptions"] and row["provenance"])
                if row["answer_kind"] == "numeric":
                    self.assertTrue(math.isfinite(row["expected"]["value"]))

    def test_mechanistic_bounds(self):
        for row in self.training + self.challenge:
            if row["answer_kind"] != "numeric":
                continue
            value, parameters = row["expected"]["value"], row["parameters"]
            with self.subTest(id=row["id"]):
                if row["family"] == "deactivating_enzyme":
                    full_activity = (parameters["enzyme_um"] * parameters["kcat"]
                                     * parameters["duration_s"])
                    self.assertGreater(value, 0)
                    self.assertLess(value, full_activity)
                elif row["family"] == "diffusion_resistance":
                    self.assertLess(value, parameters["intrinsic_um_s"])
                    self.assertLess(value, parameters["transport_mm_min"] * 1000 / 60)
                elif row["family"] == "dilute_acid_water":
                    self.assertGreater(value, 0)
                    self.assertLess(value, 7)
                elif row["family"] in {"mass_to_mole_fraction", "binomial_isotopologue"}:
                    self.assertGreaterEqual(value, 0)
                    self.assertLessEqual(value, 1)
                elif row["family"] == "redox_reoxidation":
                    self.assertGreaterEqual(value, 0)
                elif row["family"] == "branch_carbon":
                    self.assertLess(value, 6 * parameters["glucose_mmol"])
                    self.assertGreater(value, 0)


if __name__ == "__main__":
    unittest.main()
