"""BioHaloRa ionic conservation and invalid-assumption adversarial checks."""

import copy
import json
import unittest

from biohalora.chemistry import check_reaction
from biohalora.verify import verify_answer


def acid_dissociation():
    return {
        "reactants": [{"formula": "C2H4O2", "charge": 0, "coefficient": 1}],
        "products": [
            {"formula": "C2H3O2", "charge": -1, "coefficient": 1},
            {"formula": "H", "charge": 1, "coefficient": 1},
        ],
    }


class ChargeConservationTests(unittest.TestCase):
    def test_acid_dissociation_and_exact_fractional_scaling(self):
        reaction = acid_dissociation()
        self.assertTrue(check_reaction(reaction))
        for side in reaction.values():
            for species in side:
                species["coefficient"] = 0.1
        self.assertTrue(check_reaction(reaction))

    def test_atoms_balanced_but_charge_wrong(self):
        reaction = acid_dissociation()
        reaction["products"][1]["charge"] = 0
        self.assertFalse(check_reaction(reaction))

    def test_charge_balanced_but_atoms_wrong(self):
        reaction = acid_dissociation()
        reaction["products"][0]["formula"] = "C2H2O2"
        self.assertFalse(check_reaction(reaction))

    def test_bad_species_and_coefficients_raise(self):
        for field, values in {
            "charge": [True, 0.5, float("nan"), "-1", 101],
            "coefficient": [True, 0, -1, float("nan"), float("inf"), 10**400, "1/2"],
        }.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    reaction = acid_dissociation()
                    reaction["reactants"][0][field] = value
                    check_reaction(reaction)
        for reaction in ({}, {"reactants": [], "products": []}, {"reactants": {}, "products": []}):
            with self.assertRaises(ValueError):
                check_reaction(reaction)

    def test_no_tolerance_can_hide_a_charge_defect(self):
        reaction = acid_dissociation()
        reaction["products"].append({"formula": "H", "charge": 1, "coefficient": 1e-30})
        self.assertFalse(check_reaction(reaction))


class InvalidAssumptionTests(unittest.TestCase):
    def setUp(self):
        self.example = {
            "answer_kind": "invalid", "rtol": 1e-6, "atol": 1e-8,
            "expected": {"status": "invalid", "reason": "insufficient_information"},
        }

    def test_correct_rejection_has_no_unit_denominator(self):
        result = verify_answer(self.example, json.dumps(self.example["expected"]))
        self.assertTrue(result["correct"])
        self.assertFalse(result["invalid"])
        self.assertIsNone(result["unit_correct"])
        self.assertEqual(result["reward"], 1.0)

    def test_wrong_reason_and_numeric_guess_are_incorrect(self):
        for response in (
            '{"status":"invalid","reason":"impossible_fraction"}',
            '{"value":12,"unit":"mM"}',
        ):
            result = verify_answer(self.example, response)
            self.assertFalse(result["correct"])
            self.assertFalse(result["invalid"])
            self.assertEqual(result["reward"], 0.0)

    def test_rejection_schema_spoofing_is_invalid(self):
        attacks = (
            '{"status":"invalid","reason":"insufficient_information","value":5}',
            '{"status":"invalid","reason":"insufficient_information","reason":"impossible_fraction"}',
            '{"status":"invalid","reason":[]}',
            '{"status":"invalid","reason":"any excuse"}',
            'The problem is bad {"status":"invalid","reason":"insufficient_information"}',
            '{"status":true,"reason":"insufficient_information"}',
        )
        for response in attacks:
            with self.subTest(response=response):
                result = verify_answer(self.example, response)
                self.assertTrue(result["invalid"])
                self.assertEqual(result["reward"], 0.0)

    def test_always_reject_cannot_solve_valid_problem(self):
        numeric = {**self.example, "answer_kind": "numeric", "expected": {"value": 2, "unit": "mM"}}
        result = verify_answer(numeric, json.dumps(self.example["expected"]))
        self.assertFalse(result["correct"])
        self.assertFalse(result["invalid"])
        self.assertEqual(result["reward"], 0.0)

    def test_invalid_references_fail_loudly(self):
        for change in ({"rtol": float("nan")}, {"answer_kind": "anything"},
                       {"expected": {"status": "invalid", "reason": "anything"}}):
            with self.assertRaises(ValueError):
                verify_answer({**self.example, **change}, "{}")

    def test_charged_numeric_reference_is_validated(self):
        example = {
            "expected": {"value": 2, "unit": "mM"}, "rtol": 1e-6, "atol": 1e-8,
            "charged_reaction": acid_dissociation(),
        }
        self.assertTrue(verify_answer(example, '{"value":2,"unit":"mM"}')["correct"])
        broken = copy.deepcopy(example)
        broken["charged_reaction"]["products"][1]["charge"] = 0
        with self.assertRaisesRegex(ValueError, "charge"):
            verify_answer(broken, '{"value":2,"unit":"mM"}')


if __name__ == "__main__":
    unittest.main()
