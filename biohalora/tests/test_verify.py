"""BioHaloRa independent unit, conservation and adversarial verifier checks."""

import json
import unittest

from biohalora.verify import check_conservation, parse_formula, verify_answer


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.example = {"expected": {"value": 2.0, "unit": "mM"}, "rtol": 1e-6, "atol": 1e-8}

    def test_concentration_conversion(self):
        for value, unit in [(2000, "uM"), (0.002, "M"), (2, "mmol/L")]:
            with self.subTest(unit=unit):
                self.assertTrue(verify_answer(self.example, json.dumps({"value": value, "unit": unit}))["correct"])

    def test_energy_and_rate_conversions(self):
        for expected, answer in [({"value": -30.5, "unit": "kJ/mol"}, {"value": -30500, "unit": "J/mol"}),
                                 ({"value": 0.5, "unit": "mM/s"}, {"value": 500, "unit": "uM/s"}),
                                 ({"value": 4, "unit": "1/s"}, {"value": 4, "unit": "s^-1"})]:
            example = {**self.example, "expected": expected}
            self.assertEqual(verify_answer(example, json.dumps(answer))["reward"], 1.0)

    def test_dimensions_are_not_just_numbers(self):
        grade = verify_answer(self.example, '{"value":2,"unit":"mol"}')
        self.assertFalse(grade["correct"])
        self.assertFalse(grade["unit_correct"])
        self.assertFalse(grade["invalid"])

    def test_ph_not_dimensionless(self):
        example = {**self.example, "expected": {"value": 7, "unit": "pH"}}
        self.assertFalse(verify_answer(example, '{"value":7,"unit":"1"}')["correct"])

    def test_precision(self):
        self.assertTrue(verify_answer(self.example, '{"value":2.000001,"unit":"mM"}')["correct"])
        self.assertFalse(verify_answer(self.example, '{"value":2.00001,"unit":"mM"}')["correct"])
        zero = {**self.example, "expected": {"value": 0, "unit": "mM"}}
        self.assertTrue(verify_answer(zero, '{"value":1e-9,"unit":"mM"}')["correct"])
        self.assertFalse(verify_answer(zero, '{"value":1e-7,"unit":"mM"}')["correct"])

    def test_reward_hacking_rejected(self):
        attacks = [
            '{"value":NaN,"unit":"mM"}', '{"value":Infinity,"unit":"mM"}',
            '{"value":1e999,"unit":"mM"}', '{"value":true,"unit":"mM"}',
            '{"value":"2","unit":"mM"}', '{"value":2,"unit":"mM","rtol":999}',
            '{"value":0,"value":2,"unit":"mM"}', '{"value":2,"unit":"M","unit":"mM"}',
            '{"value":2,"unit":"mM"} {"value":3,"unit":"mM"}',
            'The answer is {"value":2,"unit":"mM"}', '```json\n{"value":2,"unit":"mM"}\n```',
            '{"value":2,"unit":"millimolar"}', '{"value":2,"unit":["mM"]}',
            '{"value":2}', '[]', '', ' ' * 4097,
        ]
        for attack in attacks:
            with self.subTest(attack=attack[:70]):
                grade = verify_answer(self.example, attack)
                self.assertTrue(grade["invalid"])
                self.assertEqual(grade["reward"], 0.0)

    def test_invalid_reference_fails_loudly(self):
        for tolerance in [-1, float("nan"), float("inf"), True]:
            with self.assertRaises(ValueError):
                verify_answer({**self.example, "rtol": tolerance}, '{"value":2,"unit":"mM"}')

    def test_formula_counts(self):
        self.assertEqual(parse_formula("C6H12O6"), {"C": 6, "H": 12, "O": 6})
        self.assertEqual(parse_formula("Ca3(PO4)2"), {"Ca": 3, "P": 2, "O": 8})
        self.assertEqual(parse_formula("CH3COOH"), {"C": 2, "H": 4, "O": 2})

    def test_formula_rejections(self):
        for formula in ["", "H0", "H02", "2H2O", "(H2O", "H2O)", "()", "Na+", "Xx2", "C.2H2O", "__import__('os')"]:
            with self.subTest(formula=formula), self.assertRaises(ValueError):
                parse_formula(formula)

    def test_conservation(self):
        self.assertTrue(check_conservation({"C6H12O6": 1, "O2": 6}, {"CO2": 6, "H2O": 6}))
        self.assertTrue(check_conservation({"C6H12O6": 1}, {"C2H6O": 2, "CO2": 2}))
        self.assertFalse(check_conservation({"C6H12O6": 1}, {"C2H6O": 1, "CO2": 2}))
        for coefficient in [0, -1, True, float("inf")]:
            with self.assertRaises(ValueError):
                check_conservation({"H2O": coefficient}, {"H2O": 1})

    def test_bad_conservation_reference_raises(self):
        example = {**self.example, "conservation": {"reactants": {"H2": 1}, "products": {"H2O": 1}}}
        with self.assertRaisesRegex(ValueError, "conserve"):
            verify_answer(example, '{"value":2,"unit":"mM"}')

    def test_extreme_conservation_reference_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "overflow"):
            check_conservation({"H1000000": 10**308}, {"H": 1})


if __name__ == "__main__":
    unittest.main()
