"""BioHaloRa independent high-precision reference and metamorphic tests."""

import copy
import json
import math
import random
import unittest

from biohalora.generate import _exercise
from biohalora.reference import solve_reference
from biohalora.science import generate_science
from biohalora.verify import verify_answer


def reference(family, **parameters):
    return solve_reference({"family": family, "parameters": parameters})


class IndependentReferenceTests(unittest.TestCase):
    def test_every_generated_reference(self):
        train, challenge = generate_science()
        families = set()
        for row in train + challenge:
            families.add(row["family"])
            with self.subTest(id=row["id"], family=row["family"]):
                reference_input = {"family": row["family"], "parameters": row["parameters"]}
                answer = solve_reference(reference_input)
                self.assertTrue(verify_answer(row, json.dumps(answer))["correct"])
        self.assertEqual(len(families), 35)

    def test_v1_generator_families_have_independent_references(self):
        families = (
            "michaelis_menten", "turnover_number", "competitive_inhibition",
            "hill_cooperativity", "enthalpy_entropy", "reaction_quotient",
            "redox_free_energy", "coupled_reactions", "molar_mass",
            "carbon_mass_fraction", "degree_unsaturation", "isotope_mass_shift",
            "buffer_ph", "strong_acid_ph", "weak_acid_equilibrium",
            "buffer_neutralization", "alcohol_fermentation", "lactate_fermentation",
            "oxygen_limited_respiration", "sucrose_hydrolysis",
        )
        for family in families:
            with self.subTest(family=family):
                _, value, unit, parameters, _, _ = _exercise(family, random.Random(f"reference:{family}"))
                answer = solve_reference({"family": family, "parameters": parameters})
                self.assertEqual(answer["unit"], unit)
                self.assertTrue(math.isclose(answer["value"], value, rel_tol=1e-9, abs_tol=1e-12))

    def test_gold_and_solution_cannot_influence_reference(self):
        row = generate_science()[0][0]
        corrupted = copy.deepcopy(row)
        corrupted["expected"] = {"value": -123456, "unit": "pH"}
        corrupted["solution"] = "irrelevant"
        self.assertEqual(solve_reference(row), solve_reference(corrupted))

    def test_hand_calculated_unit_examples(self):
        self.assertAlmostEqual(reference("activity_density", activity_u=6, volume_ml=2)["value"], 50)
        diluted = reference("diluted_catalyst", stock_nm=1000, aliquot_ul=100,
                            total_ml=1, kcat=10)
        self.assertAlmostEqual(diluted["value"], 1)
        calorimetry = reference("calorimetric_heat", solution_g=100, heat_capacity=4,
                               delta_k=2, reactant_mmol=20)
        self.assertAlmostEqual(calorimetry["value"], -40)

    def test_molecular_distribution_is_normalized(self):
        total = sum(reference("binomial_isotopologue", sites=8, probability=0.3, labels=k)["value"]
                    for k in range(9))
        self.assertAlmostEqual(total, 1, places=14)
        certain = reference("binomial_isotopologue", sites=8, probability=1, labels=8)
        self.assertEqual(certain["value"], 1)

    def test_acid_charge_balances_and_dilution_limit(self):
        answer = reference("dilute_acid_water", acid_m=1e-9, kw=1e-14)["value"]
        hydrogen = 10 ** (-answer)
        self.assertAlmostEqual(hydrogen - 1e-14 / hydrogen, 1e-9, places=18)
        self.assertLess(answer, 7)
        self.assertGreater(answer, 6.99)
        co2 = reference("open_co2_reservoir", henry_m_atm=0.034, pressure_atm=0.0004,
                        ka=4.3e-7, kw=1e-14)["value"]
        hydrogen = 10 ** (-co2)
        self.assertAlmostEqual(hydrogen, (4.3e-7 * 0.034 * 0.0004 + 1e-14) / hydrogen,
                               places=18)

    def test_deactivation_against_numerical_quadrature(self):
        result = reference("deactivating_enzyme", enzyme_um=2, kcat=3,
                           half_life_min=1, duration_s=120)["value"]
        intervals = 10000
        step = 120 / intervals
        integral = sum(6 * 2 ** (-((i + 0.5) * step) / 60)
                       for i in range(intervals)) * step
        self.assertTrue(math.isclose(result, integral, rel_tol=1e-8))

    def test_invalid_judgments_depend_on_actual_parameters(self):
        self.assertEqual(reference("negative_enzyme", enzyme_um=-1, kcat=10)["reason"],
                         "nonpositive_parameter")
        with self.assertRaises(ValueError):
            reference("negative_enzyme", enzyme_um=1, kcat=10)
        with self.assertRaises(ValueError):
            reference("excessive_labeling", fraction=0.5, sites=10)

    def test_valid_and_invalid_classes_do_not_reward_constant_policy(self):
        train, challenge = generate_science()
        response = '{"status":"invalid","reason":"nonpositive_parameter"}'
        numeric_rows = [row for row in train + challenge if row["answer_kind"] == "numeric"]
        self.assertTrue(numeric_rows)
        self.assertTrue(all(verify_answer(row, response)["reward"] == 0 for row in numeric_rows))


if __name__ == "__main__":
    unittest.main()
