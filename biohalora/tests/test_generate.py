"""Independent scientific and reproducibility checks for BioHaloRa generators."""

import hashlib
import json
import math
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from biohalora.generate import DOMAINS, dataset_files, generate_dataset, write_dataset
from biohalora.verify import check_conservation


class GenerationTests(unittest.TestCase):
    def test_numeric_substitution_cannot_cross_splits(self):
        train, evaluation = generate_dataset()
        def template(row):
            return re.sub(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", "#", row["prompt"])
        self.assertFalse({template(row) for row in train} & {template(row) for row in evaluation})

    def test_all_metabolic_references_conserve_elements(self):
        for row in sum(generate_dataset(), []):
            if row["domain"] == "metabolic_stoichiometry":
                with self.subTest(id=row["id"]):
                    reaction = row["conservation"]
                    self.assertTrue(check_conservation(reaction["reactants"], reaction["products"]))

    def test_delivered_files_match_reproducible_bytes(self):
        directory = Path(__file__).resolve().parents[1] / "data"
        for name, content in dataset_files().items():
            with self.subTest(file=name):
                self.assertEqual((directory / name).read_bytes(), content)

    def test_counts_and_family_separation(self):
        train, evaluation = generate_dataset()
        self.assertEqual(len(train), 200)
        self.assertEqual(len(evaluation), 100)
        self.assertEqual(Counter(row["domain"] for row in train), dict.fromkeys(DOMAINS, 40))
        self.assertEqual(Counter(row["domain"] for row in evaluation), dict.fromkeys(DOMAINS, 20))
        for field in ("id", "family", "template_id", "prompt"):
            self.assertFalse({r[field] for r in train} & {r[field] for r in evaluation})
        for rows in (train, evaluation):
            self.assertEqual(len({r["prompt"] for r in rows}), len(rows))
            self.assertTrue(all(r["assumptions"] and r["provenance"] for r in rows))

    def test_seed_reproducibility(self):
        self.assertEqual(dataset_files(42), dataset_files(42))
        self.assertNotEqual(dataset_files(42)["train.jsonl"], dataset_files(43)["train.jsonl"])
        self.assertNotEqual(dataset_files(42)["eval.jsonl"], dataset_files(43)["eval.jsonl"])

    def test_exports_do_not_leak_answers(self):
        files = dataset_files()
        prompts = [json.loads(line) for line in files["eval_prompts.jsonl"].splitlines()]
        self.assertTrue(all(set(row) == {"id", "prompt"} for row in prompts))
        sft = [json.loads(line) for line in files["train_sft.jsonl"].splitlines()]
        self.assertTrue(all(set(row) == {"messages"} for row in sft))
        self.assertEqual(len(sft), 200)
        for row in sft:
            self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant"])
            self.assertEqual(set(json.loads(row["messages"][1]["content"])), {"value", "unit"})

    def test_frozen_hashes_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            write_dataset(directory)
            write_dataset(directory, check=True)
            manifest = json.loads((Path(directory)/"manifest.json").read_text())
            for name, digest in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256((Path(directory)/name).read_bytes()).hexdigest(), digest)
            original = (Path(directory)/"eval.jsonl").read_bytes()
            with self.assertRaises(ValueError):
                write_dataset(directory, seed=123)
            self.assertEqual((Path(directory)/"eval.jsonl").read_bytes(), original)
            (Path(directory)/"eval.jsonl").write_bytes(original+b"\n")
            with self.assertRaises(ValueError):
                write_dataset(directory, check=True)

    def test_missing_check_never_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)/"absent"
            with self.assertRaises(ValueError):
                write_dataset(target, check=True)
            self.assertFalse(target.exists())

    def test_every_scientific_equation(self):
        """Check gold by mass/action balances and independent algebraic identities."""
        for row in sum(generate_dataset(), []):
            p, value, family = row["parameters"], row["expected"]["value"], row["family"]
            with self.subTest(family=family, id=row["id"]):
                self.assertTrue(math.isfinite(value))
                if family == "michaelis_menten":
                    self.assertAlmostEqual(value*(p["km"]+p["substrate"]), p["vmax"]*p["substrate"], places=6)
                elif family == "turnover_number":
                    self.assertAlmostEqual(value*p["enzyme"], p["vmax"], places=7)
                elif family == "competitive_inhibition":
                    apparent_km = p["substrate"]*(p["vmax"]/value-1)
                    self.assertAlmostEqual(apparent_km, p["km"]*(1+p["inhibitor"]/p["ki"]), places=7)
                elif family == "hill_cooperativity":
                    self.assertAlmostEqual(value/(1-value), (p["substrate"]/p["half_saturation"])**p["hill_n"], places=6)
                elif family == "enthalpy_entropy":
                    self.assertAlmostEqual((p["enthalpy"]-value)*1000/p["temperature"], p["entropy"], places=7)
                elif family == "reaction_quotient":
                    self.assertAlmostEqual(math.exp((value-p["standard"])*1000/(8.31446261815324*p["temperature"])), p["quotient"], places=7)
                elif family == "redox_free_energy":
                    self.assertAlmostEqual(-value*1000/(p["electrons"]*96485.33212), p["potential"], places=10)
                elif family == "coupled_reactions":
                    self.assertAlmostEqual(value-p["cost"], p["count"]*p["release"], places=8)
                elif family in {"molar_mass", "carbon_mass_fraction"}:
                    mass = sum(p[element]*weight for element, weight in (("carbon", 12.011), ("hydrogen", 1.008), ("oxygen", 15.999)))
                    expected = mass if family == "molar_mass" else p["carbon"]*12.011/mass
                    self.assertAlmostEqual(value, expected, places=8)
                elif family == "degree_unsaturation":
                    self.assertEqual(2*(p["carbon"]+1-value)+p["nitrogen"], p["hydrogen"])
                elif family == "isotope_mass_shift":
                    self.assertAlmostEqual(value/p["increment"], p["sites"]*p["fraction"], places=8)
                elif family == "buffer_ph":
                    self.assertAlmostEqual(10**(value-p["pka"]), p["base"]/p["acid"], places=8)
                elif family == "strong_acid_ph":
                    self.assertAlmostEqual(10**(-value), p["concentration"], places=12)
                elif family == "weak_acid_equilibrium":
                    hydrogen = 10**(-value)
                    self.assertAlmostEqual(hydrogen**2/(p["concentration"]-hydrogen)/p["ka"], 1, places=8)
                    self.assertGreater(hydrogen, 1e-6)
                elif family == "buffer_neutralization":
                    self.assertAlmostEqual(10**(value-p["pka"]), (p["base"]+p["added"])/(p["acid"]-p["added"]), places=8)
                elif family in {"alcohol_fermentation", "lactate_fermentation"}:
                    self.assertAlmostEqual(value/2, p["glucose"], places=8)
                elif family == "oxygen_limited_respiration":
                    self.assertLessEqual(value, p["oxygen"]+1e-8)
                    self.assertLessEqual(value, 6*p["glucose"]+1e-8)
                    self.assertAlmostEqual(value, min(p["oxygen"], 6*p["glucose"]), places=8)
                elif family == "sucrose_hydrolysis":
                    self.assertAlmostEqual(value/p["sucrose"], p["fraction"], places=8)
                else:
                    self.fail(f"Untested BioHaloRa family: {family}")


if __name__ == "__main__":
    unittest.main()
