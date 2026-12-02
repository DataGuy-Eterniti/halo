"""Deterministic BioHaloRa scientific exercises and frozen evaluation exports."""

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

DEFAULT_SEED = 20261202
DOMAINS = ("enzyme_kinetics", "thermodynamics", "molecular_formula", "acid_base", "metabolic_stoichiometry")
SOURCES = {
    "enzyme_kinetics": "https://interactivetextbooks.tudelft.nl/biochemistry/content/Chapter_4_Enzyme_regulation.html",
    "thermodynamics": "https://openstax.org/books/chemistry-2e/pages/16-4-free-energy",
    "molecular_formula": "https://openstax.org/books/chemistry-2e/pages/3-1-formula-mass-and-the-mole-concept",
    "acid_base": "https://openstax.org/books/chemistry-2e/pages/14-6-buffers",
    "metabolic_stoichiometry": "https://openstax.org/books/biology-2e/pages/7-5-metabolism-without-oxygen",
}
FAMILIES = {
    "train": (("michaelis_menten", "turnover_number"), ("enthalpy_entropy", "reaction_quotient"), ("molar_mass", "carbon_mass_fraction"), ("buffer_ph", "strong_acid_ph"), ("alcohol_fermentation", "lactate_fermentation")),
    "eval": (("competitive_inhibition", "hill_cooperativity"), ("redox_free_energy", "coupled_reactions"), ("degree_unsaturation", "isotope_mass_shift"), ("weak_acid_equilibrium", "buffer_neutralization"), ("oxygen_limited_respiration", "sucrose_hydrolysis")),
}
FAMILY_SOURCES = {
    "redox_free_energy": "https://openstax.org/books/chemistry-2e/pages/17-4-potential-free-energy-and-equilibrium",
    "degree_unsaturation": "https://chem.libretexts.org/Bookshelves/Organic_Chemistry/Organic_Chemistry_%28OpenStax%29/07%3A_Alkenes-_Structure_and_Reactivity/7.02%3A_Calculating_Degree_of_Unsaturation",
    "isotope_mass_shift": "https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=C",
    "weak_acid_equilibrium": "https://openstax.org/books/chemistry-2e/pages/14-3-relative-strengths-of-acids-and-bases",
    "oxygen_limited_respiration": "https://openstax.org/books/biology-2e/pages/7-1-energy-in-living-systems",
    "sucrose_hydrolysis": "https://openstax.org/books/biology-2e/pages/3-2-carbohydrates",
}
REACTIONS = {
    "alcohol_fermentation": {"reactants": {"C6H12O6": 1}, "products": {"C2H6O": 2, "CO2": 2}},
    "lactate_fermentation": {"reactants": {"C6H12O6": 1}, "products": {"C3H6O3": 2}},
    "oxygen_limited_respiration": {"reactants": {"C6H12O6": 1, "O2": 6}, "products": {"CO2": 6, "H2O": 6}},
    "sucrose_hydrolysis": {"reactants": {"C12H22O11": 1, "H2O": 1}, "products": {"C6H12O6": 2}},
}


def _exercise(family, rng):
    """Compute gold from explicit equations without importing the answer verifier."""
    a, b, c = (rng.randint(11, 97) for _ in range(3))
    assumptions = ["Synthetic parameters, not empirical measurements of a named biological system."]
    if family == "michaelis_menten":
        prompt = f"An enzyme follows Michaelis-Menten kinetics: Vmax={a} uM/s, Km={b} uM, substrate={c} uM. Find initial velocity in uM/s."
        value, unit, params = a*c/(b+c), "uM/s", {"vmax": a, "km": b, "substrate": c}
        equation = "v = Vmax*S/(Km+S)."
        assumptions += ["Initial-rate steady state; no inhibition or substrate depletion."]
    elif family == "turnover_number":
        prompt = f"At saturating substrate Vmax={a} uM/s and active-site concentration={b/10} uM. Find kcat in 1/s."
        value, unit, params = a/(b/10), "1/s", {"vmax": a, "enzyme": b/10}
        equation = "kcat = Vmax/[active sites]."
        assumptions += ["All counted active sites are active; substrate is saturating."]
    elif family == "competitive_inhibition":
        prompt = f"A purely competitive inhibitor acts on a Michaelis-Menten enzyme: Vmax={a} uM/s, Km={b} uM, S={c} uM, inhibitor={a/2} uM, Ki=25 uM. Find initial velocity in uM/s."
        value, unit, params = a*c/(b*(1+a/50)+c), "uM/s", {"vmax": a, "km": b, "substrate": c, "inhibitor": a/2, "ki": 25}
        equation = "v = Vmax*S/(Km*(1+I/Ki)+S)."
        assumptions += ["Pure competitive reversible inhibition; initial-rate conditions."]
    elif family == "hill_cooperativity":
        n = 2+a % 3
        prompt = f"An enzyme has a phenomenological Hill response with coefficient {n}, half-saturation concentration {b} uM and substrate {c} uM. Find fractional velocity v/Vmax (unit 1)."
        value, unit, params = c**n/(b**n+c**n), "1", {"hill_n": n, "half_saturation": b, "substrate": c}
        equation = "v/Vmax = S^n/(Khalf^n+S^n)."
        assumptions += ["Phenomenological Hill response, not a mechanistic binding model."]
    elif family == "enthalpy_entropy":
        prompt = f"At {273+a} K a reaction has deltaH={-b} kJ/mol and deltaS={-c} J/(mol K). Find deltaG in kJ/mol."
        value, unit, params = -b+(273+a)*c/1000, "kJ/mol", {"temperature": 273+a, "enthalpy": -b, "entropy": -c}
        equation = "deltaG = deltaH - T*deltaS, converting J to kJ."
        assumptions += ["Constant temperature and pressure; enthalpy and entropy refer to the given temperature."]
    elif family == "reaction_quotient":
        prompt = f"At {273+a} K, standard deltaG={-b/10} kJ/mol and dimensionless activity quotient Q={c/10}. Use R=8.31446261815324 J/(mol K). Find deltaG in kJ/mol."
        value, unit, params = -b/10+8.31446261815324*(273+a)*math.log(c/10)/1000, "kJ/mol", {"temperature": 273+a, "standard": -b/10, "quotient": c/10}
        equation = "deltaG = standard deltaG + R*T*ln(Q)."
        assumptions += ["Q uses dimensionless activities relative to standard states."]
    elif family == "redox_free_energy":
        n = 2+a % 3
        prompt = f"A biochemical redox transfer moves {n} electrons per reaction with cell potential {b/1000} V. Use F=96485.33212 C/mol. Find reaction deltaG in kJ/mol."
        value, unit, params = -n*96485.33212*b/1e6, "kJ/mol", {"electrons": n, "potential": b/1000}
        equation = "deltaG = -n*F*E; convert J/mol to kJ/mol."
        assumptions += ["Potential and free energy refer to the same reaction and conditions."]
    elif family == "coupled_reactions":
        n = 1+c % 4
        prompt = f"A synthetic biochemical conversion costs {a/2} kJ/mol and couples to {n} copies of a reaction releasing {b/4} kJ/mol per copy. Find net deltaG per mole of conversion in kJ/mol."
        value, unit, params = a/2-n*b/4, "kJ/mol", {"cost": a/2, "release": -b/4, "count": n}
        equation = "Net deltaG = conversion cost + count*coupling deltaG."
        assumptions += ["Same conditions; free energies add; release has negative deltaG."]
    elif family in {"molar_mass", "carbon_mass_fraction"}:
        carbon, hydrogen, oxygen = a % 19+2, b % 37+2, c % 13+1
        mass = carbon*12.011+hydrogen*1.008+oxygen*15.999
        prompt = f"For formal formula C{carbon}H{hydrogen}O{oxygen}, use C=12.011, H=1.008, O=15.999 g/mol. "
        params = {"carbon": carbon, "hydrogen": hydrogen, "oxygen": oxygen}
        assumptions += ["Formal elemental composition; no claim of molecular existence or stability.", "Fixed conventional atomic masses as stated in the prompt."]
        if family == "molar_mass":
            prompt += "Find molar mass in g/mol."
            value, unit, equation = mass, "g/mol", "M = 12.011*C + 1.008*H + 15.999*O."
        else:
            prompt += "Find carbon mass fraction (unit 1)."
            value, unit, equation = carbon*12.011/mass, "1", "Carbon mass fraction = 12.011*C/M."
    elif family == "degree_unsaturation":
        carbon, nitrogen, dbe = a % 18+4, b % 3, c % 4+1
        hydrogen = 2*carbon+2+nitrogen-2*dbe
        nitrogen_term = f"N{nitrogen}" if nitrogen else ""
        prompt = f"For neutral closed-shell formula C{carbon}H{hydrogen}{nitrogen_term}O2 with conventional valences and no halogens, find degree of unsaturation (unit 1)."
        value, unit, params = dbe, "1", {"carbon": carbon, "hydrogen": hydrogen, "nitrogen": nitrogen}
        equation = "DBE = (2*C + 2 + N - H)/2."
        assumptions += ["Neutral closed-shell CHNO formula; oxygen does not affect DBE."]
    elif family == "isotope_mass_shift":
        sites = a % 19+2
        prompt = f"A tracer molecule has {sites} carbon sites; each replaces carbon-12 with carbon-13 with probability {b/100}. The mass increment per replacement is 1.00335483507 g/mol. Find expected molar-mass increase in g/mol."
        value, unit, params = sites*b/100*1.00335483507, "g/mol", {"sites": sites, "fraction": b/100, "increment": 1.00335483507}
        equation = "Expected increment = sites*label probability*mass increment."
        assumptions += ["Only specified carbon labeling contributes; ensemble expectation, not a single isotopologue."]
    elif family == "buffer_ph":
        prompt = f"An ideal monoprotic buffer has pKa={3+a/20}, HA={b} mM and A-={c} mM. Neglect activity corrections. Find pH (unit pH)."
        value, unit, params = 3+a/20+math.log10(c/b), "pH", {"pka": 3+a/20, "acid": b, "base": c}
        equation = "pH = pKa + log10([A-]/[HA])."
        assumptions += ["Ideal activities; Henderson-Hasselbalch buffer regime."]
    elif family == "strong_acid_ph":
        concentration = (100*a+b)/1e7
        prompt = f"A fully dissociated monoprotic strong acid has concentration {concentration:.12g} M. Neglect water autoionization and activity corrections. Find pH (unit pH)."
        value, unit, params = -math.log10(concentration), "pH", {"concentration": concentration}
        equation = "pH = -log10(acid concentration in M)."
        assumptions += ["Complete dissociation; H+ far above 1e-7 M; ideal activities."]
    elif family == "weak_acid_equilibrium":
        ka, concentration = a*1e-7, b/1000
        hydrogen = 2*ka*concentration/(ka+math.sqrt(ka*ka+4*ka*concentration))
        prompt = f"An initially un-ionized monoprotic acid has analytical concentration {concentration} M and Ka={ka:.12g}. Neglect water autoionization and activity corrections, but do not assume small dissociation. Find equilibrium pH (unit pH)."
        value, unit, params = -math.log10(hydrogen), "pH", {"ka": ka, "concentration": concentration}
        equation = "Solve H^2+Ka*H-Ka*C=0 for its positive root; pH=-log10(H)."
        assumptions += ["Monoprotic acid only; quadratic mass balance; water autoionization negligible."]
    elif family == "buffer_neutralization":
        prompt = f"An ideal monoprotic buffer initially contains {b} mmol HA and {c} mmol A-, with pKa={4+a/50}. Add {b/4} mmol strong base OH-. Neutralization is complete; volume cancels in the ratio. Find final pH (unit pH)."
        value, unit, params = 4+a/50+math.log10((c+b/4)/(b-b/4)), "pH", {"pka": 4+a/50, "acid": b, "base": c, "added": b/4}
        equation = "pH = pKa + log10((base+OH)/(acid-OH))."
        assumptions += ["OH-+HA -> A-+H2O; OH- less than HA; ideal buffer regime."]
    elif family in {"alcohol_fermentation", "lactate_fermentation"}:
        amount = a+b/100
        if family == "alcohol_fermentation":
            prompt = f"For ideal complete alcoholic fermentation C6H12O6 -> 2 C2H6O + 2 CO2, starting with {amount} mmol glucose, find ethanol produced in mmol."
        else:
            prompt = f"Use neutral-acid bookkeeping C6H12O6 -> 2 C3H6O3 for complete lactic fermentation. Starting with {amount} mmol glucose, find lactic acid equivalents in mmol."
        value, unit, params = 2*amount, "mmol", {"glucose": amount}
        equation = "One mole glucose produces two moles of the requested product."
        assumptions += ["Complete conversion; no biomass or side products; neutral formula atom balance, not physiological protonation."]
    elif family == "oxygen_limited_respiration":
        glucose, oxygen = a+b/100, c+b/100
        prompt = f"For C6H12O6 + 6 O2 -> 6 CO2 + 6 H2O, available glucose is {glucose} mmol and O2 is {oxygen} mmol. With no other pathways, find maximum CO2 production in mmol."
        value, unit, params = 6*min(glucose, oxygen/6), "mmol", {"glucose": glucose, "oxygen": oxygen}
        equation = "CO2 = 6*min(glucose, oxygen/6)."
        assumptions += ["Limiting-reactant maximum; complete oxidation only; no biomass or alternative acceptors."]
    elif family == "sucrose_hydrolysis":
        amount, fraction = a+b/100, c/100
        prompt = f"Sucrose hydrolysis: C12H22O11 + H2O -> C6H12O6 (glucose) + C6H12O6 (fructose). Starting with {amount} mmol sucrose and excess water, fraction {fraction} is hydrolyzed. Find glucose produced in mmol, excluding fructose."
        value, unit, params = amount*fraction, "mmol", {"sucrose": amount, "fraction": fraction}
        equation = "Glucose = sucrose amount*fraction hydrolyzed."
        assumptions += ["Specified fractional conversion; excess water; no subsequent sugar metabolism."]
    else:
        raise ValueError(f"Unknown BioHaloRa family: {family}")
    return prompt, float(format(value, ".12g")), unit, params, assumptions, equation


def generate_dataset(seed=DEFAULT_SEED):
    """Build family-held-out splits, independently seeded for every family."""
    datasets = []
    for split, count in (("train", 20), ("eval", 10)):
        rows = []
        for domain_index, domain in enumerate(DOMAINS):
            for family in FAMILIES[split][domain_index]:
                rng = random.Random(f"BioHaloRa-v1:{seed}:{split}:{family}")
                seen = set()
                while len(seen) < count:
                    question, value, unit, inputs, assumptions, solution = _exercise(family, rng)
                    if question in seen:
                        continue
                    seen.add(question)
                    prompt = question + ' Return only one JSON object with exactly keys "value" (finite number) and "unit" (string). No prose or code fences. Retain at least 8 significant digits.'
                    row = {"id": f"biohalora-{split}-{family}-{len(seen):03d}", "domain": domain, "family": family, "template_id": f"{family}-v1", "split": split, "prompt": prompt, "expected": {"value": value, "unit": unit}, "rtol": 1e-6, "atol": 1e-8, "parameters": inputs, "assumptions": assumptions, "provenance": [FAMILY_SOURCES.get(family, SOURCES[domain])], "solution": solution}
                    if family in REACTIONS:
                        row["conservation"] = {side: dict(species) for side, species in REACTIONS[family].items()}
                    rows.append(row)
        datasets.append(rows)
    return tuple(datasets)


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))+"\n").encode("utf-8")


def dataset_files(seed=DEFAULT_SEED):
    """Return reproducible UTF-8 artifacts and their frozen hash manifest."""
    train, evaluation = generate_dataset(seed)
    sft = [{"messages": [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": json.dumps(row["expected"], sort_keys=True, allow_nan=False)}]} for row in train]
    prompts = [{"id": row["id"], "prompt": row["prompt"]} for row in evaluation]
    files = {name: b"".join(_json_bytes(row) for row in rows) for name, rows in (("train.jsonl", train), ("eval.jsonl", evaluation), ("train_sft.jsonl", sft), ("eval_prompts.jsonl", prompts))}
    files["manifest.json"] = _json_bytes({"project": "BioHaloRa", "version": 1, "seed": seed, "train_count": len(train), "eval_count": len(evaluation), "split_policy": "Disjoint problem families and templates; shared scientific laws intentional.", "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}, "families": FAMILIES})
    return files


def write_dataset(output_dir, seed=DEFAULT_SEED, check=False):
    """Write or verify artifacts; refuse overwriting any existing differing file."""
    output_dir = Path(output_dir)
    files = dataset_files(seed)
    for name, content in files.items():
        path = output_dir/name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"BioHaloRa frozen artifact differs: {path}; use a new version directory.")
        if check and not path.is_file():
            raise ValueError(f"BioHaloRa artifact missing: {path}")
    if not check:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            if not (output_dir/name).exists():
                (output_dir/name).write_bytes(content)
    return {"project": "BioHaloRa", "train": 200, "eval": 100, "checked": check}


def main():
    parser = argparse.ArgumentParser(description="Generate or verify BioHaloRa development data.")
    parser.add_argument("--output-dir", type=Path, default=Path("biohalora/data"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(write_dataset(args.output_dir, args.seed, args.check), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
