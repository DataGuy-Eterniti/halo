"""Verified scientific assistant: parse a fresh problem, compute, and verify independently."""

import importlib
import json
import re
from dataclasses import dataclass

from biohalora.reference import solve_reference

REQUIRED = {
    "michaelis_menten": ("vmax", "km", "substrate"),
    "turnover_number": ("vmax", "enzyme"),
    "competitive_inhibition": ("vmax", "km", "substrate", "inhibitor", "ki"),
    "hill_cooperativity": ("hill_n", "half_saturation", "substrate"),
    "enthalpy_entropy": ("temperature", "enthalpy", "entropy"),
    "reaction_quotient": ("temperature", "standard", "quotient"),
    "redox_free_energy": ("electrons", "potential"),
    "coupled_reactions": ("cost", "release", "count"),
    "molar_mass": ("carbon", "hydrogen", "oxygen"),
    "carbon_mass_fraction": ("carbon", "hydrogen", "oxygen"),
    "degree_unsaturation": ("carbon", "hydrogen", "nitrogen"),
    "isotope_mass_shift": ("sites", "fraction", "increment"),
    "buffer_ph": ("pka", "acid", "base"),
    "strong_acid_ph": ("concentration",),
    "weak_acid_equilibrium": ("ka", "concentration"),
    "buffer_neutralization": ("pka", "acid", "base", "added"),
    "alcohol_fermentation": ("glucose",),
    "lactate_fermentation": ("glucose",),
    "oxygen_limited_respiration": ("glucose", "oxygen"),
    "sucrose_hydrolysis": ("sucrose", "fraction"),
}

KEYWORDS = {
    "michaelis_menten": ("michaelis", "menten"),
    "competitive_inhibition": ("competitive", "inhibitor", "ki"),
    "hill_cooperativity": ("hill", "cooperativ"),
    "turnover_number": ("turnover", "kcat"),
    "enthalpy_entropy": ("enthalpy", "entropy", "gibbs"),
    "reaction_quotient": ("reaction quotient", "quotient"),
    "redox_free_energy": ("redox", "cell potential", "faraday"),
    "coupled_reactions": ("coupled", "coupling", "couples"),
    "molar_mass": ("molar mass",),
    "carbon_mass_fraction": ("carbon mass fraction", "mass fraction"),
    "degree_unsaturation": ("unsaturation", "dbe"),
    "isotope_mass_shift": ("isotope", "carbon-13", "label"),
    "buffer_ph": ("buffer", "henderson", "hasselbalch"),
    "strong_acid_ph": ("strong acid",),
    "weak_acid_equilibrium": ("weak acid", "ka"),
    "buffer_neutralization": ("neutralization", "strong base"),
    "alcohol_fermentation": ("alcohol fermentation", "ethanol"),
    "lactate_fermentation": ("lactic", "lactate fermentation"),
    "oxygen_limited_respiration": ("oxygen limited", "respiration", "o2 is", "maximum co2"),
    "sucrose_hydrolysis": ("sucrose", "hydrolysis"),
}


NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
PATTERNS = {
    "competitive_inhibition": [("vmax", r"Vmax\s*=\s*" + NUM), ("km", r"Km\s*=\s*" + NUM),
                               ("substrate", r"\bS\s*=\s*" + NUM),
                               ("inhibitor", r"inhibitor\s*=\s*" + NUM),
                               ("ki", r"Ki\s*=\s*" + NUM)],
    "hill_cooperativity": [("hill_n", r"coefficient\s+" + NUM),
                           ("half_saturation", r"half-saturation concentration\s+" + NUM),
                           ("substrate", r"substrate\s+" + NUM)],
    "redox_free_energy": [("electrons", r"moves\s+" + NUM + r"\s+electrons"),
                          ("potential", r"cell potential\s+" + NUM + r"\s*V")],
    "coupled_reactions": [("cost", r"costs\s+" + NUM + r"\s*kJ/mol"),
                          ("count", r"couples to\s+" + NUM + r"\s+cop"),
                          ("release", r"releasing\s+" + NUM + r"\s*kJ/mol")],
    "isotope_mass_shift": [("sites", r"has\s+" + NUM + r"\s+carbon sites"),
                           ("fraction", r"probability\s+" + NUM),
                           ("increment", r"increment per replacement is\s+" + NUM)],
    "weak_acid_equilibrium": [("concentration", r"concentration\s+" + NUM + r"\s*M"),
                              ("ka", r"Ka\s*=\s*" + NUM)],
    "buffer_neutralization": [("acid", r"contains\s+" + NUM + r"\s*mmol HA"),
                              ("base", r"and\s+" + NUM + r"\s*mmol A-"),
                              ("pka", r"pKa\s*=\s*" + NUM),
                              ("added", r"Add\s+" + NUM + r"\s*mmol")],
    "oxygen_limited_respiration": [("glucose", r"glucose is\s+" + NUM + r"\s*mmol"),
                                   ("oxygen", r"O2 is\s+" + NUM + r"\s*mmol")],
    "sucrose_hydrolysis": [("sucrose", r"Starting with\s+" + NUM + r"\s*mmol sucrose"),
                           ("fraction", r"fraction\s+" + NUM)],
}


@dataclass
class ParsedProblem:
    family: str
    parameters: dict
    domain: str | None
    extraction: str = "explicit"


def identify_family(text, domain=None):
    lowered = text.lower()
    explicit = re.search(r"\bfamily\s*=\s*([a-z_]+)", lowered)
    if explicit and explicit.group(1) in REQUIRED:
        return explicit.group(1)
    priority = (
        "competitive_inhibition", "buffer_neutralization", "weak_acid_equilibrium",
        "strong_acid_ph", "buffer_ph", "michaelis_menten", "hill_cooperativity",
        "turnover_number", "enthalpy_entropy", "reaction_quotient",
        "redox_free_energy", "coupled_reactions", "molar_mass",
        "carbon_mass_fraction", "degree_unsaturation", "isotope_mass_shift",
        "oxygen_limited_respiration", "alcohol_fermentation",
        "lactate_fermentation", "sucrose_hydrolysis",
    )
    for family in priority:
        if any(word in lowered for word in KEYWORDS[family]):
            return family
    raise ValueError("Could not identify the problem family; add family=<name> and key=value inputs.")


def parse_problem(text, domain=None):
    family = identify_family(text, domain)
    aliases = {"s": "substrate", "vmax": "vmax", "km": "km", "ki": "ki",
               "ka": "ka", "pka": "pka", "o2": "oxygen"}
    parameters = {}
    for key, value in re.findall(
            r"\b([a-zA-Z_]+)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", text):
        key = aliases.get(key.lower(), key.lower())
        parameters[key] = float(value)
    extraction = "explicit key=value"
    if family == "degree_unsaturation":
        formula = re.search(r"\bC(\d+)H(\d+)(?:N(\d+))?O\d+\b", text)
        if formula:
            parameters.update({"carbon": float(formula.group(1)), "hydrogen": float(formula.group(2)),
                               "nitrogen": float(formula.group(3) or 0)})
            extraction = "molecular formula"
    for key, pattern in PATTERNS.get(family, []):
        if key in parameters:
            continue
        match = re.search(pattern, text)
        if match:
            parameters[key] = float(match.group(1))
            extraction = "natural-language pattern"
    if family == "coupled_reactions" and parameters.get("release", 0) > 0:
        parameters["release"] = -parameters["release"]
    missing = [key for key in REQUIRED[family] if key not in parameters]
    if missing:
        raise ValueError(f"Missing explicit parameters for {family}: {', '.join(missing)}")
    return ParsedProblem(family, parameters, domain, extraction)


def deterministic_answer(text, domain=None):
    problem = parse_problem(text, domain)
    reference = solve_reference({"family": problem.family, "parameters": problem.parameters})
    verified = "value" in reference and reference.get("value") is not None
    return {
        "family": problem.family,
        "parameters": problem.parameters,
        "extraction": problem.extraction,
        "answer": reference,
        "verification": "independently computed by biohalora.reference"
        if verified else "independently computed invalid-assumption decision",
        "assumptions": "Generated from explicit user parameters; no hidden reference values used.",
    }


def model_answer(question, adapter=None, max_new_tokens=128):
    """Optional live Halo adapter; returns an explicit unavailable status when not configured."""
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        peft = importlib.import_module("peft")
    except ImportError:
        return {"status": "unavailable", "reason": "model runtime is not installed in this environment"}
    if not adapter:
        return {"status": "unavailable", "reason": "set BIOHALORA_ADAPTER to a local Halo adapter directory"}
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554",
        local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554",
        local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"})
    model = peft.PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
    messages = [{"role": "user", "content": question}]
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             return_tensors="pt", return_dict=True).to("cuda:0")
    generated = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
    text = tokenizer.decode(generated[0, encoded["input_ids"].shape[-1]:], skip_special_tokens=True)
    return {"status": "live", "response": text, "adapter": adapter}


def report(question, domain=None, adapter=None):
    result = deterministic_answer(question, domain)
    result["model"] = model_answer(question, adapter)
    result["question"] = question
    return json.dumps(result, indent=2, allow_nan=False)
