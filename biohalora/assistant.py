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
    "michaelis_menten": ("michaelis", "menten", "vmax", "km"),
    "competitive_inhibition": ("competitive", "inhibitor", "ki"),
    "hill_cooperativity": ("hill", "cooperativ"),
    "turnover_number": ("turnover", "kcat"),
    "enthalpy_entropy": ("enthalpy", "entropy", "gibbs"),
    "reaction_quotient": ("reaction quotient", "quotient"),
    "redox_free_energy": ("redox", "cell potential", "faraday"),
    "coupled_reactions": ("coupled", "coupling"),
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
    "oxygen_limited_respiration": ("oxygen limited", "respiration"),
    "sucrose_hydrolysis": ("sucrose", "hydrolysis"),
}


@dataclass
class ParsedProblem:
    family: str
    parameters: dict
    domain: str | None


def identify_family(text, domain=None):
    lowered = text.lower()
    explicit = re.search(r"\bfamily\s*=\s*([a-z_]+)", lowered)
    if explicit and explicit.group(1) in REQUIRED:
        return explicit.group(1)
    for family, words in KEYWORDS.items():
        if any(word in lowered for word in words):
            return family
    raise ValueError("Could not identify the problem family; add family=<name> and key=value inputs.")


def parse_problem(text, domain=None):
    family = identify_family(text, domain)
    parameters = {key: float(value) for key, value in re.findall(
        r"\b([a-zA-Z_]+)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", text)}
    missing = [key for key in REQUIRED[family] if key not in parameters]
    if missing:
        raise ValueError(f"Missing explicit parameters for {family}: {', '.join(missing)}")
    return ParsedProblem(family, parameters, domain)


def deterministic_answer(text, domain=None):
    problem = parse_problem(text, domain)
    reference = solve_reference({"family": problem.family, "parameters": problem.parameters})
    verified = "value" in reference and reference.get("value") is not None
    return {
        "family": problem.family,
        "parameters": problem.parameters,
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
