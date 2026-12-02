"""BioHaloRa numerical answers, units, and elemental conservation."""

import json
import math

from biohalora.chemistry import check_reaction
from biohalora.chemistry import parse_formula as parse_formula

UNITS = {
    "1": ("dimensionless", 1.0), "pH": ("pH", 1.0),
    "mol": ("amount", 1.0), "mmol": ("amount", 1e-3), "umol": ("amount", 1e-6),
    "M": ("concentration", 1.0), "mM": ("concentration", 1e-3),
    "uM": ("concentration", 1e-6), "mol/L": ("concentration", 1.0),
    "mmol/L": ("concentration", 1e-3), "umol/L": ("concentration", 1e-6),
    "M/s": ("concentration_rate", 1.0), "mM/s": ("concentration_rate", 1e-3),
    "uM/s": ("concentration_rate", 1e-6), "1/s": ("frequency", 1.0),
    "s^-1": ("frequency", 1.0), "J/mol": ("molar_energy", 1.0),
    "kJ/mol": ("molar_energy", 1000.0), "g/mol": ("molar_mass", 1.0),
    "g": ("mass", 1.0), "mg": ("mass", 1e-3),
}
INVALID_REASONS = frozenset({
    "nonpositive_parameter", "impossible_fraction", "inconsistent_conditions",
    "conservation_violation", "insufficient_information",
})


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json_object(text):
    """Decode exactly one JSON object, rejecting duplicate keys and NaN constants."""
    value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _element_totals(side):
    if not isinstance(side, dict) or not side:
        raise ValueError("A reaction side must contain species")
    totals = {}
    for formula, coefficient in side.items():
        if not _finite_number(coefficient) or coefficient <= 0:
            raise ValueError("Stoichiometric coefficients must be finite and positive")
        for element, count in parse_formula(formula).items():
            try:
                total = totals.get(element, 0.0) + coefficient * count
            except OverflowError as exc:
                raise ValueError("Elemental total overflow") from exc
            if not _finite_number(total):
                raise ValueError("Elemental total overflow")
            totals[element] = total
    return totals


def check_conservation(reactants, products):
    """Check elemental balance; charge and biochemical transformed-state balance are excluded."""
    left, right = _element_totals(reactants), _element_totals(products)
    return all(math.isclose(left.get(atom, 0.0), right.get(atom, 0.0), rel_tol=1e-12, abs_tol=0.0)
               for atom in left.keys() | right.keys())


def _validate_reference(example):
    expected = example["expected"]
    kind = example.get("answer_kind", "numeric")
    if not isinstance(kind, str) or kind not in {"numeric", "invalid"}:
        raise ValueError("Unknown reference answer kind")
    for key in ("rtol", "atol"):
        value = example[key]
        if not _finite_number(value) or value < 0:
            raise ValueError("Reference tolerances must be finite and nonnegative")
    if kind == "invalid":
        if (not isinstance(expected, dict) or set(expected) != {"status", "reason"}
                or expected["status"] != "invalid" or not isinstance(expected["reason"], str)
                or expected["reason"] not in INVALID_REASONS):
            raise ValueError("Invalid-task reference requires a recognized rejection reason")
        return expected
    if not isinstance(expected, dict) or set(expected) != {"value", "unit"}:
        raise ValueError("Reference must contain exactly value and unit")
    if (not _finite_number(expected["value"]) or not isinstance(expected["unit"], str)
            or expected["unit"] not in UNITS):
        raise ValueError("Invalid reference value or unit")
    if "conservation" in example:
        reaction = example["conservation"]
        if not check_conservation(reaction["reactants"], reaction["products"]):
            raise ValueError("Reference reaction does not conserve elements")
    if "charged_reaction" in example and not check_reaction(example["charged_reaction"]):
        raise ValueError("Reference reaction does not conserve elements and charge")
    return expected


def verify_answer(example, response):
    """Grade strict JSON; malformed/unknown-unit answers are invalid, dimensional errors incorrect.

    Invalid references raise rather than becoming model errors. Tolerances are
    applied in the reference unit after conversion.
    """
    expected = _validate_reference(example)
    kind = example.get("answer_kind", "numeric")
    result = {"correct": False, "unit_correct": None if kind == "invalid" else False, "invalid": True,
              "reason": "malformed_answer", "reward": 0.0}
    if not isinstance(response, str) or len(response) > 4096:
        return result
    try:
        answer = parse_json_object(response)
    except (ValueError, TypeError, RecursionError):
        return result
    if "answer_kind" in example and set(answer) == {"status", "reason"}:
        if (answer["status"] != "invalid" or not isinstance(answer["reason"], str)
                or answer["reason"] not in INVALID_REASONS):
            return result
        result["invalid"] = False
        result["correct"] = kind == "invalid" and answer == expected
        result["reward"] = float(result["correct"])
        result["reason"] = "correct" if result["correct"] else "incorrect_rejection"
        return result
    if set(answer) != {"value", "unit"} or not _finite_number(answer["value"]):
        return result
    if not isinstance(answer["unit"], str) or answer["unit"] not in UNITS:
        result["reason"] = "unknown_unit"
        return result
    if kind == "invalid":
        result.update(invalid=False, reason="expected_rejection")
        return result
    dimension, scale = UNITS[answer["unit"]]
    target_dimension, target_scale = UNITS[expected["unit"]]
    result["invalid"] = False
    if dimension != target_dimension:
        result["reason"] = "dimension_mismatch"
        return result
    result["unit_correct"] = True
    converted = answer["value"] * (scale / target_scale)
    if not _finite_number(converted):
        result.update(invalid=True, reason="conversion_overflow")
        return result
    result["correct"] = math.isclose(converted, expected["value"],
                                     rel_tol=example["rtol"], abs_tol=example["atol"])
    result["reward"] = float(result["correct"])
    result["reason"] = "correct" if result["correct"] else "value_mismatch"
    return result
