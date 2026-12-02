"""BioHaloRa explicit-species elemental and charge conservation."""

import math
import re
from fractions import Fraction


ELEMENTS = frozenset({"H", "C", "N", "O", "P", "S", "Na", "K", "Mg", "Ca", "Cl", "Fe", "Zn"})


def parse_formula(formula):
    """Count atoms in a neutral formula; reject charges, isotopes and hydrate notation."""
    if not isinstance(formula, str) or not formula or len(formula) > 256:
        raise ValueError("Formula must be a nonempty string of at most 256 characters")
    tokens = re.findall(r"[A-Z][a-z]?|[1-9][0-9]*|[()]", formula)
    if "".join(tokens) != formula:
        raise ValueError("Unsupported formula syntax")
    stack = [{}]
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "(":
            if len(stack) > 16:
                raise ValueError("Formula nesting exceeds limit")
            stack.append({})
            index += 1
            continue
        if token == ")":
            if len(stack) == 1 or not stack[-1]:
                raise ValueError("Unmatched or empty formula group")
            atoms = stack.pop()
        elif token in ELEMENTS:
            atoms = {token: 1}
        else:
            raise ValueError("Unsupported element or misplaced multiplier")
        index += 1
        multiplier = 1
        if index < len(tokens) and tokens[index].isdigit():
            multiplier = int(tokens[index])
            if multiplier > 1000000:
                raise ValueError("Formula multiplier exceeds limit")
            index += 1
        for element, count in atoms.items():
            stack[-1][element] = stack[-1].get(element, 0) + count * multiplier
    if len(stack) != 1:
        raise ValueError("Unclosed formula group")
    return stack[0]


def _species_totals(side):
    if not isinstance(side, list) or not side or len(side) > 100:
        raise ValueError("A reaction side requires 1 to 100 explicit species")
    atoms = {}
    charge = Fraction(0)
    for species in side:
        if not isinstance(species, dict) or set(species) != {"formula", "charge", "coefficient"}:
            raise ValueError("Species require exactly formula, charge and coefficient")
        if type(species["charge"]) is not int or abs(species["charge"]) > 100:
            raise ValueError("Species charge must be an integer between -100 and 100")
        coefficient = species["coefficient"]
        if type(coefficient) not in (int, float) or not 0 < coefficient <= 1e100:
            raise ValueError("Stoichiometric coefficients must be finite and positive, at most 1e100")
        if not math.isfinite(coefficient):
            raise ValueError("Stoichiometric coefficients must be finite")
        amount = Fraction(str(coefficient))
        for element, count in parse_formula(species["formula"]).items():
            atoms[element] = atoms.get(element, Fraction(0)) + amount * count
        charge += amount * species["charge"]
    return atoms, charge


def check_reaction(reaction):
    """Check exact atom and charge balance for explicit ionic species.

    Coefficients use exact decimal fractions. Charges are supplied, not inferred;
    implicit protons, electrons, solvent and transformed biochemical equations
    are unsupported. Malformed specifications raise ValueError.
    """
    if not isinstance(reaction, dict) or set(reaction) != {"reactants", "products"}:
        raise ValueError("Reaction requires exactly reactants and products")
    left_atoms, left_charge = _species_totals(reaction["reactants"])
    right_atoms, right_charge = _species_totals(reaction["products"])
    return left_atoms == right_atoms and left_charge == right_charge
