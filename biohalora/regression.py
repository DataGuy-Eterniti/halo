"""Seeded general-reasoning probes independent of biochemical supervision."""

import random


def generate_regression(seed=20261202):
    """Build 100 narrow arithmetic, proportional, deductive and sequence probes."""
    rows = []
    for family in ("integer_remainders", "unit_price", "set_deduction", "explicit_recurrence"):
        rng = random.Random(f"BioHaloRa-regression-v1:{seed}:{family}")
        seen = set()
        while len(seen) < 25:
            a, b, c = rng.sample(range(12, 300), 3)
            if family == "integer_remainders":
                c = min(c, a*b-1)
                prompt = f"A warehouse has {a} boxes of {b} counters. After removing {c} counters, how many remain modulo 11?"
                value, parameters, difficulty = (a*b-c) % 11, {"a": a, "b": b, "c": c}, "basic"
            elif family == "unit_price":
                prompt = f"A shop charges {a} cents for {b} identical items, with no rounding or discounts. What is the exact cost in cents of {c} items?"
                value, parameters, difficulty = a*c/b, {"a": a, "b": b, "c": c}, "intermediate"
            elif family == "set_deduction":
                prompt = (
                    f"In a finite collection, all {a+b} red tokens are round. Exactly {a} red tokens "
                    f"are metal; every other red token is wood. There are also {c} blue tokens. "
                    "How many tokens are guaranteed to be simultaneously red, round and wood?"
                )
                value, parameters, difficulty = b, {"red": a+b, "metal_red": a, "blue": c}, "intermediate"
            else:
                factor = 2 + c % 3
                prompt = (
                    f"Define x0={a} and x(n+1)={factor}*x(n)+{b} for every nonnegative integer n. "
                    "Find x4 using this explicit rule."
                )
                value = a
                for _ in range(4):
                    value = factor*value+b
                parameters, difficulty = {"start": a, "factor": factor, "offset": b, "steps": 4}, "advanced"
            if prompt in seen:
                continue
            seen.add(prompt)
            rows.append({
                "id": f"biohalora-regression-{family}-{len(seen):03d}",
                "domain": f"general_{family}", "family": f"regression_{family}",
                "template_id": f"regression-{family}-v1", "split": "regression",
                "difficulty": difficulty, "answer_kind": "numeric",
                "prompt": prompt + ' Return only a JSON object with numeric "value" and "unit":"1". Retain at least 8 significant digits.',
                "expected": {"value": float(format(value, ".12g")), "unit": "1"},
                "rtol": 1e-6, "atol": 1e-8, "parameters": parameters,
                "assumptions": ["Only the explicitly stated mathematical premises apply."],
                "provenance": ["BioHaloRa original synthetic mathematical premises; no external corpus."],
            })
    return rows
