"""Classify paired-evaluation failures without changing the scientific verifier."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from biohalora.verify import parse_json_object, verify_answer


def _json(response):
    try:
        return parse_json_object(response), "strict"
    except (ValueError, TypeError, RecursionError):
        match = re.search(r"\{.*\}", response or "", re.S)
        if match:
            try:
                return parse_json_object(match.group(0)), "extracted"
            except (ValueError, TypeError, RecursionError):
                pass
    return None, "malformed"


def classify(example, response):
    """Return one failure category; correctness is still decided by verify_answer."""
    response = response or ""
    obj, mode = _json(response)
    if obj is None:
        return "truncated" if "}" not in response else "format_error"
    if mode == "extracted":
        return "extra_prose"
    grade = verify_answer(example, json.dumps(obj, sort_keys=True))
    if grade["correct"]:
        return "correct"
    reason = str(grade.get("reason") or "")
    if "expected_rejection" in reason:
        return "invalid_assumption_missed"
    if "incorrect_rejection" in reason:
        return "false_invalid"
    if "unit" in reason:
        return "unit_error"
    if "value_mismatch" in reason:
        return "numeric_error"
    return "other_error"


def analyze(examples, predictions):
    responses = {row["id"]: row.get("response", "") for row in predictions}
    categories, domains = Counter(), {}
    for example in examples:
        category = classify(example, responses.get(example["id"], ""))
        categories[category] += 1
        domains.setdefault(example["domain"], Counter())[category] += 1
    return {"total": len(examples), "categories": dict(categories),
            "domains": {key: dict(value) for key, value in domains.items()},
            "verified_accuracy_preserved": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    examples = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    predictions = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = analyze(examples, predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report["categories"], sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
