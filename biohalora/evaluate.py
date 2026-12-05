"""BioHaloRa backend-independent prediction evaluation; never loads model weights."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from biohalora.verify import UNITS, parse_json_object, verify_answer


def _index_rows(rows, kind):
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"Every {kind} requires a nonempty string id")
        if row["id"] in indexed:
            raise ValueError(f"Duplicate {kind} id: {row['id']}")
        indexed[row["id"]] = row
    return indexed


def _metrics(rows):
    count = len(rows)
    units = [row["unit_correct"] for row in rows if row["unit_correct"] is not None]
    return {"count": count, "accuracy": sum(row["correct"] for row in rows) / count,
            "unit_correctness": sum(units) / len(units) if units else None,
            "invalid_answer_rate": sum(row["invalid"] for row in rows) / count}


def numeric_error(example, response, invalid):
    """Return converted numerical deviation when both answers are comparable numbers."""
    if example.get("answer_kind", "numeric") != "numeric" or invalid or not isinstance(response, str):
        return None
    try:
        answer = parse_json_object(response)
    except ValueError:
        return None
    expected = example.get("expected") or {}
    if (set(answer) != {"value", "unit"} or answer["unit"] not in UNITS
            or expected.get("unit") not in UNITS):
        return None
    value = answer["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    dimension, scale = UNITS[answer["unit"]]
    target_dimension, target_scale = UNITS[expected["unit"]]
    if dimension != target_dimension:
        return None
    converted = value * (scale / target_scale)
    target = expected.get("value")
    absolute = abs(converted - target)
    return {"absolute": absolute, "relative": absolute / abs(target) if target else None,
            "signed": converted - target}


def _distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    index = min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))
    return {"count": len(ordered), "mean": sum(ordered) / len(ordered),
            "median": ordered[len(ordered) // 2], "p90": ordered[index],
            "max": ordered[-1], "min": ordered[0]}


def evaluate(examples, predictions):
    """Score all examples; missing answers fail, unknown and duplicated IDs raise.

    Predictions contain exactly id and response. Unit correctness means recognized,
    dimensionally compatible units, independently of numerical accuracy.
    """
    references = _index_rows(examples, "example")
    outputs = _index_rows(predictions, "prediction")
    if not references:
        raise ValueError("Evaluation dataset is empty")
    if outputs.keys() - references.keys():
        raise ValueError("Predictions contain unknown example IDs")
    for prediction in outputs.values():
        if set(prediction) != {"id", "response"} or not isinstance(prediction["response"], str):
            raise ValueError("Prediction requires exactly id and string response")
    results = []
    for example_id, example in references.items():
        if not isinstance(example.get("domain"), str) or not example["domain"]:
            raise ValueError("Every example requires a nonempty domain")
        response = outputs.get(example_id, {}).get("response")
        grade = verify_answer(example, response)
        if response is None:
            grade["reason"] = "missing_prediction"
        results.append({"id": example_id, "domain": example["domain"],
                        "difficulty": example.get("difficulty", "unclassified"),
                        "answer_kind": example.get("answer_kind", "numeric"),
                        "response": response,
                        "error": numeric_error(example, response, grade["invalid"]), **grade})
    domains = sorted({row["domain"] for row in results})
    difficulties = sorted({row["difficulty"] for row in results})
    kinds = sorted({row["answer_kind"] for row in results})
    numeric = [row["error"] for row in results if row.get("error")]
    invalid_rows = [row for row in results if row["answer_kind"] == "invalid"]
    reasons = {}
    for row in invalid_rows:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    return {"project": "BioHaloRa", "overall": _metrics(results),
            "domains": {domain: _metrics([r for r in results if r["domain"] == domain])
                        for domain in domains},
            "difficulties": {level: _metrics([r for r in results if r["difficulty"] == level])
                             for level in difficulties},
            "answer_kinds": {kind: _metrics([r for r in results if r["answer_kind"] == kind])
                             for kind in kinds},
            "invalid_assumptions": {
                "count": len(invalid_rows),
                "detected": sum(row["correct"] for row in invalid_rows),
                "detection_rate": (sum(row["correct"] for row in invalid_rows) / len(invalid_rows)
                                   if invalid_rows else None),
                "false_accepts": sum(1 for row in invalid_rows if not row["correct"] and not row["invalid"]),
                "reasons": reasons},
            "numeric_errors": {"count": len(numeric),
                               "absolute": _distribution([row["absolute"] for row in numeric]),
                               "relative": _distribution([row["relative"] for row in numeric
                                                          if row["relative"] is not None])},
            "domain_difficulties": {
                f"{domain}/{level}": _metrics([r for r in results if r["domain"] == domain and r["difficulty"] == level])
                for domain in domains for level in difficulties
                if any(r["domain"] == domain and r["difficulty"] == level for r in results)
            }, "per_example": results}


def _read_jsonl(path):
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise ValueError(f"Blank JSONL row at line {line_number}")
        try:
            rows.append(parse_json_object(line))
        except ValueError as exc:
            raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="unspecified")
    parser.add_argument("--revision", default="unspecified")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    if args.output.resolve() in {args.dataset.resolve(), args.predictions.resolve()}:
        parser.error("Output must not overwrite dataset or predictions")
    report = evaluate(_read_jsonl(args.dataset), _read_jsonl(args.predictions))
    report["metadata"] = {
        "model": args.model, "revision": args.revision, "adapter": args.adapter, "seed": args.seed,
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "inference": "external predictions; metadata supplied by caller",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report["overall"], sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
