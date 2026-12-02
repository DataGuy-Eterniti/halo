"""BioHaloRa backend-independent prediction evaluation; never loads model weights."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from biohalora.verify import parse_json_object, verify_answer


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
                        "response": response, **grade})
    domains = sorted({row["domain"] for row in results})
    difficulties = sorted({row["difficulty"] for row in results})
    kinds = sorted({row["answer_kind"] for row in results})
    return {"project": "BioHaloRa", "overall": _metrics(results),
            "domains": {domain: _metrics([r for r in results if r["domain"] == domain])
                        for domain in domains},
            "difficulties": {level: _metrics([r for r in results if r["difficulty"] == level])
                             for level in difficulties},
            "answer_kinds": {kind: _metrics([r for r in results if r["answer_kind"] == kind])
                             for kind in kinds},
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
