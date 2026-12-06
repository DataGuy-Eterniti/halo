"""Build SFT targets only after the independent reference solver agrees with the target."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from biohalora.reference import solve_reference


def _matches(expected, reference, example):
    if reference.get("status") == "invalid":
        return expected.get("status") == "invalid" and expected.get("reason") == reference.get("reason")
    if expected.get("status") == "invalid" or expected.get("unit") != reference.get("unit"):
        return False
    rtol, atol = float(example.get("rtol", 1e-6)), float(example.get("atol", 1e-8))
    return abs(float(expected["value"]) - float(reference["value"])) <= max(atol, rtol * abs(float(reference["value"])))


def build(rows):
    output, rejected = [], []
    for row in rows:
        reference = solve_reference(row)
        if not _matches(row["expected"], reference, row):
            rejected.append(row["id"])
            continue
        output.append({"messages": [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": json.dumps(row["expected"], sort_keys=True)},
        ]})
    if rejected:
        raise ValueError(f"reference disagreement for {len(rejected)} rows: {rejected[:3]}")
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in output)
    report = {"source_rows": len(rows), "accepted_rows": len(output), "rejected_rows": 0,
              "sha256": hashlib.sha256(payload.encode()).hexdigest(),
              "domains": {d: sum(1 for r in rows if r["domain"] == d) for d in sorted({r["domain"] for r in rows})},
              "verification": "independent reference solver; exact unit and rtol/atol agreement"}
    return output, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.source.read_text(encoding="utf-8").splitlines() if line.strip()]
    output, report = build(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in output), encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({k: report[k] for k in ("accepted_rows", "rejected_rows", "sha256")},
                                sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
