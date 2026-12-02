"""Deterministic BioHaloRa scientific review packets from frozen dataset artifacts."""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from biohalora.compare import read_jsonl

SEED = 20261202
SOURCES = {
    "phase2a_train": "train.jsonl",
    "frozen_eval": "eval.jsonl",
    "train_v2": "phase2b/train.jsonl",
    "challenge": "phase2b/challenge.jsonl",
    "regression": "phase2b/regression.jsonl",
}
REVIEW_FIELDS = (
    "reviewer", "review_date", "independent_recomputation", "unit_validity",
    "assumption_suitability", "verifier_tolerance", "verdict", "notes",
)


def select_sample(splits):
    """Select one seeded hash-ranked example per occupied scientific stratum."""
    groups = defaultdict(list)
    ids = set()
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"Review source is empty: {split}")
        for row in rows:
            if row["id"] in ids:
                raise ValueError(f"Duplicate review source ID: {row['id']}")
            ids.add(row["id"])
            key = (split, row["domain"], row.get("difficulty", "unclassified"),
                   row.get("answer_kind", "numeric"))
            groups[key].append(row)
    selected = []
    for key, rows in sorted(groups.items()):
        row = min(rows, key=lambda item: (
            hashlib.sha256(f"{SEED}:{item['id']}".encode()).hexdigest(), item["id"],
        ))
        selected.append({
            "source_split": key[0], "stratum": list(key), "stratum_population": len(rows),
            "example": row, "human_review": dict.fromkeys(REVIEW_FIELDS, ""),
        })
    return selected


def build_packet(data_root):
    """Read and hash frozen artifacts; return review files without changing inputs."""
    data_root = Path(data_root)
    manifests = {name: json.loads((data_root / name).read_text(encoding="utf-8"))
                 for name in ("manifest.json", "phase2b/manifest.json")}
    splits, hashes = {}, {}
    for split, name in SOURCES.items():
        path = data_root / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = manifests["phase2b/manifest.json" if name.startswith("phase2b/") else "manifest.json"]
        if digest != manifest["sha256"][path.name]:
            raise ValueError(f"Frozen review source hash differs: {name}")
        splits[split] = read_jsonl(path)
        hashes[name] = digest
    sample = select_sample(splits)
    files = {"sample.jsonl": "".join(
        json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in sample
    ).encode("utf-8")}
    csv_buffer = io.StringIO(newline="")
    fields = ("source_split", "id", "domain", "difficulty", "answer_kind", "family", "template_id",
              "stratum_population", "prompt", "expected", "solution", "parameters", "assumptions",
              "provenance", "atol", "rtol", "conservation", *REVIEW_FIELDS)
    writer = csv.DictWriter(csv_buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for selected in sample:
        row = selected["example"]
        values = {name: row.get(name, "") for name in fields}
        values.update(source_split=selected["source_split"],
                      stratum_population=selected["stratum_population"],
                      difficulty=row.get("difficulty", "unclassified"),
                      answer_kind=row.get("answer_kind", "numeric"), **selected["human_review"])
        writer.writerow({name: json.dumps(value, sort_keys=True, allow_nan=False)
                         if isinstance(value, (dict, list)) else value
                         for name, value in values.items()})
    files["sample.csv"] = csv_buffer.getvalue().encode("utf-8")
    manifest = {
        "project": "BioHaloRa", "seed": SEED, "selection": "minimum SHA256(seed:id) per occupied stratum",
        "strata": ["source_split", "domain", "difficulty", "answer_kind"],
        "source_sha256": hashes, "count": len(sample),
        "split_counts": dict(sorted(Counter(row["source_split"] for row in sample).items())),
        "selected_ids": [row["example"]["id"] for row in sample],
        "sha256": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
        "review_status": "unreviewed",
        "limitations": [
            "Deterministic coverage sample, not a random estimate of population correctness.",
            "One item per stratum does not cover every family or numeric edge case.",
            "Blank review fields record no human approval; source answers require independent checking.",
            "Evaluation items are exposed only for audit; do not tune training, prompts or verifiers to them.",
            "Report evaluation defects without editing the frozen benchmark; version future corrections separately.",
        ],
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return files


def write_packet(output_dir, data_root=None):
    """Write a new packet or accept identical bytes; refuse replacement and source collisions."""
    data_root = Path(data_root) if data_root is not None else Path(__file__).parent / "data"
    output_dir = Path(output_dir)
    if output_dir.resolve() == data_root.resolve() or data_root.resolve() in output_dir.resolve().parents:
        raise ValueError("Review output must be outside the frozen data directory")
    files = build_packet(data_root)
    for name, content in files.items():
        path = output_dir / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Review artifact differs: {path}; use a new output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = output_dir / name
        if not path.exists():
            path.write_bytes(content)
    return json.loads(files["manifest.json"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("biohalora/review"))
    args = parser.parse_args()
    manifest = write_packet(args.output_dir)
    sys.stdout.write(json.dumps({key: manifest[key] for key in ("project", "count", "split_counts", "review_status")}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
