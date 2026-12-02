"""Export BioHaloRa Phase 2B data without changing Phase 2A artifacts."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from biohalora.generate import write_dataset
from biohalora.leakage import audit_splits
from biohalora.regression import generate_regression
from biohalora.science import generate_science

ROOT = Path(__file__).resolve().parents[1]


def _jsonl(rows):
    return b"".join((json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8") for row in rows)


def build_artifacts(seed=20261202):
    """Check the original freeze before constructing new, independently held-out splits."""
    original = ROOT / "biohalora/data"
    write_dataset(original, check=True)
    old_train = [json.loads(line) for line in (original / "train.jsonl").read_text().splitlines()]
    old_eval = [json.loads(line) for line in (original / "eval.jsonl").read_text().splitlines()]
    train, challenge = generate_science(seed)
    regression = generate_regression(seed)
    audit = audit_splits({"phase2a_train": old_train, "frozen_eval": old_eval,
                         "train_v2": train, "challenge": challenge, "regression": regression})
    files = {}
    for name, rows in (("train", train), ("challenge", challenge), ("regression", regression)):
        files[f"{name}.jsonl"] = _jsonl(rows)
        if name != "train":
            files[f"{name}_prompts.jsonl"] = _jsonl([{"id": row["id"], "prompt": row["prompt"]} for row in rows])
    files["train_sft.jsonl"] = _jsonl([
        {"messages": [{"role": "user", "content": row["prompt"]},
                      {"role": "assistant", "content": json.dumps(row["expected"], sort_keys=True, allow_nan=False)}]}
        for row in train
    ])
    manifest = {"project": "BioHaloRa", "phase": "2B", "seed": seed, "leakage_audit": audit,
                "sha256": {name: hashlib.sha256(content).hexdigest() for name, content in files.items()},
                "original_eval_sha256": hashlib.sha256((original / "eval.jsonl").read_bytes()).hexdigest()}
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return files


def prepare(output_dir, seed=20261202, check=False):
    """Refuse replacement of differing files, including the challenge and regression freeze."""
    output_dir = Path(output_dir)
    files = build_artifacts(seed)
    for name, content in files.items():
        path = output_dir / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Frozen Phase 2B artifact differs: {path}; use a new version directory")
        if check and not path.is_file():
            raise ValueError(f"Missing artifact: {path}")
    if not check:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            path = output_dir / name
            if not path.exists():
                path.write_bytes(content)
    return json.loads(files["manifest.json"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "biohalora/data/phase2b")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = prepare(args.output_dir, args.seed, args.check)
    sys.stdout.write(json.dumps(result["leakage_audit"], sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
