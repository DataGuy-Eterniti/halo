"""Paired base-versus-LoRA evaluation with prediction provenance checks."""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

from biohalora.evaluate import evaluate
from biohalora.verify import parse_json_object

PAIR_FIELDS = ("model", "revision", "tokenizer_revision", "seed", "dataset_sha256",
               "generation", "code_sha256", "framework", "per_example_seed",
               "gpu", "attention", "torch_version", "transformers_version", "peft_version", "dtype",
               "halo_version", "checkpoint_sha256")


def read_jsonl(path):
    """Load strict JSONL; malformed rows and duplicate keys fail the run."""
    return [parse_json_object(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def _load_run(predictions_path, prompts_path):
    predictions_path = Path(predictions_path)
    metadata = parse_json_object(predictions_path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    if metadata.get("execution_state") != "executed":
        raise ValueError("Only executed inference outputs can be compared")
    for key in PAIR_FIELDS:
        if key not in metadata:
            raise ValueError(f"Missing inference provenance field: {key}")
    if metadata.get("predictions_sha256") != hashlib.sha256(predictions_path.read_bytes()).hexdigest():
        raise ValueError("Predictions hash does not match inference metadata")
    if metadata["dataset_sha256"] != hashlib.sha256(Path(prompts_path).read_bytes()).hexdigest():
        raise ValueError("Prompt hash does not match inference metadata")
    return read_jsonl(predictions_path), metadata


def compare_pair(examples, prompts_path, base_path, lora_path):
    """Require matched inference settings and score every item on both sides."""
    prompts = read_jsonl(prompts_path)
    expected_prompts = [{"id": row["id"], "prompt": row["prompt"]} for row in examples]
    if prompts != expected_prompts:
        raise ValueError("Inference prompts differ from the evaluation dataset projection")
    base, base_meta = _load_run(base_path, prompts_path)
    lora, lora_meta = _load_run(lora_path, prompts_path)
    if base_meta.get("adapter") is not None or not lora_meta.get("adapter") or not lora_meta.get("adapter_sha256"):
        raise ValueError("Pair must contain an unadapted base and an identified LoRA artifact")
    for key in PAIR_FIELDS:
        if base_meta[key] != lora_meta[key]:
            raise ValueError(f"Paired inference differs in {key}")
    ids = {row["id"] for row in examples}
    if {row["id"] for row in base} != ids or {row["id"] for row in lora} != ids:
        raise ValueError("Both paired runs must cover the full evaluation set")
    base_report, lora_report = evaluate(examples, base), evaluate(examples, lora)
    deltas = {}
    for group in ("domains", "difficulties", "answer_kinds", "domain_difficulties"):
        deltas[group] = {key: lora_report[group][key]["accuracy"] - value["accuracy"]
                         for key, value in base_report[group].items()}
    base_items = {row["id"]: row for row in base_report["per_example"]}
    changes = [{"id": row["id"], "base_correct": base_items[row["id"]]["correct"],
                "lora_correct": row["correct"]} for row in lora_report["per_example"]]
    return {"seed": base_meta["seed"], "base_metadata": base_meta, "lora_metadata": lora_meta,
            "base": base_report, "lora": lora_report, "accuracy_deltas": deltas,
            "overall_accuracy_delta": lora_report["overall"]["accuracy"] - base_report["overall"]["accuracy"],
            "paired_items": changes}


def compare_runs(dataset, prompts, base_paths, lora_paths):
    """Compare three distinct paired seeds without omitting failures or regressions."""
    if len(base_paths) != 3 or len(lora_paths) != 3:
        raise ValueError("Supply exactly three base and three LoRA runs in matching seed order")
    examples = read_jsonl(dataset)
    pairs = [compare_pair(examples, prompts, base, lora) for base, lora in zip(base_paths, lora_paths, strict=True)]
    if len({pair["seed"] for pair in pairs}) != 3:
        raise ValueError("Three distinct evaluation seeds are required")
    first = pairs[0]
    for pair in pairs[1:]:
        for side in ("base_metadata", "lora_metadata"):
            for key in (*[field for field in PAIR_FIELDS if field != "seed"], "adapter_sha256"):
                if pair[side].get(key) != first[side].get(key):
                    raise ValueError(f"Runs change {side}/{key} across seeds")
    base_mean = statistics.mean(pair["base"]["overall"]["accuracy"] for pair in pairs)
    lora_mean = statistics.mean(pair["lora"]["overall"]["accuracy"] for pair in pairs)
    return {"project": "BioHaloRa", "dataset_sha256": hashlib.sha256(Path(dataset).read_bytes()).hexdigest(),
            "repeats": 3, "base_accuracy_mean": base_mean, "lora_accuracy_mean": lora_mean,
            "accuracy_delta": lora_mean-base_mean,
            "regression_detected": lora_mean < base_mean,
            "interpretation": "Descriptive paired scores; no statistical significance or broad capability claim.",
            "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--base", type=Path, nargs=3, required=True)
    parser.add_argument("--lora", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [args.dataset, args.prompts, *args.base, *args.lora]
    inputs += [path.with_suffix(".metadata.json") for path in [*args.base, *args.lora]]
    if args.output.resolve() in {path.resolve() for path in inputs} or args.output.exists():
        parser.error("Use a new output path; inputs and previous reports must not be overwritten")
    report = compare_runs(args.dataset, args.prompts, args.base, args.lora)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    sys.stdout.write(json.dumps({key: value for key, value in report.items() if key != "pairs"}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
