"""Print a reproducible three-seed BioHaloRa evaluation script; never execute it."""

import argparse
import shlex
import sys
from pathlib import PurePosixPath

EVALUATIONS = {
    "frozen": ("biohalora/data/eval.jsonl", "biohalora/data/eval_prompts.jsonl"),
    "challenge": ("biohalora/data/phase2b/challenge.jsonl", "biohalora/data/phase2b/challenge_prompts.jsonl"),
    "regression": ("biohalora/data/phase2b/regression.jsonl", "biohalora/data/phase2b/regression_prompts.jsonl"),
}
SEEDS = (20261202, 20261203, 20261204)


def build_script(adapter, output_root):
    """Prepare 18 inference runs and three paired reports inside the pinned image."""
    output = PurePosixPath(output_root)
    if not output.is_absolute() or ".." in output.parts or output == PurePosixPath("/"):
        raise ValueError("Use a dedicated absolute output directory outside the checkout")
    if output == PurePosixPath("/workspace") or PurePosixPath("/workspace") in output.parents:
        raise ValueError("Evaluation outputs must be outside the mounted checkout")
    if not PurePosixPath(adapter).is_absolute():
        raise ValueError("Adapter must name an absolute path on the remote machine")
    lines = ["#!/usr/bin/env bash", "set -euo pipefail",
             "# BioHaloRa: run only after approving GPU use; weights must already be cached.",
             "python -m biohalora.prepare --check"]
    for name, (dataset, prompts) in EVALUATIONS.items():
        base_paths, lora_paths = [], []
        for seed in SEEDS:
            for side, paths in (("base", base_paths), ("lora", lora_paths)):
                path = str(output / name / f"{side}-{seed}.jsonl")
                paths.append(path)
                command = ["python", "-m", "biohalora.infer", "--execute", "--resumable",
                           "--prompts", prompts, "--output", path, "--seed", str(seed),
                           "--max-new-tokens", "128", "--temperature", "0.7"]
                if side == "lora":
                    command.extend(["--adapter", adapter])
                lines.append(shlex.join(command))
        lines.append(shlex.join(["python", "-m", "biohalora.compare", "--dataset", dataset,
                                 "--prompts", prompts, "--base", *base_paths, "--lora", *lora_paths,
                                 "--output", str(output / f"{name}-comparison.json")]))
    return "\n".join(lines)+"\n"


def build_baseline_script(output_root, few_shot=0, few_shot_file=None):
    """Prepare baseline (optionally few-shot) inference and scoring for each holdout set."""
    output = PurePosixPath(output_root)
    if not output.is_absolute() or ".." in output.parts or output == PurePosixPath("/"):
        raise ValueError("Use a dedicated absolute output directory outside the checkout")
    if output == PurePosixPath("/workspace") or PurePosixPath("/workspace") in output.parents:
        raise ValueError("Evaluation outputs must be outside the mounted checkout")
    if type(few_shot) is not int or few_shot < 0:
        raise ValueError("few_shot must be a nonnegative integer")
    if few_shot and not few_shot_file:
        raise ValueError("few_shot requires an exemplar file")
    lines = ["#!/usr/bin/env bash", "set -euo pipefail",
             "# BioHaloRa baseline: run only after approving GPU use; weights must already be cached.",
             "python -m biohalora.prepare --check"]
    for name, (dataset, prompts) in EVALUATIONS.items():
        base_paths = []
        for seed in SEEDS:
            path = str(output / name / f"base-{seed}.jsonl")
            base_paths.append(path)
            command = ["python", "-m", "biohalora.infer", "--execute", "--resumable",
                       "--prompts", prompts, "--output", path, "--seed", str(seed),
                       "--max-new-tokens", "128", "--temperature", "0.7"]
            if few_shot:
                command.extend(["--few-shot", str(few_shot), "--few-shot-file", str(few_shot_file)])
            lines.append(shlex.join(command))
        lines.append(shlex.join(["python", "-m", "biohalora.evaluate", "--dataset", dataset,
                                 "--predictions", base_paths[0], "--output",
                                 str(output / f"{name}-baseline.json")]))
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--baseline", action="store_true", help="Emit baseline-only evaluation")
    parser.add_argument("--few-shot", type=int, default=0)
    parser.add_argument("--few-shot-file")
    args = parser.parse_args()
    if args.baseline:
        sys.stdout.write(build_baseline_script(args.output_root, args.few_shot, args.few_shot_file))
        return
    if not args.adapter:
        parser.error("--adapter is required unless --baseline is set")
    sys.stdout.write(build_script(args.adapter, args.output_root))


if __name__ == "__main__":
    main()
