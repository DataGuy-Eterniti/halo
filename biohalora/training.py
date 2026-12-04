"""BioHaloRa Halo SFT launcher: smoke and Phase 2B training via the real Halo trainer.

Wraps ``halo launch sft`` (Halo 1.3.0's own SFT trainer, TRL-backed), never a replacement
training loop. Building a plan is pure and offline; execution is gated on an explicit
approval environment variable and a CUDA Halo environment.
"""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

from biohalora import telemetry

HALO_VERSION = "1.3.0"
CONFIG_PHASE2B = "biohalora/configs/sft_lora_phase2b.yaml"


def _is_abs_posix(value):
    """True for an absolute POSIX path, host-independent (Linux training target)."""
    return PurePosixPath(value).is_absolute()


def build_plan(config, output_dir, smoke=False, resume_from=None, max_steps=None,
               gpus=1, seed=20261202):
    """Validate a smoke or full SFT launch against the pinned Halo SFT contract.

    Returns the exact argv, the resolved output directory and the flags that distinguish a
    smoke run (real optimizer steps, adapter save, checkpoint reload) from full training.
    """
    config = Path(config)
    if not config.is_file():
        raise ValueError("Training config does not exist")
    if not _is_abs_posix(output_dir):
        raise ValueError("Output directory must be an absolute path on the training host")
    if ".." in PurePosixPath(output_dir).parts:
        raise ValueError("Output directory may not traverse parents")
    if type(gpus) is not int or not 1 <= gpus <= 8:
        raise ValueError("gpus must be an integer in [1, 8]")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer when given")
    argv = ["halo", "launch", "sft", str(config).replace("\\", "/"), "-n", str(gpus),
            "--report_to=none", "--push_to_hub=false", f"--output_dir={output_dir}",
            f"--seed={seed}"]
    if smoke:
        steps = max_steps or 2
        argv += [f"--max_steps={steps}", "--warmup_steps=0", "--save_strategy=steps",
                 f"--save_steps={steps}", "--save_only_model=false"]
    elif max_steps is not None:
        argv += [f"--max_steps={max_steps}"]
    if resume_from is not None:
        resume = PurePosixPath(resume_from)
        if not resume.is_absolute() or ".." in resume.parts:
            raise ValueError("resume_from must be an absolute checkpoint path")
        argv += ["--resume_from_checkpoint", str(resume)]
    return {"project": "BioHaloRa", "stage": "smoke" if smoke else "sft",
            "framework": f"Halo {HALO_VERSION}", "config": str(config),
            "output_dir": str(output_dir), "smoke": smoke, "gpus": gpus, "seed": seed,
            "resume_from": str(resume_from) if resume_from else None,
            "argv": argv, "executes": False}


def _require_execution_gate():
    halo = importlib.metadata.version("halo")
    if halo != HALO_VERSION:
        raise RuntimeError(f"BioHaloRa requires Halo {HALO_VERSION}, found {halo}")
    if os.environ.get("BIOHALORA_EXECUTION_APPROVAL", "pending") != "confirmed":
        raise RuntimeError("Set BIOHALORA_EXECUTION_APPROVAL=confirmed to run training")
    if os.environ.get("BIOHALORA_HUMAN_APPROVAL", "pending") != "confirmed":
        raise RuntimeError("Human scientific approval is required before training")


def execute(plan, telemetry_output=None, capture_jsonl=None):
    """Run Halo SFT after confirming the approval gates; return a post-run summary.

    ``capture_jsonl`` mirrors the trainer's stdout log line-by-line to a durable file.
    ``telemetry_output`` summarizes trainer_state.json (loss/throughput) when discovered.
    """
    _require_execution_gate()
    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(plan["argv"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    with open(capture_jsonl, "w", encoding="utf-8") if capture_jsonl else open(os.devnull, "w") as sink:
        for line in process.stdout:
            sys.stdout.write(line)
            sink.write(line)
            tail.append(line.rstrip("\n"))
            tail[:] = tail[-200:]
    code = process.wait()
    summary = {"project": "BioHaloRa", "stage": plan["stage"], "exit_code": code,
               "output_dir": str(output), "argv": plan["argv"], "status": "completed" if code == 0 else "failed"}
    if code == 0 and telemetry_output is not None:
        state = _find_trainer_state(output)
        if state is not None:
            record = telemetry.summarize(state)
            Path(telemetry_output).write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            summary["telemetry"] = str(telemetry_output)
    if code != 0:
        raise SystemExit(code)
    return summary


def _find_trainer_state(output):
    candidates = sorted(Path(output).rglob("trainer_state.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PHASE2B)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--smoke", action="store_true", help="Short run with real steps and adapter save")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume-from")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--telemetry-out", type=Path)
    parser.add_argument("--capture-log", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan = build_plan(args.config, args.output_dir, args.smoke, args.resume_from,
                      args.max_steps, args.gpus, args.seed)
    if args.execute:
        result = execute(plan, args.telemetry_out, args.capture_log)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    else:
        sys.stdout.write(json.dumps(plan, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
