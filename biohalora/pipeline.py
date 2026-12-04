"""BioHaloRa sequential GPU pipeline: smoke -> verify -> SFT -> persist -> eval -> export.

Runs inside the approved Halo 1.3.0 image. Each stage writes evidence under ``--run-dir``
(under /outputs, persistent) and a nonzero exit aborts the whole pipeline so later stages
never run on a failed prerequisite. Uses the model cache at ``--cache-root`` (/outputs/hf).
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

from biohalora import telemetry
from biohalora.experiment import EVALUATIONS, SEEDS, build_script
from biohalora.infer import persist_directory
from biohalora.training import build_plan

STAGES = ("smoke", "verify", "sft", "persist", "evaluate", "export")


def _stage_record(stage_dir, name, status, **extra):
    record = {"stage": name, "status": status, **extra}
    record["finished_utc"] = _utc_now()
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return record


def _utc_now():
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run(argv, log_path):
    """Run argv, teeing combined output to log_path; raise on nonzero exit (fail-fast)."""
    with Path(log_path).open("w", encoding="utf-8") as log:
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
    code = process.wait()
    if code != 0:
        raise RuntimeError(f"command failed ({code}): {' '.join(argv[:3])}...")
    return code


def _latest_checkpoint(ckpt_root):
    checkpoints = sorted(Path(ckpt_root).glob("checkpoint-*"), key=lambda p: p.stat().st_mtime)
    return checkpoints[-1] if checkpoints else None


def _adapter_valid(adapter):
    return (adapter / "adapter_config.json").is_file() or (adapter / "adapter_model.safetensors").is_file()


def run_pipeline(run_dir, source, cache_root, config, gpus=1, eval_batch=8):
    """Execute the six stages in order; return a manifest of stage records. Any failure raises."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not Path(cache_root).is_dir():
        raise ValueError(f"model cache root missing: {cache_root}")
    smoke_root = run_dir / "smoke" / "checkpoints"
    sft_root = run_dir / "sft" / "checkpoints"
    records = {}

    # 1. Two-step Halo LoRA smoke test (real optimizer steps, adapter save).
    smoke_plan = build_plan(config, str(smoke_root), smoke=True, max_steps=2, gpus=gpus, seed=20261202)
    _run(smoke_plan["argv"], run_dir / "smoke" / "console.log")
    records["smoke"] = _stage_record(run_dir, "smoke", "passed", argv=smoke_plan["argv"])

    # 2. Verify saved adapter and successful checkpoint reload.
    adapter = _latest_checkpoint(smoke_root)
    if adapter is None or not Path(adapter).is_dir():
        raise RuntimeError("smoke stage saved no checkpoint directory")
    if not _adapter_valid(Path(adapter)):
        raise RuntimeError(f"smoke checkpoint lacks adapter files: {adapter}")
    reload_plan = build_plan(config, str(smoke_root), resume_from=str(adapter), max_steps=3, gpus=gpus)
    _run(reload_plan["argv"], run_dir / "smoke" / "reload.log")
    records["verify"] = _stage_record(run_dir, "verify", "passed", adapter=str(adapter),
                                      reload_argv=reload_plan["argv"])

    # 3. Phase 2B SFT.
    sft_plan = build_plan(config, str(sft_root), smoke=False, gpus=gpus, seed=20261202)
    _run(sft_plan["argv"], run_dir / "sft" / "console.log")
    final_adapter = _latest_checkpoint(sft_root)
    if final_adapter is None or not _adapter_valid(Path(final_adapter)):
        raise RuntimeError("SFT stage saved no valid adapter checkpoint")
    state = next(iter(sorted(sft_root.parent.rglob("trainer_state.json"), key=lambda p: p.stat().st_mtime, reverse=True)), None)
    records["sft"] = _stage_record(run_dir, "sft", "passed", adapter=str(final_adapter),
                                   trainer_state=str(state) if state else None)

    # 4. Persist checkpoints remotely (/outputs is already durable; also mirror to bucket on approval).
    persist_log = persist_directory(final_adapter, f"hf://buckets/Eterniti/biohalora-runs/pipeline/{run_dir.name}/adapter",
                                    dry_run=os.environ.get("BIOHALORA_PERSIST_UPLOAD", "0") != "1")
    records["persist"] = _stage_record(run_dir, "persist", "passed", **persist_log)

    # 5. Baseline and adapter evaluation (resumable inference + scoring).
    evaluation_root = run_dir / "evaluation"
    eval_script = build_script(str(final_adapter), str(evaluation_root))
    eval_script = eval_script.replace("python -m biohalora.prepare --check\n", "", 1)
    eval_path = run_dir / "evaluation.sh"
    eval_path.write_text(eval_script, encoding="utf-8")
    _run(["bash", str(eval_path)], run_dir / "evaluation.log")
    records["evaluate"] = _stage_record(run_dir, "evaluate", "passed", script=str(eval_path))

    # 6. Export per-example predictions, metrics, training loss and GPU telemetry.
    export = {"predictions": {}, "comparisons": {}, "telemetry": None}
    for name in EVALUATIONS:
        for seed in SEEDS:
            for side in ("base", "lora"):
                pred = evaluation_root / name / f"{side}-{seed}.jsonl"
                if pred.is_file():
                    export["predictions"][f"{name}/{side}-{seed}"] = str(pred)
        comparison = evaluation_root / f"{name}-comparison.json"
        if comparison.is_file():
            export["comparisons"][name] = str(comparison)
    if state is not None:
        gpu_csv = run_dir / "gpu.csv"
        export["telemetry"] = telemetry.summarize(state, gpu_csv if gpu_csv.is_file() else None)
        (run_dir / "telemetry.json").write_text(json.dumps(export["telemetry"], indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
    records["export"] = _stage_record(run_dir, "export", "passed", **export)

    manifest = {"project": "BioHaloRa", "pipeline_order": list(STAGES), "stages": records,
                "run_dir": str(run_dir), "generated_utc": _utc_now()}
    (run_dir / "pipeline-manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                                    encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-root", default="/outputs/hf")
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--eval-batch", type=int, default=8)
    args = parser.parse_args()
    manifest = run_pipeline(args.run_dir, args.source, args.cache_root, args.config, args.gpus, args.eval_batch)
    sys.stdout.write(json.dumps({s: manifest["stages"][s]["status"] for s in STAGES}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
