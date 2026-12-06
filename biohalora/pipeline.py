"""BioHaloRa sequential GPU pipeline: smoke -> verify -> SFT -> persist -> eval -> export.

Runs inside the approved Halo 1.3.0 image. Each stage writes evidence under ``--run-dir``
(under /outputs, persistent) and a nonzero exit aborts the whole pipeline so later stages
never run on a failed prerequisite. Uses the model cache at ``--cache-root`` (/outputs/hf).
"""

import argparse
import contextlib
import datetime
import hashlib
import json
import os
import random
import shlex
import statistics
import subprocess
import sys
from pathlib import Path, PurePosixPath

import yaml

from biohalora import telemetry
from biohalora.experiment import EVALUATIONS, SEEDS, build_script
from biohalora.infer import persist_directory, read_prompts
from biohalora.training import build_plan
from biohalora.verify import parse_json_object

STAGES = ("smoke", "verify", "sft", "persist", "evaluate", "export")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BOOTSTRAP_ITERATIONS = 2000


def _utc_now():
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stage_record(stage_dir, name, status, **extra):
    record = {"stage": name, "status": status, **extra}
    record["finished_utc"] = _utc_now()
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return record


def _run(argv, log_path):
    """Run argv, teeing combined output to log_path; raise on nonzero exit (fail-fast)."""
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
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


def _effective_config(config, stage_dir, source, output_dir):
    """Write a stage-local config with runtime-absolute dataset and checkpoint paths.

    Mirrors hf_jobs_run.sh: the committed config keeps its relative dataset path,
    while the executing process runs from /workspace. The mounted payload lives at
    ``source``, so the dataset is resolved there and checkpoints go to ``output_dir``.
    """
    data = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    datasets = data.get("dataset") or []
    if isinstance(datasets, str):
        datasets = [datasets]
    data["dataset"] = [str(path) if PurePosixPath(path).is_absolute()
                       else str(Path(source) / path).replace("\\", "/") for path in datasets]
    data["output_dir"] = str(output_dir)
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    target = stage_dir / "effective-training.yaml"
    target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return target


def _adapter_valid(adapter):
    adapter = Path(adapter)
    return (adapter / "adapter_config.json").is_file() or (adapter / "adapter_model.safetensors").is_file()


def _record(run_dir, name):
    path = Path(run_dir) / f"{name}.json"
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return record if record.get("status") == "passed" else None


@contextlib.contextmanager
def _gpu_sampler(csv_path):
    """Sample one GPU into telemetry's CSV shape; absence of nvidia-smi is not fatal."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = "timestamp,index,utilization.gpu,memory.used\n"
    handle = csv_path.open("w", encoding="utf-8", newline="")
    handle.write(header)
    handle.flush()
    process = None
    try:
        process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits", "-l", "1"],
            stdout=handle, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        process = None
    try:
        yield csv_path
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        handle.close()


def _find_trainer_state(root):
    candidates = sorted(Path(root).rglob("trainer_state.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def _load_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _prediction_ids(path):
    rows = [parse_json_object(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    ids = [row.get("id") for row in rows]
    if any(not isinstance(value, str) for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("prediction IDs must be unique strings")
    return set(ids)


def _evaluation_problems(source, evaluation_root):
    """Return every missing, misidentified or corrupt evaluation artifact; empty means complete."""
    source, evaluation_root = Path(source), Path(evaluation_root)
    problems = []
    for name, (dataset, prompts) in EVALUATIONS.items():
        dataset_path, prompt_path = source / dataset, source / prompts
        if not prompt_path.is_file():
            problems.append(f"{name}: missing prompts {prompt_path}")
            continue
        expected = {row["id"] for row in read_prompts(prompt_path)}
        for seed in SEEDS:
            for side in ("base", "lora"):
                prediction = evaluation_root / name / f"{side}-{seed}.jsonl"
                metadata = prediction.with_suffix(".metadata.json")
                if not prediction.is_file() or not metadata.is_file():
                    problems.append(f"{name}/{side}-{seed}: missing predictions or metadata")
                    continue
                try:
                    if _prediction_ids(prediction) != expected:
                        problems.append(f"{name}/{side}-{seed}: IDs do not match the frozen prompts")
                    recorded = parse_json_object(metadata.read_text(encoding="utf-8"))
                    if recorded.get("execution_state") != "executed" or recorded.get("predictions_sha256") != _hash(prediction):
                        problems.append(f"{name}/{side}-{seed}: metadata hash does not verify")
                    if side == "base" and recorded.get("adapter") is not None:
                        problems.append(f"{name}/{side}-{seed}: baseline is not adapter-free")
                    if side == "lora" and not recorded.get("adapter_sha256"):
                        problems.append(f"{name}/{side}-{seed}: adapter provenance is missing")
                except (ValueError, OSError) as exc:
                    problems.append(f"{name}/{side}-{seed}: unreadable artifact: {exc}")
        comparison = evaluation_root / f"{name}-comparison.json"
        if not comparison.is_file():
            problems.append(f"{name}: missing comparison report")
            continue
        try:
            report = json.loads(comparison.read_text(encoding="utf-8"))
            if len(report.get("pairs") or []) != len(SEEDS):
                problems.append(f"{name}: comparison does not contain {len(SEEDS)} paired reports")
            if not dataset_path.is_file() or report.get("dataset_sha256") != _hash(dataset_path):
                problems.append(f"{name}: comparison dataset hash does not match the frozen dataset")
        except (ValueError, OSError) as exc:
            problems.append(f"{name}: unreadable comparison: {exc}")
    return problems


def _wilson(correct, count, z=1.96):
    if count == 0:
        return None
    p = correct / count
    denominator = 1 + z * z / count
    centre = (p + z * z / (2 * count)) / denominator
    half = z * ((p * (1 - p) / count + z * z / (4 * count * count)) ** 0.5) / denominator
    return {"low": max(0.0, centre - half), "high": min(1.0, centre + half)}


def _paired_uncertainty(pairs):
    """Per-seed and cross-seed uncertainty for paired item outcomes.

    The three seeds are inference seeds on one trained adapter; they are not three
    independent training replicas and cannot measure training reproducibility.
    """
    per_seed = []
    for pair in pairs:
        items = pair.get("paired_items") or []
        base = [int(row["base_correct"]) for row in items]
        lora = [int(row["lora_correct"]) for row in items]
        seed = pair.get("seed")
        if not items:
            continue
        rng = random.Random(20261202 + int(seed or 0))
        deltas = []
        for _ in range(BOOTSTRAP_ITERATIONS):
            index = [rng.randrange(len(items)) for _ in range(len(items))]
            deltas.append(sum(lora[i] - base[i] for i in index) / len(items))
        deltas.sort()
        per_seed.append({
            "seed": seed, "count": len(items),
            "base_accuracy": sum(base) / len(base), "lora_accuracy": sum(lora) / len(lora),
            "delta": (sum(lora) - sum(base)) / len(base),
            "base_wilson_95": _wilson(sum(base), len(base)),
            "lora_wilson_95": _wilson(sum(lora), len(lora)),
            "paired_bootstrap_95": {"low": deltas[int(0.025 * len(deltas))],
                                    "high": deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))]},
            "mcnemar": {"base_only_correct": sum(
                            1 for base_ok, lora_ok in zip(base, lora, strict=True)
                            if base_ok and not lora_ok),
                        "lora_only_correct": sum(
                            1 for base_ok, lora_ok in zip(base, lora, strict=True)
                            if lora_ok and not base_ok)},
        })
    values = [row["delta"] for row in per_seed]
    return {"per_seed": per_seed, "seeds": len(per_seed),
            "mean_delta": statistics.mean(values) if values else None,
            "std_delta": statistics.stdev(values) if len(values) > 1 else None,
            "min_delta": min(values) if values else None,
            "max_delta": max(values) if values else None,
            "interpretation": "Inference-seed variation on one adapter; not independent training replication."}


def _evaluation_summary(evaluation_root):
    """Summarize compare.py's three-pair reports; each pair holds the full side reports."""
    summary = {}
    for name in EVALUATIONS:
        comparison = _load_json(Path(evaluation_root) / f"{name}-comparison.json")
        pairs = (comparison or {}).get("pairs") or []
        if not pairs:
            summary[name] = {"status": "missing"}
            continue

        def mean_accuracy(side, group, pairs=pairs):
            return {key: statistics.mean(pair[side][group][key]["accuracy"] for pair in pairs)
                    for key in pairs[0][side][group]}

        def mean_delta(group, pairs=pairs):
            return {key: statistics.mean(pair["accuracy_deltas"][group][key] for pair in pairs)
                    for key in pairs[0]["accuracy_deltas"][group]}

        lora = pairs[0]["lora"]
        base = pairs[0]["base"]
        summary[name] = {
            "status": "measured",
            "seeds": len(pairs),
            "base_accuracy": comparison["base_accuracy_mean"],
            "lora_accuracy": comparison["lora_accuracy_mean"],
            "accuracy_delta": comparison["accuracy_delta"],
            "domain_accuracy": mean_accuracy("lora", "domains"),
            "domain_delta": mean_delta("domains"),
            "difficulty_accuracy": mean_accuracy("lora", "difficulties"),
            "difficulty_delta": mean_delta("difficulties"),
            "answer_kind_accuracy": mean_accuracy("lora", "answer_kinds"),
            "invalid_assumptions": lora.get("invalid_assumptions"),
            "numeric_errors": lora.get("numeric_errors"),
            "base_numeric_errors": base.get("numeric_errors"),
            "uncertainty": _paired_uncertainty(pairs),
            "regressions": comparison.get("regression_detected"),
        }
    return summary


def _artifact_checksums(run_dir, exclude):
    run_dir = Path(run_dir)
    files = {}
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(run_dir).as_posix()
        if relative in exclude:
            continue
        data = path.read_bytes()
        files[relative] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return files


def run_pipeline(run_dir, source, cache_root, config, gpus=1, eval_batch=8, resume=False):
    """Execute the six stages in order; return a manifest of stage records. Any failure raises."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not Path(cache_root).is_dir():
        raise ValueError(f"model cache root missing: {cache_root}")
    smoke_root = run_dir / "smoke" / "checkpoints"
    sft_root = run_dir / "sft" / "checkpoints"
    smoke_root.mkdir(parents=True, exist_ok=True)
    sft_root.mkdir(parents=True, exist_ok=True)
    records = {}

    prior = _record(run_dir, "smoke") if resume else None
    smoke_adapter = Path(prior["adapter"]) if prior and prior.get("adapter") else None
    if prior and smoke_adapter is not None and _adapter_valid(smoke_adapter):
        records["smoke"] = prior
        records["smoke"]["resumed"] = True
    else:
        smoke_config = _effective_config(config, run_dir / "smoke", source, smoke_root)
        smoke_plan = build_plan(str(smoke_config), str(smoke_root), smoke=True, max_steps=2,
                                gpus=gpus, seed=20261202)
        _run(smoke_plan["argv"], run_dir / "smoke" / "console.log")
        smoke_adapter = _latest_checkpoint(smoke_root)
        if smoke_adapter is None or not _adapter_valid(smoke_adapter):
            raise RuntimeError("smoke stage saved no valid adapter checkpoint")
        records["smoke"] = _stage_record(run_dir, "smoke", "passed", argv=smoke_plan["argv"],
                                         adapter=str(smoke_adapter))

    # 2. Verify saved adapter and successful checkpoint reload (or trust a recorded reload).
    prior = _record(run_dir, "verify") if resume else None
    if prior and prior.get("adapter") and _adapter_valid(prior["adapter"]):
        records["verify"] = prior
        records["verify"]["resumed"] = True
        adapter = Path(prior["adapter"])
    else:
        adapter = Path(records["smoke"]["adapter"])
        if not adapter.is_dir() or not _adapter_valid(adapter):
            raise RuntimeError(f"smoke checkpoint lacks adapter files: {adapter}")
        reload_config = _effective_config(config, run_dir / "verify", source, smoke_root)
        reload_plan = build_plan(str(reload_config), str(smoke_root), resume_from=str(adapter),
                                 max_steps=3, gpus=gpus)
        _run(reload_plan["argv"], run_dir / "smoke" / "reload.log")
        records["verify"] = _stage_record(run_dir, "verify", "passed", adapter=str(adapter),
                                          reload_argv=reload_plan["argv"])

    # 3. Phase 2B SFT, recovering the newest checkpoint after an interrupted attempt.
    prior = _record(run_dir, "sft") if resume else None
    final_adapter = Path(prior["adapter"]) if prior and prior.get("adapter") else None
    if final_adapter is not None and _adapter_valid(final_adapter):
        records["sft"] = prior
        records["sft"]["resumed"] = True
        state = Path(prior["trainer_state"]) if prior.get("trainer_state") else _find_trainer_state(sft_root.parent)
    else:
        existing = _latest_checkpoint(sft_root)
        resume_from = str(existing) if existing is not None and _adapter_valid(existing) else None
        sft_config = _effective_config(config, run_dir / "sft", source, sft_root)
        sft_plan = build_plan(str(sft_config), str(sft_root), smoke=False, gpus=gpus, seed=20261202,
                              resume_from=resume_from)
        with _gpu_sampler(run_dir / "gpu.csv"):
            _run(sft_plan["argv"], run_dir / "sft" / "console.log")
        final_adapter = _latest_checkpoint(sft_root)
        if final_adapter is None or not _adapter_valid(Path(final_adapter)):
            raise RuntimeError("SFT stage saved no valid adapter checkpoint")
        state = _find_trainer_state(sft_root.parent)
        records["sft"] = _stage_record(run_dir, "sft", "passed", adapter=str(final_adapter),
                                       trainer_state=str(state) if state else None,
                                       resumed_from=resume_from)

    # 4. Persist checkpoints locally (already durable under /outputs) and optionally to a bucket.
    persist_log = persist_directory(final_adapter, f"hf://buckets/Eterniti/biohalora-runs/pipeline/{run_dir.name}/adapter",
                                    dry_run=os.environ.get("BIOHALORA_PERSIST_UPLOAD", "0") != "1")
    records["persist"] = _stage_record(run_dir, "persist", "passed", **persist_log)

    # 5. Baseline and adapter evaluation: identical prompts/decoding, resumable inference.
    evaluation_root = run_dir / "evaluation"
    evaluation_root.mkdir(parents=True, exist_ok=True)
    eval_path = run_dir / "evaluation.sh"
    prior = _record(run_dir, "evaluate") if resume else None
    if prior:
        problems = _evaluation_problems(source, evaluation_root)
        if problems:
            raise RuntimeError("recorded evaluation is incomplete: " + "; ".join(problems[:5]))
        records["evaluate"] = prior
        records["evaluate"]["resumed"] = True
    else:
        eval_script = build_script(str(final_adapter), str(evaluation_root))
        eval_script = eval_script.replace("python -m biohalora.prepare --check\n", "", 1)
        eval_script = eval_script.replace(
            "set -euo pipefail\n",
            f"set -euo pipefail\ncd {shlex.quote(str(source))}\n", 1)
        eval_path.write_text(eval_script, encoding="utf-8")
        _run(["bash", str(eval_path)], run_dir / "evaluation.log")
        problems = _evaluation_problems(source, evaluation_root)
        if problems:
            raise RuntimeError("evaluation is incomplete: " + "; ".join(problems[:5]))
        records["evaluate"] = _stage_record(run_dir, "evaluate", "passed", script=str(eval_path))

    # 6. Export predictions, scores, loss curve, telemetry, experiment summary and checksums.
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
    telemetry_record = None
    if state is not None:
        gpu_csv = run_dir / "gpu.csv"
        try:
            telemetry_record = telemetry.summarize(state, gpu_csv if gpu_csv.is_file() and
                                                   gpu_csv.stat().st_size > len(
                                                       "timestamp,index,utilization.gpu,memory.used\n")
                                                   else None)
            (run_dir / "telemetry.json").write_text(
                json.dumps(telemetry_record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            export["telemetry"] = str(run_dir / "telemetry.json")
        except (ValueError, OSError) as exc:
            export["telemetry_error"] = str(exc)
    summary = {
        "project": "BioHaloRa", "generated_utc": _utc_now(), "run_dir": str(run_dir),
        "model": MODEL, "adapter": str(final_adapter), "pipeline_order": list(STAGES),
        "stage_status": {name: records[name]["status"] for name in records},
        "evaluation": _evaluation_summary(evaluation_root),
        "training": telemetry_record,
        "seeds": {"inference_seeds": list(SEEDS), "independent_training_replicas": 1,
                  "note": "Three inference seeds on one trained adapter; they do not measure "
                          "independent training replication."},
        "artifacts": export,
    }
    summary_path = run_dir / "experiment-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    checksums = {"project": "BioHaloRa", "generated_utc": _utc_now(), "run_dir": str(run_dir),
                 "files": _artifact_checksums(run_dir, {"checksums.json"})}
    checksum_path = run_dir / "checksums.json"
    checksum_path.write_text(json.dumps(checksums, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    export["experiment_summary"] = str(summary_path)
    export["checksums"] = str(checksum_path)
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
    parser.add_argument("--resume", action="store_true",
                        help="Reuse completed stages and the newest SFT checkpoint in this run directory")
    args = parser.parse_args()
    manifest = run_pipeline(args.run_dir, args.source, args.cache_root, args.config,
                            args.gpus, args.eval_batch, args.resume)
    sys.stdout.write(json.dumps({s: manifest["stages"][s]["status"] for s in STAGES}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
