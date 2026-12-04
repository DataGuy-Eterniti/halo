"""Training telemetry: parse Halo trainer_state.json and optional GPU CSV into structured logs."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def training_curve(trainer_state):
    """Return the loss history from a Halo trainer_state.json, without smoothing or imputation."""
    state = json.loads(Path(trainer_state).read_text(encoding="utf-8"))
    history = state.get("log_history")
    if not isinstance(history, list) or not history:
        raise ValueError("trainer_state.json has no log_history")
    points = []
    for entry in history:
        if not isinstance(entry, dict):
            raise ValueError("log_history entries must be objects")
        loss, step = entry.get("loss"), entry.get("step")
        if loss is None:
            continue
        if not _finite(loss) or loss < 0:
            raise ValueError("Training loss must be finite and nonnegative")
        if not isinstance(step, int) or step < 0:
            raise ValueError("Training step must be a nonnegative integer")
        points.append({"step": step, "loss": float(loss)})
    if not points:
        raise ValueError("trainer_state.json carries no loss observations")
    steps = [p["step"] for p in points]
    if steps != sorted(steps):
        raise ValueError("Training steps must be nondecreasing")
    return points


def gpu_samples(gpu_csv):
    """Parse an nvidia-smi CSV of timestamp,index,utilization.gpu,memory.used into typed samples."""
    rows = list(csv.DictReader(Path(gpu_csv).read_text(encoding="utf-8").splitlines()))
    if not rows:
        raise ValueError("GPU CSV is empty")
    required = {"timestamp", "index", "utilization.gpu", "memory.used"}
    if not required.issubset(rows[0]):
        raise ValueError("GPU CSV lacks timestamp,index,utilization.gpu,memory.used headers")
    samples, last = [], None
    for row in rows:
        try:
            index = int(row["index"])
            util = float(row["utilization.gpu"])
            mem_mib = float(row["memory.used"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unparseable GPU row: {row}") from exc
        if index != 0:
            raise ValueError("GPU CSV must contain only index 0")
        if not _finite(util) or not 0 <= util <= 100:
            raise ValueError("GPU utilization must be a percentage in [0, 100]")
        if not _finite(mem_mib) or mem_mib < 0:
            raise ValueError("GPU memory must be nonnegative MiB")
        if last is not None and row["timestamp"] <= last:
            raise ValueError("GPU timestamps must strictly increase")
        last = row["timestamp"]
        samples.append({"timestamp": row["timestamp"], "utilization_pct": util,
                        "memory_gib": mem_mib / 1024.0})
    return samples


def throughput(trainer_state):
    """Derive steps/sec and samples/sec from the trainer state run counters when present."""
    state = json.loads(Path(trainer_state).read_text(encoding="utf-8"))
    metrics = state.get("metrics") or {}
    runtime = state.get("train_runtime")
    result = {"global_step": state.get("global_step"), "epoch": state.get("epoch")}
    if _finite(runtime) and runtime > 0 and isinstance(state.get("global_step"), int):
        result["runtime_seconds"] = float(runtime)
        result["steps_per_second"] = state["global_step"] / float(runtime)
    if _finite(metrics.get("train_samples_per_second")):
        result["samples_per_second"] = float(metrics["train_samples_per_second"])
    if _finite(metrics.get("train_loss")):
        result["final_train_loss"] = float(metrics["train_loss"])
    return result


def summarize(trainer_state, gpu_csv=None):
    """Combine loss curve, throughput and (optional) GPU samples into one telemetry record."""
    curve = training_curve(trainer_state)
    record = {"project": "BioHaloRa", "loss_history": curve, "throughput": throughput(trainer_state),
              "loss_observations": len(curve),
              "first_loss": curve[0]["loss"], "last_loss": curve[-1]["loss"]}
    if gpu_csv is not None:
        samples = gpu_samples(gpu_csv)
        record["gpu"] = {"samples": len(samples),
                         "peak_memory_gib": max(s["memory_gib"] for s in samples),
                         "mean_utilization_pct": sum(s["utilization_pct"] for s in samples) / len(samples)}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-state", type=Path, required=True)
    parser.add_argument("--gpu-csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.trainer_state, args.gpu_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({k: report[k] for k in ("first_loss", "last_loss", "loss_observations")},
                                sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
