"""BioHaloRa dataset figures and provenance-checked measured experiment plots."""

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

try:
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
except ImportError:
    matplotlib = None

from biohalora.compare import compare_runs, read_jsonl
from biohalora.experiment import EVALUATIONS, SEEDS
from biohalora.verify import parse_json_object

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "phase2a_train": ("Phase 2A train", "biohalora/data/train.jsonl"),
    "frozen": ("Frozen science", EVALUATIONS["frozen"][0]),
    "train": ("Phase 2B train", "biohalora/data/phase2b/train.jsonl"),
    "challenge": ("Science challenge", EVALUATIONS["challenge"][0]),
    "regression": ("General regression", EVALUATIONS["regression"][0]),
}
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#767676")
LEVELS = ("basic", "intermediate", "advanced", "unclassified")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_datasets(root=ROOT):
    """Validate every frozen export against its manifest before reading rows."""
    root = Path(root)
    for relative in ("biohalora/data", "biohalora/data/phase2b"):
        directory = root / relative
        manifest = parse_json_object((directory / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["sha256"].items():
            if digest(directory / name) != expected:
                raise ValueError(f"Frozen artifact changed: {relative}/{name}")
    return {name: read_jsonl(root / path) for name, (_, path) in SPLITS.items()}


def summarize(datasets):
    return {
        name: {"count": len(rows),
               "domains": dict(sorted(Counter(r["domain"] for r in rows).items())),
               "difficulties": dict(sorted(Counter(r.get("difficulty", "unclassified") for r in rows).items())),
               "answer_kinds": dict(sorted(Counter(r.get("answer_kind", "numeric") for r in rows).items()))}
        for name, rows in datasets.items()
    }


def _figure(title, ylabel, width=8.2):
    if matplotlib is None:
        raise RuntimeError("Figure rendering requires Matplotlib; no packages are installed automatically")
    fig = Figure(figsize=(width, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_title("BioHaloRa | " + title, loc="left", pad=16)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
    return fig, ax


def _labels(ax, labels):
    ax.set_xticks(range(len(labels)), [label.replace("_", "\n") for label in labels])


def plot_composition(summary):
    fig, ax = _figure("Dataset composition", "Examples")
    bars = ax.bar(range(len(summary)), [v["count"] for v in summary.values()], color=COLORS)
    ax.bar_label(bars, padding=3)
    _labels(ax, [SPLITS[name][0].replace(" ", "\n") for name in summary])
    ax.set_ylim(0, max(v["count"] for v in summary.values()) * 1.17)
    fig.supxlabel("Distinct exports; Phase 2A is preserved and is not appended to Phase 2B training.", fontsize=9)
    return fig


def plot_domain_balance(summary):
    fig, ax = _figure("Scientific domain balance", "Examples")
    names = [name for name in summary if name != "regression"]
    domains = sorted(summary["train"]["domains"])
    for index, name in enumerate(names):
        ax.bar([x + (index - 1.5) * 0.19 for x in range(len(domains))],
               [summary[name]["domains"].get(d, 0) for d in domains], width=0.19,
               color=COLORS[index], label=SPLITS[name][0])
    _labels(ax, domains)
    ax.legend(frameon=False, ncol=2)
    ax.set_ylim(0, 520)
    fig.supxlabel("General regression covers four separate reasoning categories (25 examples each).", fontsize=9)
    return fig


def plot_difficulty(summary):
    fig, ax = _figure("Difficulty distribution", "Share of examples (%)")
    bottoms = [0] * len(summary)
    for index, level in enumerate(LEVELS):
        values = [s["difficulties"].get(level, 0) for s in summary.values()]
        fractions = [100 * value / s["count"] for value, s in zip(values, summary.values(), strict=True)]
        bars = ax.bar(range(len(summary)), fractions, bottom=bottoms, label=level, color=COLORS[index])
        ax.bar_label(bars, labels=[str(v) if v else "" for v in values], label_type="center", fontsize=8)
        bottoms = [a + b for a, b in zip(bottoms, fractions, strict=True)]
    _labels(ax, [SPLITS[name][0].replace(" ", "\n") for name in summary])
    ax.legend(frameon=False, ncol=2)
    ax.set_ylim(0, max(bottoms) * 1.25)
    fig.supxlabel("Segment labels: counts. Difficulty is assigned by problem design, not model performance.\n"
                  "Phase 2A examples have no difficulty label and remain unclassified.", fontsize=9)
    return fig


def plot_invalid_coverage(datasets):
    fig, ax = _figure("Invalid-assumption coverage", "Invalid reference answers (%)")
    names = ("train", "challenge")
    domains = sorted({r["domain"] for r in datasets["train"]})
    for index, name in enumerate(names):
        selected = [[r for r in datasets[name] if r["domain"] == domain] for domain in domains]
        counts = [sum(r.get("answer_kind") == "invalid" for r in rows) for rows in selected]
        bars = ax.bar([x + (index - 0.5) * 0.35 for x in range(len(domains))],
                      [100 * count / len(rows) for count, rows in zip(counts, selected, strict=True)],
                      width=0.35, color=COLORS[index], label=SPLITS[name][0])
        ax.bar_label(bars, labels=[f"{count}/{len(rows)}" for count, rows in zip(counts, selected, strict=True)],
                     padding=3, fontsize=9)
    _labels(ax, domains)
    ax.set_ylim(0, 40)
    ax.legend(frameon=False)
    fig.supxlabel("Invalid scientific assumptions are reference labels, not malformed model answers.\n"
                  "Phase 2A and general regression contain no invalid-assumption reference items.", fontsize=9)
    return fig


def load_comparisons(experiment_root, root=ROOT):
    """Recompute saved reports from complete, hash-checked executed inference artifacts."""
    reports, sources = {}, {}
    if experiment_root is None:
        return reports, sources
    experiment_root, root = Path(experiment_root), Path(root)
    if not experiment_root.is_dir():
        raise ValueError("Experiment directory does not exist")
    for name, (dataset, prompts) in EVALUATIONS.items():
        report_path = experiment_root / f"{name}-comparison.json"
        paths = {side: [experiment_root / name / f"{side}-{seed}.jsonl" for seed in SEEDS]
                 for side in ("base", "lora")}
        inputs = [report_path, *paths["base"], *paths["lora"]]
        inputs += [p.with_suffix(".metadata.json") for p in [*paths["base"], *paths["lora"]]]
        if not any(p.exists() for p in inputs):
            continue
        if not all(p.is_file() for p in inputs):
            raise ValueError(f"Incomplete measured artifact bundle: {name}")
        actual = compare_runs(root / dataset, root / prompts, paths["base"], paths["lora"])
        if tuple(pair["seed"] for pair in actual["pairs"]) != SEEDS:
            raise ValueError("Inference metadata seeds differ from the experimental protocol")
        stored = parse_json_object(report_path.read_text(encoding="utf-8"))
        if actual != stored:
            raise ValueError(f"Saved report differs from recomputed predictions: {name}")
        reports[name] = actual
        sources.update({str(p.relative_to(experiment_root)): digest(p) for p in inputs})
    return reports, sources


def _paired_bars(title, labels, base, lora):
    fig, ax = _figure(title, "Accuracy (%)")
    bounds = [0, 100]
    for side, values, color, offset in (("Base", base, COLORS[0], -0.18), ("LoRA", lora, COLORS[1], 0.18)):
        positions = [x + offset for x in range(len(labels))]
        means = [100 * statistics.mean(v) for v in values]
        deviations = [100 * statistics.stdev(v) for v in values]
        bounds.extend(mean + sign * sd for mean, sd in zip(means, deviations, strict=True) for sign in (-1, 1))
        ax.bar(positions, means, width=0.35, yerr=deviations, capsize=3, color=color, label=side)
        for x, group in zip(positions, values, strict=True):
            ax.scatter([x] * len(group), [100 * v for v in group], color="black", s=13, zorder=3)
    _labels(ax, labels)
    ax.set_ylim(min(bounds) - 4, max(bounds) + 10)
    ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
    ax.axhline(100, color="black", linewidth=0.5, linestyle=":")
    ax.legend(frameon=False)
    fig.supxlabel("Dots: three paired inference seeds on one adapter; bars: mean; error bars: sample SD.\n"
                  "SD may extend beyond accuracy bounds (dotted); it is not a confidence interval.", fontsize=9)
    return fig


def plot_accuracy(reports):
    return _paired_bars("Base versus LoRA", list(reports),
                        [[p["base"]["overall"]["accuracy"] for p in r["pairs"]] for r in reports.values()],
                        [[p["lora"]["overall"]["accuracy"] for p in r["pairs"]] for r in reports.values()])


def plot_group_performance(report, group, title):
    keys = sorted(report["pairs"][0]["base"][group])
    return _paired_bars(title, keys,
                        [[p["base"][group][key]["accuracy"] for p in report["pairs"]] for key in keys],
                        [[p["lora"][group][key]["accuracy"] for p in report["pairs"]] for key in keys])


def plot_error_taxonomy(report, name):
    counts = {side: Counter(r["reason"] for p in report["pairs"] for r in p[side]["per_example"]
                            if not r["correct"]) for side in ("base", "lora")}
    reasons = sorted(set(counts["base"]) | set(counts["lora"]))
    fig, ax = _figure(f"{name}: verifier error taxonomy", "Errors across three seeds", width=10)
    if not reasons:
        ax.text(0.5, 0.5, "No errors in the supplied measured runs", transform=ax.transAxes, ha="center")
    else:
        for i, side in enumerate(counts):
            ax.bar([x + (i - 0.5) * 0.35 for x in range(len(reasons))],
                   [counts[side][reason] for reason in reasons], width=0.35, color=COLORS[i], label=side)
        _labels(ax, reasons)
        ax.legend(frameon=False)
    fig.supxlabel("Verifier categories describe answer failures; they do not identify cognitive causes.", fontsize=9)
    return fig


def plot_seed_uncertainty(reports):
    fig, ax = _figure("Three-seed paired variation", "LoRA minus base (percentage points)")
    for x, report in enumerate(reports.values()):
        values = [100 * p["overall_accuracy_delta"] for p in report["pairs"]]
        ax.errorbar(x, statistics.mean(values), yerr=statistics.stdev(values), fmt="o", color=COLORS[0], capsize=5)
        ax.scatter([x - 0.09, x, x + 0.09], values, color=COLORS[1], s=20, zorder=3)
    ax.axhline(0, color="black", linewidth=0.8)
    _labels(ax, list(reports))
    fig.supxlabel("Three paired inference seeds; mean +/- sample SD of paired deltas.\n"
                  "Descriptive spread only; no confidence interval or significance claim.", fontsize=9)
    return fig


def plot_retention(report):
    return plot_group_performance(report, "domains", "General reasoning retention")


def load_telemetry(training_state=None, gpu_csv=None, run_metadata=None):
    """Require recorded execution provenance and finite, ordered telemetry."""
    if training_state is None and gpu_csv is None:
        return None, None, {}
    if run_metadata is None:
        raise ValueError("Telemetry requires --run-metadata from the executed run")
    meta = parse_json_object(Path(run_metadata).read_text(encoding="utf-8"))
    if (meta.get("project") != "BioHaloRa" or meta.get("execution_state") != "executed"
            or meta.get("hardware") not in {"H100", "H200"} or meta.get("halo_version") != "1.3.0"):
        raise ValueError("Telemetry metadata must identify an executed BioHaloRa Halo 1.3.0 H100/H200 run")
    sources = {"run_metadata": digest(run_metadata)}
    loss, gpu = None, None
    if training_state is not None:
        if meta.get("trainer_state_sha256") != digest(training_state):
            raise ValueError("Training state hash does not match recorded metadata")
        state = parse_json_object(Path(training_state).read_text(encoding="utf-8"))
        loss = [(r["step"], r["loss"]) for r in state["log_history"] if "loss" in r]
        if not loss or any(type(step) is not int or step < 0 or type(value) not in (int, float)
                           or not -float("inf") < value < float("inf") or value < 0 for step, value in loss):
            raise ValueError("Training loss must contain finite nonnegative observations and integer steps")
        if any(a[0] >= b[0] for a, b in zip(loss, loss[1:], strict=False)):
            raise ValueError("Training steps must increase; split resumed runs into separate artifacts")
        sources["trainer_state"] = digest(training_state)
    if gpu_csv is not None:
        if meta.get("gpu_csv_sha256") != digest(gpu_csv):
            raise ValueError("GPU CSV hash does not match recorded metadata")
        with Path(gpu_csv).open(encoding="utf-8", newline="") as handle:
            rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(handle)]
        gpu = []
        start = None
        for row in rows:
            timestamp = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
            start = timestamp if start is None else start
            elapsed = (timestamp - start).total_seconds()
            utilization = float(row["utilization.gpu [%]"])
            memory = float(row["memory.used [MiB]"])
            if row["index"] != "0" or not 0 <= utilization <= 100 or not 0 <= memory < float("inf"):
                raise ValueError("GPU samples require device 0, finite utilization 0..100 and nonnegative memory")
            if gpu and elapsed <= gpu[-1][0]:
                raise ValueError("GPU timestamps must strictly increase")
            gpu.append((elapsed, utilization, memory))
        if not gpu:
            raise ValueError("GPU CSV has no measured samples")
        sources["gpu_csv"] = digest(gpu_csv)
    return loss, gpu, sources


def plot_training_loss(loss):
    fig, ax = _figure("Measured training loss", "Logged training loss")
    ax.plot([r[0] for r in loss], [r[1] for r in loss], color=COLORS[0], linewidth=1.4)
    ax.set_xlabel("Optimizer step")
    fig.supxlabel("Raw trainer log observations; no smoothing or validation-loss substitution.", fontsize=9)
    return fig


def plot_gpu_utilization(gpu):
    fig, ax = _figure("Measured GPU telemetry", "GPU utilization (%)")
    ax.plot([r[0] for r in gpu], [r[1] for r in gpu], color=COLORS[0], label="GPU utilization")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Elapsed seconds")
    memory = ax.twinx()
    memory.plot([r[0] for r in gpu], [r[2] / 1024 for r in gpu], color=COLORS[1], label="Memory used")
    memory.set_ylabel("Memory used (GiB)")
    memory.set_ylim(bottom=0)
    memory.spines["top"].set_visible(False)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, frameon=False)
    return fig


def render(fig):
    """Return deterministic PNG (300 dpi) and vector SVG bytes in one environment."""
    outputs = {}
    for fmt in ("png", "svg"):
        stream = io.BytesIO()
        metadata = {"Software": "BioHaloRa"} if fmt == "png" else {"Date": None, "Creator": "BioHaloRa"}
        fig.savefig(stream, format=fmt, dpi=300, metadata=metadata)
        content = stream.getvalue()
        if fmt == "svg":
            content = b"\n".join(line.rstrip() for line in content.splitlines()) + b"\n"
        outputs[fmt] = content
    fig.clear()
    return outputs


def generate(output, experiment_root=None, training_state=None, gpu_csv=None, run_metadata=None, root=ROOT):
    """Render real artifacts only; refuse overwrite of any differing existing file."""
    output = Path(output)
    data = (Path(root) / "biohalora/data").resolve()
    if output.resolve() == data or data in output.resolve().parents:
        raise ValueError("Figure output must be outside frozen data directories")
    datasets = load_datasets(root)
    summary = summarize(datasets)
    reports, experiment_sources = load_comparisons(experiment_root, root)
    loss, gpu, telemetry_sources = load_telemetry(training_state, gpu_csv, run_metadata)
    if matplotlib is None:
        raise RuntimeError("Matplotlib is required for PNG/SVG export")
    files = {}
    style = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 13,
             "svg.fonttype": "none", "svg.hashsalt": "BioHaloRa", "savefig.facecolor": "white"}
    with matplotlib.rc_context(style):
        figures = {"dataset_composition": plot_composition(summary), "domain_balance": plot_domain_balance(summary),
                   "difficulty_distribution": plot_difficulty(summary), "invalid_assumption_coverage": plot_invalid_coverage(datasets)}
        if reports:
            figures["base_vs_lora_accuracy"] = plot_accuracy(reports)
            figures["three_seed_uncertainty"] = plot_seed_uncertainty(reports)
            for name, report in reports.items():
                figures[f"{name}_domain_performance"] = plot_group_performance(report, "domains", f"{name}: domain accuracy")
                figures[f"{name}_difficulty_performance"] = plot_group_performance(report, "difficulties", f"{name}: difficulty accuracy")
                figures[f"{name}_error_taxonomy"] = plot_error_taxonomy(report, name)
            if "regression" in reports:
                figures["general_reasoning_retention"] = plot_retention(reports["regression"])
        if loss is not None:
            figures["training_loss"] = plot_training_loss(loss)
        if gpu is not None:
            figures["gpu_utilization"] = plot_gpu_utilization(gpu)
        for name, figure in figures.items():
            files.update({f"{name}.{fmt}": content for fmt, content in render(figure).items()})
    manifest = {
        "project": "BioHaloRa", "dataset_summary": summary,
        "sources": {path: digest(Path(root) / path) for _, path in SPLITS.values()},
        "experiment_sources": experiment_sources, "telemetry_sources": telemetry_sources,
        "measured_evaluations": sorted(reports),
        "unavailable": [name for name in EVALUATIONS if name not in reports]
                       + ([] if loss is not None else ["training_loss"]) + ([] if gpu is not None else ["gpu_utilization"]),
        "rendering": {"matplotlib": matplotlib.__version__, "dpi": 300, "font": "DejaVu Sans",
                      "python": sys.version.split()[0],
                      "numpy": importlib.metadata.version("numpy"), "pillow": importlib.metadata.version("Pillow"),
                      "module_sha256": digest(__file__), "seed_uncertainty": "sample SD; three inference seeds on one adapter"},
        "figures": {name: hashlib.sha256(content).hexdigest() for name, content in sorted(files.items())},
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    for name, content in files.items():
        target = output / name
        if target.exists() and target.read_bytes() != content:
            raise ValueError(f"Refusing to replace differing artifact: {target}; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (output / name).write_bytes(content)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("biohalora/figures"))
    parser.add_argument("--experiment-root", type=Path)
    parser.add_argument("--training-state", type=Path)
    parser.add_argument("--gpu-csv", type=Path)
    parser.add_argument("--run-metadata", type=Path)
    args = parser.parse_args()
    manifest = generate(args.output, args.experiment_root, args.training_state, args.gpu_csv, args.run_metadata)
    sys.stdout.write(json.dumps({"figures": len(manifest["figures"]), "unavailable": manifest["unavailable"]}) + "\n")


if __name__ == "__main__":
    main()
