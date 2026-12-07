"""Render Phase 5 figures from measured pipeline-006/007 evidence only."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "figures"
DATASETS = ("frozen", "challenge", "regression")
LABELS = {"frozen": "Frozen scientific", "challenge": "Scientific challenge",
          "regression": "General reasoning"}


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)


def write_comparison(v1, v2):
    """Export headline and full Base/V1/V2 metrics directly from persisted summaries."""
    rows = ["dataset,base,v1,v2,v1_delta,v2_delta,v1_unc_mean,v1_unc_sd,v2_unc_mean,v2_unc_sd"]
    full = {}
    for dataset in DATASETS:
        a, b = v1["evaluation"][dataset], v2["evaluation"][dataset]
        u1, u2 = a["uncertainty"], b["uncertainty"]
        rows.append(",".join(str(x) for x in (
            dataset, b["base_accuracy"], a["lora_accuracy"], b["lora_accuracy"],
            a["accuracy_delta"], b["accuracy_delta"], u1["mean_delta"], u1["std_delta"],
            u2["mean_delta"], u2["std_delta"])))
        full[dataset] = {
            "base_accuracy": b["base_accuracy"], "v1_accuracy": a["lora_accuracy"],
            "v2_accuracy": b["lora_accuracy"], "v1_delta": a["accuracy_delta"],
            "v2_delta": b["accuracy_delta"], "v1_uncertainty": u1, "v2_uncertainty": u2,
            "v1_domain_accuracy": a["domain_accuracy"], "v1_domain_delta": a["domain_delta"],
            "v2_domain_accuracy": b["domain_accuracy"], "v2_domain_delta": b["domain_delta"],
            "base_domain_accuracy": {k: v - b["domain_delta"][k]
                                     for k, v in b["domain_accuracy"].items()},
            "base_numeric_errors": b.get("base_numeric_errors"),
            "v1_numeric_errors": a.get("numeric_errors"), "v2_numeric_errors": b.get("numeric_errors"),
            "v1_invalid_assumptions": a.get("invalid_assumptions"),
            "v2_invalid_assumptions": b.get("invalid_assumptions"),
        }
    (RESULTS / "comparison-table.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (RESULTS / "comparison.json").write_text(json.dumps(
        {"project": "BioHaloRa", "source": "pipeline-006-summary.json and pipeline-007-summary.json",
         "datasets": full}, indent=2) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    v1, v2 = load("pipeline-006-summary.json"), load("pipeline-007-summary.json")
    t1, t2 = load("pipeline-006-telemetry.json"), load("pipeline-007-telemetry.json")
    failures = load("failure-summary.json")

    x = np.arange(len(DATASETS))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, (name, summary) in zip((-width, 0, width), (("Base", v2), ("V1", v1), ("V2", v2)), strict=True):
        values = [summary["evaluation"][d]["base_accuracy" if name == "Base" else "lora_accuracy"]
                  for d in DATASETS]
        ax.bar(x + offset, values, width, label=name)
    ax.set_xticks(x, [LABELS[d] for d in DATASETS])
    ax.set_ylabel("Accuracy")
    ax.set_title("Base, V1 and V2 paired accuracy")
    ax.legend()
    save(fig, "phase5_performance_comparison")

    domains = sorted({d for ds in v2["evaluation"].values() for d in ds["domain_delta"]})
    matrix = np.full((len(DATASETS), len(domains)), np.nan)
    for i, ds in enumerate(DATASETS):
        for j, domain in enumerate(domains):
            matrix[i, j] = v2["evaluation"][ds]["domain_delta"].get(domain, np.nan)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-0.25, vmax=0.25, aspect="auto")
    ax.set_xticks(range(len(domains)), [d.replace("_", " ") for d in domains], rotation=35, ha="right")
    ax.set_yticks(range(len(DATASETS)), [LABELS[d] for d in DATASETS])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="V2 accuracy delta vs base")
    ax.set_title("V2 domain-level deltas")
    save(fig, "phase5_domain_heatmap")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([r["step"] for r in t1["loss_history"]], [r["loss"] for r in t1["loss_history"]], label="V1", linewidth=1)
    ax.plot([r["step"] for r in t2["loss_history"]], [r["loss"] for r in t2["loss_history"]], label="V2", linewidth=1)
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Training loss")
    ax.set_title("Supervised fine-tuning loss")
    ax.legend()
    save(fig, "phase5_learning_curves")

    cats = sorted({c for model in ("v1", "v2") for ds in DATASETS for c in failures[f"{model}-{ds}"]["categories"]})
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.38
    for offset, model in ((-width / 2, "v1"), (width / 2, "v2")):
        values = [sum(failures[f"{model}-{ds}"]["categories"].get(c, 0) for ds in DATASETS) for c in cats]
        ax.bar(np.arange(len(cats)) + offset, values, width, label=model.upper())
    ax.set_xticks(range(len(cats)), [c.replace("_", " ") for c in cats], rotation=35, ha="right")
    ax.set_ylabel("Items (three seed-1 sets)")
    ax.set_title("Failure modes: V1 versus V2")
    ax.legend()
    save(fig, "phase5_failure_modes")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, (name, summary) in zip((-width, 0, width), (("Base", v2), ("V1", v1), ("V2", v2)), strict=True):
        key = "base_numeric_errors" if name == "Base" else "numeric_errors"
        values = [((summary["evaluation"][d].get(key) or {}).get("absolute") or {}).get("mean", 0)
                  for d in DATASETS]
        ax.bar(x + offset, values, width, label=name)
    ax.set_yscale("symlog")
    ax.set_xticks(x, [LABELS[d] for d in DATASETS])
    ax.set_ylabel("Mean absolute numeric error (symlog)")
    ax.set_title("Numerical error by dataset")
    ax.legend()
    save(fig, "phase5_numeric_error")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = ["Peak memory (GiB)", "Mean GPU util (%)", "Runtime (min)"]
    v1_values = [t1["gpu"]["peak_memory_gib"], t1["gpu"]["mean_utilization_pct"], 2324 / 60]
    v2_values = [t2["gpu"]["peak_memory_gib"], t2["gpu"]["mean_utilization_pct"], 5397 / 60]
    pos = np.arange(3)
    ax.bar(pos - 0.18, v1_values, 0.36, label="V1")
    ax.bar(pos + 0.18, v2_values, 0.36, label="V2")
    ax.set_xticks(pos, names)
    ax.set_title("GPU efficiency and resource use")
    ax.legend()
    save(fig, "phase5_gpu_efficiency")

    write_comparison(v1, v2)
    sources = {}
    for path in sorted(RESULTS.glob("*.json")):
        sources[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "phase5_manifest.json").write_text(json.dumps(
        {"project": "BioHaloRa", "generated_from": sources}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
