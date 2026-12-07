"""BioHaloRa scientific workspace: verifier-first demo for Hugging Face Spaces."""

import json
import os
import tempfile
from pathlib import Path

import gradio as gr

from biohalora.assistant import report

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ["acid_base", "enzyme_kinetics", "metabolic_stoichiometry",
           "molecular_formula", "thermodynamics"]
EXAMPLE = ("family=competitive_inhibition vmax=31 km=85 substrate=22 "
           "inhibitor=15.5 ki=25")
DISCLAIMER = (
    "The deterministic verifier computes from the explicit parameters you enter. "
    "No benchmark answers are retrieved. Live base/adapter comparison appears only "
    "when a public model endpoint or local BIOHALORA_ADAPTER is configured; "
    "otherwise it is explicitly marked unavailable."
)


def run(question, domain):
    try:
        payload = json.loads(report(question, domain, os.environ.get("BIOHALORA_ADAPTER")))
    except Exception as exc:  # surface validation/abstention, never invent an answer
        return f"Abstained: {exc}", "", "Not verified", "", None
    answer = payload["answer"]
    status = "PASS: independent reference computed an answer"
    if answer.get("status") == "invalid":
        status = f"INVALID-ASSUMPTION DECISION: {answer.get('reason')}"
    model = payload["model"]
    if model.get("status") == "live":
        model_text = model["response"]
    else:
        model_text = f"Live model unavailable: {model.get('reason')}"
    trace = json.dumps({"family": payload["family"], "parameters": payload["parameters"],
                        "independent_answer": answer, "verification": payload["verification"]},
                       indent=2)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2))
        path = handle.name
    return trace, model_text, status, DISCLAIMER, path


def dashboard():
    rows = ["| Dataset | Base | V1 | V2 |", "|---|---:|---:|---:|"]
    path = ROOT / "research/results/comparison-table.csv"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            dataset, base, v1, v2, *_ = line.split(",")
            rows.append(f"| {dataset} | {float(base):.2%} | {float(v1):.2%} | {float(v2):.2%} |")
    confirm = ROOT / "research/results/confirmatory-summary.json"
    text = "\n".join(rows)
    if confirm.is_file():
        data = json.loads(confirm.read_text(encoding="utf-8"))
        text += (f"\n\n**Confirmatory set (100 items, 3 inference seeds):** base "
                 f"{data['base_accuracy_mean']:.2%} vs V2 {data['lora_accuracy_mean']:.2%}; "
                 f"delta {data['accuracy_delta']:+.2%}. Exploratory/confirmatory wording follows the "
                 "frozen preregistration; three seeds are not independent training replicas.")
    return text


with gr.Blocks(title="BioHaloRa") as demo:
    gr.Markdown("# BioHaloRa\n### Post-training small language models for verifiable biochemical reasoning")
    with gr.Row():
        domain = gr.Dropdown(DOMAINS, value="enzyme_kinetics", label="Scientific domain")
    question = gr.Textbox(lines=7, value=EXAMPLE, label="Problem (explicit parameters as key=value)")
    with gr.Row():
        button = gr.Button("Run verified calculation", variant="primary")
    with gr.Row():
        trace = gr.Code(label="Equation / parameter trace", language="json")
        model = gr.Textbox(label="Base / BioHaloRa model response (live only)", lines=6)
    with gr.Row():
        status = gr.Textbox(label="Scientific verification status")
        notes = gr.Textbox(label="Assumptions and limitations", lines=5)
    download = gr.File(label="Download report")
    gr.Markdown("## Experimental results dashboard")
    results = gr.Markdown(dashboard())
    gr.Markdown("## Provenance\nHalo 1.3.0 immutable image; Qwen3-4B-Instruct-2507 revision "
                "`cdbee75f17c01a7cc42f958dc650907174af0554`; frozen datasets and adapter "
                "checksums are in the submission package. Live inference is distinguished from "
                "cached experimental results.")
    button.click(run, [question, domain], [trace, model, status, notes, download])
    demo.load(dashboard, outputs=results)

if __name__ == "__main__":
    demo.launch()
