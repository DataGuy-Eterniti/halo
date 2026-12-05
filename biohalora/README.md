# BioHaloRa

**Post-training small language models for verifiable biochemical reasoning.**

Research hypothesis: scientifically validated supervision and deterministic reward
functions can improve biochemical reasoning in small language models while
preserving general reasoning capabilities. This is a hypothesis, not a measured
result. Phase 2A implements the data and scoring infrastructure; no model has
been trained or evaluated.

## Architecture

- Model: `Qwen/Qwen3-4B-Instruct-2507`; competition track: `ft-hf`.
  Model revision: `cdbee75f17c01a7cc42f958dc650907174af0554`, verified from
  the [public Hub metadata](https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507).
- Framework: Halo / whitehalo **1.3.0**, BF16 LoRA SFT; optional GRPO later.
- Target: one remote H100/H200 for SFT. Online GRPO additionally needs a separate
  rollout GPU and Halo's pinned inference-server image.
- `generate.py`: standard-library equation-based generators and frozen artifacts.
- `verify.py`: strict answer parsing, dimensional conversion, numerical comparison
  and elemental-conservation checks; a binary reward interface for later RL.
- `evaluate.py`: inference-independent JSONL scoring for base, LoRA or GRPO models.
- `configs/sft_lora.yaml`: adaptation of Halo's official Qwen3-4B LoRA recipe.
- `validate_config.py`: source-backed static configuration checks, with optional
  installed Halo schema inspection inside the pinned image.
- `tests/`: CPU unit tests. No Halo core files or dependencies are changed.

## Dataset methodology

The fixed default seed is `20261202`. The development corpus has **200 training
examples** (40 per domain) and **100 frozen evaluation examples** (20 per domain):
enzyme kinetics, thermodynamics/bioenergetics, molecular-formula arithmetic,
acid-base equilibria and metabolic stoichiometry.

Training and evaluation have disjoint problem-family and question-template IDs.
The same fundamental scientific laws can occur across splits; this is a small
compositional-transfer test, not evidence of independence from model pretraining.
Exact prompt duplication and split-family overlap are tested. Do not select
hyperparameters on the frozen evaluation results. Use a separate training-only
development split for subsequent model selection.

| Domain | Training families (20 examples each) | Frozen evaluation families (10 each) |
| --- | --- | --- |
| Enzyme kinetics | Michaelis-Menten, turnover number | Competitive inhibition, Hill response |
| Thermodynamics | Enthalpy/entropy, reaction quotient | Redox free energy, coupled reactions |
| Molecular formulas | Molar mass, carbon mass fraction | Degree of unsaturation, isotope mass shift |
| Acid-base | Buffer pH, strong-acid pH | Weak-acid equilibrium, buffer neutralization |
| Metabolic stoichiometry | Alcoholic fermentation, lactic fermentation | Oxygen-limited respiration, sucrose hydrolysis |

Each rich row records parameters, the expected answer, a worked equation,
assumptions, provenance links, split, family, template and tolerances. Source
references describe equations; the prompts and parameterized examples are generated
locally, without copied question corpora or paid model calls. Gold values are
computed independently of the answer verifier.

`data/train.jsonl` and `data/eval.jsonl` are rich records. The training projection
`data/train_sft.jsonl` contains only chat messages; the inference projection
`data/eval_prompts.jsonl` contains only IDs and prompts, never reference answers.
The frozen manifest records content hashes; Git attributes preserve LF bytes.
Regeneration refuses to silently
replace a different frozen dataset. Changes require a new, explicitly versioned
output directory and a documented reason, never an overwrite after seeing scores.

## Scientific assumptions and limits

These are educational idealized calculations, not experimental measurements.
Enzyme models assume their stated steady-state regime; buffer calculations assume
ideal activities and the stated equilibrium approximations. Thermodynamic
calculations use kelvin, consistent energy units and dimensionless reaction
quotients. Formula arithmetic uses the atomic masses explicitly supplied in each
question. Stoichiometry assumes the specified balanced reaction and yield regime.

Phase 2A conservation checks validate elemental balance for the supported neutral formula
grammar; they do not establish reaction feasibility, kinetics, cellular flux,
protonation state or charge balance. The verifier checks final answers, not the
truth of arbitrary explanations. Its unit vocabulary is deliberately finite.
Human scientific review remains required. The small synthetic benchmark does not
establish broad biochemical expertise or preservation of general reasoning.
A separate fixed general-reasoning regression set is required before that claim.

## Evaluation contract

Every answer must be one JSON object with exactly a numeric `value` and string
`unit`, for example `{"value": 1.25, "unit": "mM"}`. No Markdown fences, prose,
extra keys, duplicate keys, non-finite values or numeric strings are accepted.
Compatible units are converted before comparing with the row's trusted absolute
and relative tolerances. Predictions cannot supply tolerances or expected answers.

Supply predictions as JSONL records of the form
`{"id": "<dataset ID>", "response": "{\"value\": 1.25, \"unit\": \"mM\"}"}`.
The same contract works for a base checkpoint, a base plus LoRA adapter, or a GRPO
checkpoint. Inference must read only the prompt projection. This phase does not
load models or implement a generation backend.

The report records overall and per-domain accuracy, unit correctness, invalid
answer rates and per-example verdicts. Missing predictions count against the full
dataset denominator; duplicate or unknown IDs fail the run. Record model and
tokenizer revisions, adapter revision, generation settings and seeds with each
future inference run. Compare base and trained models on identical prompts and
decoding settings over at least three seeds. Parser/test oracle scores are never
reported as model accuracy.

## CPU commands

Run from the checkout root using an existing Python 3.12+ interpreter. The
standalone BioHaloRa modules use only the standard library and do not import Halo.

```bash
python -m biohalora.generate --output-dir biohalora/data
python -m biohalora.generate --output-dir biohalora/data --check
python -m unittest discover -s biohalora/tests -v
python -m biohalora.validate_config
python -m biohalora.evaluate --dataset biohalora/data/eval.jsonl --predictions /tmp/biohalora/predictions.jsonl --output /tmp/biohalora/evaluation.json --model Qwen/Qwen3-4B-Instruct-2507 --seed 20261202
```

Keep predictions and run outputs outside the repository. No command above makes
network requests or spends API credits. Dataset generation is deterministic;
exact GPU training reproducibility still needs validation in the pinned image.

## Remote smoke tests (not run)

On an approved x86_64 Linux H100/H200 host with Docker, whitehalo 1.3.0 and its
`hopper-1.3.0` image already installed, set `HALO_SCRATCH` to a verified large
persistent directory. From the root of the mounted checkout:

```bash
whitehalo shell -- python -m unittest discover -s biohalora/tests -v
whitehalo shell -- python -m biohalora.validate_config --halo-schema
whitehalo shell -- ruff check biohalora
whitehalo shell -- pytest -m cpu tests/cpu/conventions
whitehalo launch sft biohalora/configs/sft_lora.yaml -n 1 -- --max_steps=2 --warmup_steps=0 --save_strategy=no --report_to=none --output_dir=/tmp/biohalora/smoke
```

For a retained training run override `output_dir` to a directory on the mounted
scratch volume. The smoke command downloads model weights and consumes GPU time:
it requires approval and has not run. Retain the pinned model revision, image
identity, config, data hashes and logs for each experiment. Modal/HF
guide launchers run the image's Halo, not automatically this checkout; mount or
package `biohalora/` explicitly and verify the data paths before launching.

## Phase 2A validation

On Python 3.12.10, all **35 BioHaloRa CPU tests passed** (0.928 seconds).
Checks cover all 20 equation families, all 300 gold answers, malformed answers,
unit conversion, numerical tolerances, elemental balance, repeatable file bytes,
frozen-file overwrite refusal and disjoint family/template/normalized-prompt sets.
Prompt normalization also checks that substituting numbers cannot cross splits.
This does not rule out semantic overlap with outside corpora or model pretraining.

The 34-field recipe passed static validation. A direct comparison with the
official Halo recipe confirmed the model, LoRA rank/alpha/targets, chat masking,
checkpointing mode, learning rate and cosine scheduler. BioHaloRa changes data,
batching/context, evaluation, output and reporting settings. Installed Halo schema
and runtime validation remain pending because Docker is unavailable locally.
Ruff and Halo's in-image conventions suite were not run; no packages were installed.

## Phase 2B: scientific strengthening and experiments

Phase 2A files under `data/` remain unchanged. Phase 2B artifacts live under
`data/phase2b/`; the training recipe reads only its `train_sft.jsonl`.

Validation on Python 3.12.10: **78 CPU tests passed in 4.726 seconds**.
All 2,200 new scientific rows matched independent reference calculations;
both dataset freezes passed byte-for-byte regeneration. Static validation of
the 34-field training recipe passed. No model-performance scores were measured.

| Split | Count | Domain balance | Difficulty | Numeric / invalid-assumption |
| --- | ---: | --- | --- | --- |
| New training | 2,000 | 400 in each of the five scientific domains | 500 basic, 500 intermediate, 1,000 advanced | 1,750 / 250 |
| Scientific challenge | 200 | 40 in each scientific domain | 75 intermediate, 125 advanced | 150 / 50 |
| General regression | 100 | 25 each: remainders, proportional pricing, set deduction, explicit recurrence | 25 basic, 50 intermediate, 25 advanced | 100 / 0 |
| Original frozen evaluation | 100 | 20 in each scientific domain | Unclassified; original records unchanged | 100 / 0 |

The new training set has 20 calculation families; the challenge has 15 different
families. These and the four regression families are disjoint from both Phase 2A
splits. Scientific examples include dilution and activity conversion, integrated
enzyme inactivation, electrochemical work, temperature-dependent equilibrium,
peptide condensation, diprotic speciation, buffer capacity and ATP/carbon budgets.
Challenge tasks use different mechanisms, such as bisubstrate kinetics,
calorimetry, isotope-count probabilities, water autoionization and open CO2 balance.

`chemistry.py` checks both atoms and charge using exact rational totals for
explicitly supplied species. It does not infer protonation or magnesium binding,
repair equations, or treat implicit electrons/protons as balanced. Applicable
valid ATP hydrolysis rows carry full ionic stoichiometry; deliberately incomplete
or wrongly charged equations test rejection. `reference.py` independently
recalculates every scientific row using 50-digit Decimal arithmetic, mass and
charge relations, binomial convolution and bisection where appropriate. It never
reads stored gold answers. These checks establish internal mathematical
consistency of stipulated models, not experimental validation.

All new science prompts share one answer contract. Valid calculations use the
existing numeric JSON. Invalid assumptions require
`{"status":"invalid","reason":"<code>"}`. Codes distinguish impossible
parameters/fractions, inconsistent conditions, conservation defects and missing
information. Correct scientific rejection is distinct from malformed output.
Units are not applicable to rejection tasks and are excluded from that metric's
denominator; accuracy still includes every example. Reports include domain,
difficulty, domain-by-difficulty and answer-kind breakdowns.

`leakage.py` checks unique IDs/prompts, disjoint families/templates, normalized
questions with numbers removed, and cross-split word-trigram Jaccard similarity
(rejection threshold 0.65). The frozen manifest records all hashes and the audit.
This screens exact and lexical near duplicates; it does not prove semantic
independence or absence from model pretraining. Difficulty is an uncalibrated
design label, and the 100 general probes cover a narrow set of reasoning tasks.
Invalid-task wording may itself provide cues. Do not tune on any held-out set;
human review and fresh unseen tasks remain necessary before capability claims.

Reproduce CPU preparation and static recipe validation from the checkout root:

```bash
python -m biohalora.prepare --check
python -m unittest discover -s biohalora/tests -v
python -m biohalora.validate_config --phase 2B --config biohalora/configs/sft_lora_phase2b.yaml
python -m biohalora.remote --hardware H100 --scratch /mnt/halo
```

The last command only prints an execution plan. Use `H200` for the equivalent
Hopper plan. The Phase 2B recipe preserves the official model and rank-64 LoRA
settings, switches the training path, and saves optimizer state for resumption.
Static validation does not substitute for remote image checks. Generate the
current pinned, offline plan and inspect its preflight and execution commands:

```bash
python -m biohalora.remote --hardware H100 --scratch /mnt/halo --run-name smoke-001
whitehalo shell --image public.ecr.aws/whitecircle/halo:hopper-1.3.0 --scratch /mnt/halo --env-file none -- ruff check biohalora
whitehalo shell --image public.ecr.aws/whitecircle/halo:hopper-1.3.0 --scratch /mnt/halo --env-file none -- pytest -m cpu tests/cpu/conventions
```

Those commands are for a provisioned, approved Linux host with whitehalo 1.3.0,
the pinned Hopper image, sufficient persistent scratch and cached model weights.
They have not run. The generated plan disables HF downloads, so absent cached
weights stop execution. Provisioning and GPU execution require separate approval.

`infer.py` is plan-only unless given `--execute`. It refuses gold-containing input,
loads only locally cached models/adapters, enforces installed Halo 1.3.0 and records
the prompt/prediction hashes, model revision, adapter hash, GPU/library versions,
generation parameters and independent per-example seeds. No network download
switch is provided. Actual GPU inference remains untested. A local GRPO checkpoint
can use the inference interface; the paired comparison command specifically
expects base versus LoRA on the same base weights.

Plan inference without a model load:

```bash
python -m biohalora.infer --plan --prompts biohalora/data/phase2b/challenge_prompts.jsonl --output /mnt/halo/biohalora/evaluation/preview.jsonl
```

For future approved execution **inside the pinned image**, produce and inspect
the complete base-versus-LoRA script:

```bash
python -m biohalora.experiment --adapter /mnt/halo/biohalora/sft/checkpoint-REPLACE --output-root /mnt/halo/biohalora/evaluation/run-001 > /tmp/biohalora-evaluation.sh
# After separate approval for GPU use:
bash /tmp/biohalora-evaluation.sh
```

This evaluates frozen science, challenge science and general regression with
seeds 20261202/20261203/20261204 on each model (18 inference runs). Both sides use
temperature 0.7, 128 output tokens and identical prompts. `compare.py` requires
three distinct paired seeds, matching runtime/configuration provenance, full
coverage and an identified adapter. It reports all per-item scores, group metrics,
accuracy changes and regressions; no test-oracle scores become model results.
Outputs and existing reports cannot be silently overwritten. GPU nondeterminism
may still prevent bitwise repeatability even with these recorded conditions.

## Research figures and experimental protocol

[PROTOCOL.txt](PROTOCOL.txt) specifies the frozen inputs, three inference seeds,
training controls, prospective success criteria, stopping conditions and proposed
compute ceiling. Human scientific review and GPU validation remain pending.
[VISUALIZATION.txt](VISUALIZATION.txt) documents reproducible figures, measured
artifact requirements and the stratified human review packet.

```bash
python -m biohalora.visualize --output biohalora/figures
python -m biohalora.review --output-dir biohalora/review
python -m unittest discover -s biohalora/tests -v
```

The figure command reads the actual frozen exports and creates four PNG/SVG
pairs plus a hash manifest. Performance plots require executed inference artifacts
or recorded telemetry; absent measurements produce no performance figure. The
review packet contains 49 examples with blank human assessment fields.

`python -m biohalora.remote --scratch /mnt/halo --hardware H100 --run-name smoke-001`
prints the current remote plan. It pins the Hopper image in the command, disables
implicit credentials and HF downloads, and routes logs and outputs to scratch.
Persistence and H100/H200 hardware compatibility are checked against the launcher
source; the actual host, mount durability and GPU execution still need validation.

## Competition and authorship

Keep `competition/submission.yaml` and `competition/SUBMISSION.md` synchronized.
`base_commit` remains unchanged; no result is populated before measurement. This
development evaluator is not yet a validated final competition reproduce command.
Before submission, verify clean-checkout execution on the required image, public
token-free model/data access, no runtime installations, and publication of the
required model/data, code, writeup and X post before the cutoff.

Codex (GPT-6), Claude Sonnet 5.5, OpenCode and Nebius DeepSeek V4.1 Flash 1017
Fast, including delegated coding agents, assisted implementation and tests.
The participant remains the human author and scientific reviewer. AI agents
are development tools, not commit co-authors. No commit, push, publication or GPU
job is authorized by these instructions. Complete the participant's reused-work
declaration before final submission; scientific references are provenance, not a
claim that external authors contributed to this project.
