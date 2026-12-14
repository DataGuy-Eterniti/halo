# BioHaloRa

Post-training small language models for verifiable biochemical reasoning.

## Track

- Track: `ft-hf`. Model: `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f17c01a7cc42f958dc650907174af0554`).
- Team lead: @DataGuy-Eterniti.
- Final candidate: BioHaloRa-V2, selected before the confirmatory evaluation.
- Intended final public-fork branch: `work`; nothing has been published publicly.

## What changed and why

BioHaloRa adds deterministic scientific dataset generation, independent reference
verification, paired evaluation and BF16 LoRA SFT under `biohalora/`. V2 trains
on 2,000 targets that the independent reference solver accepted with exact unit
and `rtol`/`atol` agreement. Halo core is unchanged; training uses Halo 1.3.0.

Phase 10 and the V3/V3-large configs and phase-10 teacher samples exist in the
working tree, but no V3 training run, checkpoint or measured evaluation exists.
V3 is therefore not a candidate and nothing about it is claimed.

## Result

Frozen 100-item confirmatory set, three inference seeds on one adapter per model:

| Model | Accuracy |
|---|---:|
| Base Qwen3-4B | 9.00% |
| BioHaloRa-V2 | 10.33% |

Paired delta **+1.33 points** (SD 2.52 across inference seeds; per-seed range
-1.0 to +4.0). This is not a significant improvement claim. V2 domain accuracy:
acid-base 0%, enzyme kinetics 0%, metabolic stoichiometry 30%, molecular formula
5%, thermodynamics 25%.

Previously observed exploratory sets:

| Dataset | Base | V1 | V2 |
|---|---:|---:|---:|
| Frozen scientific | 8.00% | 7.67% | 8.00% |
| Scientific challenge | 8.17% | 11.33% | 10.33% |
| General reasoning | 2.00% | 12.67% | 22.67% |

Three seeds are inference seeds, not independent training replicas. Numerical
reasoning and invalid-assumption detection remain weak.

## How to reproduce

The confirmatory evaluator is `competition/eval_confirmatory.sh`:

    BIOHALORA_ADAPTER=/path/to/checkpoint-250 bash competition/eval_confirmatory.sh

It runs the base model and adapter on the frozen prompts with identical decoding,
then writes predictions and a paired comparison. It requires the public base
model, a public/local adapter and the committed confirmatory data. The adapter is
persisted at `hf://buckets/Eterniti/biohalora-runs/pipeline/pipeline-007/adapter`.
A clean-checkout competition run has not been demonstrated because the adapter and
dataset are not yet public; `run.command` remains empty pending that release.

## What it builds on

The recipe adapts Halo's Qwen3-4B LoRA example. The base model is
`Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
Scientific equations and provenance are recorded with generated examples. No
third-party method or code is reused beyond Halo and the base model.

## Platforms used

- Hugging Face Jobs: one H200 for V2 training, paired evaluation and confirmatory
  base-versus-V2 evaluation.
- Hugging Face Buckets: private payloads and run artifacts.
- Halo 1.3.0 immutable competition image.
- No Nebius, Mistral or other partner service produced results in the final
  candidate; the Nebius teacher pilot timed out and is reported as a negative
  finding in `research/results/teacher-pilot.json`.

## AI-tool disclosure

Codex (GPT-6), Claude Sonnet 5.5, OpenCode and Nebius DeepSeek V4.1 Flash 1017
Fast assisted development, including delegated agents. Human authorship and
scientific review remain with the team lead; agents are not commit co-authors.
The wording and claims of this submission are the participant's responsibility.

## Limits

Synthetic educational calculations do not establish broad biochemical expertise.
The confirmatory set tests new parameterizations from the same generator families,
not unseen scientific families. Model arithmetic and invalid-assumption detection
remain weak; the deterministic verifier is the reliable component.

## Release status

- Model, training data, confirmatory data and the demo Space are public.
- Space revision `173f4eae4adb4d66110d30db637742b2bee54da6` serves the verifier only.
- The full GPU reproduction command is implemented but has not been validated
  end-to-end; no paid job was launched. This is not claimed as validated.
- Trajectories are withheld after a credential scan found unresolved matches; they
  are not published.
- X post URL is pending; `final_review` remains false until participant approval.

## Acknowledgment

- Rules read and accepted by: @DataGuy-Eterniti, 2026-12-02.
- Acceptance, Terms/README, cutoff, private App installation/recording, public
  submission requirements and team limit confirmed in conversation.
- Private commit, push and GPU execution approved by the participant.
