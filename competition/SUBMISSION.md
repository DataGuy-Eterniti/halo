# BioHaloRa

Post-training small language models for verifiable biochemical reasoning.

## Track

- Track: `ft-hf`.
- Model: `Qwen/Qwen3-4B-Instruct-2507`.
- Team lead: @DataGuy-Eterniti.
- Final candidate: BioHaloRa-V2.
- Intended final public-fork branch: `work`; nothing has been published publicly.

## What changed and why

BioHaloRa adds deterministic scientific dataset generation, independent reference
verification, paired evaluation and BF16 LoRA SFT under `biohalora/`. V2 trains
on 2,000 targets that the independent reference solver accepted with exact unit
and `rtol`/`atol` agreement. Halo core is unchanged; training uses Halo 1.3.0.

## Result

Three inference seeds on one adapter per model; these are not independent
training replicas. The evaluation sets were previously observed, so these are
exploratory comparisons.

| Dataset | Base | V1 | V2 |
|---|---:|---:|---:|
| Frozen scientific | 8.00% | 7.67% | 8.00% |
| Scientific challenge | 8.17% | 11.33% | 10.33% |
| General reasoning | 2.00% | 12.67% | 22.67% |

V2 improves the challenge set by 2.17 points and general reasoning by 20.67
points, but does not improve the frozen scientific holdout. Numerical reasoning
and invalid-assumption detection remain weak (V2 challenge detection 19/50).

## How to reproduce

Training and evaluation are implemented in `biohalora/` and were run through
Hugging Face Jobs on one H200. The private pipeline command is:

    BIOHALORA_RUN=pipeline-007 BIOHALORA_CONFIG=/inputs/source/biohalora/configs/sft_lora_v2.yaml \
    BIOHALORA_HUMAN_APPROVAL=confirmed BIOHALORA_EXECUTION_APPROVAL=confirmed \
    bash biohalora/hf_jobs_commands.sh pipeline --detach

It reproduces the training and paired evaluation but takes about 90 minutes and
requires the private input/run buckets. A public, clean-checkout command is not
yet published, so `run.command` remains empty.

## What it builds on

The recipe adapts Halo's Qwen3-4B LoRA example. The base model is
`Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
Scientific equations and provenance are recorded with generated examples.
The participant's complete reused-work statement remains pending.

Codex (GPT-6), Claude Sonnet 5.5, OpenCode and Nebius DeepSeek V4.1 Flash 1017
Fast assisted development, including delegated agents. GitHub authorship remains
human; agents are tools and are not commit co-authors.

## Limits

Synthetic educational calculations do not establish broad biochemical expertise.
The frozen sets were already observed; the 100-item confirmatory set
(`research/confirmatory-20261207`, SHA-256 `d3ee9fd3...`) is frozen but not yet
evaluated. Three inference seeds are not independent training runs. Public model,
dataset, writeup and X post are not published; no public submission was made.

## Acknowledgment

- Rules read and accepted by: @DataGuy-Eterniti, 2026-12-02.
- Acceptance, Terms/README, cutoff, private App installation/recording, public
  submission requirements and team limit confirmed in conversation.
- Private commit, push and GPU execution approved by the participant.
