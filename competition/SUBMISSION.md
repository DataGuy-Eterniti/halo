# BioHaloRa

Post-training small language models for verifiable biochemical reasoning.

## Track

- Track: `ft-hf` (supported Qwen3 family; no named partner-model track).
- Model: `Qwen/Qwen3-4B-Instruct-2507`.
- Team lead: @DataGuy-Eterniti.
- Intended final public-fork branch: `work`; final code has not been published.
- Best-use tracks: none declared.

## What changed and why

BioHaloRa provides isolated deterministic scientific dataset generation, answer
verification, evaluation and a BF16 LoRA SFT recipe under `biohalora/`. Phase 2B
adds charge balance, difficulty-aware and invalid-assumption tasks, independent
reference calculations, separate challenge/regression sets and paired evaluation.
The hypothesis is that scientifically validated supervision and deterministic
rewards improve biochemical reasoning while preserving general reasoning.
Scientific validation and model experiments remain incomplete. Halo core is unchanged.

## Result

No model results measured. Training, base-versus-adapter evaluation, three-seed
comparisons and general-reasoning regression measurements remain pending.

## How to reproduce

See `biohalora/README.md` for development commands. A final clean-checkout
competition reproduce command has not yet been validated; `run.command` stays empty.

## What it builds on

The recipe adapts Halo's Qwen3-4B LoRA example. Scientific equation references are
recorded with generated examples. The participant's complete reused-work
statement is pending; `builds_on` is not yet complete.
Codex (GPT-6), Claude Sonnet 5.5, OpenCode and Nebius DeepSeek V4.1 Flash 1017
Fast assisted development, including delegated agents. GitHub authorship
remains human; agents are tools and are not commit co-authors.

## Limits

Synthetic educational calculations do not establish broad biochemical expertise.
No training, GPU validation or public release has occurred. The final manifest,
public model/data, writeup, X post and publication checks remain incomplete.

## Acknowledgment

- Rules read and accepted by: @DataGuy-Eterniti, 2026-12-02.
- Acceptance, Terms/README, cutoff, private App installation/recording, public
  submission requirements and team limit confirmed in conversation.
- Private commit and push approved by the participant in conversation.
