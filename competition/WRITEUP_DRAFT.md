# BioHaloRa: verified supervision for biochemical reasoning

**Team lead:** @DataGuy-Eterniti

## Summary

BioHaloRa post-trains Qwen3-4B-Instruct-2507 with Halo 1.3.0 LoRA on synthetic
biochemical problems whose answers are checked by an independent reference
solver. V1 used one epoch of JSON-target SFT; V2 used two epochs on 2,000
independently verified targets. On three frozen evaluation sets, V2 improved
scientific-challenge accuracy from 8.17% to 10.33% and general reasoning from
2.00% to 22.67%, while the frozen scientific holdout stayed at 8.00%. Numerical
reasoning and invalid-assumption detection remain the main failures.

## Method

- Deterministic generators cover acid-base, enzyme kinetics, metabolic
  stoichiometry, molecular formula and thermodynamics.
- Each target is recomputed by `biohalora.reference`, not copied from the
  generator or a teacher model.
- Halo 1.3.0 BF16 LoRA SFT: r=64, 2 epochs, 250 steps, LR 5e-5, seed 20261202.
- Paired evaluation uses identical prompts, decoding settings and three inference
  seeds per item.

## Results

| Dataset | Base | V1 | V2 |
|---|---:|---:|---:|
| Frozen scientific | 8.00% | 7.67% | 8.00% |
| Scientific challenge | 8.17% | 11.33% | 10.33% |
| General reasoning | 2.00% | 12.67% | 22.67% |

V2 challenge invalid-assumption detection: 19/50 (38%). Three inference seeds are
not independent training replicas. The sets were previously observed, so these
comparisons are exploratory. A 100-item confirmatory set is frozen but not yet
evaluated.

## Reproduction

Training and evaluation code are in `biohalora/`; the Halo V2 configuration is
`biohalora/configs/sft_lora_v2.yaml`. The private pipeline command is documented
in `competition/SUBMISSION.md`. A public clean-checkout command is pending public
adapter and dataset release.

## Platforms used

- Hugging Face Jobs: one H200 for V2 training and paired evaluation.
- Hugging Face Buckets: private payloads and run artifacts.
- Halo 1.3.0 immutable competition image.
- No external teacher API or search provider was used for this submission.

## AI-tool disclosure

Codex (GPT-6), Claude Sonnet 5.5, OpenCode and Nebius DeepSeek V4.1 Flash 1017
Fast assisted development. Human authorship and scientific review remain with
the team lead; agents are not commit co-authors.

## Limitations

Synthetic templates do not establish real-world biochemical accuracy. Difficulty
labels are uncalibrated. Numerical and invalid-assumption reasoning remain weak.
Public model, data and writeup are not yet released.
