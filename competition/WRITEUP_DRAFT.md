# BioHaloRa: verified supervision for biochemical reasoning

**Team lead:** @DataGuy-Eterniti

## Summary

BioHaloRa post-trains Qwen3-4B-Instruct-2507 with Halo 1.3.0 LoRA on synthetic
biochemical problems whose answers are checked by an independent reference
solver. V2 used two epochs on 2,000 independently verified targets. On a frozen
100-item confirmatory set, base accuracy was 9.00% and V2 10.33% (+1.33 points;
SD 2.52; per-seed -1.0 to +4.0). This is not a significant improvement claim.
On previously observed exploratory sets, V2 scored 8.00% frozen scientific,
10.33% scientific challenge and 22.67% general reasoning.

## Method

- Deterministic generators cover acid-base, enzyme kinetics, metabolic
  stoichiometry, molecular formula and thermodynamics.
- Each target is recomputed by `biohalora.reference`, not copied from the
  generator or a teacher model.
- Halo 1.3.0 BF16 LoRA SFT: r=64, 2 epochs, 250 steps, LR 5e-5, seed 20261202.
- Paired evaluation uses identical prompts, decoding settings and three inference
  seeds per item; these are not independent training replicas.
- The confirmatory set was frozen before evaluation; V2 was already selected.
  Its items use new parameters from the same generator families, not unseen
  scientific families.

## Reproduction

Training and evaluation code are in `biohalora/`; the Halo V2 configuration is
`biohalora/configs/sft_lora_v2.yaml`; the confirmatory evaluator is
`competition/eval_confirmatory.sh`. A public clean-checkout command is pending
public adapter and dataset release.

## Platforms used

- Hugging Face Jobs: one H200 for V2 training, paired evaluation and confirmatory
  base-versus-V2 evaluation.
- Hugging Face Buckets: private payloads and run artifacts.
- Halo 1.3.0 immutable competition image.
- No external teacher API or search provider was used.

## AI-tool disclosure

Codex (GPT-6), Claude Sonnet 5.5, OpenCode and Nebius DeepSeek V4.1 Flash 1017
Fast assisted development. Human authorship and scientific review remain with
the team lead; agents are not commit co-authors.

## Limitations

Synthetic templates do not establish real-world biochemical accuracy. Difficulty
labels are uncalibrated. Numerical and invalid-assumption reasoning remain weak.
Public model, data and writeup are not yet released.
