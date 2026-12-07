# BioHaloRa-V2 adapter card

## Model

- Base: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Adapter: BF16 LoRA, r=64, alpha=128, target projections `q,k,v,o,gate,up,down`.
- Training: Halo 1.3.0 SFT, 2 epochs, 250 optimizer steps, LR 5e-5, cosine schedule, seed 20261202.
- Checkpoint: private `/outputs/runs/pipeline-007/sft/checkpoints/checkpoint-250`; not publicly released.

## Training data

2,000 synthetic biochemical problems from `biohalora/data/phase2b/train_sft_v2.jsonl`.
Every target was accepted by the independent `biohalora.reference` solver with
exact unit and `rtol`/`atol` agreement. No frozen evaluation answers were used.

## Measured results

Three inference seeds per item on one adapter; not independent training runs.

| Dataset | Base | V2 |
|---|---:|---:|
| Frozen scientific | 8.00% | 8.00% |
| Scientific challenge | 8.17% | 10.33% |
| General reasoning | 2.00% | 22.67% |

Peak GPU memory 9.65 GiB; mean utilization 11.82%. Final training loss 0.3706.

## Intended use and limits

Research prototype for verifiable synthetic biochemical calculations. It is not
a clinical, laboratory or safety-critical system. Synthetic templates do not
establish real-world biochemical accuracy. Numerical and invalid-assumption
reasoning remain weak. License and public release are pending participant
confirmation; do not redistribute.
