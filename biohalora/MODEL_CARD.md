# BioHaloRa-V2 adapter card

## Model

- Base: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Adapter: BF16 LoRA, r=64, alpha=128, target projections `q,k,v,o,gate,up,down`.
- Training: Halo 1.3.0 SFT, 2 epochs, 250 steps, LR 5e-5, seed 20261202.
- Checkpoint: private `/outputs/runs/pipeline-007/sft/checkpoints/checkpoint-250`; not publicly released.

## Training data

2,000 synthetic biochemical problems from `biohalora/data/phase2b/train_sft_v2.jsonl`.
Every target was accepted by the independent `biohalora.reference` solver with
exact unit and `rtol`/`atol` agreement. No frozen evaluation answers were used.

## Measured results

Frozen confirmatory set, three inference seeds on one adapter:

| Model | Accuracy |
|---|---:|
| Base | 9.00% |
| BioHaloRa-V2 | 10.33% |

Paired delta +1.33 points (SD 2.52; per-seed -1.0 to +4.0); no significant
improvement claim. Exploratory sets: frozen 8.00%, challenge 10.33%, general
reasoning 22.67% for V2. Peak GPU memory 9.65 GiB; final training loss 0.3706.

## Intended use and limits

Research prototype for verifiable synthetic biochemical calculations. Not for
clinical, laboratory or safety-critical use. Synthetic templates do not establish
real-world biochemical accuracy. Numerical and invalid-assumption reasoning remain
weak. License and public release are pending participant confirmation.
