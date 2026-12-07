# BioHaloRa dataset cards

## Training set: `data/phase2b/train_sft_v2.jsonl`

- 2,000 chat-format rows, five scientific domains, generated from parameterized
  templates with recorded parameters, assumptions, provenance and tolerances.
- Targets are JSON objects (`value`/`unit` or `status`/`reason`).
- Every target was independently checked by `biohalora.reference`: 2,000 accepted,
  0 rejected.
- SFT export SHA-256: `e20cc74326ba5a50cbff0084fc10bf8b3eb649645c515139d945dc457141f2c8`.
- Not for clinical or laboratory use. License pending participant confirmation.

## Development evaluation sets

- Frozen scientific: 100 items; scientific challenge: 200; general reasoning: 100.
- These sets were observed during V1/V2 development; scores are exploratory.

## Confirmatory set: `research/confirmatory-20261207/`

- 100 new-parameter items, 20 per domain, from the family-held-out evaluation
  split of the deterministic generator.
- All answers independently computed by `biohalora.reference`; all 100 accepted.
- Frozen before final model selection. V2 was preselected; no tuning on this set.
- Unique IDs: `biohalora-confirmatory-20261207-<family>-<index>`.
- `eval.jsonl` SHA-256 `9baa59da73669a326d4558be075d909d470aa5d7731a964bbf6a29e33adcb78b`.
- `eval_prompts.jsonl` SHA-256 `254e25aff7548935bac185568450fadf1a159d2f7c190d2d0df21f4002695780`.
- Overlap check: no exact normalized prompt match, no token-Jaccard >= 0.99 match,
  and no same-family parameter vector within 1e-9 relative tolerance of prior sets.
- Not used in V1/V2 training, teacher generation or hyperparameter selection.
