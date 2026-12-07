# BioHaloRa dataset cards

## Training set: `data/phase2b/train_sft_v2.jsonl`

- 2,000 chat-format rows, five scientific domains, generated from parameterized
  templates with recorded parameters, assumptions, provenance and tolerances.
- Targets are JSON objects (`value`/`unit` or `status`/`reason`).
- Every target was independently checked by `biohalora.reference` with exact unit
  and `rtol`/`atol` agreement: 2,000 accepted, 0 rejected.
- SHA-256 of the source structured file is recorded in
  `data/phase2b/train_sft_v2.manifest.json`; the SFT export hash is
  `e20cc74326ba5a50cbff0084fc10bf8b3eb649645c515139d945dc457141f2c8`.
- Not for clinical or laboratory use. License pending participant confirmation.

## Development evaluation sets

- Frozen scientific: 100 items.
- Scientific challenge: 200 items (150 numeric, 50 invalid-assumption).
- General reasoning: 100 items.
- These sets were observed during V1/V2 development; scores are exploratory.

## Confirmatory set: `research/confirmatory-20261207/`

- 100 new-parameter items, 20 per domain, from the family-held-out evaluation
  split of the deterministic generator.
- All answers independently computed by `biohalora.reference`; all 100 accepted.
- Frozen before final model selection. No model has been evaluated on it.
- `eval.jsonl` SHA-256 `d3ee9fd3adfc1cbc86d2a0f6b85b99205209dda380ed20a74af08696156c0464`.
- `eval_prompts.jsonl` SHA-256 `d12b86af14de9bed323d58735903027d2634ce962697938d27edfeadc988e892`.
- Overlap check: no exact normalized prompt match, no token-Jaccard >= 0.99 match,
  and no same-family parameter vector within 1e-9 relative tolerance of prior sets.
- Not used in V1/V2 training, teacher generation or hyperparameter selection.
