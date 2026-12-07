# BioHaloRa competition package

This directory holds the private competition materials for the `ft-hf`
BioHaloRa submission.

- `submission.yaml` — private draft manifest (validated keys/types; `final_review: false`).
- `SUBMISSION.md` — compact description with measured results and limits.
- `WRITEUP_DRAFT.md` — writeup draft for the Hugging Face Space/Lovable.
- `X_POST_DRAFT.md` — social-post draft; not published.
- `ARTIFACTS.sha256` — checksums of the committed evidence.

Scientific code and cards live under `biohalora/`:
`verified_supervision.py`, `reference.py`, `failure_analysis.py`,
`assistant.py`, `MODEL_CARD.md`, `DATASET_CARD.md`.
The Space-compatible demo is `demo/app.py`; the confirmatory evaluator is
`competition/eval_confirmatory.sh`.

The V1 and V2 adapters, predictions, telemetry and summaries are preserved in the
private Hugging Face run bucket. Nothing in this package has been published.
