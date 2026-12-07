# Release checklist

## Completed privately

- [x] V1/V2 adapters, predictions, telemetry and summaries preserved.
- [x] Confirmatory set frozen; 100 items, all reference-verified, unique IDs.
- [x] Confirmatory base-vs-V2 evaluation: 9.00% vs 10.33% (+1.33 points; SD 2.52).
- [x] Development-sample tool evaluation: base 10.00%, V2 11.67%, deterministic
  solver 100%, V2+tools 100% on 20 independent development items.
- [x] Natural-language parser and abstention paths.
- [x] Local zero-dependency demo; GET `/`, POST `/api/solve`, GET `/api/results` tested.
- [x] Model/dataset cards, writeup and X-post drafts, demo script.
- [x] Adapter/dataset release manifests and artifact checksums.
- [x] Public diagnostic bucket set to private.
- [x] Payload allowlist includes `failure_analysis.py`.

## Blocked / pending authorization

- [ ] Public V2 adapter and datasets.
- [ ] Public Hugging Face Space deployment.
- [ ] Public writeup URL and X post.
- [ ] `run.command` clean-checkout reproduction verified within the competition
  runtime; currently empty because public adapter/data are absent.
- [ ] Full GPU clean-checkout rehearsal (not repeated; code/demo rehearsal only).
- [ ] Sanitized trajectories archive.
- [ ] `final_review: true` and public-fork submission.
- [ ] Final human authorization.

## Judges / reproduction

Local verifier demo:

    python demo/app.py

Confirmatory evaluator (requires adapter and cached base model):

    BIOHALORA_ADAPTER=/path/to/checkpoint-250 bash competition/eval_confirmatory.sh

The evaluator writes base/lora predictions and a paired comparison. Public
artifacts must exist before the competition `run.command` can be claimed.
