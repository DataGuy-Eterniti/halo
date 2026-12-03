# Limitations

State these limitations wherever results are reported. None is a claim of
external validity.

## Measured results are pending

No model has been trained or evaluated. Every performance figure (base, SFT, RL)
is pending. This document and its siblings describe a protocol and
infrastructure, not findings.

## Synthetic data

All items are synthetic, generated from parameterized templates. Passing them
does not establish accuracy on real laboratory, textbook-exam or literature
problems. The generators cover five narrow domains and four generic reasoning
families; coverage of real chemistry is unknown.

## Difficulty labels are not calibrated

basic/intermediate/advanced are curriculum labels. They are not empirically
calibrated and do not estimate item difficulty for a general population.

## Statistical power

Three inference seeds on one adapter are not three independent training runs.
Sample SD across inference seeds is not a confidence interval and does not
capture training variance. No significance or general-capability claim is made.

## Human review

AI-assisted review of a 49-item stratified sample (39 numeric, 10 invalid) was
reported by the participant; human scientific sign-off is pending. Sample
agreement does not validate every dataset item or constitute empirical
biochemical accuracy.

## Overlap and leakage

Train/holdout overlap is checked by `biohalora/leakage.py`, not assumed away.
Until that check passes on the exact frozen files, holdout scores are not
interpretable.

## Single model, single family

Only Qwen/Qwen3-4B-Instruct-2507 is in scope. Results may not transfer to other
sizes or families. LoRA at r=64 does not explore full fine-tuning.

## Verification scope

The deterministic verifier checks numeric answers within declared tolerances and
invalid-assumption status/reason codes. It cannot judge free-form scientific
reasoning, units omitted in an otherwise correct answer, or partially correct
derivations.

## Infrastructure status

Compute, cache and diagnostic jobs to date are infrastructure only: the verified
13-file model cache is real; the convention-suite failure is one non-applicable
GPT-OSS bf16-boundary test; no training or evaluation has run. Charges reported
in the resource ledger are estimated from runtime unless a verified invoice value
is present.
