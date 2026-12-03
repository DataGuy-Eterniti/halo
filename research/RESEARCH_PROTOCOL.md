# BioHaloRa Research Protocol

Status: protocol and infrastructure only. **No model result has been measured.**
Human scientific approval is **pending**. Nothing in this protocol is a claim of
observed performance.

## 1. Scope and questions

BioHaloRa studies whether small language models can be post-trained to perform
*verifiable biochemical reasoning*: multi-step quantitative chemistry and
biochemistry problems whose answers can be checked deterministically.

Primary hypothesis (H1): scientifically validated training supervision plus a
deterministic answer verifier improves accuracy on held-out verifiable
biochemistry problems relative to the unmodified base model, for a small
instruction-tuned model (Qwen/Qwen3-4B-Instruct-2507).

Secondary hypothesis (H2): the improvement does not degrade general-reasoning
accuracy (non-biochemical control set) beyond a pre-registered tolerance.

Secondary hypothesis (H3): a reinforcement-learning (RL) stage on top of the
SFT adapter improves accuracy further or improves verifier-passing rate at a
matched compute budget, relative to SFT alone (comparison is planned, not run).

These are hypotheses. They are stated before measurement and are not results.

## 2. Experimental conditions

Comparisons are always paired on the same items, seeds, prompt, decoding
parameters and image. Each scored condition produces the same six prediction
files and six inference-metadata files per `biohalora/experiment.py`.

- B = base model, no adapter (Qwen/Qwen3-4B-Instruct-2507, pinned revision).
- SFT = base + LoRA adapter trained on the Phase 2B training rows.
- RL = optional stage starting from the persisted SFT adapter (not yet run).

Seeds: evaluation is repeated with the fixed inference seeds
`20261202, 20261203, 20261204` (`biohalora/experiment.py`). Three inference seeds
on one adapter are **not** three independent training runs; this distinction is
maintained everywhere.

Training seed: `20261202` (recipe `biohalora/configs/sft_lora_phase2b.yaml`).

## 3. Data and independent holdout

- Training: `biohalora/data/phase2b/train_sft.jsonl`, 2,000 rows, no augmentation.
  Phase 2A 200-row set is archival and is not concatenated.
- Independent holdout (never trained on, never used for tuning):
  - Frozen science: `biohalora/data/eval.jsonl`, 100 rows.
  - Scientific challenge: `biohalora/data/phase2b/challenge.jsonl`, 200 rows
    (150 numeric, 50 invalid-assumption; advanced 125, intermediate 75).
  - General reasoning control: `biohalora/data/phase2b/regression.jsonl`, 100 rows.
- Every data and prompt file is SHA-256 pinned in `biohalora/data/manifest.json`
  and `biohalora/data/phase2b/manifest.json`. Both manifests are frozen and must
  not change.

No train/holdout overlap is assumed, not asserted: overlap detection uses
`biohalora/leakage.py`. Confirmatory interpretation requires that check to pass.

## 4. Scientific metrics

- Exact-item accuracy: fraction of held-out items whose returned JSON object
  matches the expected answer under the item's declared tolerance
  (`rtol`/`atol`) for numeric items, or the expected invalid-assumption status
  and reason code for invalid items (`biohalora/evaluate.py`).
- Per-domain accuracy across the five domains (acid-base, enzyme kinetics,
  metabolic stoichiometry, molecular formula, thermodynamics).
- Per-difficulty accuracy (basic/intermediate/advanced; Phase 2A rows are
  unclassified and excluded).
- Verifier error taxonomy: counts of parse failures, unit mismatches, tolerance
  misses, wrong-invalid classifications (`biohalora/evaluate.py` reasons).
- General-reasoning retention: regression accuracy, B vs SFT, in absolute points.

All metrics are computed from raw responses and re-derived by
`biohalora/visualize.py`; a saved report that disagrees with recomputation is
rejected.

## 5. Statistical methodology

- Reporting: mean over the three fixed inference seeds, with sample standard
  deviation (SD) as the uncertainty band. SD is not a confidence interval.
- Paired comparison: each seed's B and SFT (or SFT and RL) prediction on the
  same item is compared item-by-item; the reported delta is the mean paired
  difference across seeds.
- Descriptive only until n permits more: with three seeds, no significance test
  is claimed. Any inferential test (e.g. paired bootstrap over items) must be
  pre-registered here before it is run, with the item as the resampling unit and
  the test statistic fixed in advance.
- Multiple comparisons: if per-domain results are reported as confirmatory, a
  family-wise correction must be declared before analysis; otherwise per-domain
  numbers are descriptive.
- No claim beyond this protocol's scope: synthetic, curriculum-made items do not
  establish empirical biochemical accuracy on real laboratory or literature data.

## 6. Validity controls

- Human scientific review of a stratified sample before confirmatory scoring;
  independent recomputation of expected answers; units, assumptions, units,
  tolerances and ambiguity recorded. (AI-assisted review record in
  `biohalora/PROTOCOL.txt`; human sign-off pending.)
- Leakage check between train and holdout (`biohalora/leakage.py`).
- Deterministic decoding constraints fixed per item via the prompt contract.
- Frozen-item defect handling: a defective holdout item stops confirmatory
  interpretation; preserve and disclose it and propose a new versioned benchmark.
  Never silently repair, drop or replace test rows.

## 7. What this protocol is not

It is not a result. Sections 4-5 describe how results *will* be computed once
approved training and evaluation run. Until then, every numeric field in the
downstream research artifacts is marked pending or estimated.
