# Reproducible Figure Specifications

Preserve the existing figure bundle in `biohalora/figures/` unchanged. This file
specifies how each figure is regenerated and how new result figures will be
added once measurements exist. No new figure is produced here.

## Regeneration command (existing dataset figures)

    python -m biohalora.visualize --output biohalora/figures

- Deterministic: 300 dpi PNG + vector SVG, DejaVu Sans, Matplotlib 3.11.2,
  NumPy 2.5.3, Pillow 12.3.0, Python 3.12.10 (recorded in
  `biohalora/figures/manifest.json`).
- The command verifies every data and prompt SHA-256 against the Phase 2
  manifests and refuses pre-existing differing outputs; use a new directory after
  any code, input or rendering change.
- Byte-identical on repeated export in the same environment; cross-platform
  rendering may differ.

## Existing figure inventory (dataset counts only)

| File stem | Content | Source |
|---|---|---|
| dataset_composition | per-split counts (train, challenge, regression, frozen, phase2a) | data/*.jsonl |
| domain_balance | items per scientific domain | data/*.jsonl |
| difficulty_distribution | basic/intermediate/advanced counts | data/phase2b/*.jsonl |
| invalid_assumption_coverage | numeric vs invalid assumption counts | data/phase2b/challenge.jsonl |

Output hashes are pinned in `biohalora/figures/manifest.json`; do not alter the
PNGs/SVGs or the manifest.

## Result figures (produced from measured runs)

    python research/make_phase5_figures.py

Reads `research/results/pipeline-006-summary.json`,
`research/results/pipeline-007-summary.json`, both telemetry files and
`research/results/failure-summary.json`; writes 300 dpi PNG and SVG plus
`research/figures/phase5_manifest.json`. Figures: base/V1/V2 comparison, V2
domain heatmap, learning curves, failure-mode breakdown, numeric-error
distribution and GPU efficiency. These are exploratory because the evaluation
sets had already been observed.

| Figure | Encoding | Seed handling | Notes |
|---|---|---|---|
| base_vs_sft_accuracy | paired bars, overall and per holdout set | mean bar, dot per inference seed, error bar = sample SD | three inference seeds on one adapter, not training runs |
| per_domain_accuracy | grouped bars by domain | mean + SD | 5 domains |
| per_difficulty_accuracy | grouped bars by difficulty | mean + SD | basic/intermediate/advanced |
| verifier_error_taxonomy | stacked counts | aggregated over seeds | parse/unit/tolerance/wrong-invalid |
| paired_seed_variation | per-seed delta lines (B vs SFT) | all three seeds retained, regressions included | item-paired |
| regression_retention | B vs SFT general-reasoning bars | mean + SD | absolute accuracy |

Rules: every seed retained including regressions; bars are means, dots are seed
points, error bars are sample SD; no confidence interval, significance or broad
capability claim is implied. The loader rejects incomplete or hash-mismatched
bundles and re-derives scores from raw responses.

## Telemetry figures (optional, specified only)

Training loss from the actual Halo `trainer_state.json` (`--training-state`) and
GPU utilization/memory from a real approved-host `nvidia-smi` CSV (`--gpu-csv`)
plus `--run-metadata`. Do not plot estimated or back-filled telemetry. Collection
command is documented in `biohalora/VISUALIZATION.txt` and is not run by
BioHaloRa.
