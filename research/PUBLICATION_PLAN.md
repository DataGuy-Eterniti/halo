# Publication Plan

All items below are planned. No deposit, preprint or license submission has been
made. Do not invent a DOI, arXiv number, ChemRxiv number, authorship list or
citation.

## Artifacts and sequencing

1. **Code and protocol release (repository).** The frozen datasets, generator,
   evaluator, verifier and this research directory, pinned by commit. Public
   release is a submission-owner decision and requires explicit approval.

2. **Zenodo DOI artifact (data + code snapshot).** After results exist and the
   frozen data and code are final, deposit a versioned snapshot on Zenodo to
   obtain a citable DOI. The DOI is recorded only after Zenodo issues it; it
   must never be pre-filled. Include: frozen datasets with SHA-256, generator and
   evaluation code, adapter weights (public), figure bundle and manifests.
   Required metadata at deposit time: title, author list (owner-supplied),
   license (owner-supplied), related identifiers (repository commit).

3. **Conditional manuscript.** If and only if results are measured, reviewed and
   pass the protocol's validity controls, prepare a manuscript (see
   `manuscript/manuscript.md`) for one of:
   - **arXiv** (cs.CL / cs.LG / q-bio): methods + results preprint.
   - **ChemRxiv**: chemistry-focused framing if the chemistry angle dominates.
   The target venue is chosen after results, not fixed now. Submission requires
   owner approval and the completed manuscript.

## Gating conditions before any public artifact

- Human scientific approval of the protocol and review sample.
- Approved, executed training and evaluation producing measured, non-overlapping
  holdout results.
- Completed limitations and provenance sections with verified charges/invoice.
- Owner decision on authorship, license and target venue.

## What will be reported

- Base vs SFT (vs optional RL) accuracy on the three holdout sets, per-domain and
  per-difficulty, with seed SD and paired deltas (see RESEARCH_PROTOCOL.md §5).
- General-reasoning retention.
- Verifier error taxonomy.
- Exact reproduce steps (the competition `run.command` and eval command).
- Data provenance, limitations and frozen SHA-256 pins.

## Non-goals

- No claim of empirical biochemical accuracy beyond the synthetic benchmark.
- No prospective DOI, venue acceptance or impact claim.
