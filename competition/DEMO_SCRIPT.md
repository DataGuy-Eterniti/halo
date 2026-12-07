# BioHaloRa demo script (2–3 minutes)

## Setup

    python demo/app.py

Open `http://127.0.0.1:7860`. This is the live verifier-first workspace. The
results dashboard shows cached measured experiments; the calculation panel is a
live deterministic verifier.

## Sequence

1. **Frame the problem (15 s).** “BioHaloRa post-trains a small model, but the
   scientific claim is only accepted if an independent solver verifies it.”
2. **Fresh natural-language problem (30 s).** Select `enzyme kinetics`; run:
   “A purely competitive inhibitor acts on a Michaelis-Menten enzyme: Vmax=40
   uM/s, Km=50 uM, S=20 uM, inhibitor=10 uM, Ki=25 uM.”
   Show the extracted family, quantities, equation trace and independent answer.
3. **Verification panel (20 s).** Point out the PASS status and explicit
   assumptions. State that no benchmark answer is retrieved.
4. **Abstention (15 s).** Delete `Ki=25` and run again. Show the missing-parameter
   abstention rather than a guessed answer.
5. **Malformed input (10 s).** Enter a non-numeric quantity; show the error.
6. **Model comparison (20 s).** Explain that the model panel is live only when a
   local/public adapter is configured; otherwise it says unavailable. Never
   present a cached model response as live.
7. **Results dashboard (30 s).** Confirmatory base 9.00% vs V2 10.33% (+1.33
   points; SD 2.52; three inference seeds, not independent training replicas).
   On an independent 20-item development sample, standalone base was 10.00% and
   V2 11.67%; deterministic solver and V2+tools each reached 100%. This is a
   negative result for standalone LLM arithmetic and a positive result for
   verifier-assisted science. Do not present it as a confirmatory model result.
8. **Download and provenance (15 s).** Download the JSON report; show the dataset
   hashes, Halo 1.3.0 image, Qwen revision and limitations.
9. **Close (10 s).** “The model is not trusted; the calculation is independently
   checked. Public artifacts remain pending authorization.”

## Technical explanation

The parser maps natural-language quantities to a scientific family; the
independent `biohalora.reference` solver recomputes the answer; the verifier
checks unit and tolerance. V2 is the Halo LoRA candidate. The demo distinguishes
live verifier output, live model output and cached experiment output.
