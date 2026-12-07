# BioHaloRa Space demo

A zero-dependency, verifier-first scientific workspace. The user enters a fresh
problem in natural language and selects a domain. The deterministic parser
extracts explicit quantities, selects a family, calls `biohalora.reference` and
reports the independent answer, assumptions and verification status. It never
retrieves benchmark answers or hidden reference values.

Run locally:

    python demo/app.py

Open `http://127.0.0.1:7860`. The server exposes `/api/solve` and `/api/results`.
It was exercised locally with fresh input, malformed input (abstention), missing
parameters (abstention) and the results dashboard.

The base/adapter panel uses live inference only when `BIOHALORA_ADAPTER` points
to a local Halo adapter (with the base model cached); otherwise it explicitly
says live inference is unavailable. Cached experimental results are labelled
separately from live verifier and live model output. No confidence scores or
performance numbers are fabricated.

For a Hugging Face Docker Space, use the included `demo/Dockerfile`. A public
adapter must be supplied before enabling live model inference.
