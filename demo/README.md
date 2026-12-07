# BioHaloRa Space demo

A verifier-first scientific workspace. The user enters a fresh problem with
explicit `key=value` parameters and selects a domain. The deterministic
`biohalora.reference` solver computes the answer and the app reports the family,
parameters, independent answer, assumptions and verification status. It never
retrieves benchmark answers or hidden reference values.

The base/adapter comparison panel uses live inference only when
`BIOHALORA_ADAPTER` points to a local Halo adapter (with the base model cached);
otherwise it explicitly says live inference is unavailable. Cached experimental
results are shown only in the dashboard and are labelled separately.

Run locally:

    pip install -r demo/requirements.txt
    BIOHALORA_ADAPTER=/path/to/checkpoint-250 python demo/app.py

For a Hugging Face Space, use a Gradio Space with repository root as the working
directory and add the adapter as a public model repository before enabling live
inference. The app does not fabricate confidence scores or performance numbers.
