# BioHaloRa release assets

Private release staging for the V2 adapter and datasets. No large model or
optimizer files are downloaded to the laptop; the adapter remains in the private
Hugging Face run bucket.

- `adapter-manifest.json` — remote checkpoint path, training recipe, base model
  revision and persisted per-file hashes.
- `dataset-manifest.json` — SHA-256 and sizes for the training, development and
  confirmatory datasets.
- `LICENSE_NOTES.md` — verified upstream license and pending release decisions.

Public model, datasets, Space and writeup are **not** released. Final visibility
requires explicit participant authorization.
