#!/usr/bin/env bash
# Clean-checkout reproduction: public adapter + public data, Halo 1.3.0 image.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${BIOHALORA_OUTPUT:-/tmp/biohalora-confirmatory}"
SEEDS=(20261202 20261203 20261204)
export HF_HUB_DISABLE_TELEMETRY=1
python - <<'PY'
import os
from huggingface_hub import snapshot_download
data = snapshot_download("Eterniti/BioHaloRa-confirmatory", repo_type="dataset")
adapter = snapshot_download("Eterniti/BioHaloRa-V2")
open(os.environ.get("BIOHALORA_PATHS", "/tmp/biohalora-paths"), "w").write(f"{data}\n{adapter}\n")
PY
DATA="$(sed -n 1p /tmp/biohalora-paths)"; ADAPTER="$(sed -n 2p /tmp/biohalora-paths)"
mkdir -p "$OUT"
for seed in "${SEEDS[@]}"; do
  python -m biohalora.infer --execute --resumable --prompts "$DATA/eval_prompts.jsonl" \
    --output "$OUT/base-$seed.jsonl" --seed "$seed" --max-new-tokens 128 --temperature 0.7
  python -m biohalora.infer --execute --resumable --prompts "$DATA/eval_prompts.jsonl" \
    --output "$OUT/lora-$seed.jsonl" --seed "$seed" --max-new-tokens 128 --temperature 0.7 \
    --adapter "$ADAPTER"
done
python -m biohalora.compare --dataset "$DATA/eval.jsonl" --prompts "$DATA/eval_prompts.jsonl" \
  --base "$OUT"/base-*.jsonl --lora "$OUT"/lora-*.jsonl --output "$OUT/comparison.json"
python -c "import json;r=json.load(open('$OUT/comparison.json'));print(json.dumps({k:r[k] for k in ('base_accuracy_mean','lora_accuracy_mean','accuracy_delta','regression_detected')},indent=2))"
