#!/usr/bin/env bash
# Clean-checkout confirmatory evaluator. Requires a public/local adapter and model cache.
set -euo pipefail
: "${BIOHALORA_ADAPTER:?set BIOHALORA_ADAPTER to the trained adapter directory}"
root=${BIOHALORA_DATA_ROOT:-research/confirmatory-20261207}
out=${BIOHALORA_OUTPUT:-confirmatory-results}
seeds=(20261202 20261203 20261204)
mkdir -p "$out"
for seed in "${seeds[@]}"; do
  python -m biohalora.infer --execute --resumable --prompts "$root/eval_prompts.jsonl" \
    --output "$out/base-$seed.jsonl" --seed "$seed" --max-new-tokens 128 --temperature 0.7
  python -m biohalora.infer --execute --resumable --prompts "$root/eval_prompts.jsonl" \
    --output "$out/lora-$seed.jsonl" --seed "$seed" --max-new-tokens 128 --temperature 0.7 \
    --adapter "$BIOHALORA_ADAPTER"
done
python -m biohalora.compare --dataset "$root/eval.jsonl" --prompts "$root/eval_prompts.jsonl" \
  --base "$out/base-20261202.jsonl" "$out/base-20261203.jsonl" "$out/base-20261204.jsonl" \
  --lora "$out/lora-20261202.jsonl" "$out/lora-20261203.jsonl" "$out/lora-20261204.jsonl" \
  --output "$out/comparison.json"
python -c "import json; r=json.load(open('$out/comparison.json')); print(json.dumps({k:r[k] for k in ('base_accuracy_mean','lora_accuracy_mean','accuracy_delta','regression_detected')}, indent=2))"
