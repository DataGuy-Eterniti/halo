#!/usr/bin/env bash
# BioHaloRa HF Jobs command: dry-run by default, explicit gates for submission.
set -euo pipefail
: "${HF_NAMESPACE:?set the sponsored HF user or organization}"
mode=${1:-smoke}
submission=${2:---dry-run}
case "$mode" in
  provision) kind=train; flavor=cpu-upgrade; job_timeout=5340s; process_timeout=5040s ;;
  preflight) kind=train; flavor=cpu-upgrade; job_timeout=1800s; process_timeout=1500s ;;
  diagnose) kind=diagnose; flavor=cpu-upgrade; job_timeout=1800s; process_timeout=1500s ;;
  pipeline) kind=pipeline; flavor=h200; job_timeout=7200s; process_timeout=6900s ;;
  smoke) kind=train; flavor=h200; job_timeout=900s; process_timeout=600s ;;
  train) kind=train; flavor=h200; job_timeout=3600s; process_timeout=3300s ;;
  eval) kind=eval; flavor=h200; job_timeout=7200s; process_timeout=6900s ;;
  *) exit 2 ;;
esac
case "$submission" in
  --dry-run) ;;
  --detach)
    if [ "$flavor" = h200 ]; then
      test "${BIOHALORA_HUMAN_APPROVAL:-pending}" = confirmed
      test "${BIOHALORA_EXECUTION_APPROVAL:-pending}" = confirmed
    else
      test "${BIOHALORA_RESOURCE_APPROVAL:-pending}" = confirmed
    fi
    if [ "$mode" = provision ]; then test "${BIOHALORA_DOWNLOAD_APPROVAL:-pending}" = confirmed; fi
    test "${BIOHALORA_ACCOUNT_STORAGE_BUDGET_VERIFIED:-pending}" = confirmed
    ;;
  *) exit 2 ;;
esac
: "${BIOHALORA_RUN:?set a new run name for this attempt}"
payload="${BIOHALORA_PAYLOAD_ROOT:-biohalora/outputs/hf_jobs/cache-003-inputs}/$kind"
digest=$(python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$payload/manifest.json")
source_commit=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_commit"])' "$payload/manifest.json")
python -m biohalora.hf_jobs verify --directory "$payload" --kind "$kind" --manifest-sha256 "$digest" --source-commit "$source_commit"
command=(hf jobs run "$submission" --namespace "$HF_NAMESPACE" --name "biohalora-$BIOHALORA_RUN"
  --flavor "$flavor" --timeout "$job_timeout"
  -v "hf://buckets/$HF_NAMESPACE/biohalora-$kind-inputs:/inputs:ro"
  -v "hf://buckets/$HF_NAMESPACE/biohalora-runs:/outputs"
  -e "BIOHALORA_MODE=$mode" -e "BIOHALORA_RUN=$BIOHALORA_RUN"
  -e "BIOHALORA_MANIFEST_SHA256=$digest"
  -e "BIOHALORA_SOURCE_COMMIT=$source_commit"
  -e "BIOHALORA_HUMAN_APPROVAL=${BIOHALORA_HUMAN_APPROVAL:-pending}"
  -e "BIOHALORA_EXECUTION_APPROVAL=${BIOHALORA_EXECUTION_APPROVAL:-pending}"
  -e "BIOHALORA_RESOURCE_APPROVAL=${BIOHALORA_RESOURCE_APPROVAL:-pending}"
  -e "BIOHALORA_DOWNLOAD_APPROVAL=${BIOHALORA_DOWNLOAD_APPROVAL:-pending}"
  -e "BIOHALORA_RESUME=${BIOHALORA_RESUME:-pending}"
  -e "BIOHALORA_PREFLIGHT=${BIOHALORA_PREFLIGHT:-preflight-001}"
  -e "BIOHALORA_CONFIG=${BIOHALORA_CONFIG:-/inputs/source/biohalora/configs/sft_lora_phase2b.yaml}"
  -e HALO_DATASET_NUM_PROC=1
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
if [ "$mode" = eval ]; then
  : "${BIOHALORA_ADAPTER:?set the persisted final SFT adapter directory}"
  command+=(-e "BIOHALORA_ADAPTER=$BIOHALORA_ADAPTER")
fi
command+=(public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
  -- timeout --signal=TERM --kill-after=20s "$process_timeout" bash /inputs/run.sh)
MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' "${command[@]}"
