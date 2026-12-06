#!/usr/bin/env bash
# BioHaloRa: invoked only inside an explicitly approved HF Job.
set -euo pipefail
: "${BIOHALORA_MODE:?provision, preflight, smoke, train or eval required}"
: "${BIOHALORA_RUN:?unique run ID required}"
: "${BIOHALORA_MANIFEST_SHA256:?verified payload digest required}"
: "${BIOHALORA_SOURCE_COMMIT:?exact payload source commit required}"
[[ "$BIOHALORA_RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]
case "$BIOHALORA_MODE" in
  provision|preflight) kind=train; test "${BIOHALORA_RESOURCE_APPROVAL:-pending}" = confirmed ;;
  diagnose) kind=diagnose; test "${BIOHALORA_RESOURCE_APPROVAL:-pending}" = confirmed ;;
  pipeline) kind=pipeline; test "${BIOHALORA_HUMAN_APPROVAL:-pending}" = confirmed ;;
  smoke|train|eval)
    kind=train
    if [ "$BIOHALORA_MODE" = eval ]; then kind=eval; fi
    test "${BIOHALORA_HUMAN_APPROVAL:-pending}" = confirmed
    test "${BIOHALORA_EXECUTION_APPROVAL:-pending}" = confirmed
    ;;
  *) exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/inputs/source:/workspace
export HF_HOME=/outputs/hf
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
# Halo's dataset maps otherwise fan out to ~3/4 of the CPUs. One worker keeps
# preprocessing in-process, which avoids the unexplained subprocess death seen
# in pipeline-004 and gives a real traceback if preprocessing itself fails.
export HALO_DATASET_NUM_PROC=1
python /inputs/payload.py verify --directory /inputs --kind "$kind" --manifest-sha256 "$BIOHALORA_MANIFEST_SHA256" --source-commit "$BIOHALORA_SOURCE_COMMIT"
run=/outputs/runs/$BIOHALORA_RUN
if [ -e "$run" ]; then
  test "${BIOHALORA_RESUME:-pending}" = confirmed
else
  mkdir -p "$run"
fi
export BIOHALORA_RUN_DIR="$run"
cp /inputs/manifest.json "$run/input-manifest.json"
exec 3>&1 4>&2
tee_pid=
# timeout outside this script bounds all work; job timeout also covers image startup.
finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" > "$run/exit-code.txt"
  exec 1>&3 2>&4
  if [ -n "$tee_pid" ]; then
    wait "$tee_pid" || code=1
  fi
  printf '%s\n' "$code" > "$run/exit-code.txt"
  sync
  exit "$code"
}
trap finish EXIT
exec > >(tee "$run/console.log") 2>&1
tee_pid=$!
cd /workspace
python - <<'PY'
import importlib.metadata
assert importlib.metadata.version('halo') == '1.3.0', 'Halo must be stable 1.3.0'
PY
if [ "$BIOHALORA_MODE" != provision ] && [ "$BIOHALORA_MODE" != preflight ] && [ "$BIOHALORA_MODE" != diagnose ]; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import subprocess
lines = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], text=True).strip().splitlines()
assert len(lines) == 1 and 'H200' in lines[0] and float(lines[0].split(',')[-1]) >= 140000, 'Require one H200 141GB'
PY
fi
findmnt -T /outputs
df -h /outputs
free -h
ruff check --config /workspace/pyproject.toml /inputs/source/biohalora /inputs/payload.py
if [ "$BIOHALORA_MODE" = diagnose ]; then
  python -m biohalora.cache --cache-root /outputs/hf --verify > "$run/cache-verification.json"
  python - "$run/schema.json" <<'PY'
import json, sys
from pathlib import Path
from biohalora.validate_config import read_config, validate_config, validate_halo_schema
config = read_config('/inputs/source/biohalora/configs/sft_lora_phase2b.yaml')
validate_config(config, root=Path('/workspace'), phase='2B')
report = validate_halo_schema(config)
Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + '\n')
PY
  python -m biohalora.runtime_check --cache-root /outputs/hf \
    --config /inputs/source/biohalora/configs/sft_lora_phase2b.yaml > "$run/runtime.json"
  python -m biohalora.conventions --archive /inputs/validation/halo-base.tar.gz --output-dir "$run" \
    --node-id "tests/cpu/conventions/test_ep_grad_scoring.py::test_routing_pinned_on_its_own_picks_changes_nothing[gpt_oss]"
  printf '%s\n' completed > "$run/completed.txt"
  sync
  exit 0
fi
if [ "$BIOHALORA_MODE" = pipeline ]; then
  python -m biohalora.cache --cache-root /outputs/hf --verify > "$run/cache-verification.json"
  test "${BIOHALORA_EXECUTION_APPROVAL:-pending}" = confirmed
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  resume_flag=
  if [ "${BIOHALORA_RESUME:-pending}" = confirmed ]; then resume_flag=--resume; fi
  python -m biohalora.pipeline --run-dir "$run" $resume_flag \
    --source /inputs/source --cache-root /outputs/hf \
    --config "${BIOHALORA_CONFIG:-/inputs/source/biohalora/configs/sft_lora_phase2b.yaml}"
  printf '%s\n' completed > "$run/completed.txt"
  sync
  exit 0
fi
if [ "$BIOHALORA_MODE" = provision ] || [ "$BIOHALORA_MODE" = preflight ]; then
  if [ "$BIOHALORA_MODE" = provision ]; then
    test "${BIOHALORA_DOWNLOAD_APPROVAL:-pending}" = confirmed
    python -m biohalora.cache --cache-root /outputs/hf --execute > "$run/cache-provision.json"
  fi
  python -m biohalora.conventions --archive /inputs/validation/halo-base.tar.gz --output-dir "$run"
fi
if [ "$kind" = train ]; then
  python - <<'PY'
import json, os
from pathlib import Path
from biohalora.validate_config import read_config, validate_config, validate_halo_schema
config = read_config('/inputs/source/biohalora/configs/sft_lora_phase2b.yaml')
validate_config(config, root=Path('/workspace'), phase='2B')
validate_halo_schema(config)
config['dataset'] = ['/inputs/source/biohalora/data/phase2b/train_sft.jsonl']
config['output_dir'] = os.environ['BIOHALORA_RUN_DIR'] + '/checkpoints'
validate_halo_schema(config)
Path(os.environ['BIOHALORA_RUN_DIR'], 'training.yaml').write_text(json.dumps(config, indent=2)+'\n')
PY
  if [ "$BIOHALORA_MODE" = provision ]; then
    exit 0
  fi
  python -m biohalora.cache --cache-root /outputs/hf --verify > "$run/cache-verification.json"
  if [ "$BIOHALORA_MODE" = preflight ]; then
    cp "$run/input-manifest.json" "$run/preflight-passed.json"
    exit 0
  fi
  : "${BIOHALORA_PREFLIGHT:?completed CPU preflight run required}"
  [[ "$BIOHALORA_PREFLIGHT" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]
  test "$(cat "/outputs/runs/$BIOHALORA_PREFLIGHT/exit-code.txt")" = 0
  cmp /inputs/manifest.json "/outputs/runs/$BIOHALORA_PREFLIGHT/preflight-passed.json"
  printf 'training_start_utc=%s\n' "$(date -u +%FT%TZ)"
  if [ "$BIOHALORA_MODE" = smoke ]; then
    halo launch sft "$run/training.yaml" -n 1 --report_to=none --push_to_hub=false --max_steps=2 --warmup_steps=0 --save_strategy=no
  else
    halo launch sft "$run/training.yaml" -n 1 --report_to=none --push_to_hub=false
  fi
else
  python -m biohalora.cache --cache-root /outputs/hf --verify > "$run/cache-verification.json"
  : "${BIOHALORA_ADAPTER:?absolute final SFT checkpoint required}"
  [[ "$BIOHALORA_ADAPTER" == /outputs/runs/*/checkpoints/checkpoint-* ]]
  test -f "$BIOHALORA_ADAPTER/adapter_config.json"
  # The allowlisted evaluation bundle replaces prepare --check with a hash check.
  python - <<'PY'
import os
from pathlib import Path
from biohalora.experiment import build_script
script = build_script(os.environ['BIOHALORA_ADAPTER'], os.environ['BIOHALORA_RUN_DIR'] + '/evaluation')
script = script.replace('python -m biohalora.prepare --check\n', '', 1)
Path(os.environ['BIOHALORA_RUN_DIR'], 'evaluation.sh').write_text(script)
PY
  cd /inputs/source
  bash "$run/evaluation.sh"
fi
# A closed sentinel can be read from the Bucket API after the job. It does not
# by itself attest checkpoint durability; compare remote sizes/hashes separately.
printf '%s\n' completed > "$run/completed.txt"
sync
