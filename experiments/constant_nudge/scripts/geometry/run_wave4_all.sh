#!/usr/bin/env bash
set -euo pipefail

PY="/home/rlvr_experiments/.venv-vllm/bin/python"
SCRIPT="/home/rlvr_experiments/experiments/constant_nudge/scripts/geometry/run_wave4_fable_fixes.py"
LOGDIR="/home/rlvr_experiments/experiments/constant_nudge/results/geometry/wave4_fable_fixes"
mkdir -p "$LOGDIR"

ts() { date '+%Y-%m-%d %H:%M:%S'; }

run_stage() {
  local stage="$1"
  local extra_env="${2:-}"
  echo "[$(ts)] START $stage"
  if [[ -n "$extra_env" ]]; then
    env $extra_env "$PY" -u "$SCRIPT" --stage "$stage" 2>&1 | tee "$LOGDIR/${stage}.log"
  else
    "$PY" -u "$SCRIPT" --stage "$stage" 2>&1 | tee "$LOGDIR/${stage}.log"
  fi
  echo "[$(ts)] DONE  $stage"
}

run_stage s1a_cond_only_qwen4b
run_stage s1b_cond_only_7b
run_stage s2a_vllm_qwen4b
run_stage s2b_vllm_qwen25_7b
run_stage s2c_vllm_olmo3_7b
run_stage s3_unrelated_sft "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
run_stage s4_unrelated_sft_eval

echo "[$(ts)] ALL WAVE 4 STAGES COMPLETE!"
