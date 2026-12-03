#!/usr/bin/env bash
# Crash-safe, idempotent runner for the Qwen/Qwen2.5-7B Competition MATH-500 (N=500) study.
set -euo pipefail

cd /home/rlvr_experiments
PY=".venv-vllm/bin/python"
RES="experiments/constant_nudge/results/qwen25_7b"
SCR="experiments/constant_nudge/scripts/qwen25_7b"
LOG="$RES/run_7b_resume.log"

mkdir -p "$RES"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

if [ ! -f "$RES/probe/base_resid_rms.json" ]; then
  log "START Qwen2.5-7B probe"
  $PY "$SCR/probe_qwen25_7b.py" >> "$RES/probe.log" 2>&1
  log "DONE  Qwen2.5-7B probe"
fi

if [ ! -f "$RES/math_r8/adapter_model.safetensors" ]; then
  log "START Qwen2.5-7B MATH LoRA r=8 (pure bf16 HF)"
  $PY train_grpo.py "$SCR/config_math_r8.yaml" --resume >> "$RES/train_math_r8.log" 2>&1
  log "DONE  Qwen2.5-7B MATH LoRA r=8"
fi

if [ ! -f "$RES/math_bias_rl/bias_vectors.pt" ]; then
  log "START Qwen2.5-7B MATH 100K Bias-Only GRPO (pure bf16 HF)"
  $PY experiments/constant_nudge/scripts/bias_rl/train_bias_grpo.py "$SCR/config_math_bias.yaml" >> "$RES/train_math_bias.log" 2>&1
  log "DONE  Qwen2.5-7B MATH 100K Bias-Only GRPO"
fi

if [ ! -f "$RES/pilot_math500/static_vectors.pt" ]; then
  log "START Qwen2.5-7B MATH static extraction"
  $PY "$SCR/pilot_qwen25_7b_math.py" --phase extract >> "$RES/extract.log" 2>&1
  log "DONE  Qwen2.5-7B MATH static extraction"
fi

if [ ! -f "$RES/pilot_math500/summary.json" ]; then
  log "START Qwen2.5-7B MATH-500 N=500 causal eval"
  $PY "$SCR/pilot_qwen25_7b_math.py" --phase causal >> "$RES/causal.log" 2>&1
  log "DONE  Qwen2.5-7B MATH-500 N=500 causal eval"
fi

log "ALL QWEN2.5-7B STUDY STAGES COMPLETE!"
