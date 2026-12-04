#!/usr/bin/env bash
# Crash-safe, idempotent runner for the allenai/Olmo-3-1025-7B Competition MATH-500 (N=500) study.
# Keeps vLLM and HF strictly in separate processes (required for TransformersForCausalLM backend).
set -euo pipefail

cd /home/rlvr_experiments
PY=".venv-vllm/bin/python"
RES="experiments/constant_nudge/results/olmo3_7b"
SCR="experiments/constant_nudge/scripts/olmo3_7b"
LOG="$RES/run_olmo3_resume.log"

mkdir -p "$RES"
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

if [ ! -f "$RES/probe/probe_vllm.json" ]; then
  log "START OLMo-3-7B probe (vLLM)"
  $PY "$SCR/probe_olmo3_7b.py" --step vllm >> "$RES/probe.log" 2>&1
  log "DONE  OLMo-3-7B probe (vLLM)"
fi

if [ ! -f "$RES/probe/base_resid_rms.json" ]; then
  log "START OLMo-3-7B base_resid_rms (HF)"
  $PY "$SCR/probe_olmo3_7b.py" --step rms >> "$RES/probe.log" 2>&1
  log "DONE  OLMo-3-7B base_resid_rms (HF)"
fi

if [ ! -f "$RES/math_r8/adapter_model.safetensors" ]; then
  log "START OLMo-3-7B MATH LoRA r=8 (pure bf16 HF)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY train_grpo.py "$SCR/config_math_r8.yaml" --resume >> "$RES/train_math_r8.log" 2>&1
  log "DONE  OLMo-3-7B MATH LoRA r=8"
fi

if [ ! -f "$RES/math_bias_rl/bias_vectors.pt" ]; then
  log "START OLMo-3-7B MATH 131K Bias-Only GRPO (pure bf16 HF)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY experiments/constant_nudge/scripts/bias_rl/train_bias_grpo.py "$SCR/config_math_bias.yaml" >> "$RES/train_math_bias.log" 2>&1
  log "DONE  OLMo-3-7B MATH 131K Bias-Only GRPO"
fi

if [ ! -f "$RES/pilot_math500/eval/full_lora.json" ]; then
  log "START OLMo-3-7B full LoRA eval (vLLM)"
  $PY "$SCR/pilot_olmo3_7b_math.py" --phase eval_full >> "$RES/extract.log" 2>&1
  log "DONE  OLMo-3-7B full LoRA eval (vLLM)"
fi

if [ ! -f "$RES/pilot_math500/static_vectors.pt" ]; then
  log "START OLMo-3-7B MATH static extraction (HF)"
  $PY "$SCR/pilot_olmo3_7b_math.py" --phase extract >> "$RES/extract.log" 2>&1
  log "DONE  OLMo-3-7B MATH static extraction (HF)"
fi

if [ ! -f "$RES/pilot_math500/summary.json" ]; then
  log "START OLMo-3-7B MATH-500 N=500 causal eval (vLLM)"
  $PY "$SCR/pilot_olmo3_7b_math.py" --phase causal >> "$RES/causal.log" 2>&1
  log "DONE  OLMo-3-7B MATH-500 N=500 causal eval (vLLM)"
fi

log "ALL OLMO-3-7B STUDY STAGES COMPLETE!"
