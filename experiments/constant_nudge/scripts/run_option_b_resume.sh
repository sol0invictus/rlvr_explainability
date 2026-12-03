#!/usr/bin/env bash
# Crash-safe, idempotent runner for all remaining Option B experiments.
# Checks for final output artifacts before each stage so re-running after a reboot/crash
# skips completed stages cleanly and resumes from the exact unfinished step.
set -euo pipefail

cd /home/rlvr_experiments
PY=".venv-vllm/bin/python"
RES="experiments/constant_nudge/results"
SCR="experiments/constant_nudge/scripts"
LOG="$RES/option_b_resume.log"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# ------------------------------------------------------------------
# 1. Stock Qwen3-4B-Instruct-2507: countdown control
# ------------------------------------------------------------------
if [ ! -f "$RES/stock_qwen/countdown_r8/adapter_model.safetensors" ]; then
  log "START stock_qwen countdown LoRA r=8"
  $PY train_grpo.py "$SCR/stock_qwen/config_cnt_r8.yaml" >> "$RES/stock_qwen/train_cnt_r8.log" 2>&1
  log "DONE  stock_qwen countdown LoRA r=8"
fi

if [ ! -f "$RES/stock_qwen/countdown_bias_rl/bias_vectors.pt" ]; then
  log "START stock_qwen countdown Bias-Only GRPO"
  $PY "$SCR/bias_rl/train_bias_grpo.py" "$SCR/stock_qwen/config_cnt_bias.yaml" >> "$RES/stock_qwen/train_cnt_bias.log" 2>&1
  log "DONE  stock_qwen countdown Bias-Only GRPO"
fi

if [ ! -f "$RES/stock_qwen/pilot_countdown/static_vectors.pt" ]; then
  log "START stock_qwen countdown extract"
  $PY "$SCR/stock_qwen/pilot_stock_qwen_cnt.py" --phase extract >> "$RES/stock_qwen/extract_cnt.log" 2>&1
  log "DONE  stock_qwen countdown extract"
fi

if [ ! -f "$RES/stock_qwen/pilot_countdown/summary.json" ]; then
  log "START stock_qwen countdown causal eval"
  $PY "$SCR/stock_qwen/pilot_stock_qwen_cnt.py" --phase causal >> "$RES/stock_qwen/causal_cnt.log" 2>&1
  log "DONE  stock_qwen countdown causal eval"
fi

# ------------------------------------------------------------------
# 2. Multi-seed (seeds 42 & 44): leg_counting (LoRA + Bias-RL)
# ------------------------------------------------------------------
for s in 42 44; do
  if [ ! -f "$RES/leg_counting_clean/r8_s${s}/adapter_model.safetensors" ]; then
    log "START leg_counting LoRA r=8 seed ${s}"
    $PY train_grpo.py "$SCR/config_leg_counting_r8_clean_s${s}.yaml" >> "$RES/leg_counting_clean/train_r8_s${s}.log" 2>&1
    log "DONE  leg_counting LoRA r=8 seed ${s}"
  fi
  if [ ! -f "$RES/bias_rl/leg_counting_clean_s${s}/bias_vectors.pt" ]; then
    log "START leg_counting Bias-Only GRPO seed ${s}"
    $PY "$SCR/bias_rl/train_bias_grpo.py" "$SCR/bias_rl/config_leg_counting_bias_s${s}.yaml" >> "$RES/bias_rl/train_leg_s${s}.log" 2>&1
    log "DONE  leg_counting Bias-Only GRPO seed ${s}"
  fi
done

if [ ! -f "$RES/geometry/multiseed/leg_counting/summary.json" ]; then
  log "START eval_multiseed leg_counting (seeds 42,43,44)"
  $PY "$SCR/eval_multiseed_pipeline.py" --task leg_counting --seeds 42 43 44 >> "$RES/geometry/multiseed_leg.log" 2>&1
  log "DONE  eval_multiseed leg_counting"
fi

# ------------------------------------------------------------------
# 3. Multi-seed (seeds 42 & 44): basic_arithmetic (Bias-RL)
# ------------------------------------------------------------------
for s in 42 44; do
  if [ ! -f "$RES/bias_rl/basic_arithmetic_clean_s${s}/bias_vectors.pt" ]; then
    log "START basic_arithmetic Bias-Only GRPO seed ${s}"
    $PY "$SCR/bias_rl/train_bias_grpo.py" "$SCR/bias_rl/config_basic_arithmetic_bias_s${s}.yaml" >> "$RES/bias_rl/train_arith_s${s}.log" 2>&1
    log "DONE  basic_arithmetic Bias-Only GRPO seed ${s}"
  fi
done

if [ ! -f "$RES/geometry/multiseed/basic_arithmetic/summary.json" ]; then
  log "START eval_multiseed basic_arithmetic (seeds 42,43,44)"
  $PY "$SCR/eval_multiseed_pipeline.py" --task basic_arithmetic --seeds 42 43 44 >> "$RES/geometry/multiseed_arith.log" 2>&1
  log "DONE  eval_multiseed basic_arithmetic"
fi

# ------------------------------------------------------------------
# 4. Multi-seed (seeds 42 & 44): Competition MATH-500 (N=500)
# ------------------------------------------------------------------
for s in 42 44; do
  if [ ! -f "$RES/real_math/math_r8_s${s}/adapter_model.safetensors" ]; then
    log "START MATH LoRA r=8 seed ${s}"
    $PY train_grpo.py "$SCR/real_math/config_math_r8_s${s}.yaml" >> "$RES/real_math/train_math_r8_s${s}.log" 2>&1
    log "DONE  MATH LoRA r=8 seed ${s}"
  fi
  if [ ! -f "$RES/real_math/math_bias_rl_s${s}/bias_vectors.pt" ]; then
    log "START MATH Bias-Only GRPO seed ${s}"
    $PY "$SCR/bias_rl/train_bias_grpo.py" "$SCR/real_math/config_math_bias_s${s}.yaml" >> "$RES/real_math/train_math_bias_s${s}.log" 2>&1
    log "DONE  MATH Bias-Only GRPO seed ${s}"
  fi
done

if [ ! -f "$RES/geometry/multiseed/math500/summary.json" ]; then
  log "START eval_multiseed math500 N=500 (seeds 42,43,44)"
  $PY "$SCR/eval_multiseed_pipeline.py" --task math500 --seeds 42 43 44 >> "$RES/geometry/multiseed_math.log" 2>&1
  log "DONE  eval_multiseed math500"
fi

log "ALL OPTION B EXPERIMENTS COMPLETE!"
