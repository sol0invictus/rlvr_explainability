#!/usr/bin/env bash
# Batch 6b: the second model (results doc section 19, part D; experiments/atom_decomposition/second_model.py), on a
# 1x A100 80GB VM with the data volume (52520) at /data and local disk at /ephemeral. Ends by deleting the VM (unless
# NO_DELETE=1). Everything but the model is the Qwen3-4B pipeline: the same warm-up data and recipe, the same GRPO
# configs (correctness only, lr 5e-6, 4 prompts x 8 completions, 300 steps, 2,048 tokens), the same evals.
#
#   scp ~/.cache/huggingface/token <vm>:~/.hf_token     (gated model; read once by the fetch job, then deleted)
#   tmux new -d -s batch6b 'BUDGET_H=16 bash scripts/vm/batch6b.sh'
#
# 1. Warm-up data: data_gen/data/sft_warmup.jsonl (generated if missing; sha256 must match the Qwen warm-up's).
# 2. fetch: MODEL_KEY's model (default llama32_3b = meta-llama/Llama-3.2-3B-Instruct) to /ephemeral, date pinned in
#    its chat template; the rendered prompt is checked for today's date. The HF token is removed after this step.
# 3. Warm-up (train_sft.py, the Qwen3-4B recipe) to /ephemeral; nothing large goes to /data (52520 is nearly full).
# 4. Gate on the standard eval, no note (16 samples + T=0.1): >= 90% closed answer tags, accuracy >= 30% overall and
#    >= 3% on big-product. A failed gate ends the batch (about 0.7 h spent); the fallback model is a new launch
#    with MODEL_KEY=smollm3_3b, after a look at why.
# 5. Probe: the six candidate notes on the probe set; second_model.py select picks the weak note (2-5% band) and
#    writes $R/chosen.json; if no note reaches 1%, the batch stops. The start with that note on the standard eval
#    (16 + T=0.1) gives the noted r0.
# 6. Runs in the order of RUNS (each checked against BUDGET_H first; see scripts/vm/budget.sh): no note at q0.9 and
#    the weak note at q0.9 and q0 come first, both seeds, then the weak note at q0.6. Evals as in batch 4: noted
#    runs with the note at 25 50 100 150 200 (8 samples) and 300 (16 + T=0.1), without it at 100 and 300; the
#    no-note run without a note at every step. $E/<run>/step<N>/{hint,std}. Checkpoints are deleted after the evals.
#
# DRY=1 R=<dir> prints the fetch and training commands and runs the evals with the fake backend (which passes the
# gate but never answers -1, so select aborts; a dry run then goes on with c3 as a stand-in).
set -uo pipefail
DRY=${DRY:-0}
MODEL_KEY=${MODEL_KEY:-llama32_3b}
RUNS=${RUNS:-"nonote_q09_seed1 weak_q09_seed1 weak_q00_seed1 nonote_q09_seed2 weak_q09_seed2 weak_q00_seed2 weak_q06_seed1 weak_q06_seed2"}
BUDGET_H=${BUDGET_H:-0}
USED_H0=${USED_H0:-0.3}
EST_RUN=1.8   # hours per 300-step run of a 3B model incl. its evals (Qwen3-4B: 2.0-3.3 h)
STEPS="25 50 100 150 200 300"
WARM=data_gen/data/sft_warmup.jsonl
PY="python -m experiments.atom_decomposition"
SM="python -m experiments.atom_decomposition.second_model"
BASE=experiments/atom_decomposition/configs
if [ "$DRY" = 1 ]; then
    R=${R:?set R=<scratch dir> for a dry run}; CK=$R/ephemeral; WARM=$R/sft_warmup.jsonl
    BACKEND="--backend fake --fake_p_correct 0.6"; N=20; NP=30
    J() { local name=$1; shift 2; echo "[$name] $*"
          case "$1 $2 $3" in "python train_grpo.py "*|"python train_sft.py "*|"env HF_HOME="*) ;; *) "$@";; esac; }
else
    source /data/env.sh
    R=${R:-/data/rlvr/batch6b}; CK=/ephemeral/batch6b
    sudo mkdir -p $CK /ephemeral/hf && sudo chown "$USER" $CK /ephemeral/hf   # fetch downloads to /ephemeral/hf
    BACKEND="--backend vllm"; N=500; NP=1000
    J() { bash scripts/vm/run_job.sh "$@"; }
fi
M=$MODEL_KEY; BASEM=$CK/base_$M; START=$CK/sft_$M
E=$R/eval/$M; P=$R/probe/$M; CFG=$R/configs
STD="full --tasks basic_arithmetic --n $N --seed 9999 --k 8 $BACKEND"
STD_LAST="full --tasks basic_arithmetic --n $N --seed 9999 --k 16 --t01 $BACKEND"
PROBE="full --tasks basic_arithmetic --n $NP --seed 7777 --k 8 $BACKEND"
mkdir -p "$R" "$E" "$P" "$CFG" "$CK"
DONE=$R/batch6b_$M.done
source scripts/vm/budget.sh   # used_h, fits
failed=()

drop_token() { [ "$DRY" = 1 ] || rm -f "$HOME/.hf_token"; unset HF_TOKEN; }
finish() {
    drop_token
    printf 'model=%s\nfailed=%s\nskipped=%s\nused_h=%s\nend=%s\n' "$M" "${failed[*]:-none}" "${skipped[*]:-none}" \
        "$(used_h)" "$(date -u +%FT%TZ)" > "$DONE"
    [ "$DRY" = 1 ] && return
    nvidia-smi > /data/logs/nvidia_smi_end_batch6b.txt 2>&1 || true
    sync
    [ "${NO_DELETE:-0}" = 1 ] && return
    sleep "${HOLD:-300}"
    cd "$HOME"   # leave /data so it can be unmounted
    bash "$HOME/self_delete.sh"
}
trap finish EXIT
rm -f "$DONE"

ev() {   # ev <name> <limit> <out_dir> <args...>: run an eval unless its manifest exists
    local name=$1 limit=$2 out=$3; shift 3
    [ -f $out/manifest.json ] || J $name $limit "$@" --out_dir $out || failed+=($name)
}
cand() { python -c "from experiments.atom_decomposition.hint import CANDIDATES; print(CANDIDATES['$1'])"; }
chosen() { python -c "import json; print(json.load(open('$R/chosen_$M.json'))['weak']['text'])"; }
sha() { { sha256sum "$1" 2>/dev/null || shasum -a 256 "$1"; } | cut -d' ' -f1; }
WARM_SHA=$(python -c "from experiments.atom_decomposition.second_model import WARMUP_SHA; print(WARMUP_SHA)")

# --- 1. warm-up data ---
if [ ! -f $WARM ] || [ "$(sha $WARM)" != "$WARM_SHA" ]; then
    python data_gen/generate_sft_warmup.py --output $WARM --num_samples 1000 --seed 42 > $R/warmup_data.log 2>&1
fi
[ "$(sha $WARM)" = "$WARM_SHA" ] || { failed+=(warmup_sha); exit 1; }

# --- 2. the model, date pinned ---
if [ "$DRY" != 1 ] && [ ! -f $BASEM/config.json ]; then
    [ -f "$HOME/.hf_token" ] && export HF_TOKEN=$(cat "$HOME/.hf_token")
    fits fetch_$M 0.2 || exit 1
    J fetch_$M 30m env HF_HOME=/ephemeral/hf $SM fetch $M $BASEM || { failed+=(fetch_$M); exit 1; }
fi
drop_token
[ "$DRY" = 1 ] && J fetch_$M 30m env HF_HOME=/ephemeral/hf $SM fetch $M $BASEM
if [ "$DRY" != 1 ]; then
    $SM prompt $BASEM > $R/prompt_base_$M.txt 2>&1 || { failed+=(date_not_pinned); exit 1; }
fi

# --- 3. warm-up ---
$SM sftcfg $BASEM $START $CFG/sft_$M.yaml || { failed+=(sftcfg); exit 1; }
if [ "$DRY" = 1 ] || [ ! -f $START/config.json ]; then
    fits sft_$M 0.3 || exit 1
    J sft_$M 1h python train_sft.py $CFG/sft_$M.yaml || { failed+=(sft_$M); exit 1; }
fi
if [ "$DRY" != 1 ]; then
    $SM pin $START && $SM prompt $START > $R/prompt_start_$M.txt 2>&1 || { failed+=(date_not_pinned_start); exit 1; }
fi
model=$START; [ "$DRY" = 1 ] && model=none

# --- 4. gate (no note; also the no-note r0) ---
fits gate_and_probe_$M 0.6 || exit 1
ev eval_${M}_start_std 30m $E/start/step000/std $PY.eval_atoms $STD_LAST --model $model
J gate_$M 10m $SM gate $E/start/step000/std $R/gate_$M.json || { failed+=(gate_$M); exit 1; }

# --- 5. probe and the weak note ---
for key in c1 c2 c3 c4 c5 c6; do
    ev probe_${M}_$key 20m $P/$key $PY.eval_atoms $PROBE --model $model --hint "$(cand $key)"
done
if ! J select_$M 10m $SM select $P $R/chosen_$M.json; then
    if [ "$DRY" = 1 ]; then
        echo "[dry] select aborted as expected with the fake backend; using c3 as a stand-in"
        python -c "import json; from experiments.atom_decomposition.hint import CANDIDATES as C
json.dump({'weak': {'key': 'c3', 'text': C['c3'], 'rate_big': 0.03}}, open('$R/chosen_$M.json', 'w'))"
    else
        failed+=(probe_abort); exit 1
    fi
fi
ev eval_${M}_start_hint 30m $E/start/step000/hint $PY.eval_atoms $STD_LAST --model $model --hint "$(chosen)"

# --- 6. configs and runs ---
$SM grpocfg $BASE/arith_planted_q09.yaml $START $CFG/${M}_nonote_q09.yaml || { failed+=(grpocfg_nonote); exit 1; }
for q in 09 00 06; do
    $SM grpocfg $BASE/arith_planted_q$q.yaml $START $CFG/${M}_weak_q$q.yaml $R/chosen_$M.json \
        || { failed+=(grpocfg_weak_q$q); exit 1; }
done
text=$(chosen)
for cell in $RUNS; do
    c=${cell%_seed*}; seed=${cell#*_seed}; run=${M}_$cell
    [ -f $E/$run/step300/std/manifest.json ] && continue   # a rerun skips finished runs
    if [ ! -f $CK/$run/checkpoint-300/config.json ]; then
        fits train_$run $EST_RUN || continue
        J train_$run 4h python train_grpo.py $CFG/${M}_$c.yaml --seed $seed --output_dir $CK/$run \
            || failed+=(train_$run)
    fi
    mkdir -p $R/$run
    cp $CK/$run/trainer_state.json $CK/$run/effective_config.json $R/$run/ 2>/dev/null || true
    cp -r $CK/$run/generations $R/$run/ 2>/dev/null || true
    [ -f $R/$run/effective_config.json ] && { python scripts/vm/check_effective_config.py \
        $R/$run/effective_config.json > $R/$run/effective_config_check.txt 2>&1 || failed+=(cfgcheck_$run); }
    for n in $STEPS; do
        ck=$CK/$run/checkpoint-$n
        [ "$DRY" = 1 ] || [ -d $ck ] || { failed+=(missing_$run-$n); continue; }
        [ "$DRY" = 1 ] && ck=none
        args=$STD; [ $n = 300 ] && args=$STD_LAST
        case $c in
            nonote_*) ev eval_${run}_std_$n 40m $E/$run/step$n/std $PY.eval_atoms $args --model $ck ;;
            *)  ev eval_${run}_hint_$n 40m $E/$run/step$n/hint $PY.eval_atoms $args --model $ck --hint "$text"
                case $n in 100|300) ev eval_${run}_std_$n 40m $E/$run/step$n/std $PY.eval_atoms $args --model $ck ;; esac ;;
        esac
    done
    [ "$DRY" = 1 ] || { [ -f $E/$run/step300/std/manifest.json ] && rm -rf $CK/$run/checkpoint-*; }
done
echo "BATCH6B DONE ($M; failed: ${failed[*]:-none}; skipped: ${skipped[*]:-none}; $(used_h) h)"
