#!/usr/bin/env bash
# Batch 5: the seeded start (results doc section 17), on a 1x A100 80GB VM with the data volume at /data and local
# disk at /ephemeral. Ends by deleting the VM (unless NO_DELETE=1). No note in any prompt, in training or eval.
#
#   tmux new -d -s batch5 'bash scripts/vm/batch5.sh'
#
# 1. gen: the SFT start, one T=1.0 sample on each of 3000 basic_arithmetic puzzles (seed 20000), no hint.
# 2. For each start in seeded.STARTS (key, seeding share f, lr, epochs): the SFT file for f (seeded.py data), a second
#    warm-up from the SFT start (train_sft.py, on the start's own samples), and a probe of the new start on the
#    probe set (1000 puzzles, seed 7777, 8 samples at T=1.0).
# 3. seeded.py select picks one start by its fixed rule and writes $R/chosen.json; if it aborts (no start reaches
#    1%), the batch stops here.
# 4. The chosen start on the standard eval (500 puzzles, seed 9999), 16 samples + 1 at T=0.1: the starting rate r0.
# 5. Runs (GRPO, correctness only, 300 steps, 2,048 tokens): q {0.9, 0} x seeds 1 and 2, in the order of RUNS.
#    Evals on the standard eval at steps 25 50 100 150 200 (8 samples at T=1.0) and 300 (16 + T=0.1), no hint,
#    in $E/<run>/step<N>/std. A run's checkpoints are deleted once its step 300 is evaluated; none are kept.
#
# DRY=1 R=<dir> prints the training commands and runs the evals with the fake backend (which never answers -1, so
# select aborts; a dry run then continues with f=0.2 as a stand-in to test the rest).
set -uo pipefail
DRY=${DRY:-0}
RUNS=${RUNS:-"q09_seed1 q00_seed1 q09_seed2 q00_seed2"}
STEPS="25 50 100 150 200 300"
PY="python -m experiments.atom_decomposition"
SM="python -m experiments.atom_decomposition.seeded"
if [ "$DRY" = 1 ]; then
    R=${R:?set R=<scratch dir> for a dry run}; CK=$R/ephemeral; SFT=none
    BACKEND="--backend fake --fake_p_correct 0.6"; N=20; NP=30; NG=40
    J() { local name=$1; shift 2; echo "[$name] $*"
          case "$1 $2" in "python train_grpo.py"|"python train_sft.py") ;; *) "$@";; esac; }
else
    source /data/env.sh
    R=/data/rlvr/batch5; CK=/ephemeral/batch5; SFT=/data/rlvr/sft_qwen3_4b
    sudo mkdir -p $CK && sudo chown "$USER" $CK
    BACKEND="--backend vllm"; N=500; NP=1000; NG=3000
    J() { bash scripts/vm/run_job.sh "$@"; }
fi
# after /data/env.sh: before it, `python` is not on the VM's PATH (the first launch, Dec 1, got an empty list here)
SPECS=$($SM starts)   # key:f:lr:epochs ...
E=$R/eval; P=$R/probe; CFG=$R/configs; D=$R/data; ST=$CK/starts
STD="full --tasks basic_arithmetic --n $N --seed 9999 --k 8 $BACKEND"
STD_LAST="full --tasks basic_arithmetic --n $N --seed 9999 --k 16 --t01 $BACKEND"
PROBE="full --tasks basic_arithmetic --n $NP --seed 7777 --k 8 $BACKEND"
GEN="full --tasks basic_arithmetic --n $NG --seed 20000 --k 1 $BACKEND"
mkdir -p "$R" "$E" "$P" "$CFG" "$D" "$CK" "$ST"
DONE=$R/batch5.done
failed=()

finish() {
    printf 'failed=%s\nend=%s\n' "${failed[*]:-none}" "$(date -u +%FT%TZ)" > "$DONE"
    [ "$DRY" = 1 ] && return
    nvidia-smi > /data/logs/nvidia_smi_end_batch5.txt 2>&1 || true
    sync
    [ "${NO_DELETE:-0}" = 1 ] && return
    sleep "${HOLD:-300}"
    cd "$HOME"   # leave /data so it can be unmounted
    bash "$HOME/self_delete.sh"
}
trap finish EXIT
rm -f "$DONE"
[ -n "$SPECS" ] || { failed+=(no_starts); exit 1; }

ev() {   # ev <name> <limit> <out_dir> <args...>: run an eval unless its manifest exists
    local name=$1 limit=$2 out=$3; shift 3
    [ -f $out/manifest.json ] || J $name $limit "$@" --out_dir $out || failed+=($name)
}

# --- 1. the SFT start's own samples ---
ev seeded_gen 30m $R/gen $PY.eval_atoms $GEN --model $SFT
[ -f $R/gen/full_results.jsonl ] || { failed+=(gen_missing); exit 1; }

# --- 2. the seeded starts, and their probes ---
for spec in $SPECS; do
    IFS=: read -r key f lr ep <<< "$spec"
    if [ ! -f $D/f$f.jsonl ]; then
        $SM data $R/gen/full_results.jsonl $f $D/f$f.jsonl > $D/f${f}_data.log 2>&1 || { failed+=(data_$f); exit 1; }
    fi
    $SM sftcfg $D/f$f.jsonl $ST/$key $CFG/sft_$key.yaml $lr $ep || { failed+=(sftcfg_$key); exit 1; }
    if [ "$DRY" != 1 ] && [ ! -f $ST/$key/config.json ]; then
        J seeded_sft_$key 1h python train_sft.py $CFG/sft_$key.yaml || { failed+=(sft_$key); exit 1; }
    elif [ "$DRY" = 1 ]; then
        J seeded_sft_$key 1h python train_sft.py $CFG/sft_$key.yaml
    fi
    model=$ST/$key; [ "$DRY" = 1 ] && model=none
    ev seeded_probe_$key 20m $P/$key $PY.eval_atoms $PROBE --model $model
done

# --- 3. choose ---
if ! J seeded_select 10m $SM select $P $ST $R/chosen.json; then
    if [ "$DRY" = 1 ]; then
        echo "[dry] select aborted as expected with the fake backend; using f=0.2 as a stand-in"
        python -c "import json; json.dump({'chosen': {'key': 'f0.2', 'f': 0.2, 'path': '$ST/f0.2', 'rate_big': 0.06}}, open('$R/chosen.json', 'w'))"
    else
        failed+=(select_abort); echo "select aborted: $(grep -m1 abort $R/chosen.json 2>/dev/null)"; exit 1
    fi
fi
START=$(python -c "import json; print(json.load(open('$R/chosen.json'))['chosen']['path'])")
[ "$DRY" = 1 ] || [ -f $START/config.json ] || { failed+=(start_missing); exit 1; }
# the other starts are not needed any more
for spec in $SPECS; do key=${spec%%:*}; [ "$ST/$key" = "$START" ] || rm -rf "$ST/$key"; done

# --- 4. starting rate r0 on the standard eval ---
model=$START; [ "$DRY" = 1 ] && model=none
ev eval_seeded_start 30m $E/start/step000/std $PY.eval_atoms $STD_LAST --model $model

# --- 5. configs and runs ---
for q in 09 00; do
    $SM grpocfg experiments/atom_decomposition/configs/arith_planted_q$q.yaml $R/chosen.json $CFG/seeded_q$q.yaml \
        || { failed+=(grpocfg_$q); exit 1; }
done
for cell in $RUNS; do
    q=${cell%_seed*}; seed=${cell#*_seed}; run=seeded_${cell}
    [ -f $E/$run/step300/std/manifest.json ] && continue   # a rerun skips finished runs
    if [ ! -f $CK/$run/checkpoint-300/config.json ]; then
        J train_$run 4h python train_grpo.py $CFG/seeded_$q.yaml --seed $seed --output_dir $CK/$run \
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
        ev eval_${run}_std_$n 40m $E/$run/step$n/std $PY.eval_atoms $args --model $ck
    done
    # drop the checkpoints once step 300 is evaluated (kept for a rerun otherwise)
    [ "$DRY" = 1 ] || { [ -f $E/$run/step300/std/manifest.json ] && rm -rf $CK/$run/checkpoint-*; }
done
echo "BATCH5 DONE (failed: ${failed[*]:-none})"
