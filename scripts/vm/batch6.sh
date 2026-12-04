#!/usr/bin/env bash
# Batch 6a: hardening Paper 2 (results doc section 19, parts C, B, B2 and A), on a 1x A100 80GB VM with the data
# volume (52520) at /data and local disk at /ephemeral. Ends by deleting the VM (unless NO_DELETE=1). Qwen3-4B
# SFT start throughout; every run is GRPO, correctness only, lr 5e-6, 4 prompts x 8 completions, 2,048 tokens.
#
#   tmux new -d -s batch6 'BUDGET_H=17 bash scripts/vm/batch6.sh'
#
# Parts, run in the order of PARTS (default "C B B2 A"):
#   C   The seeded start (f = 0.5) rebuilt from batch 5's data file (/data/rlvr/batch5/data/f0.5.jsonl, sha256
#       checked) with the same warm-up config, then its rate r0 on the standard eval (16 samples + T=0.1). Gate: r0
#       (big-product, T=1.0) in [2%, 5%] (seeded.py r0gate); outside it, C stops and the other parts go on. Runs:
#       q = 0.9, seeds 1 and 2, 600 steps, no note anywhere. Evals without a note at 25 50 100 150 200 300 400 500
#       (8 samples) and 600 (16 + T=0.1), $E/seeded600_q09_seed<k>/step<N>/std.
#   B   Third seed at q = 0.9 under both notes (batch 4's chosen weak c3 and strong c5): hint_<weak|strong>_q09_seed3,
#       with batch 4's evals (note at every eval step, 8 samples, 16 + T=0.1 at 300; no note at 100 and 300). Step 300
#       stays on /ephemeral for B2.
#   B2  The note-transfer evals (transfer.py plan, 16 evals) on B's two step-300 checkpoints, $R/transfer/eval.
#   A   q = 0.3 under both notes, seeds 1 and 2 (weak s1, strong s1, weak s2, strong s2), batch 4's evals. A seed's
#       pair starts only if both runs fit in the budget (scripts/vm/budget.sh room), so no seed has one note only.
# Checkpoints stay on /ephemeral and are deleted once a run's evals are done; nothing goes to /ckpt.
#
# Budget: BUDGET_H (hours, 0 = none) caps this script's wall clock. Before each training run (and before B2) the
# script checks that the hours used so far (counted from USED_H0, default 0.3 h for VM setup) plus the job's estimate
# (EST_*, from batch 4 and 5 timings incl. evals) fit in BUDGET_H, and skips the job otherwise (listed in the .done
# file and $R/budget_skips.txt), so the money goes to finished runs, not half-trained ones. Launch with a watchdog
# of BUDGET_H + 1 h as the hard stop. At $1.39/h: BUDGET_H 17 = $23.6, 22 = $30.6.
#
# DRY=1 R=<dir> prints the training commands and runs the evals with the fake backend (which never answers -1, so
# the r0 gate fails; a dry run then goes on with the stand-in start). In a dry run each job's estimate is added to the
# hours used, so the .done file's used_h is the projected total and BUDGET_H shows what would be skipped.
set -uo pipefail
DRY=${DRY:-0}
PARTS=${PARTS:-"C B B2 A"}
BUDGET_H=${BUDGET_H:-0}
USED_H0=${USED_H0:-0.3}
EST_C=2.5; EST_B=2.1; EST_B2=1.0; EST_A=2.8   # hours per training run incl. its evals (B2: all 16 evals)
STEPS="25 50 100 150 200 300"
LONG_STEPS="25 50 100 150 200 300 400 500 600"
DATA_SHA=51e25ebc86582ef39ebc89b01fec408e928cbe07cfa8140df84ea583117c783f   # batch 5's f0.5.jsonl
PY="python -m experiments.atom_decomposition"
SM="python -m experiments.atom_decomposition.seeded"
HM="python -m experiments.atom_decomposition.hint"
BASE=experiments/atom_decomposition/configs
if [ "$DRY" = 1 ]; then
    R=${R:?set R=<scratch dir> for a dry run}; CK=$R/ephemeral; SFT=none
    B4=${B4:-notes/batch4/rlvr/batch4}; B5=${B5:-notes/batch5/rlvr/batch5}
    BACKEND="--backend fake --fake_p_correct 0.6"; N=20
    J() { local name=$1; shift 2; echo "[$name] $*"
          case "$1 $2" in "python train_grpo.py"|"python train_sft.py") ;; *) "$@";; esac; }
else
    source /data/env.sh
    R=${R:-/data/rlvr/batch6}; CK=/ephemeral/batch6; SFT=/data/rlvr/sft_qwen3_4b
    B4=/data/rlvr/batch4; B5=/data/rlvr/batch5
    sudo mkdir -p $CK && sudo chown "$USER" $CK
    BACKEND="--backend vllm"; N=500
    J() { bash scripts/vm/run_job.sh "$@"; }
fi
E=$R/eval; CFG=$R/configs; ST=$CK/start; TE=$R/transfer/eval
STD="full --tasks basic_arithmetic --n $N --seed 9999 --k 8 $BACKEND"
STD_LAST="full --tasks basic_arithmetic --n $N --seed 9999 --k 16 --t01 $BACKEND"
mkdir -p "$R" "$E" "$CFG" "$CK" "$TE"
DONE=$R/batch6.done
source scripts/vm/budget.sh   # used_h, fits
failed=()

finish() {
    printf 'failed=%s\nskipped=%s\nused_h=%s\nend=%s\n' "${failed[*]:-none}" "${skipped[*]:-none}" "$(used_h)" \
        "$(date -u +%FT%TZ)" > "$DONE"
    [ "$DRY" = 1 ] && return
    nvidia-smi > /data/logs/nvidia_smi_end_batch6.txt 2>&1 || true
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
chosen() { python -c "import json; print(json.load(open('$B4/chosen.json'))['$1']['text'])"; }
keep_logs() {   # keep_logs <run>: trainer state, effective config (checked) and logged generations
    local run=$1
    mkdir -p $R/$run
    cp $CK/$run/trainer_state.json $CK/$run/effective_config.json $R/$run/ 2>/dev/null || true
    cp -r $CK/$run/generations $R/$run/ 2>/dev/null || true
    [ -f $R/$run/effective_config.json ] && { python scripts/vm/check_effective_config.py \
        $R/$run/effective_config.json > $R/$run/effective_config_check.txt 2>&1 || failed+=(cfgcheck_$run); }
}

hint_run() {   # hint_run <weak|strong> <qq> <seed> <est_h>: one hint-grid run as in batch 4 (step 300 kept)
    local h=$1 q=$2 seed=$3 est=$4 run=hint_$1_q$2_seed$3 text n ck args
    text=$(chosen $h)
    [ -f $CFG/hint_${h}_q$q.yaml ] || $HM config $BASE/arith_planted_q$q.yaml $B4/chosen.json $h \
        $CFG/hint_${h}_q$q.yaml || { failed+=(config_${h}_q$q); return 1; }
    [ -f $E/$run/step300/hint/manifest.json ] && [ -f $E/$run/step300/std/manifest.json ] && return 0
    if [ ! -f $CK/$run/checkpoint-300/config.json ]; then
        fits train_$run $est || return 1
        J train_$run 4h python train_grpo.py $CFG/hint_${h}_q$q.yaml --seed $seed --output_dir $CK/$run \
            || failed+=(train_$run)
    fi
    keep_logs $run
    for n in $STEPS; do
        ck=$CK/$run/checkpoint-$n
        [ "$DRY" = 1 ] || [ -d $ck ] || { failed+=(missing_$run-$n); continue; }
        [ "$DRY" = 1 ] && ck=none
        args=$STD; [ $n = 300 ] && args=$STD_LAST
        ev eval_${run}_hint_$n 40m $E/$run/step$n/hint $PY.eval_atoms $args --model $ck --hint "$text"
        case $n in 100|300) ev eval_${run}_std_$n 40m $E/$run/step$n/std $PY.eval_atoms $args --model $ck ;; esac
    done
    [ "$DRY" = 1 ] || rm -rf $CK/$run/checkpoint-{25,50,100,150,200}
}
drop_300() { [ "$DRY" = 1 ] || [ ! -f $E/$1/step300/hint/manifest.json ] || rm -rf $CK/$1/checkpoint-300; }

part_C() {
    local data=$B5/data/f0.5.jsonl start=$ST/f0.5 model run seed n ck args
    [ -f $data ] || { failed+=(c_data_missing); return 1; }
    [ "$(sha256sum $data 2>/dev/null | cut -d' ' -f1 || shasum -a 256 $data | cut -d' ' -f1)" = $DATA_SHA ] \
        || { failed+=(c_data_sha); return 1; }
    [ -f $E/seeded600_q09_seed1/step600/std/manifest.json ] && [ -f $E/seeded600_q09_seed2/step600/std/manifest.json ] \
        && return 0
    $SM sftcfg $data $start $CFG/sft_f0.5.yaml || { failed+=(c_sftcfg); return 1; }
    if [ "$DRY" = 1 ] || [ ! -f $start/config.json ]; then   # also after a lost VM (the start lives on /ephemeral)
        fits seeded_sft_rebuild 0.3 || return 1
        J seeded_sft_rebuild 1h python train_sft.py $CFG/sft_f0.5.yaml || { failed+=(c_sft); return 1; }
    fi
    model=$start; [ "$DRY" = 1 ] && model=none
    ev eval_seeded_start 30m $E/seeded_start/step000/std $PY.eval_atoms $STD_LAST --model $model
    if ! J seeded_r0gate 10m $SM r0gate $E/seeded_start/step000/std 0.02 0.05 $R/r0_gate.json; then
        if [ "$DRY" = 1 ]; then echo "[dry] r0 gate failed as expected with the fake backend; going on"
        else failed+=(c_gate); rm -rf $start; return 1; fi
    fi
    # batch 5's choice record, pointing at the rebuilt start (the config header cites its probe rate)
    python -c "import json; c = json.load(open('$B5/chosen.json')); c['chosen'].update(path='$start', rebuilt=True)
c['r0_gate'] = json.load(open('$R/r0_gate.json')) if __import__('os').path.exists('$R/r0_gate.json') else None
json.dump(c, open('$R/chosen_seeded.json', 'w'), indent=2)" || { failed+=(c_chosen); return 1; }
    $SM grpocfg $BASE/arith_planted_q09.yaml $R/chosen_seeded.json $CFG/seeded600_q09.yaml 600 \
        || { failed+=(c_grpocfg); return 1; }
    for seed in 1 2; do
        run=seeded600_q09_seed$seed
        [ -f $E/$run/step600/std/manifest.json ] && continue
        if [ ! -f $CK/$run/checkpoint-600/config.json ]; then
            fits train_$run $EST_C || continue
            J train_$run 6h python train_grpo.py $CFG/seeded600_q09.yaml --seed $seed --output_dir $CK/$run \
                || failed+=(train_$run)
        fi
        keep_logs $run
        for n in $LONG_STEPS; do
            ck=$CK/$run/checkpoint-$n
            [ "$DRY" = 1 ] || [ -d $ck ] || { failed+=(missing_$run-$n); continue; }
            [ "$DRY" = 1 ] && ck=none
            args=$STD; [ $n = 600 ] && args=$STD_LAST
            ev eval_${run}_std_$n 40m $E/$run/step$n/std $PY.eval_atoms $args --model $ck
        done
        [ "$DRY" = 1 ] || { [ -f $E/$run/step600/std/manifest.json ] && rm -rf $CK/$run/checkpoint-*; }
    done
    [ "$DRY" = 1 ] || rm -rf $start
}

part_B() { for h in weak strong; do hint_run $h 09 3 $EST_B; done; }

part_B2() {
    local models="" h ck name model task note out m
    for h in strong weak; do
        ck=$CK/hint_${h}_q09_seed3/checkpoint-300
        [ "$DRY" = 1 ] || [ -f $ck/config.json ] || { failed+=(b2_missing_$h); continue; }
        models="$models${models:+,}${h}_q09_s3=$ck"
    done
    [ -n "$models" ] || return 1
    fits transfer_evals $EST_B2 || { for h in weak strong; do drop_300 hint_${h}_q09_seed3; done; return 1; }
    $PY.transfer plan "$models" > $R/transfer/plan.txt || { failed+=(b2_plan); return 1; }
    exec 3< $R/transfer/plan.txt
    while IFS='|' read -r -u 3 name model task note; do
        out=$TE/$name
        [ -f $out/manifest.json ] && continue
        m=$model; [ "$DRY" = 1 ] && m=none
        if [ -n "$note" ]; then
            J transfer_$name 20m $PY.eval_atoms full --tasks $task --n $N --seed 9999 --k 8 $BACKEND --model $m \
                --hint "$note" --out_dir $out < /dev/null || failed+=($name)
        else
            J transfer_$name 20m $PY.eval_atoms full --tasks $task --n $N --seed 9999 --k 8 $BACKEND --model $m \
                --out_dir $out < /dev/null || failed+=($name)
        fi
    done
    exec 3<&-
    [ "$DRY" = 1 ] || [ "$(ls $TE | wc -l)" -ge 16 ] && for h in weak strong; do drop_300 hint_${h}_q09_seed3; done
}

part_A() {   # a seed's two runs (weak, strong) go ahead together or not at all (section 19 amendment)
    local seed h need
    for seed in 1 2; do
        need=0
        for h in weak strong; do
            [ -f $E/hint_${h}_q03_seed$seed/step300/std/manifest.json ] || need=$(awk -v a=$need -v b=$EST_A 'BEGIN { print a + b }')
        done
        room q03_seed${seed}_pair $need || continue
        for h in weak strong; do
            hint_run $h 03 $seed $EST_A && drop_300 hint_${h}_q03_seed$seed
        done
    done
}

for p in $PARTS; do
    echo "=== part $p ($(used_h) h used) ==="
    part_$p || echo "part $p stopped early (failed: ${failed[*]:-none}; skipped: ${skipped[*]:-none})"
done
# B's step 300 is only for B2: never leave it behind
[ "$DRY" = 1 ] || rm -rf $CK/hint_*_q09_seed3/checkpoint-300
echo "BATCH6 DONE (failed: ${failed[*]:-none}; skipped: ${skipped[*]:-none}; $(used_h) h)"
