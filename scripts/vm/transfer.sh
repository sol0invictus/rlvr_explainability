#!/usr/bin/env bash
# Note-transfer evals (experiments/atom_decomposition/transfer.py), eval only, on a 1x A100 80GB VM with the data
# volume at /data and the checkpoint volume (55870) at /ckpt. Ends by deleting the VM (unless NO_DELETE=1).
#
#   tmux new -d -s transfer 'bash scripts/vm/transfer.sh'
#
# Models: the SFT start and the three step-300 checkpoints kept from the hint grid (strong q0.9, weak q0.9 and
# strong q0, all seed 1). Each eval: 500 puzzles at seed 9999, 8 samples at T=1.0, written to $R/eval/<name>.
# 38 evals of about 2 minutes each.
#
# DRY=1 R=<dir> runs every eval with the fake backend.
set -uo pipefail
DRY=${DRY:-0}
PY="python -m experiments.atom_decomposition"
if [ "$DRY" = 1 ]; then
    R=${R:?set R=<scratch dir> for a dry run}; BACKEND="--backend fake --fake_p_correct 0.6"; N=20
    SFT=none; CKPT=$R/ckpt
    J() { local name=$1; shift 2; echo "[$name] $*"; "$@"; }
else
    source /data/env.sh
    R=/data/rlvr/transfer; BACKEND="--backend vllm"; N=500
    SFT=/data/rlvr/sft_qwen3_4b; CKPT=/ckpt
    J() { bash scripts/vm/run_job.sh "$@"; }
fi
MODELS="sft=$SFT,strong_q09_s1=$CKPT/hint_strong_q09_seed1/checkpoint-300"
MODELS="$MODELS,weak_q09_s1=$CKPT/hint_weak_q09_seed1/checkpoint-300,strong_q00_s1=$CKPT/hint_strong_q00_seed1/checkpoint-300"
E=$R/eval; mkdir -p "$E"
DONE=$R/transfer.done
failed=()

finish() {
    printf 'failed=%s\nend=%s\n' "${failed[*]:-none}" "$(date -u +%FT%TZ)" > "$DONE"
    [ "$DRY" = 1 ] && return
    sync
    [ "${NO_DELETE:-0}" = 1 ] && return
    sleep "${HOLD:-300}"
    cd "$HOME"
    bash "$HOME/self_delete.sh"
}
trap finish EXIT
rm -f "$DONE"

if [ "$DRY" != 1 ]; then   # every checkpoint must be there before anything runs
    for p in $(echo "$MODELS" | tr ',' '\n' | cut -d= -f2); do
        [ -f "$p/config.json" ] || { failed+=(missing_$(basename "$(dirname "$p")")); }
    done
    [ ${#failed[@]} -eq 0 ] || exit 1
fi

$PY.transfer plan "$MODELS" > $R/plan.txt || { failed+=(plan); exit 1; }
[ -s $R/plan.txt ] || { failed+=(empty_plan); exit 1; }
exec 3< $R/plan.txt
while IFS='|' read -r -u 3 name model task note; do
    out=$E/$name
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
echo "TRANSFER DONE (failed: ${failed[*]:-none})"
