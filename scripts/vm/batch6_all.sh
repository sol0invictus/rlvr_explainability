#!/usr/bin/env bash
# Batch 6 on one VM under one budget (results doc section 19): part D (batch6b.sh) first, capped at D_H hours, then
# parts C B B2 A (batch6.sh) with what is left of TOTAL_H, counting from VM setup. Both scripts skip any training
# run that would not fit (scripts/vm/budget.sh); batch6.sh deletes the VM at the end. The hard stop is a watchdog
# of TOTAL_H + 0.5 h started beside it. At ~$1.44/h (A100 $1.40/h from Dec 4, plus CPU and disk), TOTAL_H 32 is
# $46.1 and the watchdog's 32.5 h ($46.8) is the most it can cost; volume storage (~$0.81/day) is on top.
#
#   scp ~/.cache/huggingface/token <vm>:~/.hf_token
#   tmux new -d -s wd6 'sleep 32.5h; bash ~/self_delete.sh'
#   tmux new -d -s batch6 'TOTAL_H=32 bash scripts/vm/batch6_all.sh'
#
# DRY=1 R=<dir> dry-runs both (R/b6b and R/b6) and prints the projected hours.
set -uo pipefail
TOTAL_H=${TOTAL_H:?set TOTAL_H}
D_H=${D_H:-16}
USED_H0=${USED_H0:-0.3}
PARTS=${PARTS:-"C B B2 A"}
MODEL_KEY=${MODEL_KEY:-llama32_3b}
if [ "${DRY:-0}" = 1 ]; then RB=$R/b6b; RA=$R/b6; mkdir -p $RB $RA; else RB=/data/rlvr/batch6b; RA=/data/rlvr/batch6; fi
cap=$(awk -v a=$D_H -v b=$TOTAL_H 'BEGIN { print (a < b ? a : b) }')
R=$RB NO_DELETE=1 BUDGET_H=$cap USED_H0=$USED_H0 MODEL_KEY=$MODEL_KEY bash scripts/vm/batch6b.sh
used=$(sed -n 's/^used_h=//p' $RB/batch6b_$MODEL_KEY.done 2>/dev/null)
echo "batch 6b used ${used:-?} h of $cap; batch 6a gets the rest of $TOTAL_H"
R=$RA BUDGET_H=$TOTAL_H USED_H0=${used:-$cap} PARTS="$PARTS" bash scripts/vm/batch6.sh
