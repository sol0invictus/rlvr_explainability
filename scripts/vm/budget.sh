# Budget gate for batch6.sh and batch6b.sh (sourced after R is set). Uses DRY, R, BUDGET_H (hours, 0 = none) and
# USED_H0 (hours already used before this script: VM setup, or an earlier batch on the same VM).
#   fits <job> <hours>   true if the hours used so far plus the job's estimate fit in BUDGET_H; otherwise the job
#                        is listed in $skipped and $R/budget_skips.txt and the caller skips it
#   room <job> <hours>   the same check for a group of jobs (each still calls fits); a dry run adds nothing.
#                        Both also refuse when /data has less than MIN_FREE_MB (default 400) free.
# A dry run adds each accepted job's estimate to the hours used, so used_h at the end is the projected total.
T0=$(date +%s)
SIM_H=0
skipped=()
used_h() { awk -v s=$(( $(date +%s) - T0 )) -v h0=$USED_H0 -v sim=$SIM_H 'BEGIN { printf "%.2f", h0 + sim + s / 3600 }'; }
room() {
    local b=$BUDGET_H u free
    if [ "$DRY" != 1 ]; then   # volume 52520 is ~99% full: stop starting jobs before /data fills (MIN_FREE_MB)
        free=$(df -Pm /data | awk 'NR == 2 { print $4 }')
        [ "${free:-0}" -ge "${MIN_FREE_MB:-400}" ] || {
            echo "[budget] skip $1: /data has ${free} MB free" | tee -a $R/budget_skips.txt; skipped+=($1); return 1; }
    fi
    [ "$b" = 0 ] && { [ "$DRY" = 1 ] || return 0; b=1000; }   # a dry run without a budget still projects the hours
    u=$(used_h)
    awk -v u=$u -v n=$2 -v b=$b 'BEGIN { exit !(u + n <= b) }' && return 0
    echo "[budget] skip $1: ${u} h used + ${2} h > ${b} h" | tee -a $R/budget_skips.txt
    skipped+=($1); return 1
}
fits() {
    room "$@" || return 1
    [ "$DRY" = 1 ] && SIM_H=$(awk -v a=$SIM_H -v n=$2 'BEGIN { print a + n }')
    return 0
}
