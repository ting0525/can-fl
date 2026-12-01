#!/usr/bin/env bash
# 2.3-11 change 4 (see the change table, 2026-12-01 09:35): checks on the centralized results at M.
#   A  main-M with FM targets permuted across pack windows (negative control), seeds 0-2
#   B  main-M with a pack drawn from public normal recordings only, seeds 0-2
#   C  recording-level bootstrap intervals (analysis only)
#   D  leave-one-family main-M and S1+score-M, extra seeds 3-4
# Run from an exported clean commit:
#   nohup bash scripts/student_fm_extra.sh > ~/logs/fmg-extra.log 2>&1 &
set -euo pipefail
CODE=$(cd "$(dirname "$0")/.." && pwd)
PY=$HOME/can-fl/.venv/bin/python
RUNS=$HOME/data/can-fl/student-road/runs
STUDY=$RUNS/student-fm-guided-20261129
JOBS=$HOME/jobs-fmg
cd "$CODE"
export PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

log() { echo "=== $(date '+%F %T') $*"; }

run_queue() {  # name, tsv
    log "queue $1 ($(wc -l < "$2") jobs)"
    "$PY" scripts/student_fm_queue.py "$2" --state "$JOBS/$1" --max 3
    if ls "$JOBS/$1"/*.failed > /dev/null 2>&1; then
        log "FAILED jobs in $1: $(ls "$JOBS/$1"/*.failed)"
        exit 1
    fi
}

CACHE="$(ls "$RUNS"/road-student-followup-20261129/exp1/scoring/shard-*.npz | tr '\n' ' ')$STUDY/K/message-nll-union.npz"
printf 'K-normal\tcd %s && %s -m canfl.student.fm_pack build --out %s/K-normal --normal-only --score-cache %s\n' \
    "$CODE" "$PY" "$STUDY" "$CACHE" > "$JOBS/k3.tsv"
run_queue k3 "$JOBS/k3.tsv"

{
    "$PY" scripts/student_fm_jobs.py ctrl --feat msg32 --schedule T --size M
    "$PY" scripts/student_fm_jobs.py c2loo --feat msg32 --schedule T --size M \
        --groups main,S1+score --seeds 3,4
} > "$JOBS/extra.tsv"
run_queue extra "$JOBS/extra.tsv"

"$PY" scripts/student_fm_report.py ctrl "$STUDY/C3-ctrl" --c1b "$STUDY/C1b" > "$STUDY/report-ctrl.json"
"$PY" scripts/student_fm_report.py loo "$STUDY/C2-loo" --c1b "$STUDY/C1b" > "$STUDY/report-loo-5seed.json"
"$PY" scripts/student_fm_bootstrap.py --study "$STUDY" \
    --dev "$RUNS/road-student-followup-20261129/exp3/shared/dev.npz" > "$STUDY/report-bootstrap.json"
log "extra finished"
