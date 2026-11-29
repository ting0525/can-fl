#!/usr/bin/env bash
# 2.3-11 size check after registration (see the change table, 2026-11-29 22:20): the M versions of
# the C2 runs (leave-one-family main and C, recording holdout main and S1), then the size rule
#   held-family development AUROC, paired main-M minus main-S >= 0.01 -> M, else keep S.
# Run from an exported clean commit:
#   nohup bash scripts/student_fm_size_check.sh > ~/logs/fmg-size-check.log 2>&1 &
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

{
    "$PY" scripts/student_fm_jobs.py c2loo --feat msg32 --schedule T --size M --groups main,C
    "$PY" scripts/student_fm_jobs.py c2rec --feat msg32 --schedule T --size M
} > "$JOBS/c2m.tsv"
run_queue c2m "$JOBS/c2m.tsv"

"$PY" scripts/student_fm_report.py loo "$STUDY/C2-loo" > "$STUDY/report-loo-size.json"
HOLDOUT_RUNS=$(ls -d "$STUDY"/C2-rec/holdout-*-M-* | tr '\n' ' ')
printf 'holdout-eval-M\tcd %s && %s -m canfl.student.fm_holdout evaluate --plan %s --shared %s --runs %s --out %s\n' \
    "$CODE" "$PY" "$RUNS/road-student-followup-20261129/exp4/window-plan.json" \
    "$STUDY/shared-holdout" "$HOLDOUT_RUNS" "$STUDY/C2-rec-eval" > "$JOBS/hm.tsv"
run_queue hm "$JOBS/hm.tsv"
SIZE=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['decision']['size'])" \
    "$STUDY/report-loo-size.json")
log "decision: size $SIZE"
log "size check finished"
