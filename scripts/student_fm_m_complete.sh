#!/usr/bin/env bash
# 2.3-11: complete the centralized stage at the selected size M (see the change table,
# 2026-11-30 10:25). The registration asks for C1c and for the S1+score leave-one-family
# runs at the selected size; both were only run at S before the size check chose M.
# Run from an exported clean commit:
#   nohup bash scripts/student_fm_m_complete.sh > ~/logs/fmg-m-complete.log 2>&1 &
set -euo pipefail
CODE=$(cd "$(dirname "$0")/.." && pwd)
PY=$HOME/can-fl/.venv/bin/python
STUDY=$HOME/data/can-fl/student-road/runs/student-fm-guided-20261129
JOBS=$HOME/jobs-fmg
cd "$CODE"
export PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1

log() { echo "=== $(date '+%F %T') $*"; }

{
    "$PY" scripts/student_fm_jobs.py c2loo --feat msg32 --schedule T --size M --groups S1+score
    "$PY" scripts/student_fm_jobs.py c1c --feat msg32 --schedule T --size M
} > "$JOBS/mfill.tsv"
log "queue mfill ($(wc -l < "$JOBS/mfill.tsv") jobs)"
"$PY" scripts/student_fm_queue.py "$JOBS/mfill.tsv" --state "$JOBS/mfill" --max 3
if ls "$JOBS/mfill"/*.failed > /dev/null 2>&1; then
    log "FAILED jobs: $(ls "$JOBS/mfill"/*.failed)"
    exit 1
fi
"$PY" scripts/student_fm_report.py loo "$STUDY/C2-loo" --c1b "$STUDY/C1b" > "$STUDY/report-loo-final.json"
"$PY" scripts/student_fm_report.py c1c "$STUDY/C1c" --c1b "$STUDY/C1b" > "$STUDY/report-c1c.json"
log "m complete finished"
