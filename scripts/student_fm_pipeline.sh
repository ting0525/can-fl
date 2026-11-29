#!/usr/bin/env bash
# 2.3-11 Student stages on host 2 (C1 and C2), chained with the registered decision rules.
# Run from an exported clean commit:  nohup bash scripts/student_fm_pipeline.sh > ~/logs/fmg-pipeline.log 2>&1 &
# Each stage runs through scripts/student_fm_queue.py (idle GPUs only, one job per GPU, nice).
# Any failed job stops the pipeline before the next decision.
set -euo pipefail
CODE=$(cd "$(dirname "$0")/.." && pwd)
PY=$HOME/can-fl/.venv/bin/python
RUNS=$HOME/data/can-fl/student-road/runs
STUDY=$RUNS/student-fm-guided-20261129
JOBS=$HOME/jobs-fmg
FOLD=scr-data-ep3-s0-followup-recording-holdout-20261129
FOLD_SHA=d4ff82c2305ae24661f12e79413477785dbfe7797210ee7d9e55f11b7756fa7a
HOLDOUT="ambient_dyno_drive_benign_anomaly ambient_dyno_drive_extended_short ambient_highway_street_driving_long ambient_dyno_drive_extended_long"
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

decide() {  # stage, dir, key, [extra args]
    local stage=$1 dir=$2 key=$3
    shift 3
    "$PY" scripts/student_fm_report.py "$stage" "$dir" "$@" > "$STUDY/report-$stage.json"
    "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['decision'][sys.argv[2]])" \
        "$STUDY/report-$stage.json" "$key"
}

if [ "${FROM:-c1a}" = c1a ]; then
    log "wait for C1a feature runs (queue c1a1)"
    while ! grep -q "queue finished" "$HOME/logs/fmg-c1a1-queue.log" 2>/dev/null; do
        if grep -q "did not finish" "$HOME/logs/fmg-c1a1-queue.log" 2>/dev/null; then exit 1; fi
        sleep 30
    done
    if ls "$JOBS/c1a1"/*.failed > /dev/null 2>&1; then log "c1a1 failed"; exit 1; fi
    FEAT=$(decide c1a1 "$STUDY/C1a" feature)
    log "decision: feature version $FEAT"
    "$PY" scripts/student_fm_jobs.py c1a2 --feat "$FEAT" > "$JOBS/c1a2.tsv"
    run_queue c1a2 "$JOBS/c1a2.tsv"
    SCHED=$(decide c1a2 "$STUDY/C1a" schedule --feat "$FEAT")
    log "decision: schedule $SCHED"
else
    # Resume from C1b with decisions fixed earlier (see 2.3-11, changes after registration).
    log "resume from C1b with feature $FEAT and schedule $SCHED"
fi

# Jobs whose output already has metrics.json are kept (identical settings) and skipped.
"$PY" scripts/student_fm_jobs.py c1b --feat "$FEAT" --schedule "$SCHED" > "$JOBS/c1b-all-$SCHED.tsv"
: > "$JOBS/c1b-$SCHED.tsv"
while IFS=$'\t' read -r name command; do
    if [ ! -f "$STUDY/C1b/$name/metrics.json" ]; then
        printf '%s\t%s\n' "$name" "$command" >> "$JOBS/c1b-$SCHED.tsv"
    fi
done < "$JOBS/c1b-all-$SCHED.tsv"
run_queue "c1b-$SCHED" "$JOBS/c1b-$SCHED.tsv"
SIZE=$(decide c1b "$STUDY/C1b" size)
log "decision: size $SIZE"

# Reference P0 pack (label-stratified) and the fold-FM pack for the recording holdout.
{
    printf 'K-P0\tcd %s && %s -m canfl.student.fm_pack build --out %s/K-P0 --ids-file %s/road-student-d25-20261129/packs/mixed/windows.npz --score-cache %s\n' \
        "$CODE" "$PY" "$STUDY" "$RUNS" "$(ls "$RUNS"/road-student-followup-20261129/exp1/scoring/shard-*.npz | tr '\n' ' ')"
    printf 'K-holdout\tcd %s && %s -m canfl.student.fm_pack build --out %s/K-holdout --fm %s --fm-sha %s --exclude-recordings %s\n' \
        "$CODE" "$PY" "$STUDY" "$FOLD" "$FOLD_SHA" "$HOLDOUT"
} > "$JOBS/k2.tsv"
run_queue k2 "$JOBS/k2.tsv"

{
    "$PY" scripts/student_fm_jobs.py c1c --feat "$FEAT" --schedule "$SCHED" --size "$SIZE"
    "$PY" scripts/student_fm_jobs.py c2loo --feat "$FEAT" --schedule "$SCHED" --size "$SIZE"
    "$PY" scripts/student_fm_jobs.py c2rec --feat "$FEAT" --schedule "$SCHED" --size "$SIZE"
} > "$JOBS/c2.tsv"
run_queue c2 "$JOBS/c2.tsv"

"$PY" scripts/student_fm_report.py loo "$STUDY/C2-loo" > "$STUDY/report-loo.json"
HOLDOUT_RUNS=$(ls -d "$STUDY"/C2-rec/holdout-* | tr '\n' ' ')
printf 'holdout-eval\tcd %s && %s -m canfl.student.fm_holdout evaluate --plan %s --shared %s --runs %s --out %s\n' \
    "$CODE" "$PY" "$RUNS/road-student-followup-20261129/exp4/window-plan.json" \
    "$STUDY/shared-holdout" "$HOLDOUT_RUNS" "$STUDY/C2-rec-eval" > "$JOBS/h.tsv"
run_queue h "$JOBS/h.tsv"
printf '{"feature": "%s", "schedule": "%s", "size": "%s"}\n' "$FEAT" "$SCHED" "$SIZE" > "$STUDY/decisions.json"
log "pipeline finished"
