#!/usr/bin/env bash
# Run from the root of a git-archive export of an approved commit on host 2.
set -euo pipefail
umask 077

mode=${1:?usage: student_road_host2.sh prepare|smoke|train|test ROOT [parameters]}
root=${2:?missing experiment output root}
shift 2
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
python="$HOME/can-fl/.venv/bin/python"
commit=$(<.commit)
[[ $commit =~ ^[0-9a-f]{40}$ && -x $python ]]
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "Run this script from an immutable git-archive export." >&2
    exit 2
fi

shared="$root/shared"
pilot="$HOME/data/can-fl/student-road/runs/road-student-top5-pilot-20261128"
case "$mode" in
    prepare)
        kind=${1:?missing shared, mixed, or normal}
        if [[ $kind == shared ]]; then
            "$python" -m canfl.student.prepare shared --out "$shared"
        else
            family=${2:-}
            suffix=${family:-$kind}
            family_args=()
            if [[ -n $family ]]; then family_args=(--family "$family"); fi
            "$python" -m canfl.student.prepare pack --kind "$kind" --pilot "$pilot" \
                --shared "$shared" --out "$root/packs/$suffix" "${family_args[@]}"
        fi
        ;;
    smoke|train)
        group=${1:?missing Student group}
        seed=${2:?missing Student seed}
        family=${3:-}
        flags=()
        case "$group" in
            A) ;;
            A-prime-normal|E) flags+=(--pack "$root/packs/normal");;
            A-prime|B|C) flags+=(--pack "$root/packs/${family:-mixed}");;
            *) echo "Unknown group: $group" >&2; exit 2;;
        esac
        if [[ $mode == smoke ]]; then
            flags+=(--smoke)
        else
            [[ $(basename "$root") =~ ^[a-z0-9-]+$ ]]
            "$python" - "$root/teacher-gate.json" <<'PY'
import json
import sys
from pathlib import Path

gate = json.loads(Path(sys.argv[1]).read_text())
if not gate['qualified'] or gate['threshold'] != 0.9757:
    raise SystemExit('Teacher confirmation is required before formal Student training.')
PY
        fi
        "$python" -m canfl.student.experiment train --shared "$shared" \
            --group "$group" --seed "$seed" --out "$root/$mode/${family:-all}-$group-s$seed" \
            "${flags[@]}"
        ;;
    test)
        lock="$root/stage4-lock.json"
        shard=${1:?missing test shard index 0, 1, or 2}
        [[ $# == 1 && $shard =~ ^[012]$ ]]
        "$python" -m canfl.student.experiment formal-evaluate --shared "$shared" \
            --lock "$lock" --teacher-scores "$root/teacher-test-reference.npz" --out "$root/test" \
            --shard-count 3 --shard-index "$shard"
        ;;
    followup-score)
        index=${1:?missing shard index}
        "$python" -m canfl.student.followup_packs score --plan "$root/exp1/pack-plan.json" \
            --index "$index" --shards 3 --out "$root/exp1/scoring/shard-$index.npz"
        ;;
    followup-fit)
        pack=${1:?missing P0, P1, or P2}
        group=${2:?missing B or C}
        seed=${3:?missing seed}
        family=${4:?missing family or all}
        baseline="$HOME/data/can-fl/student-road/runs/road-student-d25-20261129"
        "$python" -m canfl.student.experiment train --shared "$baseline/shared" --followup-early \
            --pack "$root/exp1/packs/$pack/$family" --group "$group" --seed "$seed" \
            --out "$root/exp1/train/$pack-$family-$group-s$seed"
        ;;
    followup-dense)
        pack=${1:?missing selected pack}
        group=${2:?missing B or E}
        seed=${3:?missing seed}
        family=${4:?missing family or all}
        baseline="$HOME/data/can-fl/student-road/runs/road-student-d25-20261129"
        input="$root/exp1/packs/$pack/$family"
        if [[ $group == E ]]; then input="$root/exp2/normal-pack"; fi
        "$python" -m canfl.student.experiment train --shared "$baseline/shared" --followup-dense \
            --pack "$input" --group "$group" --seed "$seed" \
            --out "$root/exp2/train/$family-$group-s$seed"
        ;;
    followup-local)
        variant=${1:?missing A variant}
        seed=${2:?missing seed}
        "$python" -m canfl.student.experiment train --shared "$root/exp3/shared" \
            --group A --seed "$seed" --local-variant "$variant" \
            --out "$root/exp3/train/$variant-s$seed"
        ;;
    followup-recording-teacher)
        exp="$root/exp4"
        digest=$(<"$exp/approved.sha256")
        [[ $digest =~ ^[0-9a-f]{64}$ ]]
        printf '%s  %s\n' "$digest" "$exp/window-plan.json" | sha256sum -c -
        "$python" -m canfl.teacher.run train --split v2 --kind modernbert \
            --name scr-data-ep3-s0-followup-recording-holdout-20261129 \
            --ratio 0.15 --window 128 --decimals 0 --fields ibg --seed 0 --epochs 3 \
            --lr 0.0001 --batch 16 --accum 4 --max-train 0 --n-val 300 --max-minutes 210 \
            --eval-every 100 --segments 4 --train-source ambient --ckpt-val strat \
            --holdout ambient_dyno_drive_benign_anomaly,ambient_dyno_drive_extended_short,ambient_highway_street_driving_long,ambient_dyno_drive_extended_long
        ;;
    followup-recording-prepare|followup-recording-eval)
        exp="$root/exp4"
        digest=$(<"$exp/approved.sha256")
        options=(--plan "$exp/window-plan.json" --out "$exp" --approval-digest "$digest")
        if [[ $mode == followup-recording-prepare ]]; then
            pack=${1:?missing selected pack}
            baseline="$HOME/data/can-fl/student-road/runs/road-student-d25-20261129"
            "$python" -m canfl.student.followup_holdout prepare "${options[@]}" \
                --source-pack "$root/exp1/packs/$pack/all" --shared "$baseline/shared"
        else
            "$python" -m canfl.student.followup_holdout "${1:?mode}" "${options[@]}"
        fi
        ;;
    followup-recording-fit)
        group=${1:?missing B or C}
        seed=${2:?missing seed}
        exp="$root/exp4"
        "$python" -m canfl.student.experiment train --shared "$exp/shared" \
            --followup-holdout --pack "$exp/pack" --group "$group" --seed "$seed" \
            --out "$exp/train/$group-s$seed"
        ;;
    *)
        echo "Unknown mode: $mode" >&2
        exit 2
        ;;
esac
