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
    *)
        echo "Unknown mode: $mode" >&2
        exit 2
        ;;
esac
