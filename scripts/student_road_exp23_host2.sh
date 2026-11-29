#!/usr/bin/env bash
# Run after experiment 1 generates the registered P* selection.
set -euo pipefail
umask 077
root=${1:?provide the follow-up run root}
python="$HOME/can-fl/.venv/bin/python"
baseline="$HOME/data/can-fl/student-road/runs/road-student-d25-20261129"
commit=$(<.commit)
[[ $commit =~ ^[0-9a-f]{40}$ ]]
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then exit 2; fi
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
pack=$("$python" - "$root/exp1/summary.json" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
if len(result["runs"]) != 126:
    raise SystemExit("Experiment 1 is incomplete.")
print(result["selected_pack"])
PY
)
[[ $pack =~ ^P[012]$ ]]
free -g
nice -n 10 "$python" -m canfl.student.followup_packs dense-normal \
    --previous "$root/exp1/packs/$pack/all" --out "$root/exp2/normal-pack"
nice -n 10 "$python" -m canfl.student.followup_packs expanded-local \
    --previous "$baseline/shared" --out "$root/exp3/shared"
jobs=()
for seed in 0 1 2; do
    for family in all correlated_signal max_speedometer reverse_light_off reverse_light_on fuzzing accelerator; do
        jobs+=("followup-dense:$pack:B:$seed:$family")
    done
    jobs+=("followup-dense:$pack:E:$seed:all")
done
for variant in A-936 A-1x A-3x A-1x-L A-3x-L; do
    for seed in 0 1 2; do jobs+=("followup-local:$variant:$seed"); done
done
[[ ${#jobs[@]} == 39 ]]
bash scripts/student_road_schedule.sh "$root" "${jobs[@]}"
"$python" scripts/student_road_exp23_report.py "$root"
echo "Experiments 2 and 3 training completed at $(date -Is)."
