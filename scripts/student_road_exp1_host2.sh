#!/usr/bin/env bash
# Run from an immutable export of the approved commit.
set -euo pipefail
umask 077
root=${1:?provide the follow-up run root}
exp="$root/exp1"
previous="$HOME/data/can-fl/student-road/runs/road-student-d25-20261129/packs"
python="$HOME/can-fl/.venv/bin/python"
commit=$(<.commit)
[[ $commit =~ ^[0-9a-f]{40}$ ]]
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then exit 2; fi
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$exp"
[[ ! -e $exp/pack-plan.json && ! -e $exp/train ]]
echo "Experiment 1 started at $(date -Is), commit $commit"
free -g
nice -n 10 "$python" -m canfl.student.followup_packs plan \
    --previous "$previous" --plan "$exp/pack-plan.json"
bash scripts/student_road_schedule.sh "$root" followup-score:0 followup-score:1 followup-score:2
nice -n 10 "$python" -m canfl.student.followup_packs materialize \
    --plan "$exp/pack-plan.json" --previous "$previous" --out "$exp/packs" \
    --scores "$exp/scoring/shard-0.npz" "$exp/scoring/shard-1.npz" "$exp/scoring/shard-2.npz"
jobs=()
for pack in P0 P1 P2; do
    for family in all correlated_signal max_speedometer reverse_light_off reverse_light_on fuzzing accelerator; do
        for group in B C; do
            for seed in 0 1 2; do
                jobs+=("followup-fit:$pack:$group:$seed:$family")
            done
        done
    done
done
[[ ${#jobs[@]} == 126 ]]
bash scripts/student_road_schedule.sh "$root" "${jobs[@]}"
"$python" scripts/student_road_exp1_report.py "$exp"
echo "Experiment 1 complete at $(date -Is)"
