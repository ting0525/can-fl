#!/usr/bin/env bash
# Run only after user approval of the exact window plan and P* feasibility.
set -euo pipefail
umask 077
root=${1:?provide the follow-up run root}
exp="$root/exp4"
python="$HOME/can-fl/.venv/bin/python"
commit=$(<.commit)
[[ $commit =~ ^[0-9a-f]{40}$ ]]
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then exit 2; fi
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
digest=$(<"$exp/approved.sha256")
[[ $digest =~ ^[0-9a-f]{64}$ ]]
pack=$("$python" - "$root/exp1/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
if len(summary["runs"]) != 126:
    raise SystemExit("P* requires the full registered grid.")
print(summary["selected_pack"])
PY
)
[[ $pack =~ ^P[012]$ ]]
[[ -f $root/exp2/summary.json && -f $root/exp3/summary.json ]]
free -g
nice -n 10 "$python" -m canfl.student.followup_holdout preflight \
    --plan "$exp/window-plan.json" --approval-digest "$digest" --out "$exp" \
    --source-pack "$root/exp1/packs/$pack/all"
bash scripts/student_road_schedule.sh "$root" followup-recording-teacher
bash scripts/student_road_schedule.sh "$root" followup-recording-prepare:"$pack"
bash scripts/student_road_schedule.sh "$root" \
    followup-recording-fit:B:0 followup-recording-fit:B:1 followup-recording-fit:B:2 \
    followup-recording-fit:C:0 followup-recording-fit:C:1 followup-recording-fit:C:2
bash scripts/student_road_schedule.sh "$root" \
    followup-recording-eval:teacher followup-recording-eval:fold followup-recording-eval:student
"$python" - "$exp" <<'PY'
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = {x.stem: json.loads(x.read_text()) for x in (root / "evaluation").glob("*.json")}
assert len(rows) == 8
base = rows["scr-data-ep3-s0-20261127"]
fold = rows["scr-data-ep3-s0-followup-recording-holdout-20261129"]
by_recording = {}
keys = ("global_fpr", "recording_fpr", "pooled_auc")
for name in base["recordings"]:
    by_recording[name] = {
        group: {
            key: statistics.mean(rows[f"{group}-s{seed}"]["recordings"][name][key] for seed in range(3))
            for key in keys
        }
        for group in ("B", "C")
    }
    for group, entry in (("Teacher", base), ("fold", fold)):
        by_recording[name][group] = {key: entry["recordings"][name][key] for key in keys}
    print(name, by_recording[name])
with (root / "summary.json").open("x", encoding="utf-8") as stream:
    json.dump(
        {"teacher_fold_minus_original_auc": fold["pooled_auc"] - base["pooled_auc"],
         "recordings": by_recording, "runs": rows},
        stream, indent=2,
    )
    stream.write("\n")
PY
echo "Experiment 4 completed at $(date -Is)."
