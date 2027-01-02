#!/usr/bin/env bash
# 2.2-27 5 輪老師的正常錄製整段留出（事前登記：docs/steps/2.2-27-teacher-ep5-holdout.md）。
#
# 用法（在主機上，從這個 worktree 匯出的資料夾裡執行）：
#   bash scripts/teacher_epochs_holdout_20261227.sh jobs host2   主機二的工作清單（給 gpu_queue.py）
#   bash scripts/teacher_epochs_holdout_20261227.sh jobs host1   主機一的工作清單（依序跑）
#   bash scripts/teacher_epochs_holdout_20261227.sh run-seq <清單> <狀態資料夾>
#                                                    依序跑清單裡的工作（主機一：桌面本來就占著顯存，
#                                                    gpu_queue.py 的「閒置」判斷不適用）
#   bash scripts/teacher_epochs_holdout_20261227.sh cmd <名稱>
#
# 設定跟 2.2-18（3 輪）一模一樣，只改 --epochs 5、--max-minutes 420（同 2.2-23）。
# 3 輪的留出老師另外補打開發集（--tag rh3dev），給「不用測試集」的版本比 3 輪和 5 輪。
set -euo pipefail

DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-$HOME/can-fl/.venv/bin/python}
RUN="cd $DIR && PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 $PY -m canfl.teacher.run --dataset road"
CHECK="cd $DIR && PYTHONPATH=src $PY -c 'import canfl; print(\"canfl from\", canfl.__file__)'"
N=23000

declare -A HOLD=(
    [b1a]=ambient_dyno_drive_basic_short,ambient_dyno_drive_extended_short,ambient_highway_street_driving_diagnostics
    [b1b]=ambient_dyno_drive_basic_long,ambient_dyno_drive_extended_long
    [b2]=ambient_dyno_drive_benign_anomaly,ambient_dyno_reverse,ambient_dyno_drive_winter
    [b3a]=ambient_dyno_exercise_all_bits
    [b3b]=ambient_dyno_drive_radio_infotainment,ambient_dyno_idle_radio_infotainment
)
ALL=${HOLD[b1a]},${HOLD[b1b]},${HOLD[b2]},${HOLD[b3a]},${HOLD[b3b]}

train_args() {
    echo "--split v2 --ratio 0.15 --epochs 5 --lr 1e-4 --batch 16 --accum 4 --segments 4" \
        "--train-source ambient --ckpt-val strat --max-minutes 420 --max-train $N"
}

job() {
    local name=$1 fold seed run hold="" recs parts
    if [[ $name =~ ^rh3dev-(b1a|b1b|b2)-s([0-2])$ ]]; then
        echo "$CHECK && $RUN msgscore --name rh-${BASH_REMATCH[1]}-s${BASH_REMATCH[2]}-20261204" \
            "--sets dev --tag rh3dev"
        return
    fi
    [[ $name =~ ^rh5-(seen|b1a|b1b|b2|b3a|b3b)-s([0-2])$ ]] || { echo "沒有這個工作：$name" >&2; exit 2; }
    fold=${BASH_REMATCH[1]} seed=${BASH_REMATCH[2]}
    run=rh5-$fold-s$seed-20261227
    if [[ $fold == seen ]]; then
        recs=$ALL parts=test
    else
        hold="--holdout ${HOLD[$fold]}" recs=${HOLD[$fold]} parts=test,local
    fi
    echo "$CHECK && $RUN train --name $run --seed $seed $(train_args) $hold" \
        "&& $RUN msgscore --name $run --sets cal,test,dev --part-recs $recs --parts $parts" \
        "--part-max 1000 --tag rh"
}

names() {
    case $1 in
    host2)
        for s in 0 1 2; do echo rh3dev-b1a-s$s rh3dev-b1b-s$s; done
        for s in 0 1 2; do echo rh5-seen-s$s rh5-b1a-s$s rh5-b1b-s$s; done
        for s in 0 1 2; do echo rh5-b3b-s$s; done
        ;;
    host1)
        for s in 0 1 2; do echo rh3dev-b2-s$s; done
        for s in 0 1 2; do echo rh5-b2-s$s; done
        for s in 0 1 2; do echo rh5-b3a-s$s; done
        ;;
    *) echo "jobs host2 或 jobs host1" >&2; exit 2 ;;
    esac
}

case ${1:-} in
jobs)
    for n in $(names "${2:-}"); do printf '%s\t%s\n' "$n" "$(job "$n")"; done
    ;;
run-seq)
    list=${2:?缺少工作清單} state=${3:?缺少狀態資料夾}
    mkdir -p "$state"
    while IFS=$'\t' read -r name cmd; do
        [[ -z $name || -e $state/$name.done ]] && continue
        [[ -e $state/STOP ]] && { echo "[$(date '+%F %T')] 看到 STOP，停止"; break; }
        echo "[$(date '+%F %T')] start $name"
        touch "$state/$name.running"
        if nice -n 10 bash -c "$cmd" < /dev/null > "$state/$name.log" 2>&1; then
            echo 0 > "$state/$name.done"
            echo "[$(date '+%F %T')] $name: exit 0"
        else
            echo $? > "$state/$name.failed"
            echo "[$(date '+%F %T')] $name: failed"
        fi
        rm -f "$state/$name.running"
    done < "$list"
    ;;
cmd) job "${2:?缺少工作名稱}" ;;
*)
    sed -n '2,13p' "$0"
    exit 2
    ;;
esac
