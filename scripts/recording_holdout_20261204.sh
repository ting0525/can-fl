#!/usr/bin/env bash
# 2.2-18 實驗 B：正常錄製整段輪流留出（事前登記：docs/steps/2.2-18-recording-holdout.md）。
#
# 用法（在主機上，從登記的 commit 匯出的資料夾裡執行）：
#   bash scripts/recording_holdout_20261204.sh jobs host2   主機二的工作清單（給 student_fm_queue.py）
#   bash scripts/recording_holdout_20261204.sh jobs host1   主機一依序要跑的工作名稱
#   bash scripts/recording_holdout_20261204.sh cmd <名稱>    印出一個工作的指令
#
# 每個指令都先 cd 到這個資料夾、明寫 PYTHONPATH=src，並印出 canfl 是從哪裡載入的
# （2.2-17 的偏離：工作沒帶 PYTHONPATH，載入了 venv 的可編輯安裝）。
set -euo pipefail

DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-$HOME/can-fl/.venv/bin/python}
RUN="cd $DIR && PYTHONPATH=src nice -n 10 $PY -m canfl.teacher.run --dataset road"
CHECK="cd $DIR && PYTHONPATH=src $PY -c 'import canfl; print(\"canfl from\", canfl.__file__)'"
N=23000  # 每個老師都練 23,000 窗（最小的那折 B1b 有 23,343 窗）

declare -A HOLD=(
    [b1a]=ambient_dyno_drive_basic_short,ambient_dyno_drive_extended_short,ambient_highway_street_driving_diagnostics
    [b1b]=ambient_dyno_drive_basic_long,ambient_dyno_drive_extended_long
    [b2]=ambient_dyno_drive_benign_anomaly,ambient_dyno_reverse,ambient_dyno_drive_winter
)
ALL=${HOLD[b1a]},${HOLD[b1b]},${HOLD[b2]}

# 現在的老師的設定（2.2-17 的 train_args），只多了 --max-train
train_args() {
    echo "--split v2 --ratio 0.15 --epochs 3 --lr 1e-4 --batch 16 --accum 4 --segments 4" \
        "--train-source ambient --ckpt-val strat --max-minutes 210 --max-train $N"
}

job() {
    local name=$1 fold seed run hold="" recs parts
    [[ $name =~ ^(seen|b1a|b1b|b2)-s([0-2])$ ]] || { echo "沒有這個工作：$name" >&2; exit 2; }
    fold=${BASH_REMATCH[1]} seed=${BASH_REMATCH[2]}
    run=rh-$fold-s$seed-20261204
    if [[ $fold == seen ]]; then
        recs=$ALL parts=test  # 看過的對照：8 段被留出錄製的測試組窗口
    else
        hold="--holdout ${HOLD[$fold]}" recs=${HOLD[$fold]} parts=test,local
    fi
    echo "$CHECK && $RUN train --name $run --seed $seed $(train_args) $hold" \
        "&& $RUN msgscore --name $run --sets cal,test --part-recs $recs --parts $parts" \
        "--part-max 1000 --tag rh"
}

case ${1:-} in
jobs)
    case ${2:-} in
    host2)
        for s in 0 1 2; do
            for f in seen b1a b1b; do printf '%s\t%s\n' "$f-s$s" "$(job "$f-s$s")"; done
        done
        ;;
    host1) echo b2-s0 b2-s1 b2-s2 ;;
    *) echo "jobs host2 或 jobs host1" >&2; exit 2 ;;
    esac
    ;;
cmd) job "${2:?缺少工作名稱}" ;;
*)
    sed -n '2,10p' "$0"
    exit 2
    ;;
esac
