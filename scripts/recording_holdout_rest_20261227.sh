#!/usr/bin/env bash
# 2.2-26 補做 2.2-18 沒留出的 3 段正常錄製（事前登記：docs/steps/2.2-26-recording-holdout-rest.md）。
#
# 用法（在主機二，從這個 worktree 匯出的資料夾裡執行）：
#   bash scripts/recording_holdout_rest_20261227.sh jobs   工作清單（給 gpu_queue.py，name<TAB>指令）
#   bash scripts/recording_holdout_rest_20261227.sh cmd <名稱>
#
# 設定跟 2.2-18 一模一樣（scripts/recording_holdout_20261204.sh 的 train_args），只換留出的錄製。
# 「看過」的對照沿用 2.2-18 的 rh-seen-s{0,1,2}-20261204（看過全部 12 段，也練 23,000 窗），
# 只補打分這 3 段的測試組窗口（--tag rh3，不覆蓋 2.2-18 的 msgscores-rh）。
set -euo pipefail

DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-$HOME/can-fl/.venv/bin/python}
RUN="cd $DIR && PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 $PY -m canfl.teacher.run --dataset road"
CHECK="cd $DIR && PYTHONPATH=src $PY -c 'import canfl; print(\"canfl from\", canfl.__file__)'"
N=23000

declare -A HOLD=(
    [b3a]=ambient_dyno_exercise_all_bits
    [b3b]=ambient_dyno_drive_radio_infotainment,ambient_dyno_idle_radio_infotainment
)
NEW=${HOLD[b3a]},${HOLD[b3b]}
# 看過的老師多打一段 2.2-18 已經打過的錄製，核對現在的程式打出來的分數跟 2.2-18 一樣
REPRO=ambient_dyno_drive_basic_short

train_args() {
    echo "--split v2 --ratio 0.15 --epochs 3 --lr 1e-4 --batch 16 --accum 4 --segments 4" \
        "--train-source ambient --ckpt-val strat --max-minutes 210 --max-train $N"
}

job() {
    local name=$1 fold seed
    if [[ $name =~ ^seen-s([0-2])$ ]]; then
        seed=${BASH_REMATCH[1]}
        echo "$CHECK && $RUN msgscore --name rh-seen-s$seed-20261204 --sets dev" \
            "--part-recs $NEW,$REPRO --parts test --part-max 1000 --tag rh3"
        return
    fi
    [[ $name =~ ^(b3a|b3b)-s([0-2])$ ]] || { echo "沒有這個工作：$name" >&2; exit 2; }
    fold=${BASH_REMATCH[1]} seed=${BASH_REMATCH[2]}
    local run=rh-$fold-s$seed-20261227
    echo "$CHECK && $RUN train --name $run --seed $seed $(train_args) --holdout ${HOLD[$fold]}" \
        "&& $RUN msgscore --name $run --sets cal,test,dev --part-recs ${HOLD[$fold]}" \
        "--parts test,local --part-max 1000 --tag rh"
}

case ${1:-} in
jobs)
    for s in 0 1 2; do printf 'rh3-%s\t%s\n' "seen-s$s" "$(job "seen-s$s")"; done
    for s in 0 1 2; do
        for f in b3a b3b; do printf 'rh3-%s\t%s\n' "$f-s$s" "$(job "$f-s$s")"; done
    done
    ;;
cmd) job "${2:?缺少工作名稱}" ;;
*)
    echo "用法：$0 jobs | cmd <名稱>" >&2
    exit 2
    ;;
esac
