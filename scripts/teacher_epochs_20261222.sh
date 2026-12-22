#!/usr/bin/env bash
# 2.2-23：老師練 5 輪（事前登記：docs/steps/2.2-23-teacher-epochs.md）。
#
# 用法：
#   bash scripts/teacher_epochs_20261222.sh jobs        主機二的工作清單（name<TAB>指令，給 gpu_queue.py）
#   bash scripts/teacher_epochs_20261222.sh run <名稱>  直接執行一個工作（ep5-s0、ep5-s1、ep5-s2）
#
# 每個老師：照定案老師 scr-data-ep3-s0-20261127 的 config 從頭訓練，只改 --epochs 5（時間上限 420 分）
# → 只打分開發集、校準集（msgscore --sets dev,cal，tag final）。
# 不打測試集、不做整段錄製打分（登記：不碰測試集）。學習率 6% 暖身後線性降到 0，總步數由輪數決定，
# 所以這是重新練一個排程更長的模型，不是從 3 輪接著練。
set -euo pipefail

PY=${PY:-$HOME/can-fl/.venv/bin/python}
export PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
RUN="$PY -m canfl.teacher.run --dataset road"
DATE=20261222
SEEDS=(0 1 2)

# 定案老師的設定（scr-data-ep3-s0-20261127/config.json），只有 --epochs、--max-minutes 不同
train_args() {
    echo "--split v2 --ratio 0.15 --epochs 5 --lr 1e-4 --batch 16 --accum 4 --segments 4" \
        "--train-source ambient --ckpt-val strat --max-minutes 420"
}

job() {
    local name=$1 s run
    case $name in
    ep5-s[0-2])
        s=${name#ep5-s}
        run=ep5-s$s-$DATE
        echo "$RUN train --name $run --seed $s $(train_args)" \
            "&& $RUN msgscore --name $run --sets dev,cal --tag final"
        ;;
    *)
        echo "沒有這個工作：$name" >&2
        exit 2
        ;;
    esac
}

case ${1:-} in
jobs)
    # 工作在佇列的 bash -c 裡執行：環境變數要寫進每一行（2.2-17 偏離 1 的教訓）
    pre="cd $(cd "$(dirname "$0")/.." && pwd) && export PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1"
    for s in "${SEEDS[@]}"; do
        printf '%s\t%s && %s\n' "ep5-s$s" "$pre" "$(job "ep5-s$s")"
    done
    ;;
run)
    cmd=$(job "${2:?缺少工作名稱}")
    echo "[$(date '+%F %T')] $cmd"
    eval "$cmd"
    ;;
*)
    sed -n '2,11p' "$0"
    exit 2
    ;;
esac
