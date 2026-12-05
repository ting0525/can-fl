#!/usr/bin/env bash
# 2.2-19 老師的補充實驗（事前登記：docs/steps/2.2-19-teacher-supplementary.md）。
#
# 用法（在主機上，從登記的 commit 匯出的資料夾裡執行）：
#   bash scripts/teacher_supp_20261206.sh jobs host2   主機二的工作清單（給 student_fm_queue.py）
#   bash scripts/teacher_supp_20261206.sh jobs host1   主機一依序要跑的工作名稱
#   bash scripts/teacher_supp_20261206.sh cmd <名稱>    印出一個工作的指令
#
# 每個指令都先 cd 到這個資料夾、明寫 PYTHONPATH=src，並印出 canfl 是從哪裡載入的。
set -euo pipefail

DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-$HOME/can-fl/.venv/bin/python}
RUN="cd $DIR && PYTHONPATH=src nice -n 10 $PY -m canfl.teacher.run --dataset road"
LSTM="cd $DIR && PYTHONPATH=src nice -n 10 $PY -m canfl.teacher.lstm_base"
CHECK="cd $DIR && PYTHONPATH=src $PY -c 'import canfl; print(\"canfl from\", canfl.__file__)'"
CUR=(scr-data-ep3-s0-20261127 scr-data-ep3-s1-confirm-20261129 scr-data-ep3-s2-confirm-20261129)

# 現在的老師的設定（2.2-17 的 train_args），只改 --fields
train_args() {
    echo "--split v2 --ratio 0.15 --epochs 3 --lr 1e-4 --batch 16 --accum 4 --segments 4" \
        "--train-source ambient --ckpt-val strat --max-minutes 210"
}

job() {
    local name=$1 s
    [[ $name =~ ^(syn|win64|win256|nobytes|idonly|lstm|lstm30)-s([0-2])$ ]] || {
        echo "沒有這個工作：$name" >&2
        exit 2
    }
    s=${BASH_REMATCH[2]}
    case ${BASH_REMATCH[1]} in
    syn) echo "$CHECK && $RUN msgscore --name ${CUR[$s]} --sets synlow,synhigh --tag syn" ;;
    win64 | win256)
        local w=${BASH_REMATCH[1]#win}
        echo "$CHECK && $RUN msgscore --name ${CUR[$s]} --window $w --sets dev,cal,test --tag win$w"
        ;;
    nobytes | idonly)
        local f=ig run=scr-data-ep3-nobytes-s$s-20261206
        [[ ${BASH_REMATCH[1]} == idonly ]] && f=i run=scr-data-ep3-idonly-s$s-20261206
        echo "$CHECK && $RUN train --name $run --seed $s $(train_args) --fields $f" \
            "&& $RUN msgscore --name $run --sets dev,cal,test --tag final"
        ;;
    lstm) echo "$CHECK && $LSTM --name lstm-fill-s$s-20261206 --seed $s" ;;
    lstm30) echo "$CHECK && $LSTM --name lstm-fill-ep30-s$s-20261206 --seed $s --epochs 30" ;;
    esac
}

case ${1:-} in
jobs)
    case ${2:-} in
    host2)
        for n in syn-s0 syn-s1 syn-s2 win64-s0 win64-s1 win64-s2 win256-s0 win256-s1 win256-s2 \
            nobytes-s0 nobytes-s1 nobytes-s2; do
            printf '%s\t%s\n' "$n" "$(job "$n")"
        done
        ;;
    host1) echo lstm-s0 lstm-s1 lstm-s2 idonly-s0 idonly-s1 idonly-s2 ;;
    *) echo "jobs host2 或 jobs host1" >&2; exit 2 ;;
    esac
    ;;
cmd) job "${2:?缺少工作名稱}" ;;
*)
    sed -n '2,9p' "$0"
    exit 2
    ;;
esac
