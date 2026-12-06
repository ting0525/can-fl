#!/usr/bin/env bash
# 2.2-20 老師的分欄位打分（事前登記：docs/steps/2.2-20-teacher-field-scoring.md）。
#
# 用法（在主機二，從登記的 commit 匯出的資料夾裡執行）：
#   bash scripts/teacher_field_20261206.sh jobs     工作清單（給 student_fm_queue.py）
#   bash scripts/teacher_field_20261206.sh cmd <名稱>  印出一個工作的指令（field-s0..2）
set -euo pipefail

DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-$HOME/can-fl/.venv/bin/python}
RUN="cd $DIR && PYTHONPATH=src nice -n 10 $PY -m canfl.teacher.run --dataset road"
CHECK="cd $DIR && PYTHONPATH=src $PY -c 'import canfl; print(\"canfl from\", canfl.__file__)'"
CUR=(scr-data-ep3-s0-20261127 scr-data-ep3-s1-confirm-20261129 scr-data-ep3-s2-confirm-20261129)

job() {
    [[ $1 =~ ^field-s([0-2])$ ]] || {
        echo "沒有這個工作：$1" >&2
        exit 2
    }
    local s=${BASH_REMATCH[1]}
    echo "$CHECK && $RUN msgscore --name ${CUR[$s]} --by-field" \
        "--sets dev,cal,test,synlow,synhigh,synins --tag field"
}

case ${1:-} in
jobs) for n in field-s0 field-s1 field-s2; do printf '%s\t%s\n' "$n" "$(job "$n")"; done ;;
cmd) job "${2:?缺少工作名稱}" ;;
*)
    sed -n '2,6p' "$0"
    exit 2
    ;;
esac
