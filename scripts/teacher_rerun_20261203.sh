#!/usr/bin/env bash
# 2.2-17：用現在的老師重做重要實驗（事前登記：docs/steps/2.2-17-current-teacher-rerun.md）。
#
# 用法：
#   bash scripts/teacher_rerun_20261203.sh jobs host2   印出主機二的工作清單（給 student_fm_queue.py）
#   bash scripts/teacher_rerun_20261203.sh run <名稱>   在主機上執行一個工作（主機一用這個）
#
# 主機二：從登記的 commit 匯出到 ~/can-fl-tr/<sha>/，在那裡執行
#   ~/can-fl/.venv/bin/python scripts/student_fm_queue.py jobs.tsv --state ~/jobs-tr --max 3
# 主機一：WSL 的 ~/can-fl（aae1fce，老師程式跟登記的 commit 相同），用 host1_job.sh 依序跑 e5-s0、e5-s1。
set -euo pipefail

PY=${PY:-$HOME/can-fl/.venv/bin/python}
export PYTHONPATH=src
RUN="$PY -m canfl.teacher.run --dataset road"
CUR=(scr-data-ep3-s0-20261127 scr-data-ep3-s1-confirm-20261129 scr-data-ep3-s2-confirm-20261129)

# 現在的老師的設定（scr-data-ep3-s0-20261127/config.json），對照只改一項
train_args() {
    echo "--split v2 --ratio 0.15 --epochs 3 --lr 1e-4 --batch 16 --accum 4 --segments 4" \
        "--train-source ambient --ckpt-val strat --max-minutes 210"
}

job() {
    local name=$1 s
    case $name in
    e1-s1 | e1-s2)  # 種子 1、2 考測試集（開發集和校準集 2.3-0 已打分）
        s=${name#e1-s}
        echo "$RUN msgscore --name ${CUR[$s]} --sets test --tag rerun-test-20261203"
        ;;
    e2-s0 | e2-s1 | e2-s2)  # 29 段攻擊錄製整段逐條打分（文獻規則、所有檔評估）
        s=${name#e2-s}
        echo "$RUN capture --name ${CUR[$s]} --which attacks"
        ;;
    e4-s0 | e4-s1 | e4-s2 | e5-s0 | e5-s1 | e5-s2)
        s=${name#e?-s}
        local extra run
        if [[ $name == e4-* ]]; then
            extra="--fields ib" run=scr-data-ep3-nogap-s$s-20261203
        else
            extra="--scratch" run=scr-data-ep3-scratch-s$s-20261203
        fi
        echo "$RUN train --name $run --seed $s $(train_args) $extra" \
            "&& $RUN msgscore --name $run --sets dev,cal,test --tag final" \
            "&& $RUN capture --name $run --which masq"
        ;;
    *)
        echo "沒有這個工作：$name" >&2
        exit 2
        ;;
    esac
}

case ${1:-} in
jobs)
    # 必做的先跑；主機一跑 e5-s0、e5-s1
    for n in e1-s1 e1-s2 e2-s0 e2-s1 e2-s2 e4-s0 e4-s1 e4-s2 e5-s2; do
        printf '%s\t%s\n' "$n" "$(job "$n")"
    done
    ;;
run)
    cmd=$(job "${2:?缺少工作名稱}")
    echo "[$(date '+%F %T')] $cmd"
    eval "$cmd"
    ;;
*)
    sed -n '2,10p' "$0"
    exit 2
    ;;
esac
