#!/usr/bin/env bash
# 2.2-21：用定案老師的設定重做舊老師的對照實驗（事前登記：docs/steps/2.2-21-teacher-rerun-final.md）。
#
# 用法：
#   bash scripts/teacher_rerun_20261219.sh jobs host2   主機二的工作清單（name<TAB>指令，給 gpu_queue.py）
#   bash scripts/teacher_rerun_20261219.sh jobs host1   主機一的工作名稱（依序用 run 執行）
#   bash scripts/teacher_rerun_20261219.sh run <名稱>   直接執行一個工作
#
# 每個對照老師：照定案老師 scr-data-ep3-s0-20261127 的 config 訓練，只改一項 → 開發、校準、測試集
# 打分（msgscore，tag final）→ 13 段偽裝錄製整段打分（capture masq，Moriano 規則用）。
# 監督式上限（sup）是分類模型，只存開發、校準、測試集的窗口分數，不做整段打分。
set -euo pipefail

PY=${PY:-$HOME/can-fl/.venv/bin/python}
export PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
RUN="$PY -m canfl.teacher.run --dataset road"
DATE=20261219
SEEDS=(0 1 2)
TGROUPS=(seg1 bert sup dyno hwy n9831 m30 m10 lr5 seg2)

# 定案老師的設定（scr-data-ep3-s0-20261127/config.json）；後面的參數覆蓋前面的（argparse 取最後一個）
train_args() {
    echo "--split v2 --ratio 0.15 --epochs 3 --lr 1e-4 --batch 16 --accum 4 --segments 4" \
        "--train-source ambient --ckpt-val strat --max-minutes 420"
}

extra() {
    case $1 in
    seg1) echo "--segments 1 --batch 4 --accum 16" ;;  # 一次讀 128 條（batch 16、8 顯存不夠）
    bert) echo "--kind bert" ;;  # BERT-base（每 32 條一段）
    dyno) echo "--train-source dyno" ;;  # 只用台架上的正常錄製
    hwy) echo "--only-recs ambient_highway_street_driving_long" ;;  # 只用 Moriano 2026 用的那段
    n9831) echo "--max-train 9831" ;;  # 舊的訓練量（9,831 窗）
    m30) echo "--ratio 0.30" ;;
    m10) echo "--ratio 0.10" ;;
    lr5) echo "--lr 5e-5" ;;
    seg2) echo "--segments 2 --batch 8 --accum 8" ;;  # 每窗切 2 段（每段 64 條；batch 16 顯存不夠，12/19 07:53）
    *) return 1 ;;
    esac
}

job() {
    local name=$1 g s run
    case $name in
    cap-nobytes-s? | cap-idonly-s?)  # 2.2-19 的輸入消融老師補整段偽裝打分
        g=${name#cap-} s=${g#*-s} g=${g%-s*}
        echo "$RUN capture --name scr-data-ep3-$g-s$s-20261206 --which masq"
        ;;
    t-*-s?)
        g=${name#t-} s=${g##*-s} g=${g%-s*}
        run=rr-$g-s$s-$DATE
        if [[ $g == sup ]]; then
            echo "$RUN supervised --split v2 --name $run --seed $s --epochs 3 --sets dev,cal,test"
        else
            echo "$RUN train --name $run --seed $s $(train_args) $(extra "$g")" \
                "&& $RUN msgscore --name $run --sets dev,cal,test --tag final" \
                "&& $RUN capture --name $run --which masq"
        fi
        ;;
    *)
        echo "沒有這個工作：$name" >&2
        exit 2
        ;;
    esac
}

case ${1:-} in
jobs)
    # 主機一（RTX 5060 Ti）：只有 ID 的權重在那裡；sup、hwy 不跟定案老師細比，seg1 預期差很大（登記）
    host1=(cap-idonly-s0 cap-idonly-s1 cap-idonly-s2)
    for g in sup hwy seg1; do
        for s in "${SEEDS[@]}"; do host1+=("t-$g-s$s"); done
    done
    all=(cap-nobytes-s0 cap-nobytes-s1 cap-nobytes-s2)
    for s in "${SEEDS[@]}"; do
        for g in "${TGROUPS[@]}"; do all+=("t-$g-s$s"); done
    done
    case ${2:-} in
    host1) printf '%s\n' "${host1[@]}" ;;
    host2)
        # 工作在佇列的 bash -c 裡執行：環境變數要寫進每一行（2.2-17 偏離 1 就是漏了 PYTHONPATH）
        pre="cd $(cd "$(dirname "$0")/.." && pwd) && export PYTHONPATH=src HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1"
        for n in "${all[@]}"; do
            [[ " ${host1[*]} " == *" $n "* ]] && continue
            printf '%s\t%s && %s\n' "$n" "$pre" "$(job "$n")"
        done
        ;;
    *)
        echo "要寫 host1 或 host2" >&2
        exit 2
        ;;
    esac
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
