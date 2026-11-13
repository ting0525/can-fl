#!/usr/bin/env bash
# 2.2-10 ROAD 老師的補充對照（D38，2026-11-07）。在主機一 ~/can-fl 執行：
#   scripts/host1_job.sh start teacher-road-abl 'bash scripts/teacher_road_ablation.sh'
# 設定都跟 mb15-seg4 一樣（D37 的訓練量、每 32 條一段讀），只改一個東西：
#   1. 欄位消融：拿掉間隔（ib）、拿掉位元組（ig）、只留 ID（i）。ROAD 偽裝攻擊是事後刪合法報文做的，
#      間隔可能留下痕跡（Verma 2024 p.21–22），要看偽裝攻擊的 AUC 掉多少。
#   2. 多個種子：主力、從零訓練、BERT 各再跑種子 1、2（訓練窗口不變，只變初始化、遮法、順序）。
# 照重要性排，先跑欄位消融。
set -u
R="uv run python -m canfl.teacher.run --dataset road"
C="--ratio 0.15 --epochs 1.5 --lr 1e-4 --max-train 9831 --max-minutes 70 --batch 16 --accum 4"

run() {
    echo "=== $(date '+%H:%M:%S') $*"
    "$@" || echo "!!! failed ($?): $*"
}

one() { # 名稱 其他參數…
    local name=$1
    shift
    run $R train --name "$name" $C "$@"
    run $R score --name "$name"
}

git log --oneline -1
git status --short
one nogap-seg4 --segments 4 --fields ib
one nobytes-seg4 --segments 4 --fields ig
one idonly-seg4 --segments 4 --fields i
for s in 1 2; do
    one "mb15-seg4-s$s" --segments 4 --seed "$s"
    one "scratch-seg4-s$s" --segments 4 --scratch --seed "$s"
    one "bert-s$s" --kind bert --seed "$s"
done
run $R table
echo "=== all done $(date '+%H:%M:%S')"
