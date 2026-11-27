#!/usr/bin/env bash
# 2.2-15：只用 ambient_highway_street_driving_long 訓練的老師，對齊 Moriano 2026（JISA）§4.4 的訓練資料
# （「We used the longest benign capture in the ROAD dataset (i.e., ambient-highway-street-driving-long)」）。
# 一個種子一張卡，在主機二執行：
#   scripts/host2_job.sh start hwy-s0 'bash scripts/teacher_road_highway.sh 0'
# 設定跟 v2-amb-seg4（scripts/teacher_road_v2.sh）完全一樣，只多 --only-recs：
#   v2-hwy-seg4-s<種子>：訓練 → v2 評估集打分 → 13 個偽裝錄製整段打分（Moriano 規則用）
set -u
s=${1:?種子}
R="uv run python -m canfl.teacher.run --dataset road"
TR="--ratio 0.15 --epochs 1.5 --lr 1e-4 --max-train 9831 --max-minutes 90 --batch 16 --accum 4"
TR="$TR --segments 4 --seed $s --split v2 --train-source ambient"
HWY=ambient_highway_street_driving_long

run() {
    echo "=== $(date '+%H:%M:%S') $*"
    "$@" || echo "!!! failed ($?): $*"
}

cat .commit 2>/dev/null || git log --oneline -1
# shellcheck disable=SC2086
run $R train --name "v2-hwy-seg4-s$s" $TR --only-recs "$HWY"
run $R score --name "v2-hwy-seg4-s$s"
run $R capture --name "v2-hwy-seg4-s$s" --which masq
echo "=== all done $(date '+%H:%M:%S')"
