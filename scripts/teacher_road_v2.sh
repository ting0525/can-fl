#!/usr/bin/env bash
# 2.2-13（D42）新切分 v2 的老師：正常錄製 15 秒一塊、攻擊錄製整檔分。一個種子一張卡，在主機二執行：
#   scripts/host2_job.sh start v2-s0 'bash scripts/teacher_road_v2.sh 0'
# 設定跟 amb-seg4（D38、D40）一樣，只差 --split v2：
#   1. v2-amb-seg4-s<種子>：只用正常錄製（台架＋上路）訓練 → 評估集打分 → 29 個攻擊錄製整段打分（文獻對照用）
#   2. v2-dyno-seg4-s<種子>：只用台架上的正常錄製訓練（照 Blevins 2021 的對照）→ 評估集打分
# 種子 0 最後再跑三個簡單基準（同一批訓練來源：只用正常錄製）。
set -u
s=${1:?種子}
R="uv run python -m canfl.teacher.run --dataset road"
TR="--ratio 0.15 --epochs 1.5 --lr 1e-4 --max-train 9831 --max-minutes 90 --batch 16 --accum 4"
TR="$TR --segments 4 --seed $s --split v2"

run() {
    echo "=== $(date '+%H:%M:%S') $*"
    "$@" || echo "!!! failed ($?): $*"
}

cat .commit 2>/dev/null || git log --oneline -1
# shellcheck disable=SC2086
run $R train --name "v2-amb-seg4-s$s" $TR --train-source ambient
run $R score --name "v2-amb-seg4-s$s"
run $R capture --name "v2-amb-seg4-s$s" --which attacks
# shellcheck disable=SC2086
run $R train --name "v2-dyno-seg4-s$s" $TR --train-source dyno
run $R score --name "v2-dyno-seg4-s$s"
if [ "$s" = 0 ]; then
    run $R baselines --split v2 --train-source ambient
fi
echo "=== all done $(date '+%H:%M:%S')"
