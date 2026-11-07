#!/usr/bin/env bash
# 2.2-9 ROAD 的老師（2026-11-07）。在主機一 ~/can-fl 執行：
#   scripts/host1_job.sh start teacher-road 'bash scripts/teacher_road.sh'
# 做法跟 Car-Hacking 一樣（D34、D36），訓練量也一樣（最多 9,831 個公開正常窗口、1.5 個 epoch）。
# 照重要性排：主力 → 簡單基準 → 從零訓練 → 監督式上限 → BERT → 遮 30% → 挑比例、做知識包。
set -u
R="uv run python -m canfl.teacher.run --dataset road"
E=${E:-1.5}
LR=${LR:-1e-4}
MM=${MM:-70}
N=${N:-9831}

run() {
    echo "=== $(date '+%H:%M:%S') $*"
    "$@" || echo "!!! failed ($?): $*"
}

run $R prep
run $R train --name mb15 --ratio 0.15 --epochs "$E" --lr "$LR" --max-train "$N" --max-minutes "$MM"
run $R score --name mb15
run $R baselines
run $R train --name scratch --scratch --ratio 0.15 --epochs "$E" --lr "$LR" --max-train "$N" \
    --max-minutes "$MM"
run $R score --name scratch
run $R supervised --name supervised
run $R train --name bert --kind bert --ratio 0.15 --epochs "$E" --lr "$LR" --max-train "$N" \
    --batch 16 --accum 4 --max-minutes "$MM"
run $R score --name bert
run $R train --name mb30 --ratio 0.30 --epochs "$E" --lr "$LR" --max-train "$N" --max-minutes "$MM"
run $R score --name mb30
BEST=$($R choose mb15 mb30 | tail -1)
echo "=== chosen: $BEST"
run $R pack --name "$BEST"
run $R table
echo "=== all done $(date '+%H:%M:%S')"
