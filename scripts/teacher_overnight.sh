#!/usr/bin/env bash
# 2.2 老師的整夜流程（2026-11-07）。在主機一 ~/can-fl 執行：
#   scripts/host1_job.sh start teacher-night 'bash scripts/teacher_overnight.sh'
# 照優先順序跑：主力老師（遮 15%、30%）→ 評估、簡單基準、分組遮檢查、知識包 → 從零訓練 →
# BERT 基準 → 監督式上限 → 窗口和間隔的敏感度。一個階段失敗就記下來、接著跑下一個。
# 參數可以用環境變數覆蓋：E（epoch）、LR、MM（每次訓練的分鐘上限）。
# 從零訓練用跟主力一樣的超參數（El Boukkouri 2022 兩邊完全一樣）；另外在最後補一組
# 從零訓練常用的較高學習率 LRS（ModernBERT 預訓練 8e-4、RoBERTa 6e-4），當敏感度。
set -u
R="uv run python -m canfl.teacher.run"
E=${E:-1.5}
LR=${LR:-1e-4}
LRS=${LRS:-5e-4}
MM=${MM:-70}
SM=${SM:-15}

run() {
    echo "=== $(date '+%H:%M:%S') $*"
    "$@" || echo "!!! failed ($?): $*"
}

run $R train --name mb15 --ratio 0.15 --epochs "$E" --lr "$LR" --max-minutes "$MM"
run $R score --name mb15
run $R train --name mb30 --ratio 0.30 --epochs "$E" --lr "$LR" --max-minutes "$MM"
run $R score --name mb30
BEST=$($R choose mb15 mb30 | tail -1)
RATIO=0.15
[ "$BEST" = "mb30" ] && RATIO=0.30
echo "=== chosen: $BEST (ratio $RATIO)"
run $R baselines
run $R pll --name "$BEST" --n 40
run $R pack --name "$BEST"
run $R train --name scratch --scratch --ratio "$RATIO" --epochs "$E" --lr "$LR" --max-minutes "$MM"
run $R score --name scratch
run $R train --name bert --kind bert --ratio "$RATIO" --epochs "$E" --lr "$LR" \
    --batch 16 --accum 4 --max-minutes "$MM"
run $R score --name bert
run $R supervised --name supervised
# 2.2-5 敏感度：同樣的詞元量（約 3,000 個 128 條窗口），只練 1 個 epoch，跟同預算的 128 條比。
# 每次更新都是約 16 個 128 條窗口的詞元量；256 條的批次減半，顯存才不會超過 10 GB（D19）
for spec in "s-w128 128 0 3000 4 4" "s-w64 64 0 6000 8 4" "s-w256 256 0 1500 2 4" \
    "s-ms01 128 1 3000 4 4"; do
    set -- $spec
    run $R train --name "$1" --window "$2" --decimals "$3" --max-train "$4" --ratio "$RATIO" \
        --epochs 1 --lr "$LR" --batch "$5" --accum "$6" --max-minutes "$SM" --eval-every 50
    run $R score --name "$1" --scale 0.4
done
run $R train --name scratch-lr5e-4 --scratch --ratio "$RATIO" --epochs "$E" --lr "$LRS" \
    --max-minutes "$MM"
run $R score --name scratch-lr5e-4
run $R table
echo "=== all done $(date '+%H:%M:%S')"
