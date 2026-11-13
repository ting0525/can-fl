#!/usr/bin/env bash
# D38：老師改成每 32 條一段讀，Car-Hacking 的老師也照同樣讀法重練一次、重做知識包，兩個資料集的
# 老師才一致。設定跟 Car-Hacking 的 mb15 一樣（全部公開正常窗口、1.5 個 epoch、lr 1e-4），只改讀法。
# 新的知識包寫到 knowledge/teacher-mb15-seg4，不動原本的 teacher-mb15。在主機一 ~/can-fl 執行：
#   scripts/host1_job.sh start teacher-ch-seg4 'bash scripts/teacher_ch_seg4.sh'
set -u
R="uv run python -m canfl.teacher.run"

run() {
    echo "=== $(date '+%H:%M:%S') $*"
    "$@" || echo "!!! failed ($?): $*"
}

git log --oneline -1
run $R train --name mb15-seg4 --ratio 0.15 --epochs 1.5 --lr 1e-4 --max-minutes 70 \
    --batch 16 --accum 4 --segments 4
run $R score --name mb15-seg4
run $R pack --name mb15-seg4
run $R table
echo "=== all done $(date '+%H:%M:%S')"
