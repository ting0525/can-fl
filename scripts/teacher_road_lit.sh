#!/usr/bin/env bash
# 2.2-11 文獻對照（D40）的老師：只用正常錄製（ambient）訓練，再整段打分 29 個攻擊錄製。
# 在主機二 ~/can-fl 執行，一個種子一張卡：
#   scripts/host2_job.sh start lit-s0 'bash scripts/teacher_road_lit.sh 0'
# 設定跟 mb15-seg4 一樣（D37 的訓練量、D38 每 32 條一段讀），只差訓練窗口只從正常錄製挑。
# 第二個參數是欄位（預設 ibg）。拿掉間隔的版本（2.2-11 L5，檢查偽裝攻擊是不是靠時間痕跡）：
#   scripts/host2_job.sh start lit-nogap-s0 'bash scripts/teacher_road_lit.sh 0 ib'
set -u
s=${1:?種子}
fields=${2:-ibg}
R="uv run python -m canfl.teacher.run --dataset road"
case $fields in
ibg) name="amb-seg4-s$s" ;;
ib) name="amb-nogap-seg4-s$s" ;;
*) name="amb-f$fields-seg4-s$s" ;;
esac

run() {
    echo "=== $(date '+%H:%M:%S') $*"
    "$@" || echo "!!! failed ($?): $*"
}

cat .commit 2>/dev/null || git log --oneline -1
run $R train --name "$name" --ratio 0.15 --epochs 1.5 --lr 1e-4 --max-train 9831 --max-minutes 90 \
    --batch 16 --accum 4 --segments 4 --seed "$s" --train-source ambient --fields "$fields"
run $R capture --name "$name" --which attacks
run $R score --name "$name"
echo "=== all done $(date '+%H:%M:%S')"
