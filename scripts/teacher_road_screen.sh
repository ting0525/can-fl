#!/usr/bin/env bash
# 2.2-14 篩選實驗（docs/steps/2.2-14-screening.md）。一個工作一張卡，在主機二執行：
#   scripts/host2_job.sh start scr-base  'bash scripts/teacher_road_screen.sh base'
#   scripts/host2_job.sh start scr-data  'bash scripts/teacher_road_screen.sh data'
#   scripts/host2_job.sh start scr-ep3   'bash scripts/teacher_road_screen.sh ep3'
#   scripts/host2_job.sh start scr-m30   'bash scripts/teacher_road_screen.sh m30'
#   scripts/host2_job.sh start scr-fold  'bash scripts/teacher_road_screen.sh fold'
#   scripts/host2_job.sh start scr-final 'bash scripts/teacher_road_screen.sh final <名稱> [<名稱>…]'
# 2.2-16（docs/steps/2.2-16-scr-data-seeds.md）：
#   bash scripts/teacher_road_screen.sh data-seed <種子> [<之後再打 final 的名稱>…]
#   bash scripts/teacher_road_screen.sh base-strat <種子>… [-- <之後再打 final 的名稱>…]
# 共同設定跟 teacher_road_v2.sh 的 v2-amb-seg4 一樣（seg4、lr 1e-4、批次 16×4、只用正常錄製），
# 新訓練的都用 --ckpt-val strat（選 checkpoint 的窗口按錄製分層）。
set -u
mode=${1:?模式：base｜data｜ep3｜m30｜fold｜final｜data-seed｜base-strat}
shift
R="uv run python -m canfl.teacher.run"
TR="--split v2 --train-source ambient --ckpt-val strat --segments 4 --seed 0"
TR="$TR --lr 1e-4 --batch 16 --accum 4 --ratio 0.15 --epochs 1.5 --max-train 9831"
TEST_RECS="ambient_dyno_drive_benign_anomaly,ambient_dyno_drive_extended_short"
TEST_RECS="$TEST_RECS,ambient_highway_street_driving_long"
CAL_REC="ambient_dyno_drive_extended_long"

run() {
    echo "=== $(date '+%H:%M:%S') $*"
    "$@" || echo "!!! failed ($?): $*"
}

# 打校準＋測試；別張卡還在訓練的模型先等它的 train.json（訓練結束才寫），最多等 4 小時
final() {
    local n f=~/data/can-fl/teacher-road/runs/$1/train.json
    for n in $(seq 240); do
        [ -f "$f" ] && break
        [ "$n" = 1 ] && echo "=== $(date '+%H:%M:%S') 等 $1 訓練完"
        sleep 60
    done
    [ -f "$f" ] || { echo "!!! 等不到 $f"; return; }
    run $R msgscore --name "$1" --sets cal,test --tag final
}

cat .commit 2>/dev/null || git log --oneline -1
# 後面的同名選項蓋掉前面的（argparse 取最後一個）
# shellcheck disable=SC2086
case $mode in
base)
    for s in 0 1 2; do run $R msgscore --name "v2-amb-seg4-s$s" --sets dev --tag dev; done
    ;;
data)
    run $R train --name scr-data-s0 $TR --max-train 0 --max-minutes 150
    run $R msgscore --name scr-data-s0 --sets dev --tag dev
    ;;
ep3)
    run $R train --name scr-ep3-s0 $TR --epochs 3 --max-minutes 120
    run $R msgscore --name scr-ep3-s0 --sets dev --tag dev
    ;;
m30)
    run $R train --name scr-m30-s0 $TR --ratio 0.30 --max-minutes 90
    run $R msgscore --name scr-m30-s0 --sets dev --tag dev
    ;;
fold)
    run $R train --name scr-fold-s0 $TR --max-minutes 90 --holdout "$TEST_RECS,$CAL_REC"
    run $R msgscore --name scr-fold-s0 --sets devnormal --tag fold \
        --holdout-recs "$TEST_RECS,$CAL_REC" --holdout-minutes 2
    ;;
final)
    for n in "$@"; do final "$n"; done
    ;;
data-seed)
    s=${1:?種子}
    shift
    run $R train --name "scr-data-s$s" $TR --max-train 0 --max-minutes 150 --seed "$s"
    run $R msgscore --name "scr-data-s$s" --sets dev --tag dev
    final "scr-data-s$s"
    for n in "$@"; do final "$n"; done
    ;;
base-strat)
    seeds=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do
        seeds+=("$1")
        shift
    done
    [ $# -gt 0 ] && shift
    for s in "${seeds[@]}"; do
        run $R train --name "scr-base-s$s" $TR --max-minutes 90 --seed "$s"
        run $R msgscore --name "scr-base-s$s" --sets dev --tag dev
    done
    for n in "$@"; do final "$n"; done
    ;;
*)
    echo "不認得的模式：$mode"
    exit 2
    ;;
esac
echo "=== all done $(date '+%H:%M:%S')"
