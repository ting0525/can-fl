#!/usr/bin/env bash
# 2.2-17、2.2-21：把老師的設定、逐報文分數和整段打分抓到筆電 ~/data/can-fl/teacher-road/runs/<名稱>/。
# 監督式上限（2.2-21）存的是窗口分數 scores-final.npz 和 metrics.json，也一起抓。
# 權重（best/）不抓；分數檔大，不進 git，算出來的 JSON 才放 results/teacher-rerun-20261203/。
# 用法：HOST=fl-fleet bash scripts/teacher_rerun_fetch.sh 名稱…    （主機一：HOST=fl-cloud）
set -euo pipefail
HOST=${HOST:-fl-fleet}
dst="$HOME/data/can-fl/teacher-road/runs"
for name in "$@"; do
    [[ $name =~ ^[a-z0-9-]+$ ]] || { echo "名稱不對：$name" >&2; exit 2; }
    mkdir -p "$dst/$name"
    job="cd ~/data/can-fl/teacher-road/runs && tar cf - \$(cd $name && ls -d config.json train.json metrics.json msgscores-* scores-final.npz capture-nll 2>/dev/null | sed 's|^|$name/|')"
    if [ "$HOST" = fl-cloud ]; then
        ssh -o BatchMode=yes fl-cloud "wsl -d Ubuntu-24.04 -- bash -lc \"echo $(printf '%s' "$job | base64 -w0" | base64 -w0) | base64 -d | bash\"" | base64 -d
    else
        ssh -o BatchMode=yes "$HOST" "$job"
    fi | tar xf - -C "$dst"
    echo "$name: $(ls "$dst/$name" | tr '\n' ' ')；整段打分 $(ls "$dst/$name/capture-nll" 2>/dev/null | wc -l) 段"
done
