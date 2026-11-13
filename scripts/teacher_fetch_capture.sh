#!/usr/bin/env bash
# 把整段打分的結果（runs/<名稱>/capture-nll/*.npz，D40）抓到筆電的 ~/data/can-fl/teacher-road/runs/。
# 檔案太大（每個老師約十幾 MB），不進 git；算出來的指標 JSON 才放 results/。
# 用法：HOST=fl-fleet bash scripts/teacher_fetch_capture.sh amb-seg4-s0 [amb-seg4-s1 …]
set -euo pipefail
HOST=${HOST:-fl-fleet}
dst="$HOME/data/can-fl/teacher-road/runs"
for name in "$@"; do
    [[ $name =~ ^[a-z0-9-]+$ ]] || { echo "名稱不對：$name" >&2; exit 2; }
    mkdir -p "$dst/$name"
    job="cd ~/data/can-fl/teacher-road/runs && tar cf - $name/capture-nll $name/config.json"
    if [ "$HOST" = fl-cloud ]; then
        ssh -o BatchMode=yes fl-cloud "wsl -d Ubuntu-24.04 -- bash -lc \"echo $(printf '%s' "$job | base64 -w0" | base64 -w0) | base64 -d | bash\"" | base64 -d
    else
        ssh -o BatchMode=yes "$HOST" "$job"
    fi | tar xf - -C "$dst"
    echo "$name: $(ls "$dst/$name/capture-nll" | wc -l) 個錄製"
done
