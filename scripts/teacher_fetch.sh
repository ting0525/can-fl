#!/usr/bin/env bash
# 從主機一抓老師的結果到 repo（D21：結果檔進 git；模型權重和知識包不抓）。
# 用法：bash scripts/teacher_fetch.sh [teacher|teacher-road]（預設 teacher＝Car-Hacking）
#       HOST=fl-fleet bash scripts/teacher_fetch.sh teacher-road   從主機二抓（D39）；同名的執行會蓋掉
set -euo pipefail
cd "$(dirname "$0")/.."
D=${1:-teacher}
tmp=$(mktemp -d)
job="cd ~/data/can-fl && tar czf - \$(ls $D/*.json $D/runs/*/*.json $D/runs/*/scores.npz knowledge/$D-m*/meta.json 2>/dev/null) | base64 -w0"
b64=$(printf '%s' "$job" | base64 -w0)
HOST=${HOST:-fl-cloud}
if [ "$HOST" = fl-cloud ]; then
    ssh -o BatchMode=yes fl-cloud "wsl -d Ubuntu-24.04 -- bash -lc \"echo $b64 | base64 -d | bash\""
else
    ssh -o BatchMode=yes "$HOST" "echo $b64 | base64 -d | bash"
fi | base64 -d | tar xzf - -C "$tmp"
mkdir -p "results/$D"
# 最上層的彙整檔（results.json、chosen.json…）只認主機一的，主機二只抓 runs/ 底下各次執行
[ "$HOST" = fl-cloud ] && { cp "$tmp"/$D/*.json "results/$D/" 2>/dev/null || true; }
[ -d "$tmp/$D/runs" ] && cp -r "$tmp"/$D/runs/. "results/$D/"
if [ -d "$tmp/knowledge" ]; then
    mkdir -p "results/$D/knowledge" && cp -r "$tmp"/knowledge/. "results/$D/knowledge/"
fi
rm -rf "$tmp"
find "results/$D" -name '*.json' | sort
