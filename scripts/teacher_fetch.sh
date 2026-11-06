#!/usr/bin/env bash
# 從主機一抓老師的結果 JSON 到 repo 的 results/teacher/（D21：結果檔進 git；模型權重和知識包不抓）。
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
job='cd ~/data/can-fl && tar czf - $(ls teacher/*.json teacher/runs/*/*.json teacher/runs/*/scores.npz knowledge/teacher-*/meta.json 2>/dev/null) | base64 -w0'
b64=$(printf '%s' "$job" | base64 -w0)
ssh -o BatchMode=yes fl-cloud "wsl -d Ubuntu-24.04 -- bash -lc \"echo $b64 | base64 -d | bash\"" |
    base64 -d | tar xzf - -C "$tmp"
mkdir -p results/teacher
cp "$tmp"/teacher/*.json results/teacher/ 2>/dev/null || true
[ -d "$tmp/teacher/runs" ] && cp -r "$tmp"/teacher/runs/. results/teacher/
if [ -d "$tmp/knowledge" ]; then
    mkdir -p results/teacher/knowledge && cp -r "$tmp"/knowledge/. results/teacher/knowledge/
fi
rm -rf "$tmp"
find results/teacher -name '*.json' | sort
