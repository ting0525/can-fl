#!/usr/bin/env bash
# 把筆電的程式（含還沒提交的改動）複製到主機二 ~/can-fl（D39）。主機二沒有 GitHub 的 deploy key，
# 不用 git；版本寫在 ~/can-fl/.commit（例如 74e8a0d+dirty），訓練時記進 config.json。
# 只複製程式、測試、腳本和 uv 設定；docs/、results/ 不複製。依賴有變時再到主機二跑 uv sync --frozen。
# 用法：bash scripts/host2_sync.sh
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${HOST2:-fl-fleet}
v=$(git rev-parse --short HEAD)
[ -n "$(git status --porcelain --untracked-files=no)" ] && v="$v+dirty"
# -z／--null：中文或有空白的檔名原樣傳給 tar（預設 git 會把中文檔名加引號，排除規則就對不上）
git -c core.quotePath=false ls-files -co --exclude-standard -z |
    grep -z -v -e '^results/' -e '^docs/' -e '^papers/' |
    tar czf - --null -T - | ssh -o BatchMode=yes "$HOST" "mkdir -p ~/can-fl && chmod 700 ~/can-fl && tar xzf - -C ~/can-fl && echo $v > ~/can-fl/.commit"
echo "主機二 ~/can-fl 已更新到 $v"
