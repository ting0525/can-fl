#!/usr/bin/env bash
# 把主機一的實驗資料同步到筆電，每一步做完跑一次。
#
# - 主機一 WSL 的 ~/data/can-fl → 筆電的 ~/data/can-fl；~/logs → ~/data/can-fl/logs-host1
# - 只傳有變動的檔案（比對 sha256），傳完逐檔驗證
# - 主機一已經刪掉的檔案，筆電這邊不會自動刪，只列出來
# - 最後把 outputs/*.json 複製到 repo 的 results/，再自己提交
#
# 用法（在筆電的 Git Bash）：scripts/sync_laptop.sh
set -euo pipefail

HOST=fl-cloud
DISTRO=Ubuntu-24.04
STAGE=/mnt/c/Users/tim/can-fl-transfer # 主機一 WSL 看到的暫存資料夾
STAGE_SCP=/C:/Users/tim/can-fl-transfer # 同一個資料夾，scp 的寫法
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOCAL=data/can-fl # 相對於家目錄，兩邊一樣
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

b64() { printf '%s' "$1" | base64 -w0; }

# 跟 host1_job.sh 一樣：在 WSL 裡執行一段 bash，經 base64 傳過去避開好幾層引號
wsl_run() {
    ssh -o BatchMode=yes "$HOST" "wsl -d $DISTRO -- bash -lc \"echo $(b64 "$1") | base64 -d | bash\"" |
        tr -d '\r\0'
}

cd "$HOME"

echo "[1/4] 主機一算檢查碼"
wsl_run "cd ~ && find $LOCAL logs -type f -print0 | sort -z | xargs -0 sha256sum |
    sed 's,  logs/,  $LOCAL/logs-host1/,'" >"$TMP/remote.sha256"
echo "  主機一有 $(wc -l <"$TMP/remote.sha256") 個檔案"

echo "[2/4] 比對筆電上的檔案"
while read -r sum path; do
    if [[ ! -f $path ]] || [[ $(sha256sum "$path" | cut -d' ' -f1) != "$sum" ]]; then
        echo "$sum  $path" >>"$TMP/need.sha256"
    fi
done <"$TMP/remote.sha256"

if [[ -s $TMP/need.sha256 ]]; then
    n=$(wc -l <"$TMP/need.sha256")
    echo "  要傳 $n 個檔案："
    cut -d' ' -f3- "$TMP/need.sha256" | sed 's/^/    /'
    # 換回主機一上的路徑
    cut -d' ' -f3- "$TMP/need.sha256" | sed "s,^$LOCAL/logs-host1/,logs/," >"$TMP/list.txt"

    echo "[3/4] 打包、傳回筆電、解開"
    wsl_run "rm -rf $STAGE && mkdir -p $STAGE"
    scp -q -o BatchMode=yes "$TMP/list.txt" "$HOST:$STAGE_SCP/list.txt"
    wsl_run "cd ~ && tr -d '\r' < $STAGE/list.txt > $STAGE/list.unix &&
        tar -cf - -T $STAGE/list.unix --transform 's,^logs/,$LOCAL/logs-host1/,' |
        xz -T0 -6 > $STAGE/sync.tar.xz"
    start=$(date +%s)
    scp -q -o BatchMode=yes "$HOST:$STAGE_SCP/sync.tar.xz" "$TMP/"
    echo "  $(du -h "$TMP/sync.tar.xz" | cut -f1)，$(($(date +%s) - start)) 秒"
    tar -C "$HOME" -xJf "$TMP/sync.tar.xz"
    wsl_run "rm -rf $STAGE"
    sha256sum -c --quiet "$TMP/need.sha256"
    echo "  $n 個檔案驗證通過"
else
    echo "[3/4] 筆電已經是最新的，不用傳"
fi

cut -d' ' -f3- "$TMP/remote.sha256" | sort >"$TMP/remote.list"
find "$LOCAL" -type f | sort >"$TMP/local.list"
extra=$(comm -13 "$TMP/remote.list" "$TMP/local.list")
if [[ -n $extra ]]; then
    echo "  只在筆電上有（主機一已經刪掉，或是筆電自己產生的），沒有動："
    echo "$extra" | sed 's/^/    /'
fi

echo "[4/4] 結果檔複製到 repo 的 results/"
mkdir -p "$REPO/results"
cp "$LOCAL"/outputs/*.json "$REPO/results/"
git -C "$REPO" status --short results
