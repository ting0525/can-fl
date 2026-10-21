#!/usr/bin/env bash
# 從筆電在主機一的 WSL 裡跑長時間的工作（安裝套件、訓練）。
#
# WSL 在沒有 Windows 端連線時會自己關掉，所以從 SSH 直接開 tmux 或 nohup，登出後工作就被砍了。
# 這裡改用 WMI 在主機一開一個不屬於 SSH 連線的 wsl.exe；工作跑完它就結束，WSL 隨後閒置關閉，
# 不會一直占著桌機的記憶體。
#
# 用法：
#   scripts/host1_job.sh start  <名稱> '<指令>'   在 ~/can-fl 底下執行，輸出寫到 ~/logs/<名稱>.log
#   scripts/host1_job.sh status <名稱>            是否還在跑，以及最後 20 行輸出
#   scripts/host1_job.sh stop   <名稱>
set -euo pipefail

HOST=fl-cloud
DISTRO=Ubuntu-24.04

b64() { printf '%s' "$1" | base64 -w0; }

# 在 WSL 裡執行一段 bash；經 base64 傳過去，避開 bash → PowerShell → wsl → bash 好幾層引號
wsl_run() {
    ssh -o BatchMode=yes "$HOST" "wsl -d $DISTRO -- bash -lc \"echo $(b64 "$1") | base64 -d | bash\"" |
        tr -d '\r\0'
}

# 在主機一的 Windows 上執行一段 PowerShell
ps_run() {
    local enc
    # 主機一的主控台預設是 Big5，不改成 UTF-8 的話中文會變亂碼
    enc=$(printf '%s' "[Console]::OutputEncoding=[Text.Encoding]::UTF8
$1" | iconv -f utf-8 -t utf-16le | base64 -w0)
    ssh -o BatchMode=yes "$HOST" "powershell -NoProfile -NonInteractive -EncodedCommand $enc" 2>&1 |
        grep -v -e CLIXML -e '<Objs' | tr -d '\r'
}

action=${1:-}
name=${2:-}
if [[ -z $action || -z $name ]]; then
    sed -n '2,11p' "$0"
    exit 2
fi
[[ $name =~ ^[a-z0-9-]+$ ]] || { echo "名稱只能用小寫英數字和 -" >&2; exit 2; }

running_check="[ -f ~/logs/$name.pid ] && kill -0 \$(cat ~/logs/$name.pid) 2>/dev/null"

case $action in
start)
    job=${3:?缺少要執行的指令}
    job_file="echo \$\$ > ~/logs/$name.pid
echo \"[\$(date '+%F %T')] start: $name\"
cd ~/can-fl
$job
rc=\$?
echo \"[\$(date '+%F %T')] exit=\$rc\"
rm -f ~/logs/$name.pid"
    wsl_run "mkdir -p ~/jobs ~/logs
if $running_check; then echo '$name 已經在跑了' >&2; exit 1; fi
echo $(b64 "$job_file") | base64 -d > ~/jobs/$name.sh"
    ps_run "\$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = \"wsl.exe -d $DISTRO -- bash -lc \`\"bash ~/jobs/$name.sh > ~/logs/$name.log 2>&1\`\"\"}
if (\$r.ReturnValue -ne 0) { \"啟動失敗 rc=\$(\$r.ReturnValue)\"; exit 1 }
\"已啟動 $name（Windows pid \$(\$r.ProcessId)），輸出在 ~/logs/$name.log\""
    ;;
status)
    wsl_run "if $running_check; then echo '狀態：執行中'; else echo '狀態：沒有在跑'; fi
tail -n 20 ~/logs/$name.log 2>/dev/null || echo '（沒有輸出檔）'"
    ;;
stop)
    wsl_run "if $running_check; then p=\$(cat ~/logs/$name.pid); pkill -TERM -P \$p; kill \$p; echo '已停止'; else echo '沒有在跑'; fi"
    ;;
*)
    echo "不認得的動作：$action" >&2
    exit 2
    ;;
esac
