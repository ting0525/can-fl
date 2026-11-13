#!/usr/bin/env bash
# 從筆電在主機二（fl-fleet，3 × RTX 4060 Ti 16 GB）跑長時間的工作（D39）。
#
# 主機二是共用的機器：只挑「沒有任何程式在用」的 GPU，一個工作一張卡，CPU 用 nice 讓別人優先。
# 別人的程式、目錄、容器一律不碰。主機二是原生 Linux，SSH 登出後工作照樣跑（不像主機一的 WSL）。
#
# 用法：
#   scripts/host2_job.sh gpus                           每張 GPU 的顯存、使用率、誰在用
#   scripts/host2_job.sh start  <名稱> '<指令>' [GPU]   挑一張閒置的 GPU（或指定），在 ~/can-fl 執行，
#                                                      輸出寫到 ~/logs/<名稱>.log；沒有閒置的卡就不跑
#   scripts/host2_job.sh status <名稱>                  是否還在跑、用哪張卡，以及最後 20 行輸出
#   scripts/host2_job.sh stop   <名稱>
set -euo pipefail

HOST=${HOST2:-fl-fleet}
IDLE_MIB=1024 # 顯存用量低於這個、使用率低於 10%、而且沒有任何運算程式，才算閒置

b64() { printf '%s' "$1" | base64 -w0; }
remote() { ssh -o BatchMode=yes -n "$HOST" "echo $(b64 "$1") | base64 -d | bash"; }

# 主機二上：列出我們自己還在跑的工作占的卡（工作結束就清掉紀錄）
claimed='claimed=""
for f in ~/jobs/*.gpu; do
    [ -e "$f" ] || continue
    n=$(basename "$f" .gpu)
    if [ -f ~/logs/$n.pid ] && kill -0 "$(cat ~/logs/$n.pid)" 2>/dev/null; then
        claimed="$claimed $(cat "$f")"
    else
        rm -f "$f"
    fi
done'

action=${1:-}
case $action in
gpus)
    remote "$claimed
echo \"我們的工作占用：\${claimed:- 無}\"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo '--- 運算程式（使用者、執行時間、指令）'
for p in \$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    ps -o user=,etime=,cmd= -p \$p | cut -c1-120
done"
    exit 0
    ;;
start | status | stop) ;;
*)
    sed -n '6,13p' "$0"
    exit 2
    ;;
esac

name=${2:-}
[[ $name =~ ^[a-z0-9-]+$ ]] || { echo "名稱只能用小寫英數字和 -" >&2; exit 2; }
running_check="[ -f ~/logs/$name.pid ] && kill -0 \$(cat ~/logs/$name.pid) 2>/dev/null"

case $action in
start)
    job=${3:?缺少要執行的指令}
    want=${4:-}
    job_file="echo \$\$ > ~/logs/$name.pid
echo \"[\$(date '+%F %T')] start: $name on \$(hostname) GPU \$CUDA_VISIBLE_DEVICES\"
cd ~/can-fl
export PATH=\$HOME/.local/bin:\$PATH
$job
rc=\$?
echo \"[\$(date '+%F %T')] exit=\$rc\"
rm -f ~/logs/$name.pid ~/jobs/$name.gpu"
    remote "set -eu
mkdir -p ~/jobs ~/logs
chmod 700 ~/jobs ~/logs
if $running_check; then echo '$name 已經在跑了' >&2; exit 1; fi
$claimed
busy=\$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
pick=''
while IFS=', ' read -r idx uuid mem util; do
    case \" \$claimed \" in *\" \$idx \"*) continue ;; esac
    if echo \"\$busy\" | grep -q \"\$uuid\"; then continue; fi
    [ \"\$mem\" -lt $IDLE_MIB ] && [ \"\$util\" -lt 10 ] || continue
    if [ -z '$want' ] || [ \"\$idx\" = '$want' ]; then pick=\$idx; break; fi
done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
if [ -z \"\$pick\" ]; then echo '沒有閒置的 GPU${want:+（指定 GPU $want）}，沒有啟動' >&2; exit 1; fi
echo \$pick > ~/jobs/$name.gpu
echo $(b64 "$job_file") | base64 -d > ~/jobs/$name.sh
( CUDA_VISIBLE_DEVICES=\$pick setsid nice -n 10 bash ~/jobs/$name.sh > ~/logs/$name.log 2>&1 < /dev/null & )
echo \"已啟動 $name（GPU \$pick），輸出在 ~/logs/$name.log\""
    ;;
status)
    remote "if $running_check; then echo \"狀態：執行中（GPU \$(cat ~/jobs/$name.gpu 2>/dev/null)）\"; else echo '狀態：沒有在跑'; fi
tail -n 20 ~/logs/$name.log 2>/dev/null || echo '（沒有輸出檔）'"
    ;;
stop)
    remote "if $running_check; then p=\$(cat ~/logs/$name.pid); kill -TERM -- -\$p; rm -f ~/logs/$name.pid ~/jobs/$name.gpu; echo '已停止'; else echo '沒有在跑'; fi"
    ;;
esac
