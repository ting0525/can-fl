#!/usr/bin/env bash
# 5.2-1：在一台機器上用 kind 開叢集，五台車各一個 Pod，跟單機模擬比。一次一步，照這個順序：
#
#     bash deploy/k8s.sh <工作資料夾> image          做映像（網路要通）
#     bash deploy/k8s.sh <工作資料夾> fleet          匯出車隊的檔
#     bash deploy/k8s.sh <工作資料夾> cluster        開叢集，把映像放進去
#     bash deploy/k8s.sh <工作資料夾> platform short 縮短版：平台
#     bash deploy/k8s.sh <工作資料夾> simulate short 縮短版：同一個映像裡的模擬
#     bash deploy/k8s.sh <工作資料夾> compare short  縮短版：逐位元比。過了才往下
#     bash deploy/k8s.sh <工作資料夾> platform full  60 輪的平台
#     bash deploy/k8s.sh <工作資料夾> simulate full  60 輪的模擬（一條執行緒，很久，放背景）
#     bash deploy/k8s.sh <工作資料夾> compare full   60 輪逐位元比
#     bash deploy/k8s.sh <工作資料夾> report         時間、CPU、記憶體、流量
#     bash deploy/k8s.sh <工作資料夾> score          第 60 輪的模型打分，跟 2.3-25 比（要顯示卡）
#     bash deploy/k8s.sh <工作資料夾> remove         刪掉叢集（工作資料夾和映像留著）
#
# 每一步都可以重跑：上一次的結果會改名留著，不會被蓋掉。在匯出的提交裡跑（裡面有 .commit）。
# 要有 docker、kubectl、kind v0.33.0（KIND=<路徑>）、專案的 python（PYTHON=<路徑>）。
# 只動三樣東西：映像 can-fl:<提交>、叢集 can-fl、工作資料夾。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p "$1" # Docker 自己建的話，擁有者會是 root
work=$(realpath "$1") step=$2 run=${3:-}
commit=$(cat .commit)
[[ $commit =~ ^[0-9a-f]{40}$ ]] || { echo ".commit 不是提交編號" >&2 && exit 1; }
image=can-fl:${commit:0:12}
node=kindest/node:v1.34.11@sha256:44e222ee2132dab25ff87301682f89eb82c7880ea3a1bf543bfe9708fd08d67d
kind=${KIND:-kind} python=${PYTHON:-python3}
export KUBECONFIG=$work/kubeconfig PYTHONPATH=src:scripts # 不動 ~/.kube
data=$(realpath "$HOME/data/can-fl")
runs=/tmp/data/can-fl/student-road/runs # 映像裡的家目錄是 /tmp
sources=(--cars scripts/student_fm_cars.json
    --shared "$runs/road-student-followup-20261129/exp3/shared"
    --calibration "$runs/road-student-d25-20261129/shared/calibration.npz"
    --pack "$runs/student-fm-guided-20261129/K/all")

inside() { # 在映像裡跑：ROAD 的資料唯讀，只能寫工作資料夾，沒有網路
    docker run --rm --network none --user "$(id -u):$(id -g)" --cpus 1 --memory 4g \
        -v "$data:/tmp/data/can-fl:ro" -v "$work:/work" "$image" "$@"
}
aside() { # 上一次的結果改名留著
    if [ -e "$work/$1" ]; then mv "$work/$1" "$work/$1.$(date +%m%d-%H%M%S)"; fi
}
setting() { # 從設定檔讀一個值，模擬和平台才不會用到不同的數字
    sed -n "s/^$1: //p" "deploy/$run.yaml"
}
[[ $step != @(platform|simulate|compare) || -f deploy/$run.yaml ]] ||
    { echo "要寫 short 或 full" >&2 && exit 2; }

case $step in
image) docker build -f deploy/Dockerfile -t "$image" . ;;
fleet)
    aside fleet
    inside python -m canfl.fleet.export "${sources[@]}" --seeds 0 --out /work/fleet
    ;;
cluster)
    cat >"$work/kind.yaml" <<END
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraMounts: [{hostPath: "$work", containerPath: /work}]
END
    "$kind" get clusters | grep -qx can-fl ||
        "$kind" create cluster --name can-fl --image "$node" --config "$work/kind.yaml"
    "$kind" load docker-image "$image" --name can-fl
    ;;
platform)
    aside "$run"
    cp "deploy/$run.yaml" "$work/$run.yaml"
    inside python -m canfl.fleet.k8s --config "/work/$run.yaml" --image "$image" \
        --fleet /work/fleet --out "/work/$run"
    "$python" scripts/k8s_run.py --out "$work/$run" --hours "${HOURS:-8}"
    ;;
simulate)
    aside "sim-$run"
    inside python -m canfl.student.fm_fed --group D --seed "$(setting seed)" --device cpu --smoke \
        --short "$(setting rounds)" "$(setting scores_from)" "$(setting share)" \
        "${sources[@]}" --out "/work/sim-$run"
    ;;
compare)
    aside "compare-$run"
    inside python scripts/platform_check.py compare --sim "/work/sim-$run" \
        --platform "/work/$run/runs/server" --rounds "$(setting rounds)" --out "/work/compare-$run"
    ;;
report)
    aside report
    inside sh -c 'python scripts/platform_report.py --server /work/full/runs/server \
        --cars /work/full/logs/*/*.jsonl --out /work/report'
    ;;
score)
    aside score
    HF_HUB_OFFLINE=1 "$python" scripts/student_federated.py one --platform "$work/full/runs/server" \
        --scores "$data/student-road/runs/student-federated-20270101/mock" --out "$work/score"
    ;;
remove) "$kind" delete cluster --name can-fl ;;
*) echo "沒有這一步：$step" >&2 && exit 2 ;;
esac
