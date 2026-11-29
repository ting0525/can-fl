#!/usr/bin/env bash
# Pass each requested job as a colon-separated mode and arguments.
set -euo pipefail
umask 077

root=${1:?usage: student_road_schedule.sh ROOT JOB...}
shift
(( $# > 0 ))
name=$(basename "$root")
[[ $name =~ ^[a-z0-9-]+$ ]]
mkdir -p "$HOME/jobs" "$HOME/logs"

run_one() (
    job=$1
    id=${job//:/-}
    id=${id//_/-}
    [[ $id =~ ^[a-zA-Z0-9-]+$ ]]
    mark="$HOME/jobs/$name-$id.gpu"
    log="$HOME/logs/$name-$id.log"
    status="$HOME/jobs/$name-$id.exit"
    [[ ! -e $mark && ! -e $status && ! -e $log ]]
    (
        set -o noclobber
        printf 'Waiting for an idle GPU for %s\n' "$job" > "$log"
    )
    exec >>"$log" 2>&1
    gpu=""
    cleanup() {
        rc=$?
        if [[ -n $gpu ]]; then rm -f "$mark"; fi
        printf '%s\n' "$rc" > "$status"
        printf 'Job %s exit %s\n' "$job" "$rc"
    }
    trap cleanup EXIT
    trap 'exit 143' TERM
    exec 9>"$HOME/jobs/.teacher-gpu-select.lock"
    while [[ -z $gpu ]]; do
        flock 9
        available=$(awk '/MemAvailable:/ { print int($2/1024/1024) }' /proc/meminfo)
        busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
        if (( available >= 6 )); then
            while IFS=', ' read -r idx uuid mem util; do
                [[ $idx =~ ^[0-9]+$ && $mem =~ ^[0-9]+$ && $util =~ ^[0-9]+$ ]] || continue
                (( mem < 1024 && util < 10 )) || continue
                if grep -Fxq "$uuid" <<< "$busy"; then continue; fi
                reserved=0
                for file in "$HOME"/jobs/*.gpu; do
                    if [[ -f $file && $(<"$file") == "$idx" ]]; then reserved=1; break; fi
                done
                (( reserved == 0 )) || continue
                gpu=$idx
                printf '%s\n' "$gpu" > "$mark"
                break
            done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
        fi
        flock -u 9
        if [[ -z $gpu ]]; then sleep 20; fi
    done
    exec 9>&-
    printf '[%s] %s GPU %s, memory available %s GiB\n' "$(date -Is)" "$job" "$gpu" "$available"
    IFS=: read -r -a parameters <<< "$job"
    CUDA_VISIBLE_DEVICES=$gpu nice -n 10 /usr/bin/time -v bash scripts/student_road_host2.sh \
        "${parameters[0]}" "$root" "${parameters[@]:1}"
)

run_lane() {
    local lane=$1
    shift
    local jobs=("$@")
    local index
    for ((index=lane; index<${#jobs[@]}; index+=3)); do
        run_one "${jobs[$index]}"
    done
}

# At most three workers can wait for and claim GPUs at any one time.
lanes=()
for lane in 0 1 2; do
    run_lane "$lane" "$@" &
    lanes+=("$!")
done
exit_code=0
for pid in "${lanes[@]}"; do
    wait "$pid" || exit_code=1
done
exit "$exit_code"
