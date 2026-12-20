#!/usr/bin/env bash
# One private, single-request Ollama replica per physical GPU. Never split a stream.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -s)" == Linux && "$PWD" == /mnt/mydata/hjq/casual-gmemory ]] || exit 2
export PATH="/home/hjq/.conda/envs/gmemory/bin:$PATH"
export TZ=Asia/Shanghai OPENAI_API_KEY=EMPTY HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OLLAMA_MODELS=/mnt/mydata/hjq/ollama/models
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
out="$PWD/causal_memory_control/results/native_gmemory_q25_rerun_v1"
launcher="$PWD/scripts/native_gmemory_q25/server.sh"
runner=(python -B -u scripts/native_gmemory_q25/run.py)
gpus=(7 0 1 6 5)
case "${1:-status}" in
    plan|verify|report)
        if [[ $1 == report ]]; then
            exec 8>>"$out/report.lock"
            flock 8
        fi
        exec env CUDA_VISIBLE_DEVICES='' "${runner[@]}" "$@" ;;
    status)
        date -Is
        for gpu in "${gpus[@]}"; do
            log="$out/gpu$gpu.log"
            if [[ -f "$log" ]]; then
                echo "GPU $gpu"
                grep -aE '^(BEGIN |FINISH |EXIT |RETRY |SKIP |FAILED )' "$log" | tail -1 || true
                tail -c 200000 "$log" | tr '\r' '\n' | grep -a '^\[进度\]' | tail -1 || true
            fi
        done
        exec env CUDA_VISIBLE_DEVICES='' "${runner[@]}" status ;;
    start)
        env CUDA_VISIBLE_DEVICES='' "${runner[@]}" plan
        mkdir -p "$out"
        for gpu in "${gpus[@]}"; do
            session="native-q25-gpu$gpu"
            if ! tmux has-session -t "=$session" 2>/dev/null; then
                tmux new-session -d -s "$session" -c "$PWD" bash "$launcher" worker "$gpu"
                echo "Started $session"
            fi
        done
        exit 0 ;;
    worker)
        gpu=${2:?missing physical GPU}
        [[ "$gpu" =~ ^[01567]$ ]] || exit 2 ;;
    *) echo "Usage: bash $0 plan|start|status|report|verify"; exit 2 ;;
esac

exec 9>>"$out/gpu$gpu.lock"
flock -n 9 || exit 0
exec > >(tee -a "$out/gpu$gpu.log") 2>&1
pid=
cleanup() {
    local rc=$?
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill -TERM "$pid" 2>/dev/null || true
        wait "$pid" || true
    fi
    echo "EXIT $rc $(date -Is)"
}
trap cleanup EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT

uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" =~ ^GPU-[0-9a-fA-F-]+$ ]]
export CUDA_VISIBLE_DEVICES="$uuid"
free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 14000 )); then echo "SKIP GPU $gpu free=$free MiB"; exit 0; fi
port=$(python -B -c 'import socket
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])')
export OLLAMA_HOST="127.0.0.1:$port"
echo "GPU $gpu $uuid $OLLAMA_HOST $(date -Is) commit $(git rev-parse HEAD)"
env -u LD_LIBRARY_PATH -u LD_PRELOAD OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 \
    OLLAMA_CONTEXT_LENGTH=4096 /usr/local/bin/ollama serve >>"$out/ollama$gpu.log" 2>&1 9>&- &
pid=$!
check_listener() {
    kill -0 "$pid" 2>/dev/null &&
    [[ "$(ss -H -ltnp "sport = :$port")" == *"pid=$pid,"* ]] &&
    grep -Fzxq "CUDA_VISIBLE_DEVICES=$uuid" "/proc/$pid/environ" &&
    curl --noproxy '*' -fsS --max-time 3 "http://$OLLAMA_HOST/api/ps" >/dev/null
}
for attempt in {1..45}; do
    if check_listener; then break; fi
    sleep 1
done
check_listener || { echo "FAILED private listener"; exit 1; }
# Start costly streams first. Any available worker can subsequently claim an unstarted stream.
case "$gpu" in
    7) first=macnet/hotpotqa ;;
    0) first=autogen/hotpotqa ;;
    1) first=macnet/fever ;;
    6) first=autogen/fever ;;
    5) first=macnet/alfworld ;;
esac
jobs=(macnet/hotpotqa autogen/hotpotqa macnet/fever autogen/fever
      macnet/alfworld macnet/2wiki autogen/2wiki autogen/alfworld)
failed=0
for job in "$first" "${jobs[@]}"; do
    target="$out/$job"
    mkdir -p "$target"
    exec 7>>"$target/claim.lock"
    flock -n 7 || continue
    [[ ! -f "$target/summary.json" ]] || continue
    check_listener || exit 1
    echo "BEGIN $job $(date -Is)"
    for attempt in 1 2; do
        if "${runner[@]}" evaluate --host "${job%/*}" --dataset "${job#*/}"; then
            echo "FINISH $job $(date -Is)"
            bash "$launcher" report
            break
        fi
        if (( attempt == 1 )); then
            echo "RETRY $job $(date -Is)"
            sleep 10
            check_listener || exit 1
        else
            echo "FAILED $job $(date -Is)"
            failed=1
        fi
    done
done
exit "$failed"
