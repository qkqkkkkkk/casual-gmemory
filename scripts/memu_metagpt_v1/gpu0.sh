#!/usr/bin/env bash
# Use the GPU with physical index 0 on the registered Linux server.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ "$(uname -s)" != Linux || "$PWD" != /mnt/mydata/hjq/casual-gmemory ]]; then
    echo "请在原 Linux 服务器的 /mnt/mydata/hjq/casual-gmemory 下执行。" >&2
    exit 2
fi

session=memu-meta-gpu0
out="$PWD/causal_memory_control/results/memu_metagpt_gpu0_v1"
script="$PWD/scripts/memu_metagpt_v1/gpu0.sh"
mode=${1:-start}
case "$mode" in
    status)
        nvidia-smi -i 0
        tmux list-panes -t "=$session" -F '#S #{pane_current_command}' 2>/dev/null || true
        if [[ -s "$out/run.log" ]]; then tail -c 5000 "$out/run.log" | tr '\r' '\n' | tail -20; fi
        if [[ -f "$out/table4.csv" ]]; then cat "$out/table4.csv"; fi
        exit 0 ;;
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "已有会话。运行 tmux attach -t $session 查看进度。"
            exit 0
        fi
        mkdir -p "$out"
        tmux new-session -d -s "$session" -n experiment -c "$PWD" bash "$script" run
        echo "已提交到 tmux。查看日志请运行 tail -f $out/run.log"
        exit 0 ;;
    run|plan|report) ;;
    *) echo "Usage: bash scripts/memu_metagpt_v1/gpu0.sh [start|status|plan|report|run]" >&2; exit 2 ;;
esac

export PATH="/home/hjq/.conda/envs/gmemory/bin:$PATH"
export OPENAI_API_KEY=EMPTY
export OLLAMA_MODELS=/mnt/mydata/hjq/ollama/models
export PYTHONUNBUFFERED=1
runner=(python -B -u scripts/memu_metagpt_v1/run.py --train-device cuda:0 --output-dir "$out")
if [[ "$mode" != run ]]; then
    exec "${runner[@]}" --stage "$mode"
fi

mkdir -p "$out"
exec 9>>"$out/queue.lock"
flock -n 9 || { echo "已有同一实验在运行。"; exit 1; }
exec > >(tee -a "$out/run.log") 2>&1
service_pid=
finish_job() {
    local rc=$?
    if [[ -n "$service_pid" ]] && kill -0 "$service_pid" 2>/dev/null; then
        kill -TERM "$service_pid" 2>/dev/null || true
        wait "$service_pid" 2>/dev/null || true
    fi
    echo "FINISHED status=$rc $(date -Is)"
}
trap finish_job EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
echo "START $(date -Is)"
gpu_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
[[ "$gpu_uuid" =~ ^GPU-[0-9a-fA-F-]+$ ]] || { echo "无法找到 GPU 0"; exit 1; }
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
echo "Physical GPU 0 = $CUDA_VISIBLE_DEVICES"
nvidia-smi -i 0 --query-gpu=name,memory.free,utilization.gpu --format=csv
python -B -c 'import torch, sys
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    sys.exit("PyTorch requires one visible CUDA device")
print("cuda:0", torch.cuda.get_device_name(0))'
"${runner[@]}" --stage plan

# Use a private loopback listener. Never reuse or terminate another job's service.
port=$(python -B -c 'import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])')
export OLLAMA_HOST="127.0.0.1:$port"
export GATE_ENDPOINT="http://$OLLAMA_HOST/v1"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
echo "Ollama on GPU 0: $GATE_ENDPOINT"
log="$out/ollama.log"
env -u LD_LIBRARY_PATH -u LD_PRELOAD OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 \
    /usr/local/bin/ollama serve >>"$log" 2>&1 9>&- &
service_pid=$!
ready=0
for ((i=0; i<60; i++)); do
    kill -0 "$service_pid" 2>/dev/null || break
    listener=$(ss -H -ltnp "sport = :$port")
    if [[ "$listener" == *"pid=$service_pid,"* ]] &&
       grep -Fzxq "CUDA_VISIBLE_DEVICES=$gpu_uuid" "/proc/$service_pid/environ" &&
       curl --noproxy '*' -fsS --max-time 3 "http://$OLLAMA_HOST/api/ps" >/dev/null; then
        ready=1
        break
    fi
    sleep 1
done
if [[ "$ready" != 1 ]]; then
    echo "无法确认 GPU 0 服务。请检查 $log"
    tail -20 "$log"
    exit 1
fi
echo "SMOKE FEVER $(date -Is)"
"${runner[@]}" --stage smoke --datasets fever
kill -0 "$service_pid"
echo "FORMAL MacNet + AutoGen, five datasets $(date -Is)"
"${runner[@]}" --stage all
echo "DONE $out/table4.csv"
