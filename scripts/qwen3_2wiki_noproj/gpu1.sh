#!/usr/bin/env bash
# One 300-question test stream. No server, training, or other dataset queue.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -s)" == Linux && "$PWD" == /mnt/mydata/hjq/casual-gmemory ]] || {
    echo "Use the registered czhpc checkout"; exit 2
}
export TZ=Asia/Shanghai OPENAI_API_KEY=EMPTY OPENAI_API_BASE=offline
export PATH="/home/hjq/.conda/envs/gmemory/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ANONYMIZED_TELEMETRY=False TOKENIZERS_PARALLELISM=false
results="$PWD/causal_memory_control/results"
export PYTHONPATH="$results/latentmem_v1/resources/lib${PYTHONPATH:+:$PYTHONPATH}"
old="$results/macnet_qwen3_memu_v1"
out="$results/macnet_qwen3_memu_eval_noproj_v1/2wiki/g-memory"
session=q3-2wiki-noproj-gpu1
runner=(/home/hjq/.conda/envs/gmemory/bin/python -B -u scripts/qwen3_2wiki_noproj/worker.py)

check_gpu() {
    local free
    free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free >= 15500 )) || { echo "GPU 1 has only $free MiB free. Retry with at least 15500 MiB."; exit 1; }
}

case "${1:-status}" in
    status)
        date -Is
        nvidia-smi -i 1 --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
        tmux list-sessions -F '#S' 2>/dev/null | grep -E "^(q3-memu-gpu1-|$session)" || true
        if [[ -f "$old/g-memory.log" ]]; then
            echo "Original projected MemU"
            tr '\r' '\n' < "$old/g-memory.log" | grep -aF '2wiki/g-memory/memu' | tail -1 || true
            tail -c 500000 "$old/g-memory.log" | tr '\r' '\n' | grep -aE '进度|DONE|EXIT|Error:' | tail -1 || true
        fi
        if [[ -f "$old/2wiki/g-memory/summary.json" ]]; then
            echo "Original 2Wiki summary present"
        fi
        if [[ -f "$out/run.log" ]]; then
            echo "MemU without evaluation projection"
            tail -c 500000 "$out/run.log" | tr '\r' '\n' | grep -aE '进度|GPU 1|READY|DONE|EXIT|Error:|_pct|_pp' | tail -10 || true
            if [[ -f "$out/summary.json" ]]; then cat "$out/summary.json"; fi
        fi
        ;;
    plan|report)
        exec "${runner[@]}" "$1"
        ;;
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Already running in $session"; exit 0
        fi
        if [[ -f "$out/summary.json" ]]; then
            echo "Already complete"; cat "$out/summary.json"; exit 0
        fi
        [[ -f "$old/2wiki/g-memory/memu/batch-000300/commit.json" ]] || {
            echo "Wait for 300 committed projector-on rows"; exit 1
        }
        check_gpu
        mkdir -p "$out"
        tmux new-session -d -s "$session" -n eval -c "$PWD" bash "$PWD/scripts/qwen3_2wiki_noproj/gpu1.sh" run
        echo "tmux attach -t $session"
        echo "Log: $out/run.log"
        ;;
    run)
        mkdir -p "$out"
        exec > >(tee -a "$out/run.log") 2>&1
        trap 'echo "EXIT $? $(date -Is)"' EXIT
        uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
        [[ "$uuid" == GPU-* ]] || exit 1
        export CUDA_VISIBLE_DEVICES="$uuid"
        echo "GPU 1 $uuid $(date -Is)"
        check_gpu
        "${runner[@]}" run
        ;;
    *) echo "Usage: $0 status | plan | start | report"; exit 2 ;;
esac
