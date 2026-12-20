#!/usr/bin/env bash
# GPU 7 only. No external LLM or changes to other sessions.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -s)" == Linux && "$PWD" == /mnt/mydata/hjq/casual-gmemory ]] || { echo "Run from the registered czhpc checkout"; exit 2; }
export TZ=Asia/Shanghai OPENAI_API_KEY=EMPTY OPENAI_API_BASE=offline
export PATH="/home/hjq/.conda/envs/gmemory/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ANONYMIZED_TELEMETRY=False TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/causal_memory_control/results/latentmem_v1/resources/lib${PYTHONPATH:+:$PYTHONPATH}"
out="$PWD/causal_memory_control/results/macnet_qwen3_native_v1"
session=macnet-qwen3-native-gpu7
runner=(python -B -u scripts/qwen3_native_v1/run.py)
case "${1:-status}" in
    status)
        date -Is
        tmux list-panes -t "=$session" -F '#S #{pane_pid} #{pane_current_command}' 2>/dev/null || true
        nvidia-smi -i 7 --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
        if [[ -f "$out/run.log" ]]; then
            grep -aE '^(START|PASS|DONE|EXIT|Traceback|Failed groups|[A-Za-z]+Error:)' "$out/run.log" | tail -10 || true
            tail -c 500000 "$out/run.log" | tr '\r' '\n' | grep -a '进度' | tail -2 || true
        fi
        if [[ -f "$out/comparison.csv" ]]; then cat "$out/comparison.csv"; fi
        ;;
    plan|report)
        exec "${runner[@]}" --stage "$1" "${@:2}"
        ;;
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Already running in $session"
            exit 0
        fi
        mkdir -p "$out"
        tmux new-session -d -s "$session" -n native -c "$PWD" bash "$PWD/scripts/qwen3_native_v1/gpu7.sh" run
        echo "tmux attach -t $session"
        ;;
    run)
        mkdir -p "$out"
        exec 9>>"$out/queue.lock"
        flock -n 9 || { echo "Queue already running"; exit 1; }
        exec > >(tee -a "$out/run.log") 2>&1
        trap 'echo "EXIT $? $(date -Is)"' EXIT
        uuid=$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)
        [[ "$uuid" == GPU-* ]] || exit 1
        export CUDA_VISIBLE_DEVICES="$uuid"
        echo "GPU 7 $uuid $(date -Is)"
        free=$(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits)
        (( free > 18000 )) || { echo "Insufficient free GPU memory"; exit 1; }
        "${runner[@]}" --stage smoke --datasets fever
        "${runner[@]}" --stage evaluate
        ;;
    *) echo "Usage: $0 [plan|start|status|run|report]"; exit 2 ;;
esac
