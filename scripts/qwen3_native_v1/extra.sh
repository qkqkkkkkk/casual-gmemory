#!/usr/bin/env bash
# Use 2a, 2b and 7b alongside the existing serial GPU 7 queue.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$PWD" == /mnt/mydata/hjq/casual-gmemory && "$(uname -s)" == Linux ]] || exit 2
export TZ=Asia/Shanghai OPENAI_API_KEY=EMPTY OPENAI_API_BASE=offline
export PATH="/home/hjq/.conda/envs/gmemory/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ANONYMIZED_TELEMETRY=False TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/causal_memory_control/results/latentmem_v1/resources/lib${PYTHONPATH:+:$PYTHONPATH}"
out="$PWD/causal_memory_control/results/macnet_qwen3_native_v1"
if [[ "${1:-status}" == status ]]; then
    date -Is
    nvidia-smi -i 2,7 --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
    for log in "$out"/run.log "$out"/lane-*.log; do
        [[ -e "$log" ]] || continue
        echo "$log"
        tail -c 2000000 "$log" | tr '\r' '\n' | grep -aE '^(TRY|START|PASS|DONE|EXIT|Failed groups|\[进度\]|[A-Za-z]+Error:)' | tail -3 || true
    done
    find "$out/formal" -mindepth 3 -name summary.json ! -path '*/pddl/*' | wc -l
    exit 0
fi
lane=${2:?Supply a lane, 2a, 2b, 7b or 7a}
[[ "$lane" =~ ^[27][ab]$ ]] || exit 2
gpu="${lane:0:1}"
session="macnet-qwen3-extra-$lane"
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || exit 1
case "$1" in
    plan) exec python -B -u scripts/qwen3_native_v1/extra.py "$lane" --plan ;;
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then echo "active $session"; exit 0; fi
        if [[ "$lane" == 7a ]] && tmux has-session -t '=macnet-qwen3-native-gpu7' 2>/dev/null; then
            echo "7a occupied by the original queue"; exit 1
        fi
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        (( free >= 14500 )) || { echo "GPU $gpu has only $free MiB free"; exit 1; }
        tmux new-session -d -s "$session" -n native -c "$PWD" bash "$PWD/scripts/qwen3_native_v1/extra.sh" run "$lane"
        echo "tmux attach -t $session"
        ;;
    run)
        exec > >(tee -a "$out/lane-$lane.log") 2>&1
        trap 'echo "EXIT $? $(date -Is)"' EXIT
        echo "GPU $gpu $CUDA_VISIBLE_DEVICES $(date -Is)"
        python -B -u scripts/qwen3_native_v1/extra.py "$lane"
        ;;
    *) echo "Usage: $0 status | plan LANE | start LANE"; exit 2 ;;
esac
