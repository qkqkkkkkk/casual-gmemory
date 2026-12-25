#!/usr/bin/env bash
# Physical GPU 1 only. The original MetaGPT runner always receives a single arm.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -s)" == Linux && "$PWD" == /mnt/mydata/hjq/casual-gmemory ]] || {
    echo "Run in the czhpc checkout"; exit 2
}
export TZ=Asia/Shanghai OPENAI_API_KEY=EMPTY OPENAI_API_BASE=offline
export PATH="/home/hjq/.conda/envs/gmemory/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ANONYMIZED_TELEMETRY=False TOKENIZERS_PARALLELISM=false
results="$PWD/causal_memory_control/results"
export PYTHONPATH="$results/latentmem_v1/resources/lib${PYTHONPATH:+:$PYTHONPATH}"
old="$results/macnet_qwen3_memu_v1"
out="$results/macnet_qwen3_memu_noproj_v1"
dir="$PWD/scripts/qwen3_memu_noproj_v1"
runner=(/home/hjq/.conda/envs/gmemory/bin/python -B -u "$dir/worker.py")
lane=${2:-g-memory}
case "$lane" in
    g-memory|meta-oracle) ;;
    *) echo "Choose g-memory or meta-oracle"; exit 2 ;;
esac
session=q3-noproj-gpu1-$lane

check_lane() {
    if [[ "$lane" == meta-oracle ]]; then
        for name in q3-memu-gpu1-metagpt q3-memu-gpu1-oracle q3-memu-gpu1-serial; do
            if tmux has-session -t "=$name" 2>/dev/null; then
                echo "Old queue still active: $name"; exit 1
            fi
        done
        if pgrep -u "$USER" -af '[q]wen3_memu_v1/worker.py (run .*|.*/(metagpt|oracle)/.*/request.json)' ; then
            echo "Original MetaGPT or Oracle process still active"; exit 1
        fi
    fi
    local free
    free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free >= 15500 )) || { echo "Only $free MiB free on GPU 1"; exit 1; }
}

case "${1:-status}" in
    status)
        date -Is
        nvidia-smi -i 1 --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
        tmux list-sessions -F '#S' 2>/dev/null | grep '^q3-' || true
        for log in "$out"/*.log; do
            [[ -e "$log" ]] || continue
            echo "$log"
            tail -c 1000000 "$log" | tr '\r' '\n' | grep -aE '进度|^QUEUE|^DEPLOY|^DONE|^EXIT|Failed groups|Error:' | tail -4 || true
        done
        for summary in "$out"/*/*/summary.json "$old"/*/metagpt/summary.json; do
            [[ -f "$summary" ]] && cat "$summary"
        done
        exit 0
        ;;
    plan)
        "${runner[@]}" plan g-memory
        "${runner[@]}" plan metagpt
        "${runner[@]}" plan oracle
        ;;
    start)
        if tmux has-session -t "=$session" 2>/dev/null; then echo "Already running $session"; exit 0; fi
        check_lane
        mkdir -p "$out"
        tmux new-session -d -s "$session" -n eval -c "$PWD" bash "$dir/gpu1.sh" run "$lane"
        echo "tmux attach -t $session"
        ;;
    run)
        mkdir -p "$out"
        exec 9>>"$out/$lane.lock"
        flock -n 9 || exit 1
        exec > >(tee -a "$out/$lane.log") 2>&1
        trap 'echo "EXIT $? $(date -Is)"' EXIT
        uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
        [[ "$uuid" == GPU-* ]] || exit 1
        export CUDA_VISIBLE_DEVICES="$uuid"
        echo "GPU 1 $uuid $lane $(date -Is)"
        check_lane
        if [[ "$lane" == g-memory ]]; then
            "${runner[@]}" run g-memory
        else
            rc=0
            "${runner[@]}" run metagpt || rc=$?
            "${runner[@]}" run oracle || rc=$?
            exit "$rc"
        fi
        ;;
    *) echo "Usage: $0 status | plan | start [g-memory|meta-oracle]"; exit 2 ;;
esac
