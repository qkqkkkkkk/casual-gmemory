#!/usr/bin/env bash
# Launch only on the registered server. Existing sessions and controls stay intact.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$PWD" == /mnt/mydata/hjq/casual-gmemory ]] || { echo "Use the registered czhpc checkout" >&2; exit 2; }
export PATH="/home/hjq/.conda/envs/gmemory/bin:$PATH"
export OLLAMA_MODELS=/mnt/mydata/hjq/ollama/models OPENAI_API_KEY=EMPTY TZ=Asia/Shanghai
out="$PWD/causal_memory_control/results/macnet_projected_memu_v1"
session=memu-macnet-projection
runner=(python -B -u -m causal_memory_control.experiments.run_macnet_projected_memu)
gpu_check() {
    local uuid listener
    uuid=$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)
    listener=$(ss -H -ltnp "sport = :11457")
    if [[ "$uuid" == GPU-* && "$listener" =~ pid=([0-9]+), ]]; then
        local pid=${BASH_REMATCH[1]}
        if grep -Fzxq "CUDA_VISIBLE_DEVICES=$uuid" "/proc/$pid/environ" &&
           grep -Fzxq 'OLLAMA_HOST=127.0.0.1:11457' "/proc/$pid/environ"; then
            export CUDA_VISIBLE_DEVICES="$uuid"
            return
        fi
    fi
    echo "Cannot confirm Ollama 11457 on GPU 7" >&2
    return 1
}
case "${1:-plan}" in
    plan|report)
        "${runner[@]}" --stage "${1:-plan}" "${@:2}"
        ;;
    tmux)
        gpu_check
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Inspect existing session with tmux attach -t $session"
            exit 0
        fi
        mkdir -p "$out"
        tmux new-session -d -s "$session" -n gpu7 -c "$PWD" bash "$PWD/scripts/run_macnet_projected_memu.sh" run
        echo "tmux attach -t $session"
        ;;
    run)
        mkdir -p "$out"
        exec 9>>"$out/queue.lock"
        flock -n 9 || { echo "Queue already running"; exit 1; }
        exec > >(tee -a "$out/run.log") 2>&1
        failed=0
        for name in pddl 2wiki alfworld fever hotpotqa; do
            gpu_check
            echo "START $name $(date -Is)"
            if ! "${runner[@]}" --stage evaluate --datasets "$name"; then
                echo "FAILED $name $(date -Is)"
                failed=1
            fi
        done
        echo "FINISHED status=$failed $(date -Is)"
        exit "$failed"
        ;;
    status)
        tmux list-panes -t "$session" -F '#S #{pane_current_command} #{pane_dead}' || true
        if [[ -f "$out/run.log" ]]; then
            grep -aE '^(START|DONE|FAILED|FINISHED)|Error:' "$out/run.log" | tail -22 || true
            tail -c 250000 "$out/run.log" | tr '\r' '\n' | grep -a '进度' | tail -2 || true
        fi
        if [[ -f "$out/comparison.csv" ]]; then cat "$out/comparison.csv"; fi
        ;;
    *) echo "Usage: $0 [plan|tmux|run|status|report]" >&2; exit 2 ;;
esac
