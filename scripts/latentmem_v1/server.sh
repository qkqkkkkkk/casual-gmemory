#!/usr/bin/env bash
# czhpc only. Wait for complete weights and one idle physical GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -s)" == Linux && "$PWD" == /mnt/mydata/hjq/casual-gmemory ]] || exit 2
export PATH="/home/hjq/.conda/envs/gmemory/bin:$PATH"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
root="$PWD/causal_memory_control/results/latentmem_v1"
script="$PWD/scripts/latentmem_v1/server.sh"
session=table4-latentmem
runner=(python -B -u scripts/latentmem_v1/run.py)
mode=${1:-status}
case "$mode" in
    status)
        tmux list-panes -t "=$session" -F '#S #{pane_current_command}' 2>/dev/null || true
        tail -n 5 "$root/resources/public-models.log" 2>/dev/null || true
        du -sh "$root"/resources/{composer,preload/qwen,qwen} 2>/dev/null || true
        tail -n 12 "$root/run.log" 2>/dev/null || true
        if [[ -f "$root/evaluation/table4.csv" ]]; then cat "$root/evaluation/table4.csv"; fi
        exit 0 ;;
    plan|report) export CUDA_VISIBLE_DEVICES=""
        exec "${runner[@]}" --stage "$mode" ;;
    test) export CUDA_VISIBLE_DEVICES=""
        exec python -B -u scripts/latentmem_v1/test_cpu.py -v ;;
    start)
        mkdir -p "$root"
        if tmux has-session -t "=$session" 2>/dev/null; then
            echo "Already running $session"
            exit 0
        fi
        tmux new-session -d -s "$session" -n evaluation -c "$PWD" bash "$script" run "${2:-auto}"
        echo "Queued in $session. Log $root/run.log"
        exit 0 ;;
    run) ;;
    *) echo "Usage: bash $script [plan|test|start [GPU index]|status|report|run [GPU index]]"; exit 2 ;;
esac
mkdir -p "$root"
exec 9>>"$root/queue.lock"
flock -n 9 || exit 1
exec >>"$root/run.log" 2>&1
trap 'echo "EXIT $? $(date -Is)"' EXIT
echo "START $(date -Is)"
export CUDA_VISIBLE_DEVICES=""
target=${2:-auto}
[[ "$target" == auto || "$target" =~ ^[0-7]$ ]] || exit 2
echo "Checking registered inputs"
"${runner[@]}" --stage plan
echo "Waiting for verified weights $(date -Is)"
for ((i=0; i<1440; i++)); do
    res="$root/resources"
    if [[ -d "$res/preload/qwen" && ! -e "$res/qwen" ]] &&
       grep -qx 'qwen complete' "$res/qwen-download.log"; then
        mv -Tn "$res/preload/qwen" "$res/qwen"
    fi
    if grep -qx 'Models complete' "$res/public-models.log"; then break; fi
    if grep -q '^Traceback' "$res/public-models.log"; then
        echo "Resuming incomplete files $(date -Is)"
        python -B -u scripts/latentmem_v1/fetch.py --domain hf-mirror.com >>"$res/public-models.log" 2>&1
        break
    fi
    sleep 60
done
grep -qx 'Models complete' "$root/resources/public-models.log" || exit 1
idle() {
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F ', ' -v target="$target" '($1==target || target=="auto") && $3 ~ /^[0-9]+$/ && $3<256 && $4=="0" {print $2}'
}
echo "Waiting for one idle GPU ($target) $(date -Is)"
for ((i=0; i<1440; i++)); do
    candidate=$(idle | sed -n '1p')
    if [[ "$candidate" == GPU-* ]]; then
        sleep 60
        if idle | grep -Fxq "$candidate"; then
            export CUDA_VISIBLE_DEVICES="$candidate"
            break
        fi
    else
        sleep 60
    fi
done
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || { echo "No idle card in 24h"; exit 1; }
echo "GPU $CUDA_VISIBLE_DEVICES. Checking FEVER on one fit example per host $(date -Is)"
"${runner[@]}" --stage smoke --datasets fever
echo "Formal evaluation $(date -Is)"
"${runner[@]}" --stage evaluate --datasets fever pddl 2wiki hotpotqa alfworld
echo "DONE $root/evaluation/table4.csv"
