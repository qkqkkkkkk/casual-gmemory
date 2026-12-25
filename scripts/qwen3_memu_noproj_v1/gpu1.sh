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
        if pgrep -u "$(id -u)" -af '[q]wen3_memu_v1/worker.py (run .*|.*/(metagpt|oracle)/.*/request.json)' ; then
            echo "Original MetaGPT or Oracle process still active"; exit 1
        fi
    fi
    local free
    free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free >= 15500 )) || { echo "Only $free MiB free on GPU 1"; exit 1; }
}


switch_queues() {
    # Verify all registrations before interrupting the former mixed launcher.
    mkdir -p "$out"
    exec 8>>"$out/switch.lock"
    flock -n 8 || { echo "A queue switch is already in progress"; exit 1; }
    local legacy=q3-memu-gpu1-metagpt pane child count=0 pid= name
    for name in q3-memu-gpu1-g-memory q3-memu-gpu1-oracle q3-memu-gpu1-serial; do
        if tmux has-session -t "=$name" 2>/dev/null; then
            echo "Unexpected concurrent queue $name. No switch performed."; exit 1
        fi
    done
    bash "$dir/gpu1.sh" plan
    if tmux has-session -t "=$legacy" 2>/dev/null; then
        # The original launcher is a direct child of this one tmux pane.
        pane=$(tmux list-panes -a -F '#{session_name} #{pane_pid}' | awk -v s="$legacy" '$1==s {print $2}')
        [[ "$pane" =~ ^[0-9]+$ ]] || { echo "Cannot identify the original pane"; exit 1; }
        while read -r child; do
            [[ "$child" =~ ^[0-9]+$ ]] || continue
            [[ "$(readlink "/proc/$child/cwd")" == "$PWD" ]] || continue
            local -a args
            mapfile -d '' -t args < "/proc/$child/cmdline"
            [[ "${#args[@]}" == 7 && "${args[0]##*/}" == python* ]] || continue
            [[ "${args[1]}" == -B && "${args[2]}" == -u ]] || continue
            [[ "${args[3]}" == scripts/qwen3_memu_v1/worker.py ]] || continue
            [[ "${args[4]}" == run && "${args[5]}" == metagpt && "${args[6]}" == oracle ]] || continue
            pid=$child
            count=$((count+1))
        done < <(pgrep -u "$(id -u)" -P "$pane" || true)
        (( count == 1 )) || { echo "Unrecognized old queue. No switch performed."; exit 1; }
        if ! tmux has-session -t '=q3-noproj-gpu1-g-memory' 2>/dev/null; then
            check_lane
        fi
        echo "Stopping only $legacy launcher $pid. Uncommitted tasks will replay."
        kill -TERM "$pid"
        for _ in {1..45}; do
            if ! tmux has-session -t "=$legacy" 2>/dev/null && ! kill -0 "$pid" 2>/dev/null; then break; fi
            sleep 1
        done
    fi
    if ! tmux has-session -t '=q3-noproj-gpu1-meta-oracle' 2>/dev/null &&
       ! tmux has-session -t '=q3-noproj-gpu1-g-memory' 2>/dev/null; then
        # Both runners load models after registration. Check capacity for both before launching.
        local free
        for _ in {1..20}; do
            free=$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)
            if (( free >= 29000 )); then break; fi
            sleep 1
        done
        if (( free < 29000 )); then
            echo "Only $free MiB available, resuming one lane. Retry switch when GPU 1 has capacity."
            bash "$dir/gpu1.sh" start meta-oracle 8>&-
            exit 1
        fi
    fi
    bash "$dir/gpu1.sh" start meta-oracle 8>&-
    bash "$dir/gpu1.sh" start g-memory 8>&-
    sleep 3
    bash "$dir/gpu1.sh" status
    for name in q3-noproj-gpu1-meta-oracle q3-noproj-gpu1-g-memory; do
        tmux has-session -t "=$name" || { echo "Check the log for $name"; exit 1; }
    done
}

case "${1:-status}" in
    switch) switch_queues ;;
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
    *) echo "Usage: $0 status | plan | switch | start [g-memory|meta-oracle]"; exit 2 ;;
esac
