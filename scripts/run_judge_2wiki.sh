#!/usr/bin/env bash
# Run on czhpc in the registered checkout. No signals are sent to old jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$PWD" != /mnt/mydata/hjq/casual-gmemory ]]; then
    echo "Run on czhpc in /mnt/mydata/hjq/casual-gmemory" >&2
    exit 2
fi

results="$PWD/causal_memory_control/results"
jobs="$results/judge_2wiki_jobs"
python_bin=/home/hjq/.conda/envs/gmemory/bin/python
wiki=("$python_bin" -u -m causal_memory_control.experiments.run_2wiki_autogen_calibrated)
judge=("$python_bin" -u -m causal_memory_control.experiments.run_exposure_policies
       --policies llm_judge_gate --datasets fever,hotpotqa --endpoint http://127.0.0.1:11466/v1
       --output-dir "$results/judge_dual_v2")
export OLLAMA_MODELS=/mnt/mydata/hjq/ollama/models
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

select_service() {
    local gpu=$1 port=$2 pid
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
    for pid in $(pgrep -u "$(id -u)" -x ollama); do
        if grep -Fzxq "OLLAMA_HOST=127.0.0.1:$port" "/proc/$pid/environ" &&
           grep -Fzxq "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "/proc/$pid/environ"; then
            curl -fsS --max-time 10 "http://127.0.0.1:$port/api/ps" >/dev/null
            echo "GPU $gpu ($CUDA_VISIBLE_DEVICES) / Ollama $port"
            return
        fi
    done
    echo "Cannot confirm Ollama $port on GPU $gpu" >&2
    exit 1
}

judge_stage() {
    "${judge[@]}" --mas-type macnet --stage "$1"
    "${judge[@]}" --mas-type autogen --stage "$1" \
        --autogen-retrained-output "$results/autogen_retraining_v1"
}

launch_job() {
    local job=$1
    mkdir -p "$jobs"
    (
        if ! flock -n 9; then
            echo "$job already running"
            exit 0
        fi
        nohup bash "$PWD/scripts/run_judge_2wiki.sh" "$job" </dev/null >>"$jobs/$job.log" 2>&1 &
        echo "$!" >"$jobs/$job.pid"
        echo "Launched $job (PID $!)   $jobs/$job.log"
    ) 9>>"$jobs/$job.lock"
}

case "${1:-plan}" in
    plan|start)
        nvidia-smi -i 5,7 --query-gpu=index,memory.free,utilization.gpu --format=csv
        select_service 5 11466
        judge_stage plan
        select_service 7 11457
        "${wiki[@]}" --plan
        if [[ "${1:-plan}" == start ]]; then
            launch_job judge
            launch_job wiki
        fi
        ;;
    judge)
        echo "Starting judge $(date -Is)"
        select_service 5 11466
        judge_stage evaluate
        echo "DONE judge"
        ;;
    wiki)
        echo "Starting wiki $(date -Is)"
        select_service 7 11457
        "${wiki[@]}"
        echo "DONE wiki"
        ;;
    status)
        for job in judge wiki; do
            echo "=== $job ==="
            if [[ -s "$jobs/$job.pid" ]]; then
                ps -p "$(cat "$jobs/$job.pid")" -o pid,stat,etime,args || true
                tail -c 40000 "$jobs/$job.log" | tr '\r' '\n' | \
                    grep -E '进度|Continuing|Training|Evaluating|calibration|DONE|Error|Exception' | tail -3 || true
                tail -c 800 "$jobs/$job.log" | tr '\r' '\n' | tail -2
            else
                echo "No launch recorded"
            fi
        done
        ;;
    *) echo "Usage: bash scripts/run_judge_2wiki.sh [plan|start|status|judge|wiki]" >&2; exit 2 ;;
esac
