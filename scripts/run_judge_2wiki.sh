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
judge_gpu=4
judge_port=11464
python_bin=/home/hjq/.conda/envs/gmemory/bin/python
wiki=("$python_bin" -u -m causal_memory_control.experiments.run_2wiki_autogen_calibrated)
judge=("$python_bin" -u -m causal_memory_control.experiments.run_exposure_policies
       --policies llm_judge_gate --datasets fever,hotpotqa --endpoint "http://127.0.0.1:$judge_port/v1"
       --output-dir "$results/judge_dual_v2")
export OLLAMA_MODELS=/mnt/mydata/hjq/ollama/models
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"

select_service() {
    local gpu=$1 port=$2 mode=${3:-require} listener pid server_log i
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
    [[ "$CUDA_VISIBLE_DEVICES" == GPU-* ]] || { echo "Missing UUID for GPU $gpu" >&2; exit 1; }

    listener=$(ss -H -ltnp "sport = :$port")
    if [[ -z "$listener" && "$gpu" == "$judge_gpu" && "$port" == "$judge_port" ]]; then
        if [[ "$mode" == plan ]]; then
            echo "GPU $gpu / port $port free. The start command will launch Ollama."
            return
        fi
        if [[ "$mode" == start ]]; then
            mkdir -p "$jobs"
            server_log="$jobs/ollama_gpu${gpu}_$port.log"
            nohup env -u LD_LIBRARY_PATH -u LD_PRELOAD OLLAMA_HOST="127.0.0.1:$port" \
                OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 /usr/local/bin/ollama serve \
                </dev/null >>"$server_log" 2>&1 &
            pid=$!
            for ((i=0; i<30; i++)); do
                kill -0 "$pid" 2>/dev/null || break
                listener=$(ss -H -ltnp "sport = :$port")
                [[ "$listener" == *"pid=$pid,"* ]] && break
                sleep 1
            done
            if [[ "$listener" != *"pid=$pid,"* ]]; then
                echo "Ollama did not bind port $port. Check $server_log" >&2
                exit 1
            fi
        fi
    fi
    # Check the actual listening process before making even a health request.
    if [[ "$listener" =~ pid=([0-9]+), ]]; then
        pid=${BASH_REMATCH[1]}
        if grep -Fzxq "OLLAMA_HOST=127.0.0.1:$port" "/proc/$pid/environ" &&
           grep -Fzxq "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "/proc/$pid/environ"; then
            curl -fsS --noproxy '*' --max-time 10 --retry 3 "http://127.0.0.1:$port/api/ps" >/dev/null
            echo "GPU $gpu ($CUDA_VISIBLE_DEVICES) / Ollama $port"
            return
        fi
    fi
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
    plan|start|tmux)
        nvidia-smi -i "$judge_gpu,7" --query-gpu=index,memory.free,utilization.gpu --format=csv
        select_service "$judge_gpu" "$judge_port" plan
        judge_stage plan
        select_service 7 11457
        "${wiki[@]}" --plan
        if [[ "${1:-plan}" == start ]]; then
            select_service "$judge_gpu" "$judge_port" start
            launch_job judge
            launch_job wiki
        elif [[ "${1:-plan}" == tmux ]]; then
            if tmux has-session -t '=memu47' 2>/dev/null; then
                echo "Session memu47 already exists. Use tmux attach -t memu47"
                exit 0
            fi
            mkdir -p "$jobs"
            select_service "$judge_gpu" "$judge_port" start
            pane=(bash "$PWD/scripts/run_judge_2wiki.sh" pane)
            tmux new-session -d -s memu47 -n judge -c "$PWD" "${pane[@]}" judge
            tmux set-window-option -t memu47:judge remain-on-exit on
            tmux new-window -d -t memu47: -n wiki -c "$PWD" "${pane[@]}" wiki
            tmux set-window-option -t memu47:wiki remain-on-exit on
            echo "Use tmux attach -t memu47"
        fi
        ;;
    pane)
        job=${2:-}
        [[ "$job" == judge || "$job" == wiki ]] || exit 2
        exec 9>>"$jobs/$job.lock"
        flock -n 9 || { echo "$job already running"; exit 1; }
        echo "$$" >"$jobs/$job.pid"
        exec > >(tee -a "$jobs/$job.log") 2>&1
        exec bash "$PWD/scripts/run_judge_2wiki.sh" "$job"
        ;;
    judge)
        echo "Starting judge $(date -Is)"
        select_service "$judge_gpu" "$judge_port"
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
    *) echo "Usage: bash scripts/run_judge_2wiki.sh [plan|tmux|start|status|judge|wiki]" >&2; exit 2 ;;
esac
