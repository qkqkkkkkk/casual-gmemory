#!/usr/bin/env bash
# Run from the server's gmemory conda environment.
set -euo pipefail
cd /mnt/mydata/hjq/casual-gmemory
base=causal_memory_control/results
src=$base/dynamic_st_three_full_v1/alfworld
out=$base/paper_utility_alfworld_ctx32k_v1
shopt -s nullglob
choices=("$base"/*/autogen_retrained/alfworld/dynamic_st/checkpoint.json)
if [[ -z ${AUTO_CHECKPOINT:-} ]]; then
    if (( ${#choices[@]} != 1 )); then
        echo 'Set AUTO_CHECKPOINT to the AutoGen ALFWorld checkpoint. Candidates:'
        printf '%s\n' "${choices[@]}"
        exit 1
    fi
    AUTO_CHECKPOINT=${choices[0]}
fi
auto=${AUTO_CHECKPOINT%/dynamic_st/checkpoint.json}
for file in "$src/manifest.json" "$src/dynamic_st/checkpoint.json" "$AUTO_CHECKPOINT"; do
    [[ -f $file ]] || { echo "Missing $file"; exit 1; }
done
mkdir -p "$out"
if [[ -s $out/evaluation/evaluation.json ]]; then echo "Already evaluated: $out/evaluation/evaluation.json"; exit 0; fi
exec 9>"$out/launcher.lock"
flock -n 9 || { echo 'Already running'; exit 1; }
runner=(python -u -m causal_memory_control.experiments.run_paper_utility)
collect=(collect --dataset alfworld --host autogen --partition test --repeats 4
         --source "$src" --output "$out/autogen_test")
export CUDA_VISIBLE_DEVICES=""
"${runner[@]}" "${collect[@]}" --plan
[[ ${1:-} == --plan ]] && exit 0
gpu=$(
    for i in {1..10}; do
        nvidia-smi -i 0,1,5,7 --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits
        sleep 1
    done | awk -F, '$1~/^[0157]$/ && $3~/^ *[0-9]+$/ {n[$1]++; u[$1]+=$3; if(n[$1]==1 || $2+0<m[$1]) m[$1]=$2+0}
    END {for(g in n) if(n[g]==10) {printf "GPU %s avg %.1f%% min free %d MiB\n",g,u[g]/10,m[g] > "/dev/stderr"; if(m[g]>=16384) print u[g],-m[g],g}}' |
    sort -nk1,1 -nk2,2 | awk 'NR==1 {print $3}'
)
[[ $gpu =~ ^[0157]$ ]] || { echo 'No GPU with 16 GiB free among 0,1,5,7'; exit 1; }
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
[[ $CUDA_VISIBLE_DEVICES == GPU-* ]] || exit 1
echo "GPU $gpu $CUDA_VISIBLE_DEVICES"
port=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export OLLAMA_HOST=127.0.0.1:$port OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=32768
export OLLAMA_MODELS=${OLLAMA_MODELS:-/mnt/mydata/hjq/ollama/models}
ollama serve >>"$out/ollama.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for i in {1..30}; do
    kill -0 "$server"
    if curl -fs "http://$OLLAMA_HOST/api/tags" >/dev/null; then break; fi
    sleep 1
done
kill -0 "$server"
"${runner[@]}" "${collect[@]}" --endpoint "http://$OLLAMA_HOST/v1"
"${runner[@]}" evaluate --dataset alfworld --output "$out/evaluation" \
    --test-labels "$out/autogen_test/labels.json" \
    --checkpoint "in_host=$AUTO_CHECKPOINT" --checkpoint "transfer=$src/dynamic_st/checkpoint.json" \
    --training-labels "in_host=$auto/collect/evaluate" --training-labels "transfer=$src/collect" \
    --budget 0.2 --replicates 1000
echo "Completed $out/evaluation/evaluation.json"
