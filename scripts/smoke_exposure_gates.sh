#!/usr/bin/env bash
# First registered task only. Never start collection, training or formal evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo "Usage: bash scripts/smoke_exposure_gates.sh [--with-2wiki | --generator]"
    echo "Default: LLM-Judge on FEVER and HotpotQA with MacNet and AutoGen."
    echo "--with-2wiki  Add both 2Wiki Judge checks after all four pass."
    echo "--generator   Only check AutoGen's HotpotQA Generator-Influence gate."
}

mode=${1:-judge}
if (( $# > 1 )); then usage >&2; exit 2; fi
case "$mode" in
    judge|--with-2wiki|--generator) ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

results="$PWD/causal_memory_control/results"
root="$results/gate_ab_v2"
mkdir -p "$root"
if [[ "$mode" == --generator && -d "$root/lib" ]]; then
    export PYTHONPATH="$root/lib${PYTHONPATH:+:$PYTHONPATH}"
fi
out=$(mktemp -d "$root/check-XXXXXXXX")
endpoint=${GATE_ENDPOINT:-http://127.0.0.1:11466/v1}
qa=${GATE_QA_SOURCE:-$results/dynamic_st_three_full_v1}
wiki=${GATE_2WIKI_SOURCE:-$results/twowiki_dynamic_gpu7_v1/dynamic}
echo "Smoke output: $out"
echo "Ollama endpoint: $endpoint"

status=0
check_gate() {
    local host=$1 dataset=$2 policy=$3 source=$4
    echo "Checking $host / $dataset / $policy"
    if python -u -m causal_memory_control.experiments.run_exposure_policies \
        --stage smoke --mas-type "$host" --datasets "$dataset" --policies "$policy" \
        --dynamic-source "$source" --output-dir "$out" --endpoint "$endpoint" \
        2>&1 | tee "$out/$host-$dataset-$policy.log"; then
        echo "PASS $host / $dataset / $policy"
    else
        echo "FAIL $host / $dataset / $policy" >&2
        status=1
    fi
}

if [[ "$mode" == --generator ]]; then
    check_gate autogen hotpotqa generator_influence_gate "$qa"
else
    for dataset in fever hotpotqa; do
        for host in macnet autogen; do
            check_gate "$host" "$dataset" llm_judge_gate "$qa"
        done
    done
    if [[ "$mode" == --with-2wiki ]]; then
        if (( status != 0 )); then
            echo "Skipping 2Wiki because a FEVER or HotpotQA Judge check failed." >&2
            exit 1
        fi
        for host in macnet autogen; do
            check_gate "$host" 2wiki llm_judge_gate "$wiki"
        done
    fi
fi
exit "$status"
