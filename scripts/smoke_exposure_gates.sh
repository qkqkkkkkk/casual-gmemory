#!/usr/bin/env bash
# Run only the first registered AutoGen task for each of the two failed gates.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/causal_memory_control/results/gate_ab_v2"
mkdir -p "$root"
if [[ -d "$root/lib" ]]; then
    export PYTHONPATH="$root/lib${PYTHONPATH:+:$PYTHONPATH}"
fi
out=$(mktemp -d "$root/check-XXXXXXXX")
echo "Smoke output: $out"
common=(--stage smoke --mas-type autogen --output-dir "$out"
        --endpoint "${GATE_ENDPOINT:-http://127.0.0.1:11466/v1}")
runner=(python -u -m causal_memory_control.experiments.run_exposure_policies)

# Attempt both checks even if one fails. Keep the full trace for each.
status=0
for pair in fever/llm_judge_gate hotpotqa/generator_influence_gate; do
    dataset=${pair%/*}
    policy=${pair#*/}
    echo "Checking $dataset / $policy"
    if "${runner[@]}" "${common[@]}" --datasets "$dataset" --policies "$policy" \
        2>&1 | tee "$out/$policy.log"; then
        echo "PASS $dataset / $policy"
    else
        echo "FAIL $dataset / $policy" >&2
        status=1
    fi
done
exit "$status"
