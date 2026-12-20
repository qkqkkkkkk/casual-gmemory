#!/usr/bin/env bash
# GPU 6 may be busy when the other replicas start. Exit as soon as all work is claimed.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -s)" == Linux && "$PWD" == /mnt/mydata/hjq/casual-gmemory ]] || exit 2
out="$PWD/causal_memory_control/results/native_gmemory_q25_rerun_v1"
[[ -d "$out" ]] || exit 2
session=native-q25-gpu6
if [[ ${1:-start} == start ]]; then
    if ! tmux has-session -t "=$session" 2>/dev/null; then
        tmux new-session -d -s "$session" -c "$PWD" bash "$PWD/scripts/native_gmemory_q25/standby.sh" wait
    fi
    exit 0
fi
[[ $1 == wait ]] || exit 2
has_pending_job() {
    local target
    for target in "$out"/{macnet,autogen}/{hotpotqa,fever,alfworld,2wiki}; do
        [[ ! -e "$target/summary.json" ]] || continue
        if [[ ! -d "$target" ]] || flock -n "$target/claim.lock" true; then return 0; fi
    done
    return 1
}
while has_pending_job; do
    free=$(nvidia-smi -i 6 --query-gpu=memory.free --format=csv,noheader,nounits)
    echo "$(date -Is) GPU 6 free=$free MiB"
    if (( free >= 14000 )); then
        exec bash scripts/native_gmemory_q25/server.sh worker 6
    fi
    sleep 30
done
echo "All streams complete or assigned."
