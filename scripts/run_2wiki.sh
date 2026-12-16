#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# The portable bundle lives under the existing server checkout.
repo="${GMEMORY_ROOT:-$PWD}"
if [[ ! -f "$repo/configs/configs.yaml" && -f ../configs/configs.yaml ]]; then
    repo="$(cd .. && pwd)"
fi
repo="$(cd "$repo" && pwd)"
if [[ ! -f configs/configs.yaml && -f "$repo/configs/configs.yaml" ]]; then
    ln -s "$repo/configs" configs
fi
python_bin="${PYTHON:-python}"
"$python_bin" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ required"'
opts=(--template "$repo/causal_memory_control/results/dynamic_st_three_full_v1/hotpotqa/manifest.json"
      --data-dir "$repo/data/2wiki"
      --output "$repo/causal_memory_control/results/twowiki_dynamic_v1")
exec "$python_bin" -u -m causal_memory_control.run_2wiki "${opts[@]}" "$@"
