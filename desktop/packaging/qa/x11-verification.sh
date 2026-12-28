#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "${RUSTY_QA_EVENT_TIMING_ONLY:-0}" == "1" || "${RUSTY_QA_ROUTE_ABLATION_ONLY:-0}" == "1" ]]; then
    exec node "$script_dir/native-ui.mjs" "$@"
fi
node "$script_dir/unattached-idle.mjs" "$@"
node "$script_dir/native-ui.mjs" "$@"
