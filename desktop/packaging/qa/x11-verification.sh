#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
node "$script_dir/unattached-idle.mjs" "$@"
node "$script_dir/native-ui.mjs" "$@"
