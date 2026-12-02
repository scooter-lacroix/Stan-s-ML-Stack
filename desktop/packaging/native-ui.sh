#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    printf '%s\n' 'Usage: native-ui.sh APPIMAGE OUTPUT_DIRECTORY' >&2
    exit 2
fi
bundle="$(realpath -- "$1")"
[[ -f "$bundle" && -x "$bundle" ]]
output="$(mkdir -p -- "$2" && cd -- "$2" && pwd -P)"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
cd "$stage"

"$bundle" --appimage-extract > "$output/extraction.log"
export XDG_DATA_HOME="$stage/data" XDG_CONFIG_HOME="$stage/config" XDG_CACHE_HOME="$stage/cache"
export XDG_RUNTIME_DIR="$stage/runtime"
mkdir -m700 "$XDG_RUNTIME_DIR"
dbus-run-session -- xvfb-run -a -s '-screen 0 1920x1080x24' \
    node "$script_dir/qa/native-ui.mjs" "$stage/squashfs-root/AppRun" "$output" \
    2>&1 | tee "$output/native-ui.log"
