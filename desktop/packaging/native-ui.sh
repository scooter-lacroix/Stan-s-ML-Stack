#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
    printf '%s\n' 'Usage: native-ui.sh APPIMAGE OUTPUT_DIRECTORY RUSTY_STACK_CLI' >&2
    exit 2
fi
bundle="$(realpath -- "$1")"
[[ -f "$bundle" && -x "$bundle" ]]
export RUSTY_QA_APPIMAGE_BUNDLE="$bundle"
export RUSTY_QA_REAL_CLI="$(realpath -- "$3")"
[[ -f "$RUSTY_QA_REAL_CLI" && -x "$RUSTY_QA_REAL_CLI" ]]
output="$(mkdir -p -- "$2" && cd -- "$2" && pwd -P)"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
cd "$stage"

"$bundle" --appimage-extract > "$output/extraction.log"
export XDG_DATA_HOME="$stage/data" XDG_CONFIG_HOME="$stage/config" XDG_CACHE_HOME="$stage/cache"
export XDG_RUNTIME_DIR="$stage/runtime"
export HOME="$stage/home" CARGO_HOME="$stage/host-cargo"
export RUSTY_QA_APPDIR="$stage/squashfs-root"
export RUSTY_QA_HOST_RECEIPT="$output/host-cli-audit.txt"
export RUSTY_QA_HOST_ROCM="$stage/host-rocm"
export ROCM_PATH="$RUSTY_QA_HOST_ROCM"
mkdir -m700 "$XDG_RUNTIME_DIR" "$HOME" "$RUSTY_QA_HOST_ROCM"
install -Dm755 "$script_dir/qa/assert-host-cli.sh" "$CARGO_HOME/bin/rusty-stack"
dbus-run-session -- xvfb-run -a -s '-screen 0 1920x1080x24' \
    bash "$script_dir/qa/x11-verification.sh" "$stage/squashfs-root/AppRun" "$output" \
    2>&1 | tee "$output/native-ui.log"
