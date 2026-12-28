#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )); then
    printf '%s\n' 'Usage: verify-appimage.sh ABSOLUTE_OR_RELATIVE_APPIMAGE' >&2
    exit 2
fi
bundle="$(realpath -- "$1")"
[[ -x "$bundle" && -f "$bundle" ]]
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT

cd "$stage"
"$bundle" --appimage-extract > extract.log
dbus-run-session -- xvfb-run -a bash "$script_dir/expect-desktop-ready.sh" "$stage/squashfs-root/AppRun" --smoke-test
