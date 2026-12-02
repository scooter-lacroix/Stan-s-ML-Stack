#!/usr/bin/env bash
# Separate functional probe; never runs a frame/performance workload or a CLI install.
set -euo pipefail
if (( $# != 3 )); then
    printf '%s\n' 'Usage: preferences-installed.sh EXACT_APPIMAGE REAL_CLI NEW_EVIDENCE_JSON' >&2
    exit 2
fi
[[ "$EUID" -ne 0 ]] || { printf '%s\n' 'Run this probe as an ordinary disposable runner user.' >&2; exit 2; }
umask 077
archive="$(realpath -- "$1")"
cli="$(realpath -- "$2")"
output="$(realpath -m -- "$3")"
[[ -f "$archive" && -x "$archive" && -f "$cli" && -x "$cli" && ! -e "$output" && ! -L "$output" ]]
read -r expected listed < "$archive.sha256"
[[ "$listed" == "$(basename -- "$archive")" && "$expected" =~ ^[a-f0-9]{64}$ ]]
read -r actual _ < <(sha256sum -- "$archive")
[[ "$actual" == "$expected" ]] || { printf '%s\n' 'Package identity check failed.' >&2; exit 2; }
mkdir -p -- "$(dirname -- "$output")"
runner="$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/preferences-installed.mjs")"
node="$(realpath -- "$(command -v node)")"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
mkdir -m700 "$tmp"/{home,data,config,cache,runtime,tmp,bin,cargo}
mkdir -m700 "$tmp/cargo/bin"
ln -s -- "$cli" "$tmp/cargo/bin/rusty-stack-real"
cat > "$tmp/cargo/bin/rusty-stack" <<'CLI'
#!/bin/sh
# Keep the real binary available for informational probing only. An accidental
# action must be recorded and refused rather than running it on a runner.
bin=${0%/*}
if [ "$#" -eq 1 ] && [ "$1" = --version ]; then
    exec "$bin/rusty-stack-real" --version
fi
printf '%s\n' 'unexpected-operation' > "$bin/unexpected-operation"
exit 192
CLI
chmod 700 "$tmp/cargo/bin/rusty-stack"
for dependency in dbus-run-session xvfb-run Xvfb xauth tauri-driver WebKitWebDriver xdotool; do
    command -v "$dependency" >/dev/null || { printf 'Missing native QA dependency: %s\n' "$dependency" >&2; exit 2; }
done
for tool in tauri-driver WebKitWebDriver xdotool; do
    tool_path="$(realpath -- "$(command -v "$tool")")"
    [[ -x "$tool_path" ]]
    ln -s -- "$tool_path" "$tmp/bin/$tool"
done
cd "$tmp"
# Do not inherit browser auth, session sockets, GPU overrides, tool secrets, or sandbox switches.
env -i PATH=/usr/bin:/bin HOME="$tmp/home" LANG=C.UTF-8 TMPDIR="$tmp/tmp" \
    "$archive" --appimage-extract >/dev/null
[[ -x "$tmp/squashfs-root/AppRun" && -f "$tmp/squashfs-root/usr/bin/rusty-stack-desktop" ]]
env -i PATH="$tmp/bin:/usr/bin:/bin" LANG=C.UTF-8 LC_ALL=C.UTF-8 HOME="$tmp/home" \
    XDG_CONFIG_HOME="$tmp/config" XDG_DATA_HOME="$tmp/data" XDG_CACHE_HOME="$tmp/cache" \
    XDG_RUNTIME_DIR="$tmp/runtime" TMPDIR="$tmp/tmp" CARGO_HOME="$tmp/cargo" \
    dbus-run-session -- xvfb-run -a -s '-screen 0 1680x1050x24 -nolisten tcp' \
      "$node" "$runner" "$tmp/squashfs-root/AppRun" "$tmp" "$expected" "$output"
