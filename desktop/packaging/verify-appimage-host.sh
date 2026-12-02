#!/usr/bin/env bash
# The same standalone bytes must both start and map the vendor-audited engine.
set -euo pipefail

if (( $# != 3 )); then
    echo 'Usage: verify-appimage-host.sh APPIMAGE ABI_RECEIPT OUTPUT_DIRECTORY' >&2
    exit 2
fi
bundle="$(realpath -- "$1")"
abi="$(realpath -- "$2")"
output="$(mkdir -p -- "$3" && cd -- "$3" && pwd -P)"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
[[ -f "$bundle" && -x "$bundle" && -f "$abi" ]]
(( EUID != 0 ))
# Refuse an invalid QA setup rather than overriding a security policy.
[[ ! -v WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS && ! -v WEBKIT_FORCE_SANDBOX ]]

{
    cat /etc/os-release
    uname -srmo
    getconf GNU_LIBC_VERSION
    dpkg-query -W libc6 libstdc++6 bubblewrap xdg-dbus-proxy
    lscpu | awk '/^(Architecture|CPU\(s\)|Model name|Flags):/'
} | tee "$output/host.txt"

stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
cd "$stage"
"$bundle" --appimage-extract > "$output/extraction.log"
python3 -B "$script_dir/appimage_linkage.py" "$stage/squashfs-root" "$output/loader-linkage.json" \
    2>&1 | tee "$output/loader-linkage.log"
mkdir -m700 "$stage/home" "$stage/runtime"
export HOME="$stage/home" XDG_RUNTIME_DIR="$stage/runtime"
export XDG_CONFIG_HOME="$stage/config" XDG_CACHE_HOME="$stage/cache" XDG_DATA_HOME="$stage/data"

# Execute the standalone .AppImage runtime, not just ./AppRun. Extraction mode
# is its upstream no-FUSE installation path; this says nothing about FUSE mounts.
dbus-run-session -- xvfb-run -a env APPIMAGE_EXTRACT_AND_RUN=1 \
    bash "$script_dir/expect-desktop-ready.sh" "$bundle" --smoke-test \
    2>&1 | tee "$output/standalone-smoke.log"
# Extra exact-package diagnostic: resolve normally lazy native bindings as
# well. This doesn't replace default startup or feed performance QA.
dbus-run-session -- xvfb-run -a env APPIMAGE_EXTRACT_AND_RUN=1 LD_BIND_NOW=1 \
    bash "$script_dir/expect-desktop-ready.sh" "$bundle" --smoke-test \
    2>&1 | tee "$output/standalone-eager-linkage.log"
dbus-run-session -- xvfb-run -a python3 -B "$script_dir/appimage_live.py" \
    "$bundle" "$stage/squashfs-root" "$abi" "$output/runtime-map.json" \
    2>&1 | tee "$output/runtime-map.log"
