#!/usr/bin/env bash
# The same standalone bytes must both start and map the vendor-audited engine.
set -euo pipefail

if (( $# != 3 )); then
    echo 'Usage: verify-appimage-host.sh APPIMAGE ABI_RECEIPT OUTPUT_DIRECTORY' >&2
    exit 2
fi
output="$(mkdir -p -- "$3" && cd -- "$3" && pwd -P)"
scope="$output/appimage-qa-scope.json"
# A reused diagnostic directory must never leave a stale positive scope.
rm -f -- "$scope"
bundle="$(realpath -- "$1")"
abi="$(realpath -- "$2")"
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

# Only publish a positive scope after ordinary, eager, and exact mapped-engine checks.
python3 -B - "$output/runtime-map.json" "$scope" <<'APPIMAGE_QA_SCOPE'
import json
import platform
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

mapped, scope = map(Path, sys.argv[1:])
try:
    digest = json.loads(mapped.read_text(encoding="utf-8"))["appimage_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid digest")
except (OSError, ValueError, TypeError, KeyError):
    sys.exit("Launch checks succeeded, but the exact AppImage SHA-256 was not available for the QA scope.")

try:
    release = platform.freedesktop_os_release()
except (OSError, UnicodeError):
    release = {}
distro = release.get("ID")
version = release.get("VERSION_ID")
arch = platform.machine()
# Record only known QA distribution IDs and standard version/architecture labels.
# Missing identity does not erase or widen the observed launch result.
host = {
    "id": distro if distro in {"ubuntu", "debian"} else None,
    "version_id": version if version and re.fullmatch(r"[0-9]{1,4}(?:\.[0-9]{1,4}){0,3}", version) else None,
    "architecture": arch if arch in {"x86_64", "aarch64", "i686", "armv7l", "ppc64le", "riscv64", "s390x"} else None,
}
report = {
    "schema": 1,
    "appimage_sha256": digest,
    "host": host,
    "host_identity_complete": all(host.values()),
    "launch_mode": "extract-and-run",
    "ordinary_launch": "verified",
    "eager_linkage_launch": "verified",
    "mapped_engine": "verified",
    "fuse_mount": "not tested",
    "renderer_confinement": "separate QA gate; not established by this receipt",
    "native_frame_pacing": "separate QA gate; not established by this receipt",
    "ubuntu_24_04_guidance": (
        "Prefer the separately verified Flatpak route on Ubuntu 24.04. "
        "This note does not establish AppImage compatibility on other hosts "
        "or certify this run's Flatpak build."
    ),
}

temporary = None
try:
    # Keep an interrupted draft out of the upload action's non-hidden file set.
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=scope.parent, prefix=".appimage-qa-scope-", delete=False,
    ) as out:
        temporary = Path(out.name)
        json.dump(report, out, indent=2)
        out.write("\n")
    temporary.replace(scope)
    temporary = None
except OSError:
    sys.exit("Launch checks succeeded, but the QA scope could not be written.")
finally:
    if temporary is not None:
        temporary.unlink(missing_ok=True)
APPIMAGE_QA_SCOPE
