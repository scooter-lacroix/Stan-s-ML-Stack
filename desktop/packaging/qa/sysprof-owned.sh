#!/usr/bin/env bash
# Optional QA only. The collector is never launched by this outer host process.
set -euo pipefail
umask 077
if (( $# != 4 || EUID == 0 )); then
    echo 'Usage (ordinary user): sysprof-owned.sh APPIMAGE ABI_RECEIPT OUTPUT_JSON REAL_RUSTY_STACK_CLI' >&2
    exit 2
fi
app=$(realpath -e -- "$1")
abi=$(realpath -e -- "$2")
out=$(realpath -m -- "$3")
cli=$(realpath -e -- "$4")
qa=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
[[ -f "$app" && -x "$app" && -f "$abi" && -f "$cli" && -x "$cli" ]]
node=$(realpath -e -- "$(command -v node)")
for name in bwrap cc pkg-config timeout dbus-uuidgen dbus-run-session xvfb-run xdotool xauth sysprof-cli import tesseract; do
    if ! command -v "$name" > /dev/null; then
        printf '{"schema":1,"status":"probe-blocked","stage":"private-native-tool-unavailable"}\n' > "$out"
        exit 0
    fi
done
# ImageMagick's /usr/bin/import may traverse /etc/alternatives, which is
# intentionally absent inside the probe. Bind only its installed target.
crop=$(realpath -e -- "$(command -v import)")
if [[ "$crop" != /usr/bin/* || ! -f "$crop" || ! -x "$crop" ]]; then
    printf '{"schema":1,"status":"probe-blocked","stage":"private-window-crop-unavailable"}\n' > "$out"
    exit 0
fi
read -r expectedSha expectedEngineSha expectedWebProcessSha expectedVersion < <(python3 -B - "$abi" "$app" <<'PY'
import hashlib, json, pathlib, re, sys
receipt, app = (pathlib.Path(value) for value in sys.argv[1:])
row = json.loads(receipt.read_bytes())
digest = row["appimage_sha256"]
engine = row["engine"]["libwebkit2gtk-4.1.so.0"]
engine_digest = engine["payload_sha256"]
web_process = row["engine"]["WebKitWebProcess"]
web_digest = web_process["payload_sha256"]
version = row["engine_package_version"]
assert row["schema"] == 1 and row["source_security_suite"] == "Debian trixie-security"
assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+[-+~a-z0-9.]*", version)
assert all(re.fullmatch(r"[a-f0-9]{64}", value) for value in (digest, engine_digest, web_digest))
assert engine["file"] == "usr/lib/libwebkit2gtk-4.1.so.0"
with app.open("rb") as fh:
    assert hashlib.file_digest(fh, "sha256").hexdigest() == digest
assert web_process["file"] == "webkit-processes/WebKitWebProcess"
print(digest, engine_digest, web_digest, version)
PY
)
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
# A generated NSS fixture, not the builder's account files. No host home/etc mount.
printf 'rusty-probe:x:%s:%s:Rusty Stack QA:/work/home:/bin/sh\n' "$(id -u)" "$(id -g)" > "$stage/passwd"
printf 'rusty-probe:x:%s:\n' "$(id -g)" > "$stage/group"
# Never copy the host machine identity or hostname resolver configuration.
dbus-uuidgen > "$stage/machine-id"
printf '%s\n' '127.0.0.1 localhost' '::1 localhost' > "$stage/hosts"
read -r -a cflags <<< "$(pkg-config --cflags sysprof-capture-4)"
read -r -a libs <<< "$(pkg-config --static --libs sysprof-capture-4)"
cc -std=c11 -O2 -Wall -Wextra -Werror "${cflags[@]}" "$qa/sysprof-mark-reader.c" "${libs[@]}" -o "$stage/read-marks"
# Mask optional host renderer directories, never the authenticated AppDir
# or the GLVND libraries. This probe does not use WebDriver or an inspector.
mkdir -- "$stage/empty-helpers"
masks=()
for parent in /usr/lib /usr/lib64 /usr/libexec /usr/lib/x86_64-linux-gnu; do
    for subdir in webkit2gtk-4.1 webkitgtk-4.1 webkitgtk-6.0; do
        if [[ -d "$parent/$subdir" ]]; then
            masks+=(--ro-bind "$stage/empty-helpers" "$parent/$subdir")
        fi
    done
done
# The /usr runtime is read-only; never bind the workspace, host /proc,/run,/var,/home,
# an agent or CI socket, host env, kernel capabilities, credentials or /dev/dri.
if timeout --signal=TERM --kill-after=4s 95s bwrap \
    --unshare-user --unshare-pid --unshare-net --unshare-ipc --unshare-uts \
    --new-session --die-with-parent --cap-drop ALL --uid "$(id -u)" --gid "$(id -g)" \
    --clearenv --setenv PATH /qa/bin:/usr/bin:/bin --setenv LC_ALL C.UTF-8 \
    --setenv HOME /work/home --setenv XDG_RUNTIME_DIR /run/user \
    --setenv XDG_CONFIG_HOME /work/config --setenv XDG_CACHE_HOME /work/cache \
    --setenv XDG_DATA_HOME /work/data \
    --setenv OUTER_PID_NS "$(readlink /proc/self/ns/pid)" \
    --setenv OUTER_MOUNT_NS "$(readlink /proc/self/ns/mnt)" \
    --setenv OUTER_NET_NS "$(readlink /proc/self/ns/net)" \
    --setenv EXPECTED_APPIMAGE_SHA "$expectedSha" --setenv EXPECTED_WEBKIT_SHA "$expectedEngineSha" \
    --setenv EXPECTED_WEBKIT_VERSION "$expectedVersion" --setenv EXPECTED_WEBPROCESS_SHA "$expectedWebProcessSha" \
    --ro-bind /usr/bin /usr/bin --ro-bind /usr/lib /usr/lib --ro-bind /usr/share /usr/share \
    --ro-bind-try /usr/lib64 /usr/lib64 --ro-bind-try /usr/libexec /usr/libexec "${masks[@]}" \
    --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --tmpfs /work --tmpfs /tmp --tmpfs /run --tmpfs /var --proc /proc --dev /dev \
    --dir /sys --dir /sys/block --dir /sys/bus --dir /sys/class --dir /sys/dev --dir /sys/devices \
    --dir /etc --ro-bind "$stage/passwd" /etc/passwd --ro-bind "$stage/group" /etc/group \
    --ro-bind "$stage/machine-id" /etc/machine-id --ro-bind "$stage/hosts" /etc/hosts \
    --ro-bind-try /etc/fonts /etc/fonts \
    --dir /qa --dir /qa/bin --ro-bind "$node" /qa/node --ro-bind "$cli" /qa/bin/rusty-stack \
    --ro-bind "$crop" /qa/bin/import \
    --ro-bind "$app" /qa/bundle.AppImage --ro-bind "$stage/read-marks" /qa/read-marks \
    --ro-bind "$qa/sysprof-owned.mjs" /qa/probe.mjs \
    --ro-bind "$qa/sysprof-owned-visual.mjs" /qa/sysprof-owned-visual.mjs \
    --ro-bind "$qa/sysprof-webprocess.mjs" /qa/sysprof-webprocess.mjs \
    --ro-bind "$qa/sysprof-phase-summary.mjs" /qa/sysprof-phase-summary.mjs \
    --ro-bind "$qa/sysprof-owned-launch.mjs" /qa/sysprof-owned-launch.mjs \
    --chdir /work /bin/sh -ec '
        printf "%s\n" namespace-entered
        umask 077
        mkdir -m700 -p /work/home /run/user
        /qa/node /qa/probe.mjs preflight
        printf "%s\n" namespace-verified
        exec dbus-run-session -- xvfb-run -a -s "-screen 0 1920x1080x24 -nolisten tcp" /qa/node /qa/probe.mjs
    ' > "$stage/summary" 2> "$stage/private-errors"; then
    # The inner program emits only the sanitized diagnostic JSON; validate its shape.
    python3 -B - "$stage/summary" "$out" <<'PY'
import json, pathlib, sys
source, output = (pathlib.Path(value) for value in sys.argv[1:])
assert source.stat().st_size <= 32768
first, second, payload = source.read_bytes().split(b"\n", 2)
assert first == b"namespace-entered" and second == b"namespace-verified"
report = json.loads(payload)
assert report["schema"] == 1 and report["status"] in (
    "observed", "incomplete-marks", "untimed-markers-only", "no-allowed-marks", "unsupported-phase-map", "probe-blocked")
output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
PY
else
    code=$?
    # Only release one static reason, never the private stdout/stderr.
    if (( code == 124 || code == 137 )); then
        reason=isolated-probe-timeout
    elif grep -qx 'namespace-verified' "$stage/summary"; then
        reason=private-x-or-dbus-unavailable
    elif grep -qx 'namespace-entered' "$stage/summary"; then
        reason=namespace-boundaries-unverified
    elif grep -Fq 'loopback:' "$stage/private-errors"; then
        reason=private-loopback-permission
    else
        reason=namespace-permission
    fi
    printf '{"schema":1,"status":"probe-blocked","stage":"%s"}\n' "$reason" > "$out"
fi
