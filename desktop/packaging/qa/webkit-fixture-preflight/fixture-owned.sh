#!/usr/bin/env bash
# Private QA only; derived from exact ef53 sysprof-owned.sh f0279084 and
# verify-appimage-host.sh 740ce065. No program or phase timing.
set -euo pipefail
umask 077
if (( $# != 3 || EUID == 0 )); then
    echo 'Usage (ordinary runner user): fixture-owned.sh APPIMAGE ABI_RECEIPT OUTPUT_JSON' >&2
    exit 2
fi
app=$(realpath -e -- "$1")
abi=$(realpath -e -- "$2")
out=$(realpath -m -- "$3")
qa=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
[[ -f "$app" && -x "$app" && -f "$abi" ]]
[[ ! -v WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS && ! -v WEBKIT_FORCE_SANDBOX ]]
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
result() { printf '{"status":"incomplete","stage":"%s","scope":"fixture only; no timing","sourceCommit":"0ce88f68eb70acf97c1667c8733587e68d138b4d"}\n' "$1" > "$out"; }
result preflight-not-complete
for name in bwrap python3 timeout dbus-uuidgen dbus-run-session xvfb-run xauth tesseract; do
    if ! command -v "$name" > /dev/null; then result private-native-tool-unavailable; exit 0; fi
done
# Ordinary runner only. Product's existing ABI receipt must identify the exact
# selected archive and both engine libraries plus WebProcess; no inferred digest.
if ! python3 -B - "$abi" "$app" > "$stage/witness" <<'PY'
import hashlib,json,pathlib,re,sys
abi,app=map(pathlib.Path,sys.argv[1:])
row=json.loads(abi.read_bytes())
assert row["schema"]==1 and row["source_security_suite"]=="Debian trixie-security"
assert re.fullmatch(r"2\.54\.3[-+~a-z0-9.]*",row["engine_package_version"])
def digest(name,path):
    item=row["engine"][name]
    assert item["file"]==path
    return item["payload_sha256"]
values=[row["appimage_sha256"],digest("libwebkit2gtk-4.1.so.0","usr/lib/libwebkit2gtk-4.1.so.0"),digest("libjavascriptcoregtk-4.1.so.0","usr/lib/libjavascriptcoregtk-4.1.so.0"),digest("WebKitWebProcess","webkit-processes/WebKitWebProcess")]
assert all(re.fullmatch(r"[a-f0-9]{64}",v) for v in values)
with app.open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==values[0]
print(*values)
PY
then result archive-witness-unverified; exit 0; fi
read -r appsha engine jsc web < "$stage/witness"
# Existing ordinary AppImage extraction contract; archive hash already checked.
if ! (cd "$stage"; timeout --signal=TERM --kill-after=4s 35s "$app" --appimage-extract > extraction.log 2>&1); then result archive-extraction; exit 0; fi
if [[ "$(sha256sum -- "$app" | cut -d " " -f 1)" != "$appsha" ]]; then result archive-witness-changed; exit 0; fi
bundle="$stage/squashfs-root"
if ! payloads=$(python3 -B - "$bundle" "$engine" "$jsc" "$web" <<'PY'
import pathlib,hashlib,sys
bundle=pathlib.Path(sys.argv[1]).resolve(strict=True)
assert bundle==pathlib.Path(sys.argv[1])
def digest(rel):
    path=(bundle/rel).resolve(strict=True)
    assert path.is_relative_to(bundle) and path.is_file()
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
assert digest("usr/lib/libwebkit2gtk-4.1.so.0")==sys.argv[2]
assert digest("usr/lib/libjavascriptcoregtk-4.1.so.0")==sys.argv[3]
assert digest("webkit-processes/WebKitWebProcess")==sys.argv[4]
# GTK is not named in engine roster. Exact authenticated AppImage bytes only.
# Missing bundled GTK fails rather than substituting the runner's GTK.
print(digest("usr/lib/libgtk-3.so.0"), digest("apprun-hooks/linuxdeploy-plugin-gtk.sh"))
PY
); then result bundle-payload-unverified; exit 0; fi
read -r gtk gtk_hook <<< "$payloads"
mkdir -m700 "$stage/qa"
# Bind only exact witness-listed source and selected reviewed helpers.
python3 -B - "$qa" "$stage/qa" <<'PY'
import hashlib,json,pathlib,shutil,sys
qa,dest=map(pathlib.Path,sys.argv[1:])
p=qa/"asset-witness.json"
assert hashlib.sha256(p.read_bytes()).hexdigest()=="76e6b2790560ca5da645c6442cb6d60a2754c427d5501f464b3bddcfdad983b5"
row=json.loads(p.read_bytes())
assert len(row["files"])==51 and row["commit"]=="0ce88f68eb70acf97c1667c8733587e68d138b4d"
for item in row["files"]:
    path=qa/"source"/item["path"]
    assert path.resolve()==path and path.is_relative_to(qa/"source")
    data=path.read_bytes()
    assert len(data)==item["size"] and hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==item["sha"]
    dst=dest/"source"/item["path"]
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_bytes(data)
for name in ("asset-witness.json","fixture-preflight.py","guards.py","private_bus.py"):
    path=qa/name
    assert path.resolve()==path and path.is_file()
    shutil.copyfile(path,dest/name)
PY
# Keep the installed normal session policy and relative includes in their
# original directory. Only the exact unambiguous default listener is replaced
# in a private staged copy; the host file and host bus remain untouched.
if ! python3 -B "$stage/qa/private_bus.py" "$stage/dbus-session.conf"; then
    result private-session-config-unavailable; exit 0
fi
printf 'rusty-probe:x:%s:%s:Rusty Stack QA:/work/home:/bin/sh\n' "$(id -u)" "$(id -g)" > "$stage/passwd"
printf 'rusty-probe:x:%s:\n' "$(id -g)" > "$stage/group"
dbus-uuidgen > "$stage/machine-id"
printf '%s\n' '127.0.0.1 localhost' '::1 localhost' > "$stage/hosts"
mkdir -- "$stage/empty-helpers"
masks=()
for parent in /usr/lib /usr/lib64 /usr/libexec /usr/lib/x86_64-linux-gnu; do
    for subdir in webkit2gtk-4.1 webkitgtk-4.1 webkitgtk-6.0; do
        if [[ -d "$parent/$subdir" ]]; then
            masks+=(--ro-bind "$stage/empty-helpers" "$parent/$subdir")
        fi
    done
done
# Exact existing namespace topology and host masks; only read-only fixture
# directory and authenticated extracted AppDir added. No remote inspector.
if timeout --signal=TERM --kill-after=4s 95s bwrap \
    --unshare-user --unshare-pid --unshare-net --unshare-ipc --unshare-uts \
    --new-session --die-with-parent --cap-drop ALL --uid "$(id -u)" --gid "$(id -g)" \
    --clearenv --setenv PATH /usr/bin:/bin --setenv LC_ALL C.UTF-8 \
    --setenv HOME /work/home --setenv XDG_RUNTIME_DIR /run/user \
    --setenv XDG_CONFIG_HOME /work/config --setenv XDG_CACHE_HOME /work/cache \
    --setenv XDG_DATA_HOME /work/data \
    --setenv OUTER_PID_NS "$(readlink /proc/self/ns/pid)" \
    --setenv OUTER_MOUNT_NS "$(readlink /proc/self/ns/mnt)" \
    --setenv OUTER_NET_NS "$(readlink /proc/self/ns/net)" \
    --setenv EXPECTED_APPIMAGE_SHA "$appsha" --setenv EXPECTED_WEBKIT_SHA "$engine" \
    --setenv EXPECTED_JSC_SHA "$jsc" --setenv EXPECTED_WEBPROCESS_SHA "$web" \
    --setenv EXPECTED_GTK_SHA "$gtk" --setenv EXPECTED_GTK_HOOK_SHA "$gtk_hook" \
    --ro-bind /usr/bin /usr/bin --ro-bind /usr/lib /usr/lib --ro-bind /usr/share /usr/share \
    --ro-bind-try /usr/lib64 /usr/lib64 --ro-bind-try /usr/libexec /usr/libexec "${masks[@]}" \
    --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --tmpfs /work --tmpfs /tmp --tmpfs /run --tmpfs /var --proc /proc --dev /dev \
    --dir /sys --dir /sys/block --dir /sys/bus --dir /sys/class --dir /sys/dev --dir /sys/devices \
    --dir /etc --ro-bind "$stage/passwd" /etc/passwd --ro-bind "$stage/group" /etc/group \
    --ro-bind "$stage/machine-id" /etc/machine-id --ro-bind "$stage/hosts" /etc/hosts \
    --ro-bind-try /etc/fonts /etc/fonts \
    --ro-bind "$stage/dbus-session.conf" /usr/share/dbus-1/session.conf \
    --ro-bind "$stage/qa" /qa --ro-bind "$bundle" /work/squashfs-root \
    --chdir /work /bin/sh -ec '
        printf "%s\n" namespace-entered
        umask 077
        mkdir -m700 -p /work/home /run/user
        exec dbus-run-session --config-file=/usr/share/dbus-1/session.conf -- xvfb-run -a -s "-screen 0 1920x1080x24 -nolisten tcp" /bin/bash -ec '"'"'
            export APPDIR=/work/squashfs-root
            export LD_LIBRARY_PATH="$APPDIR/usr/lib"
            export WEBKIT_INJECTED_BUNDLE_PATH="$APPDIR/webkit-processes/injected-bundle"
            unset GST_PLUGIN_PATH GST_PLUGIN_PATH_1_0 GST_PLUGIN_SYSTEM_PATH GST_PLUGIN_SYSTEM_PATH_1_0 GST_PRESET_PATH
            [[ "$(sha256sum -- "$APPDIR/apprun-hooks/linuxdeploy-plugin-gtk.sh" | cut -d " " -f 1)" == "$EXPECTED_GTK_HOOK_SHA" ]]
            source "$APPDIR/apprun-hooks/linuxdeploy-plugin-gtk.sh"
            cd -- "$APPDIR"
            exec /usr/bin/python3 -B /qa/fixture-preflight.py
        '"'"'
    ' > "$stage/summary" 2> "$stage/private-errors"; then
    if ! python3 -B - "$stage/summary" "$out" "$appsha" "$engine" "$jsc" "$web" "$gtk" "$gtk_hook" <<'PY'
import json,pathlib,re,sys
source,out=map(pathlib.Path,sys.argv[1:3])
assert source.stat().st_size<=32768
first,payload=source.read_bytes().split(b"\n",1)
assert first==b"namespace-entered"
row=json.loads(payload)
assert row["sourceCommit"]=="0ce88f68eb70acf97c1667c8733587e68d138b4d"
if row["status"]=="preflight-observed":
    keys=("appimageSha256","engineSha256","jscSha256","webprocessSha256","gtkSha256","gtkHookSha256")
    assert [row[k] for k in keys]==sys.argv[3:]
    assert row["engineVersion"]==[2,54,3]
    assert set(row["visibleControls"])=={"timelines","layoutRendering","export"} and all(v is True for v in row["visibleControls"].values())
    row={k:row[k] for k in (*keys,"engineVersion","visibleControls","sourceCommit","status")}
else:
    assert row["status"]=="incomplete" and re.fullmatch(r"[a-z-]{1,80}",row["stage"])
    row={k:row[k] for k in ("status","stage","sourceCommit")}
row["scope"]="fixture only; no export, phase trace or timings"
out.write_text(json.dumps(row,sort_keys=True)+"\n")
PY
    then result receipt-unverified; fi
else
    code=$?
    if (( code == 124 || code == 137 )); then result isolated-probe-timeout
    elif grep -qx namespace-entered "$stage/summary"; then result private-x-or-dbus-unavailable
    elif grep -Fq 'loopback:' "$stage/private-errors"; then result private-loopback-permission
    else result namespace-permission; fi
fi
