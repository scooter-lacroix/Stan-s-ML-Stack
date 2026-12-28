#!/usr/bin/env bash
# Repack the authenticated AppDir while retaining Tauri's type-2 runtime.
set -euo pipefail
if (( $# != 3 )); then
    echo 'Usage: appimage-repack.sh TAURI_APPIMAGE AUTHENTICATED_DEBIAN_RECEIPT OUTPUT_APPIMAGE' >&2
    exit 2
fi
input="$(realpath -- "$1")"
receipt="$(realpath -- "$2")"
output="$(realpath -m -- "$3")"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
[[ "$input" != "$output" && -x "$input" ]]
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT

offset="$("$input" --appimage-offset)"
[[ "$offset" =~ ^[0-9]+$ && "$offset" -gt 0 && "$offset" -lt "$(stat -c %s -- "$input")" ]]
head -c "$offset" -- "$input" > "$stage/runtime"
(
    cd -- "$stage"
    "$input" --appimage-extract > extraction.log
)
python3 -B "$script_dir/appimage_relocate.py" prepare "$stage/squashfs-root" "$receipt"

# Official 1.9.1 x86_64 tool. Reuse the exact runtime prefixed to the
# authenticated initial AppImage: appimagetool must not download a runtime.
tool="$stage/appimagetool-x86_64.AppImage"
curl --proto '=https' --fail --silent --show-error --location --max-time 90 \
    'https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage' \
    --output "$tool"
printf '%s  %s\n' 'ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0' "$tool" | sha256sum -c -
chmod +x -- "$tool"
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$tool" --runtime-file "$stage/runtime" \
    "$stage/squashfs-root" "$stage/confined.AppImage"
actual_offset="$("$stage/confined.AppImage" --appimage-offset)"
[[ "$actual_offset" == "$offset" ]]
python3 -B "$script_dir/appimage_relocate.py" verify-runtime "$input" "$stage/confined.AppImage" "$offset"
install -m755 -- "$stage/confined.AppImage" "$output"
