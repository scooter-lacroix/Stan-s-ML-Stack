#!/usr/bin/env bash
# Run on a disposable runner; the installed bundle and runtime are user scoped.
set -euo pipefail
if (( $# != 3 )); then
    echo 'Usage: verify-flatpak-host.sh APP_ID RECEIPT_DIRECTORY FLATPAK_BUNDLE' >&2
    exit 2
fi
app_id="$1"
output="$(mkdir -p -- "$2" && cd -- "$2" && pwd -P)"
bundle="$(realpath -- "$3")"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
runtime='org.gnome.Platform/x86_64/51'
(( EUID != 0 ))
(
    cd -- "$(dirname -- "$bundle")"
    sha256sum -c "${bundle##*/}.sha256"
)
{
    cat /etc/os-release
    uname -srmo
    flatpak --version
    flatpak remote-add --user --if-not-exists flathub https://dl.flathub.org/repo/flathub.flatpakrepo
    flatpak install --user --noninteractive --assumeyes flathub "$runtime"
    flatpak info --user --show-commit "$runtime"
    flatpak install --user --noninteractive --assumeyes --no-deps --bundle "$bundle"
    [[ "$(flatpak info --user --show-runtime "$app_id")" == "$runtime" ]]
    permissions="$(flatpak info --user --show-permissions "$app_id")"
    printf '%s\n' "$permissions"
    if grep -Eq '^filesystems=[^[:space:]]|^shared=([^;]+;)*network;' <<< "$permissions"; then
        echo 'The older-host Flatpak unexpectedly has filesystem or network access.' >&2
        exit 1
    fi
    bridge="$(dbus-run-session -- flatpak run --user --command=/usr/bin/flatpak-spawn \
        "$app_id" --host /usr/bin/printf '%s' 'rusty-host-ready')"
    [[ "$bridge" == rusty-host-ready ]]
    echo 'Installed package reached the host execution bridge.'
    dbus-run-session -- xvfb-run -a bash "$script_dir/expect-desktop-ready.sh" \
        flatpak run --user "$app_id" --smoke-test
} 2>&1 | tee "$output/installed-host-smoke.log"
