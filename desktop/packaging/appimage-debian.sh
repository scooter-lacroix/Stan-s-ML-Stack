#!/usr/bin/env bash
# Provision the digest-pinned Debian builder, not a host Linux installation.
set -euo pipefail
if (( $# != 1 )); then
    echo 'Usage: appimage-debian.sh PROVENANCE_RECEIPT' >&2
    exit 2
fi
export LC_ALL=C DEBIAN_FRONTEND=noninteractive
output="$(realpath -m -- "$1")"
. /etc/os-release
[[ "$ID" == debian && "$VERSION_CODENAME" == trixie && "$(dpkg --print-architecture)" == amd64 ]]
minimum='2.54.3-1~deb13u1'
packages=(libwebkit2gtk-4.1-0 libwebkit2gtk-4.1-dev libjavascriptcoregtk-4.1-0 libjavascriptcoregtk-4.1-dev)
# Require current authenticated indices; an unreachable security repo must not
# silently succeed from cached metadata or fall back to a base-suite engine.
apt-get -o APT::Update::Error-Mode=any update
mkdir -p -- "$(dirname -- "$output")"
{
    printf 'debian_suite=trixie-security\nwebkit_security_floor=%s\n' "$minimum"
    for pkg in "${packages[@]}"; do
        apt-cache madison "$pkg"
        version="$(apt-cache madison "$pkg" | awk -F '|' '
            $3 ~ /https?:\/\/(deb\.debian\.org\/debian-security|security\.debian\.org\/debian-security) trixie-security\/main amd64 Packages/ {
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); if (!found++) print $2
            }')"
        [[ -n "$version" ]]
        dpkg --compare-versions "$version" ge "$minimum"
        [[ -v engine_version && "$engine_version" != "$version" ]] && {
            echo 'The Debian security WebKit/JavaScriptCore package versions disagree.' >&2
            exit 1
        }
        engine_version="$version"
    done
    # Debian slim normally filters docs, locales and other package paths at
    # unpack time. Include everything for this install so dpkg --verify covers
    # the authentic archive contents without special-casing missing records.
    apt-get -o 'Dpkg::Options::=--path-include=*' install --yes --no-install-recommends \
        build-essential binutils libxdo-dev librsvg2-dev \
        ca-certificates curl file patchelf pkg-config python3 \
        glib-networking gsettings-desktop-schemas libgtk-3-bin librsvg2-common libgpg-error0 libgles2 \
        "${packages[@]/%/\/trixie-security}"
    for pkg in "${packages[@]}"; do
        installed="$(dpkg-query -W -f='${Version}' "$pkg")"
        [[ "$installed" == "$engine_version" ]]
        printf '%s=%s\n' "$pkg" "$installed"
        # No local patching or substitution of Debian's input before bundling.
        verification="$(dpkg --verify "$pkg")"
        [[ -z "$verification" ]] || { printf '%s\n' "$verification" >&2; exit 1; }
    done
    pkg-config --modversion webkit2gtk-4.1 gtk+-3.0
    [[ "$(pkg-config --modversion webkit2gtk-4.1)" == "${engine_version%%-*}" ]]
    printf 'verified_debian_security_webkit=%s\n' "$engine_version"
} | tee "$output"
