#!/usr/bin/env bash
# Online prefetch (cargo vendor) and sandboxed offline build are separate.
set -euo pipefail

working_tree=false
if [[ "${1:-}" == --working-tree ]]; then
    working_tree=true
    shift
fi
if (( $# != 1 )); then
    printf '%s\n' 'Usage: build-flatpak.sh [--working-tree] OUTPUT_DIRECTORY' >&2
    exit 2
fi
output="$(mkdir -p -- "$1" && cd -- "$1" && pwd -P)"
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
source_dir="$stage/offline-source"
mkdir -p "$source_dir"

app_id=io.github.scooterlacroix.RustyStack
artifact=rusty-stack-desktop-linux-x86_64.flatpak
files=(
    LICENSE desktop/Cargo.toml desktop/Cargo.lock desktop/src-tauri desktop/ui
    desktop/engine/Cargo.toml desktop/engine/build.rs desktop/engine/build_support desktop/engine/src desktop/packaging
    rusty-stack/src/core/fixtures/baseline_manifest.json
    rusty-stack/src/platform/distro_classification.rs
)
if [[ "$working_tree" == true ]]; then
    # Intentionally limited to the same runtime inputs as the tracked archive.
    # Tauri may generate schema files in src-tauri; no host build assets are needed.
    tar -C "$root" --exclude='desktop/src-tauri/gen' --exclude='desktop/src-tauri/target' -cf - -- "${files[@]}" |
        tar -C "$source_dir" -xf -
else
    git -C "$root" archive HEAD -- "${files[@]}" | tar -C "$source_dir" -xf -
fi

(
    cd "$source_dir/desktop"
    mkdir .cargo
    # Cargo emits a path relative to desktop for the sandbox's source tree.
    cargo vendor --locked vendor > .cargo/config.toml
    test -s .cargo/config.toml
)
cp -- "$source_dir/desktop/packaging/flatpak.yaml" "$stage/$app_id.yml"

flatpak-builder --arch=x86_64 --user --disable-download --disable-updates --disable-rofiles-fuse \
    --state-dir="$stage/state" --repo="$stage/repo" "$stage/build" "$stage/$app_id.yml"

flatpak build-bundle --arch=x86_64 --runtime-repo=https://flathub.org/repo/flathub.flatpakrepo \
    "$stage/repo" "$stage/$artifact" "$app_id"
install -m644 "$stage/$artifact" "$output/$artifact"
(cd "$output" && sha256sum "$artifact" > "$artifact.sha256")
