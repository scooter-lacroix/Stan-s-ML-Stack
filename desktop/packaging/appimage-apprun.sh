#!/usr/bin/env bash
# The only launch entrypoint for the selectively relocated Debian engine.
set -eo pipefail
appdir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
helper_dir="$appdir/webkit-processes"
[[ -x "$appdir/usr/bin/rusty-stack-desktop" && -x "$helper_dir/WebKitWebProcess" ]]
[[ "$(realpath -- "$helper_dir")" == "$helper_dir" ]]
[[ -d "$helper_dir/injected-bundle" && "$(realpath -- "$helper_dir/injected-bundle")" == "$helper_dir/injected-bundle" ]]
[[ "$(realpath -- "$appdir/usr/lib")" == "$appdir/usr/lib" ]]
if [[ ! -x /usr/bin/bwrap || ! -x /usr/bin/xdg-dbus-proxy ]]; then
    echo 'Rusty Stack needs the host bubblewrap and xdg-dbus-proxy packages to start the renderer safely.' >&2
    exit 1
fi

# WebKit mirrors these path variables into its renderer's mount namespace.
# Supply only the authenticated package library tree, never inherited paths.
export APPDIR="$appdir" LD_LIBRARY_PATH="$appdir/usr/lib"
export WEBKIT_INJECTED_BUNDLE_PATH="$helper_dir/injected-bundle"
unset GST_PLUGIN_PATH GST_PLUGIN_PATH_1_0 GST_PLUGIN_SYSTEM_PATH GST_PLUGIN_SYSTEM_PATH_1_0 GST_PRESET_PATH
source "$appdir/apprun-hooks/linuxdeploy-plugin-gtk.sh"

# The sole patched engine literal is a private relative helper directory;
# the Wry context permits the canonical helper directory read-only.
cd -- "$appdir"
exec "$appdir/usr/bin/rusty-stack-desktop" "$@"
