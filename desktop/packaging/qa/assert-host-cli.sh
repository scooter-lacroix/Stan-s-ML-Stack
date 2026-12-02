#!/bin/sh
# QA-only adapter. Validate the package → host boundary, then run the real CLI.
set -eu

fail() { printf 'Native AppImage host audit: %s\n' "$1" >&2; exit 78; }

[ "$#" -eq 2 ] && [ "$1" = bench ] && [ "$2" = --list ] || fail 'incorrect CLI arguments'
[ "$PWD" = "$HOME" ] || fail 'host CLI did not start in its home directory'
[ "$ROCM_PATH" = "$RUSTY_QA_HOST_ROCM" ] || fail 'host ROCm environment was lost'
[ -z "${APPDIR-}${APPIMAGE-}${ARGV0-}${OWD-}" ] || fail 'AppImage launcher state leaked'
# An AppDir prefix anywhere in these paths makes the external CLI consume
# libraries/config owned by the desktop AppImage instead of the Linux host.
for value in "${PATH-}" "${LD_LIBRARY_PATH-}" "${GTK_EXE_PREFIX-}" "${GTK_DATA_PREFIX-}" \
             "${GTK_PATH-}" "${GIO_MODULE_DIR-}" "${GIO_EXTRA_MODULES-}" "${PYTHONHOME-}"; do
    case "$value" in *"$RUSTY_QA_APPDIR"*) fail 'AppDir path leaked into host tools' ;; esac
done
printf '%s\n' 'Exact bench --list argv, host HOME, clean injected paths, preserved ROCm env' > "$RUSTY_QA_HOST_RECEIPT"
exec "$RUSTY_QA_REAL_CLI" "$@"
