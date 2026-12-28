#!/usr/bin/env bash
# The native smoke mode exits 42, not 0, after its renderer-to-Rust handshake.
set -euo pipefail

if (( $# == 0 )); then
    printf '%s\n' 'Usage: expect-desktop-ready.sh COMMAND [ARGUMENTS...]' >&2
    exit 2
fi

result=0
timeout --kill-after=5s 45s "$@" || result=$?
if (( result != 42 )); then
    printf 'Desktop did not complete native WebView startup: exit %d, expected 42.\n' "$result" >&2
    exit 1
fi

printf '%s\n' 'Native WebView started and completed its renderer-to-Rust handshake (exit 42).'
