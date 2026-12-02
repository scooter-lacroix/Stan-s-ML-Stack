# Invoked as /bin/sh -c <this immutable script> rusty-stack-desktop VERB [ID ...].
# Never source user profiles, parse program output as shell, or evaluate an ID.
# Preserve the host environment for the genuine CLI (including ROCm variables).
find_tool() {
    tool=$1
    for base in "${CARGO_HOME:-/nonexistent}/bin" "${HOME:-/nonexistent}/.cargo/bin" "${HOME:-/nonexistent}/.local/bin"; do
        case $base in /*) if [ -f "$base/$tool" ] && [ -x "$base/$tool" ]; then printf '%s\n' "$base/$tool"; return 0; fi;; esac
    done
    found=$(command -v "$tool") || return 1
    case $found in /*) if [ -f "$found" ] && [ -x "$found" ]; then printf '%s\n' "$found"; return 0; fi;; esac
    return 1
}
terminal() {
    for term in /usr/bin/xdg-terminal-exec /usr/bin/x-terminal-emulator /usr/bin/gnome-terminal /usr/bin/konsole /usr/bin/xfce4-terminal /usr/bin/foot; do
        if [ -x "$term" ]; then printf '%s\n' "$term"; return 0; fi
    done
    return 1
}
verb=$1; shift
case $verb in
    probe)
        cli=no; cargo=no; term=no
        find_tool rusty-stack >/dev/null && cli=yes
        find_tool cargo >/dev/null && cargo=yes
        if [ "$1" = windows ] || terminal >/dev/null; then term=yes; fi
        printf 'RUSTY_DESKTOP/1 %s %s %s\n' "$cli" "$cargo" "$term"
        ;;
    scan|verify|benchmarks)
        cli=$(find_tool rusty-stack) || { echo "The Rusty Stack CLI was not found. Open Guided setup, then retry." >&2; exit 127; }
        case $verb in
            scan) set -- update --scan-only --json ;;
            verify) set -- verify --full --json ;;
            benchmarks) set -- bench --list ;;
        esac
        # A private process group makes cancellation cover the CLI and helpers.
        # The persistent stdin pipe is a lease: EOF means the desktop left the
        # operation (including across a WSL/Flatpak process boundary).
        supervisor=$(find_tool setsid) || { echo "The host needs setsid (util-linux) for cancellable checks." >&2; exit 126; }
        exec 3<&0
        "$supervisor" "$cli" "$@" </dev/null 3<&- & worker=$!
        ( IFS= read -r unused <&3 || :; kill -KILL "-$worker" 2>/dev/null || : ) & guard=$!
        trap 'kill -KILL "-$worker" "$guard" 2>/dev/null || :' HUP TERM INT
        wait "$worker"; status=$?
        kill "$guard" 2>/dev/null || :; wait "$guard" 2>/dev/null || :
        exit "$status"
        ;;
    launch)
        platform=$1; action=$2; shift 2
        case $action in
            setup) cli=$(find_tool cargo) || { echo "Install Rust and Cargo in your execution environment first." >&2; exit 127; }; set -- install rusty-stack --locked ;;
            install) cli=$(find_tool rusty-stack) || { echo "Install the Rusty Stack CLI first." >&2; exit 127; }; set -- install --global ;;
            update) cli=$(find_tool rusty-stack) || { echo "Install the Rusty Stack CLI first." >&2; exit 127; }; set -- update "$@" ;;
            *) exit 64 ;;
        esac
        # $1 is the vetted executable. Every selected ID remains a separate argv.
        # Leave the real terminal open to read errors and password prompts.
        hold='cmd=$1; shift; "$cmd" "$@"; rc=$?; printf "\nRusty Stack command exited with status %s. Press Enter to close.\n" "$rc"; IFS= read -r unused || :; exit "$rc"'
        if [ "$platform" = windows ]; then exec /bin/sh -c "$hold" rusty-stack-terminal "$cli" "$@"; fi
        term=$(terminal) || { echo "No compatible host terminal was found." >&2; exit 126; }
        case $term in
            */x-terminal-emulator|*/konsole) sep=-e ;;
            */xfce4-terminal) sep=-x ;;
            *) sep=-- ;;
        esac
        exec "$term" "$sep" /bin/sh -c "$hold" rusty-stack-terminal "$cli" "$@"
        ;;
    *) echo "Unknown Rusty Stack desktop operation." >&2; exit 64 ;;
esac
