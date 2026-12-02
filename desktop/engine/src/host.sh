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
    for term in /usr/bin/xdg-terminal-exec /usr/bin/x-terminal-emulator /usr/bin/ptyxis /usr/bin/gnome-terminal /usr/bin/kgx /usr/bin/konsole /usr/bin/xfce4-terminal /usr/bin/foot; do
        if [ -f "$term" ] && [ -x "$term" ]; then printf '%s\n' "$term"; return 0; fi
    done
    return 1
}
# Most terminals take argv after a separator. Ptyxis instead takes one
# string, decoded with GLib g_shell_parse_argv (not evaluated by a shell).
# Quote each argument and preserve quote characters as adjacent quoted text.
terminal_exec() {
    term=$1; shift
    case $term in
        */ptyxis)
            packed=
            for arg do
                packed="${packed}${packed:+ }'"
                while case $arg in *"'"*) true;; *) false;; esac; do
                    packed="$packed${arg%%"'"*}'\''"
                    arg=${arg#*"'"}
                done
                packed="$packed$arg'"
            done
            exec "$term" --execute "$packed"
            ;;
        */x-terminal-emulator|*/konsole) exec "$term" -e "$@" ;;
        */xfce4-terminal) exec "$term" -x "$@" ;;
        *) exec "$term" -- "$@" ;;
    esac
}

# A GUI can inherit an installer directory, a Windows mount or an AppDir.
# Do not let that directory set the context for jobs on the actual host.
case ${HOME-} in
    /*) CDPATH= cd "$HOME" || { echo "Could not enter the host home directory." >&2; exit 126; } ;;
    *) echo "The host did not provide an absolute home directory." >&2; exit 126 ;;
esac
verb=$1; shift
case $verb in
    probe)
        # POSIX shell functions share variables. Keep protocol flags
        # separate from terminal() and find_tool() internals.
        cli_ready=no; cargo_ready=no; terminal_ready=no
        find_tool rusty-stack >/dev/null && cli_ready=yes
        find_tool cargo >/dev/null && cargo_ready=yes
        if [ "$1" = windows ] || terminal >/dev/null; then terminal_ready=yes; fi
        printf 'RUSTY_DESKTOP/1 %s %s %s\n' "$cli_ready" "$cargo_ready" "$terminal_ready"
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
        # setsid creates the group *before* its reader can see EOF. If the
        # GUI cancels immediately, there is no pre-setsid kill race. The
        # outer supervisor is outside the group so it can preserve CLI status
        # while cleaning up helpers left behind after a normal CLI exit.
        run_group='
            parent=$$
            exec 3<&0
            ( IFS= read -r unused <&3 || :; kill -KILL "-$parent" 2>/dev/null || : ) & guard=$!
            "$@" </dev/null 3<&-; rc=$?
            kill "$guard" 2>/dev/null || :; wait "$guard" 2>/dev/null || :
            exit "$rc"
        '
        exec 3<&0
        "$supervisor" /bin/sh -c "$run_group" rusty-stack-check "$cli" "$@" <&3 3<&- & session=$!
        trap 'kill -KILL "-$session" 2>/dev/null || :' HUP INT TERM
        wait "$session"; status=$?
        kill -KILL "-$session" 2>/dev/null || :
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
        # A console adapter without an actual TTY may not start a mutating action.
        # Once the installer status is printed, it belongs to the terminal, not to
        # the desktop's launcher status.
        hold='[ -t 0 ] && [ -t 1 ] || { echo "No interactive terminal was attached. Run the command in your own terminal." >&2; exit 126; }; cmd=$1; shift; "$cmd" "$@"; rc=$?; printf "\nRusty Stack command exited with status %s. Press Enter to close.\n" "$rc"; IFS= read -r unused || :; exit 0'
        if [ "$platform" = windows ]; then exec /bin/sh -c "$hold" rusty-stack-terminal "$cli" "$@"; fi
        term=$(terminal) || { echo "No compatible host terminal was found." >&2; exit 126; }
        terminal_exec "$term" /bin/sh -c "$hold" rusty-stack-terminal "$cli" "$@"
        ;;
    *) echo "Unknown Rusty Stack desktop operation." >&2; exit 64 ;;
esac
