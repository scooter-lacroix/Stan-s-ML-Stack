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

# Rust first checks canonical IDs; this boundary also rejects option-shaped
# and non-literal arguments before a host CLI can see them.
component_args() {
    for id do
        case $id in ""|[!a-z0-9]*|*[!a-z0-9-]*) return 1;; esac
    done
}

# This fixed guard is used before handing off and again in the real terminal:
# desktop launch and execution can have different current directories.
install_guard='
    safe_directory() {
        if [ -L "$1" ] || { [ -e "$1" ] && [ ! -d "$1" ]; }; then
            echo "The selected Rusty environment or one of its managed directories is redirected or not a directory." >&2
            return 1
        fi
    }
    safe_name() (
        LC_ALL=C; export LC_ALL
        case $1 in ""|[!A-Za-z0-9]*|*[!A-Za-z0-9_-]*|[Gg][Ll][Oo][Bb][Aa][Ll]) return 1;; esac
        [ "${#1}" -le 64 ]
    )
    guard_options() {
        reviewed_onnx=no
        if [ "${1-}" = --onnx-method ]; then
            case ${2-} in migraphx) reviewed_onnx=yes;; prebuilt|source) :;; *) return 1;; esac
            shift 2
        fi
        if [ "${1-}" = --onnx-version ]; then
            [ "$reviewed_onnx" = yes ] || return 1
            case ${2-} in default|1.25.0|1.27.1) shift 2;; *) return 1;; esac
        fi
        if [ "${1-}" = --vllm-version-lag ]; then
            case ${2-} in 0|1|2|3|4|5) shift 2;; *) return 1;; esac
        fi
        if [ "${1-}" = --vllm-min-age-days ]; then
            case ${2-} in 0|7|14|30|60|90) shift 2;; *) return 1;; esac
        fi
        [ "$#" -eq 0 ]
    }
    install_schema_supported() {
        # The CLI may change after preview. Compare exact bytes without shell
        # string conversion. Carry both statuses on a separate descriptor the
        # CLI cannot write to. Bound the complete producer/comparator pipeline.
        for safe_bin in /usr/bin /bin; do
            if [ -x "$safe_bin/timeout" ] && [ -x "$safe_bin/cmp" ]; then
                break
            fi
        done
        [ -x "$safe_bin/timeout" ] && [ -x "$safe_bin/cmp" ] || return 1
        statuses=$(
            "$safe_bin/timeout" -k 1s 4s /bin/sh -c "
                exec 3>&1
                ( \"\$1\" install \"\$3\" </dev/null 2>/dev/null 3>&-; printf \"cli:%s\\n\" \"\$?\" >&3 ) | (
                    exec 4<&0
                    printf \"%s\\n\" \"\$4\" | \"\$2/cmp\" -s - /dev/fd/4
                )
                printf \"cmp:%s\\n\" \"\$?\"
            " rusty-stack-schema "$1" "$safe_bin" "$2" "$3"
        ) || return 1
        [ "$statuses" = "cli:0
cmp:0" ]
    }
    guard_install() {
        [ "$#" -ge 2 ] && [ "$1" = install ] || return 1
        shift
        case ${HOME-} in
            /*) CDPATH= cd "$HOME" || return 1 ;;
            *) return 1 ;;
        esac
        # Match the exact checked absolute path when Rusty resolves its
        # install root. The CLI trims these variables before using them.
        managed_home=$HOME
        case $managed_home in /|*[[:cntrl:]]*|*[[:space:]]) return 1;; esac
        case $1 in
            --global) target=./.mlstack/global; shift ;;
            --env)
                [ "$#" -ge 2 ] || return 1
                safe_name "$2" || return 1
                target=./.mlstack/envs/$2
                shift 2
                ;;
            *) return 1 ;;
        esac
        [ "${1-}" = --reviewed-target ] || return 1
        shift
        advanced=no
        if [ "$#" -gt 0 ]; then
            guard_options "$@" || return 1
            advanced=yes
        fi
        # Rusty ensures these siblings even for a named environment.
        for dir in ./.mlstack ./.mlstack/global ./.mlstack/envs ./.mlstack/cache ./.mlstack/logs ./.mlstack/triton "$target" "$target/bin"; do
            safe_directory "$dir" || return 1
        done
        # The venv python itself may be a genuine generated symlink to its
        # base interpreter. Require the local venv config rather than banning
        # normal venvs or treating a random Python binary as an env.
        if [ -e "$target/bin/python" ] || [ -L "$target/bin/python" ]; then
            if [ ! -f "$target/pyvenv.cfg" ] || [ -L "$target/pyvenv.cfg" ] || [ ! -x "$target/bin/python" ]; then
                echo "An existing interpreter lacks a normal managed environment configuration." >&2
                return 1
            fi
        fi
    }
'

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
    scan|scan-experimental|verify|verify-enhanced|verify-build|benchmarks|run-benchmark|upgrade-check|install-options-schema|install-target-schema)
        cli=$(find_tool rusty-stack) || { echo "The Rusty Stack CLI was not found. Open Guided setup, then retry." >&2; exit 127; }
        case $verb in
            scan|scan-experimental)
                component_args "$@" || exit 64
                if [ "$verb" = scan-experimental ]; then set -- --include-experimental "$@"; fi
                set -- update --scan-only --json "$@" ;;
            verify) [ "$#" -eq 0 ] || exit 64; set -- verify --full --json ;;
            verify-enhanced) [ "$#" -eq 0 ] || exit 64; set -- verify --enhanced --json ;;
            verify-build) [ "$#" -eq 0 ] || exit 64; set -- verify --build --json ;;
            benchmarks) [ "$#" -eq 0 ] || exit 64; set -- bench --list ;;
            run-benchmark)
                [ "$#" -eq 1 ] || exit 64
                case $1 in
                    gpu-capability|memory-bandwidth|tensor-core|gemm) set -- bench "$1" --json ;;
                    *) exit 64 ;;
                esac ;;
            upgrade-check) [ "$#" -eq 0 ] || exit 64; set -- upgrade --dry-run ;;
            install-options-schema) [ "$#" -eq 0 ] || exit 64; set -- install --options-schema ;;
            install-target-schema) [ "$#" -eq 0 ] || exit 64; set -- install --target-schema ;;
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
            setup)
                [ "$#" -eq 0 ] || exit 64
                cli=$(find_tool cargo) || { echo "Install Rust and Cargo in your execution environment first." >&2; exit 127; }
                set -- install rusty-stack --locked ;;
            install|install-env|update)
                cli=$(find_tool rusty-stack) || { echo "Install the Rusty Stack CLI first." >&2; exit 127; }
                case $action in
                    install) set -- install --global "$@" ;;
                    install-env)
                        [ "$#" -ge 1 ] || exit 64
                        name=$1; shift
                        set -- install --env "$name" "$@" ;;
                    update) [ "$#" -gt 0 ] && component_args "$@" || exit 64; set -- update "$@" ;;
                esac ;;
            *) exit 64 ;;
        esac
        guard=no
        case $action in install|install-env)
            /bin/sh -c "$install_guard"' guard_install "$@"' rusty-stack-guard "$@" || exit 64
            guard=yes ;;
        esac
        # $1 is the vetted executable. Every selected ID remains a separate argv.
        # A console adapter without an actual TTY may not start a mutating action.
        # Once the installer status is printed, it belongs to the terminal, not to
        # the desktop's launcher status.
        hold="$install_guard"'
            [ -t 0 ] && [ -t 1 ] || { echo "No interactive terminal was attached. Run the command in your own terminal." >&2; exit 126; }
            guard=$1; cmd=$2; shift 2
            if [ "$guard" = yes ]; then
                # An inherited named env would otherwise override explicit
                # --global even after the installer sets its target Python.
                if ! guard_install "$@"; then
                    printf "\nRusty Stack did not start: unsafe managed environment destination. Press Enter to close.\n"
                    IFS= read -r unused || :
                    exit 126
                fi
                if ! install_schema_supported "$cmd" --target-schema RUSTY_INSTALL_TARGET/1; then
                    printf "\nRusty Stack did not start: the CLI could not confirm the reviewed target. Close this terminal and review again. Press Enter to close.\n"
                    IFS= read -r unused || :
                    exit 126
                fi
                if [ "$advanced" = yes ] && ! install_schema_supported "$cmd" --options-schema RUSTY_INSTALL_OPTIONS/1; then
                    printf "\nRusty Stack did not start: the CLI no longer supports the reviewed options. Close this terminal and review again. Press Enter to close.\n"
                    IFS= read -r unused || :
                    exit 126
                fi
                unset MLSTACK_ENV_NAME
                HOME=$managed_home MLSTACK_USER_HOME=$managed_home
                export HOME MLSTACK_USER_HOME
            fi
            # Do not pass a cached password or askpass selection from the GUI
            # process to an interactive host command.
            unset MLSTACK_SUDO_PASSWORD SUDO_ASKPASS
            "$cmd" "$@"; rc=$?
            printf "\nRusty Stack command exited with status %s. Press Enter to close.\n" "$rc"
            IFS= read -r unused || :
            exit 0
        '
        if [ "$platform" = windows ]; then exec /bin/sh -c "$hold" rusty-stack-terminal "$guard" "$cli" "$@"; fi
        term=$(terminal) || { echo "No compatible host terminal was found." >&2; exit 126; }
        terminal_exec "$term" /bin/sh -c "$hold" rusty-stack-terminal "$guard" "$cli" "$@"
        ;;
    *) echo "Unknown Rusty Stack desktop operation." >&2; exit 64 ;;
esac
