# Linux and WSL workbench action qualification

The existing host dispatcher is used on Linux, through Flatpak's owned
host bridge, and in the explicitly selected default WSL 2 distribution.
The renderer provides only the typed request below. The desktop does not
accept a program, path, shell snippet, package-manager options, or sudo
credentials. Every runnable terminal action uses the typed plan/confirmation
pair; no separate terminal command remains in the webview permissions.

| Typed check | Actual Rusty Stack CLI arguments |
|---|---|
| Verify: core, enhanced, build | `verify --full --json`, `verify --enhanced --json`, `verify --build --json` |
| Selected benchmark | `bench NAME --json`; only `gpu-capability`, `memory-bandwidth`, `tensor-core`, `gemm` |
| Scan updates | `update --scan-only --json [known component IDs]`; optional explicit `--include-experimental` |
| Check CLI upgrade | `upgrade --dry-run` |

Core is called `full` in the CLI JSON. Build verification reports
components that need attention; it does not compile them. Failure to
detect dependencies or a compatible GPU is genuine output, not a
desktop failure to invoke the CLI. The wrapper preserves CLI exit code,
bounded stdout and stderr, cancellation, and timeout. Update scans and
upgrade checks may read remote release/manifest metadata when invoked;
they never apply changes. Wider CLI benchmarks are not selectable here,
and those that can directly provision packages or fetch models are not
included. The CLI may make its normal local logs/cache entries.

CLI setup previews `cargo install rusty-stack --locked`. It needs Cargo and
an interactive terminal, not an installed Rusty CLI. It installs the CLI,
not the stack. On WSL 2 an actionable plan names the exact default
distribution. Confirmation checks that the default remains the same and
launches with explicit `--distribution` argv. If the default changes, close
the dialog and prepare a new plan. This is name-based WSL selection, not a
transaction across Windows distribution registration changes. The shared
operation lease lasts until the terminal **launcher** receipt, not the end
of an independently detached installer.

For installing, the confirmed terminal receives either `install --global`
(the unchanged managed per-user default) or `install --env NAME`.
Names are 1–64 ASCII characters, start with a letter/digit, then use
letters, digits, underscore, or hyphen. `global` is reserved. The shell
rechecks the fixed managed directories before dispatch and again inside
the interactive terminal. Redirected or malformed managed roots are
refused; this is not atomic against unrelated concurrent mutations by
the account or a substitute for the upstream installer's own validation.
The tested genuine CLI resolves `MLSTACK_USER_HOME` ahead of `HOME` and a
stale `MLSTACK_ENV_NAME` ahead of default Python, so the dispatcher pins
the already validated host HOME and clears the stale named selection for
either explicit install. A named Python environment is not a guarantee
that all selected component dependencies are limited to Python. The
terminal may run the genuine CLI's interactive prompts; the desktop
does not run sudo or forward GUI-inherited password/askpass values.

### Advanced installer choices

The optional reviewed choices are per-interactive-installation hints. They
are applied after the installed CLI loads its preferences and remain
editable in its Configuration screen. Omitting a choice keeps the CLI's
current preference; an explicit zero or the MIGraphX `default` pin is a
genuine different choice. Saving from the terminal preserves the current
on-disk values of explicitly reviewed fields and saves only other choices
normally. A normal first launch can still create the CLI's default config.

| Option | Scope |
|---|---|
| ONNX method | `migraphx` uses the PyPI MIGraphX wheel; `prebuilt` selects the legacy unpinned PyPI ROCm wheel (ROCm ABI can differ); `source` compiles against installed ROCm and takes longer. |
| ONNX wheel pin | Explicit MIGraphX only: bundled default (currently 1.27.1), 1.27.1, or legacy 1.25.0. A published wheel is not a guarantee for a local Python/ROCm combination. |
| vLLM release lag and age | Source selection only: skip 0–5 newest releases, and require age 0, 7, 14, 30, 60 or 90 days as preferred. Incomplete metadata or no qualifying release can use the CLI's own pinned fallback. |

These choices do not modify package/Python backend policy, force-reinstall,
batch, permissions, sudo, or component selection. The desktop checks the
actual installed companion's exact read-only capability string only when
explicit choices are reviewed, then checks again in the actual terminal
before invoking install. If the companion cannot prove support, no
advanced installation runs. For a legacy companion, keep installer
defaults in Desktop; select components, enter **Configuration** in the
terminal, use the ONNX/vLLM rows, and press **n** to continue without
saving. **s** explicitly persists editable settings in the CLI.

A selected update opens the real interactive `update ID [ID ...]`.
The desktop confirmation never replaces the CLI update choice; there is
no `--all-safe`, unattended option, or `--yes` in the terminal requests.
The terminal launcher receipt only acknowledges an observed launcher
outcome; installation results remain in the terminal.

Uninstall and reinstall return **manual-only impact previews**. The
pinned uninstall's normal message is a notice, not an interactive
confirmation. Even `--keep-rocm` can request privileged cleanup, and it
targets pip packages of the canonical interpreter as well as Rusty shell
files and registry. The pinned combined reinstall opts into unattended
uninstall internally. The desktop therefore never launches either command,
even when its request says confirmed. The preview preserves ROCm and
avoids purging the entire managed directory, notes the risk, and points to
separate explicit uninstall and install steps for someone choosing to do
that work in their own terminal after reviewing/backing up the target.

## Local genuine CLI receipt

From the exact reviewed checkout:

```sh
cargo build --locked --manifest-path rusty-stack/Cargo.toml --bin rusty-stack
python3 -I -B desktop/packaging/qa/host-workbench-cli.py rusty-stack/target/debug/rusty-stack --install-options-mode new
# Use --install-options-mode legacy with an older build to prove it refuses advanced execution.
```

The fixture uses fresh private HOME directories and the actual immutable
dispatcher. It records the genuine companion version and SHA-256, invokes
the real selected GPU capability benchmark (no GPU is a valid honest
result), and compares real core, enhanced and build JSON item inventories
and computed exit codes. A benign fixture marker proves enhanced reads
the chosen HOME. In a local pseudo-terminal, the genuine CLI must reach
the requested named target, but an intentionally failing isolated Python
bootstrap records the exact requested venv destination and prevents
creation. No component, named venv, service, or system installation is
performed. This is not proof WSL or Flatpak ran, nor authorization to run
a real network/bootstrap install.

## Packaged acceptance (separate receipts)

1. Use the actual extracted, installed AppImage and the benign source-built
   CLI under a disposable user HOME. Verify the workbench performs the
   genuine benchmark and enhanced check, with raw JSON and exit statuses
   matching the local fixture. Verify Cancel/progress and that a terminal
   request cannot start before confirmation.
2. Confirm a fresh named plan and the managed-global plan show distinct
   exact commands. In a private pseudo-terminal against the same genuine
   companion, use the deterministic failing bootstrap above, assert the
   requested managed path and that no venv was created. Invalid names,
   altered roots and alternate CLI flags must not start it. Uninstall and
   reinstall must remain manual-only, with no launch button or privilege
   prompt spawned by the desktop.
3. Repeat the benign checks through the actual installed Flatpak host
   bridge and, separately, from the Windows EXE's explicitly selected
   existing test WSL 2 distribution. The user must provision the
   existing distribution/companion; do not provision a machine or create
   a real environment without separate approval. Record each target's
   package hash, actual test result, and supported terminal (if any). On a
   disposable Windows host with two eligible distributions, review in the
   first and change the OS default before confirmation: expect a refusal
   and no launch. Return to the selected test target, prepare a new plan,
   and verify the now-reviewed distro is the one opened.
4. Confirm a safe selected scan only builds a plan, and selected update
   stops at the genuine terminal confirmation without approving any
   mutation. Test the online upgrade check only in an explicitly opted-in
   network lane, and never proceed to replacement. If network/terminal/WSL
   isn't available, keep those results unverified rather than simulating
   a pass. Do not run removal for CI.
