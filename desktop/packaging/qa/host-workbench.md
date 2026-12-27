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

System checks displays the current command receipt, not a native benchmark
history. The existing four single-workload names can expose structured CLI
readings only when the outer and inner result agree and the fixed result
shape is usable. GPU properties are inventory; a reported runtime probe
is not a hardware support or readiness verdict. The memory test's
device read+write rate is shown as such; the legacy host-copy rate and
ratio are not link-bandwidth measurements and are not surfaced as metrics.
The matrix tests report nominal floating-point rates, not verified use
of tensor cores. Missing or failed readings and BF16/TF32 zero placeholders
are not measurements. The optional Guided setup link opens System checks
only while the existing CLI backend is connected; it never runs a workload.
The renderer fixture covers these shapes with synthetic readings. A
physical GPU result requires a separate genuine host workload.

The native bridge also projects the terminal result of the existing four
typed benchmark requests into an additive `benchmarkObservation` v1
field. Other checks and transport errors omit it. It retains complete
bounded canonical stdout-derived numeric readings, closed outcome states
and stream flags, but no free-form provider/device label, diagnostic text,
path, distribution name, or result hash. The source scope is only the
resolved transport kind. `bridgeCompleted` describes the direct bridge
exit and drained streams, including an explicitly truncated capture;
`workerCleanup: unconfirmed` and `cliIdentity: unverified` deliberately
state the unresolved descendant cleanup and ambient companion identity.
The field is a prospective native input boundary, not a durable archive,
verified hardware identity, additional benchmark, or new UI authority.

CLI setup previews `cargo install rusty-stack --locked`. It needs Cargo and
an interactive terminal, not an installed Rusty CLI. It installs the CLI,
not the stack. On WSL 2 an actionable plan names the exact default
distribution. Confirmation checks that the default remains the same and
launches with explicit `--distribution` argv. If the default changes, close
the dialog and prepare a new plan. This is name-based WSL selection, not a
transaction across Windows distribution registration changes. The shared
operation lease lasts until the terminal **launcher** receipt, not the end
of an independently detached installer.

For installing, a supported companion receives either `install --global
--reviewed-target` (the managed per-user default) or `install --env NAME
--reviewed-target`. The native preview and launch gate require the genuine
companion's read-only `install --target-schema` response
`RUSTY_INSTALL_TARGET/1`, and the actual terminal rechecks it. A
companion without target v1, including the current standalone desktop
source build, receives only that schema probe: the workbench shows the
after-review manual command without `--reviewed-target` or advanced
flags and does not open a terminal.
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
actual installed companion's options-v1 marker only after target v1
passes and only when explicit choices are reviewed. It checks both again
before handoff and inside the terminal. A missing target marker prevents
both the options probe and any installer launch. A missing options
marker prevents the advanced launch. If following the manual
instructions in your own terminal, select components and use
**Configuration** for the ONNX/vLLM rows; **n** continues without
saving and **s** explicitly saves editable CLI settings.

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

### CLI-reported observations notebook

On supported native Linux (x86_64) only, a terminal result from one of
these four explicitly requested benchmark checks can append one record to
an app-owned local `cli-reported-observations-v1` notebook. No new worker,
benchmark or command is started. Transport errors, cancellation and timeout
errors do not produce records; a terminal failed/unusable/unavailable result
retains only its closed status. Device inventory retains numeric properties,
not labels or duration. Valid fixed performance results retain only their
validated numeric workload readings. Every row is conspicuously labeled
**CLI identity unverified • helper cleanup not confirmed**. This is not
verified hardware, inference-tuning history, a comparison or replay tool.

The existing app-local parent must already exist and be safely owned. The
notebook creates only its own bounded private directory/record, never a
missing external ancestor. Reads create nothing. At most 128 correctly named
records are admitted; malformed named files count toward capacity and are
excluded on read without repair or deletion. Records are limited to 8 KiB,
pages at eight entries, and scans at 256 names. Same-directory no-replace
publication, file and directory sync, held path checks and a separate writer
lease distinguish saved, full, not-saved and unconfirmed publication. WSL and
Flatpak are not storage targets. The Checks disclosure reads only on explicit
Load/Refresh/Older; historical records cannot start a check or apply settings.

## Local genuine CLI receipt

From the exact reviewed checkout:

```sh
cargo build --locked --manifest-path rusty-stack/Cargo.toml --bin rusty-stack
python3 -I -B desktop/packaging/qa/host-workbench-cli.py rusty-stack/target/debug/rusty-stack --install-options-mode new
# With an older genuine companion, use --install-options-mode legacy.
# Only with a locally prebuilt, owner-approved target-v1 companion:
# python3 -I -B desktop/packaging/qa/host-workbench-cli.py /path/to/combined/rusty-stack --target-mode combined --install-options-mode new
```

The fixture uses fresh private HOME directories and the actual immutable
dispatcher. It records the genuine companion version and SHA-256, invokes
the real selected GPU capability benchmark (no GPU is a valid honest
result), and compares real core, enhanced and build JSON item inventories
and computed exit codes. A benign fixture marker proves enhanced reads
the chosen HOME. The same-source companion must stop before bootstrap
in the local pseudo-terminal: options capability alone is not target
attestation. The explicitly approved combined companion must reach
the requested named target. An intentionally failing isolated Python
bootstrap captures the exact destination and stops before creation.
No component, named venv, service, or system installation is performed. This is not proof WSL or Flatpak ran, nor authorization to run
a real network/bootstrap install.

## Packaged acceptance (separate receipts)

1. Use the actual extracted, installed AppImage and the benign source-built
   CLI under a disposable user HOME. Verify the workbench performs the
   genuine benchmark and enhanced check, with raw JSON and exit statuses
   matching the local fixture. Verify Cancel/progress and that a terminal
   request cannot start before confirmation.
2. Verify distinct manual-only named and managed-global commands when
   the companion lacks target v1, and prove no terminal handoff. Only a
   separately approved combined binary can qualify the confirmed
   named target and controlled bootstrap. Invalid names, altered roots
   and alternate flags must not start it. Uninstall and reinstall
   remain manual-only, with no desktop-launched privilege prompts.
   See [installed Linux qualification](host-installed-operations.md)
   for separate exact AppImage and Flatpak receipts.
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
