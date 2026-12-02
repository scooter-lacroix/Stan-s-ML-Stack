# Opt-in installed Linux workstation qualification

The independent `linux-installed-host-operations` workflow matrix is
default-off. An owner can select `qualify_installed_host_operations` when
dispatching the workflow, or on a same-repository, owner-authored pull
request include the exact current head in:

```text
Qualify installed host operations at FULL_HEAD_SHA.
```

The PR marker only applies to its first run attempt and that exact head.
The job consumes ordinary package artifacts, and by itself publishes no
AppImage, Flatpak, executable, private resources or screenshots. Only
short-lived bounded scalar receipts are uploaded. It does not run as part
of the normal cadence or renderer-confinement gate.

Locally, build a matching desktop package and a genuine companion from
the same source with `cargo build --locked`. Supply the unused report
path, exact artifact plus checksum sidecar, and recorded companion hash:

```sh
/usr/bin/python3 -B desktop/packaging/qa/host-installed-operations.py \
  appimage /path/to/rusty-stack-desktop-linux-x86_64.AppImage \
  /path/to/source-built/rusty-stack SHA256 /path/to/new/receipt.json
```

For `flatpak` pass the actual .flatpak artifact and explicitly install
that artifact and its matching GNOME runtime in the disposable runner
first. The verifier opens the installed application, not a copied
executable, and checks its deployed commit against the artifact. It
preflights private host HOME/CARGO_HOME through the ordinary bridge. If
the supported bridge does not supply both, the check is unverified; it
does not grant broader sandbox permissions or use the normal user HOME.

The driver starts its own Xvfb with TCP disabled, private D-Bus and a
fresh Xauth cookie. It identifies the exact packaged app via owned process
ancestry, app executable, native X window ownership, and the same process
in standard AT-SPI. It locates the real accessible controls and uses XTest
mouse/key input for each operation; there is no WebDriver, renderer
injection, mock Tauri command, debug policy, or global user desktop.
AT-SPI scroll/focus may bring a control into view but does not activate it.
Missing accessibility, unknown controls, failure to prove ownership or
an unavailable terminal all fail without a verification claim.

A narrow companion audit preserves real CLI stdout and return code for
core, enhanced and build verification and the selected GPU capability
benchmark. Tests require actual parsed result headings/status, and require
that enhanced sees a harmless marker in the disposable HOME. A genuine
hardware-unavailable benchmark is a valid exercised operation with exit
code 1, not a claimed GPU pass.

The named fixture opens the Advanced installer settings disclosure via
native input and selects MIGraphX wheel 1.27.1, vLLM lag explicitly
zero, and a 30-day minimum. It sees the exact advanced command in each
review and requires a genuine, read-only `install --options-schema`
v1 response from the locked companion. Cancel leaves the install
unstarted. After a fresh review and real approval, the terminal must
recheck the same schema and then pass the exact reviewed arguments in a
real PTY. The deliberately failing Python bootstrap attests the private
named venv destination and stops before any environment, component, or
persistent installer settings are created. No package install, update or
upgrade network call, removal, or privilege change runs.

Receipt schema v2 records these separate observations; it does not
claim that the TUI applied any ONNX/vLLM component settings after
bootstrap. That configuration path and rejection with an older genuine
CLI are tested separately through the host-workbench fixture and CLI
unit tests. An incompatible marker or lost advanced argument cannot
produce a verified installed receipt.

The shell fixture and parser unit tests are not installed-package evidence.
Installed AppImage and Flatpak receipts are separate and must each say
`verified` after the complete real UI path. Lack of an artifact for the
integrated UI is a blocker, not a pass.
