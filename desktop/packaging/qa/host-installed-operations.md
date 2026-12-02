# Opt-in installed Linux workstation qualification

The independent `linux-installed-host-operations` workflow matrix is
default-off. An owner can select `qualify_installed_host_operations` when
dispatching the workflow, or on a same-repository, owner-authored pull
request include the exact current head in:

```text
Qualify installed host operations at FULL_HEAD_SHA.
```

The PR marker only applies to its first run attempt and that exact head.
The job consumes ordinary package artifacts; it publishes no executable,
private resources or screenshots. Only short-lived bounded receipts are
uploaded. This is not a cadence or renderer-confinement gate.

## Same-source desktop package and companion

The hosted lane checks out the workflow SHA, the same source used to
produce the consumed AppImage or Flatpak artifact, and builds its genuine
CLI with `cargo build --locked`. It does not fetch, merge or use a CLI
build from another branch. To run the same lane on an ordinary local
test account, supply that source revision, its unused report path,
exact artifact and checksum sidecar, and the hash of its locked CLI:

```sh
/usr/bin/python3 -B desktop/packaging/qa/host-installed-operations.py \
  appimage /path/to/rusty-stack-desktop-linux-x86_64.AppImage \
  /path/to/source-built/rusty-stack CLI_SHA256 /path/to/new/receipt.json \
  --package-source PACKAGE_COMMIT
```

For `flatpak`, use an explicitly private, ordinary user deployment.
Create a fresh 0700 directory for `XDG_DATA_HOME` and install the .flatpak
artifact and its matching GNOME runtime there, with private HOME/config/cache.
Pass the same data directory with `--flatpak-data-home /path/to/private/data`.
This is not the account's usual Flatpak installation. The verifier opens
the installed application and verifies its deployed commit against the
artifact. The same-bus ordinary bridge confirms its host command sees
exactly the fixture HOME and CARGO_HOME before the actual app launches.
There is no Flatpak sandbox override or fallback to the usual user
HOME. Per-run app `--env` values are not host broker values; the private
D-Bus session is started with the intended host environment, under the
private display.

The driver uses dedicated Xvfb (no TCP), private D-Bus and a fresh Xauth
cookie. It identifies the exact packaged process, native window and
standard AT-SPI application; it brings controls into view and sends
real XTest input. No WebDriver, renderer injection, mock Tauri command,
debug policy or global user desktop is involved.

Core, enhanced and build verification plus GPU capability benchmark
must display the real CLI results and exit codes. Enhanced verification
must see its harmless marker in the disposable HOME. A proven
hardware-unavailable benchmark is an exercised operation, not a GPU pass.

The current same-source desktop companion can report options v1, but
does **not** implement target v1. The installed test reviews a genuinely
typed named target once with ordinary defaults, then with real
ONNX/vLLM choices. Each invokes exactly `rusty-stack install --target-schema`
and must observe the genuine unknown-argument response. Both reviews
show the canonical plain named command and “Manual install with this
CLI”, with Close only. No options probe, terminal handoff, installation,
environment or persisted settings is permitted. The test does not run
the manual command for the user. A separate shell proof covers the
options marker and verifies a target failure precedes bootstrap.

## Optional combined proof, local only

Only after the owner approves those sources, supply a **prebuilt**
companion from a locally reviewed source that includes both the actual
reviewed-target implementation and the desktop's advanced options. No
test fetches or merges branches, builds a different companion in CI,
synthesizes a marker or publishes an executable. Record that companion
source commit and the SHA-256 of its real executable. The local operator
is responsible for establishing source-to-binary identity first:

```sh
/usr/bin/python3 -B desktop/packaging/qa/host-installed-operations.py \
  appimage /path/to/exact-desktop.AppImage \
  /path/to/locally-built/combined/rusty-stack COMBINED_CLI_SHA256 /path/to/new/receipt.json \
  --package-source PACKAGE_COMMIT --mode combined --companion-source COMBINED_COMMIT
```

The reviewed combined companion has an enhanced inventory of 24 items
with FreeToken, rather than the standalone desktop CLI's 23. Both
preserve the core (6) and build (9) inventories and the benchmark check.

The positive lane selects MIGraphX wheel 1.27.1, explicit vLLM lag 0
and minimum release age 30 days in each reviewed plan. It checks the
exact displayed argv with `--reviewed-target` after the named
destination and before the optional flags. Cancel stays nonmutating.
After a fresh review and approval it observes both genuine marker
queries at the native prelaunch gate and again inside a real terminal.
The actual exact reviewed CLI then reaches the isolated named Python
bootstrap. The reviewed CLI clears inherited Python overrides; only
a fixture `python3` is on PATH. It records precisely
`-m venv --without-pip EXACT_PRIVATE_DESTINATION` and intentionally fails, proving the destination
without creating the environment, installing any component,
or writing installer settings. This does not prove that component
settings after bootstrap were applied.

Receipts distinguish same-source manual-only verification from combined
positive terminal qualification, and record separate package/source
identities. Unverified results also name a finite stage and error
category; they never expose subprocess output, D-Bus arguments, window
content, private paths or exception messages. Both actual packages must produce their own `verified`
receipt. Shell/unit tests do not establish installed-package behavior.
