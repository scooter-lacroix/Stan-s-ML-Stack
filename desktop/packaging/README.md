# Rusty Stack Desktop package workbench

Desktop packages use the application ID
`io.github.scooterlacroix.RustyStack`. Package builds are deliberately separate
from the project's existing CLI release workflow and do not publish to GitHub
Releases, a store, or Flathub.

| Platform | Native file | Install/launch smoke |
| --- | --- | --- |
| Windows x64 | `rusty-stack-desktop-windows-x64-setup.exe` | Run the unsigned NSIS setup as the existing user into a new temporary path, then run its installed executable. |
| Linux x86-64 | `rusty-stack-desktop-linux-x86_64.AppImage` | Run the standalone bundle, extract and verify its actual mapped security-patched engine, then exercise the native UI and real host CLI. |
| Linux x86-64 | `rusty-stack-desktop-linux-x86_64.flatpak` | Install the exported native Flatpak into the disposable runner; verify permissions and the host bridge, then run the installed app with its declared runtime. |

Every package artifact contains the exact bytes and a SHA-256 sidecar. NSIS and
Flatpak package uploads require their own native smoke. The AppImage build
upload is a three-day internal **stage** with its vendor/ABI audit so
independent VMs can download those exact bytes. The normal AppImage artifact
is uploaded only after standalone native startup and the live mapped-engine
check. An artifact upload is not release approval if downstream native QA or
performance gates are red. A bounded process must return **42**
after startup and the first real frontend render send the bundled catalog
count back through Tauri IPC. A missing bundle, timeout, signal, startup error,
or exit 0 fails. Successful smoke does not imply GPU compatibility, driver
installation, or hardware performance certification.

## Reproduce builds

Commands assume a clean checkout and the platform's native tools. The package
version comes from `desktop/src-tauri/Cargo.toml`. GitHub Actions uses the
locked npm CLI, locked Cargo graph, and Rust 1.100.1 on build hosts. The native
Flatpak compiler comes from the pinned GNOME SDK's Rust extension (logged in
the build). See [Tauri's Linux prerequisites](https://v2.tauri.app/start/prerequisites/)
and [Tauri's installer settings](https://v2.tauri.app/distribute/windows-installer/).

### Windows: per-user NSIS

Use x64 Windows, Rust's `x86_64-pc-windows-msvc` toolchain with Microsoft's
Desktop development with C++ tools, and Node 24. The installer uses WebView2.
When the runtime is not already installed, the silent Microsoft bootstrapper
needs a connection during setup. A download is not used for frontend assets.
The unsigned installer can produce a Windows trust prompt and makes no
Authenticode or SmartScreen claims.

```powershell
cd desktop
npm ci --ignore-scripts --no-audit --no-fund
npm run bundle:nsis
cd ..
$installer = Get-ChildItem desktop/target/release/bundle/nsis -Filter '*-setup.exe'
./desktop/packaging/verify-nsis.ps1 -Installer $installer.FullName
```

Run the verification script on a disposable profile or VM: the genuine
per-user installer registers shortcuts and uninstall information. Native Windows is the default. The component manager performs real per-user installs without WSL; the existing Linux CLI runs only after choosing the separate WSL target. See [Windows setup](../WINDOWS.md) and [qualification and trust sources](windows-native-sources.md).

### Linux: AppImage

The AppImage preview candidate is built on official Debian 13 `trixie-slim`,
pinned to the platform digest in the workflow. It embeds WebKitGTK **4.1**
and JavaScriptCoreGTK from currently authenticated `trixie-security` indexes.
The security floor is the Debian-reviewed minimum in
`appimage-debian.sh` ([Debian's security package status](https://security-tracker.debian.org/tracker/source-package/webkit2gtk)).
Review the vendor's status whenever making a distributable candidate. Rebuild
and repeat launch/QA on current vendor packages after browser-engine fixes:
unlike the Flatpak runtime, the copied AppImage engine does not update itself.
GTK 3 and libsoup 3 are used; Qt and the optional GStreamer media bundle are not.

Use the official builder container from the workflow, a pinned Rust
toolchain, and Node 24. From the mounted checkout inside the builder:

```bash
bash desktop/packaging/appimage-debian.sh dist/debian-security-webkit.txt
cd desktop
npm ci --ignore-scripts --no-audit --no-fund
APPIMAGE_EXTRACT_AND_RUN=1 npm exec --offline -- tauri build --ci --bundles appimage \
  --config packaging/appimage-debian.conf.json -- --locked
```

Follow the workflow's extraction/audit step to generate `appimage-abi.json`.
It inventories the outer launcher and every ELF file in the unpacked payload
(including modules, subprocesses and aliases), required named `GLIBC_*` and
`GLIBCXX_*` versions and the maximum mandatory x86-64 GNU ISA level recorded
by ELF metadata. An unmarked object is not a CPU baseline certificate, and
metadata cannot substitute for a real target-host launch. The receipt ties
vendor build IDs and executable/read-only section hashes to the actual
copied engine, including the GPU helper from the same Debian package that
Tauri 2.13 does not include automatically. The final package discards
Tauri's blanket GTK `/usr` string replacement and restores the exact vendor
library before relocating only the Debian renderer-helper directory constant
to the isolated `./webkit-processes` directory. Host system bind paths and
the authentic `/usr/bin/bwrap` and `/usr/bin/xdg-dbus-proxy` paths do not
change. The final launcher needs both distro packages; it never substitutes
copies or changes machine sandbox policy. The GTK3 context enables the
sandbox before any view and adds only the package's verified canonical
helper directory as a read-only bind. The launcher replaces inherited loader
paths with the exact bundled library directory. Actual effective renderer
confinement is checked at native runtime, not assumed from setup alone.
Upstream WebKit's AppImage bubblewrap path does not place the separately
trusted network process in the same renderer sandbox.

Repack the initially built AppImage using `appimage-repack.sh` as in CI,
then audit only the final bytes. The official pinned appimagetool reuses the
original native runtime; only its normal internal payload checksum field
may change. The distributed SHA-256 covers the final whole package.

Two intentional runtime companions also carry Debian package and exact
payload identities. The matching `libgpg-error.so.0` provider stays with
bundled libgcrypt so an older host with the same SONAME cannot supply a
library lacking newer versioned symbols. The small vendor-neutral
`libGLESv2.so.2` frontend supports WebKit's dynamic load without packaging
a Mesa or NVIDIA driver, EGL implementation or GLVND dispatch core. The
system's GLVND dispatcher remains the provider. Native hosts check real
loader graphs, every mandatory versioned libgcrypt/GPG symbol and the GLES
frontend's required host GLVND exports. Both ordinary startup and a
separate eager-linkage startup have to complete; the second test doesn't
feed any UI performance measurements.
The VM checks both the standalone native renderer-to-Rust handshake and
the running app's mapped library paths/content, not just the builder's
`pkg-config` output.

The same builder generates `rusty-stack-desktop-linux-x86_64.third-party.tar.gz`
and its SHA-256 sidecar. Its manifest identifies the exact AppImage, records
Debian binary and source package versions, and distinguishes matched ELF
copies from unattributed entries. It includes the vendor copyright files and
the Debian common license texts. The AppImage embeds the common license texts
too, and the builder checks them byte-for-byte after extraction. The sidecar
is not the app's license, a complete software bill of materials, or a source
distribution. The native Flatpak instead uses the separately installed GNOME
runtime, whose commit is recorded by CI.

After downloading the candidate and its receipts, use an ordinary user on a
disposable host. Restore its execute bit and run the exact standalone bytes
with the normal no-FUSE fallback (this does not certify FUSE mounts):

```bash
chmod +x rusty-stack-desktop-linux-x86_64.AppImage
sha256sum -c rusty-stack-desktop-linux-x86_64.AppImage.sha256
bash desktop/packaging/verify-appimage-host.sh rusty-stack-desktop-linux-x86_64.AppImage \
  appimage-abi.json linux-engine-evidence
```

Compatibility is reported from actual runner results, not inferred from the
distribution's release date or its ELF requirements. On Ubuntu 26.04, the
exact Debian-built AppImage passed standalone launch and [ordinary renderer
confinement](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47180874276/job/144522698395)
with the host security policy unchanged. The standalone launch used the
AppImage runtime's built-in extract-and-run mode, not a FUSE mount. The
native interaction/performance
gate is separate; the host WebDriver version is logged separately from the
mapped AppImage engine version.

On Ubuntu 24.04, the [standalone check](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47180874276/job/144522698457)
resolved the audited loader graph for the same AppImage, but the host
bubblewrap failed to set up its UID map and WebKit could not start the
sandboxed D-Bus proxy. The separate [ordinary renderer check](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47180874276/job/144522698532)
also stopped without verifying renderer confinement. Both runner releases had
[Ubuntu's AppArmor user namespace restrictions](https://documentation.ubuntu.com/security/security-features/privilege-restriction/apparmor/#apparmor-unprivileged-user-namespace-restrictions)
enabled. Ubuntu 26.04 recorded the owned system bubblewrap helper under
an enforcing profile. Ubuntu 24.04 did not observe a helper label; the
failure is consistent with host namespace policy but does not identify
its exact denial rule. Extract-and-run had already been selected, so it
cannot fix this startup failure. Leave host and renderer protections
unchanged and use the [tested installed Flatpak on Ubuntu 24.04](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47180874276/job/144522650538).
Keep the AppImage checks independent; Flatpak uses a distinct renderer
launch path and is not a passing AppImage result.

The Ubuntu 22.04 AppImage at commit
[`472a728`](https://github.com/scooter-lacroix/Stan-s-ML-Stack/commit/472a728a569be35f4c104ecf87f2a64b2666d66b)
is engineering comparison only, not a preview or release asset.
Canonical [shipped 2.50.4 on Jammy](https://ubuntu.com/security/notices/USN-7957-1)
and [no longer builds later WebKitGTK for this series](https://ubuntu.com/security/CVE-2026-112626#notes).
The new AppImage does not advertise Jammy compatibility. Older Linux host
support has a separate installed GNOME 51 Flatpak check on Ubuntu 22.04.

### Linux: native Flatpak

The manifest declares GNOME Platform and SDK branch **51**, backed by
Freedesktop SDK **26.08**. The Rust extension branch is **26.08**. GNOME 49 is past its [upstream support window](https://release.gnome.org/calendar/); do not pin a new preview to an end-of-life runtime. The branches
receive supported runtime updates; CI logs the resolved commits and Rust and
WebKit toolchain versions. Use Flatpak Builder 1.4.2 or newer to support the
SDK's modern `appstreamcli compose`; the Flatpak CI job uses Ubuntu 24.04.
The package deliberately does not include or run an
AppImage inside a Flatpak. A separate Ubuntu 22.04 job downloads
the exact audited build artifact by ID, installs the current GNOME 51 runtime
from Flathub, installs the bundle as a user, and tests the live renderer and
host bridge with the older Flatpak client. Independent ordinary launch checks
verified kernel renderer confinement on both [Ubuntu 22.04](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47180874276/job/144522650300)
and [Ubuntu 24.04](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47180874276/job/144522650538).
Neither runner rebuilds the package or turns off its sandbox. Keep the host's
Flatpak up to date as well as the GNOME runtime; the runtime does not update
the system client ([Canonical Flatpak security notice](https://ubuntu.com/security/notices/USN-8741-1)).
Compile under the GNOME SDK against WebKitGTK 4.1 and GTK 3, then export the
native compiled executable from `/app/bin`.

```bash
flatpak remote-add --user --if-not-exists flathub https://dl.flathub.org/repo/flathub.flatpakrepo
flatpak install --user flathub org.gnome.Platform//51 org.gnome.Sdk//51 \
    org.freedesktop.Sdk.Extension.rust-stable//26.08
bash desktop/packaging/build-flatpak.sh dist
flatpak install --user --bundle dist/rusty-stack-desktop-linux-x86_64.flatpak
flatpak run io.github.scooterlacroix.RustyStack
```

On a distributor host, `cargo vendor --locked` fetches the exact lockfile
crates once and writes Cargo's registry replacement in a temporary source
tree. Only runtime inputs from Git HEAD go in that tree, not host outputs,
`node_modules`, Git credentials, or transient crates. For worktree-only
development builds, append `--working-tree` before the output directory
argument. The actual `flatpak-builder` invocation has downloads and updates
disabled and no network in its build sandbox, and runs Cargo with both
`--locked` and `--offline`. Runtime fetching before this build stage is
independent of the offline package compilation.

#### Runtime permissions and host seam

* Wayland with X11 as fallback; shared IPC supports X11's local shared memory.
* DRI allows WebKitGTK to make normal compositor use of the machine's graphics.
* A single session bus name, `org.freedesktop.Flatpak`, permits the app's native,
  static `flatpak-spawn --host` bridge; it is inherently a significant host
  permission. The renderer has no general shell or spawn plugin, no
  user-controlled command text, no local/remote server endpoints, and no
  broad D-Bus capabilities. The bridge is not a guarantee of host isolation
  if arbitrary code already runs in the app process.
* No direct network socket access, home/host filesystem mounts, unrestricted
  D-Bus, or direct hardware management. When the desktop asks the installed CLI
  to perform authorized work, that CLI runs as the real Linux host user and uses
  its normal terminal and privileges. The Flatpak itself does not install
  drivers or the Rusty Stack CLI at launch. If the bridge is unavailable, the
  app can show its bundled catalog and instructions; commands can be entered
  manually in the user's host terminal.

Reference: [Flatpak manifest and runtime permissions](https://docs.flatpak.org/en/latest/manifests.html)
and [Tauri's native Flatpak packaging guide](https://v2.tauri.app/distribute/flatpak/).

## Native Linux UI evidence

The separate `Packaged AppImage native UI and performance QA` job downloads the
exact AppImage that passed the package smoke by its immutable artifact ID and
checks the embedded SHA-256 sidecar. It runs the extracted AppRun under Xvfb
using a disposable XDG profile and the [official Tauri WebDriver path](https://v2.tauri.app/develop/tests/webdriver/).
It never swaps in the Chromium bridge fixture or a build-tree executable.

To repeat locally on a disposable Linux test host with Node 24, WebKitWebDriver,
`xdotool`, Xvfb/Xauth and D-Bus:

```sh
cargo install tauri-driver --locked --version 2.2.0
env -u GITHUB_INSTALLER_TOKEN cargo build --locked --manifest-path rusty-stack/Cargo.toml --bin rusty-stack
bash desktop/packaging/native-ui.sh dist/rusty-stack-desktop-linux-x86_64.AppImage \
    native-ui-evidence rusty-stack/target/debug/rusty-stack
```

The native job first runs the benign `bench --list` operation in the app with
the genuine CLI built from the checkout. An external test-only audit checks the
exact argv, host working directory, preservation of a sample ROCm setting, and
removal of AppRun's path injections before executing that CLI. It records both
the audit and the output that arrived in the installed UI. No workload or
installer runs.

The native job tests the 600, 1000 and 1600 px window widths, checks catalog
results from the live backend, sends physical-equivalent X11 keyboard events
to reach the guide, checks that desktop wheel scrolling stays inside the
workbench and resets on navigation while the compact viewport scrolls the
document, and captures Overview, Catalog and Guided Setup at each
width. WebKit's screenshot captures the actual content, not the window chrome.
The separate QA artifact contains the nine PNGs, process/timing JSON, and
driver/extraction logs. CPU uses Linux process ticks over a five-second idle
window with a startup/resize/input settling period. RSS and available PSS
include the measured app's descendant WebKit processes, not the X server or
the test driver. Peak values are sampled maxima, not a continuous allocation
measurement. Per-process tick deltas, active animations, Canvas/Video counts,
and JS-scheduled callback counts help separate renderer work from app polling.
Callback counts cover registrations during the sample, not timers scheduled
earlier. Standard paint entries cover initial page paint; they are not a
compositor trace.

The main workload uses the unmodified release app. Additional diagnostics use
that identical extracted binary and fully visible 1600×960 geometry: before
and after the screenshot workload, a separate fresh AppRun session driven to
actual `about:blank` and then a minimal dark document, and a live-backdrop A/B
control that restores the old 7 px blur only inside the disposable WebDriver
session. The old-blur variant repeats the same interactive frame workload.
Both styles run that workload once with frame timing alone and once with the
legacy peak-PSS sampling. The frame-only trace has no process-memory reads;
the paired legacy trace is retained because PSS reads can contend with the
renderer and because the peak is only sampled. Passive DOM event entry
timestamps report how much of the actual interaction the first 180 frames
cover. The recorder also reports intervals across the whole interaction and
counts those adjacent to native clicks, hash changes, and catalog input.
An equivalent sequence is executed against a minimal same-size WebKit
control document. Event adjacency is not proof of compositor paint causation.
A separate non-sticky diagnostic is observational only. No hardware or WebKit
acceleration switches are used.

After the unchanged navigation and blur traces, a fresh installed session
measures 32 alternating X11 wheel notches over a real catalog card in a
1200 × 640 window. The probe first confirms different catalog cards become visible
and the original card set returns on reverse input; the timed trace requires
trusted events, corresponding workbench motion in both directions, a fixed
document, and unchanged keyboard focus. Only rAF intervals overlapping
the actual wheel-to-movement windows count. The same binary also runs an
equally scrollable simple page for diagnostic comparison. Its numbers never
decide readiness; a missing product witness fails the release gate. Both the
product's navigation/typing and active wheel workloads must have p95 and p99
at most 17 ms and no interval over 34 ms, allowing integer-millisecond WebKit
precision. Counts above one and two exact theoretical 60 Hz intervals are
reported as additional coarse diagnostics.

This uses a software virtual display. Native WebKit frame intervals are
scheduling observations, not proof of physical compositor presentation,
GPU use, or sustained 60 fps on a low-end workstation.

For optional stylesheet profiling, enable `profile_paint` on a manual workflow
run, or set `RUSTY_QA_CSS_ABLATIONS=1` on the local native-ui invocation.
These extra sessions are off in normal PR runs. After the unmodified product
and matched-control measurements, compare individual header paint, hero
clipping/overlay, card contours and badge/icon contours in forward and
reverse order, bracketing the experiment with unmodified references. Each is
a temporary change in a disposable native test session, not an end-user
preference or an input to the acceptance gate.


### Optional isolated native WebKit marks

The standard layout, keyboard, scroll and frame-budget jobs remain authoritative. For a separate rendering diagnostic, a maintainer can select the **profile_webkit** dispatch input; for a same-repository draft PR, a checked line reading `- [x] Run isolated WebKit marks on the next revision (diagnostic only).` opts in on its next commit. Uncheck it after obtaining a trace. The probe runs only after normal native work. It launches the exact checksum-verified AppImage in a private PID/mount/network namespace with its own display and session bus and no host journal, system bus, workspace, home, credentials or GPU devices. It refuses to run Sysprof outside the verified namespace or with kernel sampling enabled. It does not disable the WebKit sandbox.

Only a small JSON summary with evidence status, trusted workload observations, and allowlisted native phase timings may be uploaded. Raw capture files remain private to the disposable namespace. A missing facility, absent attributable marks or failed isolation is a diagnostic limitation, not proof of a bottleneck or a passing release gate. This is still a virtual software-rendered host, not physical display certification.
