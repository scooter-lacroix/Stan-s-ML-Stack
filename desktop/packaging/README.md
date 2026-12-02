# Rusty Stack Desktop package workbench

Desktop packages use the application ID
`io.github.scooterlacroix.RustyStack`. Package builds are deliberately separate
from the project's existing CLI release workflow and do not publish to GitHub
Releases, a store, or Flathub.

| Platform | Native file | Install/launch smoke |
| --- | --- | --- |
| Windows x64 | `rusty-stack-desktop-windows-x64-setup.exe` | Run the unsigned NSIS setup as the existing user into a new temporary path, then run its installed executable. |
| Linux x86-64 | `rusty-stack-desktop-linux-x86_64.AppImage` | Extract the genuine bundle and run its generated `AppRun`, not the build-tree binary. |
| Linux x86-64 | `rusty-stack-desktop-linux-x86_64.flatpak` | Install the exported native Flatpak into the disposable runner; verify permissions and the host bridge, then run the installed app with its declared runtime. |

Every CI artifact contains the exact package and a SHA-256 sidecar. Packages
are uploaded only after smoke succeeds. A bounded process must return **42**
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
per-user installer registers shortcuts and uninstall information. WSL is not
required to open the app; its CLI/ML operations use the default Linux WSL
distribution after user setup.

### Linux: AppImage

Build on Ubuntu 22.04 to keep its glibc baseline, with WebKitGTK 4.1, GTK 3,
the normal Tauri Linux dependencies, Rust and Node 24. CI also installs Xvfb,
Xauth and a D-Bus session launcher. See [Tauri's AppImage guidance](https://v2.tauri.app/distribute/appimage/).
The bundle intentionally does not add the GStreamer media framework; the UI has
no media surfaces.

```bash
cd desktop
npm ci --ignore-scripts --no-audit --no-fund
APPIMAGE_EXTRACT_AND_RUN=1 npm run bundle:appimage
cd ..
bash desktop/packaging/verify-appimage.sh desktop/target/release/bundle/appimage/*.AppImage
```

After downloading a normal standalone artifact, restore its executable bit
(`chmod +x rusty-stack-desktop-linux-x86_64.AppImage`) if needed. The temporary
CI extraction does not require a FUSE mount.

### Linux: native Flatpak

The manifest declares GNOME Platform and SDK branch **51**, backed by
Freedesktop SDK **26.08**. The Rust extension branch is **26.08**. GNOME 49 is past its [upstream support window](https://release.gnome.org/calendar/); do not pin a new preview to an end-of-life runtime. The branches
receive supported runtime updates; CI logs the resolved commits and Rust and
WebKit toolchain versions. Use Flatpak Builder 1.4.2 or newer to support the
SDK's modern `appstreamcli compose`; the Flatpak CI job uses Ubuntu 24.04.
The package deliberately does not include or run an
AppImage inside a Flatpak. Compile under the GNOME SDK against WebKitGTK 4.1
and GTK 3, then export the native compiled executable from `/app/bin`.

```bash
flatpak remote-add --user --if-not-exists flathub https://flathub.org/repo/flathub.flatpakrepo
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

For optional stylesheet profiling, set `RUSTY_QA_CSS_ABLATIONS=1` on the local
native-ui invocation. A new test session after the ordinary screenshots and
matched controls repeats the fixed interaction workload on unmodified assets,
then with decorative artwork painting suppressed, then with the earlier
auto-fit/unstable-gutter behavior. These are independent temporary CSSOM
overrides, not product settings or a replacement for the default comparison.
