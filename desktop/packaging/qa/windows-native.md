# Installed Windows QA

Run on a disposable, interactive Windows x64 test host with WebView2 Runtime,
PowerShell 7 and Node 24. Use the NSIS artifact and its verified SHA-256:

```powershell
& ./desktop/packaging/verify-nsis.ps1 -Installer <artifact.exe> -NativeQaOutput windows-native-evidence
```

The verifier installs into a unique test directory and checks exit 42 before
this separate diagnostic launches that installed binary. The package job runs
the verifier **without** the QA option, so the installer and smoke stay
independent of hosted-desktop limitations.

The test-only Node driver passes WebView2 a fresh, unique user-data directory
and an ephemeral loopback debugging port via environment variables of the
single launched process. It looks only inside that directory and authenticates
the discovered browser endpoint against its `DevToolsActivePort` file before
selecting the one local app target. It neither persists a registry change nor
changes app source, runtime sandbox or other applications.

- **Layout and keyboard:** Win32 and WebView client/DPI geometry must agree
  at 600×480 and 1400×860. Capture the real WebView content of Overview,
  Catalog and Guided Setup at both sizes; verify the canonical live catalog,
  no horizontal layout overflow, and WebView focus/Tab/Enter navigation.
  The report separately says whether each window fits the virtual work area.
- **Cold and idle:** process-tree snapshots provide sampled working-set and
  private-commit bytes, not unique RSS/PSS. Matched-identity cumulative CPU
  deltas over five seconds express percent of one core; appeared/exited
  children are reported and excluded from the estimate. Cold startup starts
  at process spawn and ends at the WebView title observation; its snapshots
  and idle include the disposable debugging configuration.
- **Frame observation:** measure real native WebView
  `requestAnimationFrame` intervals during repeated navigation on a native
  window fully within the monitor work area. Retain raw samples, p50/p95/p99
  and max, plus interval counts above 16.67, 20 and 33.33 ms. These are
  scheduling intervals, not physical presentation or certification on actual
  GPU/display hardware. The test does not run WSL component installation.
- **Incomplete probe:** if WebView2 debugging is refused, try native Win32
  geometry/idle and window-only screenshot capture with foreground/visibility
  assertions. Save the actual evidence or the actual error. Keyboard/layout
  assertions and frame observation remain unverified, and the independent QA
  job stays failed. Do not downgrade or reconfigure the Runtime for a pass.

References: [Microsoft's WebView2 ephemeral debugger documentation](https://learn.microsoft.com/en-us/microsoft-edge/web-platform/devtools-mcp-server),
[Win32 window geometry](https://learn.microsoft.com/en-us/windows/win32/winmsg/windows),
and [known hosted WebView2 restrictions](https://github.com/tauri-apps/wry/issues/1782).
