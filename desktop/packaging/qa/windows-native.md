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
  The report separately says whether each window fits the virtual work
  area. Enumerate only the launched PID and accept only the exact visible
  `Rusty Stack` title; record other owned helper HWNDs separately. Record
  stable subsequent observations and early zero/below-minimum clients, but
  only count a nonzero client meeting its DPI-adjusted feasible minimum
  as usable. Any observed positive titled client outside its work area
  immediately fails, before stabilization or QA-side resizing. HWND sampling
  is not an optical presentation trace or assurance about sub-sampling
  intervals.
- **Cold and idle:** process-tree snapshots provide sampled working-set and
  private-commit bytes, not unique RSS/PSS. Matched-identity cumulative CPU
  deltas over five seconds express percent of one core; appeared/exited
  children are reported and excluded from the estimate. Cold startup starts
  at process spawn and ends at the WebView title observation; its snapshots
  and idle include the disposable debugging configuration.
- **Installed native product:** first observe **Windows (this PC)** in the
  owned target selector and the fresh **Ready to check this PC** status
  without sending input. The native catalog must not expose the canonical
  WSL checkboxes. After the independent frame workload, physically invoke
  **Check this PC**, require completion, type and clear **rocm** using the
  owned search field, and verify it actually filters the unrelated cards.
  Open the exact Foundation (**AMD ROCm SDK**) and Core (**mpi4py (Microsoft
  MPI)**) install reviews, check each pinned publisher source and displayed
  scope, and send Escape without approving an install. Inspect the Gaming
  (**AMD NR Launcher**) recipe: verify its exact publisher source and the
  version-specific reason the pinned file is unavailable, with no install
  action. A fresh account's exact managed component store
  must remain absent; read-only pre/post fingerprints of the user and
  machine PATH must agree. Only those known directory presence bits and
  registry fingerprints are collected, not directory contents, actual
  PATH strings or broad system state. Owned process snapshots, if used,
  catch observed WSL children but do not exclude an unsampled transient
  process. The feature check does not run optional WSL, launch a nearby
  game, install or download a vendor payload, or verify AMD compute.
  The frame metrics remain a separate result: native search/consent steps
  are not added to or scored as part of the original frame workload.
- **Compact native Guide (separate result):** after all timing, idle and
  native product observations, resize only the owned installed app to a
  roughly 600×480 Windows client in DIPs. The report requires actual physical
  `GetClientRect` dimensions, `ClientToScreen` origin, DPI and stable owned
  geometry. At the start of Guided setup, require distinct UIA controls for
  the native step title and initial explanation, the step picker, the
  execution target set to **Windows (this PC)**, and enabled **Continue**.
  Their bounds must all fit at once before any Guide content scrolling.
  Press Down on the exact focused compact step picker and require the
  second native step. Separately try **Pause guide → Resume guided setup**
  and verify the nondefault step in the same live WebView2 profile. These
  are navigation-only actions, not discovery, downloads or setup. The
  optional `compactGuide` record holds fixed status codes and client-relative
  bounds, not screenshots, screen locations, HWNDs, or UI text. A provider
  that fails to expose the necessary controls or geometry says unverified;
  observed clipping is a distinct diagnostic. Neither alters the existing native functional or frame gates. With an
  already connected owned debugger, `Page.getLayoutMetrics` can separately
  record the actual CSS layout viewport (no page script). Without it, the
  client size in Windows DIPs is not a CSS viewport certification. UIA
  bounds do not certify painted pixels, display scanout, or physical GPU.
- **Frame observation:** measure real native WebView
  `requestAnimationFrame` intervals during repeated navigation on a native
  window fully within the monitor work area. Retain raw samples, p50/p95/p99
  and max, plus interval counts above 16.67, 20 and 33.33 ms. These are
  scheduling intervals, not physical presentation or certification on actual
  GPU/display hardware. The test does not run WSL component installation.
- **Catalog scroll is a separate functional check.** After frame sampling,
  the stock UIA helper enters the owned installed Catalog, sends real scroll
  keys while its HWND is foreground, and witnesses movement using a named
  control's accessible geometry. The receipt contains a bounded observation
  or a fixed reason why it could not be verified. It does not affect frame
  timing or imply an OS presentation rate.
- **Presentation not measured:** ordinary qualification does not download or
  run a collector. The earlier tool uses [shared Windows graphics providers](https://github.com/GameTechDev/PresentMon/blob/v2.6.0/PresentData/PresentMonTraceSession.cpp#L816-L869), and its [real-time startup](https://github.com/GameTechDev/PresentMon/blob/v2.6.0/PresentMon/MainThread.cpp#L235-L255) may enable an already assigned privilege in the collector’s own token. Filtering its output by app PID does not make collection app-only. OS/compositor presentation, physical display scanout and
  physical GPU behavior remain unmeasured; the existing Windows timing gate
  checks WebView2 scheduling only. The offline reader can still assess
  previously captured receipts against their original evidence thresholds.
- **Incomplete CDP probe:** if WebView2 debugging is refused, capture
  foreground-verified, window-only screenshots and idle/geometry with native
  Win32. Windows PowerShell's stock UI Automation checks accessible nav focus,
  headings, and the live ROCm catalog control; actual Win32 Tab/Enter input is
  sent only while the owned window is foreground. Retain proof for each
  route/size. With a valid first HWND, six native captures, verified native
  keys/routes at both sizes and actual idle counters, the functional step
  can pass independently of CDP. Real view or DOM failures are not treated
  as unavailable debugging.
- **Local timing when CDP and ETW are unavailable:** use the same installed
  app’s normal **Checks → Measure frame timing → Start 8-second capture**
  controls. It independently verifies and sends one physical-equivalent
  click to the actual Measure button. It then checks for the app’s exact
  module-load failure message or a fresh Start button. A real keyboard
  Enter arms only from the visible, enabled Start button after the app
  itself transfers focus. No synthetic invocation, focus repair or second
  activation substitutes for this check. The stock UI Automation helper
  verifies the owned foreground HWND and uses a hybrid pointer/keyboard workload for eight alternating
  Components/Overview pairs. In each turn a physical-equivalent click gives
  focus to the current route’s rail link without navigating. Win32 and UI
  Automation both verify the click hits that exact unobscured owned link;
  the old heading must stay the same. One native Tab or Shift+Tab reaches
  the next rail link; Enter really activates it. The helper verifies the
  newly focused link and the newly visible heading independently. It
  measures the largest fitting real viewport so compact document scrolling
  does not put the rail offscreen during capture, and records the actual
  dimensions and DPI. Separate functional QA still tests keyboard-only
  navigation and layouts at minimum and large sizes. After natural completion, it opens
  **Show frame timing JSON** and reads the readonly field through UI
  Automation's readonly ValuePattern or TextPattern whole document, requiring
  two identical bounded reads of complete JSON with a capture ID and raw
  arrays. Hosted Windows truncated ValuePattern at 10,000 characters; a
  clipped response only corroborates the original prefix. If the full
  readonly transport still fails and the same capture ID and prefix are known,
  the helper can open **Read report in parts**. It reads the two explicitly
  named readonly editors (part metadata and JSON text) and verifies the capture
  ID, part order, exact UTF-8 byte length and SHA-256. The
  driver recomputes that digest before scoring the unchanged raw report. It
  never paginates around contradictory, writable, or corrupt data, and never
  arms another capture. If an ordinary read already completed and has more
  than one part, the helper records that read's end time first. It then opens
  the same capture in the visible parts view and independently verifies its
  exact bytes and digest for accessibility QA. The artifact records the
  timing transport, multipart result and verified part count separately; a
  parts UX failure does not retroactively change the timing sample. No
  clipboard or other field is used. The test never
  changes debugger, OS, user privileges, registry or sandbox
  settings. The product records only on explicit request, keeps the receipt
  local to the current window, and never captures typed text. The driver
  uses one capture from its freshly created private profile, not an idle
  substitute or a retry. Before and after, it verifies that the same owned
  WebView2 browser selected exactly that profile (or its EBWebView child)
  and created a fresh regular Local State file there. It checks only
  file metadata, never loads profile contents, does not inspect other
  profiles, and treats missing or unverifiable ownership as unverified.
  The gate requires an actual leading rAF and one that reaches the
  requested eight-second deadline inside the recorder's 250 ms completion
  grace; elapsed time or the watchdog alone is not a full sample. It aligns
  each actual route event to the external hybrid witness,
  rejects missing, obscured, off-target or unfocused activity, and recomputes the interval from
  raw timestamps before the first real key through the first frame after
  the final route arrival. It never uses the app's displayed percentiles
  as an authority. The downloadable report contains both independent
  timelines for audit. Before arm, failures include only known Checks/
  Overview/Components heading matches, known diagnostic status labels and
  named diagnostic control type/enabled/focus/visibility facts. If the real
  app remains foreground, try [PrintWindow with PW_CLIENTONLY](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-printwindow)
  on that exact HWND without restoring focus or capturing desktop pixels.
  If the composited client cannot be printed, retain the scoped UIA facts
  and report that the optional image is unavailable. A reported import
  failure remains a failure; it is not retried. After arm, failures
  preserve the scoped stage, turn, foreground and last known QA control
  plus completed turns, and may read
  the current readonly report after natural expiry if still foreground.
  It never re-arms or certifies a partial attempt. UIA observation and rAF timings do not prove
  physical presentation even on a physical host.
- **Release bar:** the Windows frame gate runs separately after uploading
  evidence. An attributable ETW trace takes precedence and uses 16.667 ms
  to sub-millisecond precision. Otherwise an eligible WebView rAF trace
  uses a 17 ms millisecond-reporting allowance. Both require p95 and p99
  within the respective slot and no interval over two slots; missed or
  unavailable timing remains red. Automated functionality, a working
  debugger, or a faster alternative witness does not waive a slow
  attributable measurement. Do not downgrade or reconfigure the Runtime
  for a pass.

References: [Microsoft's WebView2 ephemeral debugger documentation](https://learn.microsoft.com/en-us/microsoft-edge/web-platform/devtools-mcp-server),
[Win32 window geometry](https://learn.microsoft.com/en-us/windows/win32/winmsg/windows),
and [known hosted WebView2 restrictions](https://github.com/tauri-apps/wry/issues/1782).

The readonly API is documented in Microsoft's [UI Automation ValuePattern](https://learn.microsoft.com/en-us/dotnet/api/system.windows.automation.valuepattern?view=windowsdesktop-10.0), [TextPattern readonly attribute](https://learn.microsoft.com/en-us/dotnet/api/system.windows.automation.textpattern.isreadonlyattribute?view=windowsdesktop-10.0), and [TextPatternRange](https://learn.microsoft.com/en-us/dotnet/api/system.windows.automation.text.textpatternrange?view=netframework-4.8.1).

See Microsoft's [WebView2 browser and user-data-folder process model](https://learn.microsoft.com/en-us/microsoft-edge/webview2/concepts/process-model) for the ownership relationship checked by the Windows harness.

See Microsoft's [physical UI Automation click coordinates](https://learn.microsoft.com/en-us/dotnet/api/system.windows.automation.automationelement.getclickablepoint?view=netframework-4.8.1).

The installed build uses [Wry's matching WebView2 resource interception](https://docs.rs/crate/wry/0.58.2/source/src/webview2/mod.rs), and [Tauri's MIME mapping](https://docs.rs/crate/tauri-utils/2.11.0/source/src/mime_type.rs) includes `.mjs`. Source support does not prove an installed runtime loaded the requested diagnostic module. The native preparation witness distinguishes an untriggered control, ongoing loading, app-reported failure, and an exposed Start control.
