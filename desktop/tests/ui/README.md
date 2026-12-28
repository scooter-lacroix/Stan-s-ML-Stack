# Frontend QA and performance

The packaged app uses these same frontend files directly. The browser suite runs
them with a synthetic, contract-compatible Tauri bridge. It derives the fixture
catalog from the repository's bundled manifest, serves assets only on loopback,
and makes no GitHub, external manifest, installer, or package-manager calls.
No fixture bridge, analytics, external font, remote visual asset, or timer loop
ships in the frontend. Only an explicitly launched package smoke test sends a single post-render
IPC call with the actual loaded catalog count. Normal startup skips that call.

## Reproduce the browser checks

Install QA dependencies into a disposable directory, not into the app:

```sh
qa_dir="$(mktemp -d)"
npm install --prefix "$qa_dir" --ignore-scripts --no-audit --no-fund --no-package-lock playwright@1.57.0 axe-core@4.10.3
node "$qa_dir/node_modules/playwright/cli.js" install --only-shell chromium
PLAYWRIGHT_MODULE="$qa_dir/node_modules/playwright" \
AXE_CORE="$qa_dir/node_modules/axe-core/axe.min.js" \
QA_OUTPUT="$qa_dir/screenshots" node desktop/tests/ui/smoke.mjs

# Timings: no axe script in the renderer during this measurement.
PLAYWRIGHT_MODULE="$qa_dir/node_modules/playwright" FRAME_SAMPLE=1 node desktop/tests/ui/smoke.mjs
```

Set `CHROMIUM_BIN` to a known compatible Chrome for Testing headless
executable if the Playwright downloads are blocked. The browser serves the test
page under a local, restrictive CSP (no inline script or style in the app), and
can optionally inject the test-only axe engine via Playwright's test setup.
The Chromium interaction/accessibility fixtures in the quality job require
the sandbox and never fall back to launching without it. On Linux,
`smoke.mjs` also verifies the owned first fixture page's renderers have
nested PID isolation and additional seccomp filters before driving the
keyboard. A host that cannot provide this evidence is not a passing smoke run.
The witness does not certify separate browser processes or the installed
AppImage, Flatpak, or WebView2 runtime.

The separate manual comparison `node desktop/tests/ui/catalog-perf.mjs <owned-baseline-ref>`
also requires Chromium's sandbox and verifies its own fixture renderer processes
on Linux before recording the alternating input blocks. Its output describes
event-handler timing and DOM edits, not native frame presentation.

## Implementation acceptance and coverage

| Area | Acceptance | Browser evidence |
| --- | --- | --- |
| Shell and responsiveness | One visible, named page heading. Five named destinations use a persistent top navigation on wide windows and a compact, wrapping header on small windows. No horizontal overflow, cropped actions, or obscured instructions. | 1920, 1440, 900, and 600 CSS px; 300 CSS px simulates the reflow available at 200% of the 600 px minimum. Full-page captures include wide and minimum launches, low-width overview, Flatpak walkthrough, selected catalog, and checks/results. |
| Design and readability | Dark workspace with red actions, purple technical accents, and gold guidance. Text and glyphs carry state independently of hue. Decoration is not announced. Glass is small and bounded; no ongoing decorative animation. | Visual inspection of overview, catalog, guide and check captures. Chromium assertions cover reduced-motion CSS, no animation at idle, and 300 px forced-color reflow. |
| Keyboard/accessibility | Tab reveals Skip and jumps to main; route changes focus content; labels, heading/landmark structure, visible focus, reflow; confirmation defaults to Cancel, Escape dismisses without side effects and returns focus. Check output and diagnostics can be reached by keyboard. | Playwright focus assertions and axe-core 4.10.3. Forced colors use system palette semantics. The exact destination landmark is named before it receives focus; keyboard Back, Forward, Skip and the next Tab are exercised in both host and native-Windows fixtures. |
| Component workflow | Show the bundled manifest without claiming installation state. Compose search and category filter. Keep selection when hidden by filters. Never pass unchecked IDs or free-form shell text to the bridge. | All 22 canonical entries, filtered catalog, selection/clear, exact terminal argument order, confirmation, launch failure and recovery. |
| Non-installing checks | Starting a check does not block navigation. Show pending work, cancel exactly that operation, distinguish failure from a valid report with missing tools, keep stdout and stderr separate, do not interpret truncated/unfamiliar output as complete. | Concurrent controls, navigation while scan is pending, cancellation, valid scan/verification results, missing tools, escaped malformed raw text, diagnostics, truncation, benchmark output, and no idle bridge traffic. |
| Beginner setup | Explain host vs WSL vs Flatpak, Cargo prerequisites, exact commands, no side effects until an explicit handoff. Skip, reopen, and resume a guide across reload. Progress in guide is not evidence of an installed stack. | Linux and Flatpak host guides, Windows-native by default, explicit Existing WSL 2, scoped persistence, manual commands for older companions, and separately confirmed handoff for a compatible companion. |
| No native connection | Display an actual status and scope; let user reconnect or read guide, do not invent results or entries. | Startup error/retry and no-bridge mode. |

At source `18657fe`, the complete Chromium fixture suite exercised 31 axe states without automated violations, including the selected catalog, observed inventory and real keyboard focus. That does not clear manual contrast review, OS-renderer behavior, physical devices or real installations. The [current action and evidence matrix](../../docs/signal-desk.md) lists the separate installed gates; [contrast measurement](contrast.md) explains how to sample actual rendered foreground and background.

### Component library filter announcements

The production-entry browser fixture uses trusted keyboard input starting at the
real Components route. It checks the one polite, atomic visible results status
on Linux, native Windows, and the separately consented WSL target. A result
count change writes once; unchanged counts do not write. The journey includes
nonzero and zero search, keyboard clear, and category changes. Rows and the
status stay mounted, and focus stays on the keyboard control. The result count
does not reuse the connection, action or selection announcers and does not
request host work. The separate message about hidden selections still works.

This verifies live-region semantics, DOM changes and keyboard navigation in the
fixture, not the words spoken on an installed screen reader. Separately qualify
the same path on installed packages with Orca/WebKitGTK and NVDA/WebView2,
including unchanged counts, zero/restore, category changes and an unrelated
connection/action announcement. Ordinary installed frame gates remain separate.

## Historical browser performance baseline

The measurements below were produced with the earlier visual design. They are not a current native frame rate or memory guarantee.

Chrome for Testing 143.0.7499.4 (headless), x86-64 Linux cloud container on
AMD EPYC 9V74, 1440 × 900, no axe injection:

* 150 rAF intervals, with synthetic hover in/out, route navigation, and catalog
  filter work: p50 16.7 ms, p95/p99/max 16.8 ms. Zero intervals above 20 ms,
  zero above 34 ms, and no reported Long Tasks.
* In separate 2.5 second intervals: no renderer JS or layout changes while
  idle, and no IPC or CSS animations at idle. Browser process-group CPU was
  0.00% of one core for a blank tab and 0.79% for the workspace; this short
  sample includes Chromium and CDP instrumentation noise. Process-group PSS
  141,505 → 180,042 KiB; renderer heap used 515,348 → 2,035,308 bytes. PSS includes
  Chromium, multiple Chromium child processes, asset caches, the app, and the
  fixture. It is not native app RSS and should not be used as an app budget.

A headless 60-Hz rAF clock does not certify consistent presentation at 60 fps
on real displays, WebView2, or WebKitGTK. Native acceptance remains a separate
measurement on a normal workstation and a representative slower integrated-GPU
host (including 60 Hz and 200% system scale where available):

1. Record machine, CPU/GPU, display refresh/scaling, compositor, OS and WebView
   build. Start a fresh installed app and record 30 seconds after it settles
   and a separate cold startup. Compare idle process-group CPU/PSS (or private
   working set), peak memory, compositor activity, and hardware GPU usage
   against an empty WebView on the same host. Include browser helpers. Do not
   count preloaded test instrumentation toward production footprint.
2. Record actual presentation/frame timestamps for repeated scroll, window
   resize, hover, tab focus, modal and catalog-filter interactions with native
   tooling (e.g. ETW/PresentMon and Windows Performance Analyzer for Windows,
   or the Linux compositor profiler and WebKit profiler). Report p50/p95/p99,
   maximum, distribution around 16.67 ms at 60 Hz, and dropped frames; rerun
   with reduced motion. Investigate recurrent spikes or elevated idle work
   instead of raising thresholds. Confirm compositor blur is not a sustained
   GPU workload.
3. While real checks finish, repeat the interaction trace and time check
   dispatch, receipt, cancellation, and view completion separately. Measure
   package-manager, WSL startup and download delays separately from response
   of the UI. Check timeout/error/cancellation paths and exact terminal
   behavior on native Linux, explicitly selected WSL 2 and Flatpak host handoff. Qualify native Windows components independently; no positive host-CLI result proves them. Review
   keyboard focus, screen reader, force-colors, resize and reduced motion
   from the installed app. Save screenshots showing the native result.

## Local frame diagnostics

From **Checks**, choose **Measure frame timing**, then **Start 8-second capture**.
Keep the app visible and focused. Pause briefly before the first action, then
switch views or edit the component filter; finish before the eight seconds
end. Return to **Checks** for the result or to cancel. Each start replaces the
previous capture in this window; closing/reloading the window removes it. No
data is written to disk, sent, or copied to an OS clipboard by the app.
The two local diagnostics modules load only when **Measure frame timing** is
activated, not at startup or on entering **Checks**. If the local assets cannot
load, reopen the desktop window; other checks remain available.

An interleaved Chromium and WPE WebKit resource comparison against the eager
implementation at `a20973b` measured 71,294 → 53,994 decoded JavaScript bytes
through startup and passive Checks (17,300 bytes avoided). Chromium also
observed 17,302 fewer UTF-16 code units parsed. Opting in loaded 73,822 bytes
total, 2,528 more than the eager implementation. These are resource and
parser counts rather than native startup duration, network traffic, or
process memory measurements.

**Show frame timing JSON** exposes a readonly multiline text field with the
accessible name **Frame timing JSON**. The raw receipt can also be inspected
through a standard accessibility value reader without developer tools. It
contains no typed text, component choices, hardware identifiers, or wall-clock
time. The ephemeral 24-hex capture ID identifies only this attempt.

- Schema v1 timestamps use the current WebView's monotonic clock, not Unix time.
  `frameTimestampsMs` preserves every actual callback timestamp. Duplicates or
  decreasing timestamps are kept but do not produce metrics.
- Completion requires a first frame no later than 250 ms after start and a
  real frame at or across the 8-second target end. The recorder waits at most
  250 ms beyond that end for the final callback and rechecks visibility and
  focus when closing. `coverage` records the target end, first/last actual
  timestamps, observed duration, and lead/trail gaps. The first-frame wait is
  not proof of a rendered frame. A complete capture reports `full`; partial
  exact intervals are preserved under `observed`, never substituted for
  whole-capture timing. This acquisition margin is not a frame performance
  budget.
- `events` records trusted view requests, observed app route arrivals, trusted
  component-filter edit counts, and coarse navigation-key categories only. A
  route arrival references a matching trusted request or has a null request
  ID. Window focus and main-landmark focus are separate evidence.
- `active` reports the first-to-last genuine action window and raw frame indices
  (inclusive). It includes the interval containing the first action and the
  first frame strictly after the last action or its matched arrival. Missing
  boundaries, mismatched routes, unfocused action records, or invalid clocks
  produce a reason instead of silently shortening the sample.
- The recorder has one active animation callback and one overall deadline,
  neither scheduled unless capture is requested. It stops on cancel, page hide,
  focus loss or exhaustion of 4,096 frames / 512 user-action records. Partial
  receipts are marked with the reason and aren't full measurements.
- This observes WebView scheduling only. It does not measure compositor display
  presentation, display refresh rate, or GPU frame pacing.

Run recorder boundary tests with `node --test desktop/tests/ui/frame-timing.test.mjs`.
The regular UI smoke covers no module fetch before opt-in, a delayed first
keyboard activation, no focus steal or stale open after navigation, a missing
module with usable checks, no duplicate reload, real keyboard events, route
pairing, absence of typed text and native IPC, readonly disclosure, visibility
cleanup, and typical/narrow results. Headless visibility coverage exercises the visibility
observer with a fixture; it does not claim OS minimize/restore coverage.
