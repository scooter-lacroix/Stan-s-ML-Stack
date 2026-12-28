# Optional installed WebKit Event Timing phase witness

This diagnostic is **not the 60-Hz gate**. It is one additional same-engine
product/minimal-control pair after the ordinary installed AppImage captures,
their upload, the unchanged frame gate, and the other existing job steps.
It never selects a different renderer, requests a new CI job or changes
confinement. A first ordinary owner same-repository PR #50 synchronization
can name the full successor SHA using the marker
`Measure WebKit event timing at <FULL HEAD SHA>.`
The existing `native-ui.sh` extraction, disposable home, D-Bus session,
Xvfb and native WebDriver path remain unchanged. The optional branch uses a
90-second outer deadline and a separate JSON artifact. A prewritten
incomplete receipt is retained until the final JSON is closed and renamed
atomically in the same directory; the staging filename is not uploaded.
An absent or unparsable receipt is also incomplete. No manual workflow
dispatch, privileged profiler, inspector, host sampling, screen capture,
shipping instrumentation or repeated fallback is introduced.

The exact stock evidence must identify the actual bundled WebKitGTK
**2.54.5** and the same AppImage SHA-256. An unsupported version or missing
standard `PerformanceObserver.supportedEntryTypes` event entry refuses the
diagnostic. No setting is toggled. The diagnostic records only bounded
numeric fields from standard `event` entries whose name is `input`,
with `durationThreshold:16`. The same existing four-cycle
`runNavigationTyping` and the ordinary rAF/event recorder source are used
in the fresh real product and existing minimal control; no memory sample,
host-correlation sample, new interaction, layout read during the timed
workload, or input variant is added. No entry target, typed contents,
interaction identifier, provider/host names, wall-clock origin, paths,
markup, screenshot, arbitrary timing label or exception text is uploaded.

## What this measurement can and cannot say

In the exact upstream WebKitGTK 2.54.5 source (tag commit
`0916716e063b4a878ca5fc898e97929308156899`):

- [PerformanceObserver.cpp:153–175](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/page/PerformanceObserver.cpp#L153-L175)
  describes the standard event entry availability; it does not expose
  Long Animation Frame or Long Task entries.
- [EventDispatcher.cpp:190–200](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/dom/EventDispatcher.cpp#L190-L200)
  requires an eligible trusted event; [EventNames.json:134](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/dom/EventNames.json#L134)
  includes input. [LocalDOMWindow.cpp:2709–2741](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/page/LocalDOMWindow.cpp#L2709-L2741)
  records start and processing boundaries;
  [2814–2837](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/page/LocalDOMWindow.cpp#L2814-L2837)
  finalizes the queued input duration at a rendering update.
- [Page.cpp:2248–2276](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/page/Page.cpp#L2248-L2276)
  performs initial layout before freezing the rAF clock.
  [2329–2337](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/page/Page.cpp#L2329-L2337)
  services rAF before another layout check, and
  [2399–2438](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/page/Page.cpp#L2399-L2438)
  updates layout/compositing layers before the Event Timing finalization
  step, which is **before painting**, not physical presentation.
- [PerformanceEventTiming.h:55–57](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/page/PerformanceEventTiming.h#L55-L57)
  establishes 8 ms rounding and the 16 ms minimum observation threshold.
  [Performance.cpp:337–375](https://github.com/WebKit/WebKit/blob/0916716e063b4a878ca5fc898e97929308156899/Source/WebCore/page/Performance.cpp#L337-L375)
  can omit short events. No missing entry implies zero processing or
  rendering cost.

The host analyzes only the fifth input (known clear) in each of the four
exact fixture cycles. It checks complete ordered events, bounded monotonic
rAF timestamps and frame coverage, a matching event timestamp within
one millisecond, and compatible processing/capture/post-dispatch bounds.
Both the preceding rAF stamp and its actual callback entry must precede
clear capture outside the clock slack. Every observed timing row, including
non-clear inputs, must have exactly one fixture owner; no two rows may
claim one input. Ambiguous or foreign ownership invalidates the surface.
If the timing threshold omits a clear entry, or a time falls at an
uncertain frame boundary, that cycle is incomplete. No entry is extrapolated.

The rounded endpoint is `startTime + duration`, a prepaint-update
finalization witness, with ±4 ms duration rounding and an additional
millisecond of conservative coarse-clock margin. When subtracting the
rAF clock, add another millisecond. Its entire conservative interval must
be strictly after the first rAF callback entry after the clear and before
the next rAF stamp; if either boundary overlaps, the update association is
incomplete. Report bounded elapsed ranges from first rAF entry to the
finalization and from the finalization to the subsequent rAF. These are
elapsed phase bounds, not exclusive JS, layout, painting, compositor,
GPU or CPU durations. Initial layout before rAF remains combined with
inter-update scheduling; actual paint and presentation remain unwitnessed.

The product must reproduce the established post-clear tail in at least
three of four qualified cycles (>17 ms) and the control must retain its
corresponding cadence (≤17 ms in at least three). Every clear cycle in both
surfaces needs unambiguous observed evidence before the pair is labeled
observed. Valid partial cycles are retained with incomplete status;
unsupported, absent, ambiguous, mismatched, refused or differently paced
samples do not establish a rendering phase or a speedup. The stock
`native-linux-ui.json`, its frame-budget thresholds, and ordinary artifacts
are separate and unchanged.

A repeatedly large lower bound after the clear's first rAF would justify
investigating the remaining rendering-update stages rather than guessing
at input dispatch or rebuilding Overview. Early prepaint completion
instead leaves the subsequent scheduling/pre-rAF rendering gap unresolved.
No CSS or product patch is authorized by this diagnostic alone.
