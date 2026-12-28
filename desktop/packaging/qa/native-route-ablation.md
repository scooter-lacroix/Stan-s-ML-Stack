# Prospective installed route-only / full typing diagnostic

This runs once on the existing ordinary native Linux QA runner after the
stock artifact upload, before the unchanged release gate. The same verified
AppImage is extracted again for a separate disposable private profile; no
second stock run, additional runner, Inspector, privilege or sandbox setting.

Four fresh groups, each with two four-cycle arms, in this order:

1. Product full, then route-only.
2. Minimal control route-only, then full.
3. Minimal control full, then route-only.
4. Product route-only, then full.

Both arms have the same two untimed warm navigation cycles and witness the
retained Overview/catalog roots (or stable minimal-control roots), unfiltered
unselected catalog, focus, scroll and calibrated points. Timed input uses the
existing owned persistent XTest helper. Full executes Components, type
`rocm`, clear, Overview; route-only executes only Components and Overview,
with empty type and clear slots. Actual minimum phase onset intervals are
85/80/25/110 ms, and actual host/browser cadence is checked individually
across both reverse orders and matching minimal-control arms. The existing
comparison contract accepts <=8 ms absolute difference, otherwise requires
both <=20 ms difference and ratio 0.8–1.25. No timed WebDriver poll, layout or
geometry read is introduced (the unchanged XTest owner guards still apply).

Record the exact rAF interval containing each trusted Components/Overview
arrival, and the two subsequent intervals, separately from the full-arm
clear event. Per-anchor summaries deduplicate interval indices; idle tails
are not pooled. Both reversible product arms must reproduce repeated slow
arrival windows (at least two of four events, with at most one in each
matched control) before prioritizing route reattachment. A repeated
full-only burst with quiet route-only arms prioritizes input/clear overlap.
All other outcomes are inconclusive; no retry or extra cycles in this run.

Admission requires the complete ordinary stock receipt, exact bundle and
mapped ABI receipts, same runner/viewport and matching actual owned renderer
confinement witnesses outside timing. Missing/cropped/unmatched evidence
refuses attribution. This is a diagnostic, not a physical presentation or
60-Hz acceptance claim. The ordinary frame and scroll report and stock
`frame-budget.mjs` release gate remain unchanged.
