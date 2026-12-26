# Optional, exact-head offscreen row rendering comparison (not a product change)

This is a materially different diagnostic from shell size/layout containment,
paint opacity controls, input delivery, or filter mutation attribution. It
does not modify the shipped UI, CSS, input workload, frame-budget gate or
ordinary rendering preferences. No diagnosis or speed claim is made from
source inspection or deterministic unit tests.

The currently supported normal hosted AppImage UI/Chromium jobs may run it
**only once** on an explicitly named same-repository PR head, via the existing
exact-head diagnostic convention:

    Compare offscreen rows at <full PR head SHA>.

No manual dispatch or repeated attempt is enabled. Native ordinary package
and frame receipts are saved before the optional diagnostic. The native
artifact contains the report and the separately retained pixel samples.
The quality job runs its sandboxed pinned Chromium smoke first; the optional
browser parity receipt and screenshots have a separate full-PR-head artifact.
A missing, failed or incomplete optional report is never a pass.

## Fixed, reversible candidate

The measured catalog fixture is the exact canonical manifest (22 rows at the
time of this source); no guessed size or fixed-height UI is introduced. For
each new disposable viewport the already-rendered unfiltered catalog is
checked for exact row identities, horizontal writing mode, no line border or
padding, and its actual fractional content block size. Only its inner
row-line (not the listitem separator, inspector, page or workbench) receives
the same-document existing app.css CSSOM rule:

- content-visibility: auto;
- contain-intrinsic-block-size: measured content height in CSS pixels.

Rules are restricted to validated canonical identifiers. Filtered, focused,
selected or expanded rows retain ordinary layout/paint. This is important for
the movable compact inspector, keyboard/AX focus and checkbox state. The
scoped CSS rules are restored by identity and the session closes even on
failure. The identical unfiltered geometry and exact scroll extent are
checked outside sampling before and after real route/filter lifecycle.
Unknown support, mismatched geometry, a viewport-visible skipped row, missing
actual skip witness (ordinary visibility true vs contentVisibilityAuto false),
or zero skipped rows is reported incomplete or ineffective. Computed 'auto'
alone is not proof of offscreen work being skipped.

This fixed fixture is not a proposed general production sizing contract.
Real application data changes, viewport/text changes, inspector geometry and
accessibility would need a new independently reviewed production design.

## Separate parity, before timing

Trusted row actions at exact 600, 790, 791, 1149, 1150 and 1600 CSS-pixel
viewport widths exercise native and Chromium keyboard traversal through all
ordered row buttons/checkboxes, an offscreen inspector with Enter/Escape
focus restoration, a selected row hidden by search then revealed still
selected, deselection, real wheel and visible-row movement, main focus and
route/reentry scroll reset. Both arms must agree on row identity, rendered
geometry, complete scroll extent and actual settled scroll positions. Raw
PNG screenshots (neutral, opened inspector and reentry) are decoded and
compared for exact equal RGB/RGBA pixels, not just matching PNG container
metadata. No screenshot, style query, process sample or parity read occurs
in a timed frame window.

Chromium also qualifies forced colors, reduced motion and a 200% document-root
text-size fixture, distinct from physical OS zoom. The actual Playwright
accessibility tree for the list and all visible role/name controls must agree;
the existing axe audit runs with candidate CSS active and after restoration.
The native WebDriver computed role/label API checks first and last visible
manifest-row controls in relevant states; if unavailable, accessibility
qualification is false rather than fabricated. Native full desktop
accessibility-tree and platform zoom remain separate from this browser
fixture. The existing ordinary smoke, package/UX and gate checks stay intact.

## Matched native rendering comparison

When the wide actual-geometry/feature parity succeeds, four fresh verified
native sessions exercise normal → offscreen and offscreen → normal (same
1600×960 fixture and stock 4+4 trusted navigation / 20 trusted inputs).
The optional comparator retains raw interval/event and phase data. It
requires complete event/clock coverage and the existing trusted-workload
witness, no memory sampling, actual offscreen skip before/after, and
same-viewport geometry. Actual corresponding driver phase intervals must
match within 8 ms or within both 20 ms and ratio 0.8–1.25, and total
workload-duration ratio 0.8–1.25. A mismatched cadence is descriptive-only,
never a directional result. No input schedules have been altered.

A native directional benefit is only reported if native parity including
sampled native role/label evidence qualifies and both reversed pairs are
observed, lower p95 and p99, no worsened maximum, no >34 ms candidate
interval. The browser report independently has to qualify before choosing
any later production approach. No relaxed stock thresholds: actual product
navigation and scrolling must each pass existing p95 AND p99 <=17ms and
no >34ms interval. rAF callback timing is not a physical presentation or
paint/compositor timer. No unsupported GPU, offscreen optimization or
release readiness is implied.
