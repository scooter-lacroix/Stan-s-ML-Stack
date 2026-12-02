# Desktop contrast spot audit

Axe correctly leaves gradient/background contrast for manual review. This audit
used the current frontend and the canonical catalog with the local IPC fixture
in Chromium 143.0.7499.4. At 600×480, 1000×700 and 1600×960 CSS px (DPR 1), it
sampled what was actually visible: Overview, catalog including the conflicting
selection, Checks including a diagnostic, and all four guide steps. The 43
normal-palette frames contain 1,738 measured enabled text fragments.

| Element | Worst observed ratio |
| --- | ---: |
| Hero eyebrow, heading, descriptive copy | 6.97, 14.42, 9.05 |
| Rail labels, current navigation text | 6.00, 13.44 |
| Badges, enabled primary CTA | 7.35, 7.62 |
| Guide body and controls, Checks notes and controls | 6.05, 8.20 |
| Catalog search hint | **3.70 → 5.61** |
| 18 normal-palette keyboard focus outlines | 10.68 |

The catalog placeholder was the one measured text failure: Chromium's
default `#757575` on the rendered field's `#1f1a23` is 3.70:1. An
explicit placeholder-only `var(--subtle)` foreground and full opacity
yield 5.61:1 using the existing muted palette. The placeholder retains
automatic forced colors. At 600 and 1600 CSS px, emulated forced-dark and
forced-light palettes supplied matching CanvasText, respectively white on
black and black on white. The system-colored search focus ring was visibly
present; this does not give a numeric guarantee for custom OS palettes.

Visual inspection of the focused wide hero, narrow guide, catalog conflict,
and both forced-color catalog states confirmed the sampled text was legible,
the genuine focus indicator visible, and navigation/action labels meaningful
without their accent colors. No decoration or disabled text was counted
towards the minimum. Non-text control boundaries, OS-native select popups,
arbitrary personal palettes, and every hover/window/platform combination
were not exhaustively audited; this is not blanket accessibility conformance.

## Reproduce

1. Use the production frontend under the [local smoke fixture](README.md).
   At each size, capture a settled viewport before and after masking text
   only with `-webkit-text-fill-color:transparent!important; text-shadow:none!important`
   on elements and their `::placeholder`. Keep layout, gradients, art, focus,
   and the scroll position unchanged. Sample top/middle/end where content
   scrolls, using the actual workbench scroll container at wide widths and
   document scrolling at narrow widths.
2. Record `Range.getClientRects()` for fully visible, unoccluded text-node
   fragments and the computed foreground, size, weight and opacity. Use the
   search input rectangle and pseudo-element computed foreground for the
   placeholder. Within each rectangle, diff the two PNGs to identify glyph
   coverage, then compare the **computed foreground** (not antialiased edge
   RGB) with the corresponding pixel of the inkless image. Keep the minimum
   unrounded result. For focus, pair the same viewport before/after keyboard
   focus; compare solid outline pixels against their corresponding unfocused
   pixels, not the CTA fill elsewhere.
3. Calculate relative sRGB luminance and contrast as specified in
   [WCAG 2.2 SC 1.4.3](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html)
   and [Technique G18](https://www.w3.org/WAI/WCAG22/Techniques/general/G18).
   Use 4.5:1 for normal text and 3:1 for large text (24 CSS px or at least
   18.67 CSS px and bold); assess the focus-control indicator separately
   using [SC 1.4.11](https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast.html).
   The browser smoke test checks the actual normal-palette placeholder
   colors and automatic system text color in both emulated forced palettes.

## Signal Desk follow-up

The redesigned Control room, observed inventory, Component library, compact
Guided setup, paired inference settings, and Preferences were reviewed in
Chromium 143 and WPE WebKit 26 with the committed 22-entry catalog and isolated
IPC fixtures. Normal palettes at 600×480, 1000×700 (Chromium), 1600×960, and
300×480 CSS px at DPR 2 had at least 6.19:1 in the sampled enabled text outside
the named environment field. Disabled controls were recorded separately.
Keyboard outlines were paired with an unfocused screenshot at the same scroll
position after real Tab input.

| Rendered state | Before → after |
| --- | ---: |
| WPE forced-dark enabled actions, including the connection control | 1.82 → 16.67 |
| WPE forced-light catalog selection text | 1.28 → 21.00 |
| WPE forced-light unchecked catalog box vs Canvas | 1.59 → 21.00 |
| Chromium named environment example | 3.86 → 6.91 |
| Named text field boundary vs outer page / inner fill, both engines | 1.71 → 3.57 / 1.56 → 3.25 |
| WPE keyboard outline around “View checked tools,” minimum | 1.02 → 11.45 |

To exercise the regressions in the app, run the browser smoke suite. In
System checks, choose the named installer environment but leave the textbox
empty. Verify the visible example and field boundary without preparing an
install. Verify the forced dark and light palettes separately: use the system
Canvas/CanvasText pair for the enabled primary actions and the catalog
selection summary. The native checkbox keeps its check mark; the system
CanvasText boundary marks it at rest and the distinct system Highlight
outline marks keyboard focus. From a structured verification result, open the inventory
disclosure and Tab to it; its keyboard outline must remain clear of the
visible native meter. Do not substitute simulated focus styles.

These are browser renderer receipts, not a claim about every platform or
arbitrary OS palettes. Chromium kept some forced text ink in the masking pass,
so those glyphs were visually/DOM reviewed rather than assigned ratios.
Native select popups, unexamined hover/error states, and the packaged Windows
system theme were not exhaustively tested.
