# Overview repaint investigation

The installed AppImage's software Xvfb/WebKitGTK trace associated Overview
reentry with longer frame intervals. Event adjacency is not proof that the
artwork caused the interval. This experiment isolated visual alternatives
without changing the production app, artwork or motion.

## Result

Use the original 4.2 KiB SVG and original scrim. A preliminary ordered run
appeared to favor the later variants but did not survive a balanced, warmed
rerun. On headless Playwright WebKit WPE 26.0 (Linux x64, AMD EPYC 9V74,
nine available logical CPUs), the warmed runs produced:

| Variant | Hashchange handler p95 | Forced layout p95 | Route entry to second rAF p50 / p95 / p99 |
| --- | ---: | ---: | ---: |
| Original SVG and full scrim | 2 ms | 4 ms | 45 / 72 / 85 ms |
| Original SVG and bounded scrim | 2 ms | 5 ms | 44 / 70 / 88 ms |
| Lossless raster plus full scrim | 2 ms | 3 ms | 43 / 67 / 93 ms |

The raster variants add about 306 KiB of encoded assets with no consistent
tail gain. Chromium headless also showed no consistent tail gain from
transform-free image positioning, paint containment, or retaining just the
image element across route changes. This is renderer diagnostic evidence,
not a bound on WebKitGTK, WebView2, physical presentation, or GPU usage.

The unshipped bounded scrim uses the original SVG and restricts the already
transparent 22% of the overlay. At 600, 1000 and 1600 CSS px, at DPR 1 and 2,
the maximum RGB channel difference over the whole hero screenshot was
1/255; no pixel differed by more. Geometry was unchanged. Visual near-
equivalence alone is not sufficient reason to add the CSS variant below.

## Repeat on an equivalent renderer

1. Serve the exact same Rusty Stack UI and canonical manifest in independent
   Playwright contexts; fixture only the local Tauri startup and probe
   return values, as in [the Chromium smoke test](smoke.mjs). Use 1600×960
   CSS pixels, DPR 1, and open Overview. No devtools or screenshots in the
   timed windows. Use headless WebKit for the renderer diagnostic or compare
   copies of the same packaged AppImage on the target WebKitGTK build for a
   native result. Keep runtime, configuration and input order equivalent.
2. Leave the reference CSS unchanged. In the bounded variant, add only this
   rule so that the width changes from the full hero to 78%, with gradient
   stops at the same physical positions. The narrow scrim was left alone.

   ```css
   @media (min-width: 521px) {
     .hero::before {
       left: 0;
       right: auto;
       width: 78%;
       background: linear-gradient(90deg, #251b23 0%, #271c25f0 33.333333%, #251a2373 61.538462%, transparent 100%);
     }
   }
   ```

   For an optional raster comparison, generate lossless WebP directly from
   `desktop/ui/atelier.svg` at 768 and 1536 pixels wide with a transparent
   background; replace only the decorative image source and add 1x/2x
   candidates. Preserve its rendered CSS size, empty alternative text and
   layout. No engine or compositing feature toggles are needed.
3. Warm ten Components→Overview cycles in each context. Sample blocks of
   25 cycles with the order A–B–C–C–B–A twice (100 cycles per variant). For
   each cycle, enter Components and wait for a frame, then set the Overview
   hash. Capture time at the start of `hashchange`; use a later listener to
   sample application handler duration, separately time a forced hero bounds
   read, and sample elapsed time at the second rAF. This is a synthetic
   layout/rAF diagnostic; it intentionally forces one layout read and does
   not measure physical frame presentation. Preserve raw samples and report
   p50/p95/p99, maximum, engine, viewport/DPR and host.
4. After timings, take equivalent hero crops at 600, 1000 and 1600 CSS px,
   at DPR 1 and 2, with decoded art and animations settled. Compare maximum
   RGB channel delta and visibly inspect the labels, dark gradient near the
   heading and thin chip traces. Do not replace a tested frame/visual
   regression with a higher threshold or by hiding a rendered element.

## Static catalog card contour

A later native diagnostic implicated the collection of soft card shapes rather
than the hero art alone. The catalog's noninteractive outer card panel now
uses one shared local 80×80 RGBA nine-slice. It still looks rounded: only the
implementation of the 17 px radius / 1 px outline / flat fill changes. Its
checkbox, text, semantic article, keyboard outline and responsive grid remain
independent controls. Forced-color modes retain the normal system border.

The PNG can be regenerated with Python/Pillow; the normal palette must match
`--line` and `--panel`. No runtime image or layout generator is included.

```python
from PIL import Image, ImageDraw
s = 16  # 2x master, 8x supersampling
im = Image.new("RGBA", (40*s, 40*s))
d = ImageDraw.Draw(im)
d.rounded_rectangle((0, 0, 40*s-1, 40*s-1), radius=17*s, fill="#362f39")
d.rounded_rectangle((s, s, 39*s-1, 39*s-1), radius=16*s, fill="#1a171d")
im.resize((80, 80), Image.Resampling.LANCZOS).save("panel-corner.png", optimize=True)
```

The 2,746-byte checked image SHA-256 is
`163a9ce82b9b48e7757d21ccbb3e1572a88a520c09cbec06f5e5cd5a45289a4d`.
A previous CSS `image-set` variant left the panel transparent on WebKit DPR 2
and was rejected. The single-file version preserved the layout, accessibility
snapshot, focus and checkbox outlines in Chromium and WebKit at 600 / 1000 /
1600 CSS pixels and DPR 1 / 2. Normal screenshot edge deltas reached 14/255
per channel in Chromium and 10/255 in WebKit; forced-color renders matched.
Eight reversed-order software WPE blocks (32 navigation/filter/clear cycles per
variant) gave p95/p99 **27/32 → 21/26 ms**; intervals above 34 ms stayed at
three. That motivates a genuine packaged comparison, not a native passthrough
or a claim about physical display timing. The native diagnostics reapply the
actual original CSS/disable the nine-slice after the unmodified product gate.
