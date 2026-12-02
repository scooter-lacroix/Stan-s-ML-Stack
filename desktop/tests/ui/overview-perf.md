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
   the [historical `desktop/ui/atelier.svg`](https://github.com/scooter-lacroix/Stan-s-ML-Stack/blob/c16779e5e07d5bac2db1af964d969b5d871c1129/desktop/ui/atelier.svg) at 768 and 1536 pixels wide with a transparent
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

## Rejected static catalog card contour

A 2,746-byte local prepainted nine-slice closely matched the rounded card
contour in both Chromium and WebKit at 600, 1000 and 1600 CSS px, at DPR 1
and 2 (peak edge difference 14/255; forced colors identical). In interleaved
software WPE trials it improved navigation/filtering p95/p99 from 27/32 to
21/26 ms, but three >34 ms intervals remained in both. The WPE fixture is
not the shipping WebKitGTK, so we tested the actual package before accepting
the additional asset and palette coupling.

The [Ubuntu 26 packaged run](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/46874777120)
did not reproduce a clear gain: the diagnostic nine-slice references measured
p95/p99 37/64 then 32/38 ms; restoring the original CSS in the same session
gave 37/41 and 32/42 ms. The unmodified candidate itself measured 40/46 ms
and failed the unchanged navigation gate. We removed the image, kept the
original CSS borders and retained the findings rather than shipping extra
code on the strength of a browser fixture.

## One catalog parse, no inactive DOM cache

On the unchanged baseline `4233d57`, the installed WebKitGTK 2.54.3 app
still missed navigation timing: p95/p99 30/32 ms without concurrent sampling
versus 17/17 ms for the matched minimal control. Native wheel scrolling stayed
17/17 ms on both. The isolated profiling run never acquired its X11 window;
there is no paint or layout attribution from that run.

The new candidate serializes the existing 22 cards into the catalog shell
once at mount, rather than parsing a second time and replacing the mounted
list. A live manifest change still updates its rows. No cache survives
navigation. Four real catalog entries went from four shell + four separate
card parses to four shell parses. Chromium screenshot/markup/geometry
matched at 600, 1000 and 1600 CSS px and the same 343 nodes remained on
Overview after GC. Across three local paired tests, WPE median p95 was
unchanged (34 ms), median p99 improved 58 to 48 ms, but intervals above 34
ms went from seven to eight. These are repeatable structural savings, not a
release performance result. Use the actual packaged head's matched, trusted
input cadence gate to assess the shipping renderer, without relaxing it.
