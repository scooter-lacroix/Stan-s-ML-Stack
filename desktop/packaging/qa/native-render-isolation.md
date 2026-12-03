# Optional installed render isolation

```sh
RUSTY_QA_RENDER_ISOLATION=1 bash desktop/packaging/native-ui.sh \
  /path/to/Rusty-Stack.AppImage /path/to/fresh-evidence /path/to/real/rusty-stack
```

This writes a separate `native-linux-render-isolation.json` only after the
ordinary unmodified cadence, idle and native package receipts. It does not
change product CSS, workloads, thresholds or the acceptance result.

Eight fresh WebKit sessions use the **same verified AppImage and runner**.
The two blocks reverse condition order:

1. Normal → shell layout → ink muted → layout fence.
2. Layout fence → ink muted → shell layout → normal.

The new normal/shell pairs are adjacent and reuse the two existing normal
references, so the new case adds only two sessions. In the shell case, the
already loaded, exact same-document `app.css` CSSOM temporarily gets
`@media (min-width:791px){.workbench{contain:size layout}}`. This is layout
and size containment, **not** paint containment, a request for a GPU layer,
or a changed viewport. The named desktop grid, exact scroll pane and view
parentage, matching box sizes and scroll extents, and computed containment
must all be witnessed at Overview and Components before sampling. If the
Workspace redesign changes the relevant shell or route anatomy, do not
reuse these deltas; qualify the redesigned surface separately.

The muted case still sets opacity to zero on the fixed Overview panels and
Components list/inspector layout, not on the navigation, search input or
focus destination. Every sample requires four trusted route arrivals on each
route, twenty trusted input events, four real filter results and four cleared
catalogs. Only the layout fence makes synchronous geometry reads during the
workload; all shell geometry and confirmation reads happen off-sample.
The diagnostic removes its identified CSS rule objects, checks restoration
and closes the disposable session even if setup or observation fails. If
restoration or any condition cannot be verified, that trial is incomplete.
This is not a visual or accessibility pass for the muted condition.

The schema-version-2 report retains every trial and exposes `shellPairs`
separately. A pair only reports deltas when both of its own observations
qualify. The reported shell boxes are the shell, workbench and pane rectangles
(`x,y,width,height`), followed by the pane client width, client height and
scroll height. Pair deltas are **contained minus normal** for p95, p99 and max
active-workload WebKit rAF intervals. These are not first-180/padded values,
native layouts per frame, CPU profiles or physical presentation. Do not
pool unlike pairs, ignore spikes, or mark a timing gate green from this file.

Opacity can affect visibility culling, painting and compositing together; it
is not a paint/compositor timer. A post-event layout-dependent read can force
deferred style/layout or hit a cache, and can perturb frame timing. Coarse
timer zeros are not free work. No process memory sample is mixed into timing
or presently attributed to these pairs. No assertion here identifies GPU
execution, physical monitor refresh or installed package readiness.

No instrumentation lives in the shipping renderer. The optional recorder
and trust observers are active only for the explicitly requested disposable
sample, not ordinary app use or native idle measurements.
