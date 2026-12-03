# Optional installed render isolation

```sh
RUSTY_QA_RENDER_ISOLATION=1 bash desktop/packaging/native-ui.sh \
  /path/to/Rusty-Stack.AppImage /path/to/fresh-evidence /path/to/real/rusty-stack
```

This writes a separate `native-linux-render-isolation.json` only after the
ordinary unmodified cadence, idle and native package receipts. It does not
change the product, workload, thresholds or acceptance result.

Six fresh packaged WebKit sessions run the established navigation/search
workload forward and in reverse condition order: normal, content ink muted,
and a post-event layout fence. The muted condition sets opacity to zero on
the fixed Overview panels and Components list/inspector layout, not on the
navigation, search input or focus destination. Before timing, both routes
must preserve their actual viewport, scroll extents and representative
layout boxes in every condition. The stylesheet is restored and each
disposable session closed. All samples require the actual trusted route
arrivals and twenty input events, the filtered catalog, and its cleared
state. This is not a visual or accessibility pass for the muted condition.

Opacity can affect visibility culling, painting and compositing together; it
is not a paint/compositor timer. The layout-fence condition runs one timed
layout-dependent geometry read at the end of each trusted route/input event:
it can force deferred style/layout or hit a cache, and it can perturb frame
timing. Compare normal and muted scheduling, then read fence costs separately.
Coarse timer zeros are not free work. Without a consistent paired effect
there is no basis for a product optimization. A WebKit animation frame is
not a physically presented frame and does not identify the executing GPU.

All instrumentation lives inside the opt-in disposable harness. No timers,
event observers or animation callbacks are added to the shipping renderer.
The optional workload recorder is active only during its explicit sample,
not during the ordinary unattached idle or memory measurements.
