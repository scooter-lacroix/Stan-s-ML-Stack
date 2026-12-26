# Optional native navigation and DOM-cost diagnostic

After the ordinary Linux AppImage functional and timing receipts have been
written, opt in with the same established native functional harness:

```sh
RUSTY_QA_DOM_COST=1 bash desktop/packaging/native-ui.sh \
  /path/to/Rusty-Stack.AppImage /path/to/fresh-evidence /path/to/real/rusty-stack
```

The optional script creates separate real packaged WebDriver sessions for
the normal app and the existing minimal interactive page. It reuses the
same four-cycle navigation/typing sequence and checks matching viewport,
eight trusted nav clicks, eight trusted committed hashes with the expected
title/main focus, and twenty trusted input events. The real product must
show two catalog entries for the known fixture search and restore the whole
catalog after clearing. The minimal control intentionally has no catalog;
it must show the same trusted input/clear pattern. The receipt records
fixed category names and counts/summaries; it contains no raw events,
field values, per-event timestamps, markup, screenshots or host samples.

The page observer brackets the known synchronous listener path from Window
capture to a trailing Window non-capture handler. Click's default action is
not included; its resulting hashchange is a separate span. Only calls within
a matched trusted event, and only app-owned main/catalog HTML operations,
main focus, main route reattachments and the exact controlled scroll surfaces,
are measured.
The wrappers preserve original descriptors and are reverted in `finally`;
the disposable session is closed even on observer or workload failure.
Product code and ordinary release/frame checks never load this observer.
`native-linux-dom-cost.json` is diagnostic only, not acceptance or release evidence.

Schema 2 adds the `routeRetention` product-only witness after each matched
hashchange span, plus neutral-clear and workspace interaction counts. The
initial Overview and up to eight route arrivals compare the exact four
Overview root nodes, single component-library root, four catalog controls
and bounded row roster (at most 256) using weak references. It records only
`first`, `retained`, `replaced` or `not-applicable`, and the actual main HTML,
main reattachment and catalog-row HTML call counts for each committed route.
No node objects are kept alive or exported. It also records whether each
cleared catalog was neutral and counts in-view pointer presses/other focus
changes that could prevent retention. A fresh route must have a witnessed
main HTML write under this renderer; a retained route must instead show a
real reattachment, and a new row roster must show its list HTML write.
An absent hook, missing identity or unobserved required write is never
reported as a zero-write success. The minimal control has no catalog
identity witness. The same existing paired sessions and coupled workload
are used, with no extra timed inputs or changes to the ordinary frame gate.

Counts, zero readings, median, p95 and maximum are descriptive, not a
performance gate. Page timer calls, prototype wrappers, listener dispatch
and any synchronous work induced by a DOM call are included. A DOM call
could force synchronous style/layout; the receipt cannot prove whether it
did, nor isolate markup generation, layout, asynchronous tasks, paint,
compositing, GPU work or actual presentation. Instrumentation and native
WebKit's coarse timer can distort the spans; a zero reading is not zero
cost. Sparse categories have no statistically stable percentile.

**Support boundary:** WebKitGTK 2.54.3's existing WebDriver evaluation calls
[`WebFrame::jsContext`](https://github.com/WebKit/WebKit/blob/webkitgtk-2.54.3/Source/WebKit/WebProcess/WebPage/WebFrame.cpp#L888-L895),
which selects the normal page world. That allows testing the standard DOM
descriptors without an extension, special debugger setting, new policy, or
alternate code path. Required hooks must be configurable and must observe
actual main focus and (for the real app) actual HTML writes or exact retained
node reattachments according to the witnessed route arrivals; otherwise
the report explicitly says unsupported or incomplete. Coarse operation
zeroes are not accepted as a substitute for missing hooks. Scroll
instrumentation is optional, and zero calls to a supported method means
it was not exercised by this workload. The existing product frame gate,
ordinary renderer-confinement proof, and unavailable Sysprof experiment
are independent outcomes.

The observer binds successful HTML writes to their bounded weak-reference postimages, and reattachments to the exact argument/postimage roster. An unrelated observed operation cannot certify a later unobserved replacement. Duplicate catalog control IDs are rejected.
