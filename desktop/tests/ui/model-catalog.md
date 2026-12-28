# Models and Marketplace browser contract

Run `PLAYWRIGHT_MODULE=/absolute/path/to/playwright node desktop/tests/ui/model-catalog.mjs`.
Optional `CHROMIUM_BIN`, `AXE_CORE`, `QA_OUTPUT`, and `PLAYWRIGHT_ENGINE=webkit` use
the same test with the locally staged browser and accessibility tooling. The
fixture mounts the production controller and stylesheet in the repository's
shell. Typed fake IPC verifies the interaction and wire contract; it does
not replace native download, filesystem, or GPU qualification.

| Area | UI acceptance |
| --- | --- |
| Catalog | An explicit text or namespace search; no idle network traffic. Canonical repo, known Hugging Face namespace, declared license, pinned revision, and safe sharded file names/digests. Gated listings and unpinned variants are browse-only. |
| Fit estimate | Display reported device capacity and native planning floors separately. The context, offload, and runtime notes do not promise a fit or change settings. |
| Consent | Read-only preview first; an exact identity, byte totals, same digests and sufficient known storage. A trusted explicit checkbox/button is required. Closing the dialog does not download. |
| Transfer | Only progress for the exact reviewed ID, byte bounds, typed cancellation and a new consent review before resuming. Cancel/failed digest never publishes an installed record. |
| Library | List source-bound metadata without claiming a new file check. Actual Verify files or a completed matching verified download enables a typed handle-only handoff to Services. It does not run anything. |
| Reflow | Working search at 600×480 with shell; two-column layout at 1440 px; marketplace, review and library at 300 CSS px and 200% text, with scrolling, keyboard focus, reduced motion and Chromium forced colors. |

The Downloads tab is current and most-recent session evidence, not a list
of the native store’s private partial files. To recover a partial after a
restart, revisit the same pinned variant. The native reviewer reports any
matching resumable bytes and revalidates their source before appending.
Models lists the sum of returned managed file bytes, not whole-disk usage.
Models/Marketplace intentionally do not expose a URL box, tokens,
credential collection, purchases, publisher-term acceptance, remote code
or paths. Only a typed handle can select a model in Services; Services
must resolve the managed files again before execution.

`model-catalog.mjs` exercises the controller; `models-entrypoint.mjs` also loads the actual app shell and locally lazy-loaded route under the configured CSP with typed native IPC fixtures. From repository root:

```sh
EXPECT_PAGING=1 node desktop/tests/ui/models-entrypoint.mjs . /tmp/rusty-model-browser-receipts
```

Both Chromium and WebKit passed keyboard open/choose/Escape, a failed local asset followed by a successful retry, local-library retry focus, actual cursor navigation, missing/malformed receipts, that fit precedes review, compact/wide layout and local-only network behavior. At 790 CSS px the document scrolls, and from 791 CSS px the fixed workbench scrolls. The 791–1050 px two-row header prevents overlap with the system target without removing a navigation destination. Screenshots/Axe can cause the browser harness itself to attempt inline styles in WebKit; clean no-instrumentation passes reported no such CSP violation. A 300 CSS px reflow/DPR 2 case is not an actual 200% Windows native monitor. No installed runtime, frame timing, or real GPU qualification is inferred.

### Review optimization for verified files

On the supported native Linux app, the exact current file proof exposes
**Optimize settings** in the Library. This transfers a one-use, read-only
manifest choice to Benchmark & Tune. Its existing fresh inventory must
identify the same model receipt digest and byte count on the pinned owner
runtime's current ready-then-stopped service generation. A different model,
unavailable setup, malformed inventory or retired choice cannot silently
replace the requested model. The user can deliberately return to the
Library or choose another eligible setup. If no stopped baseline exists, a
trusted **Review this model in Services** transfers only that exact manifest
identity. Services reads the current owned metadata again (including file
bytes); a missing/mismatched record or stale target is not replaced by another
model. The operator chooses explicit settings and separately reviews and
confirms a normal launch. After that exact worker reaches Ready and the
operator requests Stop, only the ordered stopped observation offers
**Review stopped model in Benchmark & Tune**. Stop acknowledgement alone
does not offer it. That deliberate return runs the existing fresh eligibility
check; it cannot establish readiness, apply settings or start a benchmark.
If the required runtime is missing, set it up in Components and verify the
model again in Library before repeating this flow.

A matching setup with supported lower CPU-thread alternatives offers
**Review CPU optimization comparison**. It reviews the current displayed
valid workload, the reported lower thread values, and the baseline/repeat
using the existing native read-only preview. Manual workload and comparison
drafts are retained. The existing plan, memory acknowledgement, explicit
Start, measured result and separately reviewed session-profile change
remain the only execution/mutation path. Navigation or review does not
start anything; no speed, hardware-fit or GPU qualification follows from
the shortcut. The integrated keyboard fixture and source-controller tests
check stale scope/lazy remounts, exact model/variant identity, review/cancel,
manual drafts, missing/other target, and independent native plan consent.

### Compare locally verified models at one context

On the supported unblocked native Linux app, at least two records on the
current Installed page with exact file checks recorded this session enable a collapsed
**Compare verified models at a context** tray. Choose two to four exact
records and a common listed context. Each row uses only that record's
verified file-check planning receipt. Missing, conflicting or incomplete
geometry and contexts above the declared limit remain distinct unavailable
estimates. Exact verified bytes and model/revision identity remain visible,
including ties. The optional manually entered whole-MiB allowance is
hypothetical; it is not a reading of current available RAM. Separate
earlier readings are not combined or compared. The tray does not rank
models, promise hardware fit or mutate any runtime settings. The existing
per-model Services and Optimize review paths remain unchanged.

Refreshing, paging, leaving the Library or changing the eligible scope,
starting a file check, or replacing the current proof retires the tray's
selection, context and allowance. No new IPC is used for comparison itself.
The integrated fixture exercises actual keyboard selection, exact
same-name records, non-estimates, manual allowance, no additional command
calls and visit retirement at 600 and 1440 px; the independent local
controller tests exercise bounds and malformed/unknown planning receipts.
These are interaction/receipt tests, not installed GPU or fit evidence.
