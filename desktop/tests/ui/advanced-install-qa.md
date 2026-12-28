# Advanced installer options

The workbench builds an optional, one-run override draft next to its real named or managed-default install target. With the disclosure closed on first entry it does not construct the form or check companion capability. Opening or editing it does not invoke IPC. Clearing, closing a review, changing execution scope, leaving Checks and accepting a terminal handoff have distinct effects:

| Action | Advanced draft | Companion action |
| --- | --- | --- |
| Never open / keep every setting | No `options` field | Require target attestation; an older companion yields the manual path |
| Edit or clear | Change only the current draft | None |
| Review explicit choices | Preserve values, including explicit zero | Target capability first, then (if attested) the options capability. Otherwise show the manual command or a visible non-runnable error |
| Cancel or incompatible/old companion | Preserve draft so it can be corrected or cleared | No terminal request |
| Accept compatible terminal handoff | Clear draft | Send precisely the reviewed options and attested target |
| Switch scope or leave Checks | Discard draft | No installation as a result of the navigation |

ONNX method and MIGraphX pin are separate. An explicit ONNX method is required to pin the wheel, and switching away from MIGraphX clears the pin. Version lag and minimum age only apply when the user chooses the vLLM source build in the actual terminal. The pinned CLI fallback is not a guarantee of those requested release conditions. Python backend is not editable here: the actual managed bootstrap tries available uv, then falls back to Python venv. The old CLI’s real Configuration and Review screens remain available from the ordinary launch. The workbench does not save ONNX/vLLM overrides or request automatic installs, global Python changes, forced installs or GPU settings.

Run `PLAYWRIGHT_MODULE=/absolute/path/to/playwright node desktop/tests/ui/advanced-install-smoke.mjs`. Optionally set `PLAYWRIGHT_ENGINE=webkit`, `CHROMIUM_BIN`, `AXE_CORE` and `QA_OUTPUT`. The fixture drives real browser keyboard input (including closed native selects, Enter and Escape), layout under reduced motion at 1440 and 600 CSS px and 200% root text size, and Chromium forced colors. It substitutes the typed native bridge to verify payloads, compatibility and consent handling; it does not independently confirm native package launches, CLI version support or component installation.
