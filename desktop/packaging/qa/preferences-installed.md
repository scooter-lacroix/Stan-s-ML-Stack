# Installed Preferences proof (opt in)

This is a fresh, independent performance-**neutral** functional probe of the
ordinary extracted AppImage. Do not add its actions to the shared native
workload, or substitute its result for the real frame or confinement gates.
Run after ordinary package testing on a disposable unprivileged Linux runner:

```bash
bash desktop/packaging/qa/preferences-installed.sh dist/rusty-stack-desktop-linux-x86_64.AppImage \
  rusty-stack/target/debug/rusty-stack "${RUNNER_TEMP}/preferences-installed.json"
node --test desktop/packaging/qa/preferences-installed.test.mjs
```

Provide the exact checked-in product build, its matching AppImage .sha256
sidecar, the existing CI-built CLI, Node, tauri-driver, distribution
WebKitWebDriver, Xvfb/xauth/xdotool, and dbus-run-session. No driver, desktop,
or kernel policy changes are made. Use a separate callable or CI step with
its own timeout, and upload only the JSON if it exists. The legacy c167 package
is expected to report unsupported-revision after a genuine launch, because it
predates integration. Missing tooling/preflight can stop before JSON.

The wrapper verifies the archive hash, starts independent X11/DBus with
disposable HOME and XDG profile, clears the inherited app/tool environment,
extracts once, and launches only the exact AppRun. WebDriver reads existing
DOM/viewport data; real X11 keys target the exact owned packaged process only.
No renderer action is injected, no storage APIs are directly called, no
benchmark/installation/terminal is launched. The private CLI shim permits a
read-only --version call to the actual binary and fails/audits any attempted
workload; it does not intercept or fake the Tauri plan. An operation review
must show exact argv and close by Escape with focus back on its owner.

Exact checks: clean defaults; trusted safe changes, invalid named input; actual
Operations prefills and no-answer install review; complete AppImage process
restart with same disposable profile; restored prefs and actual downstream
controls/preview; guide-only reset/Undo and prefs-only reset/Undo. A narrow real
window must fit. App-level Reduce is measured separately from the true
GTK/WebKit media queries. A private GTK theme/animation request can surface
system reduced motion/forced colors, but missing media support is recorded as
not exposed, not a pass. No fabricated CSS direction/OS media overrides,
localization proof, assistive-technology certification, physical presentation,
or Windows/WSL/Flatpak proof from this AppImage helper.
