# Installed Models package smoke

This is an opt-in extension of existing installed-package lanes. No product
source patch, extra CI job, GPU runner, WebView policy change, mock IPC/server,
model download, sandbox override, service launch or account permission change.
Do not count syntax/fixture tests as an installed pass.

## Use existing lanes

- AppImage and Flatpak: append `--qualify-models` to the ordinary owner-approved
  `host-installed-operations.py` invocation. Use its existing package checksum,
  Flatpak deployment identity, access policy, unprivileged private HOME +
  session bus/display, and exact owned window/AT-SPI/XTest input guards. The
  current AppImage native launcher runs the authentic extracted AppDir; this
  does not independently certify FUSE mounts. Do not separately rerun package
  builds just to activate this extension.
- NSIS: set `RUSTY_QA_MODEL_LIBRARY=1` in the already-requested installed
  Windows UI lane, not the plain package build. The verified NSIS installer
  and disposable hosted account are still required. Uses the same exact owned
  native HWND and Windows UIA, after timing and before compact Guide capture,
  with no extra browser debugger capability. The optional screenshot captures
  only the resulting owned empty-library view through the existing screenshot
  helper. Real LocalAppData is resolved from the Known Folder API; the
  WebView2 profile override is not misreported as model storage.
- Test helpers separately with `python3 -B desktop/packaging/qa/models_installed.test.py`.
  This is only the exclusive-marker/path prerequisite test, not installed UI.

## Qualification contract

The real native launcher opens the Inference menu and chooses Model library.
In the fresh expected model root, an exclusively created ordinary marker at
`models-v1` triggers the real native read error. No existing library is accepted.
After removing only that owned marker, genuine Retry must report the exact
empty state and zero count; the read may not initialize storage. This
positive/negative pair proves the actual data location instead of trusting an
OS label or equating an arbitrary empty view with live IPC.

On Linux the expected root is the launch's private native XDG data. On Flatpak
it is the installed sandbox app data under the fresh test HOME; no storage
probe may escape that tree, and the existing package permission gate applies.
In Flatpak Marketplace a visible offline explanation plus either disabled
search, or an otherwise valid typed search refused by native offline IPC,
passes. No host connectivity is substituted. AppImage/NSIS never submit a
Marketplace query; only visible navigation and search control are checked.

Windows asserts the explicit Windows-app-not-WSL scope note and runs this
test against Windows Known Folder LocalAppData without modifying any guest.
This is not a test of a selected WSL distro; receipts say
`selectedWslTested:false`. Re-use a separately qualified real WSL selection
when available; never provision a guest or manufacture a result for this
smoke. Likewise this is not Hub/TLS transport, a public download, native model
integrity/content verification, or inference qualification.

Presence of `modelLibrary.status="verified"` in the existing JSON artifact is
necessary to claim qualification; no receipt is a skipped result and
`"blocked"` is not a verified result. Private model paths, original salts,
environments, arbitrary UI text and raw search results are not persisted.


Windows first observes an empty library on the ordinary unmodified installation,
then uses the visible **Refresh library** action to distinguish a missing store
from a wrong-type component. If the app-data directory already exists, the
exclusively created marker temporarily occupies its absent `models-v1` leaf.
If the app-data directory itself is absent, the marker occupies that absent
leaf instead. This does not create an app-data directory, loosen ACLs, or
touch an existing model store. A successful receipt identifies which path was
challenged without disclosing the actual path. Retrying after deleting the
owned handle must again return an empty library. The native engine, separately,
exercises live explicitly private writes under a genuine Local AppData child.
