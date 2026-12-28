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
- NSIS: set `RUSTY_QA_MODEL_LIBRARY=1` in the already-requested native
  Windows UI lane on an official GitHub-hosted Windows runner in the
  canonical repository only. Before the first ordinary installed WebView
  smoke, the installer verifier proves the exact Known Folder shell leaf
  is absent. A refusal stops before launching; it never uses old profile
  contents. Immediately after the first smoke, the root must have a
  protected DACL with one explicit full-access grant to the current
  owner and no `models-v1` namespace. The timing/Guide session is
  unchanged and retains its separate temporary profile. After it stops,
  a short distinct installed session uses the stock WebView2 data directory
  with no profile or debugging override. The owned WebView2 browser must
  identify that exact Known Folder profile before/after the model actions.
  The optional screenshot is only of the owned empty-library window.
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


Windows first observes an empty library on the ordinary unmodified
installation. Before the disposable write it must prove again the current
owner, protected DACL, single explicit owner grant and definite absence
of `models-v1`. The exclusively created marker may occupy only that
absent child, never the shared app root. Its original byte is checked
via the retained handle before and after the visible read error. After
the handle closes and again at the end, exact no-follow observations
must show the namespace still absent. Wrong type, redirects, access
denial and unavailable metadata are not absence.

The default-profile verdict also requires the same owned browser
generation across actions; the child cannot predate its owner.
An inherited but otherwise trusted ACL may still be admitted by the
legacy product read path, but is not evidence of a freshly prepared
root. The fixed-resolution shell probe records only enums and booleans,
never SIDs, paths, descriptor bytes or profile contents. Native default
profile and ACL behavior stay unverified until the Windows job actually
runs.
