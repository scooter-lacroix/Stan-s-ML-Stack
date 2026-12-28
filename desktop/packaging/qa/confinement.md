# Ordinary renderer confinement

This receipt is independent of frame metrics, app startup and the real
typed CLI bridge. Launch the exact payload as an ordinary user and keep the
separate functional tests. The collectors make no AppArmor, seccomp, WebView2
policy, privilege, registry or debugger changes. A missing fact is
`unverified` and a failing exit status, not a substitute pass.

- **AppImage:** verify the archive's sidecar, extract the exact artifact,
  start its real AppRun with a disposable normal profile and locate its
  kernel-owned app/renderer tree. Compare both executables by device/inode
  to the exact extraction. Require distinct PID and mount namespaces plus
  additional seccomp filters and no new privileges in each observed renderer.
  This measures the extracted package, not an AppImage FUSE mount.
- **Flatpak:** first install the archive as usual. The public libflatpak
  bundle-ref API binds its commit to the exact user deployment. Verify the
  live app's executable and metadata. WebKit uses the Flatpak portal, so the
  renderer is not necessarily a host child. Take its evidence from the exact
  app's private PID view, which includes nested PID namespaces, and compare
  the runtime executable and app/runtime commits. Require a distinct
  `sandbox=true` Flatpak instance, nested PID and mount namespaces, seccomp,
  no effective capabilities and no new privileges. The outer Flatpak's
  existing seccomp filter does not by itself prove renderer isolation.
- **NSIS:** first install the SHA-verified build in a disposable directory.
  Launch the installed executable without browser overrides or debug
  parameters. Verify the live app and stable, matching WebView2 publisher/file
  and process generations. Verify native `--type=renderer` roles using
  parent-bound process queries. Ask Windows only for primary token
  information: AppContainer with a valid SID, or restricting SIDs with
  low integrity below the app. An ordinary launch does not change or elevate
  the runner's own rights. GPU/broker/presentation and all token policies
  are outside the receipt. Do not expose raw command lines or SID data.

```sh
dbus-run-session -- xvfb-run -a python3 -B desktop/packaging/qa/confinement-linux.py \
    appimage dist/rusty-stack-desktop-linux-x86_64.AppImage appimage-confinement.json
dbus-run-session -- xvfb-run -a python3 -B desktop/packaging/qa/confinement-linux.py \
    flatpak dist/rusty-stack-desktop-linux-x86_64.flatpak flatpak-confinement.json
python3 -B desktop/packaging/qa/confinement-linux.test.py
```

```powershell
& ./desktop/packaging/qa/confinement-windows.ps1 -InstalledExe $installed `
    -Installer $installerPath -OutputPath $receipt
& ./desktop/packaging/qa/confinement-windows.test.ps1
```

Windows uses the installer's matching `.sha256` sidecar and must run before a
parallel browser diagnostic session. JSON has the archive SHA-256, launch
mode, explicit status and least necessary owned OS observations. Upload the
receipt even on failure. The kernel may deny namespace or executable
observation for a correctly sandboxed process, and hosted Windows can deny
a token query. Such a runner cannot give this proof; don't enable a developer
switch, elevate access or infer confinement from a process name.

Linux receipts separately record the installed versions of the relevant distro packages,
known AppArmor profile file locations, namespace restrictions and allowlisted labels
observed on the exact owned app/helper executables. A file on disk is not a loaded
profile. Short-lived helpers may disappear before their label can be read. Neither
these diagnostic facts nor a missing label changes the renderer acceptance checks.

Primary references: [kernel procfs](https://docs.kernel.org/filesystems/proc.html),
[Flatpak runtime metadata](https://docs.flatpak.org/en/latest/flatpak-command-reference.html#instance),
[libflatpak bundle refs](https://docs.flatpak.org/en/latest/libflatpak-api-reference.html),
[WebKit Flatpak launcher](https://github.com/WebKit/WebKit/blob/main/Source/WebKit/UIProcess/Launcher/glib/FlatpakLauncher.cpp),
and [Windows token queries](https://learn.microsoft.com/en-us/windows/win32/api/securitybaseapi/nf-securitybaseapi-gettokeninformation).
