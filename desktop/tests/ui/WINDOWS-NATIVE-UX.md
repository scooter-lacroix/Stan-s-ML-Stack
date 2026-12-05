# Native Windows setup and discovery: frontend implementation spec

Implementation spec for the Windows-native track and agreed browser/desktop contract. Desktop bootstrap and target baseline verification are separate from the availability of vendor-provided tools.

## Targets and truthful status

- A fresh Windows install defaults to **Windows (this PC)** without installing anything. First-run guide and Overview present **Windows (this PC)** and **Existing WSL 2** in a labeled selector with descriptions. WSL is a deliberate alternative for someone who already has a WSL 2 distribution; don't enable it, automatically switch to it, probe it implicitly on Windows-native selection, or count its packages as Windows installations.
- Preserve the selected supported target and independent guide position locally as small validated enums only. No persisted machine scan, paths, hardware identifiers or terminal transcripts. Linux/Flatpak keep their present routes and semantics without loading Windows-only presentation or invoking Windows-only IPC.
- Separate desktop connection, selected target, compatibility, discovery, installation, and verification. A filesystem/registry observation or installer handoff is **Detected** or **Installation requested**, not **Verified**. Unsuccessful detection, inconclusive inspection, plan ineligibility and licensing-unverified components cannot become **Not supported**.
- If native APIs aren't present, show **Native Windows setup isn't available in this build** and keep native actions unavailable. Explain Existing WSL 2 as an explicit alternative without switching to it. No demo or fabricated inventory.
- Treat compatibility as component/version-specific (driver, HIP runtime, Windows HIP SDK and native frameworks differ). Never infer eligibility from family names/GFX or ship a frontend hardware allowlist. Unknown is not unsupported. Official references: [AMD Windows HIP SDK overview](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/), [Windows HIP SDK requirements](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html), [AMD's Windows PyTorch setup](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html), and [Microsoft WSL basics](https://learn.microsoft.com/en-us/windows/wsl/basic-commands).

## Visual and interaction specification

1. **Overview:** show the execution target, observed inventory, latest activity and guide checkpoint, not a decorative diagram or catalog count presented as installation. **Check this PC** performs a read-only discovery. A complete scan distinguishes detected, missing and incomplete managed recipes; it is not GPU verification. The setup checkpoint opens or resumes the native guide. Target changes clear unconfirmed plans and prevent cross-target reuse.
2. **Guided setup, Windows (this PC):**
   - **Choose where to run.** Explain native Windows and existing WSL 2, why the packages stay separate, and that no driver, security setting, WSL feature or installer changes on launch.
   - **Check this PC.** Show Windows environment, AMD adapter/driver if detected, confirmed compatibility for the specific component/version where known, and distinct runtime/SDK evidence. Each result explains what was checked and the next step. Read-only detection and missing prerequisites never prompt for elevation.
   - **Review AMD ROCm setup.** Show only a backend-reviewed native plan, exact components and versions, verified publisher/source, prerequisites, user-elevation and possible restart disclosures. Ask for explicit confirmation before execution. A verified guide alone is **Open AMD setup instructions**, not Install. Do not open unapproved raw URLs, autodownload, start a broad shell, template arbitrary commands, toggle OS security or modify vendor safeguards. An installer handoff is not completion; actual completion is not verified compute.
   - **Verify and discover software.** Use an explicit fresh native check with distinct driver/runtime/SDK/framework evidence and bounded actionable recovery. Only say compute worked when the backend ran a real native verification. Offer **Browse native components**. Optional WSL 2 uses the old CLI guide with named WSL scope and no native SDK claim.
3. **Components:** Windows-native catalog takes only audited Windows manifest and discovery evidence from backend. Do not reuse Linux catalog, installability or terminal commands on the native view. Display native name/version when observed, status and evidence, verified availability of genuine native actions, and truthful search/filter/empty states. No **Update** control for a discovery-only item. Gaming/AMD NR card/action is excluded unless a separate, safe, licensed native backend contract returns a qualifying item. Do not inspect, reuse, analyze or adapt AMD NR launcher source. No injection, anti-cheat changes, vendor-security tweaks or bypass controls.
4. **Checks:** retain frame diagnostics; separate native read-only compatibility/discovery from actual native verification. WSL and Linux retain their current CLI checking.
5. **Confirmation and recovery:** bounded latest-request-wins checks; ignore late responses after target switch. No silent retry, polling, or Windows metadata preloading on Linux. Block target switching while a confirmed mutation/handoff is active, not during a read-only request. Use real typed progress, errors with explicit retry, and cancel only where supported. Use accessible controls and reliable keyboard focus restoration.

## Agreed desktop IPC

- **startup()** preserves the original bundled list and smoke handshake. Windows may also provide **windowsNative: {schema: 1, components}** with audited recipes. Each recipe has a fixed ID, name, version, category, summary, source, downloadBytes, installLabel, verification description and per-user scope. An explicit **installAvailability: {state: "unavailable", reason}** denies a fresh install independently of local discovery. It hides the action without hiding Verify or Deactivate for an existing managed generation. Run `node desktop/tests/ui/amd-nr-launcher-availability.mjs` with the same Playwright settings as the UI suite to check the actual renderer with an inert bridge.
- **windows_native_discover()** is read-only. It returns audited IDs and status evidence: `notInstalled`, `present`, `incomplete`, `recoveryNeeded`, `recoveryUnbound`, or `recoveryBlocked`. The renderer rejects unknown IDs or contradictory fields. `present` has `managedGeneration`, location and `selectionRevision` (`initial` for an unstamped selection or 32 lower-case hexadecimal characters). `recoveryNeeded` has the original location, `recoveryGeneration` and a bound 32-character revision. `recoveryUnbound` describes a matching older receipt without a reliable attempt revision; it offers no restore or install. `recoveryBlocked` means the backend could not resolve removal custody; it has no path or generation. A later indeterminate result does not reopen unsafe actions; a definitive recheck is required. Switching to WSL and back discards the previous native paths and evidence, not the affected recipes' need for a fresh check. Presence is not verification.
- **windows_native_apply({request: {jobId, id, operation, generation?, backend?, selectionRevision?}, progress})** receives a fresh operation ID, an audited component action and a bounded Tauri channel. `remove` and `restoreSelection` require both the exact reviewed generation and revision; AMD NR graphics Verify also requires its reviewed selection revision; unrelated operations cannot pass one. A positive restore confirms both identifiers and the original location, but not verified files or compute. Verification requires its own explicit action. Events provide stage, done and optional total.
- **windows_native_image({request: {jobId, generation, selectionRevision, kind, settings, backend}, progress})** binds the reviewed operation to one active selection, not just a reusable generation path. AMD NR Verify uses the same exact selection revision, and successful graphics receipts echo it. A selection restored by a different owner must be checked and verified again. Job identity does not bypass local file dialogs or prove output was saved.
- **windows_native_cancel({jobId})** requests cancellation only for the matching admitted native operation, including image work. A late request cannot stop a successor with a distinct renderer-generated ID, even on the same recipe and generation. The UI waits for the backend’s actual outcome; it does not assume cancellation, install or verification has succeeded. No native operation falls through to a CLI call or WSL.
- No arbitrary path, URL, command, elevation flag or vendor override is passed into the native action. Scope and source in the install review are display only. External driver/setup instructions are not inferred or substituted for a recipe.

## Acceptance and regression

- Browser fixture checks native default and scoped labels; no implicit WSL choice; correct target-tagged genuine-native requests, mixed detected/unavailable/inconclusive results and empty/error/retry states; late responses discarded on target change. Missing backend is safely unavailable. No native controls or requests from Linux and Flatpak. Deliberate confirmation sends only the audited recipe ID and typed action; opening installer is not verification.
- Keyboard-only walkthrough, form semantics, modal focus, live announcements, reduced motion, forced colors, 600/1000/1600 widths and 300 CSS-px reflow. Preserve original black/red, purple/gold, layout and sparse motion. No new runtime dependencies or idle polling.
- Installed Windows QA must check real native headings, real discovery state and focus. Its previous **Select ROCm for review** test exercised the Linux/WSL bundled manifest by default; update it for native behavior, not by introducing a fictitious available item. Preserve all five named destinations and the separate opt-in frame diagnostics. Report hosted hardware and WSL limits honestly.

## Managed removals and local graphics

- Removable cards require read-only discovery to return a `present`
  installation with an exact `managedGeneration` and location. A detected
  external SDK/package or incomplete result is not eligible. The separate
  removal dialog identifies the component, exact generation and location,
  focuses Cancel first, and binds a fresh job to the reviewed generation and
  selection revision. Native code rechecks both under the component lease.
  A successful deactivation shows the retained directory, not deletion or
  reclaimed disk. After the files move, the complete historical receipt keeps
  its stable path; the finished removal cannot be restored in the app.
- An interrupted, revision-bound removal with the original files in place can
  be reviewed and explicitly restored. Restoration selects only the exact
  attempt and does not move, download, run, or verify component files. Cancel
  starts focused. A stale or incomplete report must not authorize another
  mutation, and a new check may be required before another action. The recovery
  browser fixture proves renderer and request behavior, not installed recovery.
- Only the approved standalone `amd-nr-stage` recipe can show **Use native
  graphics stage**. An exact-generation discovery and successful matching
  WARP self-test are required. This is software Direct3D verification, not
  physical GPU or neural model verification. Buttons for the separate
  publisher launcher never run these operations.
- The file-only dialog shows what Windows will prompt for, supported RGB
  PFM, matching input requirements, operation-specific settings and the
  new-file rule. It sends no paths: mix uses the two typed strengths, while
  transfer uses only one of four exact curves. WARP is the default; the
  optional physical Direct3D mode does not fall back to software. Mix at
  1/1 copies the denoised input without graphics dispatch. Actual native
  pickers and the no-overwrite boundary are the backend's responsibility.
  Native picker cancellation is not displayed as success or failure; no
  output location is stated unless a new file was reported.
- Playwright exercises both confirmation screens through real browser
  keyboard/pointer input and records outgoing fixture requests. It
  verifies missing or stale generation, disabled or hidden controls,
  Escape, synthetic confirmation refusal, out-of-range value refusal,
  separate operation settings, no path fields, read-only selection
  cancellation, an existing-output error, a Unicode path receipt and a
  retained removal receipt. The 300 CSS px forced-colors sheet is checked
  directly for horizontal overflow, visible title/actions, and real keyboard
  scrolling of long review details. These fixtures do not run Windows
  dialogs, touch installed files, exercise an AMD GPU, or provide native
  frame-timing evidence.

### Residual reconstruction

A stage whose native descriptor explicitly lists `residual` may show
**Reconstruct correction** after exact-generation verification. An older
descriptor without that declaration retains only mix and transfer; an
unknown capability never appears. Windows chooses and validates the
full-resolution base, lower-resolution base, and aligned lower-resolution
already corrected RGB PFM in that order, followed by a new output. The
output keeps the full base dimensions. The dialog describes the matching
lower-resolution dimensions, aligned linear Rec.709 colour, finite RGB
domain, 16,384-per-axis and 67,108,864-pixel bounds, and RGB clamps.

The typed request carries only strength (0–1, default 0.8), relative
brightness cap (0–1, default 0.25; zero disables), and normalized edge
fade (0–0.5, default 0.02; zero disables). Strength zero only removes the
supplied correction; normal output clamping still occurs. The selected
backend dispatches; this is not neural denoising, inference, generation
of the edited low-resolution image, or game integration. The browser
fixture proves keyboard selection, bounds, decimal preservation and the
exact request, not native pixels or file dialogs.

An internal build with a separately licensed `amd-nr-stage` descriptor may
supply the complete `credits` notice. Its card has a native, initially
collapsed **Source and credits** disclosure. The browser inserts and
removes the full attribution as plain text on demand, preserves line
breaks and wraps long lines in compact layouts. The independent launcher
and normal build do not expose this disclosure. Credits do not imply
endorsement and no original NVIDIA models, weights or proprietary
runtimes are bundled with the standalone stage.
