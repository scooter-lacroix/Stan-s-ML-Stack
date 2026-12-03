# Owner-held AMDNR Windows QA only

The ordinary Windows installer does **not** include the separately built AMDNR stage, does not advertise it as available, and cannot register a guessed resource from disk. Do not upload or redistribute the private augmented installer or its artifacts without the owner's license/distribution approval. The independent original-launcher option is not this component.

## Make the owner-held native build

On native Windows x64 with PowerShell 7, the MSVC/Windows SDK C++ toolchain, CMake, Python, installed desktop npm dependencies and the Rust MSVC target, run from `desktop`:

```powershell
$qa = & ./packaging/amd-nr-windows.ps1 -OwnerHeldInternal | ConvertFrom-Json
$env:RUSTY_AMD_NR_INTERNAL_DIR = $qa.resourceDir
try {
    npm exec --offline -- tauri build --ci --bundles nsis --config packaging/amd-nr-internal.conf.json -- --locked
    if ($LASTEXITCODE -ne 0) { throw 'Owner-held desktop build did not complete.' }
} finally {
    Remove-Item Env:RUSTY_AMD_NR_INTERNAL_DIR -ErrorAction SilentlyContinue
}
```

The opt-in script requires a fresh staging folder. It builds the stage directly from the local checked-in source, runs native C++ `ctest` and the actual CPU/WARP PFM-file fixture, then copies the complete corresponding source, build and QA files, upstream copyright/license and notices. Cargo compares the exact staged fingerprint and its source tree to the build checkout, then compiles each expected file size and SHA-256 into the engine. The selected resource is validated before its fixed recipe is advertised and again while copying to a new independent user generation. There is no download, installer prompt suppression, game access, inference runtime, model, or frame generation here. A Windows execution policy that blocks the locally built helper is a blocker; do not bypass it.

The internal overlay uses a separate app identity so testing won't overwrite a normal installation. Do not share the private target folder or set the environment flag for an ordinary package. See the stage's bundled README and provenance file for the exact corresponding GPL sources and upstream commit. This is not a license position on other application code.

## Verify the packaged app locally

1. Launch the normal package with the flag unset. In Windows Native, verify that there is no installable offline-image-stage recipe. An arbitrary resources folder must not make it appear.
2. Install the owner-held QA package under default Windows security. Under Gaming choose **AMDNR image stages**, not the publisher's launcher. Confirm the source/notice files are in the managed generation. A modified or missing copied executable/source/notice must fail Verify.
3. Run **WARP** verification. This is native Windows software Direct3D, not a physical GPU claim. Test **Hardware** separately on a physical adapter; verify the reported backend/vendor and absence of software fallback. A GPU-less runner is not physical-adapter evidence.
4. Start each operation and use the actual OS open/save dialogs. For Mix choose the pre-denoise reference and independently already-denoised PFM with matching dimensions/alignment and primaries; for Transfer choose one RGB PFM and a signed SDR curve. Compare output with the reference fixtures. Starting with strength 1/1 copies denoised samples and must not claim a hardware dispatch. Confirm mouse and keyboard/ESC cancellation, Unicode/space-containing local filenames, malformed PFM rejection, no replaced files, and clean staging on cancel.
5. Reinstall and check old generation evidence is not accepted for the new selection. Try a stale hardware receipt and an existing output name; both must fail without writing the target. UI and engine cancellation have to agree.

The C++ runner can separately be checked by `packaging/qa/amd-nr-stage-ci.ps1`
in the same private environment. Pass new build and payload directories
and separate `-EvidencePath` and `-TemporalEvidencePath` files. The latter
records the same executable hash, two 12-sample sequence receipts and two
132,225-pixel PFM fixtures (CPU and native WARP). The earlier spatial JSON,
282 samples per backend, and spatial Mix/Transfer/Residual actions remain distinct from temporal state. In the separately enabled desktop build, a verified stage that declares temporal support exposes **Frame history** with Reset and Carry forward, history/depth, mix, cap and jitter controls. The installed [temporal qualification](windows-amdnr-temporal-qualification.ps1) must exercise actual owned native dialogs and verify both resulting PFM pairs; standalone helper success is not evidence that the installed GUI completed. The component README also includes its separate CLI example. Rust unit tests exercise the type boundary, reported dimensions/dispatch, and no-overwrite move; cross-compilation alone does not run those native tests.


### CI evidence is not a private binary distribution

On same-repository changes the separate Windows proof runner builds the spatial GPL source with MSVC, performs native CPU and Microsoft WARP reference + multi-band PFM comparisons, then exercises the separately installed internal desktop. The GUI test checks the selected generation, explicit consent, real owned Open/Save dialogs, a new computed PFM and refusal to replace an existing file, and recovery after deactivation. It publishes only bounded JSON with checked numerical facts and digests. A phase marked unverified is a failure, not fallback evidence. Ordinary NSIS preparation rejects the opt-in variable and examines its actual installed contents before any upload. The runner never uploads an internal EXE, installer, resources or user images. A passing WARP result is not physical AMD, HIP coexistence, neural inference or game integration proof.

## Native spatial file qualification

The spatial file lane selects real synthetic PFM items by UI Automation in the stock Common Item dialog owned by the installed app. It follows only the verified disposable fixture directory and an unpredictable adjacent marker, proves the selected item in that shell view, and invokes the exact named Open button. It does not type into any native filename or address editor. Saving starts in the folder of the user's primary input and may offer a fresh operation-specific name; the user can still navigate and choose a different name. QA accepts that default via the named Save button only after observing the fixture folder. It checks actual output bytes and numeric samples, unchanged inputs, and a late no-overwrite collision. All names and paths remain in disposable process state; the receipt stores only booleans, classes of action, counts, and digests.

Windows accessibility providers vary. If the owned tree, shell item, selection, folder marker, or named button is not independently observed, the spatial GUI lane remains unverified; it does not fall back to unknown fields or keyboard input. The temporal GUI lane retains its separate known-editor qualification and numerical output checks. No result here implies physical GPU or neural model inference.
