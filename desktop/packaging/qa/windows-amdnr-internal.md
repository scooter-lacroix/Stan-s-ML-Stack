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

The spatial lane uses ordinary Windows Common Item dialogs owned by the
installed app. It admits only the two exact synthetic PFM inputs in the
disposable fixture directory, verifies their SHA-256, and writes the path
through UI Automation's writable ValuePattern only when the foreground
picker exposes one exact owned filename control. The selector requires ID
1148 and the app's current PFM filename label. It accepts either a direct
Edit or one Edit under the exact ComboBox in both UIA control and raw views.
No ID guarantees the provider's role: the
[Windows SDK header](https://github.com/microsoft/win32metadata/blob/main/generation/WinSDK/RecompiledIdlHeaders/um/dlgs.h#L163-L185)
assigns 1148 to the traditional filename combo, and the
[UIA ComboBox contract](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-supportcomboboxcontroltype)
shows how an editable combo exposes its child. The test revalidates both
elements and reads that exact field back before the named Open action. It never
uses the address bar, arbitrary Edit controls, shell-tree traversal,
clipboard, or keyboard injection in the file picker.

Spatial Open and Save prompts identify the PFM filename. Additional inputs initially
open beside the last file the user selected; browsing remains unrestricted.
Save opens beside the primary input and can suggest a fresh operation-specific
name. Qualification reads that default from the attested Edit without changing it
(a read-only ValuePattern is sufficient). It requires the
unique fixture marker in the dialog's file list before invoking the named Save
button. It checks actual output pixels and unchanged inputs. On a separate
repeat the late collision is seeded with a valid PFM whose bytes differ from
the computed image. The test verifies that seed before invoking Save, and
requires both the refusal in the UI and unchanged digests for the occupied
destination, sentinel source, and separately kept computed image. A repeat
that writes the same computed result is therefore still a failure. The
published receipt contains only bounded
role/ID buckets, booleans, states, and digests, never raw provider values or paths.

Windows accessibility providers vary. If the exact owned Edit, confined value,
folder marker, or named action is not independently observed, the spatial GUI
lane remains unverified. The separate temporal lane and its PFM checks are
unchanged. Neither this test nor WARP is proof of physical AMD GPU execution,
game integration or neural inference.
