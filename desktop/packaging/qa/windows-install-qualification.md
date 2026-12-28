# Opt-in qualification: installed NSIS app and managed Windows packages

This is separate from the routine Windows smoke, layout, confinement and
frame tests. Nothing here schedules a download. Run each case in a fresh,
disposable Windows x64 **ordinary, non-elevated user profile**, on an
interactive desktop with Node 24, PowerShell 7 and stock WebView2. Keep
standard Windows security and driver settings. A hosted desktop that
does not support the required ordinary token or scoped UI witness cannot
qualify.

1. Verify the trusted NSIS artifact digest, then install normally in the
   disposable profile (or pre-provision with the existing NSIS smoke
   verifier). Establish the expected installed EXE SHA-256 from that
   artifact. The harness checks the EXE SHA and the presence of its sibling
   NSIS uninstaller, and reads the single current-user NSIS registration to
   match those paths before launch. It does not run NSIS, write any registry
   keys or run a third-party installer. See the [Tauri NSIS template](https://github.com/tauri-apps/tauri/blob/dev/crates/tauri-bundler/src/bundle/windows/nsis/installer.nsi).
2. Review the exact plan, versions, URLs, byte costs and digest pins. Copy
   the displayed approval string rather than piping or auto-approving the
   review. The review itself does not run the app or make a download. When
   used in manual CI, leave the lane off by default and require a separately
   reviewed approval.
3. Run with the hash-pinned installed app, exact trusted PowerShell 7 EXE,
   fresh evidence directory and copied approval. Use another fresh profile
   for the other install order so the first case's recovery data is never
   disturbed.

    $qa = Resolve-Path ./desktop/packaging/qa/windows-install-qualification.mjs
    node $qa review rocm-legacy-first
    node $qa run rocm-legacy-first 'C:\Path\To\NSIS\rusty-stack-desktop.exe' '<installed app sha256>' 'C:\QA\first-evidence' 'C:\Program Files\PowerShell\7\pwsh.exe' '<review approval>'

| Case | What it proves when qualified |
| --- | --- |
| `rocm-legacy-first` | Actual AMD ROCm 10.2.0 managed installation with an inert legacy SDK/PATH collision fixture already present. |
| `rocm-managed-first` | Actual install before creating the inert legacy fixture, then verification and removal in a new owned app session with the process-local PATH collision. |
| `rocm-hardware` | Separate AMD machine with an independently observed AMD display device, actual HIP memory allocation/fill/readback, exact kernel-reported loaded module from the selected SDK, pinned SHA and HIP runtime version code. This is not inference. |
| `wandb-offline` | Real smaller source-backed lane (29.41 MB of pinned PyPI wheels). Requires existing official x64 CPython 3.13; proves the private venv and offline W&B run without signing in. |
| `directml-hardware` | Separate opt-in small inference fixture (45.14 MB, official x64 CPython 3.13 and an AMD hardware adapter). Requires consent to test the first AMD hardware adapter in Windows DXGI order, actual ONNX DirectML kernel execution and no CPU fallback. It is not ROCm inference, performance or full-model certification. |

Each full SDK lane downloads 5,617,984,006 bytes and stages 16,333,916,110
expanded bytes. Budget 22 GB **plus headroom** on the actual Local AppData
NTFS volume. The script checks space and allows one hour for the install.
Missing space or an actual runtime policy denial is a blocked result, not
a pass. The exact managed version must not already exist on that profile.

The driver types the actual recipe ID and uses the installed app's normal
controls. Before confirming it reads the actual source, amount, scope and
default Cancel from the visible consent. The existing Win32 QA helper
independently attributes the loopback WebView target to a fresh,
private app-owned browser profile. No direct IPC, synthetic backend,
security changes or session reuse. Missing WebView transport is an
unverified qualification, not a reason to reconfigure Windows.

The harness independently verifies the exact store path, selected and
installed receipts, known SDK file digests and origin marks. The normal
generation-bound removal action must retire the selected pointer and
preserve the matching recovery directory and tombstone, original files
and origin marks, plus a synthetic personal addition. The harness never
deletes recovery. It cleans only its new fixture/profile scratch
directory. If the app cannot confirm cancellation of an in-flight request,
it leaves that app and scratch intact and returns an unverified result.

The legacy files and process-only PATH/HIP roots are synthetic; no preexisting
SDK is probed or modified. Only read-only fingerprints of named user/machine
PATH and policy values, available Defender flags, AMD display driver versions
and statuses are recorded. Missing telemetry is labeled unavailable. A policy
failure, ambiguous driver/visibility case, an explicit no-visible-device
probe and real GPU allocation results remain distinct. Nothing infers
RX 6000 support, tests a game, or benchmarks the device.

Retain `windows-install-qualification.json` from both install orders and
from any independent hardware or smaller-package lanes.

### One-time stock Windows preflight

A separately approved engineering run can be bound to one exact draft-PR SHA and one explicit plan digest. It uses only the standard public `windows-2025` runner, refuses reruns, and first checks the current token, actual interactive desktop and Local AppData's NTFS volume. It needs **23,025,641,940 free bytes** for the 5,617,984,006-byte download, 16,333,916,110 expanded bytes and 1 GiB of OS headroom. The check does not search another drive, become an administrator, change a policy, create a user, or choose a paid runner. [GitHub documents 14 GB of storage for standard Windows runners](https://docs.github.com/en/actions/how-tos/write-workflows/choose-where-workflows-run/choose-the-runner-for-a-job); check the actual volume rather than assuming it meets this floor. A preflight refusal means no SDK install was attempted.

If eligible, one normal per-user installer is verified by SHA and exercised with the reviewed `rocm-legacy-first` case. Both managed AMD DLLs and the HIP tool must retain their source marks and exact digests; a true device result is distinct from an installation that cannot verify hardware. The public QA receipt contains only allowlisted qualifying facts and hashes, not SDK binaries, images, machine paths, raw reports or application payloads. No release asset or physical hardware claim is generated.
