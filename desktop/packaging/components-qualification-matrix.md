# Component qualification matrix

**Evidence date:** 2026-12-03. **Product baseline:** draft #50 at `5da0f345`.
The version next to each Linux ID comes from the bundled [Linux manifest].
It is a catalog label, not proof that the CLI installer resolves an immutable
artifact of that version. This audit did not install packages, run CPU or GPU
qualification workloads, or change a recipe. Existing installed, source, and
software-renderer receipts are identified separately where relevant.

Use native Windows first where Rusty Stack has a verified, per-user recipe
for the particular component and runtime. A publisher's native artifact is
a candidate, not a shipped recipe or a claim about a particular user's GPU.
Packages that are not yet qualified for Rusty Stack remain visible as gaps.
Do not silently start WSL, install an alternate backend, move a Windows app to
WSL, or blacklist hardware based on the absence of test evidence.

## Hardware and runtime lanes

| Lane | Representative cells and relevant release | What to prove |
| --- | --- | --- |
| RDNA2 / `gfx1030` | RX 6800 and 6800 XT, RX 6900 XT, RX 6950 XT, and PRO W6800 as a vendor-matrix reference. [AMD HIP device mapping] and [ROCm 10.2 compatibility] describe different scopes. | Preserve the owner's Rusty Llama evidence for RX 6800, 6900, and 6950 XT; separately record exact board, OS, driver and runtime for a new qualification. [AMD's gfx1030 index] publishes Windows x64 2.13.0 and 2.15.0 device overlays with ROCm 10.2, including CPython 3.13, as well as older tuples. The 10.2 [Windows framework table] omits gfx1030. Neither the omission nor the wheel index is a per-SKU installation, support, or kernel verdict. |
| RDNA3 | `gfx1100` RX 7900 XTX/XT/GRE and PRO W7900; `gfx1101` RX 7800 XT/7700 XT; `gfx1102` RX 7600; verify `gfx1103` mobile/APU separately. [AMD GPU specifications] | Prove the exact adapter and per-device wheel and kernel. A run on an RX 7900 does not qualify all other device families or APUs. |
| RDNA4 | `gfx1201` RX 9070/9070 XT and PRO R9700; `gfx1200` RX 9060/9060 XT. [AMD GPU specifications] | Cover both ISA families. Use observed adapter memory and Windows LUID rather than inferring capacity from architecture or model branding. |
| Native Windows ROCm 10.2 | Windows 11 25H2 and Adrenalin 26.11.2, subject to the [OS, SKU, and workload matrix][ROCm 10.2 compatibility]. [AMD's driver release] lists Driver Store builds 32.0.32029.2010 and 32.0.21045.29003. | Record the actual Driver Store build and live SDK/DLL provenance. SDK file availability, a HIP device operation, a framework kernel, and an inference workload are separate receipts. |
| Native Linux ROCm | The 10.2 reference matrix lists Radeon Ubuntu 26.04.1 GA 7.0, 24.04.5 HWE 7.0, and 22.04.5 HWE 6.8, with additional RHEL 10.3/9.9 cells for selected devices and drivers. The existing Rusty CLI lanes are separate: 7.2.4/7.2.3 fallback, 7.14.0, 7.14.1, and 10.1.0 preview. [ROCm 10.2 compatibility] · [7.14.1 installer] | Verify the actual selected CLI channel and signature chain, kernel, driver and workload. Do not change the existing Linux default or treat desktop package launch as GPU support. |
| Existing WSL 2 only, opt-in | AMD describes [ROCm 10.2 WSL] as a technology preview on Ubuntu 26.04/24.04/22.04, with a known Ryzen APU memory-access failure in listed PyTorch/llama.cpp exercises. The separate [ROCDXG 7.2.1 production guide] specifies Adrenalin 26.2.2 and Ubuntu 24.04/22.04. | Record the exact selected distribution, host driver and GPU, guest runtime/ABI, `/dev/dxg`, and a real workload. Do not copy the bare-metal Linux display-driver procedure into WSL. Do not automatically change Windows networking, firewall, or guest/host configuration. [Microsoft WSL networking] |

## Linux catalog IDs and native Windows disposition

“Candidate” here means that useful publisher or source evidence exists, not
that Rusty Stack has tested or enabled a recipe. An explicit WSL lane is
eligible only for a compatible Linux package where a viable native path has
not been verified and the user has reviewed that exact distribution and
operation. An available Linux recipe alone does not establish WSL support.

| Exact Linux ID and label | Linux, native Windows, and WSL evidence / next gate |
| --- | --- |
| `rocm` 7.14.1 | Linux uses AMD signed channel metadata, independently of Windows 10.2.0. The Windows app has a genuine per-user Core SDK archive recipe, not a driver or PyTorch installer. AMD publishes multiarch and gfx103X/gfx110X/gfx120X archives. Verify vendor file hashes, the actual mapped HIP/KPack DLL, selected device and numeric readback. Keep current drivers and older HIP SDK present; use the WSL lane's *own* vendor instructions if selected. [AMD ROCm install] |
| `rocm-smi` 4.0.0 | Legacy Linux ROCm SMI and its successor [AMD SMI] are separate interfaces. [AMD ADLX] is a potential, separately named native Windows read-only telemetry implementation, not `rocm-smi` parity or a power-control grant. WSL compute availability does not imply sensor access. Select and verify each supported reading. |
| `pytorch` 2.13.0 | The [AMD Torch index] has first-party Windows x64 2.13.0/2.15.0+ROCm10.2.0 and per-device overlays. The 2.15 venv needs the complete matching Python ABI, shared/runtime/bootstrap and device/family closure; the native SDK archive is not the wheel runtime, and the AMD selector is a dynamic sdist. No new user-side sdist build or CPU-wheel substitute. Seal and review a full wheelhouse, verify the loaded libraries, `torch.version.hip`, selected GPU, synchronization and a finite numeric result; check the [Windows framework table] separately. |
| `triton` 3.7.0 | [Triton 3.7.0 files] establish Linux wheels, not a native Windows AMD recipe. Existing CLI can build a ROCm fork; source/ABI/compiler configurations need their own exact pin. A Windows port or explicitly compatible WSL generation needs real AMD kernel compilation and execution, not import success. |
| `onnx` 1.27.1 | Older ORT `ROCMExecutionProvider` was removed at upstream 1.23/ROCm 7.1; newer Linux qualification must name the actual [MIGraphX EP]. AMD's 10.2 table names specific 1.29.0/CP312 cells, not blanket evidence for the manifest label. Current Windows app has a distinct DirectML recipe. [Windows ML providers] documents AMDGPU EP with Windows ML 2.5.96+, Windows 11 24H2+, qualifying AMD devices and driver guidance starting at 24.12.1. Prove the exact provider/device executes graph nodes with CPU fallback disabled. [Legacy ROCm EP] |
| `migraphx` 2.12.0 | Linux standalone compiler/runtime needs a compatible ROCm pair and a known graph parse/compile/run witness. Windows ML's deprecated MIGraphX EP lists RDNA3+ and AMD driver 25.10.13.09+ and does not supply a standalone compiler, Python ABI or GenAI proof. [AMD MIGraphX] · [Windows ML providers] |
| `migraphx-python` 2.15.0 | Linux bindings need an exact Python, core library and ROCm ABI; do not assume the two manifest labels are compatible. No verified native standalone wheel or genuine substitute in the Windows ML EP. WSL only after an exact compatible graph run. [AMD MIGraphX documentation] |
| `flash-attn` 2.8.4 | Generic and Triton manifest IDs currently resolve to the same ROCm Triton build path. The CLI's mutable upstream path is not a version pin, and no verified Windows AMD package for this label is available in the audit. Keep backend selection and exclusive-group rules explicit. [FlashAttention upstream] · [ROCm FlashAttention fork] |
| `flash-attn-triton` 2.8.4 | Qualify a pinned Linux/WSL Torch+Triton bundle with actual forward/backward AMD execution and a reference result at the chosen precision. Vendor RDNA descriptions are not per-device receipts; do not assume a native Windows Triton wheel executes this AMD kernel. [FlashAttention upstream] |
| `flash-attn-ck` 2.8.4 | Distinct CK build. The upstream ROCm CK path names RDNA3/4 and selected CDNA targets; prove exact ISA/compiler and forward/backward execution. Neither Triton nor CPU is an implicit CK substitute. [FlashAttention upstream] |
| `mpi4py` 3.1.6 | Linux needs the chosen MPI ABI, unrelated to graphics generation. Native recipe is 4.1.2 CP313 x64 plus separately installed Microsoft MPI runtime. Its two-rank collective check is not GPU-aware MPI. Do not add WSL escalation or a machine-wide runtime install automatically. [mpi4py install] · [Microsoft MPI] |
| `megatron` latest | Current Linux CLI clone points at NVIDIA upstream, whose default docs expect CUDA/Transformer Engine. AMD's ROCm fork is different. No verified native Windows AMD training recipe; Linux/WSL needs pinned Torch/Transformer Engine/RCCL plus real training and collective evidence. [NVIDIA Megatron docs] · [AMD Megatron fork] |
| `aiter` 0.1.0 | Upstream [AITER 0.1.30.post2] publishes Linux wheels for specific ROCm and Python combinations with assets built for gfx942/gfx950. These are not RDNA kernel receipts or native Windows packages. Do not install a namesake distribution or infer compatibility from Windows build logic. |
| `deepspeed` 0.19.7 | [DeepSpeed 0.19.7] supplies source. Windows build instructions and upstream Linux ROCm testing do not establish an immutable native AMD RDNA wheel. Qualify the actual intended ops and their compiler/RAM/storage characteristics; a report or Python import is not execution proof. [DeepSpeed platform docs] |
| `vllm` 0.31.0 | [vLLM GPU docs] explicitly do not support upstream native Windows. Linux/explicit WSL is a candidate only with a complete separate pinned 0.31.0/ROCm 7.2.3/Torch closure. AMD's 0.32/CP314/Torch 2.14 generation is different. Require a compiled kernel, private runtime identity, correct served model, bounded live stream, and stop/cleanup; do not reuse user Torch or download weights implicitly. |
| `bitsandbytes` 0.50.2 | [PyPI 0.50.2] publishes native Windows x64 SHA-256 `c697963c8fda3dcd0d7ebd9b5211ae4067feef7cd06e0350d4e816a434fe683d` and Linux x64 `55348a9a4a21bfd99cf8c7b32fe67b4030ae5c2a05738e03c1747f65fa6ec283`. The [upstream ABI table] lists gfx103x/110x/120x for Windows ROCm 7.14.0 and 10.0.0, and lacks gfx1030 in its Windows 7.2.1 column. It does not establish 10.2 ABI compatibility. Lock an independently isolated Torch/runtime generation and verify a real 4-bit GPU calculation. |
| `wandb` 0.30.0 | A separate native locked CP313 venv exists; its offline installed check needs no GPU or login. Preserve account state, no network upload or reuse of account credentials. [W&B 0.30.0 files] |
| `comfyui` latest | Genuine upstream native AMD portable artifact [ComfyUI v0.47.0]: `ComfyUI_windows_portable_amd.7z`, 1,725,322,377 bytes, SHA-256 `10bba38a4340ce96607840d5efd2284fe27d8702b529819bd518c7406511769c`. Vendor's manual install describes ROCm 10.0 Torch on RDNA2–4; inspect the *packaged* tuple separately. Isolate the runtime and prove a finite local workflow on selected AMD hardware. No addon bootstrap, model fetch or network exposure by default. [ComfyUI Windows AMD instructions] |
| `vllm-studio` latest | Original upstream redirects to [Local Studio v3.0.3], whose Windows x64 installer is 218,211,693 bytes, SHA-256 `593803d149fbe8ecdc8d0e5ddf258800d80105e1914ee90aed84f6f76ef3b885` and explicitly unsigned. A desktop client is not a native AMD vLLM engine. Review any separate client integration and do not bypass Windows policy or enable upstream remote discovery, account setup, or updater scripts. |
| `textgen` latest | [Textgen v4.9] publishes Windows ROCm 7.2 ZIP SHA-256 `12289a71f8fcb8b7f1fc7b5f81414cca936288c8017e46abf40a130c2d2f8460` and Vulkan ZIP SHA-256 `91c9ed2302e574be698021b4153e48a32a5cb9a6297db8d949bf8639585844af`. The [exact upstream AMD requirements] select another llama.cpp fork on Windows and Linux; the existing [Linux installer path] processes those AMD requirements before generic filtering. Maintain Linux behavior here. Keep Textgen separate unless an API-only path proves the selected Rusty owner server and rules out the alternate engine. |
| `permanent-env` 1.0.0 | Rusty-specific Linux shell/profile behavior, not a native vendor SDK. Windows equivalent requires a reversible app-owned per-process profile, not global PATH/profile edits or synthesized HIP visibility masks. Exercise inherited, empty and unset values. Changes inside an approved WSL distro are separate from Windows. |
| `llama-cpp` latest | Exact [owner release] publishes a Linux x64 artifact only: 44,403,219 bytes SHA-256 `2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7`, private source revision `8317454b64456fd372b21f6218f435376578b49c`, ROCm 7.2.1 dependency. It's the Rusty Stack source of truth, not upstream source or another binary. Qualify that same version on a compatible Linux/explicit WSL lane. Native Windows requires an authentic owner PE/DLL closure and actual stream; availability of the Windows SDK does not supply it. |

## Explicit AMD PyTorch review candidates (2026-12-27)

These are separate, read-only review records, not installable catalog
components. Keep the CLI manifest's ROCm 7.14.1, PyTorch 2.13.0 and Triton
3.7.0 unchanged, and do not change the pinned owner Rusty Llama release
or its ROCm 7.2.1 dependency. The existing CLI's
`https://download.pytorch.org/whl/rocm7.14/torch/` index did not list
a 2.13.0 ROCm7.14 Linux x64 wheel; it listed 2.14.0, 2.14.1 and 2.15.0.
The matching publisher-hashed CP313 metadata for PyTorch 2.14.1
(SHA-256 `211b59d98462e856ef285c26e5ee494568a5e442b491e9aa033fe8a2b7b7920b`)
requires `rocm[device-all,libraries]==7.14.*` and
`triton-rocm~=3.8.0` on Linux (Python < 3.15). This is not a safe
substitute for the pinned Triton 3.7.0 generation.

| Explicit review | Evidence and limits |
| --- | --- |
| Native Linux / x64 CP312 or CP313 / gfx1100 or gfx1030 | AMD's [7.14.1 framework table][AMD 7.14.1 frameworks] lists PyTorch 2.12.0 and its [PyTorch install guide][AMD PyTorch setup] specifies the selected-device 2.12.0+rocm7.14.1, torchvision 0.27.0+rocm7.14.1 and torchaudio 2.11.0+rocm7.14.1 tuple. Direct reads of the [AMD multi-arch Torch index] and matching vision, audio and selected-device overlay subindexes returned the exact x64 CP312/313 binary names. None of these observed entries carried whole-file SHA-256 or PEP 658 metadata; the runtime selector was listed as `rocm-7.14.1.tar.gz`, not a prebuilt wheel. Architecture listing is not per-SKU, OS/driver or installed hardware qualification. |
| Native Windows / x64 CP313 / gfx1100 | The [10.2 Windows framework table][Windows framework table] lists PyTorch 2.15.0 for gfx1100; AMD's setup guide specifies vision 0.29.2 and audio 2.11.1. First-party [AMD Torch index] lists the matching CP313 Torch and gfx1100 overlay, with vision/audio and vision overlay tagged `py3-none-win_amd64`. The earlier static closure audit established missing immutable whole-file hashes and a dynamic runtime selector. The 10.2 SDK archive is not that wheel runtime. |
| Native Windows / x64 CP313 / gfx1030 | First-party gfx1030 Torch and vision overlays are listed, including the 2.15.0 tuple above. The Windows framework table omits gfx1030. This is an artifact-only observation, not a support verdict or an install offer. |

The version-specific Linux gfx1100 CP313 HEAD observations were:
Torch 202,649,421 bytes (AMD object version `sqJOSx03DPtHF.jS6Qw7Cv6T3Ak1E7NM`),
vision 1,106,181 bytes (`csQHsPQqDUQDU.C.t5ZiXZNX7EOGyM5E`),
audio 1,455,345 bytes (`h_UOs4eZ0I9n_TkHolTN3jr4bOCICGuf`),
Torch overlay 51,006,203 bytes (`PpFW8we7tXfXPoeCpAFTyO99CCFXtjz.`),
and vision overlay 140,768 bytes (`55hpvD0YwnlUbgy0oNAuJQr4AxEeDhil`).
The headers provided CRC32/composite checksums, not whole-file SHA-256.
A bounded read of AMD's 24,350-byte ROCm selector source object
`384V8qGdWTaKGtxYmHITfjFSA_cVceK3` yielded independently calculated
SHA-256 `ffea97f6a9da9987a9260f9e635995b27a44dd6985d1b2b1663431356aaf669b`.
Its package metadata names `rocm-sdk-core==7.14.1` plus corresponding
libraries and device extras including gfx1100/gfx1030. No code was run
and no binary wheel bodies were fetched. This is versioned source
evidence, not a vendor signature or a sealed runtime wheelhouse.

Before enabling these native reviews for installation, verify a complete
binary wheel closure (not just the five displayed top-level/device
artifacts), build and pin any runtime selector outside the user's environment,
and verify hashes and the exact target. Use a separate named environment with
ordinary user authority; do not resolve from PyPI as a fallback, perform a
system SDK/driver change, alter the owner Llama runtime, or silently upgrade
Triton. Local package metadata, SDK presence and an import are not
readiness: the actual mapped AMD runtime, selected GPU, synchronized finite
forward/backward results and durable receipt must be demonstrated.

[AMD 7.14.1 frameworks]: https://rocm.docs.amd.com/en/docs-7.14.1/about/release-notes.html#ai-ecosystem-support
[AMD PyTorch setup]: https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html
[AMD multi-arch Torch index]: https://repo.amd.com/rocm/whl-multi-arch/torch/

## Existing Windows recipe boundary

These are the five normal native entries and the separate internal-only
recipe. See the [Windows product guide] and [older source ledger] for the
current implementation and scoped prerequisites.

| Exact Windows recipe | Pin and actual app boundary |
| --- | --- |
| `rocm@10.2.0` | [AMD native multiarch tarball], 5,617,984,006 compressed bytes; independently pinned SHA-256 `cac6dc4b98cd22308b3a98fb2a19015e895693b90f7a7c51cf943a228130518a`. This is not an AMD-published signature. Existing install is app-owned staged SDK only. Require ordinary Windows policy, existing compatible driver, x64 VC++ runtime, selected AMD adapter and known HIP buffer readback for a device result. This audit did not qualify a complete ordinary-user SDK install or physical compute. |
| `onnxruntime-directml@1.24.4` | Official CP313 x64 wheel SHA-256 `2f1031cb2281e5b27cca9efe0b9399317c7286e4d226f7a79d4ab79bbd94d19e`, separate locked venv. Verify a numeric graph on the intended AMD adapter with CPU fallback disabled. Not the Linux ROCm EP or the Windows ML AMDGPU EP. [DirectML requirements] · [DirectML 1.24.4 files] |
| `mpi4py@4.1.2` | Official CP313 x64 SHA-256 `f984aa35d61fd95c7aa49829f94c3d61bb9ec2272bd8e404ae8d1ea84b620b58`. Requires independently installed Microsoft MPI runtime (Microsoft documents 10.1.3). Existing test design verifies two CPU ranks and a known collective; no GPU-aware claim. [mpi4py 4.1.2 files] · [Microsoft MPI] |
| `wandb@0.30.0` | Official x64 wheel SHA-256 `217bde0a7c49482f26166a1a7bee760bb9e2658135b2d45a33aacabffec68817`; separate locked CP313 venv, deterministic offline artifact, no login or upload. [W&B 0.30.0 files] |
| `amd-nr-launcher@0.3.5.129` | **Stale download pin.** Existing expected file was 78,790,064 bytes, SHA-256 `0819e172e0de0b7f6e90a19f00388cb7cb7efc16c57db4c6b6b62e2494710ccd`. The [publisher's exact tag] now lists only `.130`, 78,859,288 bytes, SHA-256 `cc932f0c0a9f503d563a15c69131294fb3811d77812fcf078e145092aaf66bb9`. Keep the stale failure visible; do not repin or fetch the replacement automatically. Review permitted use, publisher identity, exact binary and Windows attachment/Authenticode policy independently before any replacement. Retain verification/removal for existing exact generations. Neither installing the launcher nor a hash match activates a neural runtime. |
| `amd-nr-stage@0.3.4.2-port.1` (internal-only) | Separate attributable GPL port of selected PFM image stages, not the launcher or neural/game payload. The [exact Windows job] passed native standalone CPU and WARP source/fixture tests, then could not verify the installed GUI filename control before a trusted write. These results do not prove the installed end-to-end picker path or physical GPU, neural, or in-game operation. No internal binary in normal packages. |

## Prioritized implementation and qualification

1. **Verify the existing native foundation first.** Complete installed
   SDK/DirectML/MPI/W&B checks and keep the launcher asset failure visible.
   Never disable Windows security, silently install a driver or system
   prerequisite, or remove an older HIP SDK. Upstream [AMD NR HIP 7.2
   guidance] for RX 6000 and [AMD Windows SDK preparation] for 10.2 are
   different paths. For coexistence validate both install/remove orders with
   the existing legacy SDK and user PATH intact; record process-local DLL
   binding and the exact loaded version in each genuine workload.
2. **Stage separately pinned native candidates.** Prioritize native Torch
   with an audited complete ABI-specific lock, then bitsandbytes and ComfyUI
   in their own checked environments. Publish a generation only after exact
   artifact verification, Windows policy and an appropriate live workload;
   no generic opening/execution of downloaded material. Update by staging
   and testing a new generation while retaining the current one. Roll back
   by switching back to a known good owned generation or deactivating the new
   one into a recovery folder. Preserve unrelated files, settings, tooling and
   packages; do not promise an automated rollback the current app lacks.
   Test interrupted staging and cleanup, cancellation, hash refusal, wrong
   ABI/adapter, and recovery. Scope Textgen and Local Studio as external,
   explicitly chosen clients unless independently proven otherwise.
3. **Review WSL independently of Windows recipes.** Require explicit review
   of a concrete Windows-observed WSL 2 distribution and safe failure if the
   default or eligibility changes before dispatch. Browsing or a remembered
   target is not permission to start the guest. Existing Linux and Flatpak
   behavior must stay unchanged. Keep current native Windows owner-fork,
   vLLM and WSL inference states distinct.
4. **Proposed WSL peer bridge, not shipped.** Use a reviewed signed/hashed
   companion and a fixed distribution/executable binding over scoped,
   framed private stdio. Prove per-install identity and current session,
   then allow only bounded typed model/service lifecycle requests against an
   authenticated app-owned guest peer. Keep secrets and paths out of UI
   reports, argv and logs. No arbitrary shell, commands, credential
   propagation, implicit listeners, NAT changes or firewall changes.
   An explicitly requested exposure mode would need its own review of an
   exact address/port, authentication, lifecycle and stop/revocation behavior;
   loopback discovery alone does not authenticate a peer. Test wrong or
   replaced distributions, stale or spoofed peer/session, bounded real
   stream, cancellation, disconnect/removal, and parity with unchanged
   Linux/CLI paths before marking the feature ready.

[Linux manifest]: ../../rusty-stack/src/core/fixtures/baseline_manifest.json
[Linux installer path]: ../../rusty-stack/src/installer.rs#L5366-L5394
[Windows product guide]: ../WINDOWS.md
[older source ledger]: windows-native-sources.md
[AMD HIP device mapping]: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/shared/hipsdk/reference/system-requirements.html
[ROCm 10.2 compatibility]: https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html
[AMD GPU specifications]: https://rocm.docs.amd.com/en/docs-10.2.0/reference/gpu-specs.html
[AMD's driver release]: https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-WIN-26-11-2.html
[7.14.1 installer]: https://rocm.docs.amd.com/en/docs-7.14.1/install/rocm.html
[ROCm 10.2 WSL]: https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html#install-wsl2-and-ubuntu-26-04
[ROCDXG 7.2.1 production guide]: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html
[Microsoft WSL networking]: https://learn.microsoft.com/en-us/windows/wsl/networking
[AMD ROCm install]: https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html
[AMD SMI]: https://github.com/ROCm/amdsmi
[AMD ADLX]: https://gpuopen.com/adlx/
[AMD Torch index]: https://stable.repo.amd.com/rocm/pytorch/whl-next/torch/
[AMD's gfx1030 index]: https://stable.repo.amd.com/rocm/pytorch/whl-next/amd-torch-device-gfx1030/
[Windows framework table]: https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html#ai-ecosystem-support
[Triton 3.7.0 files]: https://pypi.org/project/triton/3.7.0/#files
[MIGraphX EP]: https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html
[Legacy ROCm EP]: https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html
[Windows ML providers]: https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers
[AMD MIGraphX]: https://github.com/ROCm/AMDMIGraphX
[AMD MIGraphX documentation]: https://rocm.docs.amd.com/projects/AMDMIGraphX/en/latest/
[FlashAttention upstream]: https://github.com/Dao-AILab/flash-attention#amd-rocm-support
[ROCm FlashAttention fork]: https://github.com/ROCm/flash-attention
[mpi4py install]: https://mpi4py.readthedocs.io/en/stable/install.html
[Microsoft MPI]: https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi
[NVIDIA Megatron docs]: https://docs.nvidia.com/megatron/nightly/get-started/install.html
[AMD Megatron fork]: https://github.com/ROCm/Megatron-LM
[AITER 0.1.30.post2]: https://github.com/ROCm/aiter/releases/tag/v0.1.30.post2
[DeepSpeed 0.19.7]: https://pypi.org/project/deepspeed/0.19.7/#files
[DeepSpeed platform docs]: https://github.com/deepspeedai/DeepSpeed#windows
[vLLM GPU docs]: https://docs.vllm.ai/en/v0.31.0/getting_started/installation/gpu/
[PyPI 0.50.2]: https://pypi.org/project/bitsandbytes/0.50.2/#files
[upstream ABI table]: https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/docs/source/installation.mdx#amd-rocm-rocm
[W&B 0.30.0 files]: https://pypi.org/project/wandb/0.30.0/#files
[ComfyUI v0.47.0]: https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.47.0
[ComfyUI Windows AMD instructions]: https://docs.comfy.org/installation/comfyui_portable_windows
[Local Studio v3.0.3]: https://github.com/sybil-solutions/local-studio/releases/tag/v3.0.3
[Textgen v4.9]: https://github.com/oobabooga/textgen/releases/tag/v4.9
[exact upstream AMD requirements]: https://github.com/oobabooga/textgen/blob/v4.9/requirements/full/requirements_amd.txt
[owner release]: https://github.com/scooter-lacroix/Stan-s-ML-Stack/releases/tag/llama-hip-8317454b64456fd372b21f6218f435376578b49c
[AMD native multiarch tarball]: https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-multiarch-10.2.0.tar.gz
[DirectML requirements]: https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html
[DirectML 1.24.4 files]: https://pypi.org/project/onnxruntime-directml/1.24.4/#files
[mpi4py 4.1.2 files]: https://pypi.org/project/mpi4py/4.1.2/#files
[publisher's exact tag]: https://api.github.com/repos/3zwr1/AMD-NR---OptiScaler/releases/tags/Alpha0.3.5.8.30
[exact Windows job]: https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47118203377/job/144294836730
[AMD NR HIP 7.2 guidance]: https://github.com/danielblnc/DLSS-NR-on-AMD/releases/tag/v0.6.0
[AMD Windows SDK preparation]: https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html#prepare-windows-for-rocm-installation
