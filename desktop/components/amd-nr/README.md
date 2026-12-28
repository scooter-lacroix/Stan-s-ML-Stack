# Rusty Stack offline AMDNR image stages (internal QA)

This is a **modified standalone port**, not the original AMDNR application,
not an upscaler/denoiser, and not a neural runtime. It processes only local
files explicitly chosen by the operator. It does not inspect a screen,
game, or another process. It needs no model, weights, game install, external
runtime, extra driver, service, elevated permission, or network access.

## Modification notice and attribution

**Modified 2026-12-02 by Rusty Stack.** This offline port rewrites the
pinned post-denoise composition, signed SDR transfer, spatial residual
resolve and narrowed residual-temporal stabilization as standalone CPU/D3D11 routines for operator-selected PFM files.
It is not the original AMDNR program and does not reproduce its full
released runtime, inference, frame generation, or game integration.

AMDNR by 3zwr1 - https://github.com/3zwr1/AMD-NR---OptiScaler

Copyright (c) 2026 3zwr1 (AMDNR). This standalone component is
GPL-3.0-or-later. Its [GPL terms](COPYING), original source copyright
notices and unmodified [AMDNR notice](AMDNR_NOTICE.txt) are preserved.
The upstream notice's GPLv3 section 7(b), (c) and (e) terms cover
attribution, marking modified versions and the use of names and logos.
The credits below are preserved under those terms; inclusion identifies
upstream provenance, not endorsement or inclusion of separate runtimes.
This is an internal owner-held candidate, not a release.

The desktop's hardware self-test privately binds its local-session proof to
the DXGI adapter that handled the actual fixture. Desktop image dispatches
reuse that exact adapter or stop before saving; they do not switch to a
different GPU or to software. WARP and standalone reports contain no
adapter identifier, and a full-strength mix copy does not open any GPU.
For an earlier internal bundle, explicitly deactivate the old managed
generation before installing the new helper. Neither action overwrites it.

### Upstream credits (AMDNR notice §5)

Transcribed from upstream §5. References below to “this repository,”
permissions and the host refer only to the upstream project. This port
does not include the separate runtimes, their API headers or assets,
and does not claim the permissions granted to upstream.

* OptiScaler - the OptiScaler contributors (GPL-3.0).
* Dagherbou (OptiScaler_DLSSNR), wilsjo2 (OptiScaler-DLSSNR-PreSR-Multipass),
  Matheus (dlss-5-amd) and TheAutomatic (dlss-5-amd-project) - the DLSS-NR and
  pre-SR code that AMDNR's base derives from, including the 25-100% NR
  resolution and its residual resolve, the graphics-state snapshot bookkeeping
  and the ToggleKey binding (GPL-3.0).
* danielblnc (Daniel Blanco) - DLSS-NR on AMD, a closed-source runtime. It is a
  separate program, distributed with its author's permission under his own
  terms, and is not part of this repository.
* lmxxf (Kien) - the lmxxf network port, kernels and runtime (MIT; see
  lmxxf_LICENSE.txt), including the portions contributed to lmxxf by
  TheAutomatic (MIT). The lmxxf-based runtime is a separate package and is not
  part of this repository; only the API header the host compiles against is.
* RenoDX by clshortfuse (Carlos Lopez Jr.) - the colour composition maths (MIT;
  see RenoDX_ATTRIBUTION.txt).
* Zach Hembree (DarkHelmet) - FSR Ray Regeneration for OptiScaler (branch
  ffx-denoise-experimental), the origin of AMDNR's Ray Regeneration path;
  burak113 - the continuation of that branch AMDNR ported from (commit 3da4808,
  2026-09-19). Both GPL-3.0.
* Coldwood1026 - XeFGUnlock, the base of the built-in XeFG multi-frame unlock
  (GPL-3.0).
* Nukem9 - dlssg-to-fsr3 (GPL-3.0).
* Dear ImGui (Omar Cornut) and the other third-party libraries under external/
  and OptiScaler/include/ - under their own licences, as shipped by their
  authors.
* AMD FidelityFX, Intel XeSS and Microsoft DirectX - under their own licences.
* NVIDIA - DLSS and the neural network's design and weights belong to NVIDIA.
  AMDNR is not affiliated with NVIDIA or AMD.

## Provenance and exact scope

- [DetailColourMix.h](https://github.com/3zwr1/AMD-NR---OptiScaler/blob/f1fbfac5846987aae5adbf41a980aea82006a11d/main/AMDNR-source/optiscaler/dlssnr/amd/DetailColourMix.h):
  original post-denoise composition. Given a pre-denoise baseline and an
  already denoised image, use Rec.709 luminance to determine how much of
  the denoised brightness to retain; independently mix original and model
  chroma at that target brightness. Preserve the denoised alpha in the
  compute stage (RGB PFM does not store alpha). Preserve the upstream
  denominator floor, finite half-float-range clamp and exact
  full-strength passthrough. A nonfinite input pixel uses the original
  denoised pixel, matching the upstream composition.
- [ColorEncoding.h](https://github.com/3zwr1/AMD-NR---OptiScaler/blob/f1fbfac5846987aae5adbf41a980aea82006a11d/main/AMDNR-source/optiscaler/dlssnr/amd/ColorEncoding.h):
  original signed SDR transfer primitives. Decode/encode each RGB channel
  with the piecewise sRGB transfer or gamma 2.2; extend it by sign for SDR
  intermediate values. Preserve compute-stage alpha. This is neither gamut
  conversion nor HDR tone mapping. Nonfinite transfer samples are retained
  explicitly instead of inventing replacement pixels.
- [AmdPreSr.cpp, ResolveShader only](https://github.com/3zwr1/AMD-NR---OptiScaler/blob/f1fbfac5846987aae5adbf41a980aea82006a11d/main/AMDNR-source/optiscaler/dlssnr/amd/AmdPreSr.cpp):
  subtract the aligned low-resolution originals from the supplied edited
  images, and lift only that correction onto the full-resolution original.
  This is AMDNR's 16-tap Catmull–Rom resolve, including its inner 2×2 ringing
  bound, single-scalar chroma-preserving cap, source-footprint confidence,
  optional border fade and final [0, 65,504] clamp. Full-resolution detail
  and compute-stage alpha are retained; there is no inference or capture.
- [TemporalStability.h, TemporalStabilityShader residual path](https://github.com/3zwr1/AMD-NR---OptiScaler/blob/f1fbfac5846987aae5adbf41a980aea82006a11d/main/AMDNR-source/optiscaler/dlssnr/amd/TemporalStability.h):
  stabilize a supplied edit, not the picture, across full-rate input
  frames with `residualTemporal > 0.5`, `interleaved == 0` and
  `staticRelax == 0`. Use 3×3 nearest-depth motion borrowing, bilinear
  reprojected history with supplied pixel jitter, depth comparison,
  impossible-motion rejection, a bounded correction versus this frame,
  and a chroma-preserving common residual cap/floor. Credit to hhkbble
  for the common cube-scaling floor fit, as the upstream shader notes.
  This does not implement the interleaved, held-frame, adaptive
  still-surface or edit-accumulation modes, motion estimation, depth
  generation, proprietary inference or runtime capture.
- These implementations are newly written CPU and D3D11 dispatch ports of
  the licensed math. They run on app-owned structured buffers. Offline
  I/O explicitly uses 32-bit floating-point PFM; it does not apply the
  upstream GPU surface's half-float quantization.
- The upstream [pinned source README](https://github.com/3zwr1/AMD-NR---OptiScaler/blob/f1fbfac5846987aae5adbf41a980aea82006a11d/main/AMDNR-source/README.md)
  describes its broader corresponding DLL snapshot as 0.3.4.2; the
  source files above are present in the exact
  [Alpha0.3.5.8.30 tag](https://github.com/3zwr1/AMD-NR---OptiScaler/releases/tag/Alpha0.3.5.8.30).
  Do not infer current binary equivalence or unpublished features from
  these pinned source sections. The separate neural models/runtimes are
  excluded, as are input hooks, injection, and game/desktop capture. See
  [provenance.json](provenance.json) for exact git and SHA-256 identifiers.

## Native Windows executable and file interface

Build with Visual Studio 2022 x64 C++, Windows SDK and CMake:

```powershell
cmake -S desktop/components/amd-nr -B build/amdnr -A x64
cmake --build build/amdnr --config Release
ctest --test-dir build/amdnr -C Release --output-on-failure
cmake --install build/amdnr --config Release --prefix dist/amdnr-staff-only
```

The target is `rusty-amd-nr-stage.exe`. Windows system Direct3D, DXGI and
D3DCompiler supply the native backend. The build downloads nothing and
uses the static MSVC CRT. The `warp` software Direct3D adapter runs the
same compute shader; it is not a CPU-reference run. `hardware` must
select an actual Direct3D adapter; it does not fall back to software.
Report adapter vendor and measured results, not untested GPU compatibility.

```text
rusty-amd-nr-stage.exe version
rusty-amd-nr-stage.exe probe --backend warp
rusty-amd-nr-stage.exe self-test --backend warp
rusty-amd-nr-stage.exe mix --backend warp --base earlier.pfm --denoised result.pfm --output composed.pfm --detail 0.65 --colour 0.25
rusty-amd-nr-stage.exe transfer --backend warp --input signed-linear.pfm --output srgb.pfm --curve srgb-encode
rusty-amd-nr-stage.exe residual --backend warp --base full.pfm --low-base low.pfm --low-edited edited.pfm --output resolved.pfm --strength 0.8 --limit 0.25 --fade 0.02
```

Every command requires a supported exact flag set. Successful commands
except help write one versioned JSON object to stdout; errors produce one
JSON object to stderr and exit 1 (runtime/I/O) or 2 (usage). `version`
identifies the component and pinned upstream revision; `probe` and
`self-test` report the requested backend, vendor ID and sample count
(`probe` has zero observations). A `mix` or `transfer` result has image
dimensions and a `dispatched` flag. The upstream inert mix at detail 1 and
colour 1 copies the denoised samples without instantiating a device; it
writes `dispatched:false` and **does not prove backend availability**.

Inputs: three-channel `PF` PFM, same dimensions, matching image alignment
and color primaries. Binary endian and scale markers are honored. Mix
accepts finite signed RGB within the source half-float domain,
±65504; transfer accepts signed SDR ±1. PFM has no alpha/gamut field,
so it supplies opaque alpha internally. Preserve PFM row order, normalize
the output to little-endian unit scale, and leave both originals untouched.
The output must be a new file; successful writes are promoted without
overwriting existing paths. Input is bounded to 16,384 on each axis and
67,108,864 pixels, processed in re-used batches of at most 131,072 pixels.
There is no timer, background task, network, implicit path search or
runtime download.

**Residual inputs:** aligned RGB scene-linear PFM. The two low-resolution
inputs must match each other and be no larger than `--base` on either axis;
different sizes and same-size inputs are supported. All samples in this
stage must be finite within ±65,504. Strength and relative magnitude limit
are in [0,1]; zero limit disables the cap. Fade is a normalized edge band
in [0,0.5]; zero disables fading. Zero strength still executes the original
output clamp. The runner holds only output bands with bounded low-resolution
halos, not all three complete images. It does not infer the edited image.

## Independent temporal CLI lane

```powershell
# From the private CMake install directory. Supply only files you own.
./rusty-amd-nr-stage.exe temporal-self-test --backend warp

# Frame 0 starts a shot. The earlier history path arguments are not read.
./rusty-amd-nr-stage.exe temporal --backend warp --base frame0-base.pfm --edited frame0-edited.pfm --geometry frame0-motion-depth.pfm --output-dir result0 --alpha .5 --cap .25 --jitter-x 0 --jitter-y 0 --depth normal --reset yes

# Frame 1 consumes the produced correction and frame 0's geometry, not its colour.
./rusty-amd-nr-stage.exe temporal --backend warp --base frame1-base.pfm --edited frame1-edited.pfm --geometry frame1-motion-depth.pfm --history result0/history.pfm --previous-geometry frame0-motion-depth.pfm --output-dir result1 --alpha .5 --cap .25 --jitter-x 0 --jitter-y 0 --depth normal --reset no
```

Each command must return `status: "completed"`. Frame zero reports
`historyEligible: false` and writes `result0/colour.pfm` (unchanged edited
colour) plus an all-zero `result0/history.pfm`. Frame one should report
`historyEligible: true` and writes the corrected colour and next signed
history, with per-pixel use gated by geometry. The receipt does not claim
every pixel used history. Re-running against either existing result directory
must fail and leave both of its outputs intact.

The Temporal operation is available in the owner-held CLI and in the
internal desktop's Gaming image-stage dialog. The normal desktop installer
does not include this component. It is not a denoiser, sequence generator,
or drop-in for in-game rendering.

Process each frame in order using exactly aligned full-resolution RGB PFM
planes. Supply a fresh edited frame each time. Current geometry R/G are
signed motion offsets from the current pixel to its previous position in
PFM file grid pixels; positive Y advances *file rows*, normally from
bottom toward top. B is depth [0,1] or NaN; choose `normal` for near=small
or `reversed` for near=large. Prior geometry contributes its depth only.
Prior residuals are signed correction values, not earlier rendered
colours. `--jitter-x/y` are relative grid offsets in [-4,4] pixels.
`--alpha` is the allowed old-edit contribution; `--cap 0` disables the
optional relative residual cap, not the upstream disagreement bound.
With finite previous depth, invalid current depth rejects that history.
Nonfinite previous depth alone permits history, as in this upstream
branch; nonfinite previous RGB or impossible/nonfinite motion rejects
it. No inferred motion, depth, edits or elapsed frames are used.

Choose `--reset yes` on the initial frame, a shot cut, or any alignment
or mode change; output is its edited frame and zero residual history.
Reset uses only the three current-frame inputs. With `--reset no`,
supply both the previous geometry guide and the prior `history.pfm`.
In the internal desktop use **Stabilize correction across frames** and
select **Reset history** or **Carry forward** before opening the Windows
file dialogs. The new result folder contains both files or is not saved.
Its verified hardware backend is limited to the same adapter in that
desktop session.
`--alpha 0` also copies the edited frame and resets residual history. Reset
and zero weight check the current base and geometry headers and do not
read prior-frame samples; the internal desktop asks for the prior pair
only in Carry forward mode. On the following frame pass the preceding
`history.pfm` and its
geometry as the two previous inputs. The output directory must be new:
`colour.pfm` and `history.pfm` publish together without replacement on
Windows or on Linux filesystems supporting `renameat2(RENAME_NOREPLACE)`.
Input colors accept signed ±65,504 and prior residuals may reach ±131,008
from valid opposite-signed inputs. The branch does not apply a final
half-float clamp to these float32 results. Source bounds are preserved,
not retrofitted into output. Keep the frame extent at most 16,384 pixels
on either axis and 16,777,216 total so one packed random-access prior
plane is at most 256 MiB. All current planes are processed in row bands
with a one-row geometry halo. WARP/hardware uploads just one immutable
prior texture per input frame and reports real device or shader failure;
it does not fall back silently. There is no GUI integration in this lane.

## Verification

`self-test` compares against independently calculated color vectors
(including alpha, invalid-pixel bypass, blend math and signed transfer)
and odd-sized multi-workgroup CPU/Direct3D comparisons.
[The package QA fixture](../../packaging/qa/amd-nr-stage.test.py) also
opens and checks produced PFM files, batch crossing, Unicode paths,
endianness/scale, invalid inputs and output overwrite protection. Run
WARP on native Windows before passing the component acceptance gate;
record an actual hardware run separately if such an adapter is available.

The separate `temporal-self-test` checks analytical multiframe reset and
recurrence, reprojection, and invalid HDR/depth/motion. It does not
change the spatial 282-sample receipt. To test actual sequential PFM
file I/O, reversed depth, NaNs, cap/floor, atomic output and halo across
a second band, run
`python desktop/packaging/qa/amd-nr-temporal.test.py PATH_TO_EXE --backend cpu`
and repeat with `--backend warp` on a native Windows host. These are
algorithm and format receipts, not live content, driver or display tests.
