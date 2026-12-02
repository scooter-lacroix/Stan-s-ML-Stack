# Rusty Stack offline AMDNR image stages (internal QA)

This is a **modified standalone port**, not the original AMDNR application,
not an upscaler/denoiser, and not a neural runtime. It processes only local
files explicitly chosen by the operator. It does not inspect a screen,
game, or another process. It needs no model, weights, game install, external
runtime, extra driver, service, elevated permission, or network access.

## Modification notice and attribution

**Modified 2026-12-02 by Rusty Stack.** This offline port rewrites the
pinned post-denoise composition, signed SDR transfer and spatial residual
resolve as standalone CPU/D3D11 routines for operator-selected PFM files.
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

## Verification

`self-test` compares against independently calculated color vectors
(including alpha, invalid-pixel bypass, blend math and signed transfer)
and odd-sized multi-workgroup CPU/Direct3D comparisons.
[The package QA fixture](../../packaging/qa/amd-nr-stage.test.py) also
opens and checks produced PFM files, batch crossing, Unicode paths,
endianness/scale, invalid inputs and output overwrite protection. Run
WARP on native Windows before passing the component acceptance gate;
record an actual hardware run separately if such an adapter is available.
