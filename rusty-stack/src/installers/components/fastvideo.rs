//! FastVideo installer — native Rust build for ROCm gfx11 support.
//!
//! Clones scooter-lacroix/FastVideo and checks out an audited immutable commit,
//! then builds both Python distributions against Rusty's managed ROCm environment.
//!
//! Instead of delegating to `./build.sh --rocm` (which calls `uv pip install`
//! without `--system` and fails outside a venv), this module replicates the
//! build steps individually with proper env var injection and pip prefix
//! handling consistent with the rest of the rusty-stack installer ecosystem.
//!
//! # Validation Assertion
//!
//! - **VAL-INSTALL-050**: FastVideo builds from fork with ROCm gfx11 support

use std::path::{Path, PathBuf};

const FASTVIDEO_REPO: &str = "https://github.com/scooter-lacroix/FastVideo.git";
pub const FASTVIDEO_COMMIT: &str = "1d277a9b03a86abba53d08e0969117e1b7466f61";
const FASTVIDEO_BUILD_DIR: &str = "/tmp/FastVideo_ROCm_build";

/// Vendored, shipped copy of the audited fork inside the Stan's ML Stack
/// package (`Fork/FastVideo` submodule). Installs prefer it over the network:
/// the package ships its own kernel sources exactly as it does for FreeToken
/// and llama.cpp-turboquant-hip.
pub const FASTVIDEO_VENDORED_RELATIVE: &str = "Fork/FastVideo";

/// `MLSTACK_FASTVIDEO_SOURCE` overrides every default source resolution so an
/// operator can point one install at a specific audited checkout.
const FASTVIDEO_SOURCE_ENV: &str = "MLSTACK_FASTVIDEO_SOURCE";

fn git_head_at(path: &Path) -> Option<String> {
    if !path.join(".git").exists() {
        return None;
    }
    let output = std::process::Command::new("git")
        .arg("rev-parse")
        .arg("HEAD")
        .current_dir(path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let head = String::from_utf8(output.stdout).ok()?.trim().to_string();
    (!head.is_empty()).then_some(head)
}

fn is_network_url(source: &str) -> bool {
    source.starts_with("http://") || source.starts_with("https://")
}

/// Resolve where to clone FastVideo from, preferring shipped/vendored state.
///
/// Order: explicit env override (`MLSTACK_FASTVIDEO_SOURCE`, only when it is a
/// repo pinned at the audited commit) → nearest ancestor holding
/// `Fork/FastVideo` at that commit → upstream GitHub fork URL. The returned
/// value must be byte-identical in meaning for later audits: whatever wins,
/// the immutable-source policy still verifies the checked-out tree against
/// [`FASTVIDEO_COMMIT`] before a single byte compiles.
///
/// A local override is validated relative to the PROCESS cwd (`git_head_at`
/// runs with `current_dir(path)`, which is what makes `.`/`../x` work), but
/// `git_clone` resolves the returned string from
/// [`FASTVIDEO_BUILD_DIR`], not the cwd. Returning it as-given therefore
/// validated one repository and cloned from a different, nonexistent one.
/// Accepted overrides are absolutized against the cwd before being returned.
fn resolve_repo_source(
    search_roots: &[PathBuf],
    env_override: Option<&str>,
    commit: &str,
) -> String {
    if let Some(dir) = env_override.map(str::trim).filter(|dir| !dir.is_empty()) {
        let path = Path::new(dir);
        if git_head_at(path).as_deref() == Some(commit) {
            // Already absolute → unchanged. Relative → anchored to the cwd
            // that just validated it. No canonicalize(): the accepted string
            // must stay recognisable in install logs.
            return std::env::current_dir()
                .map(|cwd| cwd.join(path).to_string_lossy().into_owned())
                .unwrap_or_else(|_| dir.to_string());
        }
    }
    for start in search_roots {
        let mut cursor = start.clone();
        for _ in 0..8 {
            let candidate = cursor.join(FASTVIDEO_VENDORED_RELATIVE);
            if git_head_at(&candidate).as_deref() == Some(commit) {
                return candidate.to_string_lossy().into_owned();
            }
            match cursor.parent() {
                Some(parent) => cursor = parent.to_path_buf(),
                None => break,
            }
        }
    }
    FASTVIDEO_REPO.to_string()
}

/// Leave one CPU free and never run more than four compile jobs.
pub fn max_jobs_for_parallelism(nproc: usize) -> usize {
    nproc.saturating_sub(1).clamp(1, 4)
}

fn is_valid_gpu_arch(arch: &str) -> bool {
    arch.strip_prefix("gfx")
        .is_some_and(|suffix| !suffix.is_empty() && suffix.chars().all(|ch| ch.is_ascii_hexdigit()))
}

/// Is this mask token a DEVICE identity rather than a position?
///
/// Only the `GPU-<uuid>` form qualifies: that is what `gpu.rs` writes into
/// `ROCR_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES` (sysfs `unique_id` prefixed
/// with `GPU-`, matching rocminfo's `Uuid`). Everything else that is not a
/// positional index is malformed, and `select_visible_gpu_archs` fails closed
/// on it — this predicate must NOT be loosened into a "looks hexish" guess, or
/// a typo like `bad` starts passing itself off as a device mask again.
fn is_device_token(token: &str) -> bool {
    token.strip_prefix("GPU-").is_some_and(|uuid| {
        !uuid.is_empty()
            && uuid
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '-')
    })
}

fn push_normalized_archs(archs: &mut Vec<String>, value: &str) {
    for arch in value
        .split(|ch: char| ch == ';' || ch == ',' || ch.is_ascii_whitespace())
        .map(str::trim)
        .filter(|arch| is_valid_gpu_arch(arch))
    {
        if !archs.iter().any(|existing| existing == arch) {
            archs.push(arch.to_string());
        }
    }
}

/// Apply the first configured visibility mask to enumerated discrete GPUs.
pub fn select_visible_gpu_archs(
    enumerated_archs: &[String],
    rocr_visible_devices: Option<&str>,
    hip_visible_devices: Option<&str>,
    cuda_visible_devices: Option<&str>,
) -> Vec<String> {
    let mask = [
        rocr_visible_devices,
        hip_visible_devices,
        cuda_visible_devices,
    ]
    .into_iter()
    .flatten()
    .map(str::trim)
    .find(|value| !value.is_empty());

    // Three token kinds, three DIFFERENT outcomes. Conflating the last two is
    // exactly what made a malformed mask (`"bad,9"`) return every enumerated
    // arch instead of failing closed:
    //
    //   1. Device tokens (`GPU-<uuid>`) select DEVICES, not positions, so the
    //      positional mapping is meaningless. Superset fallback to every
    //      enumerated arch is correct: the per-device probe then covers
    //      exactly the visible cards.
    //   2. A malformed token (neither a `GPU-` UUID nor a number) is operator
    //      error. FAIL CLOSED — empty result — matching the stale-UUID policy
    //      in gpu.rs: an unresolvable mask must never widen the build to cards
    //      nobody asked for.
    //   3. Numeric indices that are ALL out of range resolve to nothing, and
    //      that is kept deliberately: an index past the enumerated list is a
    //      lying mask, and widening it would compile an arch the mask excluded.
    //
    // A UUID does NOT bless its numeric neighbours (`"GPU-abc,9"` is still case
    // 2): one bad token rejects the whole mask.
    let mut selected = Vec::new();
    if let Some(mask) = mask {
        let mut saw_token = false;
        let mut unusable = false;
        let mut selects_devices = false;
        for value in mask
            .split(|ch: char| ch == ',' || ch.is_ascii_whitespace())
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            saw_token = true;
            match value.parse::<usize>() {
                Ok(index) => {
                    if let Some(arch) = enumerated_archs.get(index) {
                        push_normalized_archs(&mut selected, arch);
                    }
                }
                Err(_) if is_device_token(value) => selects_devices = true,
                Err(_) => unusable = true,
            }
        }
        if unusable {
            return Vec::new();
        }
        if !saw_token || selects_devices {
            for arch in enumerated_archs {
                push_normalized_archs(&mut selected, arch);
            }
        }
    } else {
        for arch in enumerated_archs {
            push_normalized_archs(&mut selected, arch);
        }
    }
    selected
}

fn discrete_pci_id_to_gfx(device_id: &str) -> Option<&'static str> {
    match device_id
        .trim()
        .trim_start_matches("0x")
        .to_ascii_lowercase()
        .as_str()
    {
        "7550" | "7551" => Some("gfx1201"),
        "7590" => Some("gfx1200"),
        "744c" | "7448" | "7449" | "744a" | "744b" | "745e" => Some("gfx1100"),
        "747e" | "7470" | "7460" | "7461" => Some("gfx1101"),
        "7480" | "7483" | "7489" | "749f" | "73f0" => Some("gfx1102"),
        "73bf" | "73af" | "73a5" | "73a1" | "73a2" | "73a3" => Some("gfx1030"),
        "73df" | "73c3" => Some("gfx1031"),
        "73ff" | "73ef" | "73e0" | "73e1" | "73e3" => Some("gfx1032"),
        "743f" | "7424" | "7421" | "7422" | "7423" => Some("gfx1034"),
        _ => None,
    }
}

/// Discover known discrete AMD GPUs directly from DRM sysfs in stable card order.
///
/// Matching known discrete PCI IDs excludes APUs without relying on the global
/// HSA override, which can otherwise collapse heterogeneous GPUs to one arch.
pub fn detect_discrete_gpu_archs_from_sysfs(drm_root: &Path) -> Vec<String> {
    detect_gpu_archs_from_sysfs(drm_root)
        .into_iter()
        .filter_map(|(_ordinal, device_id)| discrete_pci_id_to_gfx(&device_id).map(str::to_string))
        .collect()
}

/// Every AMD GPU in stable `cardN` order as `(ordinal, PCI device id)`,
/// APUs included.
///
/// This is the list a GPU visibility mask indexes. The mask carries PHYSICAL
/// ROCr ordinals, which count every DRM node starting at 0 — APU included —
/// while [`detect_discrete_gpu_archs_from_sysfs`] returns only the cards it
/// recognizes as discrete, COMPACTED. The two disagree as soon as an APU is
/// present: on an APU+dGPU host the dGPU is ROCr ordinal 1 but index 0 of the
/// compacted list, so resolving a legitimate `ROCR_VISIBLE_DEVICES=1` against
/// the compacted list finds nothing.
///
/// Unknown discrete device ids are kept rather than dropped, because the ordinal
/// has to stay in step with the kernel's enumeration even when this build has no
/// arch mapping for that card.
pub fn detect_gpu_archs_from_sysfs(drm_root: &Path) -> Vec<(usize, String)> {
    let mut cards = match std::fs::read_dir(drm_root) {
        Ok(entries) => entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                let index = name.strip_prefix("card")?.parse::<usize>().ok()?;
                Some((index, entry.path()))
            })
            .collect::<Vec<_>>(),
        Err(_) => return Vec::new(),
    };
    cards.sort_by_key(|(index, _)| *index);

    cards
        .into_iter()
        .filter_map(|(index, card)| {
            let device = card.join("device");
            let vendor = std::fs::read_to_string(device.join("vendor")).ok()?;
            if vendor.trim() != "0x1002" {
                return None;
            }
            let device_id = std::fs::read_to_string(device.join("device")).ok()?;
            Some((index, device_id))
        })
        .collect()
}

/// Resolve the arch list for an INSTALL, refusing an unusable mask.
///
/// Compatibility entry point for callers that only have DRM inventory. DRM
/// card numbers are not canonical ROCr ordinals, so explicit ROCR masks fail
/// closed here. New callers should use `resolve_install_gpu_archs_from_inventory`.
pub fn resolve_install_gpu_archs(
    detected_archs: &[String],
    enumerated_gpus: &[(usize, String)],
    rocr_visible_devices: Option<&str>,
    hip_visible_devices: Option<&str>,
    cuda_visible_devices: Option<&str>,
    gpu_archs_env: Option<&str>,
    gpu_arch_env: Option<&str>,
    detected_primary: Option<&str>,
) -> Result<String, String> {
    // DRM card numbers are not ROCr ordinals. The legacy inventory parameter
    // supplies only cardN and PCI IDs, so it cannot safely resolve a ROCR mask.
    // Keep unmasked installs working, but require the canonical ROCr identity
    // inventory for any explicit physical selection.
    if rocr_visible_devices.is_some_and(|mask| !mask.trim().is_empty()) {
        return Err("cannot resolve ROCR_VISIBLE_DEVICES against DRM card order; use the canonical ROCr identity inventory".into());
    }
    if rocr_visible_devices.is_some_and(|mask| mask.trim().is_empty()) {
        return Err(
            "ROCR_VISIBLE_DEVICES is explicitly empty; refusing to guess FastVideo build GPUs"
                .into(),
        );
    }
    let _ = enumerated_gpus;
    let _ = (hip_visible_devices, cuda_visible_devices);
    Ok(resolve_gpu_archs(
        detected_archs,
        gpu_archs_env,
        gpu_arch_env,
        detected_primary,
    ))
}

/// Resolve FastVideo's build architectures using verified ROCr device identities.
/// Relative HIP/CUDA masks are intentionally not interpreted as physical IDs;
/// absent a ROCr mask, compile for the detected discrete inventory.
pub fn resolve_install_gpu_archs_from_inventory(
    inventory: &[crate::gpu::AmdGpu],
    rocr_visible_devices: Option<&str>,
    gpu_archs_env: Option<&str>,
    gpu_arch_env: Option<&str>,
    detected_primary: Option<&str>,
) -> Result<String, String> {
    resolve_install_gpu_archs_with_visibility(
        inventory,
        rocr_visible_devices,
        None,
        None,
        gpu_archs_env,
        gpu_arch_env,
        detected_primary,
    )
}

pub fn resolve_install_gpu_archs_with_visibility(
    inventory: &[crate::gpu::AmdGpu],
    rocr_visible_devices: Option<&str>,
    hip_visible_devices: Option<&str>,
    cuda_visible_devices: Option<&str>,
    gpu_archs_env: Option<&str>,
    gpu_arch_env: Option<&str>,
    detected_primary: Option<&str>,
) -> Result<String, String> {
    if rocr_visible_devices.is_none()
        && hip_visible_devices.is_none()
        && cuda_visible_devices.is_none()
    {
        let archs: Vec<String> = inventory
            .iter()
            .filter(|gpu| !gpu.is_integrated)
            .filter_map(|gpu| gpu.gfx_arch.clone())
            .collect();
        if archs.is_empty() {
            return Err(
                "no verified discrete GPU architectures are available for FastVideo".into(),
            );
        }
        return Ok(resolve_gpu_archs(
            &archs,
            gpu_archs_env,
            gpu_arch_env,
            detected_primary,
        ));
    }
    let identities: Vec<crate::gpu::GpuIdentity> = inventory
        .iter()
        .map(|gpu| crate::gpu::GpuIdentity {
            rocr_ordinal: gpu.runtime_gpu_ordinal,
            uuid: gpu.uuid.clone(),
            // pci_slot is only BB:DD.F in this detector; do not invent a domain.
            pci_bdf: None,
        })
        .collect();
    let mut selected = if let Some(mask) = rocr_visible_devices {
        match crate::gpu::resolve_rocr_selection(Some(mask), &identities) {
            crate::gpu::GpuSelection::Selected(selected) => selected,
            crate::gpu::GpuSelection::ExplicitEmpty => return Err(
                "ROCR_VISIBLE_DEVICES is explicitly empty; refusing to guess FastVideo build GPUs"
                    .into(),
            ),
            crate::gpu::GpuSelection::Unspecified => unreachable!("mask was Some"),
            crate::gpu::GpuSelection::Invalid(reason) => {
                return Err(format!("cannot resolve FastVideo ROCr selection: {reason}"))
            }
        }
    } else {
        let mut ordered: Vec<(u32, crate::gpu::GpuIdentity)> = inventory
            .iter()
            .zip(identities.iter())
            .filter_map(|(gpu, identity)| {
                gpu.runtime_gpu_ordinal
                    .map(|ordinal| (ordinal, identity.clone()))
            })
            .collect();
        ordered.sort_by_key(|(ordinal, _)| *ordinal);
        if (hip_visible_devices.is_some() || cuda_visible_devices.is_some())
            && ordered.len() != inventory.len()
        {
            return Err(
                "cannot resolve relative HIP/CUDA masks without a ROCr ordinal for every GPU"
                    .into(),
            );
        }
        ordered.into_iter().map(|(_, identity)| identity).collect()
    };
    // ROCm treats HIP_VISIBLE_DEVICES as the primary spelling and CUDA as
    // its compatibility alias, not as a second relative filter. Applying
    // both masks in sequence can turn a valid HIP selection into an invalid
    // ordinal (or silently narrow the selected hardware).
    let effective_mask = crate::gpu::effective_hip_mask(hip_visible_devices, cuda_visible_devices);
    if let Some((layer, mask)) = effective_mask {
        match crate::gpu::resolve_relative_selection(Some(mask), &selected) {
            crate::gpu::GpuSelection::Selected(next) => selected = next,
            crate::gpu::GpuSelection::ExplicitEmpty => {
                return Err(format!(
                    "{layer} is explicitly empty; refusing to guess FastVideo build GPUs"
                ))
            }
            crate::gpu::GpuSelection::Invalid(reason) => {
                return Err(format!("cannot resolve FastVideo {layer}: {reason}"))
            }
            crate::gpu::GpuSelection::Unspecified => {
                unreachable!("relative selector returns selected set for None")
            }
        }
    }
    let archs: Vec<String> = selected
        .iter()
        .filter_map(|identity| {
            inventory
                .iter()
                .find(|gpu| {
                    gpu.runtime_gpu_ordinal == identity.rocr_ordinal
                        && gpu.uuid == identity.uuid
                        && !gpu.is_integrated
                })?
                .gfx_arch
                .clone()
        })
        .collect();
    if archs.is_empty() {
        return Err(
            "effective GPU visibility masks select no verified discrete GPU architecture".into(),
        );
    }
    Ok(resolve_gpu_archs(
        &archs,
        gpu_archs_env,
        gpu_arch_env,
        detected_primary,
    ))
}

/// Resolve a canonical, ordered, semicolon-delimited architecture list.
pub fn resolve_gpu_archs(
    sysfs_archs: &[String],
    gpu_archs_env: Option<&str>,
    gpu_arch_env: Option<&str>,
    detected_primary: Option<&str>,
) -> String {
    let mut archs = Vec::new();
    for value in sysfs_archs {
        push_normalized_archs(&mut archs, value);
    }
    if !archs.is_empty() {
        return archs.join(";");
    }

    for source in [gpu_archs_env, gpu_arch_env, detected_primary]
        .into_iter()
        .flatten()
    {
        archs.clear();
        push_normalized_archs(&mut archs, source);
        if !archs.is_empty() {
            return archs.join(";");
        }
    }

    "gfx1100".to_string()
}

/// Select the effective non-root install user.
pub fn resolve_install_user(sudo_user: Option<&str>, user: Option<&str>) -> Option<String> {
    [sudo_user, user]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|value| !value.is_empty())
        .map(str::to_string)
}

/// Explain the bounded cost before kernel compilation begins.
pub fn fastvideo_build_warning(gpu_archs: &str) -> String {
    format!("[FastVideo] Heavy dual-arch HIP compile for {gpu_archs}; MAX_JOBS capped at 4")
}

/// Functional FastVideo verification run through the selected Python interpreter.
///
/// Each physical ROCr visibility token gets its own child process. Removing the
/// inherited HIP/CUDA masks prevents them from filtering the child's renumbered
/// logical device 0.
pub fn fastvideo_verification_snippet() -> &'static str {
    r#"import os
import subprocess
import sys

probe = r"""
import fastvideo
import torch
from fastvideo_kernel import int8_quant

if not torch.cuda.is_available():
    raise SystemExit("FastVideo verification requires an available ROCm GPU")
device_count = torch.cuda.device_count()
if device_count != 1:
    raise SystemExit(f"FastVideo verification expected one isolated ROCm GPU, found {device_count}")

device = "cuda:0"
source = torch.randn(
    (2, 128),
    device=device,
    dtype=torch.float16,
).contiguous()
quantized, scale = int8_quant(source)
torch.cuda.synchronize()

shape_ok = quantized.shape == source.shape
dtype_ok = quantized.dtype == torch.int8
scale_finite = bool(torch.isfinite(scale).all().item())
if not (shape_ok and dtype_ok and scale_finite):
    raise SystemExit(
        "FastVideo int8_quant invariant failed on device 0: "
        f"shape_ok={shape_ok} dtype={quantized.dtype} scale_finite={scale_finite}"
    )

name = torch.cuda.get_device_name(0)
print(
    f"[FastVideo] device=0 name={name} int8_quant=ok "
    f"shape={tuple(quantized.shape)} dtype={quantized.dtype} "
    f"scale_finite={scale_finite}"
)
"""

visible = os.environ.get("ROCR_VISIBLE_DEVICES", "")
devices = [device.strip() for device in visible.split(",") if device.strip()]
if not devices:
    raise SystemExit("FastVideo verification requires a verified ROCR_VISIBLE_DEVICES mask; refusing guessed card indices")

def apply_relative_mask(tokens, value, label):
    if value is None:
        return tokens
    if value == "":
        return []
    selected = []
    for item in (part.strip() for part in value.split(",")):
        if not item:
            raise SystemExit(f"{label} contains an empty token")
        if item.isdigit():
            index = int(item)
            if index >= len(tokens):
                raise SystemExit(f"{label} position {index} is outside the ROCr-visible set")
            selected.append(tokens[index])
        elif item.startswith("GPU-") and item in tokens:
            selected.append(item)
        else:
            raise SystemExit(f"{label} token {item!r} cannot be resolved against the ROCr-visible set")
    return selected

hip_mask = os.environ.get("HIP_VISIBLE_DEVICES")
cuda_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
# ROCm uses HIP_VISIBLE_DEVICES as the primary spelling; CUDA is an alias,
# not an additional filter. Preserve that precedence in this independent probe.
use_hip = bool(hip_mask and hip_mask.strip()) or cuda_mask is None
effective_mask = hip_mask if use_hip else cuda_mask
effective_label = "HIP_VISIBLE_DEVICES" if use_hip else "CUDA_VISIBLE_DEVICES"
devices = apply_relative_mask(devices, effective_mask, effective_label)
# When the command supplied a detected fallback, ROCR_VISIBLE_DEVICES is the
# complete verified physical inventory so relative HIP/CUDA indices retain
# their physical meaning (including an APU at ordinal 0). Only after alias
# resolution do we retain the verified discrete-device subset.
fallback_dgpu = os.environ.get("FASTVIDEO_VERIFIED_DGPU_ROCR_DEVICES")
if fallback_dgpu is not None:
    allowed = {device.strip() for device in fallback_dgpu.split(",") if device.strip()}
    devices = [device for device in devices if device in allowed]
if not devices:
    raise SystemExit("FastVideo verification requires at least one visible ROCm GPU")

for device in devices:
    env = os.environ.copy()
    env["ROCR_VISIBLE_DEVICES"] = device
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.pop("GPU_DEVICE_ORDINAL", None)
    # torch 2.13.0+rocm7.2 bundles Intel OpenMP while aiter ships its own
    # libgomp; importing fastvideo before CUDA init double-loads a runtime
    # and SIGABRTs with recursive_init_error. Scoped to this probe only.
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    subprocess.run([sys.executable, "-I", "-c", probe], check=True, env=env, timeout=30)
"#
}

/// Canonical fallback for a fresh shell. The first mask is the complete
/// verified ROCr inventory, needed to preserve HIP/CUDA positional semantics;
/// the second is the verified discrete subset applied only after those aliases
/// are resolved. An explicit ROCR mask (including an empty one) stays intact.
fn fastvideo_rocr_fallback_masks() -> Option<(String, String)> {
    if std::env::var_os("ROCR_VISIBLE_DEVICES").is_some() {
        return None;
    }
    fastvideo_rocr_fallback_masks_from_inventory(&crate::gpu::detect_amd_gpus())
}

fn fastvideo_rocr_fallback_masks_from_inventory(
    devices: &[crate::gpu::AmdGpu],
) -> Option<(String, String)> {
    let mut inventory = devices.to_vec();
    // HIP numeric indices address ROCr's physical order, not the compacted
    // dGPU list. Require a proven ordinal for every device before emitting a
    // positional fallback; otherwise fail closed instead of guessing.
    inventory.sort_by_key(|gpu| gpu.runtime_gpu_ordinal);
    if inventory.is_empty() || inventory.iter().enumerate().any(|(index, gpu)| {
        gpu.runtime_gpu_ordinal.map(|ordinal| ordinal as usize) != Some(index)
    }) {
        // A gap can mean a physical GPU was not represented in the discovery
        // inventory. Compressing it would shift an operator's relative mask.
        return None;
    }
    let all_mask = crate::gpu::runtime_device_mask(&inventory).ok()?;
    // Derive the subset from the same tokens after normalization. If one
    // device lacks a UUID, the full mask uses ordinals even when every dGPU
    // has a UUID; building a second mask independently would mix namespaces.
    let discrete_mask = all_mask.split(',')
        .zip(inventory.iter())
        .filter_map(|(token, gpu)| (!gpu.is_integrated).then_some(token))
        .collect::<Vec<_>>()
        .join(",");
    (!all_mask.is_empty() && !discrete_mask.is_empty()).then_some((all_mask, discrete_mask))
}

/// Compatibility accessor for callers that need the fallback ROCr inventory.
pub fn fastvideo_rocr_fallback() -> Option<String> {
    fastvideo_rocr_fallback_masks().map(|(all, _)| all)
}

/// Render the same physical/discrete validation for status and explicit Verify.
pub fn fastvideo_verification_command() -> String {
    fastvideo_verification_probe().0
}

/// Return the smoke command and the maximum number of GPUs it can exercise.
pub(crate) fn fastvideo_verification_probe() -> (String, usize) {
    let fallback = fastvideo_rocr_fallback_masks();
    let explicit = std::env::var("ROCR_VISIBLE_DEVICES").ok();
    let mask = explicit.as_deref().or_else(|| fallback.as_ref().map(|(all, _)| all.as_str()));
    let count = mask.map_or(1, |mask| mask.split(',')
        .filter(|token| !token.trim().is_empty()).count().max(1));
    let command = match fallback {
        Some((all, discrete)) => fastvideo_verification_command_with_fallback_masks(
            Some(&all), Some(&discrete),
        ),
        None => fastvideo_verification_command_with_fallback_masks(None, None),
    };
    (command, count)
}

pub fn fastvideo_verification_command_with_fallback(fallback: Option<&str>) -> String {
    fastvideo_verification_command_with_fallback_masks(fallback, fallback)
}

fn fastvideo_verification_command_with_fallback_masks(
    fallback: Option<&str>,
    verified_discrete: Option<&str>,
) -> String {
    let snippet = fastvideo_verification_snippet();
    match fallback {
        Some(mask) => {
            let discrete = verified_discrete.unwrap_or(mask);
            format!(
                "import os\nos.environ.setdefault('ROCR_VISIBLE_DEVICES', {mask:?})\nos.environ['FASTVIDEO_VERIFIED_DGPU_ROCR_DEVICES'] = {discrete:?}\nexec({snippet:?})"
            )
        }
        None => snippet.to_string(),
    }
}

/// Read-only preflights and dependency-free install operations after checkout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastVideoInstallStep {
    Chown,
    ManagedDependenciesPreflight,
    FlashAttentionPreflight,
    SourcePolicyPreflight,
    KernelInstall,
    PackageInstall,
}

impl FastVideoInstallStep {
    pub const fn requires_sudo(self) -> bool {
        matches!(self, Self::Chown)
    }
}

pub const fn post_checkout_plan() -> [FastVideoInstallStep; 6] {
    [
        FastVideoInstallStep::Chown,
        FastVideoInstallStep::ManagedDependenciesPreflight,
        FastVideoInstallStep::FlashAttentionPreflight,
        FastVideoInstallStep::SourcePolicyPreflight,
        FastVideoInstallStep::KernelInstall,
        FastVideoInstallStep::PackageInstall,
    ]
}

/// A constructed shell command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellCommand {
    /// The program to run.
    pub program: String,
    /// Arguments to pass.
    pub args: Vec<String>,
    /// Environment variables to set.
    pub env: Vec<(String, String)>,
    /// Working directory for the command.
    pub working_dir: Option<PathBuf>,
}

/// Configuration for the FastVideo installer.
#[derive(Debug, Clone)]
pub struct FastVideoConfig {
    /// Semicolon-delimited GPU architectures (e.g., "gfx1100;gfx1101").
    pub gpu_archs: String,
    /// Python binary to use.
    pub python_bin: String,
}

impl Default for FastVideoConfig {
    fn default() -> Self {
        Self {
            gpu_archs: "gfx1100".to_string(),
            python_bin: "python3".to_string(),
        }
    }
}

/// FastVideo installer.
#[derive(Debug, Clone)]
pub struct FastVideoInstaller {
    repo_url: String,
    commit: String,
    build_dir: String,
    config: FastVideoConfig,
}

impl Default for FastVideoInstaller {
    fn default() -> Self {
        Self::new(FastVideoConfig::default())
    }
}

impl FastVideoInstaller {
    pub fn new(config: FastVideoConfig) -> Self {
        let env_override = std::env::var(FASTVIDEO_SOURCE_ENV).ok();
        // Search from BOTH the executable location and the process cwd: the
        // deployed binary lives under ~/.cargo/bin (no repo ancestor), but
        // operators typically launch it from inside a Stan's ML Stack
        // checkout whose Fork/FastVideo is pinned at FASTVIDEO_COMMIT.
        let mut search_roots = std::env::current_exe()
            .ok()
            .and_then(|path| path.parent().map(Path::to_path_buf))
            .into_iter()
            .collect::<Vec<_>>();
        if let Ok(cwd) = std::env::current_dir() {
            search_roots.push(cwd);
        }
        let repo_source =
            resolve_repo_source(&search_roots, env_override.as_deref(), FASTVIDEO_COMMIT);
        Self::new_with_repo_source(config, repo_source)
    }

    /// Construct with an explicit source (URL or local audited checkout).
    pub fn new_with_repo_source(config: FastVideoConfig, repo_source: impl Into<String>) -> Self {
        Self {
            repo_url: repo_source.into(),
            commit: FASTVIDEO_COMMIT.to_string(),
            build_dir: FASTVIDEO_BUILD_DIR.to_string(),
            config,
        }
    }

    pub fn mkdir_build_dir(&self) -> ShellCommand {
        ShellCommand {
            program: "mkdir".to_string(),
            args: vec!["-p".to_string(), self.build_dir.clone()],
            env: vec![],
            working_dir: None,
        }
    }

    pub fn git_clone(&self) -> ShellCommand {
        // Local checkouts (vendored Fork/FastVideo or MLSTACK_FASTVIDEO_SOURCE)
        // need the explicit file-protocol allowance git ≥2.38.1 requires;
        // network clones are untouched.
        let args = if is_network_url(&self.repo_url) {
            vec!["clone".to_string(), self.repo_url.clone(), ".".to_string()]
        } else {
            vec![
                "-c".to_string(),
                "protocol.file.allow=always".to_string(),
                "clone".to_string(),
                self.repo_url.clone(),
                ".".to_string(),
            ]
        };
        ShellCommand {
            program: "git".to_string(),
            args,
            env: vec![],
            working_dir: Some(PathBuf::from(&self.build_dir)),
        }
    }

    /// Check out only the audited immutable fork commit in detached-HEAD mode.
    pub fn git_checkout(&self) -> ShellCommand {
        ShellCommand {
            program: "git".to_string(),
            args: vec![
                "checkout".to_string(),
                "--detach".to_string(),
                self.commit.clone(),
            ],
            env: vec![],
            working_dir: Some(PathBuf::from(&self.build_dir)),
        }
    }

    /// Return ownership of the sudo-created clone to the install user.
    pub fn chown_build_dir(&self, run_user: &str) -> ShellCommand {
        ShellCommand {
            program: "chown".to_string(),
            args: vec![
                "-R".to_string(),
                format!("{run_user}:{run_user}"),
                self.build_dir.clone(),
            ],
            env: vec![],
            working_dir: None,
        }
    }

    /// Verify that Rusty's centrally owned dependencies are present at exact pins.
    ///
    /// This preflight is deliberately read-only: FastVideo may consume the managed
    /// environment, but it must never install, upgrade, or resolve dependencies.
    /// The pins are rendered from the single ownership registry
    /// (`managed_python_build_tools::MANAGED_PYTHON_PACKAGES`) — never duplicated
    /// here — so consumer and owner cannot drift apart again.
    pub fn managed_dependencies_preflight(&self) -> ShellCommand {
        const PREFLIGHT_TEMPLATE: &str = r#"import importlib.metadata
import os
from pathlib import Path
import sys

required = (
__MANAGED_PINS__
)
problems = []
for pin in required:
    name, expected = pin.rsplit("==", 1)
    try:
        actual = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        problems.append(f"{name}: missing (expected {expected})")
    else:
        if actual != expected:
            problems.append(f"{name}: found {actual}, expected {expected}")

try:
    import torch
except Exception as exc:
    problems.append(f"torch: import failed ({exc})")
else:
    if not getattr(torch.version, "hip", None):
        problems.append("torch: Rusty-managed build is not ROCm (torch.version.hip is empty)")
    torch_root = Path(torch.__file__).resolve().parent
    for relative in ("include/ATen/ATen.h", "include/torch/extension.h"):
        header = torch_root / relative
        if not header.is_file():
            problems.append(f"torch header missing: {header}")

rocm_root = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
hipcc = Path(os.environ.get("HIPCC", "/opt/rocm/bin/hipcc"))
if not hipcc.is_file() or not os.access(hipcc, os.X_OK):
    problems.append(f"HIP compiler missing or not executable: {hipcc}")
for relative in ("include/hip/hip_runtime.h", "include/hip/hip_fp16.h"):
    header = rocm_root / relative
    if not header.is_file():
        problems.append(f"ROCm header missing: {header}")

scripts_dir = Path(sys.executable).parent
for executable_name in ("cmake", "ninja"):
    executable = scripts_dir / executable_name
    if not executable.is_file() or not os.access(executable, os.X_OK):
        problems.append(f"managed build executable missing: {executable}")

if problems:
    details = "\\n  - ".join(problems)
    raise SystemExit(
        "FastVideo requires dependencies owned by Rusty Stack; FastVideo will not "
        "modify the managed environment. Repair/reinstall Rusty's managed Python "
        f"dependencies, then retry:\\n  - {details}"
    )
print("[FastVideo] Rusty-managed dependency pins verified")
"#;
        let pins = crate::installers::common::managed_python_build_tools::MANAGED_PYTHON_PACKAGES
            .iter()
            .map(|(name, version)| format!("    \"{name}=={version}\","))
            .collect::<Vec<_>>()
            .join("\n");
        let script = PREFLIGHT_TEMPLATE.replace("__MANAGED_PINS__", &pins);
        ShellCommand {
            program: self.config.python_bin.clone(),
            args: vec!["-c".to_string(), script.to_string()],
            env: vec![],
            working_dir: None,
        }
    }

    /// Fail closed if the immutable fork violates the audited ROCm-only source policy.
    pub fn source_policy_preflight(&self) -> ShellCommand {
        let script = r#"from pathlib import Path
import os
import re
import subprocess

root = Path(".")
violations = []

expected_commit = os.environ.get("FASTVIDEO_EXPECTED_COMMIT", "")
if not expected_commit:
    violations.append("FASTVIDEO_EXPECTED_COMMIT is missing")
else:
    # git rev-parse proves the checkout is the immutable Rusty pin.
    actual_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    if actual_commit != expected_commit:
        violations.append(
            f"commit drift: expected {expected_commit}, found {actual_commit}"
        )

# git status must report no tracked, ignored, or untracked residue.
dirty = subprocess.run(
    ["git", "status", "--porcelain=v1", "--untracked-files=all"],
    cwd=root,
    check=True,
    text=True,
    capture_output=True,
).stdout
if dirty:
    violations.append("working tree is not pristine:\\n" + dirty.rstrip())

if (root / ".gitmodules").exists():
    violations.append(".gitmodules is forbidden (CUTLASS/TK gitlinks are not allowed)")

staged_records = subprocess.run(
    ["git", "ls-files", "--stage", "-z"],
    cwd=root,
    check=True,
    text=True,
    capture_output=True,
).stdout.split("\0")
tracked_paths = []
gitlinks = []
for record in staged_records:
    if not record:
        continue
    metadata, relative = record.split("\t", 1)
    if metadata.startswith("160000 "):
        gitlinks.append(relative)
    else:
        tracked_paths.append(Path(relative))
if gitlinks:
    violations.append("gitlinks (mode 160000) are forbidden: " + ", ".join(gitlinks))

forbidden_path_terms = ("cutlass", "thunderkittens", "thunder-kittens")
for path in tracked_paths:
    relative = path.as_posix()
    if any(term in relative.lower() for term in forbidden_path_terms):
        violations.append(f"forbidden CUTLASS/TK/ThunderKittens path: {relative}")

expected_native = {
    "fastvideo-kernel/csrc/common_extension.cpp",
    "fastvideo-kernel/csrc/hip_native/gemm_rocm.cpp",
    "fastvideo-kernel/csrc/turbodiffusion/quant/quant.cu",
    "fastvideo-kernel/csrc/turbodiffusion/norm/rmsnorm.cu",
    "fastvideo-kernel/csrc/turbodiffusion/norm/layernorm.cu",
}
native_suffixes = {".cu", ".cpp", ".cc", ".cxx", ".hip"}
actual_native = {
    path.relative_to(root).as_posix()
    for path in (root / "fastvideo-kernel/csrc").rglob("*")
    if path.is_file() and path.suffix.lower() in native_suffixes
}
if actual_native != expected_native:
    violations.append(
        "unexpected native sources: expected "
        + repr(sorted(expected_native))
        + ", found "
        + repr(sorted(actual_native))
    )

dependency_suffixes = {".toml", ".cfg", ".ini", ".txt", ".cmake", ".lock"}
dependency_names = {
    "cmakelists.txt",
    "pip.conf",
    "pipfile",
    "pipfile.lock",
    "poetry.lock",
    "pyproject.toml",
    "setup.cfg",
    "setup.py",
    "uv.lock",
    "uv.toml",
}
dependency_patterns = (
    re.compile(r"(?im)^\s*(?:dependencies|requires-dist)\s*=.*(?:nvidia|cuda)"),
    re.compile(r"(?im)^\s*(?:--)?(?:extra-index-url|index-url)\b.*(?:nvidia|cuda)"),
    re.compile(r"(?i)\bnvidia[-_.][a-z0-9_.-]+"),
    re.compile(r"(?i)\b(?:cupy-cuda|cuda-python|pytorch-cuda|torch[^\s\"']*\+cu\d|jax[^\s\"']*cuda)"),
)
workflow_root = Path(".github/workflows")
kernel_root = Path("fastvideo-kernel")
for relative_path in tracked_paths:
    path = root / relative_path
    if not path.is_file():
        continue
    relative = relative_path.as_posix()
    name_lower = path.name.lower()
    is_dependency_metadata = (
        path.suffix.lower() in dependency_suffixes
        or name_lower in dependency_names
        or name_lower.startswith("requirements")
    )
    is_kernel_workflow = (
        relative_path.is_relative_to(workflow_root)
        and path.suffix.lower() in {".yml", ".yaml"}
        and path.stem.lower().startswith("fastvideo-kernel")
    )
    is_kernel_template = (
        relative_path.is_relative_to(kernel_root) and "template" in relative.lower()
    )
    if not (is_dependency_metadata or is_kernel_workflow or is_kernel_template):
        continue
    try:
        source_text = path.read_text(errors="strict")
    except (OSError, UnicodeError):
        continue
    if is_dependency_metadata and any(
        pattern.search(source_text) for pattern in dependency_patterns
    ):
        violations.append(f"CUDA/NVIDIA dependency or index URL in {relative}")
    if (is_kernel_workflow or is_kernel_template) and re.search(
        r"(?i)\b(?:cuda|nvidia|cutlass|thunderkittens)\b", source_text
    ):
        violations.append(f"unexpected CUDA/NVIDIA native workflow/template: {relative}")

if violations:
    raise SystemExit("FastVideo ROCm source policy failed:\\n  - " + "\\n  - ".join(violations))
print("[FastVideo] immutable ROCm source policy verified")
"#;
        ShellCommand {
            program: self.config.python_bin.clone(),
            args: vec![
                "-I".to_string(),
                "-S".to_string(),
                "-c".to_string(),
                script.to_string(),
            ],
            env: vec![("FASTVIDEO_EXPECTED_COMMIT".to_string(), self.commit.clone())],
            working_dir: Some(PathBuf::from(&self.build_dir)),
        }
    }

    /// Verify the selected managed flash-attention backend before compiling FastVideo.
    pub fn flash_attention_preflight(&self) -> ShellCommand {
        let script = r#"from pathlib import Path

marker = Path.home() / ".mlstack/flash-attention/.backend"
try:
    backend = marker.read_text().strip()
except OSError as exc:
    raise SystemExit(f"FastVideo requires managed flash-attention backend marker {marker}: {exc}")

if backend not in {"ck", "triton"}:
    raise SystemExit(
        f"FastVideo requires exact flash-attention backend marker 'ck' or 'triton'; found {backend!r}"
    )

import flash_attn
from flash_attn import (
    flash_attn_func,
    flash_attn_varlen_func,
    flash_attn_varlen_qkvpacked_func,
)
from flash_attn.flash_attn_interface import (
    _flash_attn_varlen_backward,
    _flash_attn_varlen_forward,
)

selected = "CK" if backend == "ck" else "Triton fallback"
print(f"[FastVideo] selected flash_attn backend: {selected}")
"#;
        ShellCommand {
            program: self.config.python_bin.clone(),
            args: vec!["-c".to_string(), script.to_string()],
            env: vec![],
            working_dir: None,
        }
    }

    /// Build and install fastvideo-kernel with ROCm support.
    ///
    /// Sets only the HIP architecture list and selected managed Python interpreter
    /// through CMake. The pinned fork is HIP-only and has no CUDA/TK backend switch.
    ///
    /// Uses `pip install --no-build-isolation --no-deps --no-index .` so the kernel
    /// consumes Rusty's managed build/runtime dependencies without resolving or
    /// modifying them.
    ///
    /// # Pip Target Directory
    ///
    /// The working directory is the clone's `fastvideo-kernel` subdirectory,
    /// whose `pyproject.toml` installs the native `fastvideo_kernel` module.
    pub fn pip_install_kernel(&self) -> ShellCommand {
        let mut args = vec![
            "-m".to_string(),
            "pip".to_string(),
            "install".to_string(),
            "--break-system-packages".to_string(),
        ];
        args.extend([
            "-v".to_string(),
            "--no-build-isolation".to_string(),
            "--no-deps".to_string(),
            "--no-index".to_string(),
            // Same-version installs are pip no-ops, which would silently keep a
            // kernel compiled against an older managed torch ABI (quant_cuda
            // binding then dies as None). Every install attempt must genuinely
            // recompile against the live environment.
            "--force-reinstall".to_string(),
            ".".to_string(),
        ]);

        let cmake_args = format!(
            "-DCMAKE_HIP_ARCHITECTURES={} -DPython_EXECUTABLE={}",
            self.config.gpu_archs, self.config.python_bin
        );

        let max_jobs = std::thread::available_parallelism()
            .map(|n| max_jobs_for_parallelism(n.get()))
            .unwrap_or(1);

        let env = vec![
            ("CMAKE_ARGS".to_string(), cmake_args),
            ("GPU_ARCHS".to_string(), self.config.gpu_archs.clone()),
            // torch's LoadHIP.cmake overrides CMAKE_HIP_ARCHITECTURES from
            // rocm_agent_enumerator unless this env var is set — without it,
            // an explicit arch request silently degrades to whatever agents
            // the enumerator happens to find.
            (
                "PYTORCH_ROCM_ARCH".to_string(),
                self.config.gpu_archs.clone(),
            ),
            ("MAX_JOBS".to_string(), max_jobs.to_string()),
            (
                "PYTHON_EXECUTABLE".to_string(),
                self.config.python_bin.clone(),
            ),
            ("PIP_NO_INDEX".to_string(), "1".to_string()),
            ("PIP_DISABLE_PIP_VERSION_CHECK".to_string(), "1".to_string()),
            ("UV_OFFLINE".to_string(), "1".to_string()),
        ];

        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env,
            working_dir: Some(PathBuf::from(&self.build_dir).join("fastvideo-kernel")),
        }
    }

    /// Install the root FastVideo Python package without resolving CUDA dependencies.
    pub fn pip_install_package(&self) -> ShellCommand {
        ShellCommand {
            program: self.config.python_bin.clone(),
            args: [
                "-m",
                "pip",
                "install",
                "--break-system-packages",
                "--no-build-isolation",
                "--no-deps",
                "--no-index",
                // Same reasoning as pip_install_kernel: never trust a
                // same-version no-op to carry a fresh build.
                "--force-reinstall",
                ".",
            ]
            .map(String::from)
            .to_vec(),
            env: vec![
                ("PIP_NO_INDEX".to_string(), "1".to_string()),
                ("PIP_DISABLE_PIP_VERSION_CHECK".to_string(), "1".to_string()),
                ("UV_OFFLINE".to_string(), "1".to_string()),
            ],
            working_dir: Some(PathBuf::from(&self.build_dir)),
        }
    }

    /// Snapshot all distributions before installation or validate the after-state.
    ///
    /// Only FastVideo's two own distributions may change. CUDA/NVIDIA distributions
    /// fail closed in either phase.
    pub fn distribution_snapshot(&self, phase: &str, runtime_prefixes: &[&str]) -> ShellCommand {
        let script = r#"import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys

phase = sys.argv[1]
state_path = Path("/tmp/rusty-fastvideo-distributions.json")
normalize = lambda value: re.sub(r"[-_.]+", "-", value).lower()
current = {
    normalize(dist.metadata["Name"]): dist.version
    for dist in importlib.metadata.distributions()
    if dist.metadata.get("Name")
}
runtime_prefixes = tuple(
    prefix
    for prefix in os.environ["RUSTY_NVIDIA_RUNTIME_PREFIXES"].split(",")
    if prefix
)
forbidden_accelerator = sorted(
    name
    for name in current
    if any(name.startswith(prefix) for prefix in runtime_prefixes) or "cuda" in name
)
if forbidden_accelerator:
    raise SystemExit(
        "CUDA/NVIDIA distributions are forbidden in Rusty's ROCm environment: "
        + ", ".join(forbidden_accelerator)
    )

if phase == "before":
    state_path.write_text(json.dumps(current, sort_keys=True))
elif phase == "after":
    before = json.loads(state_path.read_text())
    changed = {
        name
        for name in set(before) | set(current)
        if before.get(name) != current.get(name)
    }
    unexpected = sorted(changed - {"fastvideo", "fastvideo-kernel"})
    if unexpected:
        raise SystemExit(
            "FastVideo install modified Rusty-managed distributions: " + ", ".join(unexpected)
        )
else:
    raise SystemExit(f"unknown distribution snapshot phase: {phase!r}")
"#;
        ShellCommand {
            program: self.config.python_bin.clone(),
            args: vec!["-c".to_string(), script.to_string(), phase.to_string()],
            env: vec![(
                "RUSTY_NVIDIA_RUNTIME_PREFIXES".to_string(),
                runtime_prefixes.join(","),
            )],
            working_dir: None,
        }
    }

    pub fn cleanup(&self) -> ShellCommand {
        ShellCommand {
            program: "rm".to_string(),
            args: vec!["-rf".to_string(), "--".to_string(), self.build_dir.clone()],
            env: vec![],
            working_dir: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ops escape hatch: `RUSTY_DUMP_FASTVIDEO_DIR=<dir> cargo test dump_pipeline` writes
    /// the EXACT Python byte-strings production executes (preflight, flash backend,
    /// source policy, distribution snapshots) so external runners can replay the
    /// pipeline without re-parsing Rust raw-string sources. No-op when unset.
    #[test]
    fn dumps_pipeline_scripts_when_ops_env_requests_it() {
        let Ok(dir) = std::env::var("RUSTY_DUMP_FASTVIDEO_DIR") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).expect("dump dir creatable");
        let inst = FastVideoInstaller::new_with_repo_source(
            FastVideoConfig {
                gpu_archs: "gfx1100;gfx1101".to_string(),
                python_bin: "python3".to_string(),
            },
            FASTVIDEO_REPO,
        );
        let write = |name: &str, body: &str| {
            std::fs::write(dir.join(name), body).expect("dump writable");
        };
        write(
            "preflight.py",
            &inst.managed_dependencies_preflight().args[1],
        );
        write(
            "flash_backend.py",
            &inst.flash_attention_preflight().args[1],
        );
        write(
            "source_policy.py",
            &inst.source_policy_preflight().args[3], // [-I, -S, -c, script]
        );
        // The String return trips both needless_borrow (on `&value`) and
        // unstable str_as_str (on `.as_str()`) depending on spelling; scope
        // the allow instead of contorting the shape.
        #[allow(clippy::needless_borrow)]
        write("verification_snippet.py", &fastvideo_verification_snippet());
        write(
            "snapshot_before.py",
            &inst
                .distribution_snapshot(
                    "before",
                    crate::installers::common::nvidia_blocklist::NVIDIA_RUNTIME_PREFIXES,
                )
                .args[1],
        );
        write(
            "snapshot_after.py",
            &inst
                .distribution_snapshot(
                    "after",
                    crate::installers::common::nvidia_blocklist::NVIDIA_RUNTIME_PREFIXES,
                )
                .args[1],
        );
        let pins = crate::installers::common::managed_python_build_tools::MANAGED_PYTHON_PACKAGES
            .iter()
            .map(|(n, v)| format!("{n}=={v}"))
            .collect::<Vec<_>>()
            .join("\n");
        write("managed_pins.txt", &pins);
        let prefixes =
            crate::installers::common::nvidia_blocklist::NVIDIA_RUNTIME_PREFIXES.join(",");
        write("nvidia_runtime_prefixes.txt", &prefixes);
    }

    #[test]
    fn remediation_contract_is_immutable_read_only_and_offline() {
        let inst = FastVideoInstaller::new(FastVideoConfig {
            gpu_archs: "gfx1100;gfx1101".to_string(),
            python_bin: "/managed/bin/python".to_string(),
        });

        assert_eq!(FASTVIDEO_COMMIT, "1d277a9b03a86abba53d08e0969117e1b7466f61");
        assert_eq!(
            inst.git_checkout().args,
            ["checkout", "--detach", FASTVIDEO_COMMIT].map(String::from)
        );
        assert!(!inst
            .git_clone()
            .args
            .iter()
            .any(|arg| arg.contains("submodule")));

        let managed = inst.managed_dependencies_preflight();
        let managed_script = &managed.args[1];
        // The preflight must render EXACTLY the centrally owned pins from the
        // ownership registry — a hand-copied duplicate here drifted stale once
        // already (2026-08-26 setuptools/diffusers/wcwidth rejection).
        for (name, version) in
            crate::installers::common::managed_python_build_tools::MANAGED_PYTHON_PACKAGES
        {
            let pin = format!("    \"{name}=={version}\",");
            assert!(managed_script.contains(&pin), "missing managed pin {pin}");
            assert_eq!(
                managed_script
                    .matches(&format!("{name}=={version}"))
                    .count(),
                1,
                "pin {name} must be rendered exactly once"
            );
        }
        let rendered_pins = managed_script
            .lines()
            .filter(|line| line.trim().starts_with('"') && line.contains("=="))
            .count();
        assert_eq!(
            rendered_pins,
            crate::installers::common::managed_python_build_tools::MANAGED_PYTHON_PACKAGES.len(),
            "preflight renders pins beyond the owned registry"
        );
        assert!(managed_script.contains("importlib.metadata"));
        for anchor in [
            "torch.version.hip",
            "/opt/rocm/bin/hipcc",
            "hip/hip_runtime.h",
            "ATen/ATen.h",
            "torch/extension.h",
        ] {
            assert!(
                managed_script.contains(anchor),
                "missing ROCm prerequisite anchor: {anchor}"
            );
        }
        assert!(!managed_script.contains("pip"));
        assert!(managed_script.contains("Rusty"));

        let flash = inst.flash_attention_preflight();
        let flash_script = &flash.args[1];
        assert!(flash_script.contains("from flash_attn import"));
        assert!(flash_script.contains("from flash_attn.flash_attn_interface import"));
        assert!(flash_script.contains("_flash_attn_varlen_forward"));
        assert!(flash_script.contains("_flash_attn_varlen_backward"));

        let source = inst.source_policy_preflight();
        assert_eq!(&source.args[..3], ["-I", "-S", "-c"].map(String::from));
        assert!(source.env.contains(&(
            "FASTVIDEO_EXPECTED_COMMIT".to_string(),
            FASTVIDEO_COMMIT.to_string()
        )));
        let source_script = &source.args[3].to_ascii_lowercase();
        for clean_tree_anchor in [
            "git status",
            "--porcelain=v1",
            "--untracked-files=all",
            "git rev-parse",
            "fastvideo_expected_commit",
        ] {
            assert!(
                source_script.contains(clean_tree_anchor),
                "missing clean-tree proof: {clean_tree_anchor}"
            );
        }
        for forbidden in [
            ".gitmodules",
            "160000",
            "cutlass",
            "thunderkittens",
            "nvidia",
            "cuda",
            "extra-index-url",
            "index-url",
            ".github/workflows",
            "common_extension.cpp",
            "gemm_rocm.cpp",
            "quant.cu",
            "rmsnorm.cu",
            "layernorm.cu",
        ] {
            assert!(
                source_script.contains(forbidden),
                "missing source policy {forbidden}"
            );
        }

        assert!(source_script.contains("is_kernel_workflow"));
        assert!(source_script.contains("path.stem.lower().startswith(\"fastvideo-kernel\")"));
        let dependency_suffixes = source_script
            .lines()
            .find(|line| line.starts_with("dependency_suffixes ="))
            .expect("source policy must define dependency metadata suffixes");
        assert!(!dependency_suffixes.contains(".yml"));
        assert!(!dependency_suffixes.contains(".yaml"));

        for cmd in [inst.pip_install_kernel(), inst.pip_install_package()] {
            assert_eq!(cmd.program, "/managed/bin/python");
            for required in ["--no-deps", "--no-build-isolation", "--no-index"] {
                assert!(
                    cmd.args.contains(&required.to_string()),
                    "missing {required}"
                );
            }
            for forbidden in ["--upgrade", "--extra-index-url", "--index-url"] {
                assert!(!cmd.args.contains(&forbidden.to_string()));
            }
            assert!(cmd
                .env
                .contains(&("PIP_NO_INDEX".to_string(), "1".to_string())));
            assert!(cmd
                .env
                .contains(&("UV_OFFLINE".to_string(), "1".to_string())));
        }

        let runtime_prefixes = [
            "nvidia",
            "cuda",
            "cudnn",
            "cublas",
            "cufft",
            "curand",
            "cusolver",
            "cusparse",
            "cusparselt",
            "nccl",
            "nvtx",
            "nvjitlink",
            "nv-pic",
            "tensorrt",
            "pytorch-cuda",
            "torch-cuda",
        ];
        let snapshot = inst.distribution_snapshot("before", &runtime_prefixes);
        assert_eq!(snapshot.program, "/managed/bin/python");
        assert!(snapshot.args[1].contains("fastvideo-kernel"));
        assert!(snapshot.args[1].contains("RUSTY_NVIDIA_RUNTIME_PREFIXES"));
        let encoded_prefixes = snapshot
            .env
            .iter()
            .find(|(name, _)| name == "RUSTY_NVIDIA_RUNTIME_PREFIXES")
            .map(|(_, value)| value.as_str())
            .expect("snapshot must receive canonical runtime prefixes");
        for forbidden in runtime_prefixes {
            assert!(
                encoded_prefixes
                    .split(',')
                    .any(|prefix| prefix == forbidden),
                "missing canonical runtime distribution pattern {forbidden}"
            );
        }
    }

    /// Source-policy regression guard: the pinned FastVideo fork carries
    /// unrelated upstream CUDA workflows, and the source policy must accept the
    /// pinned fork while still rejecting stale/untracked source.
    ///
    /// Historically this test was gated on a hardcoded personal path and silently
    /// `return`ed when absent — so it never ran in CI or for other contributors.
    /// It now reads the FastVideo fork location from `FASTVIDEO_POLICY_TEST_REPO`
    /// and is **skipped** (via an explicit eprintln + return, since cargo has no
    /// first-class runtime skip without `#[ignore]`) when that var is unset. Set
    /// the var in CI (or locally) to exercise the policy for real.
    #[test]
    fn source_policy_accepts_pinned_fork_with_unrelated_cuda_workflows() {
        use std::process::Command;
        use std::time::{SystemTime, UNIX_EPOCH};

        let repo_str = match std::env::var("FASTVIDEO_POLICY_TEST_REPO") {
            Ok(s) if !s.trim().is_empty() => s,
            _ => {
                eprintln!(
                    "skip: FASTVIDEO_POLICY_TEST_REPO unset; set it to a FastVideo fork checkout \
                     to exercise source_policy_accepts_pinned_fork_with_unrelated_cuda_workflows"
                );
                return;
            }
        };
        let repo = Path::new(&repo_str);
        if !repo.is_dir() {
            eprintln!(
                "skip: FASTVIDEO_POLICY_TEST_REPO={} is not a directory",
                repo.display()
            );
            return;
        }

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock must be after Unix epoch")
            .as_nanos();
        let clone = std::env::temp_dir().join(format!(
            "rusty-fastvideo-policy-{}-{unique}",
            std::process::id()
        ));
        let checkout_status = Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(["worktree", "add", "--detach"])
            .arg(&clone)
            .arg(FASTVIDEO_COMMIT)
            .status()
            .expect("git must create an immutable FastVideo worktree");
        assert!(
            checkout_status.success(),
            "immutable FastVideo worktree must succeed"
        );

        let cmd = FastVideoInstaller::default().source_policy_preflight();
        let run_policy = || {
            Command::new(&cmd.program)
                .args(&cmd.args)
                .envs(cmd.env.iter().cloned())
                .current_dir(&clone)
                .output()
                .expect("configured Python should execute the source policy")
        };
        let clean_output = run_policy();
        assert!(
            clean_output.status.success(),
            "pinned fork must pass source policy despite unrelated upstream workflows: {}",
            String::from_utf8_lossy(&clean_output.stderr)
        );

        std::fs::write(
            clone.join("sitecustomize.py"),
            "raise RuntimeError('must never execute')\n",
        )
        .expect("write stale untracked source");
        let dirty_output = run_policy();
        assert!(
            !dirty_output.status.success(),
            "source policy must reject stale untracked files"
        );
        assert!(
            String::from_utf8_lossy(&dirty_output.stderr).contains("working tree is not pristine"),
            "dirty-tree failure must identify the source residue"
        );

        let remove_status = Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(["worktree", "remove", "--force"])
            .arg(&clone)
            .status()
            .expect("git must remove temporary FastVideo worktree");
        assert!(
            remove_status.success(),
            "temporary worktree removal must succeed"
        );
    }

    #[test]
    fn remediation_plan_has_no_patch_or_dependency_write_phase() {
        use FastVideoInstallStep::*;
        assert_eq!(
            post_checkout_plan(),
            [
                Chown,
                ManagedDependenciesPreflight,
                FlashAttentionPreflight,
                SourcePolicyPreflight,
                KernelInstall,
                PackageInstall,
            ]
        );
    }

    #[test]
    fn test_verification_snippet_isolates_each_visible_gpu_with_rocr_only() {
        use std::process::Command;

        let snippet = fastvideo_verification_snippet();
        assert!(
            snippet.contains("KMP_DUPLICATE_LIB_OK"),
            "verification children must carry the OpenMP double-load guard \
             (torch 2.13+rocm + aiter libgomp collision)"
        );
        for anchor in [
            "import os",
            "import subprocess",
            "import fastvideo",
            "import torch",
            "from fastvideo_kernel import int8_quant",
            "torch.cuda.is_available()",
            "torch.cuda.device_count()",
            "visible = os.environ.get(\"ROCR_VISIBLE_DEVICES\", \"\")",
            "devices = [device.strip() for device in visible.split(\",\") if device.strip()]",
            "effective_mask = hip_mask if use_hip else cuda_mask",
            "devices = apply_relative_mask(devices, effective_mask, effective_label)",
            "refusing guessed card indices",
            "for device in devices:",
            "env = os.environ.copy()",
            "env[\"ROCR_VISIBLE_DEVICES\"] = device",
            "env[\"HIP_VISIBLE_DEVICES\"] = \"0\"",
            "env[\"CUDA_VISIBLE_DEVICES\"] = \"0\"",
            "env.pop(\"GPU_DEVICE_ORDINAL\", None)",
            "subprocess.run(",
            "device = \"cuda:0\"",
            "(2, 128)",
            "dtype=torch.float16",
            ".contiguous()",
            "int8_quant(source)",
            "torch.cuda.synchronize()",
            "quantized.shape == source.shape",
            "quantized.dtype == torch.int8",
            "torch.isfinite(scale).all()",
            "torch.cuda.get_device_name(0)",
            "raise SystemExit",
        ] {
            assert!(
                snippet.contains(anchor),
                "missing verification anchor: {anchor}"
            );
        }
        assert!(!snippet.contains("devices = apply_relative_mask(devices, os.environ.get(\"CUDA_VISIBLE_DEVICES\")"),
            "CUDA is an alias fallback, not a second relative filter");

        for forbidden in ["rocminfo", "/sys/class/drm"] {
            assert!(
                !snippet.contains(forbidden),
                "snippet must use Python/ROCr visibility, found {forbidden}"
            );
        }

        let compile = format!("compile({snippet:?}, '<fastvideo-verification>', 'exec')");
        let output = Command::new(&FastVideoConfig::default().python_bin)
            .args(["-c", &compile])
            .output()
            .expect("configured python3 should run");
        assert!(
            output.status.success(),
            "verification snippet must compile as Python: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn test_git_clone_uses_fork() {
        // Explicit network source: pinned GitHub fork URL, no protocol override.
        let inst =
            FastVideoInstaller::new_with_repo_source(FastVideoConfig::default(), FASTVIDEO_REPO);
        let clone_cmd = inst.git_clone();
        assert!(clone_cmd.args.contains(&"clone".into()));
        assert!(
            clone_cmd.args.contains(&FASTVIDEO_REPO.into()),
            "Should clone from scooter-lacroix fork"
        );
        assert!(!clone_cmd
            .args
            .contains(&"protocol.file.allow=always".into()));
    }

    #[test]
    fn test_git_clone_local_source_allows_file_protocol() {
        // Vendored/shipped source: local path clones with the explicit
        // file-protocol allowance git >=2.38.1 requires.
        let inst = FastVideoInstaller::new_with_repo_source(
            FastVideoConfig::default(),
            "/opt/stan-ml-stack/Fork/FastVideo",
        );
        let clone_cmd = inst.git_clone();
        let joined = clone_cmd.args.join(" ");
        assert!(joined.contains("protocol.file.allow=always"));
        assert!(joined.contains("/opt/stan-ml-stack/Fork/FastVideo"));
    }

    #[test]
    fn test_resolve_repo_source_prefers_pinned_env_then_vendored_tree() {
        // Nothing matching anywhere: the audited upstream fork URL is the
        // fallback. (The happy paths need a real checkout at FASTVIDEO_COMMIT;
        // they are exercised end-to-end by the shipped Fork/FastVideo install.)
        let nowhere =
            std::env::temp_dir().join(format!("no-fastvideo-here-{}", std::process::id()));
        assert_eq!(
            resolve_repo_source(
                std::slice::from_ref(&nowhere),
                nowhere.to_str(),
                FASTVIDEO_COMMIT
            ),
            FASTVIDEO_REPO
        );
        assert_eq!(
            resolve_repo_source(&[], None, FASTVIDEO_COMMIT),
            FASTVIDEO_REPO
        );
    }

    #[test]
    fn test_resolve_repo_source_absolutizes_accepted_relative_override() {
        // The override is validated from the PROCESS cwd but cloned from
        // FASTVIDEO_BUILD_DIR, so an accepted relative override must come back
        // absolute or the clone silently misses. Proving that needs a relative
        // override that really resolves: the cwd has to be the parent of the
        // fake checkout, so the hop is serialized by lock_env (process-global
        // state) and restored before any assertion can panic.
        let cwd = std::env::current_dir().expect("test cwd");
        let root = std::env::temp_dir().join(format!(
            "rusty-fastvideo-source-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock after epoch")
                .as_nanos()
        ));
        let checkout = root.join("vendored-fastvideo");
        std::fs::create_dir_all(checkout.join(".git")).expect("create fake .git");

        // Off-path layout first (no stub on PATH): .git exists but rev-parse
        // fails, so resolution falls through to the audited network URL — the
        // fallback must stay untouched by the absolutizing.
        let fallback = resolve_repo_source(
            std::slice::from_ref(&root),
            Some(checkout.to_str().expect("utf8 path")),
            FASTVIDEO_COMMIT,
        );

        let _env = crate::test_support::lock_env();
        // A stub git answering with the audited commit keeps the accept-path
        // hermetic: no real repository, no network.
        let bin = root.join("bin");
        std::fs::create_dir_all(&bin).expect("create stub bin dir");
        let git_stub = bin.join("git");
        std::fs::write(&git_stub, format!("#!/bin/sh\necho {FASTVIDEO_COMMIT}\n"))
            .expect("write stub git");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&git_stub, std::fs::Permissions::from_mode(0o755))
                .expect("chmod stub git");
        }
        let original_path = std::env::var_os("PATH");
        let mut stub_path = bin.into_os_string();
        if let Some(existing) = &original_path {
            stub_path.push(":");
            stub_path.push(existing);
        }
        std::env::set_var("PATH", &stub_path);
        std::env::set_current_dir(&root).expect("enter fake parent dir");

        let resolved = resolve_repo_source(
            std::slice::from_ref(&root),
            Some("vendored-fastvideo"),
            FASTVIDEO_COMMIT,
        );

        let cwd_restore = std::env::set_current_dir(&cwd);
        match original_path {
            Some(path) => std::env::set_var("PATH", path),
            None => std::env::remove_var("PATH"),
        }

        cwd_restore.expect("restore test cwd");
        assert_eq!(fallback, FASTVIDEO_REPO);
        assert!(
            std::path::Path::new(&resolved).is_absolute(),
            "accepted relative override must resolve absolute, got {resolved:?}"
        );
        assert_eq!(resolved, checkout.to_string_lossy());
        std::fs::remove_dir_all(&root).expect("remove fake tree");
    }

    #[test]
    fn test_chown_build_dir_targets_install_user() {
        let inst = FastVideoInstaller::new(FastVideoConfig::default());
        let cmd = inst.chown_build_dir("ml-user");
        assert_eq!(cmd.program, "chown");
        assert_eq!(
            cmd.args,
            ["-R", "ml-user:ml-user", FASTVIDEO_BUILD_DIR].map(String::from)
        );
    }

    #[test]
    fn test_pip_install_has_multi_arch_rocm_cmake_args() {
        let inst = FastVideoInstaller::new(FastVideoConfig {
            gpu_archs: "gfx1100;gfx1101".to_string(),
            python_bin: "python3".to_string(),
        });
        let cmd = inst.pip_install_kernel();
        assert!(cmd.args.contains(&"--no-build-isolation".into()));
        assert!(cmd.args.contains(&"--no-deps".into()));
        // Same-version installs must never silently skip a recompile (the
        // 2026-08-26 stale-ABI incident where quant_cuda bound as None).
        assert!(
            cmd.args.contains(&"--force-reinstall".into()),
            "kernel install must force-reinstall to rebuild against live torch ABI"
        );
        let pkg = inst.pip_install_package();
        assert!(pkg.args.contains(&"--force-reinstall".into()));
        let cmake_env = cmd.env.iter().find(|(k, _)| k == "CMAKE_ARGS").unwrap();
        assert!(cmake_env
            .1
            .contains("CMAKE_HIP_ARCHITECTURES=gfx1100;gfx1101"));
        assert!(!cmake_env.1.contains("GPU_BACKEND"));
        assert!(!cmd.env.iter().any(|(key, _)| key == "GPU_BACKEND"));
        assert!(!cmake_env.1.to_ascii_lowercase().contains("tk"));
    }

    #[test]
    fn test_pip_install_sets_same_gpu_archs() {
        let inst = FastVideoInstaller::new(FastVideoConfig {
            gpu_archs: "gfx1100;gfx1101".to_string(),
            python_bin: "python3".to_string(),
        });
        let cmd = inst.pip_install_kernel();
        let gpu_env = cmd.env.iter().find(|(k, _)| k == "GPU_ARCHS").unwrap();
        assert_eq!(gpu_env.1, "gfx1100;gfx1101");
        // LoadHIP.cmake ignores CMAKE_HIP_ARCHITECTURES without this env pin;
        // without it the enumerator silently rewrites the arch list.
        let rocm_arch_env = cmd
            .env
            .iter()
            .find(|(k, _)| k == "PYTORCH_ROCM_ARCH")
            .expect("PYTORCH_ROCM_ARCH must be pinned for LoadHIP.cmake");
        assert_eq!(rocm_arch_env.1, "gfx1100;gfx1101");
    }

    #[test]
    fn test_both_pip_commands_always_allow_selected_interpreter() {
        let inst = FastVideoInstaller::default();
        assert!(inst
            .pip_install_package()
            .args
            .contains(&"--break-system-packages".to_string()));
        assert!(inst
            .pip_install_kernel()
            .args
            .contains(&"--break-system-packages".to_string()));
    }

    #[test]
    fn test_max_jobs_is_cpu_spare_and_capped() {
        assert_eq!(max_jobs_for_parallelism(0), 1);
        assert_eq!(max_jobs_for_parallelism(1), 1);
        assert_eq!(max_jobs_for_parallelism(2), 1);
        assert_eq!(max_jobs_for_parallelism(4), 3);
        assert_eq!(max_jobs_for_parallelism(8), 4);
    }

    #[test]
    fn test_resolve_gpu_archs_prefers_sysfs() {
        let sysfs = vec![" gfx1100 ".to_string(), "gfx1101".to_string()];
        assert_eq!(
            resolve_gpu_archs(&sysfs, Some("gfx1200"), Some("gfx1030"), Some("gfx900")),
            "gfx1100;gfx1101"
        );
    }

    #[test]
    fn test_resolve_gpu_archs_normalizes_and_deduplicates_env() {
        assert_eq!(
            resolve_gpu_archs(&[], Some(" gfx1100, gfx1101;gfx1100\tgfx1101 "), None, None),
            "gfx1100;gfx1101"
        );
        assert_eq!(
            resolve_gpu_archs(&[], None, Some("gfx1100, gfx1101"), None),
            "gfx1100;gfx1101"
        );
    }

    #[test]
    fn test_resolve_gpu_archs_detected_primary_then_default() {
        assert_eq!(
            resolve_gpu_archs(&[], Some(" , ; "), None, Some(" gfx1101 ")),
            "gfx1101"
        );
        assert_eq!(resolve_gpu_archs(&[], None, None, None), "gfx1100");
    }

    #[test]
    fn test_resolve_install_user_precedence_and_blanks() {
        assert_eq!(
            resolve_install_user(Some(" sudo-user "), Some("user")),
            Some("sudo-user".to_string())
        );
        assert_eq!(
            resolve_install_user(Some("   "), Some(" user ")),
            Some("user".to_string())
        );
        assert_eq!(resolve_install_user(None, None), None);
        assert_eq!(resolve_install_user(Some(""), Some(" \t ")), None);
    }

    #[test]
    fn test_heavy_build_warning_is_complete() {
        assert_eq!(
            fastvideo_build_warning("gfx1100;gfx1101"),
            "[FastVideo] Heavy dual-arch HIP compile for gfx1100;gfx1101; MAX_JOBS capped at 4"
        );
    }

    #[test]
    fn test_post_checkout_plan_order_and_privileges() {
        use FastVideoInstallStep::*;

        let plan = post_checkout_plan();
        assert_eq!(
            plan,
            [
                Chown,
                ManagedDependenciesPreflight,
                FlashAttentionPreflight,
                SourcePolicyPreflight,
                KernelInstall,
                PackageInstall,
            ]
        );
        assert!(Chown.requires_sudo());
        for step in [
            ManagedDependenciesPreflight,
            FlashAttentionPreflight,
            SourcePolicyPreflight,
            KernelInstall,
            PackageInstall,
        ] {
            assert!(!step.requires_sudo());
        }
    }

    #[test]
    fn test_flash_attention_preflight_uses_marker_and_required_api() {
        let inst = FastVideoInstaller::new(FastVideoConfig {
            gpu_archs: "gfx1100".to_string(),
            python_bin: "python3.12".to_string(),
        });
        let cmd = inst.flash_attention_preflight();

        assert_eq!(cmd.program, "python3.12");
        assert_eq!(cmd.args[0], "-c");
        assert_eq!(cmd.working_dir, None);
        let script = &cmd.args[1];
        for anchor in [
            "Path.home()",
            ".mlstack/flash-attention/.backend",
            "ck",
            "triton",
            "from flash_attn import",
            "flash_attn_func",
            "flash_attn_varlen_func",
            "flash_attn_varlen_qkvpacked_func",
            "_flash_attn_varlen_forward",
            "_flash_attn_varlen_backward",
        ] {
            assert!(
                script.contains(anchor),
                "missing preflight anchor: {anchor}"
            );
        }
        assert!(!script.contains("fastvideo_kernel"));
        assert!(!script.contains("common_extension"));
    }

    #[test]
    fn test_root_package_install_is_dependency_free_from_clone_root() {
        let inst = FastVideoInstaller::new(FastVideoConfig {
            gpu_archs: "gfx1100".to_string(),
            python_bin: "python3.12".to_string(),
        });
        let cmd = inst.pip_install_package();

        assert_eq!(cmd.program, "python3.12");
        assert_eq!(
            cmd.args,
            [
                "-m",
                "pip",
                "install",
                "--break-system-packages",
                "--no-build-isolation",
                "--no-deps",
                "--no-index",
                "--force-reinstall",
                ".",
            ]
            .map(String::from)
        );
        assert_eq!(cmd.working_dir, Some(PathBuf::from(FASTVIDEO_BUILD_DIR)));
        assert!(cmd
            .env
            .contains(&("PIP_NO_INDEX".to_string(), "1".to_string())));
        assert!(cmd
            .env
            .contains(&("UV_OFFLINE".to_string(), "1".to_string())));
        assert!(!cmd.args.iter().any(|arg| {
            let arg = arg.to_ascii_lowercase();
            arg.contains("cuda") || arg.contains("nvidia") || arg == "torch"
        }));
    }

    #[test]
    fn test_visibility_masks_select_discrete_archs() {
        let archs = vec!["gfx1100".to_string(), "gfx1101".to_string()];
        assert_eq!(
            select_visible_gpu_archs(&archs, Some("0,1"), None, None),
            archs
        );
        assert_eq!(
            select_visible_gpu_archs(&archs, Some("1"), Some("0"), Some("0")),
            vec!["gfx1101".to_string()]
        );
        assert!(select_visible_gpu_archs(&archs, Some("bad,9"), None, None).is_empty());
    }

    #[test]
    fn test_visibility_uuid_mask_selects_every_enumerated_arch() {
        // A GPU-<uuid> mask names DEVICES, so the positional mapping is
        // meaningless: the superset (every enumerated arch) is the intended
        // answer, and it must stay that way while malformed tokens fail closed.
        let archs = vec!["gfx1100".to_string(), "gfx1101".to_string()];
        let uuid = "GPU-a1b2c3d4-e5f6-7890-abcd-ef1234567890";
        assert_eq!(
            select_visible_gpu_archs(&archs, Some(uuid), None, None),
            archs
        );
        // Mixed UUID + in-range ordinal: still a device mask, still a superset.
        assert_eq!(
            select_visible_gpu_archs(&archs, Some(&format!("{uuid},0")), Some("1"), Some("1")),
            archs
        );
    }

    #[test]
    fn test_visibility_malformed_mask_fails_closed() {
        // Not a UUID, not an index → operator error → empty. Widening to every
        // arch here is what shipped a wrongly-arch'd build before.
        let archs = vec!["gfx1100".to_string(), "gfx1101".to_string()];
        for mask in ["bad", "bad,9", "0,bad", "GPU-", "gpu-a1b2c3", "gfx1100"] {
            assert!(
                select_visible_gpu_archs(&archs, Some(mask), None, None).is_empty(),
                "mask {mask:?} must fail closed"
            );
        }
        // A valid UUID does not bless a malformed neighbour.
        assert!(select_visible_gpu_archs(
            &archs,
            Some("GPU-a1b2c3d4-e5f6-7890-abcd-ef1234567890,bad"),
            None,
            None
        )
        .is_empty());
    }

    #[test]
    fn test_visibility_out_of_range_numeric_mask_selects_nothing() {
        // Documented decision (see select_visible_gpu_archs): indices past the
        // enumerated list are a lying mask, not an empty one — no widening.
        let archs = vec!["gfx1100".to_string(), "gfx1101".to_string()];
        assert!(select_visible_gpu_archs(&archs, Some("9"), None, None).is_empty());
        assert!(select_visible_gpu_archs(&archs, Some("7,9"), None, None).is_empty());
        // Partial in-range still narrows to what the mask actually named.
        assert_eq!(
            select_visible_gpu_archs(&archs, Some("1,9"), None, None),
            vec!["gfx1101".to_string()]
        );
    }

    /// T1: an unusable visibility mask must FAIL, not silently become gfx1100.
    #[test]
    fn test_install_archs_refuse_unusable_mask() {
        let gpus = vec!["gfx1101".to_string(), "gfx1102".to_string()];

        // DRM order cannot prove a physical ROCr token; fail closed.
        let err =
            resolve_install_gpu_archs(&gpus, &[], Some("0,bad"), None, None, None, None, None)
                .expect_err("a malformed mask must not resolve to a guessed arch");
        assert!(err.contains("canonical ROCr identity inventory"), "{err}");

        // Out-of-range ordinal: same story.
        assert!(
            resolve_install_gpu_archs(&gpus, &[], Some("9"), None, None, None, None, None).is_err()
        );

        assert!(
            resolve_install_gpu_archs(&gpus, &[], Some("1"), None, None, None, None, None).is_err()
        );
        assert!(
            resolve_install_gpu_archs(&[], &[], Some("0,bad"), None, None, None, None, None)
                .is_err()
        );
        assert_eq!(
            resolve_install_gpu_archs(&[], &[], None, None, None, Some("gfx1201"), None, None),
            Ok("gfx1201".to_string())
        );
    }

    #[test]
    fn canonical_inventory_resolves_apu_first_and_reordered_devices() {
        let gpu = |slot: &str, arch: &str, ordinal: u32, uuid: &str, integrated: bool| {
            crate::gpu::AmdGpu {
                pci_slot: slot.into(),
                pci_device_id: "0x744c".into(),
                marketing_name: None,
                gfx_arch: Some(arch.into()),
                vram_bytes: None,
                is_integrated: integrated,
                uuid: Some(uuid.into()),
                runtime_gpu_ordinal: Some(ordinal),
            }
        };
        let inventory = vec![
            gpu("03:00.0", "gfx1101", 2, "GPU-b", false),
            gpu("00:08.1", "gfx1036", 0, "GPU-apu", true),
            gpu("0b:00.0", "gfx1100", 1, "GPU-a", false),
        ];
        assert_eq!(
            resolve_install_gpu_archs_from_inventory(&inventory, Some("1,2"), None, None, None),
            Ok("gfx1100;gfx1101".into())
        );
        assert_eq!(
            resolve_install_gpu_archs_from_inventory(&inventory, Some("GPU-a"), None, None, None),
            Ok("gfx1100".into())
        );
        assert_eq!(
            resolve_install_gpu_archs_with_visibility(
                &inventory,
                Some("1,2"),
                Some("1"),
                None,
                None,
                None,
                None
            ),
            Ok("gfx1101".into())
        );
        assert!(resolve_install_gpu_archs_with_visibility(
            &inventory,
            Some("1,2"),
            Some("0,GPU-b"),
            None,
            None,
            None,
            None
        )
        .is_err());
        // HIP is ROCr's primary alias; CUDA is not a second relative filter.
        assert_eq!(
            resolve_install_gpu_archs_with_visibility(
                &inventory, Some("1,2"), Some("1"), Some("1"), None, None, None
            ),
            Ok("gfx1101".into())
        );
        // CLR falls back to a selected CUDA mask when HIP is empty.
        // An empty alias without a nonempty alternative never widens to all GPUs.
        assert_eq!(resolve_install_gpu_archs_with_visibility(
            &inventory, Some("1,2"), Some(""), Some("0"), None, None, None
        ), Ok("gfx1100".into()));
        assert!(resolve_install_gpu_archs_with_visibility(
            &inventory, Some("1,2"), Some(""), None, None, None, None
        ).is_err());
        // CUDA also works when HIP is truly unset.
        assert_eq!(
            resolve_install_gpu_archs_with_visibility(
                &inventory, Some("1,2"), None, Some("0"), None, None, None
            ),
            Ok("gfx1100".into())
        );
        assert!(
            resolve_install_gpu_archs_from_inventory(&inventory, Some("9"), None, None, None)
                .is_err()
        );
        assert!(
            resolve_install_gpu_archs_from_inventory(&inventory, Some(""), None, None, None)
                .is_err()
        );
        assert!(resolve_install_gpu_archs_from_inventory(
            &inventory,
            Some("GPU-unknown"),
            None,
            None,
            None
        )
        .is_err());
    }

    #[test]
    fn fallback_keeps_full_rocr_order_before_filtering_discrete_devices() {
        let gpu = |slot: &str, arch: &str, ordinal: u32, uuid: &str, integrated: bool| {
            crate::gpu::AmdGpu {
                pci_slot: slot.into(),
                pci_device_id: "0x744c".into(),
                marketing_name: None,
                gfx_arch: Some(arch.into()),
                vram_bytes: None,
                is_integrated: integrated,
                uuid: Some(uuid.into()),
                runtime_gpu_ordinal: Some(ordinal),
            }
        };
        // Deliberately provide dGPU first: fallback must sort by physical ROCr
        // ordinal and include the APU while interpreting relative aliases.
        let inventory = vec![
            gpu("03:00.0", "gfx1100", 1, "GPU-dgpu", false),
            gpu("00:08.1", "gfx1036", 0, "GPU-apu", true),
        ];
        let (full, discrete) = fastvideo_rocr_fallback_masks_from_inventory(&inventory)
            .expect("identities cover all physical devices");
        assert_eq!(full, "GPU-apu,GPU-dgpu");
        assert_eq!(discrete, "GPU-dgpu");
        let mut no_apu_uuid = inventory.clone();
        no_apu_uuid[1].uuid = None;
        let (ordinal_full, subset) = fastvideo_rocr_fallback_masks_from_inventory(&no_apu_uuid).unwrap();
        assert_eq!((ordinal_full.as_str(), subset.as_str()), ("0,1", "1"));
        let mut missing_physical = inventory.clone();
        missing_physical[0].runtime_gpu_ordinal = Some(2);
        assert!(fastvideo_rocr_fallback_masks_from_inventory(&missing_physical).is_none());


        let resolve = |hip: Option<&str>, cuda: Option<&str>| {
            resolve_install_gpu_archs_with_visibility(
                &inventory,
                Some(&full),
                hip,
                cuda,
                None,
                None,
                None,
            )
        };
        // HIP-only and CUDA-only position 1 identify the dGPU, not compacted
        // fallback position 1 (which would be out of range).
        assert_eq!(resolve(Some("1"), None), Ok("gfx1100".into()));
        assert_eq!(resolve(None, Some("1")), Ok("gfx1100".into()));
        // HIP is primary when both aliases exist; CUDA must not narrow/widen it.
        assert_eq!(resolve(Some("1"), Some("0")), Ok("gfx1100".into()));
        // UUID selectors are device identities, not positional indices.
        assert_eq!(resolve(Some("GPU-dgpu"), None), Ok("gfx1100".into()));
        assert_eq!(resolve(None, Some("GPU-dgpu")), Ok("gfx1100".into()));
        assert_eq!(
            resolve(Some("GPU-dgpu"), Some("GPU-apu")),
            Ok("gfx1100".into())
        );
        // Selecting only the APU is not widened back to all discrete devices.
        assert!(resolve(Some("0"), Some("1")).is_err());
        assert_eq!(resolve(Some(""), Some("1")), Ok("gfx1100".into()));
        assert!(resolve(Some(""), None).is_err());

        let command = fastvideo_verification_command_with_fallback_masks(
            Some(&full), Some(&discrete),
        );
        assert!(command.contains("ROCR_VISIBLE_DEVICES', \"GPU-apu,GPU-dgpu\""));
        assert!(command.contains("FASTVIDEO_VERIFIED_DGPU_ROCR_DEVICES'] = \"GPU-dgpu\""));

        // Ordinal-only systems use the same full physical ordering, rather
        // than accidentally compacting the dGPU to relative slot zero.
        let ordinal_inventory = inventory
            .iter()
            .cloned()
            .map(|mut gpu| {
                gpu.uuid = None;
                gpu
            })
            .collect::<Vec<_>>();
        let (full_ordinals, discrete_ordinal) =
            fastvideo_rocr_fallback_masks_from_inventory(&ordinal_inventory)
                .expect("physical ordinals cover every device");
        assert_eq!(full_ordinals, "0,1");
        assert_eq!(discrete_ordinal, "1");
        assert_eq!(
            resolve_install_gpu_archs_with_visibility(
                &ordinal_inventory,
                Some(&full_ordinals),
                None,
                Some("1"),
                None,
                None,
                None,
            ),
            Ok("gfx1100".into())
        );
        assert_eq!(
            resolve_install_gpu_archs_with_visibility(
                &ordinal_inventory,
                Some(&full_ordinals),
                Some("1"),
                None,
                None,
                None,
                None,
            ),
            Ok("gfx1100".into())
        );
    }

    #[test]
    fn test_gpu_arch_validation_rejects_garbage() {
        assert_eq!(
            resolve_gpu_archs(
                &["not-gfx".to_string(), "gfx1101".to_string()],
                Some("garbage,gfx12zz,gfx1100"),
                None,
                None
            ),
            "gfx1101"
        );
        assert_eq!(
            resolve_gpu_archs(&[], Some("garbage,gfx12zz,gfx1100"), None, None),
            "gfx1100"
        );
    }

    #[test]
    fn test_cleanup_removes_build_dir() {
        let inst = FastVideoInstaller::new(FastVideoConfig::default());
        let cleanup = inst.cleanup();
        assert_eq!(
            cleanup.args,
            ["-rf", "--", FASTVIDEO_BUILD_DIR].map(String::from)
        );
    }

    #[test]
    fn test_sysfs_detection_excludes_apu_and_preserves_discrete_order() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock must be after Unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "rusty-fastvideo-sysfs-{}-{unique}",
            std::process::id()
        ));

        for (card, device_id) in [
            ("card0", "0x15bf"),
            ("card1", "0x744c"),
            ("card2", "0x747e"),
        ] {
            let device = root.join(card).join("device");
            std::fs::create_dir_all(&device).expect("create fake DRM device");
            std::fs::write(device.join("vendor"), "0x1002\n").expect("write fake vendor");
            std::fs::write(device.join("device"), format!("{device_id}\n"))
                .expect("write fake device id");
        }

        assert_eq!(
            detect_discrete_gpu_archs_from_sysfs(&root),
            vec!["gfx1100".to_string(), "gfx1101".to_string()]
        );
        std::fs::remove_dir_all(&root).expect("remove fake DRM tree");
    }

    #[test]
    fn test_config_propagates_python_bin() {
        let inst = FastVideoInstaller::new(FastVideoConfig {
            gpu_archs: "gfx1100".to_string(),
            python_bin: "python3.12".to_string(),
        });
        let cmd = inst.pip_install_kernel();
        assert_eq!(cmd.program, "python3.12");
    }
}
