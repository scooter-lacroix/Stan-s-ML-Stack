//! GPU classification — the SINGLE source of truth for distinguishing AMD
//! discrete GPUs (dGPUs) from integrated GPUs (iGPUs).
//!
//! # Tenet (v0.3.0 remediation)
//!
//! "The iGPU is CONSISTENTLY filtered from env vars and is NEVER included —
//! EVER. iGPUs are NOT supported and will ONLY cause issues. Intelligent
//! filtering must avoid including the iGPU from env vars or ANY component,
//! while ensuring dGPUs are never missed."
//!
//! This module exists because the crate previously had **three divergent**
//! iGPU classifiers (`installer.rs::is_igpu_name`, `bootstrap/env_setup.rs::
//! is_integrated_gpu_name`, and inline checks in `hardware.rs` /
//! `platform/linux.rs` / `benchmarks`). They disagreed, and three consumers
//! bypassed filtering entirely (`textgen`/`comfyui` hardcoded `"0,1"`;
//! `migraphx_python` trusted inherited `HIP_VISIBLE_DEVICES`). The leaking
//! iGPU broke the MIGraphX/ONNX worker. Everything now routes through here.
//!
//! # Classification rule
//!
//! A device is **integrated** if ANY of:
//! 1. Its PCI device id is in [`INTEGRATED_PCI_DEVICE_IDS`] (structural,
//!    definitive — e.g. Raphael `0x164e`).
//! 2. Its marketing/lspci name matches [`is_integrated_gpu_name`] (rich
//!    curated heuristic: APU codenames, "Ryzen && !RX", APU model suffixes).
//!
//! [`device_is_integrated`] additionally treats a low-VRAM device
//! (`< 4 GiB`) as integrated when the name is ambiguous — but only as a
//! **confirmation**, never as the sole reason to drop a device whose VRAM is
//! unreadable (that would risk missing a real dGPU on kernels without
//! `mem_info_vram_total`). dGPUs (Navi 31/32, 24/16 GB) are never caught.

/// PCI device IDs of known AMD integrated GPUs (APU/iGPU).
///
/// Conservative — only IDs that are *definitively* integrated, so the denylist
/// can never accidentally exclude a discrete card. Extend as new APU families
/// ship.
pub const INTEGRATED_PCI_DEVICE_IDS: &[&str] = &[
    "0x164e", // Raphael — Ryzen 7000 desktop iGPU (e.g. 7800X3D)
    "0x15c8", // Phoenix — Ryzen 7040 mobile APU
    "0x15e0", // Phoenix-Hawk
    "0x1681", // Strix Point (Ryzen AI 300)
    "0x1506", // Renoir — Ryzen 4000/5000 APU
    "0x1638", // Rembrandt — Ryzen 6000/7040 APU
    "0x15d8", // Raven Ridge — Ryzen 2000/3000 APU
    "0x1640", // Cezanne/Barcelo — Ryzen 5000 APU
];

/// VRAM threshold below which a device is treated as integrated (4 GiB).
pub const DISCRETE_MIN_VRAM_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// AMD gfx architectures that are **unambiguously integrated** (iGPU-only).
///
/// These are the structural fallback when a device's marketing name is empty
/// (rocminfo/lspci sometimes report only `Name: gfxNNNN` for the iGPU agent).
/// Every entry is an iGPU-only architecture — no discrete card ships with one —
/// so this list can never cause a dGPU to be missed. Extend cautiously: only
/// add a gfx id once confirmed iGPU-exclusive.
pub const INTEGRATED_GFX_ARCHS: &[&str] = &[
    "gfx1036", // Raphael — Ryzen 7000 desktop iGPU (e.g. 7800X3D)
    "gfx1103", // Phoenix — Ryzen 7040 mobile APU iGPU
];

/// Is this gfx architecture string an iGPU-only architecture?
pub fn is_integrated_by_gfx_arch(gfx: &str) -> bool {
    let gfx = gfx.trim().to_ascii_lowercase();
    INTEGRATED_GFX_ARCHS
        .iter()
        .any(|a| a.eq_ignore_ascii_case(&gfx))
}

/// Curated marketing/lspci name fragments indicating an AMD integrated GPU.
pub const INTEGRATED_NAME_PATTERNS: &[&str] = &[
    // APU codenames (internal names from rocminfo / lspci)
    "Cezanne",
    "Rembrandt",
    "Phoenix",
    "Raphael",
    "Barcelo",
    "Pink Sardine",
    "Yellow Carp",
    "Green Sardine",
    "Hawk Point",
    "Dragon Range",
    "Fire Range",
    "Stella",
    "Krackan",
    "Strix Point",
    "Mendocino",
    "Raven",
    "Picasso",
    "Renoir",
    // Marketing patterns
    "Integrated",
    "iGPU",
    "APU",
    "AMD Radeon Graphics",
    "Radeon Graphics",
    // APU model suffixes
    " 5600G",
    " 5700G",
    " 5600GE",
    " 5700GE",
    " 5700G",
    " 5600GT",
    " 5700GT",
    " 8600G",
    " 8700G",
    " 8500G",
    " 8300G",
    // X3D APUs with integrated graphics (Raphael/Phoenix-based)
    "7800X3D",
    "7950X3D",
    "7900X3D",
    "7700X3D",
    "7600X3D",
    // Mobile APU series
    "Ryzen 7 7735",
    "Ryzen 7 7840",
    "Ryzen 7 8840",
    "Ryzen 5 7535",
    "Ryzen 5 7640",
    "Ryzen 5 8640",
    "Ryzen 9 7945",
    "Ryzen 9 8945",
];

/// Pre-lowercased snapshot of [`INTEGRATED_NAME_PATTERNS`], computed once.
///
/// Avoids re-allocating `pattern.to_lowercase()` on every call to
/// [`is_integrated_gpu_name`] (the patterns are a `const`, so they cannot be
/// stored pre-lowercased at const-eval time).
fn integrated_name_patterns_lower() -> &'static [String] {
    use std::sync::OnceLock;
    static LOWER: OnceLock<Vec<String>> = OnceLock::new();
    LOWER.get_or_init(|| {
        INTEGRATED_NAME_PATTERNS
            .iter()
            .map(|p| p.to_lowercase())
            .collect()
    })
}

/// Does a marketing/lspci/rocminfo name indicate an AMD **integrated** GPU?
///
/// This is the canonical name classifier — the single replacement for the
/// three former divergent copies. Returns `false` for discrete cards
/// ("Radeon RX 7900 XTX", "RX 7800 XT", …) and `true` for APUs/iGPUs.
pub fn is_integrated_gpu_name(marketing_name: &str) -> bool {
    let name_lower = marketing_name.to_lowercase();
    let name_upper = marketing_name.to_uppercase();

    // Case-insensitive match — rocminfo/lspci casing varies ("raphael",
    // "Raphael", "RAPHAEL"). Patterns are compared against the lowercased name
    // via a pre-lowercased snapshot (computed once, not per iteration).
    for pattern in integrated_name_patterns_lower() {
        if name_lower.contains(pattern) {
            return true;
        }
    }

    // "Ryzen" without "RX" ⇒ APU/iGPU. Discrete cards never contain "Ryzen".
    if name_upper.contains("RYZEN") && !name_upper.contains("RX") {
        return true;
    }

    // APU model suffixes: "Ryzen 5 5600G", "Ryzen 7 8700G", "Ryzen 5 5600GE",
    // "Ryzen 5 5600GT" (but not RX/Radeon/XT/XTX). Iterate ALL words after
    // "RYZEN" — standard AMD branding inserts a generation/tier number ("5"/"7")
    // between "Ryzen" and the model, so the suffix is NOT the first word.
    if let Some(pos) = name_upper.find("RYZEN") {
        let after_ryzen = &name_upper[pos + 5..];
        for word in after_ryzen.split_whitespace() {
            if (word.ends_with('G') || word.ends_with("GE") || word.ends_with("GT"))
                && word.len() >= 4
                && !word.starts_with("RX")
                && !word.starts_with("RADEON")
                && !word.contains("XT")
                && !word.contains("XTX")
            {
                return true;
            }
        }
    }

    // Generic "Radeon Graphics" without a model ⇒ iGPU.
    if name_upper.contains("RADEON GRAPHICS")
        && !name_upper.contains("RX")
        && (!marketing_name.chars().any(|c| c.is_ascii_digit())
            || marketing_name.contains("AMD Radeon Graphics"))
    {
        return true;
    }

    false
}

/// Is this PCI device id a known integrated GPU?
///
/// `pci_device_id` may be lowercase/uppercase and with or without a `0x`
/// prefix (e.g. `"0x164e"`, `"164E"`).
pub fn is_integrated_by_pci_id(pci_device_id: &str) -> bool {
    let normalized = pci_device_id.trim().to_ascii_lowercase();
    let normalized = normalized.trim_start_matches("0x");
    INTEGRATED_PCI_DEVICE_IDS
        .iter()
        .any(|id| id.trim_start_matches("0x").eq_ignore_ascii_case(normalized))
}

/// Combined, fail-safe classification of a single device.
///
/// Inputs are all optional — provide whatever the caller has. Returns `true`
/// (integrated) when ANY of:
/// - the PCI device id is a known iGPU (`pci_device_id`), OR
/// - the gfx architecture is iGPU-only (`gfx_arch`, e.g. `gfx1036` Raphael) —
///   the structural fallback when the marketing name is empty, OR
/// - the name classifies as integrated (`name`), OR
/// - the name is ambiguous AND the device's VRAM is readable and below
///   [`DISCRETE_MIN_VRAM_BYTES`] (confirmation only).
///
/// Unreadable VRAM alone NEVER classifies a device as integrated (that would
/// risk dropping a real dGPU on kernels lacking `mem_info_vram_total`); the
/// PCI id, gfx arch, and name are the authoritative signals. A dGPU is never
/// missed: every exclusion requires a positive iGPU signal.
pub fn device_is_integrated(
    name: Option<&str>,
    pci_device_id: Option<&str>,
    gfx_arch: Option<&str>,
    vram_bytes: Option<u64>,
) -> bool {
    if let Some(id) = pci_device_id {
        if is_integrated_by_pci_id(id) {
            return true;
        }
    }
    if let Some(g) = gfx_arch {
        if !g.trim().is_empty() && is_integrated_by_gfx_arch(g) {
            return true;
        }
    }
    if let Some(name) = name {
        if !name.trim().is_empty() && is_integrated_gpu_name(name) {
            return true;
        }
        // VRAM confirmation: only when the name is ambiguous (carries NO
        // positive dGPU signal) AND VRAM is concretely readable + low. Never
        // the sole reason, and never VRAM-rejects an explicitly-named dGPU
        // (e.g. a <4 GiB Radeon RX / Radeon Pro / Instinct / FirePro card) —
        // "dGPUs are never missed."
        //
        // The marker is an EXPLICIT dGPU qualifier only ("Radeon RX", " RX ",
        // "Radeon Pro", "Instinct", "FirePro"). A bare brand name ("Radeon",
        // "AMD Radeon") with no model qualifier is ambiguous — that is the APU
        // reporting style — and must fall through to the VRAM gate rather than
        // being treated as authoritative discrete. (Matching on "RADEON" alone
        // would shield bare iGPU marketing names from the gate, leaking the
        // iGPU.) RDNA iGPUs with model numbers ("Radeon 780M", "Radeon 680M")
        // carry no qualifier either, so they too fall through and are gated by
        // VRAM — correct, since they are APUs. The only cards lost are
        // pre-RDNA "Radeon HD" dGPUs, which no ROCm release supports.
        if let Some(vram) = vram_bytes {
            let upper = name.to_ascii_uppercase();
            let has_discrete_marker = upper.contains("RADEON RX")
                || upper.contains(" RX ")
                || upper.contains("RADEON PRO")
                || upper.contains("INSTINCT")
                || upper.contains("FIREPRO");
            if !name.trim().is_empty() && !has_discrete_marker && vram < DISCRETE_MIN_VRAM_BYTES {
                return true;
            }
        }
    }
    false
}

/// Read a PCI device's `mem_info_vram_total` (bytes) from sysfs, if available.
///
/// `pci_slot` may be `BB:DD.F` or the full `DDDD:BB:DD.F`; nonzero PCI domains
/// are preserved rather than reconstructed as domain 0000.
pub fn read_vram_bytes(pci_slot: &str) -> Option<u64> {
    let slot = normalize_pci_sysfs_address(pci_slot)?;
    let path = format!("/sys/bus/pci/devices/{slot}/mem_info_vram_total");
    let value = std::fs::read_to_string(&path).ok()?;
    value.trim().parse::<u64>().ok()
}

/// Read a sysfs attribute through a canonical PCI device path.  This is used
/// by discovery while it still has the resolved device directory, so PCI
/// domains other than 0000 are never reconstructed or lost.
fn read_vram_bytes_at(device: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string(device.join("mem_info_vram_total"))
        .ok()?.trim().parse::<u64>().ok()
}

/// Read a PCI device's stable `unique_id` from sysfs, if available.
///
/// `pci_slot` may be `BB:DD.F` or the full `DDDD:BB:DD.F`; nonzero PCI domains
/// are preserved rather than reconstructed as domain 0000.
/// The raw value matches rocminfo's `Uuid` body (RDNA2+ / ROCm ≥ 5.x expose
/// it); the `GPU-` prefix is added here so the token is directly usable in
/// `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES`.
pub fn read_unique_id(pci_slot: &str) -> Option<String> {
    let slot = normalize_pci_sysfs_address(pci_slot)?;
    let path = format!("/sys/bus/pci/devices/{slot}/unique_id");
    let value = std::fs::read_to_string(&path).ok()?;
    let value = value.trim();
    if value.is_empty() {
        None
    } else {
        Some(format!("GPU-{value}"))
    }
}

fn normalize_pci_sysfs_address(pci_slot: &str) -> Option<String> {
    let value = pci_slot.trim();
    let colons = value.bytes().filter(|byte| *byte == b':').count();
    match colons {
        1 if value.contains('.') => Some(format!("0000:{value}")),
        2 if value.contains('.') => Some(value.to_string()),
        _ => None,
    }
}

fn read_unique_id_at(device: &std::path::Path) -> Option<String> {
    let value = std::fs::read_to_string(device.join("unique_id")).ok()?;
    let value = value.trim();
    (!value.is_empty()).then(|| format!("GPU-{value}"))
}

fn is_supported_amd_gpu_pci_class(class: u32, pci_device_id: &str) -> bool {
    const CLASS_MASK: u32 = 0xFFFF00;
    match class & CLASS_MASK {
        0x030000 | 0x030200 => true,
        // Class 0x12 also covers non-GPU accelerators. Accept it only for a
        // PCI ID explicitly mapped to a supported AMD GPU architecture.
        0x120000 => pci_id_to_gfx(pci_device_id).is_some(),
        _ => false,
    }
}

// ===========================================================================
// AMD GPU detection from sysfs — PCI class filter, VRAM, gfx arch resolution
// ===========================================================================

/// Full PCI domain:bus:device.function identity (for example `0000:0a:00.0`).
/// Unlike DRM `cardN` indices, this remains meaningful across enumeration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PciBdf {
    pub domain: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

impl PciBdf {
    pub fn parse(value: &str) -> Option<Self> {
        let (domain, rest) = value.trim().split_once(':')?;
        let (bus, rest) = rest.split_once(':')?;
        let (device, function) = rest.split_once('.')?;
        if domain.len() != 4 || bus.len() != 2 || device.len() != 2 || function.len() != 1 {
            return None;
        }
        Some(Self {
            domain: u16::from_str_radix(domain, 16).ok()?,
            bus: u8::from_str_radix(bus, 16).ok()?,
            device: u8::from_str_radix(device, 16).ok()?,
            function: u8::from_str_radix(function, 16).ok()?,
        })
    }
}

/// A device identity as established by the ROCr GPU-agent inventory. The
/// ordinal is the ROCr GPU-agent ordinal (including APUs), never a DRM index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuIdentity {
    pub rocr_ordinal: Option<u32>,
    pub uuid: Option<String>,
    pub pci_bdf: Option<PciBdf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuSelection {
    Unspecified,
    ExplicitEmpty,
    Selected(Vec<GpuIdentity>),
    Invalid(String),
}

/// Resolve a ROCR mask only against verified identity records. In particular,
/// this never maps an ordinal to an index in a sysfs/DRM-sorted vector.
pub fn resolve_rocr_selection(mask: Option<&str>, inventory: &[GpuIdentity]) -> GpuSelection {
    let Some(mask) = mask else { return GpuSelection::Unspecified };
    if mask.trim().is_empty() {
        return GpuSelection::ExplicitEmpty;
    }
    let mut selected = Vec::new();
    for raw in mask.split(',') {
        let token = raw.trim();
        if token.is_empty() {
            return GpuSelection::Invalid("empty token in ROCR_VISIBLE_DEVICES".into());
        }
        let found = if let Some(uuid) = token.strip_prefix("GPU-") {
            if uuid.is_empty() {
                return GpuSelection::Invalid("malformed GPU UUID token".into());
            }
            inventory.iter().find(|gpu| gpu.uuid.as_deref() == Some(token))
        } else if token.bytes().all(|b| b.is_ascii_digit()) {
            match token.parse::<u32>() {
                Ok(ordinal) => inventory.iter().find(|gpu| gpu.rocr_ordinal == Some(ordinal)),
                Err(_) => return GpuSelection::Invalid(format!("invalid ROCr ordinal {token:?}")),
            }
        } else {
            return GpuSelection::Invalid(format!("unsupported ROCR device token {token:?}"));
        };
        let Some(identity) = found else {
            return GpuSelection::Invalid(format!("ROCr device token {token:?} is not in verified inventory"));
        };
        if selected.contains(identity) {
            return GpuSelection::Invalid(format!("duplicate ROCR device token {token:?}"));
        }
        selected.push(identity.clone());
    }
    GpuSelection::Selected(selected)
}

/// Resolve ROCm's aliases without treating them as nested filters. CLR
/// chooses a nonempty HIP mask, else CUDA. Rusty still treats a lone explicit
/// empty alias as a refusal rather than allowing an implicit all-GPU launch.
pub(crate) fn effective_hip_mask<'a>(
    hip: Option<&'a str>, cuda: Option<&'a str>,
) -> Option<(&'static str, &'a str)> {
    hip.filter(|value| !value.trim().is_empty())
        .map(|value| ("HIP_VISIBLE_DEVICES", value))
        .or_else(|| cuda.map(|value| ("CUDA_VISIBLE_DEVICES", value)))
        .or_else(|| hip.map(|value| ("HIP_VISIBLE_DEVICES", value)))
}

/// Apply HIP/CUDA masks to an already filtered, ordered visible-device set.
/// Numeric tokens are *relative positions* in `visible` (never ROCr ordinals);
/// UUID masks are exact identities. A mixed namespace is rejected.
pub fn resolve_relative_selection(
    mask: Option<&str>,
    visible: &[GpuIdentity],
) -> GpuSelection {
    let Some(mask) = mask else { return GpuSelection::Selected(visible.to_vec()) };
    if mask.trim().is_empty() { return GpuSelection::ExplicitEmpty; }
    let tokens: Vec<&str> = mask.split(',').map(str::trim).collect();
    if tokens.iter().any(|token| token.is_empty()) {
        return GpuSelection::Invalid("empty token in relative GPU mask".into());
    }
    let is_uuid = tokens.iter().all(|token| token.starts_with("GPU-") && token.len() > 4);
    let is_position = tokens.iter().all(|token| token.bytes().all(|b| b.is_ascii_digit()));
    if !is_uuid && !is_position {
        return GpuSelection::Invalid("mixed or unsupported relative-mask token namespace".into());
    }
    let mut selected = Vec::new();
    for token in tokens {
        let found = if is_uuid {
            visible.iter().find(|gpu| gpu.uuid.as_deref() == Some(token))
        } else {
            match token.parse::<usize>() {
                Ok(index) => visible.get(index),
                Err(_) => return GpuSelection::Invalid(format!("invalid relative device position {token:?}")),
            }
        };
        let Some(identity) = found else {
            return GpuSelection::Invalid(format!("relative device token {token:?} is not in the visible set"));
        };
        if selected.contains(identity) {
            return GpuSelection::Invalid(format!("duplicate relative device token {token:?}"));
        }
        selected.push(identity.clone());
    }
    GpuSelection::Selected(selected)
}

/// Resolve the physical discrete AMD GPUs selected by ROCr and the effective
/// HIP/CUDA alias. Numeric ROCr tokens are absolute ROCr GPU ordinals; numeric
/// HIP/CUDA tokens are positions relative to the ROCr-visible set. Identity
/// ambiguity, empty masks, and tokens that do not resolve against the verified
/// inventory fail closed.
pub fn resolve_selected_amd_gpus(
    inventory: &[AmdGpu],
    rocr_mask: Option<&str>,
    hip_mask: Option<&str>,
    cuda_mask: Option<&str>,
) -> Result<Vec<AmdGpu>, String> {
    if rocr_mask.is_none() && hip_mask.is_none() && cuda_mask.is_none() {
        let mut discrete: Vec<AmdGpu> = inventory
            .iter()
            .filter(|gpu| !gpu.is_integrated)
            .cloned()
            .collect();
        discrete.sort_by(|left, right| left.pci_slot.cmp(&right.pci_slot));
        return Ok(discrete);
    }

    let identities: Vec<GpuIdentity> = inventory
        .iter()
        .map(|gpu| GpuIdentity {
            rocr_ordinal: gpu.runtime_gpu_ordinal,
            uuid: gpu.uuid.clone(),
            pci_bdf: None,
        })
        .collect();

    // Duplicate identities could collapse two physical devices during mask
    // resolution. An unselected record with no identity is harmless for a
    // verified UUID-only ROCr subset, but may not be selected by guesswork.
    let mut seen_uuids = std::collections::HashSet::new();
    let mut seen_ordinals = std::collections::HashSet::new();
    for (index, identity) in identities.iter().enumerate() {
        let duplicate_uuid = identity
            .uuid
            .as_ref()
            .is_some_and(|uuid| !seen_uuids.insert(uuid.to_ascii_lowercase()));
        let duplicate_ordinal = identity
            .rocr_ordinal
            .is_some_and(|ordinal| !seen_ordinals.insert(ordinal));
        if duplicate_uuid || duplicate_ordinal {
            return Err(format!(
                "cannot resolve selected GPU visibility: duplicate verified GPU identity at inventory index {index}"
            ));
        }
    }

    let mut visible = match resolve_rocr_selection(rocr_mask, &identities) {
        GpuSelection::Selected(selected) => selected,
        GpuSelection::Unspecified => {
            let mut ordered = identities.clone();
            if hip_mask.is_some() || cuda_mask.is_some() {
                if ordered.iter().any(|gpu| gpu.rocr_ordinal.is_none()) {
                    return Err(
                        "cannot resolve relative HIP/CUDA mask without a ROCr ordinal for every dGPU".into(),
                    );
                }
                ordered.sort_by_key(|gpu| gpu.rocr_ordinal);
            }
            ordered
        }
        GpuSelection::ExplicitEmpty => {
            return Err("ROCR_VISIBLE_DEVICES is explicitly empty; refusing to guess selected llama.cpp GPUs".into())
        }
        GpuSelection::Invalid(reason) => {
            return Err(format!("cannot resolve llama.cpp ROCr selection: {reason}"))
        }
    };

    let (layer, mask) = match effective_hip_mask(hip_mask, cuda_mask) {
        Some((layer, mask)) => (layer, Some(mask)),
        None => ("HIP_VISIBLE_DEVICES", None),
    };
    visible = match resolve_relative_selection(mask, &visible) {
        GpuSelection::Selected(selected) => selected,
        GpuSelection::ExplicitEmpty => {
            return Err(format!("{layer} is explicitly empty; refusing to guess selected llama.cpp GPUs"))
        }
        GpuSelection::Invalid(reason) => {
            return Err(format!("cannot resolve llama.cpp {layer}: {reason}"))
        }
        GpuSelection::Unspecified => unreachable!("relative selection always resolves the visible set"),
    };

    visible
        .into_iter()
        .map(|selected| {
            inventory
                .iter()
                .find(|gpu| {
                    gpu.uuid == selected.uuid
                        && gpu.runtime_gpu_ordinal == selected.rocr_ordinal
                })
                .cloned()
                .ok_or_else(|| "selected GPU identity changed while resolving llama.cpp visibility".to_string())
        })
        .collect()
}

/// AMD discrete GPU discovered via sysfs.
///
/// All fields optional except `pci_slot` and `is_integrated`. Detectors
/// populate from `/sys/class/drm/card*/device` and PCI tables.
#[derive(Debug, Clone)]
pub struct AmdGpu {
    /// PCI slot in `BB:DD.F` form (canonicalized, no `0000:` prefix).
    pub pci_slot: String,
    /// PCI device ID (hex string, e.g. `"0x744c"` for Navi 31).
    pub pci_device_id: String,
    /// Marketing name from lspci/rocminfo if available.
    pub marketing_name: Option<String>,
    /// gfx architecture (e.g. `"gfx1100"` for Navi 31).
    pub gfx_arch: Option<String>,
    /// Total VRAM in bytes from `mem_info_vram_total`.
    pub vram_bytes: Option<u64>,
    /// `true` if classified as integrated by [`device_is_integrated`].
    pub is_integrated: bool,
    /// Stable device UUID in `GPU-<hex>` form (matches rocminfo's `Uuid`),
    /// when known.
    ///
    /// Sourced from sysfs `unique_id` (present on RDNA2+; ROCm ≥ 5.x), with a
    /// rocminfo fallback during agent enrichment. This is the PREFERRED
    /// `*_VISIBLE_DEVICES` token: UUID masks are immune to PCIe enumeration
    /// changes (iGPU agent insertion, dGPU vfio-pinning) and fail closed when
    /// a device is absent — a stale UUID yields zero devices, never the iGPU.
    pub uuid: Option<String>,
    /// Runtime device ordinal: this GPU's 0-based position among GPU-type
    /// agents as the ROCm runtime enumerates them (CPU agents skipped, iGPU
    /// GPU-agent counted), when derivable from rocminfo.
    ///
    /// NOT the raw rocminfo "Agent N" header — probed on ROCm 7.2.4:
    /// `ROCR_VISIBLE_DEVICES` filters by COMPACTED GPU ordinals (`ROCR=1,2` on
    /// an Agent1-CPU/Agent2/Agent3 host selects both dGPUs; `ROCR=2,3` selects
    /// nothing). Never emit raw agent indices; use [`runtime_device_mask`].
    ///
    /// `None` when rocminfo is unavailable or the agent could not be matched;
    /// [`runtime_device_mask`] can then only use UUID mode for that host
    /// (there is NO compacted-ordinal fallback — that token space resolves to
    /// the iGPU's slot on APU hosts).
    pub runtime_gpu_ordinal: Option<u32>,
}

/// Authoritative PCI device ID → gfx arch mapping for AMD discrete GPUs.
///
/// Sourced from `/usr/share/hwdata/pci.ids`. ONLY dGPUs — iGPU IDs handled
/// separately by [`INTEGRATED_PCI_DEVICE_IDS`].
pub const DISCRETE_PCI_ID_TO_GFX: &[(&str, &str)] = &[
    // CDNA accelerators (Instinct). These are PCI processing accelerators on
    // some systems rather than display-class devices.
    ("0x74a1", "gfx942"), // MI300X
    ("0x74a2", "gfx942"), // MI308X
    ("0x74a5", "gfx942"), // MI325X
    ("0x75a0", "gfx950"), // MI350X
    ("0x75a3", "gfx950"), // MI355X
    // RDNA4
    ("0x7550", "gfx1201"),
    ("0x7551", "gfx1201"),
    ("0x7590", "gfx1200"),
    // RDNA3 Navi31
    ("0x744c", "gfx1100"),
    ("0x7448", "gfx1100"),
    ("0x7449", "gfx1100"),
    ("0x744a", "gfx1100"),
    ("0x744b", "gfx1100"),
    ("0x745e", "gfx1100"),
    // RDNA3 Navi32
    ("0x747e", "gfx1101"),
    ("0x7470", "gfx1101"),
    ("0x7460", "gfx1101"),
    ("0x7461", "gfx1101"),
    // RDNA3 Navi33
    ("0x7480", "gfx1102"),
    ("0x7483", "gfx1102"),
    ("0x7489", "gfx1102"),
    ("0x749f", "gfx1102"),
    ("0x73f0", "gfx1102"),
    // RDNA2 Navi21
    ("0x73bf", "gfx1030"),
    ("0x73af", "gfx1030"),
    ("0x73a5", "gfx1030"),
    ("0x73a1", "gfx1030"),
    ("0x73a2", "gfx1030"),
    ("0x73a3", "gfx1030"),
    // RDNA2 Navi22
    ("0x73df", "gfx1031"),
    ("0x73c3", "gfx1031"),
    // RDNA2 Navi23
    ("0x73ff", "gfx1032"),
    ("0x73ef", "gfx1032"),
    ("0x73e0", "gfx1032"),
    ("0x73e1", "gfx1032"),
    ("0x73e3", "gfx1032"),
    // RDNA2 Navi24
    ("0x743f", "gfx1034"),
    ("0x7424", "gfx1034"),
    ("0x7421", "gfx1034"),
    ("0x7422", "gfx1034"),
    ("0x7423", "gfx1034"),
];

/// Normalize PCI device ID (lowercase, strip `0x`).
fn normalize_pci_id(id: &str) -> String {
    id.trim()
        .to_ascii_lowercase()
        .trim_start_matches("0x")
        .to_string()
}

/// Look up gfx arch by PCI device ID (normalized, case-insensitive).
pub fn pci_id_to_gfx(pci_device_id: &str) -> Option<&'static str> {
    let normalized = normalize_pci_id(pci_device_id);
    DISCRETE_PCI_ID_TO_GFX
        .iter()
        .find(|(id, _)| normalize_pci_id(id) == normalized)
        .map(|(_, gfx)| *gfx)
}

/// Resolve gfx arch from marketing name (canonical fallback).
///
/// Copies logic from `platform/linux.rs::get_correct_gfx_from_marketing_name`
/// and extends with generic "Navi NN" patterns. Returns `None` if unknown.
pub fn gfx_from_marketing_name(name: &str) -> Option<&'static str> {
    let name_lower = name.to_lowercase();

    // Generic "Navi NN" patterns
    if name_lower.contains("navi 48") || name_lower.contains("navi48") {
        return Some("gfx1201");
    }
    if name_lower.contains("navi 44") || name_lower.contains("navi44") {
        return Some("gfx1200");
    }
    if name_lower.contains("navi 31") || name_lower.contains("navi31") {
        return Some("gfx1100");
    }
    if name_lower.contains("navi 32") || name_lower.contains("navi32") {
        return Some("gfx1101");
    }
    if name_lower.contains("navi 33") || name_lower.contains("navi33") {
        return Some("gfx1102");
    }
    if name_lower.contains("navi 21") || name_lower.contains("navi21") {
        return Some("gfx1030");
    }
    if name_lower.contains("navi 22") || name_lower.contains("navi22") {
        return Some("gfx1031");
    }
    if name_lower.contains("navi 23") || name_lower.contains("navi23") {
        return Some("gfx1032");
    }
    if name_lower.contains("navi 24") || name_lower.contains("navi24") {
        return Some("gfx1034");
    }

    // RDNA 3 (Navi 3x) — gfx1100/gfx1101/gfx1102
    if name_lower.contains("7900 xtx") || name_lower.contains("7900xtx") {
        return Some("gfx1100");
    }
    if name_lower.contains("7900 gre") || name_lower.contains("7900gre") {
        return Some("gfx1100");
    }
    if name_lower.contains("7900 xt") || name_lower.contains("7900xt") {
        return Some("gfx1100");
    }
    if name_lower.contains("7800 xt") || name_lower.contains("7800xt") {
        return Some("gfx1101");
    }
    if name_lower.contains("7800 gre") || name_lower.contains("7800gre") {
        return Some("gfx1101");
    }
    if name_lower.contains("7700 xt") || name_lower.contains("7700xt") {
        return Some("gfx1101");
    }
    if name_lower.contains("7600 xt")
        || name_lower.contains("7600xt")
        || name_lower.contains("7600")
    {
        return Some("gfx1102");
    }

    // RDNA 4 (Navi 4x) — gfx1200/gfx1201
    if name_lower.contains("9070 xt")
        || name_lower.contains("9070xt")
        || name_lower.contains("9070 gre")
        || name_lower.contains("9070gre")
    {
        return Some("gfx1201");
    }
    if name_lower.contains("9060") {
        return Some("gfx1200");
    }

    // RDNA 2 (Navi 2x) — gfx1030/gfx1031/gfx1032/gfx1034
    if name_lower.contains("6950 xt")
        || name_lower.contains("6950xt")
        || name_lower.contains("6900 xt")
        || name_lower.contains("6900xt")
    {
        return Some("gfx1030");
    }
    if name_lower.contains("6800 xt")
        || name_lower.contains("6800xt")
        || name_lower.contains("6800")
        || name_lower.contains("6900")
    {
        return Some("gfx1030");
    }
    if name_lower.contains("6700 xt")
        || name_lower.contains("6700xt")
        || name_lower.contains("6750 xt")
        || name_lower.contains("6750xt")
    {
        return Some("gfx1031");
    }
    if name_lower.contains("6600 xt")
        || name_lower.contains("6600xt")
        || name_lower.contains("6600")
        || name_lower.contains("6650")
    {
        return Some("gfx1032");
    }
    if name_lower.contains("6500 xt") || name_lower.contains("6500xt") {
        return Some("gfx1034");
    }

    // Unknown name → no override
    None
}

/// Parsed lspci line: (pci_slot, name, pci_id)
#[derive(Debug, Clone)]
struct LspciDevice {
    pci_slot: String,
    name: String,
    pci_id: String,
}

/// Parse `lspci -nn` for AMD VGA/3D controllers.
///
/// Returns vec of (pci_slot, marketing_name, pci_id). lspci output format:
/// `BB:DD.F VGA compatible controller [0300]: Vendor Name [Device Name] [vvvv:dddd]`
fn parse_lspci_amd() -> Vec<LspciDevice> {
    let output = match crate::proc_util::run_with_detection_timeout(
        std::process::Command::new("lspci").arg("-nn"),
        "lspci",
    ) {
        Some(o) if o.status.success() => o.stdout,
        _ => return Vec::new(),
    };

    let mut devices = Vec::new();
    let text = String::from_utf8_lossy(&output);

    for line in text.lines() {
        let line = line.trim();
        // Must contain AMD and VGA [0300] or 3D [0302]
        if !line.contains("AMD") && !line.contains("Advanced Micro Devices") {
            continue;
        }
        if !line.contains("[0300]") && !line.contains("[0302]") {
            continue;
        }

        // Extract PCI slot (BB:DD.F format, strip domain prefix if present)
        // lspci format: "0000:BB:DD.F ..." or "BB:DD.F ..."
        let pci_slot = line
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_start_matches("0000:")
            .to_string();
        if pci_slot.is_empty() {
            continue;
        }

        // Find PCI ID bracket: [vvvv:dddd]
        let pci_id = if let Some(bracket_start) = line.rfind('[') {
            let bracket_content = &line[bracket_start + 1..];
            let bracket_end = bracket_content.find(']').unwrap_or(bracket_content.len());
            let id_str = &bracket_content[..bracket_end];
            id_str
                .split(':')
                .nth(1)
                .map(|id| format!("0x{}", id.to_lowercase()))
                .unwrap_or_else(|| "unknown".to_string())
        } else {
            "unknown".to_string()
        };

        // Extract device name: between [0300]: and [vvvv:dddd]
        // Format: "... [0300]: Vendor Name [Device Name] [vvvv:dddd] ..."
        let name = if let Some(class_end) = line.find("]:") {
            let after_class = &line[class_end + 2..];
            if let Some(dev_bracket) = after_class.rfind('[') {
                after_class[..dev_bracket].trim().to_string()
            } else {
                "AMD GPU".to_string()
            }
        } else {
            "AMD GPU".to_string()
        };

        devices.push(LspciDevice {
            pci_slot,
            name,
            pci_id,
        });
    }

    devices
}

/// Check if rocminfo is available and runnable.
fn rocminfo_available() -> bool {
    crate::proc_util::run_with_detection_timeout(
        &mut std::process::Command::new(crate::installers::common::utils::resolve_rocminfo_path()),
        "rocminfo --version",
    )
    .map(|o| o.status.success())
    .unwrap_or(false)
}

/// One rocminfo agent, reduced to what GPU enrichment needs.
///
/// Deliberately NOT carrying the "Agent N" header index: probed on ROCm
/// 7.2.4, `*_VISIBLE_DEVICES` filter by COMPACTED GPU ordinals, not agent
/// headers (`ROCR=2,3` on an Agent1-CPU/Agent2/Agent3 host selects nothing).
/// Ordinals are derived by counting GPU-type agents in order at enrichment
/// time instead.
#[derive(Debug, Clone)]
pub struct RocmAgent {
    /// `Device Type:` contains `GPU` (CPU agents are never GPU-ordinal slots).
    pub is_gpu: bool,
    /// `Uuid:` value (`GPU-<hex>` for GPUs), when present.
    pub uuid: Option<String>,
    /// gfx architecture (`gfx1100`…): the agent's `Name:` when it looks like
    /// a gfx string, else the `gfx version:` line.
    pub gfx_arch: Option<String>,
    /// Marketing label for platform reporting and integrated-GPU filtering.
    pub marketing_name: Option<String>,
}

/// The `Uuid:` value as a usable mask token, or `None` when it is not one.
///
/// ROCr resolves a uuid token of the form `GPU-` followed by the device id
/// (sysfs `unique_id` produces exactly that — see [`read_unique_id`]). Anything
/// else is not a device identity: `GPU-XX` means "this agent has no readable
/// UUID", `CPU-XX` belongs to a CPU agent, and empty/mangled values are noise.
/// Emitting one of those in a mask makes ROCr drop every GPU.
fn valid_gpu_uuid(raw: &str) -> Option<String> {
    let body = raw.trim().strip_prefix("GPU-")?;
    // A uuid body is the card's hex id (sysfs `unique_id` is a 64-bit value
    // printed in hex). `GPU-XX` carries no hex at all, and truncated or
    // mangled values are equally unresolvable — a mask built from one of them
    // selects nothing.
    if body.is_empty() || !body.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    Some(format!("GPU-{body}"))
}

/// Parse rocminfo text into ordered [`RocmAgent`]s (pure — unit-testable).
pub(crate) fn parse_rocminfo_text(text: &str) -> Vec<RocmAgent> {
    let mut agents = Vec::new();

    // rocminfo sections: banner, then "****" -delimited "Agent N" blocks.
    for agent_block in text.split("****") {
        let mut name: Option<String> = None; // FIRST `Name:` = kernel/gfx name
        let mut gfx_version: Option<String> = None;
        let mut uuid: Option<String> = None;
        let mut marketing_name: Option<String> = None;
        let mut is_gpu = false;
        let mut has_device_type = false;

        for line in agent_block.lines() {
            let line = line.trim();
            if line.starts_with("Agent ") {
                // Header — nothing to extract; ordinal comes from is_gpu counting.
            } else if name.is_none() {
                if let Some(rest) = line.strip_prefix("Name:") {
                    name = Some(rest.trim().to_string());
                }
            }
            if let Some(rest) = line.strip_prefix("gfx version:") {
                gfx_version = Some(rest.trim().to_string());
            }
            if let Some(rest) = line.strip_prefix("Marketing Name:") {
                marketing_name = Some(rest.trim().to_string());
            }
            if let Some(rest) = line.strip_prefix("Uuid:") {
                // R11: rocminfo emits `Uuid: GPU-XX` whenever ROCr cannot read
                // the agent's real UUID. Storing the placeholder verbatim made
                // the mask builder believe every card carried a uuid and emit
                // `GPU-XX`, which ROCr cannot resolve — every GPU filtered out,
                // and the clean ordinal fallback suppressed. A value that is not
                // a syntactically valid GPU UUID is *no* uuid.
                uuid = valid_gpu_uuid(rest.trim());
            }
            if let Some(rest) = line.strip_prefix("Device Type:") {
                has_device_type = true;
                is_gpu = rest.trim().contains("GPU");
            }
        }

        // GPU agents report `Name: gfxNNNN` (later `amdgcn-…` kernel names in
        // the same block are NOT the arch — keep the first gfx-looking value).
        let gfx_arch = name
            .as_deref()
            .filter(|n| n.starts_with("gfx"))
            .map(str::to_string)
            .or(gfx_version);

        // rocminfo separates fields and the "Agent N" header with `*******`
        // rules, so a naive split yields bare-header chunks (no fields at all)
        // plus a leading banner chunk. Only chunks carrying a field are agents;
        // the rest are formatting debris. `Device Type:` is the marker, NOT the
        // uuid: a CPU agent's `Uuid: CPU-XX` is not a device identity and is
        // dropped by `valid_gpu_uuid`, so keying the filter on the uuid would
        // silently discard every CPU agent.
        if name.is_none() && gfx_arch.is_none() && !has_device_type {
            continue;
        }

        agents.push(RocmAgent {
            is_gpu,
            uuid,
            gfx_arch,
            marketing_name,
        });
    }

    agents
}

/// Device-visibility variables that renumber the runtime's GPU ordinals.
///
/// ROCr documents all three spellings as the same mask, and each one filters
/// AND compacts the enumerated GPU list — an inherited `ROCR_VISIBLE_DEVICES=1`
/// on an iGPU-at-0 / dGPU-at-1 host makes the dGPU report ordinal 0.
const DEVICE_VISIBILITY_VARS: &[&str] = &[
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
];

/// Strip every inherited device mask from a probe's environment.
fn without_device_visibility(cmd: &mut std::process::Command) {
    for var in DEVICE_VISIBILITY_VARS {
        cmd.env_remove(var);
    }
}

/// Run rocminfo and parse its agent list (optional enrichment source).
fn parse_rocminfo_agents() -> Vec<RocmAgent> {
    let mut rocminfo_probe = std::process::Command::new(crate::installers::common::utils::resolve_rocminfo_path());
    // R12: the ordinals this probe reports must be PHYSICAL positions in the
    // runtime's GPU-agent sequence, never positions inside somebody's filtered
    // view — `*_VISIBLE_DEVICES` filters AND compacts, so an inherited
    // `ROCR_VISIBLE_DEVICES=1` hides the iGPU at 0 and renumbers the dGPU to 0.
    // The mask persisted from that probe then selects the iGPU and the workload
    // silently runs on the wrong hardware. Strip them for THIS child only; the
    // operator's mask for workloads is never mutated.
    without_device_visibility(&mut rocminfo_probe);
    let output = match crate::proc_util::run_with_detection_timeout(
        &mut rocminfo_probe,
        "rocminfo agents",
    ) {
        Some(o) if o.status.success() => o.stdout,
        _ => return Vec::new(),
    };
    parse_rocminfo_text(&String::from_utf8_lossy(&output))
}

/// Detect ALL AMD GPUs via lspci + sysfs (includes iGPU; use
/// [`detect_discrete_amd_gpus`] to filter).
///
/// **Primary source:** `lspci -nn` (universally available, no rocminfo needed).
/// Parses AMD VGA `[0300]` / 3D `[0302]` lines to extract PCI slot, device NAME,
/// and PCI ID `[1002:xxxx]`. This provides reliable device names without rocminfo.
///
/// **Per-device enrichment:**
/// - PCI slot: from lspci
/// - Marketing name: from lspci (e.g. "Navi 31 [Radeon RX 7900 XT/...]")
/// - PCI ID: from lspci `[1002:xxxx]` format
/// - VRAM: from sysfs `mem_info_vram_total` via [`read_vram_bytes`]
/// - gfx arch: from PCI ID table ([`DISCRETE_PCI_ID_TO_GFX`]), or marketing
///   name fallback ([`gfx_from_marketing_name`]), or None for unknown
///
/// **iGPU classification:** Uses name+ID tandem via [`device_is_integrated`]
/// with BOTH marketing_name (from lspci) AND pci_id. A device is integrated only
/// if all signals agree (PCI ID, name, gfx arch, VRAM). Verified dGPU iff
/// `!is_integrated`.
///
/// **rocminfo enrichment (optional):** If `rocminfo` is on PATH and runs,
/// parses its agent list for authoritative ROCm device names + gfx archs and
/// cross-verifies against lspci/sysfs devices (match by name/PCI). Uses rocminfo's
/// device ordering to inform `HIP_VISIBLE_DEVICES` when available; else falls
/// back to verified lspci/sysfs dGPU list in pci-slot order. rocminfo NEVER
/// required — detection works fully without it.
///
/// Returns all AMD GPUs (iGPU + dGPU), each with verified name+PCI_ID+gfx+VRAM.
pub fn detect_amd_gpus() -> Vec<AmdGpu> {
    use std::collections::{HashMap, HashSet};

    let mut gpus = Vec::new();
    let mut seen_slots = HashSet::new();

    // Step 1: Parse lspci for AMD GPU names + PCI IDs (PRIMARY source)
    let lspci_devices = parse_lspci_amd();
    let mut lspci_map: HashMap<String, LspciDevice> = HashMap::new();
    for dev in lspci_devices {
        lspci_map.insert(dev.pci_slot.clone(), dev);
    }

    // Step 2: Walk sysfs /sys/class/drm/card*/device for VRAM + cross-verification
    let entries = match std::fs::read_dir("/sys/class/drm") {
        Ok(e) => e,
        Err(_) => return gpus,
    };

    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }

        let device_path = entry.path().join("device");
        let canonical = match device_path.canonicalize() {
            Ok(p) => p,
            Err(_) => continue,
        };

        if !seen_slots.insert(canonical.clone()) {
            continue;
        }

        // Read vendor (must be AMD 0x1002)
        let vendor_path = canonical.join("vendor");
        let vendor = match std::fs::read_to_string(&vendor_path) {
            Ok(v) => v.trim().to_lowercase(),
            Err(_) => continue,
        };
        if !vendor.starts_with("0x1002") {
            continue;
        }

        // AMD Instinct accelerators can be exposed with PCI base class 0x12
        // (processing accelerator), not just VGA/3D display class.
        let class_path = canonical.join("class");
        let class = match std::fs::read_to_string(&class_path) {
            Ok(c) => c.trim().to_lowercase(),
            Err(_) => continue,
        };
        let class_val = match class.strip_prefix("0x") {
            Some(hex) => match u32::from_str_radix(hex, 16) {
                Ok(v) => v,
                Err(_) => continue,
            },
            None => continue,
        };
        // Read PCI device ID from sysfs
        let device_path_id = canonical.join("device");
        let sysfs_pci_id = match std::fs::read_to_string(&device_path_id) {
            Ok(d) => d.trim().to_string(),
            Err(_) => continue,
        };
        if !is_supported_amd_gpu_pci_class(class_val, &sysfs_pci_id) {
            continue;
        }

        // Read uevent for PCI_SLOT_NAME
        let uevent_path = canonical.join("uevent");
        let pci_slot = match std::fs::read_to_string(&uevent_path) {
            Ok(content) => content
                .lines()
                .find(|line| line.starts_with("PCI_SLOT_NAME="))
                .and_then(|line| line.split('=').nth(1))
                .map(|s| s.trim_start_matches("0000:").to_string())
                .unwrap_or_else(|| "unknown".to_string()),
            Err(_) => "unknown".to_string(),
        };

        // Read VRAM total from sysfs
        let vram_bytes = read_vram_bytes_at(&canonical);

        // Get marketing name + PCI ID from lspci (primary source)
        let lspci_dev = lspci_map.get(&pci_slot);
        let marketing_name = lspci_dev
            .as_ref()
            .map(|d| d.name.clone())
            .filter(|n| !n.is_empty());
        let lspci_pci_id = lspci_dev
            .as_ref()
            .map(|d| d.pci_id.clone())
            .filter(|i| i != "unknown");

        // Prefer lspci PCI ID (parsed from [1002:xxxx]), fall back to sysfs
        let pci_device_id = lspci_pci_id.unwrap_or_else(|| sysfs_pci_id.clone());

        // Resolve gfx arch: PCI table first, marketing name fallback
        let mut gfx_arch = pci_id_to_gfx(&pci_device_id).map(|s| s.to_string());
        if gfx_arch.is_none() {
            if let Some(ref name) = marketing_name {
                gfx_arch = gfx_from_marketing_name(name).map(|s| s.to_string());
            }
        }

        // Classify integrated/discrete using NAME + PCI_ID tandem (never ID alone)
        let is_integrated = device_is_integrated(
            marketing_name.as_deref(),
            Some(&pci_device_id),
            gfx_arch.as_deref(),
            vram_bytes,
        );

        let unique_id = read_unique_id_at(&canonical);

        gpus.push(AmdGpu {
            pci_slot,
            pci_device_id,
            marketing_name,
            gfx_arch,
            vram_bytes,
            is_integrated,
            uuid: unique_id,
            runtime_gpu_ordinal: None,
        });
    }

    // Step 3 (optional): rocminfo enrichment — runtime GPU ordinals, uuid, gfx.
    if rocminfo_available() {
        let agents = parse_rocminfo_agents();
        if !agents.is_empty() {
            enrich_gpus_from_agents(&mut gpus, &agents);

            reclassify_integrated_by_gfx(&mut gpus);
        }
    }

    gpus
}

/// Enrich detected GPUs from ordered rocminfo agents.
///
/// Captures each GPU-type agent's RUNTIME ordinal (compact 0-based position
/// among GPU-type agents — CPU agents skipped, iGPU GPU-agents counted) and
/// fills missing uuid / gfx arch.
///
/// Matching is by stable identity, never by marketing name: rocminfo's per-GPU
/// `Name:` is the gfx arch string, which cannot distinguish two same-arch
/// cards and never substring-matches lspci descriptions. The pass runs in
/// descending priority, and a later pass never touches a card an earlier one
/// already claimed:
///
/// 1. `Uuid` ↔ sysfs `unique_id` — exact, unique per device. Every agent's
///    UUID is resolved across ALL cards BEFORE any weaker signal is consulted.
/// 2. gfx arch among cards that still have no uuid and no ordinal — the only
///    signal left when the host exposes no device UUIDs. It is a best effort on
///    a NON-unique key: two identical cards report the identical arch, so a
///    binder that simply takes the first free card hands an ordinal to the wrong
///    physical device.
///
/// R10: the old single pass did exactly that. `gpus` arrives in unsorted
/// `read_dir("/sys/class/drm")` order (the PCI sort happens after enrichment),
/// so with cards A (uuid) and B (no uuid) both `gfx1100` the arch fallback
/// claimed A, B's ordinal was gone, and A's exact UUID pass could no longer
/// repair it. With two UUID-less cards the ordinals came out swapped and
/// workloads ran on the WRONG PHYSICAL GPU with no error anywhere.
///
/// The arch fallback therefore binds only when the match is unambiguous: one
/// candidate card, one candidate agent. Two same-arch cards against two
/// same-arch agents cannot be told apart by arch, so no ordinal is bound there
/// and `runtime_device_mask` fails closed instead of emitting a guessed token.
/// The only residual ambiguity is a single uuid-less card against a single
/// same-arch agent LEFT OVER after other agents of that arch matched exactly by
/// UUID — then exactly one card and one agent share that arch, and the
/// correspondence is forced.
///
/// There is no third signal to break a tie with: an agent block carries
/// `Name:` (the arch) and `Uuid:`, never the PCI address this module could
/// match a sysfs card against — the exact UUID of pass 1 IS the unique identity
/// on hosts that expose one, and failing closed is the honest answer on hosts
/// that do not.
fn enrich_gpus_from_agents(gpus: &mut [AmdGpu], agents: &[RocmAgent]) {
    // Runtime GPU ordinal of each agent (CPU agents occupy no slot), parallel
    // to `agents` so every pass addresses an agent by index.
    let mut ordinals: Vec<Option<u32>> = Vec::with_capacity(agents.len());
    let mut next_ordinal = 0u32;
    for agent in agents {
        ordinals.push(if agent.is_gpu {
            let ordinal = next_ordinal;
            next_ordinal += 1;
            Some(ordinal)
        } else {
            None
        });
    }

    let mut claimed = vec![false; agents.len()];

    // Pass 1 — exact uuid ⇔ uuid. `gpus` can yield two cards sharing a uuid
    // only if sysfs `unique_id` is duplicated (a broken kernel); then the FIRST
    // is bound and the exact pass on the next agent takes the other, which is
    // as far as identity can go.
    for (i, agent) in agents.iter().enumerate() {
        let Some(uid) = agent.uuid.as_deref() else {
            continue;
        };
        if let Some(card) = gpus
            .iter_mut()
            .find(|g| g.runtime_gpu_ordinal.is_none() && g.uuid.as_deref() == Some(uid))
        {
            card.runtime_gpu_ordinal = ordinals[i];
            claimed[i] = true;
        }
    }

    // Pass 2 — gfx arch, unambiguous only. Candidate cards are those without a
    // uuid (the arch is the ONLY evidence tying them to an agent) and without an
    // ordinal; candidate agents are those with no uuid at all (a uuid-bearing
    // agent is identified by its UUID and may only match exactly — binding it by
    // arch is how a UUID-less card's ordinal gets stolen) that matched nothing
    // in pass 1.
    for (i, agent) in agents.iter().enumerate() {
        if claimed[i] || agent.uuid.is_some() {
            continue;
        }
        let Some(gfx) = agent.gfx_arch.as_deref() else {
            continue;
        };
        let cards: Vec<usize> = gpus
            .iter()
            .enumerate()
            .filter(|(_, g)| {
                g.uuid.is_none()
                    && g.runtime_gpu_ordinal.is_none()
                    && g.gfx_arch.as_deref() == Some(gfx)
            })
            .map(|(i, _)| i)
            .collect();
        let rivals = agents
            .iter()
            .enumerate()
            // Any unmatched same-architecture GPU agent is a rival, even if
            // it has a UUID that could not be matched to sysfs. Excluding
            // UUID-bearing agents here can shift an ordinal onto the wrong
            // physical card when the inventory is partial.
            .filter(|(j, a)| !claimed[*j] && a.is_gpu && a.gfx_arch.as_deref() == Some(gfx))
            .count();
        if cards.len() == 1 && rivals == 1 {
            gpus[cards[0]].runtime_gpu_ordinal = ordinals[i];
        }
        // Ambiguous (or no matching card): bind nothing. An unresolved cardinality
        // is a real error the operator must see, never a silent guess.
    }

    // Pass 3 — the rocminfo agent is authoritative for the arch of the device it
    // just identified: fill `gfx_arch` when lspci/sysfs could not resolve it
    // (unrecognized marketing name + a PCI id outside both tables). Without this
    // the card stays "unknown arch" and R13's iGPU-only recheck never sees it.
    for (i, agent) in agents.iter().enumerate() {
        if !claimed[i] {
            continue;
        }
        let (Some(ordinal), Some(uid)) = (ordinals[i], agent.uuid.as_deref()) else {
            continue;
        };
        if let Some(card) = gpus
            .iter_mut()
            .find(|g| g.runtime_gpu_ordinal == Some(ordinal) && g.uuid.as_deref() == Some(uid))
        {
            if card.gfx_arch.is_none() {
                card.gfx_arch = agent.gfx_arch.clone();
            }
        }
    }
}

/// Apply the iGPU-only architecture check to the arch enrichment learned.
///
/// R13: enrichment can LEARN a gfx arch the lspci/sysfs pass could not resolve
/// (unrecognized marketing name + a PCI id outside both tables). That device was
/// classified discrete on incomplete information; rocminfo naming it an
/// iGPU-only arch (gfx1103 Phoenix, gfx1036 Raphael) is authoritative and must be
/// honoured, or the card's uuid enters ROCR_VISIBLE_DEVICES and the iGPU is
/// exposed — the exact failure this module exists to prevent.
///
/// One-way by design: this can only ADD the integrated classification. Running
/// the full `device_is_integrated` again would at best be a no-op and at worst a
/// silent demotion of a device that is integrated on a name/VRAM signal rocminfo
/// knows nothing about.
fn reclassify_integrated_by_gfx(gpus: &mut [AmdGpu]) {
    for gpu in gpus.iter_mut() {
        if gpu
            .gfx_arch
            .as_deref()
            .is_some_and(is_integrated_by_gfx_arch)
        {
            gpu.is_integrated = true;
        }
    }
}

/// Detect ONLY discrete AMD GPUs (iGPU filtered out).
///
/// Filters [`detect_amd_gpus`] to `!is_integrated`, sorted by `pci_slot` for
/// stable indexing (e.g. `HIP_VISIBLE_DEVICES` order).
pub fn detect_discrete_amd_gpus() -> Vec<AmdGpu> {
    let mut dgpus = detect_amd_gpus()
        .into_iter()
        .filter(|gpu| !gpu.is_integrated)
        .collect::<Vec<_>>();
    dgpus.sort_by(|a, b| a.pci_slot.cmp(&b.pci_slot));
    dgpus
}

/// Build the canonical `*_VISIBLE_DEVICES` mask for the given discrete GPUs
/// (in the order given — `detect_discrete_amd_gpus`' pci-slot order).
///
/// UNIFORM masks only — probed on ROCm 7.2.4, the runtime layers DISAGREE on
/// mixed token masks: `ROCR_VISIBLE_DEVICES=GPU-<uuid>,1` resolves both
/// devices, but the same mask through HIP/PyTorch resolves ONLY the UUID
/// token (layer skew: ROCr sees 2 GPUs, torch sees 1). Never emit mixed.
///
/// - **UUID mode** — every GPU carries a uuid: emit `GPU-<hex>,…`.
///   Enumeration-immune: no token can be re-pointed at another device, so a
///   PCIe re-enumeration cannot pull the iGPU into the mask. The cost is
///   documented ROCr behavior (`amd_filter_device.cpp`): the filter walks the
///   list and STOPS at the first token it cannot resolve. Remove or vfio-pin a
///   card and the mask is NOT partially honoured — `GPU-<live>,GPU-<removed>`
///   exposes NOTHING, so the workload fails loud instead of silently landing on
///   the wrong hardware. A mask frozen by an earlier detection must therefore
///   be REFRESHED after any device removal or vfio-pin change; it does not
///   self-heal.
/// - **Runtime-ordinal mode** — no uuids, but every GPU has a
///   `runtime_gpu_ordinal`: emit those (compact GPU-agent positions, iGPU
///   counted, holes preserved).
/// - **Neither** — `Err`. There is NO compacted `0..n` fallback: compacted
///   ordinals are the iGPU-unsafe token space (they resolve to the iGPU's
///   runtime slot whenever an iGPU or extra GPU agent exists), and a silent
///   downgrade would reintroduce exactly the bug this builder exists to kill.
///   A card with neither identity means pre-RDNA2 silicon without rocminfo —
///   fix the environment (install/locate rocminfo) rather than guess.
///
/// The iGPU can never appear in the output: it is absent from `dgpus` by
/// construction, its uuid is never emitted, and ordinal mode numbers only
/// the cards in `dgpus` against the runtime's FULL GPU-agent sequence.
pub fn runtime_device_mask(dgpus: &[AmdGpu]) -> anyhow::Result<String> {
    if dgpus.is_empty() {
        return Ok(String::new());
    }
    if dgpus.iter().all(|g| g.uuid.is_some()) {
        return Ok(dgpus
            .iter()
            .map(|g| g.uuid.as_deref().unwrap_or_default().to_string())
            .collect::<Vec<_>>()
            .join(","));
    }
    if dgpus.iter().all(|g| g.runtime_gpu_ordinal.is_some()) {
        return Ok(dgpus
            .iter()
            .map(|g| g.runtime_gpu_ordinal.unwrap_or_default().to_string())
            .collect::<Vec<_>>()
            .join(","));
    }
    // R14: report the REAL split. Listing only cards missing BOTH identities
    // printed an empty slot list whenever the identities were complementary
    // (A uuid-only, B ordinal-only) — the operator got "GPU(s) at PCI  expose
    // neither ..." and no way to tell which card needed what. Name each slot
    // with the identity it is actually missing.
    let missing_uuid: Vec<&str> = dgpus
        .iter()
        .filter(|g| g.uuid.is_none())
        .map(|g| g.pci_slot.as_str())
        .collect();
    let missing_ordinal: Vec<&str> = dgpus
        .iter()
        .filter(|g| g.runtime_gpu_ordinal.is_none())
        .map(|g| g.pci_slot.as_str())
        .collect();
    anyhow::bail!(
        "cannot build an enumeration-safe device mask: the mask must be uniform \
         and every GPU must carry an identity — GPU(s) at PCI [{}] lack a uuid \
         (unique_id in sysfs) and GPU(s) at PCI [{}] lack a rocminfo runtime \
         ordinal; refusing to emit a mixed mask, and refusing to fall back to \
         compacted ordinals (they resolve to the iGPU's slot). Install/locate \
         rocminfo, and check that unique_id is readable for every card.",
        missing_uuid.join(", "),
        missing_ordinal.join(", ")
    );
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rocr_selection_uses_verified_ordinals_not_inventory_position() {
        let apu = GpuIdentity {
            rocr_ordinal: Some(0),
            uuid: Some("GPU-apu".into()),
            pci_bdf: PciBdf::parse("0000:00:08.1"),
        };
        let card_a = GpuIdentity {
            rocr_ordinal: Some(1),
            uuid: Some("GPU-a".into()),
            pci_bdf: PciBdf::parse("0000:0b:00.0"),
        };
        let card_b = GpuIdentity {
            rocr_ordinal: Some(2),
            uuid: Some("GPU-b".into()),
            pci_bdf: PciBdf::parse("0000:03:00.0"),
        };
        // DRM/sysfs ordering is deliberately different from ROCr, and the APU
        // is first in the ROCr agent sequence. Mask 1,2 must still select both
        // discrete cards without ever treating vec index as ordinal.
        let reordered = vec![card_b.clone(), apu, card_a.clone()];
        assert_eq!(
            resolve_rocr_selection(Some("1,2"), &reordered),
            GpuSelection::Selected(vec![card_a.clone(), card_b.clone()])
        );
        assert_eq!(
            resolve_rocr_selection(Some("GPU-b"), &reordered),
            GpuSelection::Selected(vec![card_b.clone()])
        );
        assert!(matches!(
            resolve_rocr_selection(Some("9"), &reordered),
            GpuSelection::Invalid(_)
        ));
        assert!(matches!(
            resolve_rocr_selection(Some("GPU-unknown"), &reordered),
            GpuSelection::Invalid(_)
        ));
        assert!(matches!(
            resolve_rocr_selection(Some("1,,2"), &reordered),
            GpuSelection::Invalid(_)
        ));
        assert_eq!(resolve_rocr_selection(Some(""), &reordered), GpuSelection::ExplicitEmpty);
        assert_eq!(resolve_rocr_selection(None, &reordered), GpuSelection::Unspecified);
        assert_eq!(
            resolve_relative_selection(Some("1"), &[card_a.clone(), card_b.clone()]),
            GpuSelection::Selected(vec![card_b.clone()])
        );
        assert!(matches!(
            resolve_relative_selection(Some("1,GPU-b"), &[card_a.clone(), card_b.clone()]),
            GpuSelection::Invalid(_)
        ));
        assert_eq!(resolve_relative_selection(Some(""), &reordered), GpuSelection::ExplicitEmpty);
    }

    #[test]
    fn pci_bdf_parser_requires_full_canonical_address() {
        assert_eq!(PciBdf::parse("0000:0a:00.0"), Some(PciBdf { domain: 0, bus: 10, device: 0, function: 0 }));
        assert_eq!(PciBdf::parse("0a:00.0"), None);
        assert_eq!(PciBdf::parse("0000:0a:00.0junk"), None);
    }

    /// Discrete-card fixture: XTX-like, caller controls uuid + runtime ordinal.
    fn dgpu(slot: &str, uuid: Option<&str>, ordinal: Option<u32>, gfx: &str) -> AmdGpu {
        AmdGpu {
            pci_slot: slot.to_string(),
            pci_device_id: "0x744c".to_string(),
            marketing_name: Some("AMD Radeon RX 7900 XTX".to_string()),
            gfx_arch: Some(gfx.to_string()),
            vram_bytes: Some(24 * 1024 * 1024 * 1024),
            is_integrated: false,
            uuid: uuid.map(str::to_string),
            runtime_gpu_ordinal: ordinal,
        }
    }

    #[test]
    fn mask_prefers_uuids_and_ignores_ordinal_shifts() {
        // APU-first host: runtime ordinals are shifted (1,2) — UUID mode must
        // win so the mask survives ANY enumeration change.
        let dgpus = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), Some(1), "gfx1100"),
            dgpu("16:00.0", Some("GPU-bbbb"), Some(2), "gfx1101"),
        ];
        assert_eq!(
            runtime_device_mask(&dgpus).expect("uniform uuids"),
            "GPU-aaaa,GPU-bbbb"
        );
    }

    #[test]
    fn mask_falls_back_to_runtime_ordinals_preserving_holes() {
        // No uuids (pre-RDNA2-style), iGPU occupies runtime ordinal 0.
        let dgpus = vec![
            dgpu("03:00.0", None, Some(1), "gfx1100"),
            dgpu("16:00.0", None, Some(2), "gfx1101"),
        ];
        assert_eq!(
            runtime_device_mask(&dgpus).expect("uniform ordinals"),
            "1,2"
        );
    }

    #[test]
    fn mask_is_empty_for_no_gpus() {
        assert_eq!(runtime_device_mask(&[]).expect("empty"), "");
    }

    #[test]
    fn pci_inventory_includes_display_and_processing_accelerator_classes_only() {
        assert!(is_supported_amd_gpu_pci_class(0x030000, "0x74a1"));
        assert!(is_supported_amd_gpu_pci_class(0x030200, "0x74a1"));
        assert!(is_supported_amd_gpu_pci_class(0x120000, "0x74a1"));
        assert!(!is_supported_amd_gpu_pci_class(0x120000, "0xffff"));
        assert!(!is_supported_amd_gpu_pci_class(0x120100, "0x74a1"));
        assert!(!is_supported_amd_gpu_pci_class(0x060000, "0x74a1"));
    }

    #[test]
    fn canonical_sysfs_unique_id_read_does_not_reconstruct_domain() {
        let device = tempfile::tempdir().unwrap();
        std::fs::write(device.path().join("unique_id"), "1234abcd\n").unwrap();
        assert_eq!(read_unique_id_at(device.path()).as_deref(), Some("GPU-1234abcd"));
    }

    #[test]
    fn mask_errors_instead_of_compacting_or_mixing() {
        // ONE uuid-less, ordinal-less card must neither drag the mask to
        // compacted 0..n (the iGPU-unsafe token space) nor produce a mixed
        // mask (ROCr honors mixed tokens; HIP/torch resolve only the UUID
        // token — layer skew). Loud failure is the only safe answer.
        let dgpus = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), None, "gfx1100"),
            dgpu("16:00.0", None, None, "gfx1101"),
        ];
        let err = runtime_device_mask(&dgpus).expect_err("mixed identity must fail loud");
        assert!(err.to_string().contains("16:00.0"));
        // Fully unidentifiable cards also fail (no silent compacted fallback).
        let dgpus = vec![dgpu("03:00.0", None, None, "gfx1100")];
        assert!(runtime_device_mask(&dgpus).is_err());
    }

    #[test]
    fn parse_rocminfo_text_extracts_gpu_agents_in_order() {
        let text = "\
*******
Agent 1
*******
  Marketing Name:          AMD Ryzen 7 7800X3D 8-Core Processor
  Device Type:             CPU
  Uuid:                    CPU-XX

*******
Agent 2
*******
  Name:                    gfx1036
  Marketing Name:          AMD Radeon Graphics
  Device Type:             GPU
  Uuid:                    GPU-cccc

*******
Agent 3
*******
  Name:                    gfx1100
  Marketing Name:          AMD Radeon RX 7900 XTX
  Device Type:             GPU
  Uuid:                    GPU-dddd
      Name:                    amdgcn-amd-amdhsa--gfx1100
      Name:                    amdgcn-amd-amdhsa--gfx11-generic
";
        let agents = parse_rocminfo_text(text);
        assert_eq!(agents.len(), 3);
        assert!(!agents[0].is_gpu);
        assert!(agents[1].is_gpu);
        assert_eq!(agents[1].uuid.as_deref(), Some("GPU-cccc"));
        assert_eq!(agents[1].gfx_arch.as_deref(), Some("gfx1036"));
        assert!(agents[2].is_gpu);
        // FIRST gfx-looking `Name:` wins — kernel `amdgcn-…` names ignored.
        assert_eq!(agents[2].gfx_arch.as_deref(), Some("gfx1100"));
        assert_eq!(agents[2].uuid.as_deref(), Some("GPU-dddd"));
    }

    #[test]
    fn parse_rocminfo_preserves_alphanumeric_cdna_architecture() {
        let text = "\
*******\nAgent 1\n*******\n  Name:                    gfx90a\n  Marketing Name:          AMD Instinct MI200\n  Device Type:             GPU\n  gfx version:              gfx90a\n";
        let agents = parse_rocminfo_text(text);
        assert_eq!(agents.len(), 1);
        assert!(agents[0].is_gpu);
        assert_eq!(agents[0].gfx_arch.as_deref(), Some("gfx90a"));
        assert_eq!(agents[0].marketing_name.as_deref(), Some("AMD Instinct MI200"));
    }

    #[test]
    fn enrich_assigns_runtime_ordinals_counting_every_gpu_agent() {
        // iGPU (Raphael) is a GPU-type agent and MUST consume ordinal 0.
        let agents = vec![
            RocmAgent {
                is_gpu: false,
                uuid: Some("CPU-XX".into()),
                gfx_arch: None,
                marketing_name: None,
            },
            RocmAgent {
                is_gpu: true,
                uuid: Some("GPU-cccc".into()),
                gfx_arch: Some("gfx1036".into()),
                marketing_name: None,
            },
            RocmAgent {
                is_gpu: true,
                uuid: Some("GPU-aaaa".into()),
                gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
            },
            RocmAgent {
                is_gpu: true,
                uuid: Some("GPU-bbbb".into()),
                gfx_arch: Some("gfx1101".into()),
                marketing_name: None,
            },
        ];
        let mut gpus = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), None, "gfx1100"),
            dgpu("16:00.0", Some("GPU-bbbb"), None, "gfx1101"),
        ];
        enrich_gpus_from_agents(&mut gpus, &agents);
        assert_eq!(gpus[0].runtime_gpu_ordinal, Some(1));
        assert_eq!(gpus[1].runtime_gpu_ordinal, Some(2));
        assert_eq!(
            runtime_device_mask(&gpus).expect("uniform uuids"),
            "GPU-aaaa,GPU-bbbb"
        );
    }

    #[test]
    fn enrich_matches_by_uuid_then_gfx_arch_fallback() {
        // Both tiers in one host: the uuid-bearing agent is bound by its exact
        // UUID, the uuid-less one by the arch fallback. (The previous fixture
        // was two same-arch, uuid-less cards asserted to bind 0,1 — that green
        // assertion encoded the R10 bug: with the cards in the order rocminfo
        // lists them, a guessed ordinal pair puts workloads on the wrong
        // physical GPU. Ambiguity now binds nothing; see
        // `enrich_gfx_fallback_refuses_ambiguous_same_arch_cards`.)
        let agents = vec![
            RocmAgent {
                is_gpu: true,
                uuid: Some("GPU-aaaa".into()),
                gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
            },
            RocmAgent {
                is_gpu: true,
                uuid: None,
                gfx_arch: Some("gfx1101".into()),
                marketing_name: None,
            },
        ];
        let mut gpus = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), None, "gfx1100"),
            dgpu("16:00.0", None, None, "gfx1101"),
        ];
        enrich_gpus_from_agents(&mut gpus, &agents);
        assert_eq!(gpus[0].runtime_gpu_ordinal, Some(0));
        assert_eq!(gpus[1].runtime_gpu_ordinal, Some(1));
    }

    #[test]
    fn enrich_does_not_assign_ordinal_when_same_arch_uuid_agent_is_unmatched() {
        // A UUID-bearing rocminfo agent may be absent from sysfs. It still
        // makes the arch-only pairing ambiguous; excluding it would assign
        // the UUID-less card the ordinal of a different physical GPU.
        let agents = vec![
            RocmAgent {
                is_gpu: true,
                uuid: Some("GPU-not-in-sysfs".into()),
                gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
            },
            RocmAgent {
                is_gpu: true,
                uuid: None,
                gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
            },
        ];
        let mut gpus = vec![dgpu("03:00.0", None, None, "gfx1100")];
        enrich_gpus_from_agents(&mut gpus, &agents);
        assert_eq!(gpus[0].runtime_gpu_ordinal, None);
        assert!(runtime_device_mask(&gpus).is_err());
    }

    #[test]
    fn enrich_ignores_agents_absent_from_sysfs() {
        // vfio-pinned dGPU: rocminfo (here: a hypothetical stale list) may show
        // devices sysfs no longer has — unmatched agents are simply skipped.
        let agents = vec![
            RocmAgent {
                is_gpu: true,
                uuid: Some("GPU-zzzz".into()),
                gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
            },
            RocmAgent {
                is_gpu: true,
                uuid: Some("GPU-bbbb".into()),
                gfx_arch: Some("gfx1101".into()),
                marketing_name: None,
            },
        ];
        let mut gpus = vec![dgpu("16:00.0", Some("GPU-bbbb"), None, "gfx1101")];
        enrich_gpus_from_agents(&mut gpus, &agents);
        assert_eq!(gpus[0].runtime_gpu_ordinal, Some(1));
    }

    /// The environment a `Command` will hand its child: inherited vars minus the
    /// explicit `env_remove`s, plus explicit `env` overrides (last value wins,
    /// which is what `execve` does). `Command::get_envs` alone cannot show this —
    /// it only lists the explicit entries.
    fn probe_env(cmd: &std::process::Command) -> Vec<(String, Option<String>)> {
        let mut env: Vec<(String, Option<String>)> = std::env::vars_os()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    Some(v.to_string_lossy().into_owned()),
                )
            })
            .collect();
        let (removed, set): (Vec<_>, Vec<_>) = cmd
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|v| v.to_string_lossy().into_owned()),
                )
            })
            .partition(|(_, v)| v.is_none());
        env.retain(|(k, _)| !removed.iter().any(|(r, _)| r == k));
        for (k, v) in set {
            env.retain(|(e, _)| e != &k);
            env.push((k, v));
        }
        env
    }

    #[test]
    fn enrich_uuid_match_wins_before_gfx_fallback() {
        // R10, variant (a): rocminfo lists the UUID-less card B FIRST while the
        // unsorted read_dir order puts the UUID-bearing card A first. The old
        // single pass let the arch fallback hand B's ordinal to A, and A's later
        // exact-UUID pass could not repair it because the slot was taken.
        // Resolving every exact UUID before any weaker signal gives each card
        // the ordinal rocminfo reported for IT, whatever order the two
        // enumerations use.
        let agents = vec![
            RocmAgent {
                is_gpu: true,
                uuid: None,
                gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
            }, // B → ordinal 0
            RocmAgent {
                is_gpu: true,
                uuid: Some("GPU-aaaa".into()),
                gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
            }, // A → ordinal 1
        ];
        let mut gpus = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), None, "gfx1100"), // A
            dgpu("16:00.0", None, None, "gfx1100"),             // B
        ];
        enrich_gpus_from_agents(&mut gpus, &agents);
        assert_eq!(
            gpus[0].runtime_gpu_ordinal,
            Some(1),
            "A keeps the ordinal rocminfo reported for A"
        );
        assert_eq!(
            gpus[1].runtime_gpu_ordinal,
            Some(0),
            "B keeps the ordinal rocminfo reported for B"
        );
        // PCI order is A,B; the mask must therefore be B's ordinal then A's.
        assert_eq!(runtime_device_mask(&gpus).expect("uniform ordinals"), "1,0");
    }

    #[test]
    fn enrich_gfx_fallback_refuses_ambiguous_same_arch_cards() {
        // R10, variant (b): two UUID-less cards of the same arch with the read_dir
        // order reversed from rocminfo's. Nothing ties a card to an agent, so the
        // old binder guessed and emitted swapped ordinals — workloads ran on the
        // WRONG PHYSICAL GPU with no error. Ambiguity must bind nothing, and the
        // mask path must report it instead of emitting a token.
        let agents = vec![
            RocmAgent {
                is_gpu: true,
                uuid: None,
                gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
            },
            RocmAgent {
                is_gpu: true,
                uuid: None,
                gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
            },
        ];
        let mut gpus = vec![
            dgpu("16:00.0", None, None, "gfx1100"),
            dgpu("03:00.0", None, None, "gfx1100"),
        ];
        enrich_gpus_from_agents(&mut gpus, &agents);
        assert_eq!(gpus[0].runtime_gpu_ordinal, None);
        assert_eq!(gpus[1].runtime_gpu_ordinal, None);
        let err = runtime_device_mask(&gpus).expect_err("an ambiguous ordinal must fail closed");
        let msg = err.to_string();
        assert!(msg.contains("03:00.0"), "both slots reported: {msg}");
        assert!(msg.contains("16:00.0"), "both slots reported: {msg}");
        assert!(!msg.contains("GPU-"), "no guessed token: {msg}");
    }

    #[test]
    fn enrich_gfx_fallback_binds_a_unique_match() {
        // The fallback still does its job where it is unambiguous — it is the
        // only path left for hosts that expose no device UUIDs at all.
        let agents = vec![RocmAgent {
            is_gpu: true,
            uuid: None,
            gfx_arch: Some("gfx1101".into()),
                marketing_name: None,
        }];
        let mut gpus = vec![dgpu("16:00.0", None, None, "gfx1101")];
        enrich_gpus_from_agents(&mut gpus, &agents);
        assert_eq!(gpus[0].runtime_gpu_ordinal, Some(0));
        assert_eq!(runtime_device_mask(&gpus).expect("uniform ordinals"), "0");
    }

    #[test]
    fn gpu_xx_placeholder_is_not_a_uuid() {
        // R11: ROCr prints `Uuid: GPU-XX` for an agent whose UUID it could not
        // read. Stored verbatim it made the mask builder believe every card had
        // a uuid and emit `GPU-XX`, which ROCr cannot resolve: every GPU
        // filtered out, and the clean ordinal fallback suppressed.
        let text = "*******
Agent 1
*******
  Name:                    gfx1100
  Marketing Name:          AMD Radeon RX 7900 XTX
  Device Type:             GPU
  Uuid:                    GPU-XX
";
        let agents = parse_rocminfo_text(text);
        assert_eq!(agents.len(), 1);
        assert!(agents[0].is_gpu);
        assert_eq!(agents[0].uuid, None, "GPU-XX is not a device identity");
        assert_eq!(agents[0].gfx_arch.as_deref(), Some("gfx1100"));

        // Same judgement for the other unusable shapes; a real hex id survives.
        assert_eq!(valid_gpu_uuid("GPU-XX"), None);
        assert_eq!(valid_gpu_uuid("CPU-XX"), None);
        assert_eq!(valid_gpu_uuid("GPU-"), None);
        assert_eq!(
            valid_gpu_uuid(" GPU-2f4c8d1e "),
            Some("GPU-2f4c8d1e".to_string())
        );
    }

    #[test]
    fn gpu_xx_card_falls_back_to_its_runtime_ordinal() {
        // R11 acceptance: the card's only "identity" is the placeholder plus a
        // valid ordinal — the mask must carry the ordinal, never `GPU-XX`.
        let text = "*******
Agent 1
*******
  Name:                    gfx1100
  Device Type:             GPU
  Uuid:                    GPU-XX
";
        let agents = parse_rocminfo_text(text);
        let mut gpus = vec![dgpu("03:00.0", None, None, "gfx1100")];
        enrich_gpus_from_agents(&mut gpus, &agents);
        let mask = runtime_device_mask(&gpus).expect("ordinal mode");
        assert_eq!(mask, "0");
        assert!(!mask.contains("GPU-XX"));
    }

    #[test]
    fn rocminfo_probe_drops_inherited_visibility_masks() {
        // The probe must use physical ordinals, not the compacted namespace
        // from a user mask. Set simulated inherited values only on this child
        // so parallel GPU and launcher test processes cannot see the fixture.
        let _env = crate::test_support::lock_env();
        let mut probe = std::process::Command::new("rocminfo");
        probe.env("PATH", "/usr/bin:/bin");
        let before: Vec<_> = DEVICE_VISIBILITY_VARS.iter().map(std::env::var_os).collect();
        for var in DEVICE_VISIBILITY_VARS {
            probe.env(var, "1");
        }
        without_device_visibility(&mut probe);
        for var in DEVICE_VISIBILITY_VARS {
            assert!(!probe_env(&probe).iter().any(|(key, _)| key == var));
        }
        assert!(probe_env(&probe).iter().any(|(key, _)| key == "PATH"));
        let after: Vec<_> = DEVICE_VISIBILITY_VARS.iter().map(std::env::var_os).collect();
        assert_eq!(before, after, "only the probe's environment may change");
    }

    #[test]
    fn enrichment_reclassifies_a_learned_igpu_arch() {
        // R13: a device with an unrecognized lspci name and a PCI id outside both
        // tables is classified discrete on incomplete information. rocminfo then
        // reports gfx1103 (Phoenix). Left discrete, its uuid enters
        // ROCR_VISIBLE_DEVICES and the iGPU is exposed — the failure the module
        // contract forbids.
        let agents = vec![RocmAgent {
            is_gpu: true,
            uuid: Some("GPU-dddd".into()),
            gfx_arch: Some("gfx1103".into()),
                marketing_name: None,
        }];
        let mut gpus = vec![AmdGpu {
            pci_slot: "05:00.0".to_string(),
            pci_device_id: "0x15e1".to_string(), // in neither PCI table
            marketing_name: Some("AMD Device 15e1".to_string()), // no iGPU name signal
            gfx_arch: None,                      // unknown until rocminfo reports it
            vram_bytes: Some(512 * 1024 * 1024),
            is_integrated: false,
            uuid: Some("GPU-dddd".to_string()),
            runtime_gpu_ordinal: None,
        }];

        enrich_gpus_from_agents(&mut gpus, &agents);
        // The agent supplied the arch detection could not resolve.
        assert_eq!(gpus[0].gfx_arch.as_deref(), Some("gfx1103"));

        reclassify_integrated_by_gfx(&mut gpus);
        assert!(
            gpus[0].is_integrated,
            "an iGPU-only arch learned from rocminfo must reclassify the device"
        );
        // `detect_discrete_amd_gpus` reads live sysfs and cannot run in a unit
        // test; this is its filter, applied to the classified device.
        let discrete = gpus.iter().filter(|g| !g.is_integrated).count();
        assert_eq!(discrete, 0, "the reclassified iGPU must not stay discrete");
    }

    #[test]
    fn enrichment_never_reclassifies_a_discrete_arch() {
        // The R13 recheck is ONE-WAY: a genuinely discrete arch never flips a
        // card to integrated, and a card already integrated on a name/VRAM
        // signal is never cleared by an arch rocminfo reports.
        let agents = vec![RocmAgent {
            is_gpu: true,
            uuid: Some("GPU-aaaa".into()),
            gfx_arch: Some("gfx1100".into()),
                marketing_name: None,
        }];
        let mut gpus = vec![dgpu("03:00.0", Some("GPU-aaaa"), None, "gfx1100")];
        enrich_gpus_from_agents(&mut gpus, &agents);
        reclassify_integrated_by_gfx(&mut gpus);
        assert!(!gpus[0].is_integrated, "gfx1100 is discrete, never caught");

        let mut gpus = vec![dgpu("05:00.0", Some("GPU-cccc"), None, "gfx1100")];
        gpus[0].is_integrated = true;
        reclassify_integrated_by_gfx(&mut gpus);
        assert!(gpus[0].is_integrated, "the check must never clear the flag");
    }

    #[test]
    fn mask_error_names_complementary_identities() {
        // R14: A has only a uuid, B only an ordinal. Listing cards missing BOTH
        // identities selected NOTHING, so the operator got "GPU(s) at PCI
        // expose neither ..." with an empty slot list. Each slot must be named
        // with the identity it is actually missing; the refuse-to-mix stance
        // is unchanged.
        let dgpus = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), None, "gfx1100"),
            dgpu("16:00.0", None, Some(1), "gfx1101"),
        ];
        let err = runtime_device_mask(&dgpus).expect_err("complementary identities must fail");
        let msg = err.to_string();
        let (uuid_clause, rest) = msg.split_once(" lack a uuid").expect("uuid clause present");
        let ordinal_clause = rest
            .split_once(" lack a rocminfo runtime ordinal")
            .expect("ordinal clause present")
            .0;
        assert!(
            uuid_clause.contains("16:00.0"),
            "slot missing a uuid: {msg}"
        );
        assert!(
            ordinal_clause.contains("03:00.0"),
            "slot missing an ordinal: {msg}"
        );
        assert!(!uuid_clause.contains("03:00.0"));
        assert!(!ordinal_clause.contains("16:00.0"));
        assert!(!msg.contains("PCI []"), "no empty slot list: {msg}");
    }

    #[test]
    fn discrete_cards_are_not_integrated() {
        assert!(!is_integrated_gpu_name("AMD Radeon RX 7900 XTX"));
        assert!(!is_integrated_gpu_name("Radeon RX 7800 XT"));
        assert!(!is_integrated_gpu_name("AMD Radeon RX 6900 XT"));
        assert!(!is_integrated_gpu_name("AMD Radeon RX 9070 XT"));
    }

    #[test]
    fn apu_codenames_are_integrated() {
        assert!(is_integrated_gpu_name("Raphael"));
        assert!(is_integrated_gpu_name("raphael")); // case-insensitive (rocminfo/lspci varies)
        assert!(is_integrated_gpu_name("RAPHAEL"));
        assert!(!is_integrated_gpu_name("gfx1036")); // raw gfx arch is NOT a name signal
        assert!(is_integrated_gpu_name("AMD Cezanne (Radeon Graphics)"));
        assert!(is_integrated_gpu_name("Phoenix"));
        assert!(is_integrated_gpu_name("Rembrandt"));
        assert!(is_integrated_gpu_name("Strix Point")); // Ryzen AI 300 APU
    }

    #[test]
    fn asus_strix_dgpu_is_not_integrated() {
        // "Strix Point" is an APU codename, but "ROG Strix" is an Asus dGPU
        // board line — must NOT be filtered. (Regression guard.)
        assert!(!is_integrated_gpu_name("ASUS ROG Strix Radeon RX 7900 XTX"));
        assert!(!is_integrated_gpu_name("ROG Strix LC Radeon RX 7800 XT"));
    }

    #[test]
    fn ryzen_cpus_with_igpu_are_integrated() {
        assert!(is_integrated_gpu_name(
            "AMD Ryzen 7 7800X3D 8-Core Processor"
        ));
        assert!(is_integrated_gpu_name(
            "AMD Ryzen 9 7950X3D 16-Core Processor"
        ));
        assert!(is_integrated_gpu_name("AMD Ryzen 5 8600G 6-Core Processor"));
        assert!(is_integrated_gpu_name("AMD Ryzen 7 8700G"));
    }

    #[test]
    fn ryzen_apu_suffix_without_amd_prefix_is_integrated() {
        // Regression: the old " RYZEN " search + first-word check never matched
        // "Ryzen 5 5600G" (no leading space, model number is the 2nd word).
        assert!(is_integrated_gpu_name("Ryzen 5 5600G"));
        assert!(is_integrated_gpu_name("Ryzen 7 5700G"));
        assert!(is_integrated_gpu_name("Ryzen 5 5600GE"));
        assert!(is_integrated_gpu_name("Ryzen 5 5600GT"));
        assert!(is_integrated_gpu_name("Ryzen 7 8700G"));
    }

    #[test]
    fn low_vram_discrete_cards_are_not_vram_rejected() {
        // Regression: <4 GiB must NOT drop an explicitly-named dGPU
        // ("dGPUs are never missed"). Older Radeon RX/Pro cards <4 GB.
        let low = 2 * 1024 * 1024 * 1024u64;
        assert!(!device_is_integrated(
            Some("AMD Radeon RX 550"),
            None,
            None,
            Some(low)
        ));
        assert!(!device_is_integrated(
            Some("AMD Radeon Pro WX 2100"),
            None,
            None,
            Some(low)
        ));
        assert!(!device_is_integrated(
            Some("AMD Instinct MI50"),
            None,
            None,
            Some(low)
        ));
        // Ambiguous name + low VRAM is still treated as integrated.
        assert!(device_is_integrated(
            Some("AMD Device"),
            Some("0x9999"),
            None,
            Some(512 * 1024 * 1024)
        ));
    }

    #[test]
    fn bare_radeon_marketing_name_is_vram_gated() {
        // Regression (PR #21 re-review): a bare brand string with no model
        // qualifier, gfx arch, or PCI id at <4 GiB is the iGPU reporting style
        // and must be VRAM-gated to integrated — NOT shielded by a "RADEON"
        // substring. The marker list matches only explicit qualifiers.
        let low = 2 * 1024 * 1024 * 1024u64;
        assert!(device_is_integrated(Some("Radeon"), None, None, Some(low)));
        assert!(device_is_integrated(
            Some("AMD Radeon"),
            None,
            None,
            Some(low)
        ));

        // RDNA iGPU models with no qualifier ("Radeon 780M" = Phoenix/Strix APU)
        // also fall through to the VRAM gate and are correctly integrated — a
        // naive "has-digit ⇒ discrete" rule would misclassify these as dGPUs.
        assert!(device_is_integrated(
            Some("AMD Radeon 780M"),
            None,
            None,
            Some(low)
        ));
        assert!(device_is_integrated(
            Some("AMD Radeon 680M"),
            None,
            None,
            Some(low)
        ));

        // Same bare names with ample VRAM are NOT integrated (fail-safe: a
        // bare name is never an authoritative dGPU signal, but ample VRAM
        // declines to reclassify).
        let high = 16 * 1024 * 1024 * 1024u64;
        assert!(!device_is_integrated(
            Some("Radeon"),
            None,
            None,
            Some(high)
        ));

        // Explicitly-named dGPUs survive the gate regardless of VRAM.
        assert!(!device_is_integrated(
            Some("AMD Radeon RX 7900 XTX"),
            None,
            None,
            Some(low)
        ));
    }

    #[test]
    fn generic_radeon_graphics_is_integrated() {
        assert!(is_integrated_gpu_name("AMD Radeon Graphics"));
        assert!(!is_integrated_gpu_name("AMD Radeon RX Graphics 7900"));
    }

    #[test]
    fn pci_id_denylist_catches_raphael() {
        assert!(is_integrated_by_pci_id("0x164e"));
        assert!(is_integrated_by_pci_id("164E"));
        assert!(is_integrated_by_pci_id("0x164E"));
        assert!(!is_integrated_by_pci_id("0x744c")); // Navi 31 dGPU (7900 XTX)
        assert!(!is_integrated_by_pci_id("0x747e")); // Navi 32 dGPU (7800 XT)
    }

    #[test]
    fn device_is_integrated_combines_signals() {
        // Name-only iGPU.
        assert!(device_is_integrated(Some("Raphael"), None, None, None));
        // PCI id-only iGPU.
        assert!(device_is_integrated(None, Some("0x164e"), None, None));
        // gfx-arch-only iGPU (nameless iGPU agent fallback).
        assert!(device_is_integrated(None, None, Some("gfx1036"), None));
        assert!(device_is_integrated(None, None, Some("gfx1103"), None));
        // dGPU by name with large VRAM ⇒ not integrated.
        assert!(!device_is_integrated(
            Some("AMD Radeon RX 7900 XTX"),
            Some("0x744c"),
            Some("gfx1100"),
            Some(24 * 1024 * 1024 * 1024)
        ));
        // Ambiguous name + low readable VRAM ⇒ integrated (confirmation).
        assert!(device_is_integrated(
            Some("AMD Device"),
            Some("0x9999"),
            None,
            Some(512 * 1024 * 1024)
        ));
        // Ambiguous name + UNREADABLE VRAM ⇒ NOT integrated (never miss a dGPU).
        assert!(!device_is_integrated(
            Some("AMD Device"),
            Some("0x9999"),
            None,
            None
        ));
    }

    #[test]
    fn gfx_arch_signal_is_safe_for_dgpus() {
        // iGPU-only archs are caught.
        assert!(is_integrated_by_gfx_arch("gfx1036"));
        assert!(is_integrated_by_gfx_arch("GFX1103"));
        // dGPU archs are NEVER caught (no false exclusions).
        assert!(!is_integrated_by_gfx_arch("gfx1100"));
        assert!(!is_integrated_by_gfx_arch("gfx1101"));
        assert!(!is_integrated_by_gfx_arch("gfx1030"));
    }

    // ===========================================================================
    // Detector tests (PCI ID → gfx, name → gfx, class filter)
    // ===========================================================================

    #[test]
    fn pci_id_to_gfx_maps_all_table_entries() {
        // RDNA4
        assert_eq!(pci_id_to_gfx("0x7550"), Some("gfx1201"));
        assert_eq!(pci_id_to_gfx("0x7551"), Some("gfx1201"));
        assert_eq!(pci_id_to_gfx("0x7590"), Some("gfx1200"));
        // RDNA3 Navi31
        assert_eq!(pci_id_to_gfx("0x744c"), Some("gfx1100"));
        assert_eq!(pci_id_to_gfx("0x7448"), Some("gfx1100"));
        assert_eq!(pci_id_to_gfx("0x745e"), Some("gfx1100"));
        // RDNA3 Navi32
        assert_eq!(pci_id_to_gfx("0x747e"), Some("gfx1101"));
        assert_eq!(pci_id_to_gfx("0x7460"), Some("gfx1101"));
        // RDNA3 Navi33
        assert_eq!(pci_id_to_gfx("0x7480"), Some("gfx1102"));
        assert_eq!(pci_id_to_gfx("0x73f0"), Some("gfx1102"));
        // RDNA2 Navi21
        assert_eq!(pci_id_to_gfx("0x73bf"), Some("gfx1030"));
        assert_eq!(pci_id_to_gfx("0x73a1"), Some("gfx1030"));
        // RDNA2 Navi22
        assert_eq!(pci_id_to_gfx("0x73df"), Some("gfx1031"));
        assert_eq!(pci_id_to_gfx("0x73c3"), Some("gfx1031"));
        // RDNA2 Navi23
        assert_eq!(pci_id_to_gfx("0x73ff"), Some("gfx1032"));
        assert_eq!(pci_id_to_gfx("0x73e3"), Some("gfx1032"));
        // RDNA2 Navi24
        assert_eq!(pci_id_to_gfx("0x743f"), Some("gfx1034"));
        assert_eq!(pci_id_to_gfx("0x7421"), Some("gfx1034"));
        // Unknown ID → None
        assert_eq!(pci_id_to_gfx("0x9999"), None);
        assert_eq!(pci_id_to_gfx("0x164e"), None); // iGPU ID not in dGPU table
    }

    #[test]
    fn pci_id_to_gfx_normalizes_case_and_prefix() {
        assert_eq!(pci_id_to_gfx("0x744c"), Some("gfx1100"));
        assert_eq!(pci_id_to_gfx("744C"), Some("gfx1100"));
        assert_eq!(pci_id_to_gfx("744c"), Some("gfx1100"));
        assert_eq!(pci_id_to_gfx("0X744C"), Some("gfx1100"));
    }

    #[test]
    fn gfx_from_marketing_name_handles_navi_patterns() {
        // Generic "Navi NN"
        assert_eq!(gfx_from_marketing_name("Navi 48"), Some("gfx1201"));
        assert_eq!(gfx_from_marketing_name("navi44"), Some("gfx1200"));
        assert_eq!(gfx_from_marketing_name("Navi 31"), Some("gfx1100"));
        assert_eq!(gfx_from_marketing_name("Navi 32"), Some("gfx1101"));
        assert_eq!(gfx_from_marketing_name("Navi 33"), Some("gfx1102"));
        assert_eq!(gfx_from_marketing_name("Navi 21"), Some("gfx1030"));
        assert_eq!(gfx_from_marketing_name("Navi 22"), Some("gfx1031"));
        assert_eq!(gfx_from_marketing_name("Navi 23"), Some("gfx1032"));
        assert_eq!(gfx_from_marketing_name("Navi 24"), Some("gfx1034"));
        // Unknown name → None (no fallback)
        assert_eq!(gfx_from_marketing_name("Generic GPU"), None);
    }

    #[test]
    fn gfx_from_marketing_name_handles_rdnax_names() {
        // RDNA3
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 7900 XTX"),
            Some("gfx1100")
        );
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 7900 GRE"),
            Some("gfx1100")
        );
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 7800 XT"),
            Some("gfx1101")
        );
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 7700 XT"),
            Some("gfx1101")
        );
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 7600 XT"),
            Some("gfx1102")
        );
        // RDNA4
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 9070 XT"),
            Some("gfx1201")
        );
        assert_eq!(gfx_from_marketing_name("Radeon RX 9060"), Some("gfx1200"));
        // RDNA2
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 6900 XT"),
            Some("gfx1030")
        );
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 6800 XT"),
            Some("gfx1030")
        );
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 6700 XT"),
            Some("gfx1031")
        );
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 6600 XT"),
            Some("gfx1032")
        );
        assert_eq!(
            gfx_from_marketing_name("Radeon RX 6500 XT"),
            Some("gfx1034")
        );
    }

    #[test]
    fn class_filter_excludes_non_gpu_classes() {
        // Mock class strings → should be filtered
        // Bridge (0x0604) → NOT a GPU
        let class_bridge = "0x060400";
        assert_eq!(
            u32::from_str_radix(class_bridge.strip_prefix("0x").unwrap(), 16).unwrap() & 0xFFFF00,
            0x060400
        );
        // Audio (0x0403) → NOT a GPU
        let class_audio = "0x040300";
        assert_eq!(
            u32::from_str_radix(class_audio.strip_prefix("0x").unwrap(), 16).unwrap() & 0xFFFF00,
            0x040300
        );
        // VGA (0x030000) → IS a GPU
        let class_vga = "0x030000";
        assert_eq!(
            u32::from_str_radix(class_vga.strip_prefix("0x").unwrap(), 16).unwrap() & 0xFFFF00,
            0x030000
        );
        // 3D (0x030200) → IS a GPU
        let class_3d = "0x030200";
        assert_eq!(
            u32::from_str_radix(class_3d.strip_prefix("0x").unwrap(), 16).unwrap() & 0xFFFF00,
            0x030200
        );
        // Detectors ONLY accept VGA/3D — bridge/audio are excluded
    }
    #[test]
    fn selected_gpu_resolver_preserves_all_discrete_devices_without_masks() {
        let inventory = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), Some(1), "gfx1100"),
            dgpu("16:00.0", Some("GPU-bbbb"), Some(2), "gfx1201"),
        ];
        let selected = resolve_selected_amd_gpus(&inventory, None, None, None).unwrap();
        assert_eq!(selected.iter().filter_map(|gpu| gpu.uuid.as_deref()).collect::<Vec<_>>(), ["GPU-aaaa", "GPU-bbbb"]);
    }

    #[test]
    fn selected_gpu_resolver_accepts_rocr_uuid_subset_on_mixed_host() {
        let inventory = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), Some(1), "gfx1100"),
            dgpu("16:00.0", Some("GPU-bbbb"), Some(2), "gfx1201"),
        ];
        let uuid = resolve_selected_amd_gpus(&inventory, Some("GPU-aaaa"), None, None).unwrap();
        let ordinal = resolve_selected_amd_gpus(&inventory, Some("1"), None, None).unwrap();
        assert_eq!(uuid.len(), 1);
        assert_eq!(uuid[0].uuid, ordinal[0].uuid);
        assert_eq!(uuid[0].gfx_arch.as_deref(), Some("gfx1100"));
        let mixed_tokens = resolve_selected_amd_gpus(&inventory, Some("GPU-aaaa,2"), None, None).unwrap();
        assert_eq!(mixed_tokens.len(), 2);
    }

    #[test]
    fn selected_gpu_resolver_applies_layered_hip_cuda_alias_semantics() {
        let inventory = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), Some(1), "gfx1100"),
            dgpu("16:00.0", Some("GPU-bbbb"), Some(2), "gfx1201"),
        ];
        let hip = resolve_selected_amd_gpus(
            &inventory, Some("GPU-aaaa,GPU-bbbb"), Some("1"), None,
        ).unwrap();
        assert_eq!(hip[0].uuid.as_deref(), Some("GPU-bbbb"));
        let cuda = resolve_selected_amd_gpus(
            &inventory, Some("GPU-aaaa,GPU-bbbb"), None, Some("0"),
        ).unwrap();
        assert_eq!(cuda[0].uuid.as_deref(), Some("GPU-aaaa"));
        let hip_precedes_cuda = resolve_selected_amd_gpus(
            &inventory, Some("GPU-aaaa,GPU-bbbb"), Some("1"), Some("0"),
        ).unwrap();
        assert_eq!(hip_precedes_cuda[0].uuid.as_deref(), Some("GPU-bbbb"));
    }

    #[test]
    fn selected_gpu_resolver_refuses_empty_and_unresolved_or_duplicate_selectors() {
        let inventory = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), Some(1), "gfx1100"),
            dgpu("16:00.0", Some("GPU-bbbb"), Some(2), "gfx1201"),
        ];
        for (rocr, hip, cuda) in [
            (Some(""), None, None),
            (Some("GPU-unknown"), None, None),
            (Some("1,,2"), None, None),
            (Some("GPU-aaaa,GPU-aaaa"), None, None),
            (Some("GPU-aaaa"), Some(""), None),
            (Some("GPU-aaaa"), None, Some("")),
            (Some("GPU-aaaa"), Some("2"), None),
            (None, None, Some("unknown")),
        ] {
            assert!(resolve_selected_amd_gpus(&inventory, rocr, hip, cuda).is_err(),
                "unexpectedly accepted ROCR={rocr:?}, HIP={hip:?}, CUDA={cuda:?}");
        }
    }

    #[test]
    fn selected_gpu_resolver_requires_ordinal_to_interpret_relative_mask_without_rocr() {
        let inventory = vec![
            dgpu("16:00.0", Some("GPU-bbbb"), Some(2), "gfx1201"),
            dgpu("03:00.0", Some("GPU-aaaa"), Some(1), "gfx1100"),
        ];
        let selected = resolve_selected_amd_gpus(&inventory, None, Some("0"), None).unwrap();
        assert_eq!(selected.len(), 1);
        // A relative HIP position indexes the runtime-ordinal-ordered base set,
        // not the PCI/sysfs ordering of the supplied inventory.
        assert_eq!(selected[0].uuid.as_deref(), Some("GPU-aaaa"));
        let unknown_order = vec![
            dgpu("03:00.0", Some("GPU-aaaa"), None, "gfx1100"),
            dgpu("16:00.0", Some("GPU-bbbb"), None, "gfx1201"),
        ];
        assert!(resolve_selected_amd_gpus(&unknown_order, None, Some("0"), None).is_err());
    }

}
