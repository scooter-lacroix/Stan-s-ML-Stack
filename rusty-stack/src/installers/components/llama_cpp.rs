//! llama.cpp-turboquant-hip installer — native Rust CMake source build.
//!
//! Clones the private fork `scooter-lacroix/llama.cpp-turboquant-hip`,
//! builds with HIP/ROCm CMake flags per channel policy, and installs
//! binaries to `~/.mlstack/components/llama-cpp/bin/`.
//!
//! # Detection Contract
//!
//! Detection and verification both operate on the same binary contract:
//! `llama-cli --help` must succeed (exit code 0). This ensures:
//! - Partial clone artifacts do not count as installed
//! - Broken executables do not count as installed
//! - Detection and verification use the same executable
//!
//! # ROCm Channel Policy
//!
//! | Channel | GPU Targets | WMMA FA | Notes |
//! |---------|-------------|---------|-------|
//! | Legacy  | gfx1030     | No      | RDNA2 only |
//! | Stable  | gfx1030;gfx1100;gfx1101 | Yes | RDNA2+RDNA3 |
//! | Latest  | gfx1030;gfx1100;gfx1101;gfx1200 | Yes | RDNA2+RDNA3+RDNA4 |
//!
//! # Validation Assertions
//!
//! - **VAL-INTEGRATION-002**: Native installer route accepts llama-cpp
//! - **VAL-INTEGRATION-003**: Installed detection succeeds with functional command
//! - **VAL-INTEGRATION-004**: Installed detection fails when command is absent
//! - **VAL-INTEGRATION-005**: Broken executable does not count as installed
//! - **VAL-INTEGRATION-006**: Partial filesystem artifacts do not count as success
//! - **VAL-CROSS-001**: Channel selection determines llama.cpp build flags
//! - **VAL-CROSS-003**: Install path and detection strategy are consistent
//! - **VAL-CROSS-012**: Detection and verification operate on the same binary contract

use crate::installers::common::{
    log_warn, submit_build_report, BuildReport, BuildReportStatus, SealedToken,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tempfile::NamedTempFile;

// ===========================================================================
// Constants
// ===========================================================================

/// Default repo URL (HTTPS). Can be overridden via `LLAMA_CPP_REPO_URL` env var.
const DEFAULT_REPO_URL: &str = "https://github.com/scooter-lacroix/llama.cpp-turboquant-hip";

/// Default branch to clone.
const DEFAULT_BRANCH: &str = "main";
const PUBLIC_RELEASE_DOWNLOADS: &str =
    "https://github.com/scooter-lacroix/Stan-s-ML-Stack/releases/download";

/// Reviewed Bonsai fork revision with the CPU build fix used for the binary release.
/// Explicit repository and branch overrides remain untouched.
const DEFAULT_SOURCE_REVISION: &str = "8317454b64456fd372b21f6218f435376578b49c";
const PUBLIC_RELEASE_SHA256: &str =
    "2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7";
/// Exact code-object targets verified in the archive whose digest is pinned above.
#[cfg(any(unix, test))]
const PUBLIC_RELEASE_GPU_TARGETS: [&str; 2] = ["gfx1100", "gfx1101"];

/// Build directory for CMake source builds.
const DEFAULT_BUILD_DIR: &str = "/tmp/llama-cpp-rocm-build";

/// Install prefix for llama.cpp binaries.
const DEFAULT_INSTALL_PREFIX: &str = ".mlstack/components/llama-cpp";
const ACTIVE_GENERATION: &str = "active";
const VERIFIED_VISIBILITY_FILENAME: &str = ".mlstack-verified-rocr-visible-devices";
#[cfg(unix)]
const GENERATIONS_DIR: &str = "generations";

/// The primary detection binary.
pub const DETECTION_BINARY: &str = "llama-cli";

/// The detection subcommand that must succeed for installed status.
pub const DETECTION_SUBCOMMAND: &str = "--help";

/// The server launcher shim installed at `~/.mlstack/bin/llama-serve`
/// (`~/.mlstack/bin` is on PATH via the stack env, same as `vllm-serve`/`ft`).
pub const LAUNCHER_NAME: &str = "llama-serve";

/// Installed tool binaries exposed on PATH via symlinks in `~/.mlstack/bin`.
/// Only linked when present — a minimal install (server-only archive) simply
/// gets fewer symlinks.
pub const PATH_BINARIES: &[&str] = &["llama-server", "llama-cli", "llama-bench"];

// ===========================================================================
// Types
// ===========================================================================

/// GPU architecture specification for HIP builds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HipArchs {
    /// gfx1030 family (RDNA2).
    Gfx1030,
    /// gfx1100 family (gfx1100-gfx1101, RDNA3).
    Gfx1100,
    /// Exact gfx1200 source-build target (RDNA4).
    Gfx1200,
    /// The selected target is not in the installer’s explicit source-build
    /// matrix. Never substitute a different GPU architecture.
    Default,
}

impl HipArchs {
    /// Detect HIP architecture from a GPU arch string.
    pub fn from_gpu_arch(gpu_arch: &str) -> Self {
        if gpu_arch == "gfx1030" {
            HipArchs::Gfx1030
        } else if gpu_arch == "gfx1100" || gpu_arch == "gfx1101" {
            HipArchs::Gfx1100
        } else if gpu_arch == "gfx1200" {
            HipArchs::Gfx1200
        } else {
            HipArchs::Default
        }
    }

    /// Get the GPU_TARGETS string for a given ROCm channel.
    ///
    /// Channel policy:
    /// - Legacy: only gfx1030 (RDNA2)
    /// - Stable: gfx1030 + gfx1100/1101 (RDNA2+RDNA3)
    /// - Latest: gfx1030 + gfx1100/1101 + gfx1200 (RDNA2+RDNA3+RDNA4)
    ///
    /// Unsupported/indeterminate hardware has no source-build target. Callers
    /// must refuse the source build rather than silently compiling for gfx1030.
    pub fn gpu_targets_for_channel(&self, channel: &str) -> String {
        // Multi-arch union is PRESERVED — the fork's vendors/hip.h arch gate
        // (RDNA3+ only for rocwmma/WMMA, RDNA2 cleanly excluded per pass) makes
        // the full union compile for RDNA2+3+4. Do NOT narrow this to a single
        // arch family: the whole point of the gate is that gfx1030 builds too.
        match (self, channel) {
            (HipArchs::Default, _) => String::new(),
            // Legacy channel: RDNA2 only regardless of detected GPU
            (_, "legacy") => "gfx1030".to_string(),
            // Stable channel: RDNA2 + RDNA3
            (HipArchs::Gfx1030, "stable") => "gfx1030".to_string(),
            (HipArchs::Gfx1100, "stable") => "gfx1030;gfx1100;gfx1101".to_string(),
            (HipArchs::Gfx1200, "stable") => "gfx1030;gfx1100;gfx1101".to_string(),
            // Latest channel: RDNA2 + RDNA3 + RDNA4
            (HipArchs::Gfx1030, _) => "gfx1030".to_string(),
            (HipArchs::Gfx1100, _) => "gfx1030;gfx1100;gfx1101".to_string(),
            (HipArchs::Gfx1200, _) => "gfx1030;gfx1100;gfx1101;gfx1200".to_string(),
        }
    }
}

/// ROCm channel for CMake flag selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RocmChannel {
    Legacy,
    Stable,
    Latest,
}

impl RocmChannel {
    /// Parse from a channel string (case-insensitive).
    pub fn parse_channel(channel: &str) -> Self {
        match channel.to_lowercase().as_str() {
            "legacy" => RocmChannel::Legacy,
            "stable" => RocmChannel::Stable,
            _ => RocmChannel::Latest,
        }
    }

    /// Whether WMMA flash attention should be enabled for this channel.
    pub fn enable_wmma_fa(&self) -> bool {
        matches!(self, RocmChannel::Stable | RocmChannel::Latest)
    }

    /// The channel label string.
    pub fn label(&self) -> &'static str {
        match self {
            RocmChannel::Legacy => "legacy",
            RocmChannel::Stable => "stable",
            RocmChannel::Latest => "latest",
        }
    }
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

/// Configuration for the llama.cpp installer.
#[derive(Debug, Clone)]
pub struct LlamaCppConfig {
    /// GPU architecture string (e.g., "gfx1100").
    pub gpu_arch: String,
    /// ROCm channel (legacy/stable/latest).
    pub channel: String,
    /// Repo URL override (defaults to DEFAULT_REPO_URL).
    pub repo_url: Option<String>,
    /// Branch to clone (defaults to DEFAULT_BRANCH).
    pub branch: String,
    /// Build directory override.
    pub build_dir: Option<String>,
    /// Install prefix override (relative to $HOME).
    pub install_prefix: Option<String>,
    /// Whether to run in dry-run mode.
    pub dry_run: bool,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct ReleaseAsset {
    pub url: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ReleaseManifest {
    pub version: String,
    pub archs: ReleaseArchs,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ReleaseArchs {
    pub gfx1030: ReleaseAsset,
    pub gfx1100: ReleaseAsset,
    pub gfx1200: ReleaseAsset,
}

fn transient_public_download_failure(exit_code: Option<i32>, http_status: &str) -> bool {
    match exit_code {
        // DNS, connect, partial transfer, timeout, and transport interruptions.
        Some(5 | 6 | 7 | 18 | 28 | 52 | 55 | 56 | 92) => true,
        Some(22) => matches!(http_status, "408" | "429" | "500" | "502" | "503" | "504"),
        _ => false,
    }
}

/// Use system trust and proxy settings without reading curlrc or sending installer credentials.
fn fetch_public_release_file(
    url: &str,
    destination: &Path,
    timeout_secs: u16,
    max_bytes: Option<usize>,
) -> Result<(), String> {
    use std::time::Duration;

    const ATTEMPTS: usize = 3;
    const RETRY_DELAY: Duration = Duration::from_millis(500);
    let deadline = Instant::now() + Duration::from_secs(timeout_secs.into());
    let mut error = String::from("Public llama.cpp release download timed out");
    for attempt in 0..ATTEMPTS {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining < Duration::from_millis(1) {
            break;
        }

        let mut curl = std::process::Command::new("curl");
        curl.args([
            "-q",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "5",
            "--speed-limit",
            "1",
            "--speed-time",
            "5",
            "--write-out",
            "%{http_code}",
            "--max-time",
        ])
        .arg(format!("{:.3}", remaining.as_secs_f64()));
        if let Some(max_bytes) = max_bytes {
            curl.arg("--max-filesize").arg(max_bytes.to_string());
        }
        let output = curl
            .arg("--output")
            .arg(destination)
            .arg(url)
            .output()
            .map_err(|err| format!("start public llama.cpp release download: {err}"))?;
        if output.status.success() {
            return Ok(());
        }
        error = format!(
            "Public llama.cpp release download failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        let status = String::from_utf8_lossy(&output.stdout);
        if attempt + 1 == ATTEMPTS
            || !transient_public_download_failure(output.status.code(), status.trim())
            || deadline.saturating_duration_since(Instant::now()) <= RETRY_DELAY
        {
            break;
        }
        std::thread::sleep(RETRY_DELAY);
    }
    Err(error)
}

#[cfg(any(unix, test))]
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PublicLlamaManifest {
    source_revision: String,
    #[serde(rename = "gpu_targets")]
    gpu_targets: Vec<String>,
    sha256: String,
}

fn uses_default_llama_source(config: &LlamaCppConfig) -> bool {
    config.repo_url() == DEFAULT_REPO_URL && config.branch == DEFAULT_BRANCH
}

#[cfg(any(unix, test))]
fn verified_public_asset(manifest: PublicLlamaManifest, revision: &str) -> Option<String> {
    (manifest.source_revision == revision
        && manifest.sha256.eq_ignore_ascii_case(PUBLIC_RELEASE_SHA256)
        && manifest.gpu_targets.len() == PUBLIC_RELEASE_GPU_TARGETS.len()
        && PUBLIC_RELEASE_GPU_TARGETS.iter().all(|target| {
            manifest
                .gpu_targets
                .iter()
                .any(|manifest_target| manifest_target == target)
        }))
    .then_some(manifest.sha256)
}

/// The anonymously published archive contains code objects only for these GPUs.
/// Its SHA-256 is tied to that exact set above; other models must use a matching
/// source build or receive the normal exact-target refusal before publication.
#[cfg(any(unix, test))]
fn supports_pinned_public_gpu(gpu_arch: &str) -> bool {
    PUBLIC_RELEASE_GPU_TARGETS.contains(&gpu_arch)
}

/// Explain why the pinned anonymous archive cannot cover the selected GPU and
/// the full discrete-device inventory.
#[cfg(any(unix, test))]
fn pinned_public_gpu_inventory_issue(
    selected_arch: &str,
    gpu_arches: &[Option<&str>],
) -> Option<String> {
    if !supports_pinned_public_gpu(selected_arch) {
        return Some(format!(
            "configured GPU_ARCH {selected_arch} is outside gfx1100/gfx1101"
        ));
    }
    if gpu_arches.is_empty() {
        return Some("no discrete AMD GPUs were detected".into());
    }
    for arch in gpu_arches {
        let Some(arch) = arch.map(str::trim).filter(|arch| !arch.is_empty()) else {
            return Some("a detected dGPU has no resolved gfx architecture".into());
        };
        if !supports_pinned_public_gpu(arch) {
            return Some(format!("detected dGPU {arch} is outside gfx1100/gfx1101"));
        }
    }
    None
}

/// The launcher can expose every detected dGPU. Admit the anonymous fixed
/// archive only when its code-object targets cover the selected GPU and all
/// cards in the detected inventory.
#[cfg(any(unix, test))]
fn supports_pinned_public_gpus(selected_arch: &str, gpu_arches: &[Option<&str>]) -> bool {
    pinned_public_gpu_inventory_issue(selected_arch, gpu_arches).is_none()
}

/// Recognize the immutable public archive even when a caller supplies its
/// asset through the older, caller-provided release-manifest API. The digest
/// identifies the bytes independently of URL aliases or redirects; the exact
/// canonical URL also catches metadata that advertises the pinned endpoint
/// with an incorrect digest before the installer starts an avoidable download.
fn is_pinned_public_archive_plan(plan: &PrebuiltInstallPlan) -> bool {
    plan.sha256.eq_ignore_ascii_case(PUBLIC_RELEASE_SHA256)
        || plan.url == pinned_public_archive_url()
}

fn pinned_public_archive_url() -> String {
    format!(
        "{PUBLIC_RELEASE_DOWNLOADS}/llama-hip-{DEFAULT_SOURCE_REVISION}/llama-hip-linux-x86_64.tar.gz"
    )
}

fn pinned_public_archive_plan_issue(
    plan: &PrebuiltInstallPlan,
    selected_arch: &str,
    gpu_arches: &[Option<&str>],
) -> Option<String> {
    if !is_pinned_public_archive_plan(plan) {
        return None;
    }
    if plan.url == pinned_public_archive_url()
        && !plan.sha256.eq_ignore_ascii_case(PUBLIC_RELEASE_SHA256)
    {
        return Some(
            "the pinned public archive URL was paired with an unexpected SHA-256 digest".into(),
        );
    }
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Some("pinned public archive is Linux x86-64 only".into());
    }
    #[cfg(any(unix, test))]
    {
        pinned_public_gpu_inventory_issue(selected_arch, gpu_arches)
    }
    #[cfg(not(any(unix, test)))]
    {
        let _ = (selected_arch, gpu_arches);
        Some("the pinned public archive is unsupported on this platform".into())
    }
}

#[cfg(unix)]
fn detected_discrete_gpu_arches() -> Vec<Option<String>> {
    crate::gpu::detect_discrete_amd_gpus()
        .iter()
        .map(|gpu| gpu.gfx_arch.clone())
        .collect()
}

#[cfg(not(unix))]
fn detected_discrete_gpu_arches() -> Vec<Option<String>> {
    Vec::new()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrebuiltInstallPlan {
    pub manifest_version: String,
    pub arch: String,
    pub url: String,
    pub sha256: String,
    pub install_prefix: String,
    pub binary_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceInstallPlan {
    pub reason: String,
    pub build_commands: Vec<ShellCommand>,
    pub install_prefix: String,
    pub binary_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallStrategy {
    Prebuilt(PrebuiltInstallPlan),
    Source(SourceInstallPlan),
}

impl Default for LlamaCppConfig {
    fn default() -> Self {
        Self {
            gpu_arch: "gfx1100".to_string(),
            channel: "latest".to_string(),
            repo_url: None,
            branch: DEFAULT_BRANCH.to_string(),
            build_dir: None,
            install_prefix: None,
            dry_run: false,
        }
    }
}

impl LlamaCppConfig {
    /// Get the effective repo URL.
    pub fn repo_url(&self) -> &str {
        self.repo_url.as_deref().unwrap_or(DEFAULT_REPO_URL)
    }

    /// Get the effective build directory.
    pub fn build_dir(&self) -> &str {
        self.build_dir.as_deref().unwrap_or(DEFAULT_BUILD_DIR)
    }

    /// Get the effective install prefix (absolute as-is, otherwise relative to $HOME).
    pub fn install_prefix(&self) -> &str {
        self.install_prefix
            .as_deref()
            .unwrap_or(DEFAULT_INSTALL_PREFIX)
    }

    /// Get the full install bin directory path.
    pub fn install_bin_dir(&self, home: &str) -> PathBuf {
        self.install_prefix_path(home).join("bin")
    }

    pub fn install_prefix_path(&self, home: &str) -> PathBuf {
        let prefix = Path::new(self.install_prefix());
        if prefix.is_absolute() {
            prefix.to_path_buf()
        } else {
            PathBuf::from(home).join(prefix)
        }
    }

    /// Get the path to the detection binary.
    pub fn detection_binary_path(&self, home: &str) -> PathBuf {
        self.install_bin_dir(home).join(DETECTION_BINARY)
    }
}

/// The llama.cpp installer.
#[derive(Debug, Clone)]
pub struct LlamaCppInstaller {
    config: LlamaCppConfig,
    selected_gpu_arches: Option<Vec<Option<String>>>,
    verified_rocr_visible_devices: Option<String>,
}

impl Default for LlamaCppInstaller {
    fn default() -> Self {
        Self::new(LlamaCppConfig::default())
    }
}

impl LlamaCppInstaller {
    /// Create a new installer with the given config.
    pub fn new(config: LlamaCppConfig) -> Self {
        Self {
            config,
            selected_gpu_arches: None,
            verified_rocr_visible_devices: None,
        }
    }

    /// Attach a physical selection resolved by the native installer. Kept
    /// crate-private so library callers cannot forge verified hardware.
    pub(crate) fn with_verified_gpu_selection(
        mut self,
        selected_gpu_arches: Vec<Option<String>>,
        verified_rocr_visible_devices: Option<String>,
    ) -> Self {
        self.selected_gpu_arches = Some(selected_gpu_arches);
        self.verified_rocr_visible_devices = verified_rocr_visible_devices;
        self
    }

    /// Create with default config.
    pub fn with_defaults() -> Self {
        Self::new(LlamaCppConfig::default())
    }

    /// The directory the source is cloned + built into (also a verification
    /// model search root while it still exists).
    pub fn build_dir_path(&self) -> &str {
        self.config.build_dir()
    }

    /// Fail closed rather than replacing binaries underneath an already
    /// published launcher. Until installs use an isolated generation and an
    /// atomic active-generation switch, an in-place upgrade could leave the
    /// user's previously working launcher pointing at a partial build.
    pub fn ensure_install_prefix_is_safe_to_write(&self, home: &str) -> Result<(), String> {
        self.ensure_bin_dir_is_safe_to_write(&self.config.install_bin_dir(home))
    }

    #[cfg(unix)]
    fn write_verified_visibility_contract(&self, generation: &Path) -> Result<(), String> {
        let Some(mask) = &self.verified_rocr_visible_devices else {
            return Ok(());
        };
        validate_verified_rocr_mask(mask)?;
        let path = generation.join(VERIFIED_VISIBILITY_FILENAME);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|err| {
                format!(
                    "refusing restricted llama.cpp generation because installer-owned visibility file {} already exists or cannot be created: {err}",
                    path.display()
                )
            })?;
        file.write_all(mask.as_bytes())
            .and_then(|_| file.write_all(b"\n"))
            .and_then(|_| file.sync_all())
            .map_err(|err| format!("write verified llama.cpp visibility data {}: {err}", path.display()))
            .and_then(|_| {
                std::fs::File::open(generation)
                    .and_then(|directory| directory.sync_all())
                    .map_err(|err| format!("sync verified llama.cpp generation {}: {err}", generation.display()))
            })
    }

    fn ensure_bin_dir_is_safe_to_write(&self, bin_dir: &Path) -> Result<(), String> {
        let active = bin_dir.with_file_name(ACTIVE_GENERATION);
        match fs::symlink_metadata(&active) {
            Ok(_) => {
                return Err(format!(
                    "refusing a flat llama.cpp install with active marker {}",
                    active.display()
                ))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("inspect {}: {err}", active.display())),
        }
        for name in PATH_BINARIES {
            let path = bin_dir.join(name);
            match fs::symlink_metadata(&path) {
                Ok(_) => {
                    return Err(format!(
                        "refusing in-place llama.cpp upgrade: existing managed binary {} may be used by the current launcher; remove the existing installation before retrying (atomic generation upgrades are not implemented yet)",
                        path.display()
                    ));
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(format!(
                        "cannot safely inspect managed binary {} before installation: {err}",
                        path.display()
                    ));
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------
    // User-facing launcher + PATH exposure
    // -------------------------------------------------------------------

    /// Contents of the `~/.mlstack/bin/llama-serve` launcher shim. Mirrors the
    /// internal verification harness (`run_rocm_tool_with_env`): sources
    /// `~/.mlstack_env` (ROCm device mask — iGPUs excluded) and puts the
    /// component `lib/` dir on LD_LIBRARY_PATH so the server runs even for
    /// installs whose binaries lack an embedded RPATH (e.g. prebuilt
    /// archives). Extra args pass straight through to llama-server.
    pub fn launcher_script(&self) -> String {
        // Public tool aliases all resolve to this wrapper, so select the
        // executable from its invoked basename after resolving the active
        // generation. `llama-serve` remains the default server entry point.
        self.tool_launcher_script("", true)
    }

    fn tool_launcher_script(&self, tool: &str, follow_active: bool) -> String {
        // Resolve the prefix from CONFIG, not a hardcoded default: a launcher
        // pinned to ~/.mlstack/components/llama-cpp exec'd a missing binary for a
        // custom install_prefix — or worse, a STALE older installation still
        // sitting at the default path. Resolve the generation once so the
        // executable and its library directory come from the same build.
        let prefix = self.config.install_prefix();
        let home_expr = if Path::new(&prefix).is_absolute() {
            shell_single_quote(prefix)
        } else {
            format!("\"$HOME/\"{}", shell_single_quote(&prefix))
        };
        let resolve_active = if follow_active {
            format!(
                "if [ -L \"$LLAMA_HOME/{ACTIVE_GENERATION}\" ] || [ -e \"$LLAMA_HOME/{ACTIVE_GENERATION}\" ]; then\n    LLAMA_HOME=$(CDPATH= cd -P \"$LLAMA_HOME/{ACTIVE_GENERATION}\" && pwd -P) || exit 1\nfi\n"
            )
        } else {
            String::new()
        };
        let tool_select = if tool.is_empty() {
            "case \"${0##*/}\" in\n    llama-cli) LLAMA_TOOL=llama-cli ;;\n    llama-bench) LLAMA_TOOL=llama-bench ;;\n    *) LLAMA_TOOL=llama-server ;;\nesac\n".to_string()
        } else {
            format!("LLAMA_TOOL={}\n", shell_single_quote(tool))
        };
        let visibility_setup = llama_visibility_mask_shell("\"$HOME/.mlstack_env\"");
        // Read the active generation's data marker dynamically. That keeps
        // the previous or next generation's policy correct across the atomic
        // active-pointer switch during upgrades/downgrades.
        let restricted_visibility = verified_subset_visibility_shell();
        format!(
            "#!/bin/sh\n# rusty-stack Rusty Llama launcher: run llama-server with the stack env.\n{visibility_setup}LLAMA_HOME={home_expr}\n{resolve_active}{restricted_visibility}case \"${{LD_LIBRARY_PATH:-}}\" in\n    \"$LLAMA_HOME/lib\"|\"$LLAMA_HOME/lib\":*) ;;\n    *) export LD_LIBRARY_PATH=\"$LLAMA_HOME/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\" ;;\nesac\n{tool_select}exec \"$LLAMA_HOME/bin/$LLAMA_TOOL\" \"$@\"\n"
        )
    }

    /// Build into an isolated generation, verify it, and only then make it
    /// active. A failed download gets a completely fresh source prefix.
    #[cfg(unix)]
    pub fn install_generation(
        &self,
        home: &str,
        mut progress: impl FnMut(String),
    ) -> Result<(Vec<String>, PostInstallVerification), String> {
        let root = self.config.install_prefix_path(home);
        fs::create_dir_all(&root).map_err(|e| format!("create {}: {e}", root.display()))?;
        let root =
            fs::canonicalize(&root).map_err(|e| format!("resolve {}: {e}", root.display()))?;
        let generations = root.join(GENERATIONS_DIR);
        ensure_real_directory(&generations)?;
        let bin_dir = PathBuf::from(home).join(".mlstack/bin");
        fs::create_dir_all(&bin_dir).map_err(|e| format!("create {}: {e}", bin_dir.display()))?;
        // Serialize installs competing for the same public PATH entries.
        // Lock a stable writable inode. Opening a directory read-only works
        // on local filesystems but fails on NFS servers requiring write access
        // for advisory locks. Keep the lock file in place after unlock so
        // competing installs always synchronize on the same inode.
        let lock_path = bin_dir.join(".llama-cpp-install.lock");
        let lock = fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| format!("open {} for installation lock: {e}", lock_path.display()))?;
        lock.try_lock().map_err(|e| {
            format!(
                "could not lock {} for llama.cpp install: {e}",
                bin_dir.display()
            )
        })?;

        let detected_arches = self.selected_arches_or_detected();
        let mut generation = new_generation(&generations)?;
        let mut candidate = self.generation_config(generation.path())?;
        let strategy = candidate
            .check_pinned_public_release_with_inventory(home, &detected_arches)
            .map(InstallStrategy::Prebuilt)
            .unwrap_or_else(|| {
                let mut strategy = candidate.resolve_install_strategy(home, None);
                if let InstallStrategy::Source(plan) = &mut strategy {
                    if let Some(reason) =
                        candidate.pinned_public_release_skip_reason(&detected_arches)
                    {
                        plan.reason = reason;
                    }
                }
                strategy
            });
        let build_source = match strategy {
            InstallStrategy::Prebuilt(plan) => {
                progress(format!(
                    "llama-cpp install strategy selected: prebuilt ({})",
                    plan.arch
                ));
                match candidate
                    .download_prebuilt_binary(&plan)
                    .and_then(|_| candidate.write_verified_visibility_contract(generation.path()))
                    .and_then(|_| candidate.verify_generation_startup(home))
                {
                    Ok(()) => false,
                    Err(err) => {
                        progress(format!(
                            "llama-cpp prebuilt failed; falling back to source: {err}"
                        ));
                        generation = new_generation(&generations)?;
                        candidate = self.generation_config(generation.path())?;
                        true
                    }
                }
            }
            InstallStrategy::Source(plan) => {
                progress(format!(
                    "llama-cpp install strategy selected: source ({})",
                    plan.reason
                ));
                true
            }
        };
        if build_source {
            // Keep independent builds out of the historical shared /tmp path.
            let build = tempfile::Builder::new()
                .prefix("llama-build-")
                .tempdir()
                .map_err(|e| format!("create llama.cpp build tree: {e}"))?;
            candidate.config.build_dir = Some(utf8_path(&build.path().join("source"))?.into());
            candidate.run_source_install_inner(home, false, &detected_arches)?;
            candidate.write_verified_visibility_contract(generation.path())?;
            candidate.verify_generation_startup(home)?;
        }
        let verification = verify_binary_from_bin(
            home,
            candidate.build_dir_path(),
            &candidate.config.install_bin_dir(home),
            true, // launcher-context CLI help already passed for this generation
        );
        if verification.stronger_check_attempted && !verification.stronger_check_passed {
            return Err(format!(
                "llama.cpp candidate was not activated: {}",
                verification.summary
            ));
        }
        let exposed = self.publish_generation(home, &root, &bin_dir, generation)?;
        Ok((exposed, verification))
    }

    #[cfg(not(unix))]
    pub fn install_generation(
        &self,
        _home: &str,
        _progress: impl FnMut(String),
    ) -> Result<(Vec<String>, PostInstallVerification), String> {
        Err("llama.cpp generation installs require Unix support".into())
    }

    #[cfg(unix)]
    fn generation_config(&self, path: &Path) -> Result<Self, String> {
        let mut config = self.config.clone();
        config.install_prefix = Some(utf8_path(path)?.into());
        Ok(Self {
            config,
            selected_gpu_arches: self.selected_gpu_arches.clone(),
            verified_rocr_visible_devices: self.verified_rocr_visible_devices.clone(),
        })
    }

    #[cfg(unix)]
    fn verify_generation_startup(&self, home: &str) -> Result<(), String> {
        let prefix = self.config.install_prefix_path(home);
        for tool in ["llama-server", DETECTION_BINARY] {
            let path = prefix.join("bin").join(tool);
            let resolved = fs::canonicalize(&path)
                .map_err(|e| format!("cannot resolve candidate {}: {e}", path.display()))?;
            if !resolved.starts_with(&prefix) || !resolved.is_file() {
                return Err(format!(
                    "candidate executable is outside its generation or not a file: {}",
                    path.display()
                ));
            }
            smoke_launcher(home, &self.tool_launcher_script(tool, false), tool)?;
        }
        Ok(())
    }

    #[cfg(unix)]
    fn publish_generation(
        &self,
        home: &str,
        root: &Path,
        bin_dir: &Path,
        generation: tempfile::TempDir,
    ) -> Result<Vec<String>, String> {
        self.publish_generation_with(home, root, bin_dir, generation, PathPublication::publish)
    }

    #[cfg(unix)]
    fn publish_generation_with(
        &self,
        home: &str,
        root: &Path,
        bin_dir: &Path,
        generation: tempfile::TempDir,
        publish_path: impl FnOnce(&mut PathPublication) -> Result<(), String>,
    ) -> Result<Vec<String>, String> {
        let active = root.join(ACTIVE_GENERATION);
        let staged_pointer = tempfile::tempdir_in(root)
            .map_err(|e| format!("stage llama.cpp activation in {}: {e}", root.display()))?;
        let new_pointer = staged_pointer.path().join("new");
        std::os::unix::fs::symlink(generation.path(), &new_pointer)
            .map_err(|e| format!("stage llama.cpp active symlink: {e}"))?;
        let mut changes = PathPublication::new(bin_dir)?;
        let current = symlink_target(&active)?;
        if let Some(ref target) = current {
            if target.parent() != Some(root.join(GENERATIONS_DIR).as_path()) {
                return Err(format!(
                    "refusing to replace unrelated active link {}",
                    active.display()
                ));
            }
        }
        let public_prefix = self.config.install_prefix_path(home);
        let active_bin = public_prefix.join(ACTIVE_GENERATION).join("bin");
        let legacy_bin = public_prefix.join("bin");
        for name in PATH_BINARIES {
            let entry = bin_dir.join(name);
            // Route public tools through the wrapper so the selected
            // generation's lib/ directory is available to no-RPATH builds.
            let target = bin_dir.join(LAUNCHER_NAME);
            let candidate = generation.path().join("bin").join(name);
            let present = candidate.is_file();
            let previous = symlink_target(&entry);
            if !present {
                // Do not break an already-published tool or leave a working
                // legacy executable as the misleading public candidate.
                if matches!(previous, Ok(Some(ref path)) if *path == active_bin.join(name)
                    || *path == legacy_bin.join(name)
                    || *path == target)
                {
                    return Err(format!("candidate omits previously exposed {name}"));
                }
                continue;
            }
            let resolved = fs::canonicalize(&candidate)
                .map_err(|e| format!("resolve candidate {}: {e}", candidate.display()))?;
            if !resolved.starts_with(generation.path()) {
                return Err(format!(
                    "candidate tool points outside its generation: {}",
                    candidate.display()
                ));
            }
            let previous = previous?;
            if previous.as_ref() == Some(&target) {
                continue;
            }
            if previous
                .as_ref()
                .is_some_and(|old| *old != active_bin.join(name) && *old != legacy_bin.join(name))
            {
                return Err(format!(
                    "refusing to replace unrelated PATH entry {}",
                    entry.display()
                ));
            }
            changes.stage_symlink(entry, &target, previous.as_deref())?;
        }
        changes.stage_launcher(bin_dir.join(LAUNCHER_NAME), &self.launcher_script())?;
        // The pointer is the commit point for both migration and upgrades.
        // The old and new launchers both fall back to the flat install until
        // it exists, so a partially published PATH cannot activate a candidate.
        if let Err(err) = publish_path(&mut changes).and_then(|_| {
            if current.is_none() {
                // Atomic creation also refuses to overwrite a late collision.
                std::os::unix::fs::symlink(generation.path(), &active)
                    .map_err(|e| format!("activate llama.cpp generation: {e}"))
            } else {
                if symlink_target(&active)? != current {
                    return Err(format!(
                        "refusing to replace modified active link {}",
                        active.display()
                    ));
                }
                fs::rename(&new_pointer, &active)
                    .map_err(|e| format!("activate llama.cpp generation: {e}"))
            }
        }) {
            return Err(with_rollback(err, changes.rollback()));
        }
        let _ = generation.keep();
        Ok(PATH_BINARIES
            .iter()
            .filter_map(|name| {
                let path = bin_dir.join(name);
                path.is_file().then(|| path.display().to_string())
            })
            .chain(std::iter::once(
                bin_dir.join(LAUNCHER_NAME).display().to_string(),
            ))
            .collect())
    }

    /// Expose a flat install (used by legacy callers and tests).
    #[cfg(unix)]
    pub fn expose_on_path(&self, home: &str) -> Result<Vec<String>, String> {
        let bin_dir = PathBuf::from(home).join(".mlstack/bin");
        let installed_bin = self.config.install_bin_dir(home);
        let active = self
            .config
            .install_prefix_path(home)
            .join(ACTIVE_GENERATION);
        if !matches!(fs::symlink_metadata(&active), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
        {
            return Err(format!(
                "refusing flat PATH exposure with active marker {}",
                active.display()
            ));
        }
        let script = self.tool_launcher_script("llama-server", false);
        smoke_launcher(home, &script, "llama-server")?;
        fs::create_dir_all(&bin_dir).map_err(|e| format!("create {}: {e}", bin_dir.display()))?;
        let mut changes = PathPublication::new(&bin_dir)?;
        for name in PATH_BINARIES {
            let target = installed_bin.join(name);
            if !target.is_file() {
                continue;
            }
            let entry = bin_dir.join(name);
            let previous = symlink_target(&entry)?;
            if previous.as_ref() == Some(&target) {
                continue;
            }
            if previous
                .as_ref()
                .is_some_and(|old| old.parent() != Some(installed_bin.as_path()))
            {
                return Err(format!(
                    "refusing to replace unrelated PATH entry {}",
                    entry.display()
                ));
            }
            changes.stage_symlink(entry, &target, previous.as_deref())?;
        }
        changes.stage_launcher(bin_dir.join(LAUNCHER_NAME), &self.launcher_script())?;
        match changes.publish() {
            Ok(()) => Ok(changes
                .entries
                .iter()
                .map(|e| e.dest.display().to_string())
                .collect()),
            Err(err) => Err(with_rollback(err, changes.rollback())),
        }
    }

    #[cfg(not(unix))]
    pub fn expose_on_path(&self, _home: &str) -> Result<Vec<String>, String> {
        Err("llama.cpp PATH launchers require Unix support".into())
    }

    // -------------------------------------------------------------------
    // Dependencies
    // -------------------------------------------------------------------

    /// Get the list of required dependencies.
    ///
    /// llama.cpp depends on ROCm.
    pub fn dependencies(&self) -> &[&str] {
        &["rocm"]
    }

    /// Optional operator-provided token for an authorized private source build.
    /// Public installers never carry a reusable credential.
    fn resolve_auth_token(&self) -> SealedToken {
        SealedToken::from_env()
    }

    #[cfg(unix)]
    fn pinned_public_release_skip_reason(
        &self,
        detected_arches: &[Option<String>],
    ) -> Option<String> {
        if !cfg!(all(target_os = "linux", target_arch = "x86_64"))
            || !uses_default_llama_source(&self.config)
        {
            return None;
        }
        let detected_arch_refs = detected_arches
            .iter()
            .map(|architecture| architecture.as_deref())
            .collect::<Vec<_>>();
        pinned_public_gpu_inventory_issue(&self.config.gpu_arch, &detected_arch_refs).map(|issue| {
            format!(
                "Pinned anonymous llama.cpp archive contains only gfx1100/gfx1101 code objects;                  {issue}, so the source strategy will validate channel coverage."
            )
        })
    }

    #[cfg(unix)]
    fn check_pinned_public_release_with_inventory(
        &self,
        home: &str,
        detected_arches: &[Option<String>],
    ) -> Option<PrebuiltInstallPlan> {
        let detected_arch_refs = detected_arches
            .iter()
            .map(|architecture| architecture.as_deref())
            .collect::<Vec<_>>();
        if !cfg!(all(target_os = "linux", target_arch = "x86_64"))
            || !uses_default_llama_source(&self.config)
            || !supports_pinned_public_gpus(&self.config.gpu_arch, &detected_arch_refs)
        {
            return None;
        }

        let archive = "llama-hip-linux-x86_64.tar.gz";
        let manifest = "llama-hip-linux-x86_64.json";
        let tag = format!("llama-hip-{DEFAULT_SOURCE_REVISION}");
        let base = format!("{PUBLIC_RELEASE_DOWNLOADS}/{tag}");
        const MANIFEST_LIMIT: usize = 16 * 1024;
        let file = NamedTempFile::new().ok()?;
        let url = format!("{base}/{manifest}");
        fetch_public_release_file(&url, file.path(), 15, Some(MANIFEST_LIMIT)).ok()?;
        let mut metadata = Vec::new();
        file.reopen()
            .ok()?
            .take(MANIFEST_LIMIT as u64 + 1)
            .read_to_end(&mut metadata)
            .ok()?;
        if metadata.len() > MANIFEST_LIMIT {
            return None;
        }
        let metadata = serde_json::from_slice(&metadata).ok()?;
        let sha256 = verified_public_asset(metadata, DEFAULT_SOURCE_REVISION)?;
        Some(PrebuiltInstallPlan {
            manifest_version: tag,
            arch: self.config.gpu_arch.clone(),
            url: format!("{base}/{archive}"),
            sha256,
            install_prefix: self
                .config
                .install_prefix_path(home)
                .to_string_lossy()
                .into_owned(),
            binary_path: self.config.detection_binary_path(home),
        })
    }

    pub fn release_asset_for_arch<'a>(
        &self,
        manifest: &'a ReleaseManifest,
        gpu_arch: &str,
    ) -> Option<&'a ReleaseAsset> {
        match gpu_arch {
            "gfx1030" => Some(&manifest.archs.gfx1030),
            "gfx1100" | "gfx1101" => Some(&manifest.archs.gfx1100),
            "gfx1200" | "gfx1201" => Some(&manifest.archs.gfx1200),
            _ => None,
        }
    }

    // -------------------------------------------------------------------
    // Auth Validation
    // -------------------------------------------------------------------

    /// Validate the git clone step for private repo access.
    ///
    /// Returns `Ok(())` if the repo is accessible (public or private with valid auth).
    /// Returns `Err(String)` with an actionable error message if auth fails.
    pub fn validate_repo_access(&self) -> Result<(), String> {
        let mut github_token = Some(self.resolve_auth_token());

        // Try to clone a single file to validate access
        let temp_dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let temp_path = temp_dir
            .path()
            .to_str()
            .ok_or("Failed to create temp dir")?
            .to_string();

        // Build the git command
        let mut cmd = if let Some(ref token) = github_token {
            // Use credential helper for authentication — token never appears in command line
            let credential_helper = r#"!sh -c "echo username=git; echo password=$GITHUB_TOKEN""#;
            let mut git_cmd = std::process::Command::new("git");
            git_cmd
                .arg("clone")
                .arg("--depth")
                .arg("1")
                .arg("--branch")
                .arg(&self.config.branch)
                .arg(self.config.repo_url())
                .arg(&temp_path)
                .arg("-c")
                .arg(format!("credential.helper={}", credential_helper))
                .env("GITHUB_TOKEN", token.as_str())
                .env("GIT_TERMINAL_PROMPT", "0");
            git_cmd
        } else {
            // Use unauthenticated clone
            let mut git_cmd = std::process::Command::new("git");
            git_cmd
                .arg("clone")
                .arg("--depth")
                .arg("1")
                .arg("--branch")
                .arg(&self.config.branch)
                .arg(self.config.repo_url())
                .arg(&temp_path);
            git_cmd
        };

        let output = match cmd.output() {
            Ok(output) => output,
            Err(e) => {
                if let Some(token) = github_token.as_mut() {
                    token.purge();
                }
                return Err(e.to_string());
            }
        };

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if let Some(token) = github_token.as_mut() {
                token.purge();
            }
            if stderr.contains("authentication") || stderr.contains("403") || stderr.contains("401")
            {
                return Err(
                    "authentication failed for private repo. If you have access, set the build-time GitHub token.".to_string(),
                );
            } else {
                return Err("Failed to clone repository".to_string());
            }
        }

        if let Some(token) = github_token.as_mut() {
            token.purge();
        }
        Ok(())
    }

    // -------------------------------------------------------------------
    // CMake flag generation
    // -------------------------------------------------------------------

    /// Build the CMake flags for the configured channel and GPU arch.
    ///
    /// Returns a list of CMake cache variable flags.
    pub fn cmake_flags(&self) -> Vec<String> {
        let hip_archs = HipArchs::from_gpu_arch(&self.config.gpu_arch);
        let channel = RocmChannel::parse_channel(&self.config.channel);
        let gpu_targets = hip_archs.gpu_targets_for_channel(channel.label());

        let mut flags = vec![
            "-DGGML_HIP=ON".to_string(),
            format!("-DGPU_TARGETS={}", gpu_targets),
            // Self-locating install: binaries + libs land in bin/ and lib/
            // under the prefix. $ORIGIN (resolved against the real binary, so
            // ~/.mlstack/bin symlinks work too) lets them find libllama*/
            // libggml* without the user exporting LD_LIBRARY_PATH.
            "-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib".to_string(),
            // VAL-GUARD-001: force ROCm/HIP-only backend selection.
            "-DGGML_CUDA=OFF".to_string(),
            "-DGGML_VULKAN=OFF".to_string(),
            "-DGGML_METAL=OFF".to_string(),
            // We build only the tool targets (llama-cli/bench/server), not the
            // full test/example set. The fork defaults LLAMA_BUILD_TESTS /
            // GGML_BUILD_TESTS / LLAMA_TESTS_INSTALL / LLAMA_BUILD_EXAMPLES ON
            // (standalone), so `cmake --install` would otherwise try to install
            // unbuilt test binaries (test-tokenizer-0) AND example binaries
            // (llama-batched, …) and fail. Disable build + install of tests and
            // examples; keep tools + server on so the 3 targets exist.
            "-DLLAMA_BUILD_TESTS=OFF".to_string(),
            "-DGGML_BUILD_TESTS=OFF".to_string(),
            "-DLLAMA_TESTS_INSTALL=OFF".to_string(),
            "-DLLAMA_BUILD_EXAMPLES=OFF".to_string(),
            "-DLLAMA_BUILD_TOOLS=ON".to_string(),
            "-DLLAMA_BUILD_SERVER=ON".to_string(),
        ];

        // WMMA flash attention (stable/latest only): the hip.h include of
        // <rocwmma/rocwmma-version.hpp> is version-macros only and safe across
        // arches, so the WMMA FA path (fattn-wmma-f16) builds for the full
        // multi-arch union (gfx1030;gfx1100;gfx1101).
        if channel.enable_wmma_fa() {
            flags.push("-DGGML_HIP_ROCWMMA_FATTN=ON".to_string());
            // GGML_HIP_RDNA3_PROBES adds rdna3-wmma-*.cu to the MAIN ggml-hip
            // sources; those #include <rocwmma/rocwmma.hpp> (the FULL header),
            // whose config.hpp does `static_assert("Unsupported architecture")`
            // for gfx1030 (RDNA2 has no WMMA) — breaking the multi-arch build.
            // The probes are dev validation tools, NOT needed for the WMMA FA
            // runtime path, so they stay OFF to keep the multi-arch build green.
            flags.push("-DGGML_HIP_RDNA3_PROBES=OFF".to_string());
        }

        flags
    }

    fn expected_gpu_targets(&self) -> String {
        let hip_archs = HipArchs::from_gpu_arch(&self.config.gpu_arch);
        let channel = RocmChannel::parse_channel(&self.config.channel);
        hip_archs.gpu_targets_for_channel(channel.label())
    }

    // -------------------------------------------------------------------
    // Command sequence
    // -------------------------------------------------------------------

    /// Build the sequence of commands to install llama.cpp with ROCm support.
    pub fn build_commands(&self, home: &str) -> Vec<ShellCommand> {
        self.build_commands_with_auth(home, None)
    }

    /// Build source install commands, passing installer token auth when available.
    fn build_source_commands_from_env(&self, home: &str) -> Vec<ShellCommand> {
        let mut token = self.resolve_auth_token();
        if token.as_str().is_empty() {
            token.purge();
            self.build_commands_with_auth(home, None)
        } else {
            self.build_commands_with_auth(home, Some(token))
        }
    }

    /// Resolve the install strategy for the detected GPU and latest release manifest.
    pub fn resolve_install_strategy(
        &self,
        home: &str,
        manifest: Option<&ReleaseManifest>,
    ) -> InstallStrategy {
        let install_prefix = self
            .config
            .install_prefix_path(home)
            .to_string_lossy()
            .into_owned();
        let binary_path = self.config.detection_binary_path(home);
        if let Some(manifest) = manifest {
            if let Some(asset) = self.release_asset_for_arch(manifest, &self.config.gpu_arch) {
                return InstallStrategy::Prebuilt(PrebuiltInstallPlan {
                    manifest_version: manifest.version.clone(),
                    arch: self.config.gpu_arch.clone(),
                    url: asset.url.clone(),
                    sha256: asset.sha256.clone(),
                    install_prefix,
                    binary_path,
                });
            }
        }

        let reason = if manifest.is_some() {
            format!(
                "No pre-built binary available for {}; falling back to source compile.",
                self.config.gpu_arch
            )
        } else {
            format!(
                "Unable to fetch release manifest or match {}; falling back to source compile.",
                self.config.gpu_arch
            )
        };

        InstallStrategy::Source(SourceInstallPlan {
            reason,
            build_commands: self.build_source_commands_from_env(home),
            install_prefix,
            binary_path,
        })
    }

    fn verify_sha256(path: &std::path::Path, expected: &str) -> Result<bool, String> {
        let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
        let mut hasher = Sha256::new();
        let mut buffer = [0u8; 8192];
        loop {
            let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
        }
        let actual = Self::sha256_hex_bytes(&hasher.finalize());
        Ok(actual.eq_ignore_ascii_case(expected))
    }

    pub fn download_prebuilt_binary(&self, plan: &PrebuiltInstallPlan) -> Result<(), String> {
        self.ensure_bin_dir_is_safe_to_write(&Path::new(&plan.install_prefix).join("bin"))?;
        let mut temp = NamedTempFile::new().map_err(|e| e.to_string())?;
        if plan
            .url
            .strip_prefix(PUBLIC_RELEASE_DOWNLOADS)
            .is_some_and(|suffix| suffix.starts_with('/'))
        {
            fetch_public_release_file(&plan.url, temp.path(), 300, None)?;
        } else {
            let response = ureq::get(&plan.url).call().map_err(|err| {
                log_warn(&format!(
                    "Prebuilt llama.cpp download failed; falling back to source compile: {err}"
                ));
                "download failed".to_string()
            })?;
            if !response.status().is_success() {
                return Err("download failed".to_string());
            }
            // Stream the archive instead of buffering it in memory.
            std::io::copy(&mut response.into_body().into_reader(), &mut temp)
                .map_err(|e| e.to_string())?;
            temp.flush().map_err(|e| e.to_string())?;
        }

        if !Self::verify_sha256(temp.path(), &plan.sha256)? {
            let message = format!(
                "Checksum mismatch for {} binary: expected {}, got {}. Download may be corrupted. Falling back to source build.",
                plan.arch,
                plan.sha256,
                Self::sha256_hex(temp.path())?
            );
            log_warn(&message);
            return Err(message);
        }

        fs::create_dir_all(&plan.install_prefix).map_err(|e| e.to_string())?;
        let status = std::process::Command::new("tar")
            .arg("-xzf")
            .arg(temp.path())
            .arg("-C")
            .arg(&plan.install_prefix)
            .status()
            .map_err(|e| e.to_string())?;

        if !status.success() {
            return Err("failed to extract prebuilt archive".to_string());
        }

        // VAL-GUARD-004: Post-build linkage verification rejects CUDA-linked binaries
        // VAL-GUARD-005: prebuilt binaries must prove ROCm linkage before success.
        verify_binary_linkage(&plan.binary_path)?;

        temp.close().map_err(|e| e.to_string())?;
        Ok(())
    }

    fn sha256_hex(path: &std::path::Path) -> Result<String, String> {
        let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
        let mut hasher = Sha256::new();
        let mut buffer = [0u8; 8192];
        loop {
            let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
            if count == 0 {
                break;
            }
            hasher.update(&buffer[..count]);
        }
        Ok(Self::sha256_hex_bytes(&hasher.finalize()))
    }

    fn sha256_hex_bytes(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{:02x}", byte)).collect()
    }

    /// Purge source build artifacts after a successful install.
    ///
    /// Removes repo metadata, git credential cache/store entries, and the build tree.
    /// Returns Ok(()) when the purge is already complete or if the binary was placed
    /// but a cleanup step fails. Returns Err when cleanup fails before installation
    /// has produced the binary.
    pub fn purge_source_artifacts(&self, home: &str, binary_placed: bool) -> Result<(), String> {
        let build_dir = self.config.build_dir().to_string();
        let install_bin = self.config.detection_binary_path(home);
        let mut had_error = None::<String>;
        let purge_plan = [
            (
                "source repository metadata",
                std::process::Command::new("find")
                    .args([
                        format!("{}/.mlstack", home),
                        "-type".to_string(),
                        "d".to_string(),
                        "-name".to_string(),
                        ".git".to_string(),
                        "-prune".to_string(),
                        "-exec".to_string(),
                        "rm".to_string(),
                        "-rf".to_string(),
                        "{}".to_string(),
                        ";".to_string(),
                    ])
                    .output(),
            ),
            (
                "git credential store",
                std::process::Command::new("git")
                    .args([
                        "credential-store".to_string(),
                        "erase".to_string(),
                        "--file".to_string(),
                        format!("{}/.git-credentials", home),
                    ])
                    .output(),
            ),
            (
                "git credential cache",
                std::process::Command::new("git")
                    .args(["credential-cache".to_string(), "exit".to_string()])
                    .output(),
            ),
            (
                "source build tree",
                std::process::Command::new("rm")
                    .args(["-rf".to_string(), build_dir.clone()])
                    .output(),
            ),
        ];

        for (label, output) in purge_plan {
            match output {
                Ok(output) if output.status.success() => {}
                Ok(output) => {
                    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                    had_error = Some(if stderr.is_empty() {
                        format!("{} purge failed", label)
                    } else {
                        stderr
                    });
                    break;
                }
                Err(err) => {
                    had_error = Some(format!("{} purge failed: {}", label, err));
                    break;
                }
            }
        }

        if let Some(err) = had_error {
            if binary_placed && install_bin.exists() {
                log_warn(&format!(
                    "llama.cpp source purge completed with warnings: {}",
                    err
                ));
                return Ok(());
            }
            return Err(format!(
                "Failed to purge llama.cpp source artifacts; please remove {} and retry: {}",
                build_dir, err
            ));
        }

        Ok(())
    }

    /// Build the sequence of commands to install llama.cpp with ROCm support, handling private repo auth.
    pub fn build_commands_with_auth(
        &self,
        home: &str,
        mut token: Option<SealedToken>,
    ) -> Vec<ShellCommand> {
        if let Some(error) = source_build_target_error(&self.config.gpu_arch, &self.config.channel) {
            if let Some(token) = token.as_mut() {
                token.purge();
            }
            return vec![ShellCommand {
                program: "sh".into(),
                args: vec!["-c".into(), format!(
                    "echo '{}' >&2; exit 1",
                    error.replace('\'', "")
                )],
                env: Vec::new(),
                working_dir: None,
            }];
        }
        let build_dir = self.config.build_dir().to_string();
        let install_prefix = self
            .config
            .install_prefix_path(home)
            .to_string_lossy()
            .into_owned();

        // Build the clone command with auth if available
        let mut commands = Vec::new();
        commands.push(self.mkdir_build_dir(&build_dir));

        let uses_default_source_pin = uses_default_llama_source(&self.config);
        if let Some(mut token) = token {
            let secret = token.as_str().to_string();
            commands.push(self.git_clone_with_auth(&build_dir, &secret));
            if uses_default_source_pin {
                commands.push(Self::git_fetch_revision(
                    &build_dir,
                    DEFAULT_SOURCE_REVISION,
                    Some(&secret),
                ));
            }
            token.purge();
        } else {
            commands.push(self.git_clone(&build_dir));
            if uses_default_source_pin {
                commands.push(Self::git_fetch_revision(
                    &build_dir,
                    DEFAULT_SOURCE_REVISION,
                    None,
                ));
            }
        }

        commands.push(if uses_default_source_pin {
            Self::git_checkout_revision(&build_dir, DEFAULT_SOURCE_REVISION)
        } else {
            self.git_checkout(&build_dir)
        });
        commands.push(self.cmake_configure(&build_dir, &install_prefix));
        commands.push(self.cmake_build_and_install(&build_dir));
        commands.push(self.purge_source_artifacts_command(home));

        commands
    }

    pub fn install(&self, home: &str, manifest: Option<&ReleaseManifest>) -> Result<(), String> {
        if self.verified_rocr_visible_devices.is_some() {
            return Err(
                "restricted llama.cpp GPU selection requires transactional generation installation; refusing a flat install that cannot preserve the runtime visibility contract".into(),
            );
        }
        let start = Instant::now();
        let detected_arches = self.selected_arches_or_detected();
        #[cfg(unix)]
        let public = if manifest.is_none() {
            self.check_pinned_public_release_with_inventory(home, &detected_arches)
        } else {
            None
        };
        #[cfg(not(unix))]
        let public = None;
        #[cfg(unix)]
        if public.is_none() && manifest.is_none() {
            if let Some(reason) = self.pinned_public_release_skip_reason(&detected_arches) {
                log_warn(&reason);
            }
        }
        let strategy = public
            .map(InstallStrategy::Prebuilt)
            .unwrap_or_else(|| self.resolve_install_strategy(home, manifest));
        // The older caller-supplied manifest API can name the immutable public
        // archive too. Its digest, not the manifest's claimed architecture or
        // URL spelling, identifies those bytes. Apply the same target contract
        // before the legacy in-place path downloads or extracts that archive.
        if manifest.is_some() {
            if let InstallStrategy::Prebuilt(plan) = &strategy {
                let detected_arch_refs = detected_arches
                    .iter()
                    .map(|architecture| architecture.as_deref())
                    .collect::<Vec<_>>();
                if let Some(issue) = pinned_public_archive_plan_issue(
                    plan,
                    &self.config.gpu_arch,
                    &detected_arch_refs,
                ) {
                    return Err(format!(
                        "Refusing caller-manifest installation of pinned public llama.cpp archive: {issue}."
                    ));
                }
            }
        }
        match strategy {
            InstallStrategy::Prebuilt(plan) => match self.download_prebuilt_binary(&plan) {
                Ok(()) => {
                    self.submit_telemetry(home, start, true, Some(&plan.binary_path))
                        .ok();
                    Ok(())
                }
                Err(err) if err.contains("checksum mismatch") => {
                    log_warn(&format!("{err} Falling back to source compile."));
                    let result = self.run_source_install_with_inventory(home, &detected_arches);
                    if result.is_ok() {
                        self.submit_telemetry(home, start, false, None).ok();
                    }
                    result
                }
                Err(_) => {
                    log_warn("Prebuilt download unavailable; using source compile.");
                    let result = self.run_source_install_with_inventory(home, &detected_arches);
                    if result.is_ok() {
                        self.submit_telemetry(home, start, false, None).ok();
                    }
                    result
                }
            },
            InstallStrategy::Source(plan) => {
                #[cfg(unix)]
                let result = self.run_source_install_with_inventory(home, &detected_arches);
                #[cfg(not(unix))]
                let result = self.run_source_install(home);
                if result.is_ok() {
                    self.submit_telemetry(home, start, false, Some(&plan.binary_path))
                        .ok();
                }
                result
            }
        }
    }

    pub fn run_source_install(&self, home: &str) -> Result<(), String> {
        let detected_arches = self.selected_arches_or_detected();
        self.run_source_install_with_inventory(home, &detected_arches)
    }

    fn selected_arches_or_detected(&self) -> Vec<Option<String>> {
        self.selected_gpu_arches
            .clone()
            .unwrap_or_else(detected_discrete_gpu_arches)
    }

    fn run_source_install_with_inventory(
        &self,
        home: &str,
        detected_arches: &[Option<String>],
    ) -> Result<(), String> {
        self.run_source_install_inner(home, true, detected_arches)
    }

    fn run_source_install_inner(
        &self,
        home: &str,
        legacy_cleanup: bool,
        detected_arches: &[Option<String>],
    ) -> Result<(), String> {
        // Fail closed before touching the install prefix, downloading source, or
        // creating build output. The selected architecture and every detected
        // discrete adapter must occur in the effective CMake GPU_TARGETS list.
        let detected_arch_refs = detected_arches
            .iter()
            .map(|architecture| architecture.as_deref())
            .collect::<Vec<_>>();
        if let Some(error) = source_build_inventory_target_error(
            &self.config.gpu_arch,
            &self.config.channel,
            &detected_arch_refs,
        ) {
            return Err(error);
        }
        self.ensure_install_prefix_is_safe_to_write(home)?;
        // VAL-GUARD-002: CUDA toolkit presence is warning-only; build stays HIP-only.
        let cuda_artifacts = detect_cuda_toolkit_presence();
        if !cuda_artifacts.is_empty() {
            log_warn(&format!(
                "NVIDIA CUDA toolkit detected on this system ({}). Rusty Llama builds exclusively with ROCm/HIP; CUDA will not be used.",
                cuda_artifacts.join(", ")
            ));
        }

        let mut commands = self.build_source_commands_from_env(home);
        if !legacy_cleanup {
            // The last command is legacy global cleanup. A TempDir owns this
            // source clone; never sweep old generations or saved credentials.
            commands.pop();
        }
        if commands.is_empty() {
            return Err("no source install commands available".to_string());
        }

        for command in commands {
            let is_cmake_configure = command.program == "cmake"
                && command.args.iter().any(|arg| arg == "-B")
                && command.args.iter().any(|arg| arg == "-S");
            // Detect the install step — either `cmake --install build` or the
            // merged `cmake --build build --target install` (both signal that
            // binaries have been installed + are ready for linkage verification).
            let is_cmake_install = command.program == "cmake"
                && command
                    .args
                    .iter()
                    .any(|arg| arg == "--install" || arg == "install");
            let command_working_dir = command.working_dir.clone();

            let mut process = std::process::Command::new(&command.program);
            process.args(&command.args);
            for (key, value) in &command.env {
                process.env(key, value);
            }
            if let Some(dir) = &command.working_dir {
                process.current_dir(dir);
            }

            let output = process.output().map_err(|err| {
                format!(
                    "failed to run source install command '{}': {}",
                    command.program, err
                )
            })?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
                let mut details = String::new();
                if !stderr.is_empty() {
                    details.push_str(&stderr);
                }
                if !stdout.is_empty() {
                    if !details.is_empty() {
                        details.push_str(" | ");
                    }
                    details.push_str(&stdout);
                }

                return Err(if details.is_empty() {
                    format!("source install command '{}' failed", command.program)
                } else {
                    format!(
                        "source install command '{}' failed: {}",
                        command.program, details
                    )
                });
            }

            if is_cmake_configure {
                let cache_path = command_working_dir
                    .as_deref()
                    .unwrap_or_else(|| Path::new("."))
                    .join("build")
                    .join("CMakeCache.txt");
                validate_cmake_cache(&cache_path, &self.expected_gpu_targets())?;
            }

            if is_cmake_install {
                // VAL-GUARD-004: Post-build linkage verification rejects CUDA-linked binaries
                // VAL-GUARD-005: source builds must prove ROCm linkage before success.
                let bin_path = self.config.detection_binary_path(home);
                verify_binary_linkage(&bin_path)?;
            }
        }

        Ok(())
    }

    fn purge_source_artifacts_command(&self, home: &str) -> ShellCommand {
        let build_dir = self.config.build_dir().to_string();
        let mlstack_dir = format!("{}/.mlstack", home);
        let credentials_file = format!("{}/.git-credentials", home);
        ShellCommand {
            program: "sh".to_string(),
            args: vec![
                "-c".to_string(),
                format!(
                    "find '{}' -type d -name .git -prune -exec rm -rf '{{}}' ';' ; git credential-store erase --file '{}' ; git credential-cache exit ; rm -rf '{}'",
                    mlstack_dir, credentials_file, build_dir
                ),
            ],
            env: vec![],
            working_dir: None,
        }
    }

    /// Build a git clone command with HTTPS authentication using the provided token.
    ///
    /// Uses git's credential helper to avoid exposing the token in command-line arguments.
    /// The token is passed via GITHUB_TOKEN environment variable, and git invokes
    /// a shell helper that outputs the credentials.
    fn git_clone_with_auth(&self, build_dir: &str, token: &str) -> ShellCommand {
        // Use standard HTTPS URL — token never appears in args or logs
        let credential_helper = r#"!sh -c "echo username=git; echo password=$GITHUB_TOKEN""#;
        ShellCommand {
            program: "git".to_string(),
            args: vec![
                "clone".to_string(),
                "--depth".to_string(),
                "1".to_string(),
                "--branch".to_string(),
                self.config.branch.clone(),
                self.config.repo_url().to_string(),
                build_dir.to_string(),
                "-c".to_string(),
                format!("credential.helper={}", credential_helper),
            ],
            env: vec![
                ("GITHUB_TOKEN".to_string(), token.to_string()),
                ("GIT_TERMINAL_PROMPT".to_string(), "0".to_string()),
            ],
            working_dir: None,
        }
    }

    fn mkdir_build_dir(&self, build_dir: &str) -> ShellCommand {
        // Clear any stale clone/build from a prior failed run before re-cloning:
        // git refuses to clone into a non-empty dir, and a partial CMakeCache
        // would shadow the fresh -D flags. Idempotent re-runs need a clean slate.
        //
        // Escape the build_dir with the POSIX `'\''` sequence so a path
        // containing a single quote (or other shell-special char) cannot break
        // the `sh -c` script or create a command-injection surface.
        let bd = build_dir.replace('\'', "'\\''");
        ShellCommand {
            program: "sh".to_string(),
            args: vec![
                "-c".to_string(),
                format!("rm -rf -- '{bd}' && mkdir -p '{bd}'"),
            ],
            env: vec![],
            working_dir: None,
        }
    }

    fn git_clone(&self, build_dir: &str) -> ShellCommand {
        ShellCommand {
            program: "git".to_string(),
            args: vec![
                "clone".to_string(),
                "--depth".to_string(),
                "1".to_string(),
                "--branch".to_string(),
                self.config.branch.clone(),
                self.config.repo_url().to_string(),
                build_dir.to_string(),
            ],
            env: vec![],
            working_dir: None,
        }
    }

    fn git_checkout(&self, build_dir: &str) -> ShellCommand {
        ShellCommand {
            program: "git".to_string(),
            args: vec!["checkout".to_string(), self.config.branch.clone()],
            env: vec![],
            working_dir: Some(PathBuf::from(build_dir)),
        }
    }

    fn git_fetch_revision(build_dir: &str, revision: &str, token: Option<&str>) -> ShellCommand {
        let mut args = vec!["-C".into(), build_dir.into()];
        let env = if let Some(token) = token {
            args.extend([
                "-c".into(),
                r#"credential.helper=!sh -c 'echo username=git; echo password=$GITHUB_TOKEN'"#
                    .into(),
            ]);
            vec![
                ("GITHUB_TOKEN".into(), token.into()),
                ("GIT_TERMINAL_PROMPT".into(), "0".into()),
            ]
        } else {
            vec![]
        };
        args.extend([
            "fetch".into(),
            "--depth=1".into(),
            "origin".into(),
            revision.into(),
        ]);
        ShellCommand {
            program: "git".into(),
            args,
            env,
            working_dir: None,
        }
    }

    fn git_checkout_revision(build_dir: &str, revision: &str) -> ShellCommand {
        ShellCommand {
            program: "git".into(),
            args: vec!["checkout".into(), "--detach".into(), revision.into()],
            env: vec![],
            working_dir: Some(PathBuf::from(build_dir)),
        }
    }

    fn cmake_configure(&self, build_dir: &str, install_prefix: &str) -> ShellCommand {
        let mut args = vec![
            "-B".to_string(),
            "build".to_string(),
            "-S".to_string(),
            ".".to_string(),
        ];
        args.extend(self.cmake_flags());
        args.push(format!("-DCMAKE_INSTALL_PREFIX={}", install_prefix));

        ShellCommand {
            program: "cmake".to_string(),
            args,
            env: vec![],
            working_dir: Some(PathBuf::from(build_dir)),
        }
    }

    /// Build + install in one step via the `install` target.
    ///
    /// `cmake --build build --target install` builds EXACTLY the install-rule
    /// closure (libs + the tools the fork installs) and then installs it — so it
    /// can never hit the "file INSTALL cannot find <unbuilt binary>" mismatch
    /// that a separate targeted build + `cmake --install` caused (the fork's
    /// install set spans tests, examples, AND multiple tools, all defaulted ON).
    fn cmake_build_and_install(&self, build_dir: &str) -> ShellCommand {
        ShellCommand {
            program: "cmake".to_string(),
            args: vec![
                "--build".to_string(),
                "build".to_string(),
                "-j".to_string(),
                "--target".to_string(),
                "install".to_string(),
            ],
            env: vec![],
            working_dir: Some(PathBuf::from(build_dir)),
        }
    }

    fn submit_telemetry(
        &self,
        home: &str,
        build_start: Instant,
        was_prebuilt: bool,
        binary_path: Option<&std::path::Path>,
    ) -> Result<(), String> {
        let gpu = crate::hardware::detect_hardware()
            .map(|state| state.gpu)
            .unwrap_or_default();
        let report = BuildReport {
            gpu_arch: if gpu.architecture.is_empty() {
                self.config.gpu_arch.clone()
            } else {
                gpu.architecture
            },
            gpu_count: gpu.gpu_count,
            gpu_name: gpu.model,
            rocm_version: gpu.rocm_version,
            os: std::env::consts::OS.to_string(),
            os_distro: std::env::var("ID").unwrap_or_else(|_| "unknown".to_string()),
            build_duration_seconds: build_start.elapsed().as_secs(),
            git_commit: Self::current_git_commit().unwrap_or_else(|| "unknown".to_string()),
            build_status: BuildReportStatus::Success,
            install_path: binary_path
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| {
                    self.config
                        .detection_binary_path(home)
                        .display()
                        .to_string()
                }),
            cmake_flags: self.cmake_flags(),
            verification_path: self
                .config
                .detection_binary_path(home)
                .display()
                .to_string(),
            rdna3_validation_passed: false,
            wmma_available: false,
            shared_memory_ok: false,
            tokens_per_second_wmma: None,
            tokens_per_second_fallback: None,
            binary_version: self.config.branch.clone(),
            was_prebuilt,
        };
        submit_build_report(report);
        Ok(())
    }

    fn current_git_commit() -> Option<String> {
        let output = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
    }
}

#[cfg(unix)]
fn utf8_path(path: &Path) -> Result<&str, String> {
    path.to_str()
        .ok_or_else(|| format!("llama.cpp path is not UTF-8: {}", path.display()))
}

#[cfg(unix)]
fn ensure_real_directory(path: &Path) -> Result<(), String> {
    match fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            if fs::symlink_metadata(path).is_ok_and(|meta| meta.is_dir()) {
                Ok(())
            } else {
                Err(format!(
                    "refusing to use non-directory generation store {}",
                    path.display()
                ))
            }
        }
        Err(err) => Err(format!("create {}: {err}", path.display())),
    }
}

#[cfg(unix)]
fn new_generation(parent: &Path) -> Result<tempfile::TempDir, String> {
    tempfile::Builder::new()
        .prefix("llama-")
        .tempdir_in(parent)
        .map_err(|e| format!("create llama.cpp generation in {}: {e}", parent.display()))
}

#[cfg(unix)]
fn smoke_launcher(home: &str, script: &str, tool: &str) -> Result<(), String> {
    let mut staged = NamedTempFile::new().map_err(|e| format!("stage llama.cpp launcher: {e}"))?;
    staged
        .write_all(script.as_bytes())
        .map_err(|e| format!("write llama.cpp launcher: {e}"))?;
    let status = std::process::Command::new("timeout")
        .args(["--kill-after=10", "30", "sh"])
        .arg(staged.path())
        .arg("--help")
        .env("HOME", home)
        .stdout(std::process::Stdio::null())
        .status()
        .map_err(|e| format!("run staged {tool} launcher smoke test: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "{tool} staged launcher smoke test failed with {status}"
        ))
    }
}

#[cfg(unix)]
fn symlink_target(path: &Path) -> Result<Option<PathBuf>, String> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => fs::read_link(path)
            .map(Some)
            .map_err(|e| format!("read symlink {}: {e}", path.display())),
        Ok(_) => Err(format!(
            "refusing to replace unrelated PATH entry {}",
            path.display()
        )),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("inspect {}: {err}", path.display())),
    }
}

#[cfg(unix)]
struct PublicationEntry {
    dest: PathBuf,
    staged: PathBuf,
    backup: Option<PathBuf>,
    symlink: bool,
    published_link: Option<PathBuf>,
    published_contents: Option<Vec<u8>>,
}

#[cfg(unix)]
struct PathPublication {
    staging: tempfile::TempDir,
    entries: Vec<PublicationEntry>,
    published: usize,
}

#[cfg(unix)]
impl PathPublication {
    fn new(bin: &Path) -> Result<Self, String> {
        Ok(Self {
            staging: tempfile::tempdir_in(bin)
                .map_err(|e| format!("stage llama.cpp PATH entries in {}: {e}", bin.display()))?,
            entries: vec![],
            published: 0,
        })
    }

    fn stage_symlink(
        &mut self,
        dest: PathBuf,
        target: &Path,
        previous: Option<&Path>,
    ) -> Result<(), String> {
        use std::os::unix::fs::symlink;
        let staged = self
            .staging
            .path()
            .join(format!("new-{}", self.entries.len()));
        symlink(target, &staged).map_err(|e| format!("stage {}: {e}", dest.display()))?;
        let backup = if let Some(previous) = previous {
            let backup = self
                .staging
                .path()
                .join(format!("old-{}", self.entries.len()));
            symlink(previous, &backup)
                .map_err(|e| format!("stage rollback for {}: {e}", dest.display()))?;
            Some(backup)
        } else {
            None
        };
        self.entries.push(PublicationEntry {
            dest,
            staged,
            backup,
            symlink: true,
            published_link: Some(target.to_path_buf()),
            published_contents: None,
        });
        Ok(())
    }

    fn stage_launcher(&mut self, dest: PathBuf, script: &str) -> Result<(), String> {
        use std::os::unix::fs::PermissionsExt;
        let backup = match fs::symlink_metadata(&dest) {
            Ok(meta) if meta.is_file() => {
                let contents = fs::read_to_string(&dest)
                    .map_err(|e| format!("read existing launcher {}: {e}", dest.display()))?;
                if !contents.contains("rusty-stack Rusty Llama launcher") {
                    return Err(format!(
                        "refusing to replace unrelated existing launcher {}",
                        dest.display()
                    ));
                }
                if contents == script && meta.permissions().mode() & 0o111 != 0 {
                    return Ok(());
                }
                let rollback = self.staging.path().join("old-launcher");
                fs::write(&rollback, contents)
                    .and_then(|_| fs::set_permissions(&rollback, meta.permissions()))
                    .map_err(|e| format!("stage rollback for {}: {e}", dest.display()))?;
                Some(rollback)
            }
            Ok(_) => {
                return Err(format!(
                    "refusing to replace non-file launcher {}",
                    dest.display()
                ))
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(format!("inspect {}: {err}", dest.display())),
        };
        let staged = self.staging.path().join("new-launcher");
        fs::write(&staged, script)
            .and_then(|_| fs::set_permissions(&staged, fs::Permissions::from_mode(0o755)))
            .map_err(|e| format!("stage {}: {e}", dest.display()))?;
        self.entries.push(PublicationEntry {
            dest,
            staged,
            backup,
            symlink: false,
            published_link: None,
            published_contents: Some(script.as_bytes().to_vec()),
        });
        Ok(())
    }

    fn publish(&mut self) -> Result<(), String> {
        for entry in &self.entries {
            let result = if let Some(ref backup) = entry.backup {
                let unchanged = (|| -> std::io::Result<bool> {
                    if entry.symlink {
                        Ok(fs::read_link(&entry.dest)? == fs::read_link(backup)?)
                    } else {
                        Ok(fs::symlink_metadata(&entry.dest)?.is_file()
                            && fs::read(&entry.dest)? == fs::read(backup)?)
                    }
                })()
                .map_err(|e| format!("recheck {}: {e}", entry.dest.display()))?;
                if !unchanged {
                    return Err(format!(
                        "refusing to replace modified entry {}",
                        entry.dest.display()
                    ));
                }
                fs::rename(&entry.staged, &entry.dest)
            } else if entry.symlink {
                fs::read_link(&entry.staged)
                    .and_then(|target| std::os::unix::fs::symlink(target, &entry.dest))
            } else {
                fs::hard_link(&entry.staged, &entry.dest)
            };
            result.map_err(|e| format!("publish {}: {e}", entry.dest.display()))?;
            self.published += 1;
        }
        Ok(())
    }

    fn rollback(&self) -> Result<(), String> {
        let mut errors = vec![];
        for entry in self.entries[..self.published].iter().rev() {
            let still_owned = if entry.symlink {
                matches!(fs::symlink_metadata(&entry.dest), Ok(meta) if meta.file_type().is_symlink())
                    && fs::read_link(&entry.dest).ok() == entry.published_link
            } else {
                matches!(fs::symlink_metadata(&entry.dest), Ok(meta) if meta.is_file())
                    && fs::read(&entry.dest).ok() == entry.published_contents
            };
            if !still_owned {
                errors.push(format!(
                    "{}: refusing to roll back a PATH entry changed after publication",
                    entry.dest.display()
                ));
                continue;
            }
            let result = match &entry.backup {
                Some(backup) => fs::rename(backup, &entry.dest),
                None => fs::remove_file(&entry.dest),
            };
            if let Err(err) = result {
                errors.push(format!("{}: {err}", entry.dest.display()));
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        }
    }
}

#[cfg(unix)]
fn with_rollback(error: String, rollback: Result<(), String>) -> String {
    match rollback {
        Ok(()) => error,
        Err(err) => format!("{error}; PATH rollback failed: {err}"),
    }
}

// ===========================================================================
// Detection helpers (shared with component_status.rs)
// ===========================================================================

/// An existing active marker is authoritative even if broken; falling back
/// to legacy binaries then would incorrectly certify a different release.
pub fn has_active_generation(home: &str) -> bool {
    let active = PathBuf::from(home)
        .join(DEFAULT_INSTALL_PREFIX)
        .join(ACTIVE_GENERATION);
    !matches!(fs::symlink_metadata(&active), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

pub fn resolve_install_bin_dir(home: &str) -> PathBuf {
    let root = PathBuf::from(home).join(DEFAULT_INSTALL_PREFIX);
    if has_active_generation(home) {
        let active = root.join(ACTIVE_GENERATION);
        fs::canonicalize(&active).unwrap_or(active).join("bin")
    } else {
        root.join("bin")
    }
}

/// Check if the llama-cli binary is functional at the expected install path.
///
/// This is the single detection contract used by both detection and verification.
/// Returns `true` only if the binary exists AND `llama-cli --help` succeeds.
pub fn is_llama_cli_functional(home: &str) -> bool {
    let bin_path = resolve_install_bin_dir(home).join(DETECTION_BINARY);
    if !bin_path.exists() {
        return false;
    }
    // Run via the env+lib helper: the shared libs live in a sibling lib/ dir
    // (not beside the binary), so the loader needs LD_LIBRARY_PATH=lib to find
    // libggml*.so; and ~/.mlstack_env must be sourced so the device filter
    // (iGPUs excluded) is honored. Without both, --help fails to load or
    // segfaults probing the APU → false "not installed".
    run_rocm_tool_with_env(
        home,
        bin_path.to_str().unwrap_or(""),
        &[DETECTION_SUBCOMMAND],
    )
    .map(|o| o.status.success())
    .unwrap_or(false)
}

/// Check if llama-cli is on PATH and functional.
///
/// Used as a fallback when the install-path check fails.
pub fn is_llama_cli_on_path() -> bool {
    std::process::Command::new(DETECTION_BINARY)
        .arg(DETECTION_SUBCOMMAND)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Check if partial artifacts exist (clone/build dirs) without a functional binary.
///
/// Returns `true` if artifacts exist but the binary is NOT functional.
/// Used to distinguish partial installs from complete ones.
pub fn has_partial_artifacts(home: &str) -> bool {
    let build_dir = PathBuf::from(DEFAULT_BUILD_DIR);
    let install_dir = PathBuf::from(home).join(DEFAULT_INSTALL_PREFIX);

    let artifacts_exist = build_dir.exists() || install_dir.exists();
    let binary_functional = is_llama_cli_functional(home);

    artifacts_exist && !binary_functional
}

/// Check if the installed llama-cli binary has ROCm/HIP linkage.
///
/// Verify that the installed binary has ROCm/HIP linkage and NOT CUDA linkage.
///
/// Uses `ldd` to check for:
/// - REQUIRED: `amdhip64` or `hipblas` or `libhip` (ROCm present)
/// - FORBIDDEN: `libcuda` or `libnvidia` or `libcudart` (CUDA contamination)
///
/// # Validation
///
/// - **VAL-GUARD-004**: Post-build linkage verification rejects CUDA-linked binaries
/// - **VAL-GUARD-005**: Post-build linkage verification requires ROCm linkage
fn verify_binary_linkage(binary_path: &Path) -> Result<(), String> {
    if !binary_path.exists() {
        return Err(format!(
            "Binary not found at {} — install may have failed",
            binary_path.display()
        ));
    }

    // The shared libs (libggml-hip.so, …) install to a sibling `lib/` dir, NOT
    // beside the binary in `bin/`. Without LD_LIBRARY_PATH pointing there, ldd
    // can't resolve them, so the ROCm linkage (amdhip64, pulled transitively via
    // libggml-hip.so) is invisible → false "CPU-only build". Build an
    // LD_LIBRARY_PATH covering the install lib/ + /opt/rocm/lib + the existing.
    let lib_dir = binary_path
        .parent()
        .and_then(|bin| bin.parent())
        .map(|prefix| prefix.join("lib"));
    let mut ld_parts: Vec<String> = Vec::new();
    if let Some(dir) = &lib_dir {
        ld_parts.push(dir.to_string_lossy().into_owned());
    }
    ld_parts.push("/opt/rocm/lib".to_string());
    if let Ok(existing) = std::env::var("LD_LIBRARY_PATH") {
        if !existing.trim().is_empty() {
            ld_parts.push(existing);
        }
    }
    let ld_path = ld_parts.join(":");

    // ldd a path with LD_LIBRARY_PATH set → (cuda_contaminated, has_rocm_link).
    let ldd_analyze = |path: &Path| -> Option<(bool, bool)> {
        let out = std::process::Command::new("ldd")
            .arg(path)
            .env("LD_LIBRARY_PATH", &ld_path)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout);
        let cuda = ["libcuda.so", "libnvidia", "libcudart"]
            .iter()
            .any(|m| s.contains(m));
        let rocm = s.contains("amdhip64") || s.contains("hipblas") || s.contains("libhip");
        Some((cuda, rocm))
    };

    // Check the binary AND the HIP backend lib. libggml-hip.so is what DIRECTLY
    // links amdhip64; with ggml's backend dispatcher, the executable's ldd may
    // not show it (the backend is dlopen'd at runtime), so verify both.
    let mut paths = vec![binary_path.to_path_buf()];
    if let Some(dir) = &lib_dir {
        paths.push(dir.join("libggml-hip.so"));
    }

    let mut any_rocm = false;
    for path in &paths {
        if !path.exists() {
            continue;
        }
        if let Some((cuda, rocm)) = ldd_analyze(path) {
            if cuda {
                return Err(format!(
                    "CUDA contamination detected: {} links against libcuda/cudart. \
                     The binary was built with CUDA instead of ROCm/HIP — check CMake.",
                    path.display()
                ));
            }
            if rocm {
                any_rocm = true;
            }
        }
    }

    if any_rocm {
        Ok(())
    } else {
        Err(format!(
            "ROCm/HIP linkage not found in {} (or its libggml-hip.so). The binary may \
             be a CPU-only build or was built without GPU acceleration. Expected linkage \
             to amdhip64 or hipblas.",
            binary_path.display()
        ))
    }
}

/// Check if NVIDIA CUDA toolkit artifacts are present on the system.
///
/// VAL-GUARD-002: detection is informational and never blocks HIP builds.
fn detect_cuda_toolkit_presence() -> Vec<String> {
    let mut found = Vec::new();
    let cuda_indicators = [
        ("nvcc", "NVIDIA CUDA compiler"),
        ("nvidia-smi", "NVIDIA system management interface"),
    ];

    for (binary, description) in cuda_indicators {
        if std::process::Command::new("which")
            .arg(binary)
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false)
        {
            found.push(format!("{} ({})", binary, description));
        }
    }

    if Path::new("/usr/local/cuda").exists() {
        found.push("/usr/local/cuda directory".to_string());
    }

    found
}

/// Validate generated CMake cache after configure.
///
/// VAL-GUARD-003: cache must confirm HIP ON, CUDA OFF, expected GPU targets.
fn validate_cmake_cache(cache_path: &Path, expected_gpu_targets: &str) -> Result<(), String> {
    let contents = fs::read_to_string(cache_path).map_err(|err| {
        format!(
            "failed to read CMake cache at {}: {}",
            cache_path.display(),
            err
        )
    })?;

    let mut hip_on = false;
    let mut cuda_off = false;
    let mut gpu_targets_seen = false;

    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }

        if trimmed == "GGML_HIP:BOOL=ON" {
            hip_on = true;
        } else if trimmed == "GGML_CUDA:BOOL=OFF" {
            cuda_off = true;
        } else if let Some(rest) = trimmed.strip_prefix("GPU_TARGETS:") {
            // CMake cache form is GPU_TARGETS:<TYPE>=<value>. The type depends
            // on how -D was passed and whether the project re-declares the var:
            // a typeless `-DGPU_TARGETS=...` lands as UNINITIALIZED, a typed one
            // as STRING. Match the value regardless of type (the prior
            // hard-coded ":STRING=" prefix rejected valid UNINITIALIZED entries).
            if let Some(eq) = rest.find('=') {
                let value = &rest[eq + 1..];
                gpu_targets_seen = true;
                if value != expected_gpu_targets {
                    return Err(format!(
                        "GPU_TARGETS mismatch in CMakeCache.txt: expected '{}', found '{}'",
                        expected_gpu_targets, value
                    ));
                }
            }
        }
    }

    if !hip_on {
        return Err("GGML_HIP is not ON in CMakeCache.txt; build is not using ROCm".to_string());
    }
    if !cuda_off {
        return Err("GGML_CUDA is not OFF in CMakeCache.txt; CUDA contamination risk".to_string());
    }
    if !gpu_targets_seen {
        return Err("GPU_TARGETS is missing from CMakeCache.txt".to_string());
    }

    Ok(())
}

// ===========================================================================
// Post-install verification (follow-up hardening)
// ===========================================================================

/// Result of stronger-than---help post-install verification.
#[derive(Debug, Clone, PartialEq)]
pub struct PostInstallVerification {
    /// Whether the basic --help check passed.
    pub help_check_passed: bool,
    /// Whether a stronger verification (llama-bench) was attempted.
    pub stronger_check_attempted: bool,
    /// Whether the stronger verification passed.
    pub stronger_check_passed: bool,
    /// Prefill tokens/second from llama-bench (if run).
    pub bench_prefill_tps: Option<f64>,
    /// Decode tokens/second from llama-bench (if run).
    pub bench_decode_tps: Option<f64>,
    /// Whether RDNA3 validation was attempted.
    pub rdna3_check_attempted: bool,
    /// Whether RDNA3 validation passed (is_rdna3 = YES).
    pub rdna3_is_valid: Option<bool>,
    /// WMMA throughput from rdna3_validation.
    pub rdna3_wmma_tps: Option<f64>,
    /// Whether the GPU is RDNA3.
    pub is_rdna3_device: Option<bool>,
    /// Whether WMMA is supported on the detected GPU.
    pub wmma_supported: Option<bool>,
    /// Path to the binary that was verified.
    pub verified_binary_path: String,
    /// Any human-readable summary of the verification.
    pub summary: String,
}

/// Verification model used for the llama-bench stronger check.
const VERIFICATION_MODEL_FILENAME: &str = "Qwen3-0.6B-Q4_0.gguf";

/// Locate a verification model for llama-bench. Searches the managed models dir
/// and (if still present) the cloned source tree. This model is NOT shipped in
/// the repo, so on a clean machine it returns None and the bench stronger-check
/// is skipped — the --help and ROCm-linkage checks remain authoritative.
fn find_verification_model(home: &str, clone_dir: &str) -> Option<PathBuf> {
    let candidates = [
        PathBuf::from(home)
            .join(".mlstack/models")
            .join(VERIFICATION_MODEL_FILENAME),
        PathBuf::from(clone_dir)
            .join("models")
            .join(VERIFICATION_MODEL_FILENAME),
    ];
    candidates.into_iter().find(|p| p.is_file() && is_gguf(p))
}

/// Hugging Face source for the verification model (official ggml-org GGUF repo).
/// Q4_0 quant (~430 MB) — small so the download is fast; llama-bench takes the
/// model path as an argument so any GGUF works. NOTE: the repo filename is
/// lowercase (`Qwen3-0.6B-Q4_0.gguf`); HF is case-sensitive, so the casing here
/// must match exactly or the download 404s (the prior `F16.gguf` always 404'd).
const VERIFICATION_MODEL_URL: &str =
    "https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf";

/// Ensure a verification model exists for the llama-bench stronger check.
/// Returns an already-present model if one is found, else downloads the small
/// F16 gguf from Hugging Face into `~/.mlstack/models/`. Returns `None` only if
/// the download fails or the result is not a valid GGUF (so a HF error page can
/// never masquerade as a model). When `None`, the bench check is SKIPPED, not
/// failed — the `--help` + ROCm-linkage checks remain authoritative.
fn ensure_verification_model(home: &str, clone_dir: &str) -> Option<PathBuf> {
    if let Some(p) = find_verification_model(home, clone_dir) {
        return Some(p);
    }
    ensure_default_gguf_model(home)
}

/// Ensure the canonical verification/benchmark GGUF model exists at
/// `~/.mlstack/models/<FILENAME>`, downloading it from the canonical URL if
/// absent. Shared by the llama.cpp installer verification AND the benchmark
/// runner so there is one download path and one model URL. Validates with
/// `is_gguf` and removes any corrupt/error file left behind. `curl -s` keeps
/// it silent so it does not corrupt the TUI's alternate screen.
pub fn ensure_default_gguf_model(home: &str) -> Option<PathBuf> {
    let dest = PathBuf::from(home)
        .join(".mlstack")
        .join("models")
        .join(VERIFICATION_MODEL_FILENAME);
    if dest.exists() && is_gguf(&dest) {
        return Some(dest);
    }
    let _ = fs::create_dir_all(dest.parent().unwrap_or(Path::new(".")));
    let ok = std::process::Command::new("curl")
        .args(["-fLs", "--connect-timeout", "20", "--max-time", "600", "--retry", "2", "-o"])
        .arg(&dest)
        .arg(VERIFICATION_MODEL_URL)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if ok && dest.exists() && is_gguf(&dest) {
        Some(dest)
    } else {
        let _ = fs::remove_file(&dest); // don't leave a corrupt/error file behind
        None
    }
}

/// True if `path` begins with the GGUF magic ("GGUF" = 0x47 47 55 46).
fn is_gguf(path: &Path) -> bool {
    let mut buf = [0u8; 4];
    fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut buf))
        .is_ok()
        && buf == *b"GGUF"
}

/// Performs stronger-than---help post-install verification on the installed binary.
///
/// Runs from the installed path (VAL-CROSS-009, VAL-CROSS-011).
/// Attempts llama-bench with a small model for VAL-CROSS-010.
/// Runs rdna3_validation if available for RDNA3 proof (VAL-CROSS-011).
/// Run a ROCm tool (llama-cli / llama-bench / rdna3_validation) with
/// `~/.mlstack_env` sourced so the device filter (ROCR/HIP_VISIBLE_DEVICES —
/// iGPUs excluded) is honored. Without this, a tool launched from an unsourced
/// shell enumerates every ROCm device including integrated GPUs, which crashes
/// when probing them. Args are shell-quoted (model paths may contain spaces).
fn run_rocm_tool_with_env(
    home: &str,
    program: &str,
    args: &[&str],
) -> std::io::Result<std::process::Output> {
    let env_file = format!("{}/.mlstack_env", home);
    // The tool's shared libs (libggml*.so) install to a sibling `lib/` dir
    // (bin/../lib), NOT beside the binary. Without LD_LIBRARY_PATH pointing
    // there, the loader can't find them and `llama-cli --help` / `llama-bench`
    // fail to even start — false verification failures. Add the sibling lib/.
    let lib_export = Path::new(program)
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.join("lib"))
        .filter(|d| d.exists())
        .map(|d| {
            // Single-quote-escape the lib dir: it derives from `home` and is
            // interpolated into a `bash -c` script, so a home dir containing a
            // `'` (or other shell-special char) would break the command. Same
            // escaping strategy already used for args below.
            let escaped = shell_single_quote(&d.display().to_string());
            format!("export LD_LIBRARY_PATH={}:$LD_LIBRARY_PATH\n", escaped)
        })
        .unwrap_or_default();
    let generation_root = Path::new(program)
        .parent()
        .and_then(Path::parent)
        .filter(|root| {
            let marker = root.join(VERIFIED_VISIBILITY_FILENAME);
            marker.exists() || fs::symlink_metadata(&marker).is_ok()
        });
    let generation_visibility = generation_root
        .map(|root| {
            format!(
                "LLAMA_HOME={}; export LLAMA_HOME\n{}",
                shell_single_quote(&root.display().to_string()),
                verified_subset_visibility_shell()
            )
        })
        .unwrap_or_default();
    // Single-quote every home-derived path interpolated into the bash script
    // (env_file, program) — they all come from `home`, so a home containing a
    // `'` would otherwise break the `source`/`exec` and produce a spurious
    // verification failure (and a static-analysis command-injection flag).
    let mut script = format!(
        "{}\n{}{}exec {}",
        llama_visibility_mask_shell(&shell_single_quote(&env_file)),
        generation_visibility,
        lib_export,
        shell_single_quote(program)
    );
    for a in args {
        script.push_str(&format!(" {}", shell_single_quote(a)));
    }
    let seconds = if args == [DETECTION_SUBCOMMAND] {
        "30"
    } else {
        "180"
    };
    std::process::Command::new("timeout")
        .args(["--kill-after=10", seconds, "bash", "-c"])
        .arg(script)
        .output()
}

/// Source the managed visibility defaults while preserving operator intent.
/// Both the public launcher and the installer verifier use this exact policy.
fn llama_visibility_mask_shell(quoted_env_file: &str) -> String {
    format!(
        "_had_rocr=${{ROCR_VISIBLE_DEVICES+x}}; _saved_rocr=${{ROCR_VISIBLE_DEVICES-}}\n\
         _had_hip=${{HIP_VISIBLE_DEVICES+x}}; _saved_hip=${{HIP_VISIBLE_DEVICES-}}\n\
         _had_cuda=${{CUDA_VISIBLE_DEVICES+x}}; _saved_cuda=${{CUDA_VISIBLE_DEVICES-}}\n\
         _had_any_visibility=\n\
         [ -n \"$_had_rocr\" ] || [ -n \"$_had_hip\" ] || [ -n \"$_had_cuda\" ] && _had_any_visibility=1\n\
         if [ -f {quoted_env_file} ]; then . {quoted_env_file}; fi\n\
         if [ -n \"$_had_any_visibility\" ]; then\n\
             if [ -n \"$_had_rocr\" ]; then ROCR_VISIBLE_DEVICES=\"$_saved_rocr\"; export ROCR_VISIBLE_DEVICES; else unset ROCR_VISIBLE_DEVICES; fi\n\
             if [ -n \"$_had_hip\" ]; then HIP_VISIBLE_DEVICES=\"$_saved_hip\"; export HIP_VISIBLE_DEVICES; else unset HIP_VISIBLE_DEVICES; fi\n\
             if [ -n \"$_had_cuda\" ]; then CUDA_VISIBLE_DEVICES=\"$_saved_cuda\"; export CUDA_VISIBLE_DEVICES; else unset CUDA_VISIBLE_DEVICES; fi\n\
         fi\n\
         _mask_present=0; _mask_nonempty=0\n\
         for _name in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; do\n\
             eval \"_is_set=\\${{$_name+x}}; _value=\\${{$_name-}}\"\n\
             if [ \"$_is_set\" = x ]; then _mask_present=1; [ -n \"$_value\" ] && _mask_nonempty=1; fi\n\
         done\n\
         if [ \"$_mask_present\" = 1 ] && [ \"$_mask_nonempty\" = 0 ]; then\n\
             echo \"[llama-serve] all explicit GPU visibility masks are empty; refusing unfiltered GPU selection\" >&2\n\
             exit 125\n\
         fi\n"
    )
}

/// Keep a mixed-host, subset-verified generation from silently widening when
/// launched later. The persisted value is a canonical UUID-only ROCR mask.
/// Relative HIP/CUDA aliases are refused here because their numeric positions
/// would otherwise be reinterpreted after narrowing the ROCr-visible set.
fn verified_subset_visibility_shell() -> String {
    let mut script = String::new();
    script.push_str("if [ -e \"$LLAMA_HOME/");
    script.push_str(VERIFIED_VISIBILITY_FILENAME);
    script.push_str("\" ] || [ -L \"$LLAMA_HOME/");
    script.push_str(VERIFIED_VISIBILITY_FILENAME);
    script.push_str("\" ]; then\n");
    script.push_str(
        r#"
         _visibility_file="$LLAMA_HOME/REPLACE_FILENAME"
         _verified_rocr=
         IFS= read -r _verified_rocr < "$_visibility_file" || { echo "[llama-serve] restricted GPU visibility data is missing or unreadable" >&2; exit 125; }
         case "$_verified_rocr" in GPU-*) ;; *) echo "[llama-serve] invalid restricted GPU visibility data" >&2; exit 125 ;; esac
         case "$_verified_rocr" in *[!A-Za-z0-9,-]*|*,|,*|*,,*) echo "[llama-serve] invalid restricted GPU visibility data" >&2; exit 125 ;; esac
         _saved_ifs=$IFS; set -f; IFS=,; _seen=,
         for _uuid in $_verified_rocr; do
             case "$_uuid" in GPU-?*) ;; *) echo "[llama-serve] invalid restricted GPU UUID" >&2; exit 125 ;; esac
             case "$_uuid" in GPU-*[!A-Fa-f0-9]*) echo "[llama-serve] invalid restricted GPU UUID" >&2; exit 125 ;; esac
             case "$_seen" in *",$_uuid,"*) echo "[llama-serve] duplicate restricted GPU UUID" >&2; exit 125 ;; esac
             _seen=$_seen$_uuid,
         done
         IFS=$_saved_ifs; set +f
         if [ -n "$_had_rocr$_had_hip$_had_cuda" ]; then
             if [ -z "$_had_rocr" ] || [ "$_saved_rocr" != "$_verified_rocr" ]; then
                 echo "[llama-serve] restricted llama.cpp generation requires an explicit ROCR_VISIBLE_DEVICES UUID selection matching its verified ROCr set" >&2
                 exit 125
             fi
             if [ -n "$_had_hip" ] && [ "$_saved_hip" != "$_verified_rocr" ]; then
                 echo "[llama-serve] restricted llama.cpp generation requires HIP_VISIBLE_DEVICES to be unset or match its verified ROCr UUID set" >&2
                 exit 125
             fi
             if [ -n "$_had_cuda" ] && [ "$_saved_cuda" != "$_verified_rocr" ]; then
                 echo "[llama-serve] restricted llama.cpp generation requires CUDA_VISIBLE_DEVICES to be unset or match its verified ROCr UUID set" >&2
                 exit 125
             fi
         fi
         # When there is no process override, ignore potentially broader
         # generated defaults sourced from .mlstack_env and enforce the
         # generation's stable upper bound. A process override, if present,
         # was already checked as a complete inherited mask above.
         ROCR_VISIBLE_DEVICES=$_verified_rocr; export ROCR_VISIBLE_DEVICES
         if [ -n "$_had_rocr$_had_hip$_had_cuda" ]; then
             if [ -n "$_had_hip" ]; then HIP_VISIBLE_DEVICES=$_saved_hip; export HIP_VISIBLE_DEVICES; else unset HIP_VISIBLE_DEVICES; fi
             if [ -n "$_had_cuda" ]; then CUDA_VISIBLE_DEVICES=$_saved_cuda; export CUDA_VISIBLE_DEVICES; else unset CUDA_VISIBLE_DEVICES; fi
         else
             unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
         fi
         "#,
    );
    script = script.replace("REPLACE_FILENAME", VERIFIED_VISIBILITY_FILENAME);
    script.push_str("fi\n");
    script
}

fn validate_verified_rocr_mask(mask: &str) -> Result<(), String> {
    let mut seen = std::collections::HashSet::new();
    for token in mask.split(',') {
        let Some(hex) = token.strip_prefix("GPU-") else {
            return Err("verified restricted ROCr mask must contain UUID tokens only".into());
        };
        if hex.is_empty() || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err("verified restricted ROCr mask contains a malformed GPU UUID".into());
        }
        if !seen.insert(token) {
            return Err("verified restricted ROCr mask contains a duplicate GPU UUID".into());
        }
    }
    if seen.is_empty() {
        return Err("verified restricted ROCr mask cannot be empty".into());
    }
    Ok(())
}

/// Wrap `s` in POSIX single quotes, escaping any embedded single quote via the
/// standard `'\''` sequence. Used for values interpolated into `bash -c`
/// scripts so a value containing shell-special characters (notably `'` in a
/// home-directory path) cannot break or inject into the script.
fn shell_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

pub fn verify_installed_binary(home: &str, fork_dir: &str) -> PostInstallVerification {
    verify_binary_from_bin(home, fork_dir, &resolve_install_bin_dir(home), false)
}

fn verify_binary_from_bin(
    home: &str,
    fork_dir: &str,
    bin_dir: &Path,
    help_already_passed: bool,
) -> PostInstallVerification {
    let cli_path = bin_dir.join(DETECTION_BINARY);
    let bench_path = bin_dir.join("llama-bench");
    let rdna3_path = bin_dir.join("rdna3_validation");

    let mut result = PostInstallVerification {
        help_check_passed: help_already_passed,
        stronger_check_attempted: false,
        stronger_check_passed: false,
        bench_prefill_tps: None,
        bench_decode_tps: None,
        rdna3_check_attempted: false,
        rdna3_is_valid: None,
        rdna3_wmma_tps: None,
        is_rdna3_device: None,
        wmma_supported: None,
        verified_binary_path: cli_path.display().to_string(),
        summary: String::new(),
    };

    // ── Step 1: Basic --help check ──────────────────────────────────
    if !help_already_passed && cli_path.exists() {
        match run_rocm_tool_with_env(
            home,
            cli_path.to_str().unwrap_or(""),
            &[DETECTION_SUBCOMMAND],
        ) {
            Ok(out) => {
                result.help_check_passed = out.status.success();
            }
            Err(_) => {
                result.help_check_passed = false;
            }
        }
    }

    // ── Step 2: Stronger check via llama-bench (if available) ──────
    if bench_path.exists() {
        // ensure_verification_model downloads the small F16 gguf from HF on
        // demand. Only mark the stronger check "attempted" when we actually
        // obtain a model — otherwise the bench is SKIPPED (not FAILED), so a
        // missing/offline model never blocks install success.
        if let Some(model_path) = ensure_verification_model(home, fork_dir) {
            result.stronger_check_attempted = true;
            let model_str = model_path.to_str().unwrap_or("");
            let bench_args: [&str; 8] = ["-m", model_str, "-p", "128", "-n", "32", "-ngl", "33"];
            if let Ok(out) =
                run_rocm_tool_with_env(home, bench_path.to_str().unwrap_or(""), &bench_args)
            {
                if out.status.success() {
                    result.stronger_check_passed = true;
                    // Parse prefill and decode t/s from output
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    for line in stdout.lines() {
                        if line.contains("pp128") {
                            // Extract the t/s value (last numeric column)
                            if let Some(tps) = parse_bench_tps(line) {
                                result.bench_prefill_tps = Some(tps);
                            }
                        } else if line.contains("tg32") {
                            if let Some(tps) = parse_bench_tps(line) {
                                result.bench_decode_tps = Some(tps);
                            }
                        }
                    }
                }
            }
        }
    }

    // ── Step 3: RDNA3 proof (if available) ─────────────────────────
    if rdna3_path.exists() {
        result.rdna3_check_attempted = true;
        if let Ok(out) = run_rocm_tool_with_env(home, rdna3_path.to_str().unwrap_or(""), &[]) {
            if out.status.success() {
                let stdout = String::from_utf8_lossy(&out.stdout);
                result.is_rdna3_device = Some(stdout.contains("Is RDNA3: YES"));
                result.wmma_supported = Some(stdout.contains("WMMA Supported: YES"));
                result.rdna3_is_valid = result.is_rdna3_device;

                // Extract WMMA throughput
                for line in stdout.lines() {
                    if line.starts_with("WMMA Throughput:") {
                        if let Some(val) = line.split_whitespace().nth(2) {
                            if let Ok(tps) = val.parse::<f64>() {
                                result.rdna3_wmma_tps = Some(tps);
                            }
                        }
                    }
                }
            }
        }
    }

    // ── Build summary ──────────────────────────────────────────────
    let mut parts: Vec<String> = vec![];
    if result.help_check_passed {
        parts.push("basic check PASSED".to_string());
    } else {
        parts.push("basic check FAILED".to_string());
    }
    if result.stronger_check_attempted {
        if result.stronger_check_passed {
            parts.push(format!(
                "llama-bench PASSED (prefill={:.0} t/s, decode={:.0} t/s)",
                result.bench_prefill_tps.unwrap_or(0.0),
                result.bench_decode_tps.unwrap_or(0.0)
            ));
        } else {
            parts.push("llama-bench FAILED".to_string());
        }
    } else {
        parts.push("llama-bench SKIPPED (binary unavailable)".to_string());
    }
    if result.rdna3_check_attempted {
        if result.rdna3_is_valid.unwrap_or(false) {
            parts.push(format!(
                "RDNA3 proof PASSED (WMMA={:.0} t/s)",
                result.rdna3_wmma_tps.unwrap_or(0.0)
            ));
        } else {
            parts.push("RDNA3 proof: not an RDNA3 device".to_string());
        }
    } else {
        parts.push("RDNA3 proof SKIPPED (rdna3_validation unavailable)".to_string());
    }

    result.summary = parts.join("; ");
    result
}

/// Parse tokens/second from a llama-bench output line.
/// Lines look like: `| qwen3 0.6B F16 | 1.11 GiB | 596.05 M | ROCm | 33 | pp128 | 6254.94 ± 1534.82 |`
fn parse_bench_tps(line: &str) -> Option<f64> {
    let parts: Vec<&str> = line.split('|').collect();
    if parts.len() >= 8 {
        let tps_cell = parts[7].trim();
        // Extract the number before any ±
        tps_cell
            .split('±')
            .next()
            .and_then(|s| s.trim().parse::<f64>().ok())
    } else {
        None
    }
}

/// Return an actionable refusal when a source build's configured channel
/// does not target the exact detected architecture. This deliberately does
/// not gate prebuilt assets: those are selected separately from the release
/// manifest by their declared architecture.
fn source_build_target_error(gpu_arch: &str, channel: &str) -> Option<String> {
    if gpu_arch.trim().is_empty() {
        return Some(
            "Cannot install llama.cpp without a concrete GPU architecture. Detect or explicitly select the GPU target before installing; the pinned public prebuilt is verified only for gfx1100 and gfx1101."
                .into(),
        );
    }
    let parsed_channel = RocmChannel::parse_channel(channel);
    let targets = HipArchs::from_gpu_arch(gpu_arch).gpu_targets_for_channel(parsed_channel.label());
    let contains_exact_arch = targets.split(';').any(|target| target == gpu_arch);
    if contains_exact_arch {
        None
    } else {
        let targets_display = if targets.is_empty() { "<none>" } else { &targets };
        Some(format!(
            "Cannot source-build llama.cpp for GPU target {gpu_arch} with ROCm channel '{channel}' (effective channel '{}'): its CMake GPU_TARGETS are {targets_display}, which do not include the exact selected target. Choose a channel whose source-build target list includes {gpu_arch}, or use a verified matching prebuilt asset.",
            parsed_channel.label()
        ))
    }
}

/// Ensure a source build's channel covers every detected dGPU that the launcher
/// may expose, not just the primary GPU selected in GPU_ARCH.
pub(crate) fn source_build_inventory_target_error(
    gpu_arch: &str,
    channel: &str,
    detected_arches: &[Option<&str>],
) -> Option<String> {
    if let Some(error) = source_build_target_error(gpu_arch, channel) {
        return Some(error);
    }
    let parsed_channel = RocmChannel::parse_channel(channel);
    let targets = HipArchs::from_gpu_arch(gpu_arch).gpu_targets_for_channel(parsed_channel.label());
    for architecture in detected_arches {
        let Some(architecture) = architecture.map(str::trim).filter(|arch| !arch.is_empty()) else {
            return Some(format!(
                "Cannot source-build llama.cpp for the detected GPU set: at least one discrete GPU has no resolved gfx architecture (selected {gpu_arch}, ROCm channel '{}', GPU_TARGETS {targets}). Resolve every dGPU architecture before installing.",
                parsed_channel.label()
            ));
        };
        if !targets.split(';').any(|target| target == architecture) {
            return Some(format!(
                "Cannot source-build llama.cpp for the detected GPU set: dGPU architecture {architecture} is not in ROCm channel '{}' GPU_TARGETS {targets} (selected GPU_ARCH {gpu_arch}). Choose a channel whose source targets cover every detected adapter.",
                parsed_channel.label()
            ));
        }
    }
    None
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_in_place_upgrade_when_any_managed_binary_exists() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let inst = LlamaCppInstaller::with_defaults();
        let bin = inst.config.install_bin_dir(home);
        fs::create_dir_all(&bin).unwrap();
        fs::write(bin.join("llama-server"), b"old-server").unwrap();

        let error = inst
            .ensure_install_prefix_is_safe_to_write(home)
            .unwrap_err();
        assert!(error.contains("refusing in-place llama.cpp upgrade"));
        assert_eq!(fs::read(bin.join("llama-server")).unwrap(), b"old-server");
    }

    #[test]
    fn permits_initial_install_into_empty_managed_prefix() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let inst = LlamaCppInstaller::with_defaults();
        fs::create_dir_all(inst.config.install_bin_dir(home)).unwrap();
        assert!(inst.ensure_install_prefix_is_safe_to_write(home).is_ok());
    }

    #[cfg(unix)]
    fn fake_server(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        fs::write(path, "#!/bin/sh\n[ \"$1\" = --help ]\n").unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[test]
    fn source_build_target_gate_requires_exact_channel_target() {
        for (arch, channel) in [("gfx1200", "stable"), ("gfx1100", "legacy"), ("gfx1200", "legacy")] {
            let error = source_build_target_error(arch, channel).unwrap();
            assert!(error.contains(arch), "{error}");
            assert!(error.contains(channel), "{error}");
            assert!(error.contains("GPU_TARGETS"), "{error}");
            assert!(error.contains("verified matching prebuilt"), "{error}");
        }

        for (arch, channel) in [
            ("gfx1030", "legacy"),
            ("gfx1100", "stable"),
            ("gfx1101", "stable"),
            ("gfx1200", "latest"),
        ] {
            assert_eq!(source_build_target_error(arch, channel), None);
        }
    }

    #[test]
    fn exact_manifest_prebuilt_remains_available_when_source_channel_lacks_target() {
        let tmp = tempfile::tempdir().unwrap();
        let installer = LlamaCppInstaller::new(LlamaCppConfig {
            gpu_arch: "gfx1200".into(),
            channel: "stable".into(),
            ..Default::default()
        });
        let manifest = ReleaseManifest {
            version: "v1.2.3".into(),
            archs: ReleaseArchs {
                gfx1030: ReleaseAsset { url: "https://example.invalid/gfx1030".into(), sha256: "a".into() },
                gfx1100: ReleaseAsset { url: "https://example.invalid/gfx1100".into(), sha256: "b".into() },
                gfx1200: ReleaseAsset { url: "https://example.invalid/gfx1200".into(), sha256: "c".into() },
            },
        };

        assert!(source_build_target_error("gfx1200", "stable").is_some());
        assert!(matches!(
            installer.resolve_install_strategy(tmp.path().to_str().unwrap(), Some(&manifest)),
            InstallStrategy::Prebuilt(PrebuiltInstallPlan { arch, url, .. })
                if arch == "gfx1200" && url == "https://example.invalid/gfx1200"
        ));
    }

    #[test]
    fn refused_source_build_does_not_touch_existing_generation_or_start_build() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let inst = LlamaCppInstaller::new(LlamaCppConfig {
            gpu_arch: "gfx1200".into(),
            channel: "stable".into(),
            build_dir: Some(tmp.path().join("must-not-exist").to_string_lossy().into_owned()),
            ..Default::default()
        });
        let active_generation = inst.config.install_prefix_path(home).join("active");
        fs::create_dir_all(&active_generation).unwrap();
        fs::write(active_generation.join("sentinel"), b"keep active generation").unwrap();

        let error = inst.run_source_install(home).unwrap_err();
        assert!(error.contains("gfx1200"));
        assert!(error.contains("stable"));
        assert_eq!(fs::read(active_generation.join("sentinel")).unwrap(), b"keep active generation");
        assert!(!tmp.path().join("must-not-exist").exists());
    }

    #[test]
    fn test_hip_archs_from_gpu_arch() {
        assert_eq!(HipArchs::from_gpu_arch("gfx1030"), HipArchs::Gfx1030);
        assert_eq!(HipArchs::from_gpu_arch("gfx1100"), HipArchs::Gfx1100);
        assert_eq!(HipArchs::from_gpu_arch("gfx1101"), HipArchs::Gfx1100);
        assert_eq!(HipArchs::from_gpu_arch("gfx1200"), HipArchs::Gfx1200);
        assert_eq!(HipArchs::from_gpu_arch("gfx1201"), HipArchs::Default);
        assert_eq!(HipArchs::from_gpu_arch("gfx1102"), HipArchs::Default);
        assert_eq!(HipArchs::from_gpu_arch("gfx1031"), HipArchs::Default);
        assert_eq!(HipArchs::from_gpu_arch("gfx000"), HipArchs::Default);
        assert_eq!(HipArchs::from_gpu_arch("unknown"), HipArchs::Default);
    }

    #[test]
    fn test_gpu_targets_legacy_channel() {
        // Legacy channel always returns gfx1030 regardless of detected GPU
        assert_eq!(
            HipArchs::Gfx1100.gpu_targets_for_channel("legacy"),
            "gfx1030"
        );
        assert_eq!(
            HipArchs::Gfx1200.gpu_targets_for_channel("legacy"),
            "gfx1030"
        );
        assert_eq!(
            HipArchs::Gfx1030.gpu_targets_for_channel("legacy"),
            "gfx1030"
        );
        assert_eq!(
            HipArchs::Default.gpu_targets_for_channel("legacy"),
            ""
        );
    }

    #[test]
    fn test_gpu_targets_stable_channel() {
        assert_eq!(
            HipArchs::Gfx1030.gpu_targets_for_channel("stable"),
            "gfx1030"
        );
        assert_eq!(
            HipArchs::Gfx1100.gpu_targets_for_channel("stable"),
            "gfx1030;gfx1100;gfx1101"
        );
        // RDNA4 on stable degrades to RDNA2+RDNA3 (no gfx1200)
        assert_eq!(
            HipArchs::Gfx1200.gpu_targets_for_channel("stable"),
            "gfx1030;gfx1100;gfx1101"
        );
        assert_eq!(
            HipArchs::Default.gpu_targets_for_channel("stable"),
            ""
        );
    }

    #[test]
    fn test_gpu_targets_latest_channel() {
        assert_eq!(
            HipArchs::Gfx1030.gpu_targets_for_channel("latest"),
            "gfx1030"
        );
        assert_eq!(
            HipArchs::Gfx1100.gpu_targets_for_channel("latest"),
            "gfx1030;gfx1100;gfx1101"
        );
        assert_eq!(
            HipArchs::Gfx1200.gpu_targets_for_channel("latest"),
            "gfx1030;gfx1100;gfx1101;gfx1200"
        );
    }

    #[test]
    fn test_rocm_channel_wmma_fa() {
        assert!(!RocmChannel::parse_channel("legacy").enable_wmma_fa());
        assert!(RocmChannel::parse_channel("stable").enable_wmma_fa());
        assert!(RocmChannel::parse_channel("latest").enable_wmma_fa());
    }

    #[test]
    fn test_cmake_flags_legacy() {
        let config = LlamaCppConfig {
            gpu_arch: "gfx1100".to_string(),
            channel: "legacy".to_string(),
            ..Default::default()
        };
        let installer = LlamaCppInstaller::new(config);
        let flags = installer.cmake_flags();

        assert!(flags.contains(&"-DGGML_HIP=ON".to_string()));
        assert!(flags.contains(&"-DGPU_TARGETS=gfx1030".to_string()));
        // Legacy should NOT have WMMA FA enabled
        assert!(!flags.iter().any(|f| f.contains("RDNA3_PROBES")));
        assert!(!flags.iter().any(|f| f.contains("ROCWMMA_FATTN")));
    }

    #[test]
    fn test_cmake_flags_always_disable_non_rocm_backends() {
        // VAL-GUARD-001: every channel must explicitly disable non-ROCm backends.
        for channel in ["legacy", "stable", "latest"] {
            let config = LlamaCppConfig {
                gpu_arch: "gfx1100".to_string(),
                channel: channel.to_string(),
                ..Default::default()
            };
            let installer = LlamaCppInstaller::new(config);
            let flags = installer.cmake_flags();

            assert!(
                flags.contains(&"-DGGML_CUDA=OFF".to_string()),
                "channel {channel} must set GGML_CUDA=OFF"
            );
            assert!(
                flags.contains(&"-DGGML_VULKAN=OFF".to_string()),
                "channel {channel} must set GGML_VULKAN=OFF"
            );
            assert!(
                flags.contains(&"-DGGML_METAL=OFF".to_string()),
                "channel {channel} must set GGML_METAL=OFF"
            );
        }
    }

    #[test]
    fn test_cmake_flags_stable() {
        let config = LlamaCppConfig {
            gpu_arch: "gfx1100".to_string(),
            channel: "stable".to_string(),
            ..Default::default()
        };
        let installer = LlamaCppInstaller::new(config);
        let flags = installer.cmake_flags();

        assert!(flags.contains(&"-DGGML_HIP=ON".to_string()));
        assert!(flags.contains(&"-DGPU_TARGETS=gfx1030;gfx1100;gfx1101".to_string()));
        assert!(flags.contains(&"-DGGML_HIP_RDNA3_PROBES=OFF".to_string()));
        assert!(flags.contains(&"-DGGML_HIP_ROCWMMA_FATTN=ON".to_string()));
    }

    #[test]
    fn test_cmake_flags_latest_with_rdna4() {
        let config = LlamaCppConfig {
            gpu_arch: "gfx1200".to_string(),
            channel: "latest".to_string(),
            ..Default::default()
        };
        let installer = LlamaCppInstaller::new(config);
        let flags = installer.cmake_flags();

        assert!(flags.contains(&"-DGGML_HIP=ON".to_string()));
        assert!(flags.contains(&"-DGPU_TARGETS=gfx1030;gfx1100;gfx1101;gfx1200".to_string()));
        assert!(flags.contains(&"-DGGML_HIP_RDNA3_PROBES=OFF".to_string()));
        assert!(flags.contains(&"-DGGML_HIP_ROCWMMA_FATTN=ON".to_string()));
    }

    #[test]
    fn test_rocm_channel_rdna3_gating() {
        let legacy = LlamaCppInstaller::new(LlamaCppConfig {
            gpu_arch: "gfx1100".to_string(),
            channel: "legacy".to_string(),
            ..Default::default()
        });
        let stable = LlamaCppInstaller::new(LlamaCppConfig {
            gpu_arch: "gfx1100".to_string(),
            channel: "stable".to_string(),
            ..Default::default()
        });
        let latest = LlamaCppInstaller::new(LlamaCppConfig {
            gpu_arch: "gfx1100".to_string(),
            channel: "latest".to_string(),
            ..Default::default()
        });

        let legacy_flags = legacy.cmake_flags();
        let stable_flags = stable.cmake_flags();
        let latest_flags = latest.cmake_flags();

        assert!(!legacy_flags
            .iter()
            .any(|flag| flag.contains("RDNA3_PROBES") || flag.contains("ROCWMMA_FATTN")));
        assert!(stable_flags.contains(&"-DGGML_HIP_RDNA3_PROBES=OFF".to_string()));
        assert!(stable_flags.contains(&"-DGGML_HIP_ROCWMMA_FATTN=ON".to_string()));
        assert!(latest_flags.contains(&"-DGGML_HIP_RDNA3_PROBES=OFF".to_string()));
        assert!(latest_flags.contains(&"-DGGML_HIP_ROCWMMA_FATTN=ON".to_string()));
    }

    #[test]
    fn test_cmake_flags_unknown_gpu_conservative() {
        let config = LlamaCppConfig {
            gpu_arch: "unknown".to_string(),
            channel: "latest".to_string(),
            ..Default::default()
        };
        let installer = LlamaCppInstaller::new(config);
        let flags = installer.cmake_flags();

        // Unknown hardware must not compile for a different GPU target.
        assert!(flags.contains(&"-DGPU_TARGETS=".to_string()));
        assert_eq!(installer.expected_gpu_targets(), "");
    }

    #[test]
    fn unsupported_source_architecture_fails_before_network_or_build_commands() {
        let installer = LlamaCppInstaller::new(LlamaCppConfig {
            gpu_arch: "gfx90a".into(),
            ..Default::default()
        });
        let commands = installer.build_commands("/tmp/test-home");
        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].program, "sh");
        assert!(commands[0].args[1].contains("Cannot source-build llama.cpp for GPU target gfx90a"));
        assert!(commands[0].args[1].contains("do not include the exact selected target"));
        assert!(!commands[0].args[1].contains("git clone"));
    }

    #[test]
    fn test_detect_cuda_toolkit_presence_no_panic() {
        // VAL-GUARD-002: detection must be safe whether CUDA exists or not.
        let result = detect_cuda_toolkit_presence();
        assert!(result.len() <= 3);
    }

    #[test]
    fn test_validate_cmake_cache_accepts_rocm_only_config() {
        // VAL-GUARD-003: valid cache confirms HIP ON, CUDA OFF, expected GPU targets.
        let temp = tempfile::NamedTempFile::new().unwrap();
        fs::write(
            temp.path(),
            "GGML_HIP:BOOL=ON\nGGML_CUDA:BOOL=OFF\nGPU_TARGETS:STRING=gfx1030;gfx1100;gfx1101\n",
        )
        .unwrap();

        assert!(validate_cmake_cache(temp.path(), "gfx1030;gfx1100;gfx1101").is_ok());
    }

    #[test]
    fn test_validate_cmake_cache_accepts_uninitialized_gpu_targets() {
        // Regression: a typeless `-DGPU_TARGETS=...` is stored by CMake as
        // GPU_TARGETS:UNINITIALIZED=..., not :STRING=. The validator must accept
        // the value regardless of cache type (the prior hard-coded ":STRING="
        // prefix rejected this valid configure and broke every source build).
        let temp = tempfile::NamedTempFile::new().unwrap();
        fs::write(
            temp.path(),
            "GGML_HIP:BOOL=ON\nGGML_CUDA:BOOL=OFF\nGPU_TARGETS:UNINITIALIZED=gfx1030;gfx1100;gfx1101\n",
        )
        .unwrap();

        assert!(validate_cmake_cache(temp.path(), "gfx1030;gfx1100;gfx1101").is_ok());
    }

    #[test]
    fn test_validate_cmake_cache_rejects_cuda_on() {
        // VAL-GUARD-003: CUDA ON is contamination risk.
        let temp = tempfile::NamedTempFile::new().unwrap();
        fs::write(
            temp.path(),
            "GGML_HIP:BOOL=ON\nGGML_CUDA:BOOL=ON\nGPU_TARGETS:STRING=gfx1030\n",
        )
        .unwrap();

        let err = validate_cmake_cache(temp.path(), "gfx1030").unwrap_err();
        assert!(err.contains("GGML_CUDA is not OFF"));
    }

    #[test]
    fn test_validate_cmake_cache_rejects_gpu_target_mismatch() {
        // VAL-GUARD-003: GPU_TARGETS must match channel policy exactly.
        let temp = tempfile::NamedTempFile::new().unwrap();
        fs::write(
            temp.path(),
            "GGML_HIP:BOOL=ON\nGGML_CUDA:BOOL=OFF\nGPU_TARGETS:STRING=gfx1030\n",
        )
        .unwrap();

        let err = validate_cmake_cache(temp.path(), "gfx1030;gfx1100;gfx1101").unwrap_err();
        assert!(err.contains("GPU_TARGETS mismatch"));
    }

    #[test]
    fn test_build_commands_sequence() {
        let config = LlamaCppConfig {
            gpu_arch: "gfx1100".to_string(),
            channel: "latest".to_string(),
            ..Default::default()
        };
        let installer = LlamaCppInstaller::new(config);
        let commands = installer.build_commands("/home/testuser");

        // The default fork build pins the source revision after cloning.
        assert_eq!(commands.len(), 7);
        // commands[0] clears any stale build dir then recreates it (idempotent re-runs).
        assert_eq!(commands[0].program, "sh");
        assert!(commands[0]
            .args
            .iter()
            .any(|a| a.contains("rm -rf") && a.contains("mkdir -p")));
        assert_eq!(commands[1].program, "git");
        assert_eq!(commands[2].program, "git");
        assert_eq!(commands[2].program, "git");
        assert!(commands[2].args.iter().any(|a| a == "fetch"));
        assert_eq!(commands[3].program, "git");
        assert!(commands[3].args.iter().any(|a| a == "--detach"));
        assert_eq!(commands[4].program, "cmake");
        assert_eq!(commands[5].program, "cmake");
        assert!(
            commands[5].args.iter().any(|a| a == "--target")
                && commands[5].args.iter().any(|a| a == "install")
        );
        assert_eq!(commands[6].program, "sh");
    }

    #[test]
    fn test_detection_binary_path() {
        let config = LlamaCppConfig::default();
        let path = config.detection_binary_path("/home/testuser");
        assert_eq!(
            path,
            PathBuf::from("/home/testuser/.mlstack/components/llama-cpp/bin/llama-cli")
        );
    }

    #[test]
    fn test_resolve_install_bin_dir() {
        let dir = resolve_install_bin_dir("/home/testuser");
        assert_eq!(
            dir,
            PathBuf::from("/home/testuser/.mlstack/components/llama-cpp/bin")
        );
    }

    #[test]
    fn test_is_llama_cli_functional_absent() {
        // With a non-existent home, the binary should not be found
        assert!(!is_llama_cli_functional(
            "/nonexistent/path/that/does/not/exist"
        ));
    }

    #[test]
    fn test_has_partial_artifacts_no_artifacts() {
        // Serialize: has_partial_artifacts checks the GLOBAL /tmp/llama-cpp-rocm-build
        // path; test_purge_source_artifacts_is_idempotent creates it. The global env
        // lock serializes all such global-state mutations.
        let _env = crate::test_support::lock_env();
        // With a non-existent home, no artifacts should exist.
        // Use a path starting with /tmp-nonexistent- prefix to avoid
        // races with other tests that may create /tmp/llama-cpp-rocm-build.
        assert!(!has_partial_artifacts(
            "/nonexistent-path-DOES-NOT-exist-f94a1f2a3b5c/test-home"
        ));
    }

    #[test]
    fn test_dependencies() {
        let installer = LlamaCppInstaller::with_defaults();
        assert!(installer.dependencies().contains(&"rocm"));
    }

    #[test]
    fn test_repo_url_default() {
        let config = LlamaCppConfig::default();
        assert_eq!(config.repo_url(), DEFAULT_REPO_URL);
    }

    #[test]
    fn test_repo_url_override() {
        let config = LlamaCppConfig {
            repo_url: Some("https://example.com/fork.git".to_string()),
            ..Default::default()
        };
        assert_eq!(config.repo_url(), "https://example.com/fork.git");
    }

    #[test]
    fn test_rocm_channel_from_str() {
        assert_eq!(RocmChannel::parse_channel("legacy"), RocmChannel::Legacy);
        assert_eq!(RocmChannel::parse_channel("LEGACY"), RocmChannel::Legacy);
        assert_eq!(RocmChannel::parse_channel("stable"), RocmChannel::Stable);
        assert_eq!(RocmChannel::parse_channel("latest"), RocmChannel::Latest);
        assert_eq!(RocmChannel::parse_channel("unknown"), RocmChannel::Latest);
    }

    #[test]
    fn test_rocm_channel_label() {
        assert_eq!(RocmChannel::Legacy.label(), "legacy");
        assert_eq!(RocmChannel::Stable.label(), "stable");
        assert_eq!(RocmChannel::Latest.label(), "latest");
    }

    #[test]
    fn test_build_commands_with_auth_token_handling() {
        // Save any pre-existing GITHUB_TOKEN value to restore later
        let _original_token = std::env::var("GITHUB_TOKEN").ok();

        // --- Branch 1: with GITHUB_TOKEN set ---
        let config = LlamaCppConfig::default();
        let installer = LlamaCppInstaller::new(config);
        let commands_with_token = installer
            .build_commands_with_auth("/home/testuser", Some(SealedToken::new("mock_token")));

        // The clone command is at index 1 (after mkdir)
        let clone_cmd = &commands_with_token[1];
        // Token must NOT appear directly in args (security requirement)
        assert!(!clone_cmd.args.iter().any(|arg| arg.contains("mock_token")));
        // Plain HTTPS repo URL must be present
        assert!(clone_cmd.args.iter().any(|arg| arg == DEFAULT_REPO_URL));
        // Credential helper flag must be present
        assert!(clone_cmd
            .args
            .iter()
            .any(|arg| arg.starts_with("credential.helper=")));
        // Env must contain GITHUB_TOKEN for git auth and GIT_TERMINAL_PROMPT
        assert!(clone_cmd
            .env
            .iter()
            .any(|(k, v)| k == "GITHUB_TOKEN" && v == "mock_token"));
        assert!(clone_cmd
            .env
            .iter()
            .any(|(k, v)| k == "GIT_TERMINAL_PROMPT" && v == "0"));
    }

    #[test]
    fn test_release_manifest_parse_and_lookup() {
        let json = r#"{
            "version": "v0.3.2",
            "archs": {
                "gfx1030": {"url": "https://example.com/a", "sha256": "aaa"},
                "gfx1100": {"url": "https://example.com/b", "sha256": "bbb"},
                "gfx1200": {"url": "https://example.com/c", "sha256": "ccc"}
            }
        }"#;

        let manifest: ReleaseManifest = serde_json::from_str(json).unwrap();
        let installer = LlamaCppInstaller::with_defaults();
        assert_eq!(manifest.version, "v0.3.2");
        assert_eq!(
            installer
                .release_asset_for_arch(&manifest, "gfx1030")
                .unwrap()
                .url,
            "https://example.com/a"
        );
        assert_eq!(
            installer
                .release_asset_for_arch(&manifest, "gfx1100")
                .unwrap()
                .sha256,
            "bbb"
        );
        assert!(installer
            .release_asset_for_arch(&manifest, "gfx9999")
            .is_none());
    }

    #[test]
    fn public_release_retries_only_transient_download_errors() {
        for (code, status) in [
            (7, "000"),
            (18, "200"),
            (28, "200"),
            (56, "000"),
            (22, "503"),
        ] {
            assert!(transient_public_download_failure(Some(code), status));
        }
        for (code, status) in [(22, "404"), (22, "403"), (60, "000"), (63, "200")] {
            assert!(!transient_public_download_failure(Some(code), status));
        }
    }

    #[test]
    fn public_release_requires_exact_source_and_digest() {
        let digest = PUBLIC_RELEASE_SHA256.to_owned();
        let metadata = |revision: &str, sha256: &str| PublicLlamaManifest {
            source_revision: revision.into(),
            gpu_targets: vec!["gfx1100".into(), "gfx1101".into()],
            sha256: sha256.into(),
        };
        assert_eq!(
            verified_public_asset(
                metadata(DEFAULT_SOURCE_REVISION, &digest),
                DEFAULT_SOURCE_REVISION
            ),
            Some(digest.clone())
        );
        assert!(
            verified_public_asset(metadata("main", &digest), DEFAULT_SOURCE_REVISION).is_none()
        );
        assert!(verified_public_asset(
            metadata(DEFAULT_SOURCE_REVISION, &"f".repeat(64)),
            DEFAULT_SOURCE_REVISION
        )
        .is_none());
    }

    #[test]
    fn pinned_public_gpu_targets_are_an_exact_allowlist() {
        for arch in ["gfx1100", "gfx1101"] {
            for channel in ["legacy", "stable", "latest"] {
                let config = LlamaCppConfig {
                    gpu_arch: arch.into(),
                    channel: channel.into(),
                    ..Default::default()
                };
                assert!(uses_default_llama_source(&config));
                assert!(
                    supports_pinned_public_gpu(&config.gpu_arch),
                    "{arch} should be eligible in {channel}"
                );
            }
        }
        assert!(supports_pinned_public_gpus(
            "gfx1100",
            &[Some("gfx1100"), Some("gfx1101")]
        ));
        assert!(supports_pinned_public_gpus("gfx1100", &[Some("gfx1100")]));
        assert!(supports_pinned_public_gpus("gfx1101", &[Some("gfx1101")]));

        for inventory in [
            vec![],
            vec![None],
            vec![Some("gfx1100"), None],
            vec![Some("gfx1100"), Some("")],
            vec![Some("gfx1100"), Some("gfx1200")],
            vec![Some("gfx1101"), Some("gfx1030")],
            vec![Some("gfx1100"), Some("gfx1101"), Some("gfx1201")],
        ] {
            assert!(
                !supports_pinned_public_gpus("gfx1100", &inventory),
                "mixed, empty, or unknown GPU inventory must not use the pinned archive: {inventory:?}"
            );
        }
        assert!(!supports_pinned_public_gpus(
            "gfx1200",
            &[Some("gfx1100")]
        ));
        assert!(pinned_public_gpu_inventory_issue("gfx1100", &[Some("gfx1100"), None])
            .unwrap()
            .contains("no resolved gfx architecture"));
        assert!(pinned_public_gpu_inventory_issue("gfx1100", &[Some("gfx1100"), Some("gfx1200")])
            .unwrap()
            .contains("gfx1200"));
        assert!(pinned_public_gpu_inventory_issue("gfx1200", &[Some("gfx1100")])
            .unwrap()
            .contains("configured GPU_ARCH gfx1200"));
        for arch in ["", "gfx1030", "gfx1200", "gfx1201", "gfx9999", "future"] {
            assert!(
                !supports_pinned_public_gpu(arch),
                "{arch:?} must not select a gfx11-only archive"
            );
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn legacy_manifest_cannot_activate_pinned_public_archive_for_other_gpu_targets() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_string_lossy().into_owned();
        let prefix = tmp.path().join("llama-install");
        let canonical_url = pinned_public_archive_url();
        let installer = LlamaCppInstaller::new(LlamaCppConfig {
            gpu_arch: "gfx1200".into(),
            install_prefix: Some(prefix.to_string_lossy().into_owned()),
            ..Default::default()
        });
        let asset = ReleaseAsset {
            url: canonical_url,
            sha256: PUBLIC_RELEASE_SHA256.into(),
        };
        let manifest = ReleaseManifest {
            version: "caller-supplied".into(),
            archs: ReleaseArchs {
                gfx1030: asset.clone(),
                gfx1100: asset.clone(),
                gfx1200: asset,
            },
        };

        let error = installer.install(&home, Some(&manifest)).unwrap_err();
        assert!(error.contains("pinned public llama.cpp archive"), "{error}");
        assert!(error.contains("gfx1200"), "{error}");
        assert!(!prefix.exists(), "refusal must precede download or extraction");
    }

    #[test]
    fn pinned_public_plan_recognizes_digest_aliases_but_not_custom_assets() {
        let make_plan = |url: &str, sha256: &str| PrebuiltInstallPlan {
            manifest_version: "test".into(),
            arch: "gfx1200".into(),
            url: url.into(),
            sha256: sha256.into(),
            install_prefix: "/tmp/test".into(),
            binary_path: PathBuf::from("/tmp/test/bin/llama-cli"),
        };
        let supported = [Some("gfx1100")];
        let mirrored_digest = make_plan(
            "https://mirror.example.invalid/renamed.tar.gz",
            PUBLIC_RELEASE_SHA256,
        );
        assert!(is_pinned_public_archive_plan(&mirrored_digest));
        assert!(pinned_public_archive_plan_issue(&mirrored_digest, "gfx1200", &supported)
            .unwrap()
            .contains("gfx1200"));
        let covered_device_issue = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            None
        } else {
            Some("pinned public archive is Linux x86-64 only".into())
        };
        assert_eq!(
            pinned_public_archive_plan_issue(&mirrored_digest, "gfx1100", &supported),
            covered_device_issue,
            "the pinned digest is recognized; platform and target eligibility still apply"
        );

        let canonical_wrong_digest = make_plan(
            &pinned_public_archive_url(),
            &"f".repeat(64),
        );
        assert!(is_pinned_public_archive_plan(&canonical_wrong_digest));
        assert!(pinned_public_archive_plan_issue(
            &canonical_wrong_digest,
            "gfx1100",
            &supported
        )
        .unwrap()
        .contains("unexpected SHA-256"));

        let custom = make_plan("https://example.invalid/custom.tar.gz", &"a".repeat(64));
        assert!(!is_pinned_public_archive_plan(&custom));
        assert_eq!(
            pinned_public_archive_plan_issue(&custom, "gfx1200", &[]),
            None,
            "custom manifest assets retain their existing contract"
        );
    }

    #[test]
    fn pinned_public_asset_requires_exact_manifest_code_object_targets() {
        let valid = || PublicLlamaManifest {
            source_revision: DEFAULT_SOURCE_REVISION.into(),
            gpu_targets: vec!["gfx1100".into(), "gfx1101".into()],
            sha256: PUBLIC_RELEASE_SHA256.into(),
        };
        assert_eq!(
            verified_public_asset(valid(), DEFAULT_SOURCE_REVISION),
            Some(PUBLIC_RELEASE_SHA256.into())
        );
        let mut reordered = valid();
        reordered.gpu_targets.reverse();
        assert_eq!(
            verified_public_asset(reordered, DEFAULT_SOURCE_REVISION),
            Some(PUBLIC_RELEASE_SHA256.into()),
            "GPU target ordering is not semantically significant"
        );

        for targets in [
            vec!["gfx1100".into()],
            vec!["gfx1100".into(), "gfx1101".into(), "gfx1201".into()],
            vec!["gfx1201".into()],
            vec![],
        ] {
            let mut manifest = valid();
            manifest.gpu_targets = targets;
            assert!(
                verified_public_asset(manifest, DEFAULT_SOURCE_REVISION).is_none(),
                "a network-provided target claim must not widen the pinned binary allowlist"
            );
        }
    }

    #[test]
    fn source_fallback_refuses_unknown_and_out_of_model_targets() {
        for arch in ["", "gfx1201", "gfx9999", "future"] {
            for channel in ["legacy", "stable", "latest"] {
                let error = source_build_target_error(arch, channel)
                    .expect("source fallback must not invent an architecture target");
                if arch.is_empty() {
                    assert!(error.contains("concrete GPU architecture"), "{error}");
                } else {
                    assert!(error.contains(arch), "{error}");
                    assert!(error.contains(channel), "{error}");
                }
            }
        }
    }

    #[test]
    fn source_build_covers_every_detected_discrete_gpu() {
        assert_eq!(
            source_build_inventory_target_error(
                "gfx1100",
                "stable",
                &[Some("gfx1100"), Some("gfx1101")]
            ),
            None
        );
        assert_eq!(
            source_build_inventory_target_error(
                "gfx1030",
                "legacy",
                &[Some("gfx1030")]
            ),
            None
        );

        for (arch, channel, inventory) in [
            (
                "gfx1100",
                "stable",
                vec![Some("gfx1100"), Some("gfx1200")],
            ),
            (
                "gfx1100",
                "latest",
                vec![Some("gfx1100"), Some("gfx1200")],
            ),
            (
                "gfx1100",
                "stable",
                vec![Some("gfx1100"), None],
            ),
        ] {
            let error = source_build_inventory_target_error(arch, channel, &inventory)
                .expect("every exposed dGPU must have an exact source code object");
            assert!(error.contains(arch), "{error}");
            assert!(error.contains(channel), "{error}");
        }

        // No inventory is not an error for explicit cross-build configuration.
        assert_eq!(
            source_build_inventory_target_error("gfx1100", "stable", &[]),
            None
        );
    }

    #[test]
    fn default_release_source_does_not_filter_gpu_models_or_channels() {
        for arch in [
            "", "gfx1030", "gfx1100", "gfx1101", "gfx1200", "gfx1201", "future",
        ] {
            for channel in ["legacy", "stable", "latest"] {
                let config = LlamaCppConfig {
                    gpu_arch: arch.into(),
                    channel: channel.into(),
                    ..Default::default()
                };
                assert!(uses_default_llama_source(&config));
            }
        }
        let explicit_branch = LlamaCppConfig {
            branch: "custom".into(),
            ..Default::default()
        };
        assert!(!uses_default_llama_source(&explicit_branch));
        let explicit_repository = LlamaCppConfig {
            repo_url: Some("https://example.invalid/fork.git".into()),
            ..Default::default()
        };
        assert!(!uses_default_llama_source(&explicit_repository));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "downloads the pinned public GitHub release; no GPU runtime test"]
    fn public_release_downloads_and_extracts_the_exact_archive() {
        let prefix = tempfile::tempdir().unwrap();
        let installer = LlamaCppInstaller::new(LlamaCppConfig {
            gpu_arch: "gfx1100".into(),
            channel: "legacy".into(),
            install_prefix: Some(prefix.path().to_string_lossy().into_owned()),
            ..Default::default()
        });
        let plan = installer
            .check_pinned_public_release_with_inventory(
                prefix.path().to_str().unwrap(),
                &[Some("gfx1100".into()), Some("gfx1101".into())],
            )
            .expect("public release metadata must be anonymously reachable and pinned");
        assert_eq!(plan.sha256, PUBLIC_RELEASE_SHA256);
        assert_eq!(plan.install_prefix, prefix.path().to_str().unwrap());

        installer.download_prebuilt_binary(&plan).unwrap();
        for file in [
            "bin/llama-cli",
            "bin/llama-server",
            "bin/llama-bench",
            "lib/libggml-hip.so",
            "THIRD_PARTY_NOTICES",
        ] {
            assert!(prefix.path().join(file).is_file(), "missing {file}");
        }
    }

    #[test]
    fn test_release_manifest_rejects_unknown_fields() {
        let json = r#"{
            "version": "v0.3.2",
            "unexpected": true,
            "archs": {
                "gfx1030": {"url": "https://example.com/a", "sha256": "aaa"},
                "gfx1100": {"url": "https://example.com/b", "sha256": "bbb"},
                "gfx1200": {"url": "https://example.com/c", "sha256": "ccc"}
            }
        }"#;

        assert!(serde_json::from_str::<ReleaseManifest>(json).is_err());
    }

    #[test]
    fn test_verify_sha256_matches() {
        let temp = tempfile::NamedTempFile::new().unwrap();
        fs::write(temp.path(), b"hello").unwrap();
        let expected = Sha256::digest(b"hello")
            .iter()
            .map(|byte| format!("{:02x}", byte))
            .collect::<String>();
        assert!(LlamaCppInstaller::verify_sha256(temp.path(), &expected).unwrap());
    }

    #[test]
    fn test_verify_sha256_mismatch() {
        let temp = tempfile::NamedTempFile::new().unwrap();
        fs::write(temp.path(), b"hello").unwrap();
        assert!(!LlamaCppInstaller::verify_sha256(temp.path(), "deadbeef").unwrap());
    }

    #[test]
    fn test_download_failure_falls_back_to_source() {
        let installer = LlamaCppInstaller::with_defaults();
        let plan = PrebuiltInstallPlan {
            manifest_version: "v1".into(),
            arch: "gfx1100".into(),
            url: "http://127.0.0.1:9/nope".into(),
            sha256: "deadbeef".into(),
            install_prefix: tempfile::tempdir().unwrap().path().display().to_string(),
            binary_path: PathBuf::from("/tmp/llama-cli"),
        };
        assert!(installer.download_prebuilt_binary(&plan).is_err());
    }

    #[test]
    fn test_purge_source_artifacts_is_idempotent() {
        // Serialize: this test creates the GLOBAL /tmp/llama-cpp-rocm-build path
        // that test_has_partial_artifacts_no_artifacts checks. Global lock +
        // explicit cleanup make the suite deterministic.
        let _env = crate::test_support::lock_env();
        let installer = LlamaCppInstaller::with_defaults();
        let temp_home = tempfile::tempdir().unwrap();
        let home = temp_home.path().to_string_lossy().to_string();

        std::fs::create_dir_all(format!("{home}/.mlstack/components/llama-cpp")).unwrap();
        std::fs::create_dir_all(format!("{home}/.mlstack/components/llama-cpp/.git")).unwrap();
        std::fs::create_dir_all("/tmp/llama-cpp-rocm-build").unwrap();
        std::fs::create_dir_all(format!("{home}/.mlstack/components/llama-cpp/bin")).unwrap();
        std::fs::write(
            format!("{home}/.mlstack/components/llama-cpp/bin/llama-cli"),
            "#!/bin/sh\nexit 0\n",
        )
        .unwrap();

        assert!(installer.purge_source_artifacts(&home, true).is_ok());
        assert!(installer.purge_source_artifacts(&home, true).is_ok());

        // Determinism: remove the global build dir so no later test sees a
        // leftover (purge targets home-relative paths, not this global constant).
        let _ = std::fs::remove_dir_all("/tmp/llama-cpp-rocm-build");
    }

    #[test]
    fn test_git_clone_with_auth() {
        let config = LlamaCppConfig::default();
        let installer = LlamaCppInstaller::new(config);
        let command = installer.git_clone_with_auth("/tmp/test", "mock_token");

        // Token must NOT appear directly in args (security requirement)
        assert!(!command.args.iter().any(|arg| arg.contains("mock_token")));
        // Plain HTTPS repo URL must be present
        assert!(command.args.iter().any(|arg| arg == DEFAULT_REPO_URL));
        // Credential helper flag must be present
        assert!(command.args.iter().any(|arg| arg == "-c"));
        assert!(command
            .args
            .iter()
            .any(|arg| arg.starts_with("credential.helper=")));
        // Env must contain GITHUB_TOKEN for git auth and GIT_TERMINAL_PROMPT
        assert!(command
            .env
            .iter()
            .any(|(k, v)| k == "GITHUB_TOKEN" && v == "mock_token"));
        assert!(command
            .env
            .iter()
            .any(|(k, v)| k == "GIT_TERMINAL_PROMPT" && v == "0"));
    }

    #[test]
    fn test_default_source_build_is_pinned_to_reviewed_bonsai_revision() {
        let inst = LlamaCppInstaller::with_defaults();
        let commands = inst.build_commands_with_auth("/tmp/home", None);
        assert!(commands.iter().any(|command| command
            .args
            .iter()
            .any(|arg| arg == DEFAULT_SOURCE_REVISION)));
        assert!(commands
            .iter()
            .any(|command| command.args.iter().any(|arg| arg == "--detach")));

        // Explicit branch selection remains an intentional override.
        let explicit = LlamaCppInstaller::new(LlamaCppConfig {
            branch: "feature/test".into(),
            ..Default::default()
        });
        let commands = explicit.build_commands_with_auth("/tmp/home", None);
        assert!(!commands.iter().any(|command| command
            .args
            .iter()
            .any(|arg| arg == DEFAULT_SOURCE_REVISION)));
        assert!(commands.last().is_some());
    }

    // Note: `validate_repo_access` is not tested here because it requires real git/network access.
    // It is tested indirectly via integration tests or manual validation.

    // ── Post-install verification tests (VAL-CROSS-008/009/010/011) ──

    #[test]
    fn test_post_install_verification_no_binaries() {
        let result =
            verify_installed_binary("/nonexistent/path/that/does/not/exist", "/nonexistent/fork");
        assert!(!result.help_check_passed);
        assert!(!result.stronger_check_attempted);
        assert!(!result.rdna3_check_attempted);
        assert!(!result.summary.is_empty());
        assert!(result.summary.contains("FAILED"));
    }

    #[test]
    fn test_post_install_verification_struct_fields() {
        let result =
            verify_installed_binary("/nonexistent/path/that/does/not/exist", "/nonexistent/fork");
        assert!(!result.help_check_passed);
        assert!(!result.stronger_check_attempted);
        assert!(!result.stronger_check_passed);
        assert_eq!(result.bench_prefill_tps, None);
        assert_eq!(result.bench_decode_tps, None);
        assert!(!result.rdna3_check_attempted);
        assert_eq!(result.rdna3_is_valid, None);
        assert_eq!(result.rdna3_wmma_tps, None);
        assert_eq!(result.is_rdna3_device, None);
        assert_eq!(result.wmma_supported, None);
        assert!(result.verified_binary_path.contains("llama-cli"));
    }

    #[test]
    fn test_post_install_verification_cli_only() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join(".mlstack/components/llama-cpp/bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::write(
            bin_dir.join("llama-cli"),
            "#!/bin/sh\necho 'usage: llama-cli'\nexit 0\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(
                bin_dir.join("llama-cli"),
                std::fs::Permissions::from_mode(0o755),
            )
            .unwrap();
        }

        let result = verify_installed_binary(tmp.path().to_str().unwrap(), "/nonexistent/fork");
        assert!(result.help_check_passed);
        assert!(!result.stronger_check_attempted);
        assert!(!result.rdna3_check_attempted);
        assert!(result.summary.contains("PASSED"));
        assert!(result.summary.contains("SKIPPED"));
    }

    #[test]
    fn test_parse_bench_tps_valid() {
        let line =
            "| qwen3 0.6B F16 | 1.11 GiB | 596.05 M | ROCm | 33 | pp128 | 6254.94 ± 1534.82 |";
        let tps = parse_bench_tps(line);
        assert!(tps.is_some());
        assert!((tps.unwrap() - 6254.94).abs() < 0.01);
    }

    #[test]
    fn test_parse_bench_tps_no_uncertainty() {
        let line = "| qwen3 0.6B F16 | 1.11 GiB | 596.05 M | ROCm | 33 | tg32 | 152.17 |";
        let tps = parse_bench_tps(line);
        assert!(tps.is_some());
        assert!((tps.unwrap() - 152.17).abs() < 0.01);
    }

    #[test]
    fn test_parse_bench_tps_invalid_line() {
        assert_eq!(parse_bench_tps("not a bench line"), None);
        assert_eq!(parse_bench_tps(""), None);
        assert_eq!(parse_bench_tps("| col1 | col2 |"), None);
    }

    #[test]
    fn test_verify_binary_linkage_missing_binary() {
        // VAL-GUARD-004, VAL-GUARD-005
        let result = verify_binary_linkage(std::path::Path::new("/nonexistent/binary"));
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("not found"));
    }

    #[test]
    fn test_verify_binary_linkage_no_panic() {
        // Test with a known binary (bash) — should fail on ROCm linkage check
        // but should NOT panic
        let result = verify_binary_linkage(std::path::Path::new("/usr/bin/bash"));
        // bash won't have ROCm linkage, so this should be an Err
        assert!(result.is_err());
    }

    #[test]
    fn test_cmake_flags_include_install_rpath() {
        // The installed binaries must be self-locating: without an embedded
        // RPATH they cannot find libllama*/libggml* in the sibling lib/ dir
        // and fail with "cannot open shared object file" outside the app.
        for channel in ["legacy", "stable", "latest"] {
            let config = LlamaCppConfig {
                channel: channel.to_string(),
                ..Default::default()
            };
            let flags = LlamaCppInstaller::new(config).cmake_flags();
            assert!(
                flags.contains(&"-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib".to_string()),
                "channel {channel} must embed CMAKE_INSTALL_RPATH"
            );
        }
    }

    #[test]
    fn test_launcher_script_sources_env_and_sets_lib_path() {
        let inst = LlamaCppInstaller::with_defaults();
        let script = inst.launcher_script();
        assert!(script.starts_with("#!/bin/sh"));
        assert!(script.contains(". \"$HOME/.mlstack_env\""));
        assert!(script.contains("LLAMA_HOME=\"$HOME/\"'.mlstack/components/llama-cpp'"));
        assert!(script.contains("$LLAMA_HOME/lib"));
        assert!(script.contains("llama-cli) LLAMA_TOOL=llama-cli"));
        assert!(script.contains("llama-bench) LLAMA_TOOL=llama-bench"));
        assert!(script.contains("exec \"$LLAMA_HOME/bin/$LLAMA_TOOL\""));
    }

    #[cfg(unix)]
    #[test]
    fn launcher_prepends_selected_generation_lib_before_old_library_paths() {
        let _env = crate::test_support::lock_env();
        use std::os::unix::fs::PermissionsExt;
        let home = tempfile::tempdir().unwrap();
        let prefix = home.path().join("llama");
        fs::create_dir_all(prefix.join("bin")).unwrap();
        fs::create_dir_all(prefix.join("lib")).unwrap();
        fs::write(home.path().join(".mlstack_env"), "").unwrap();
        let server = prefix.join("bin/llama-server");
        fs::write(&server, "#!/bin/sh\nprintf '%s' \"$LD_LIBRARY_PATH\" > \"$PATH_CAPTURE\"\n").unwrap();
        fs::set_permissions(&server, fs::Permissions::from_mode(0o755)).unwrap();
        let launcher = home.path().join("llama-serve");
        let inst = LlamaCppInstaller::new(LlamaCppConfig {
            install_prefix: Some(prefix.to_string_lossy().into_owned()),
            ..Default::default()
        });
        fs::write(&launcher, inst.launcher_script()).unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755)).unwrap();
        let capture = home.path().join("loader-path");
        let output = std::process::Command::new(&launcher)
            .env("HOME", home.path())
            .env("PATH_CAPTURE", &capture)
            .env("LD_LIBRARY_PATH", "/old/lib:/new/lib")
            .output().unwrap();
        assert!(output.status.success());
        assert_eq!(fs::read_to_string(capture).unwrap(), format!("{}:/old/lib:/new/lib", prefix.join("lib").display()));
    }

    #[test]
    fn cached_verification_model_must_have_gguf_magic() {
        let home = tempfile::tempdir().unwrap();
        let models = home.path().join(".mlstack/models");
        fs::create_dir_all(&models).unwrap();
        let cached = models.join(VERIFICATION_MODEL_FILENAME);
        fs::write(&cached, []).unwrap();
        assert!(find_verification_model(home.path().to_str().unwrap(), "/missing").is_none());
        fs::write(&cached, b"GGUF\0\0\0\0").unwrap();
        assert_eq!(find_verification_model(home.path().to_str().unwrap(), "/missing"), Some(cached));
    }

    #[cfg(unix)]
    #[test]
    fn launcher_preserves_set_empty_and_unset_operator_masks_after_env_source() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let prefix = home.join("llama");
        let bin = prefix.join("bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(home.join(".mlstack_env"),
            "export ROCR_VISIBLE_DEVICES=0,1\nexport HIP_VISIBLE_DEVICES=0,1\nexport CUDA_VISIBLE_DEVICES=0,1\n").unwrap();
        let server = bin.join("llama-server");
        fs::write(&server, r##"#!/bin/sh
printf '%s\n' "${ROCR_VISIBLE_DEVICES-UNSET}" "${HIP_VISIBLE_DEVICES-UNSET}" "${CUDA_VISIBLE_DEVICES-UNSET}" > "$MASK_RESULT"
"##).unwrap();
        fs::set_permissions(&server, fs::Permissions::from_mode(0o755)).unwrap();
        let launcher = home.join("launcher");
        let inst = LlamaCppInstaller::new(LlamaCppConfig {
            install_prefix: Some(prefix.to_string_lossy().into_owned()),
            ..Default::default()
        });
        fs::write(&launcher, inst.launcher_script()).unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755)).unwrap();
        let result = home.join("masks");
        let status = std::process::Command::new(&launcher)
            .env("HOME", home)
            .env("MASK_RESULT", &result)
            .env("ROCR_VISIBLE_DEVICES", "")
            .env("HIP_VISIBLE_DEVICES", "GPU-abc")
            .env_remove("CUDA_VISIBLE_DEVICES")
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(fs::read_to_string(result).unwrap(), "\nGPU-abc\nUNSET\n");
    }

    #[cfg(unix)]
    #[test]
    fn launcher_refuses_explicitly_empty_visibility_masks() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let prefix = home.join("llama");
        let bin = prefix.join("bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(home.join(".mlstack_env"), "export HIP_VISIBLE_DEVICES=0\n").unwrap();
        let marker = home.join("executed");
        let server = bin.join("llama-server");
        fs::write(
            &server,
            format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
        )
        .unwrap();
        fs::set_permissions(&server, fs::Permissions::from_mode(0o755)).unwrap();
        let launcher = home.join("launcher");
        let inst = LlamaCppInstaller::new(LlamaCppConfig {
            install_prefix: Some(prefix.to_string_lossy().into_owned()),
            ..Default::default()
        });
        fs::write(&launcher, inst.launcher_script()).unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755)).unwrap();
        let output = std::process::Command::new(&launcher)
            .env("HOME", home)
            .env("HIP_VISIBLE_DEVICES", "")
            .env("ROCR_VISIBLE_DEVICES", "")
            .env_remove("CUDA_VISIBLE_DEVICES")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(125));
        assert!(!marker.exists(), "empty masks must not launch the tool");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("refusing unfiltered GPU selection")
        );
    }

    #[cfg(unix)]
    #[test]
    fn verifier_uses_same_operator_mask_policy_as_launcher() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        fs::write(
            home.join(".mlstack_env"),
            "export ROCR_VISIBLE_DEVICES=0,1\nexport HIP_VISIBLE_DEVICES=0,1\n",
        )
        .unwrap();
        let called = home.join("called");
        let tool = home.join("fake-tool");
        fs::write(&tool, format!("#!/bin/sh\nprintf '%s|%s|%s' \"${{ROCR_VISIBLE_DEVICES-UNSET}}\" \"${{HIP_VISIBLE_DEVICES-UNSET}}\" \"${{CUDA_VISIBLE_DEVICES-UNSET}}\" > '{}'\n", called.display())).unwrap();
        fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).unwrap();

        let verifier_script = |program: &Path| {
            format!(
                "{}\nexec {}",
                llama_visibility_mask_shell(&shell_single_quote(
                    &home.join(".mlstack_env").display().to_string()
                )),
                shell_single_quote(&program.display().to_string())
            )
        };
        let empty = std::process::Command::new("bash")
            .arg("-c")
            .arg(verifier_script(&tool))
            .env_remove("ROCR_VISIBLE_DEVICES")
            .env("HIP_VISIBLE_DEVICES", "")
            .env_remove("CUDA_VISIBLE_DEVICES")
            .output()
            .unwrap();
        assert_eq!(empty.status.code(), Some(125));
        assert!(
            !called.exists(),
            "verifier must not run with an empty operator mask"
        );

        let valid = std::process::Command::new("bash")
            .arg("-c")
            .arg(verifier_script(&tool))
            .env("ROCR_VISIBLE_DEVICES", "GPU-uuid")
            .env("HIP_VISIBLE_DEVICES", "0")
            .env_remove("CUDA_VISIBLE_DEVICES")
            .output()
            .unwrap();
        assert!(
            valid.status.success(),
            "{}",
            String::from_utf8_lossy(&valid.stderr)
        );
        assert_eq!(fs::read_to_string(called).unwrap(), "GPU-uuid|0|UNSET");
    }

    #[cfg(unix)]
    #[test]
    fn launcher_keeps_managed_visibility_defaults_when_operator_supplied_no_masks() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let prefix = home.join("llama");
        let bin = prefix.join("bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(home.join(".mlstack_env"),
            "export ROCR_VISIBLE_DEVICES=0,1\nexport HIP_VISIBLE_DEVICES=0,1\nexport CUDA_VISIBLE_DEVICES=0,1\n").unwrap();
        let server = bin.join("llama-server");
        fs::write(&server, r##"#!/bin/sh
printf '%s\n' "${ROCR_VISIBLE_DEVICES-UNSET}" "${HIP_VISIBLE_DEVICES-UNSET}" "${CUDA_VISIBLE_DEVICES-UNSET}" > "$MASK_RESULT"
"##).unwrap();
        fs::set_permissions(&server, fs::Permissions::from_mode(0o755)).unwrap();
        let launcher = home.join("launcher");
        let inst = LlamaCppInstaller::new(LlamaCppConfig {
            install_prefix: Some(prefix.to_string_lossy().into_owned()),
            ..Default::default()
        });
        fs::write(&launcher, inst.launcher_script()).unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755)).unwrap();
        let result = home.join("masks");
        let status = std::process::Command::new(&launcher)
            .env("HOME", home)
            .env("MASK_RESULT", &result)
            .env_remove("ROCR_VISIBLE_DEVICES")
            .env_remove("HIP_VISIBLE_DEVICES")
            .env_remove("CUDA_VISIBLE_DEVICES")
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(fs::read_to_string(result).unwrap(), "0,1\n0,1\n0,1\n");
    }

    #[test]
    fn launcher_renders_absolute_prefix_without_home_concatenation() {
        let inst = LlamaCppInstaller::new(LlamaCppConfig {
            install_prefix: Some("/srv/llama stack".to_string()),
            ..Default::default()
        });
        let script = inst.launcher_script();
        assert!(script.contains("LLAMA_HOME='/srv/llama stack'"));
        assert!(!script.contains("$HOME//srv"));
    }

    #[cfg(unix)]
    #[test]
    fn test_expose_on_path_writes_launcher_and_symlinks() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        // Pretend-install the two tools we expose; llama-bench is absent to
        // verify a missing tool is skipped rather than failing the install.
        let installed_bin = resolve_install_bin_dir(home);
        std::fs::create_dir_all(&installed_bin).unwrap();
        for name in ["llama-server", "llama-cli"] {
            fake_server(&installed_bin.join(name));
        }

        let inst = LlamaCppInstaller::with_defaults();
        let created = inst.expose_on_path(home).expect("expose_on_path failed");

        let bin_dir = PathBuf::from(home).join(".mlstack").join("bin");
        // Launcher written + executable
        let launcher = bin_dir.join(LAUNCHER_NAME);
        assert!(launcher.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&launcher).unwrap().permissions().mode();
            assert_eq!(mode & 0o111, 0o111, "launcher must be executable");
        }
        // Symlinks for the present tools, pointing at the real binaries
        for name in ["llama-server", "llama-cli"] {
            let link = bin_dir.join(name);
            let meta = std::fs::symlink_metadata(&link)
                .unwrap_or_else(|_| panic!("{name} symlink missing"));
            assert!(meta.file_type().is_symlink(), "{name} must be a symlink");
            assert_eq!(std::fs::read_link(&link).unwrap(), installed_bin.join(name));
        }
        // Absent tool skipped silently
        assert!(!bin_dir.join("llama-bench").exists());
        // Log mentions everything created (launcher + 2 symlinks)
        assert_eq!(created.len(), 3, "created = {created:?}");
    }

    #[cfg(unix)]
    #[test]
    fn expose_on_path_refuses_unrelated_entries_without_clobbering() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let installed_bin = resolve_install_bin_dir(home);
        fs::create_dir_all(&installed_bin).unwrap();
        fake_server(&installed_bin.join("llama-server"));
        let bin_dir = PathBuf::from(home).join(".mlstack/bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let occupied = bin_dir.join("llama-server");
        fs::write(&occupied, "user data").unwrap();
        let inst = LlamaCppInstaller::with_defaults();
        assert!(inst
            .expose_on_path(home)
            .unwrap_err()
            .contains("unrelated PATH entry"));
        assert_eq!(fs::read_to_string(&occupied).unwrap(), "user data");
    }

    #[cfg(unix)]
    #[test]
    fn failed_server_smoke_preserves_previous_launcher_and_symlink() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let installed_bin = resolve_install_bin_dir(home);
        fs::create_dir_all(&installed_bin).unwrap();
        use std::os::unix::fs::PermissionsExt;
        let broken = installed_bin.join("llama-server");
        fs::write(&broken, "#!/bin/sh\nexit 23\n").unwrap();
        fs::set_permissions(&broken, fs::Permissions::from_mode(0o755)).unwrap();
        let bin_dir = PathBuf::from(home).join(".mlstack/bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let old_launcher = bin_dir.join(LAUNCHER_NAME);
        fs::write(
            &old_launcher,
            "#!/bin/sh\n# rusty-stack Rusty Llama launcher\nexit 0\n",
        )
        .unwrap();
        let old_link = bin_dir.join("llama-server");
        std::os::unix::fs::symlink("/old/working/server", &old_link).unwrap();

        let err = LlamaCppInstaller::with_defaults()
            .expose_on_path(home)
            .unwrap_err();
        assert!(err.contains("smoke test failed"), "{err}");
        assert!(fs::read_to_string(&old_launcher)
            .unwrap()
            .contains("exit 0"));
        assert_eq!(
            fs::read_link(old_link).unwrap(),
            PathBuf::from("/old/working/server")
        );
    }

    #[cfg(unix)]
    #[test]
    fn custom_install_prefix_drives_launcher_and_symlinks() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        for prefix in [
            ".mlstack/custom 'llama'".to_string(),
            tmp.path().join("absolute 'llama'").display().to_string(),
        ] {
            let inst = LlamaCppInstaller::new(LlamaCppConfig {
                install_prefix: Some(prefix),
                ..Default::default()
            });
            let custom_bin = inst.config.install_bin_dir(home);
            fs::create_dir_all(&custom_bin).unwrap();
            write_test_tool(&custom_bin.join("llama-server"), "printf '%s' custom");
            let default_bin = resolve_install_bin_dir(home);
            fs::create_dir_all(&default_bin).unwrap();
            write_test_tool(
                &default_bin.join("llama-server"),
                "printf '%s' legacy-default",
            );

            inst.expose_on_path(home).expect("expose_on_path failed");
            let bin = tmp.path().join(".mlstack/bin");
            assert_eq!(launch_test_tool(home, &bin.join(LAUNCHER_NAME)), b"custom");
            let link = bin.join("llama-server");
            assert_eq!(
                fs::read_link(&link).unwrap(),
                custom_bin.join("llama-server")
            );
            assert_eq!(launch_test_tool(home, &link), b"custom");
            fs::remove_file(link).unwrap();
        }
    }

    #[cfg(unix)]
    fn write_test_tool(path: &Path, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(unix)]
    fn launch_test_tool(home: &str, path: &Path) -> Vec<u8> {
        let output = std::process::Command::new(path)
            .env("HOME", home)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        output.stdout
    }

    #[cfg(unix)]
    fn fake_generation(generations: &Path, body: &str) -> tempfile::TempDir {
        let generation = new_generation(generations).unwrap();
        let bin = generation.path().join("bin");
        fs::create_dir(&bin).unwrap();
        write_test_tool(&bin.join("llama-server"), body);
        write_test_tool(&bin.join(DETECTION_BINARY), body);
        generation
    }

    #[cfg(unix)]
    #[test]
    fn legacy_launcher_stays_on_old_binary_when_path_publication_fails() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let inst = LlamaCppInstaller::with_defaults();
        let root = inst.config.install_prefix_path(home);
        let generations = root.join(GENERATIONS_DIR);
        fs::create_dir_all(&generations).unwrap();
        let old_bin = root.join("bin");
        fs::create_dir_all(&old_bin).unwrap();
        write_test_tool(&old_bin.join("llama-server"), "printf '%s' legacy");
        inst.expose_on_path(home).unwrap();
        let public = tmp.path().join(".mlstack/bin");
        let launcher = public.join(LAUNCHER_NAME);
        let server_link = public.join("llama-server");
        let portable_candidate = fake_generation(&generations, "printf '%s' candidate");
        let candidate_path = portable_candidate.path().to_owned();
        let result =
            inst.publish_generation_with(home, &root, &public, portable_candidate, |staged| {
                assert_eq!(launch_test_tool(home, &launcher), b"legacy");
                assert!(fs::symlink_metadata(root.join(ACTIVE_GENERATION)).is_err());
                // Simulate an unrelated writer changing the server link after staging.
                fs::remove_file(&server_link).unwrap();
                fs::write(&server_link, b"unrelated writer").unwrap();
                staged.publish()
            });
        assert!(result.unwrap_err().contains("recheck"));
        assert_eq!(fs::read(&server_link).unwrap(), b"unrelated writer");
        assert!(fs::symlink_metadata(public.join("llama-cli")).is_err());
        assert!(fs::symlink_metadata(root.join(ACTIVE_GENERATION)).is_err());
        assert!(!candidate_path.exists());
        assert_eq!(launch_test_tool(home, &launcher), b"legacy");
    }

    #[cfg(unix)]
    #[test]
    fn verified_generation_migrates_legacy_then_switches_one_pointer() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let inst = LlamaCppInstaller::with_defaults();
        let root = inst.config.install_prefix_path(home);
        let generations = root.join(GENERATIONS_DIR);
        fs::create_dir_all(&generations).unwrap();
        let old_bin = root.join("bin");
        fs::create_dir_all(&old_bin).unwrap();
        write_test_tool(&old_bin.join("llama-server"), "printf '%s' legacy");
        inst.expose_on_path(home).unwrap();
        let public = tmp.path().join(".mlstack/bin");
        let launcher = public.join(LAUNCHER_NAME);
        let link = public.join("llama-server");
        assert_eq!(launch_test_tool(home, &launcher), b"legacy");

        let bad = fake_generation(&generations, "exit 39");
        let candidate = inst.generation_config(bad.path()).unwrap();
        assert!(candidate.verify_generation_startup(home).is_err());
        assert_eq!(launch_test_tool(home, &launcher), b"legacy");
        assert_eq!(launch_test_tool(home, &link), b"legacy");

        let one = fake_generation(&generations, "printf '%s' first");
        let one_path = one.path().to_owned();
        inst.generation_config(&one_path)
            .unwrap()
            .verify_generation_startup(home)
            .unwrap();
        inst.publish_generation(home, &root, &public, one).unwrap();
        let stable_link = fs::read_link(&link).unwrap();
        let stable_launcher = fs::read(&launcher).unwrap();
        assert_eq!(
            fs::read_link(root.join(ACTIVE_GENERATION)).unwrap(),
            one_path
        );
        assert_eq!(launch_test_tool(home, &launcher), b"first");

        let two = fake_generation(&generations, "printf '%s' second");
        let two_path = two.path().to_owned();
        inst.generation_config(&two_path)
            .unwrap()
            .verify_generation_startup(home)
            .unwrap();
        inst.publish_generation(home, &root, &public, two).unwrap();
        assert_eq!(
            fs::read_link(root.join(ACTIVE_GENERATION)).unwrap(),
            two_path
        );
        assert_eq!(resolve_install_bin_dir(home), two_path.join("bin"));
        assert_eq!(fs::read_link(&link).unwrap(), stable_link);
        assert_eq!(fs::read(&launcher).unwrap(), stable_launcher);
        assert_eq!(launch_test_tool(home, &launcher), b"second");
        assert_eq!(launch_test_tool(home, &link), b"second");
        assert_eq!(
            launch_test_tool(home, &one_path.join("bin/llama-server")),
            b"first"
        );
        assert_eq!(
            launch_test_tool(home, &old_bin.join("llama-server")),
            b"legacy"
        );

        fs::remove_dir_all(two_path).unwrap();
        assert!(has_active_generation(home));
        assert!(!is_llama_cli_functional(home));
        assert_eq!(resolve_install_bin_dir(home), root.join("active/bin"));
    }

    #[cfg(unix)]
    #[test]
    fn published_public_aliases_dispatch_with_active_generation_library_path() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let inst = LlamaCppInstaller::with_defaults();
        let root = inst.config.install_prefix_path(home);
        let generations = root.join(GENERATIONS_DIR);
        fs::create_dir_all(&generations).unwrap();
        let public = tmp.path().join(".mlstack/bin");
        fs::create_dir_all(&public).unwrap();

        let generation = new_generation(&generations).unwrap();
        let generation_path = generation.path().to_owned();
        let tool_bin = generation.path().join("bin");
        fs::create_dir(&tool_bin).unwrap();
        fs::create_dir(generation.path().join("lib")).unwrap();
        for name in ["llama-server", "llama-cli", "llama-bench"] {
            write_test_tool(
                &tool_bin.join(name),
                &format!(
                    "case \":${{LD_LIBRARY_PATH-}}:\" in *:\"$EXPECTED_LLAMA_LIB\":*) ;; *) echo missing-generation-library-path >&2; exit 75 ;; esac\nprintf '%s' '{name}'"
                ),
            );
        }
        inst.publish_generation(home, &root, &public, generation)
            .unwrap();

        let launcher = public.join(LAUNCHER_NAME);
        let expected_lib = generation_path.join("lib");
        for (alias, expected_tool) in [
            ("llama-server", "llama-server"),
            ("llama-cli", "llama-cli"),
            ("llama-bench", "llama-bench"),
        ] {
            let link = public.join(alias);
            assert_eq!(fs::read_link(&link).unwrap(), launcher);
            let output = std::process::Command::new(&link)
                .env_clear()
                .env("HOME", home)
                .env("EXPECTED_LLAMA_LIB", &expected_lib)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{alias} failed from a clean environment: {output:?}"
            );
            assert_eq!(output.stdout, expected_tool.as_bytes());
        }

        // Preserve the stable launcher contract: direct `llama-serve` calls
        // still select the server even though public aliases dispatch.
        let output = std::process::Command::new(&launcher)
            .env_clear()
            .env("HOME", home)
            .env("EXPECTED_LLAMA_LIB", &expected_lib)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, b"llama-server");
    }

    #[cfg(unix)]
    #[test]
    fn unrelated_late_path_collision_does_not_publish_candidate() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let inst = LlamaCppInstaller::with_defaults();
        let root = inst.config.install_prefix_path(home);
        let generations = root.join(GENERATIONS_DIR);
        fs::create_dir_all(&generations).unwrap();
        let legacy = root.join("bin");
        fs::create_dir_all(&legacy).unwrap();
        write_test_tool(&legacy.join("llama-server"), "printf '%s' legacy");
        inst.expose_on_path(home).unwrap();
        let public = tmp.path().join(".mlstack/bin");
        let unrelated = public.join(DETECTION_BINARY);
        std::os::unix::fs::symlink("/external/tool", &unrelated).unwrap();
        let one = fake_generation(&generations, "printf '%s' new");
        let err = inst
            .publish_generation(home, &root, &public, one)
            .unwrap_err();
        assert!(err.contains("unrelated PATH entry"), "{err}");
        assert!(!has_active_generation(home));
        assert_eq!(
            fs::read_link(unrelated).unwrap(),
            PathBuf::from("/external/tool")
        );
        assert_eq!(
            launch_test_tool(home, &public.join(LAUNCHER_NAME)),
            b"legacy"
        );
        assert_eq!(
            launch_test_tool(home, &public.join("llama-server")),
            b"legacy"
        );
    }

    #[cfg(unix)]
    #[test]
    fn filesystem_publication_failure_restores_all_already_published_links() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path();
        let original = bin.join("old");
        let new = bin.join("candidate");
        let a = bin.join("a");
        let b = bin.join("b");
        let c = bin.join("c");
        std::os::unix::fs::symlink(&original, &a).unwrap();
        let mut changes = PathPublication::new(bin).unwrap();
        changes
            .stage_symlink(a.clone(), &new, Some(&original))
            .unwrap();
        changes.stage_symlink(b.clone(), &new, None).unwrap();
        changes.stage_symlink(c.clone(), &new, None).unwrap();
        // Inject an unrelated path appearing after all staging finished.
        fs::write(&c, "mine").unwrap();
        assert!(changes.publish().is_err());
        changes.rollback().unwrap();
        assert_eq!(fs::read_link(a).unwrap(), original);
        assert!(fs::symlink_metadata(b).is_err());
        assert_eq!(fs::read_to_string(c).unwrap(), "mine");
    }

    #[cfg(unix)]
    #[test]
    fn rollback_does_not_overwrite_path_replaced_after_publication() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path();
        let old = bin.join("old-target");
        let new = bin.join("candidate-target");
        let foreign = bin.join("foreign-target");
        let public = bin.join("llama-server");
        std::os::unix::fs::symlink(&old, &public).unwrap();
        let mut changes = PathPublication::new(bin).unwrap();
        changes.stage_symlink(public.clone(), &new, Some(&old)).unwrap();
        changes.publish().unwrap();
        fs::remove_file(&public).unwrap();
        std::os::unix::fs::symlink(&foreign, &public).unwrap();
        let err = changes.rollback().unwrap_err();
        assert!(err.contains("changed after publication"), "{err}");
        assert_eq!(fs::read_link(public).unwrap(), foreign);
    }

    #[cfg(unix)]
    #[test]
    fn test_expose_on_path_repoints_stale_symlink() {
        let _env = crate::test_support::lock_env();
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let installed_bin = resolve_install_bin_dir(home);
        std::fs::create_dir_all(&installed_bin).unwrap();
        fake_server(&installed_bin.join("llama-server"));

        // A stale link from a previous install points nowhere.
        let bin_dir = PathBuf::from(home).join(".mlstack").join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            installed_bin.join("old-llama-server"),
            bin_dir.join("llama-server"),
        )
        .unwrap();

        let inst = LlamaCppInstaller::with_defaults();
        inst.expose_on_path(home).expect("expose_on_path failed");

        assert_eq!(
            std::fs::read_link(bin_dir.join("llama-server")).unwrap(),
            installed_bin.join("llama-server")
        );
    }
    #[cfg(unix)]
    fn restricted_launcher_fixture(root: &Path, verified_rocr: &str) -> (PathBuf, PathBuf, PathBuf) {
        use std::os::unix::fs::PermissionsExt;
        let home = root.join("home");
        let prefix = home.join("llama");
        let bin = prefix.join("bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(
            home.join(".mlstack_env"),
            "export ROCR_VISIBLE_DEVICES=0,1\nexport HIP_VISIBLE_DEVICES=0,1\nexport CUDA_VISIBLE_DEVICES=0,1\n",
        )
        .unwrap();
        let result = root.join("mask-result");
        let server = bin.join("llama-server");
        fs::write(
            &server,
            format!(
                "#!/bin/sh\nprintf '%s\n' \"$ROCR_VISIBLE_DEVICES\" \"$HIP_VISIBLE_DEVICES\" \"$CUDA_VISIBLE_DEVICES\" > '{}'\n",
                result.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&server, fs::Permissions::from_mode(0o755)).unwrap();
        fs::write(prefix.join(VERIFIED_VISIBILITY_FILENAME), format!("{verified_rocr}\n")).unwrap();
        let launcher = home.join(".mlstack/bin/llama-serve");
        fs::create_dir_all(launcher.parent().unwrap()).unwrap();
        let inst = LlamaCppInstaller::new(LlamaCppConfig {
            install_prefix: Some(prefix.to_string_lossy().into_owned()),
            ..Default::default()
        });
        fs::write(&launcher, inst.launcher_script()).unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755)).unwrap();
        (home, launcher, result)
    }

    #[cfg(unix)]
    #[test]
    fn restricted_launcher_forces_persisted_verified_mask_over_managed_defaults() {
        let tmp = tempfile::tempdir().unwrap();
        let (home, launcher, result) =
            restricted_launcher_fixture(tmp.path(), "GPU-aaaaaaaa");
        let output = std::process::Command::new(launcher)
            .env("HOME", &home)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(
            fs::read_to_string(result).unwrap(),
            "GPU-aaaaaaaa\n\n\n"
        );
    }

    #[cfg(unix)]
    #[test]
    fn restricted_launcher_allows_matching_uuid_process_aliases() {
        let tmp = tempfile::tempdir().unwrap();
        let (home, launcher, result) =
            restricted_launcher_fixture(tmp.path(), "GPU-aaaaaaaa");
        let output = std::process::Command::new(launcher)
            .env("HOME", &home)
            .env("ROCR_VISIBLE_DEVICES", "GPU-aaaaaaaa")
            .env("HIP_VISIBLE_DEVICES", "GPU-aaaaaaaa")
            .env("CUDA_VISIBLE_DEVICES", "GPU-aaaaaaaa")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(
            fs::read_to_string(result).unwrap(),
            "GPU-aaaaaaaa\nGPU-aaaaaaaa\nGPU-aaaaaaaa\n"
        );
    }

    #[cfg(unix)]
    #[test]
    fn restricted_benchmark_uses_generation_visibility_and_refuses_widening() {
        let _guard = crate::test_support::lock_env();
        let tmp = tempfile::tempdir().unwrap();
        let (home, _, result) = restricted_launcher_fixture(tmp.path(), "GPU-aaaaaaaa");
        let tool = home.join("llama/bin/llama-server");
        let mask_names = ["ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"];
        let saved = mask_names.map(|key| (key, std::env::var_os(key)));
        for key in mask_names {
            std::env::remove_var(key);
        }
        let good = run_rocm_tool_with_env(home.to_str().unwrap(), tool.to_str().unwrap(), &[]);
        let output = fs::read_to_string(&result);
        let _ = fs::remove_file(&result);
        std::env::set_var("ROCR_VISIBLE_DEVICES", "GPU-bbbbbbbb");
        let bad = run_rocm_tool_with_env(home.to_str().unwrap(), tool.to_str().unwrap(), &[]);
        for (key, value) in saved {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
        let good = good.unwrap();
        assert!(good.status.success(), "{}", String::from_utf8_lossy(&good.stderr));
        assert_eq!(
            output.unwrap(),
            "GPU-aaaaaaaa\n\n\n"
        );
        assert_eq!(bad.unwrap().status.code(), Some(125));
        assert!(!result.exists());
    }

    #[cfg(unix)]
    #[test]
    fn restricted_launcher_refuses_widening_or_ambiguous_operator_overrides() {
        let cases = [
            ("ROCR_VISIBLE_DEVICES", "GPU-bbbbbbbb"),
            ("HIP_VISIBLE_DEVICES", "0"),
            // An alias-only process override discards the managed ROCR UUID
            // mask before startup, even when its token happens to match it.
            ("HIP_VISIBLE_DEVICES", "GPU-aaaaaaaa"),
            ("CUDA_VISIBLE_DEVICES", "1"),
            ("ROCR_VISIBLE_DEVICES", ""),
        ];
        for (name, value) in cases {
            let tmp = tempfile::tempdir().unwrap();
            let (home, launcher, result) =
                restricted_launcher_fixture(tmp.path(), "GPU-aaaaaaaa");
            let output = std::process::Command::new(launcher)
                .env("HOME", &home)
                .env(name, value)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(125), "{name}={value:?}");
            assert!(!result.exists(), "launcher ran for {name}={value:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn restricted_launcher_refuses_malformed_persisted_visibility_file() {
        let tmp = tempfile::tempdir().unwrap();
        let (home, launcher, result) =
            restricted_launcher_fixture(tmp.path(), "GPU-aaaaaaaa");
        let prefix = home.join("llama");
        fs::write(prefix.join(VERIFIED_VISIBILITY_FILENAME), "GPU-aaaa,\n").unwrap();
        let output = std::process::Command::new(launcher)
            .env("HOME", &home)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(125));
        assert!(!result.exists());
    }

}
