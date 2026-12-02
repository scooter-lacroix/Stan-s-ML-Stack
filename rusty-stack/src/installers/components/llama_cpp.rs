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

const VERIFIED_VISIBILITY_FILENAME: &str = ".mlstack-verified-rocr-visible-devices";
const SCOPE_REQUIRED_FILENAME: &str = ".mlstack-require-verified-gpu-scope";

/// Reviewed Bonsai fork revision with the CPU build fix used for the binary release.
/// Explicit repository and branch overrides remain untouched.
const DEFAULT_SOURCE_REVISION: &str = "8317454b64456fd372b21f6218f435376578b49c";
#[cfg(any(unix, test))]
const PUBLIC_RELEASE_SHA256: &str =
    "2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7";

/// Build directory for CMake source builds.
const DEFAULT_BUILD_DIR: &str = "/tmp/llama-cpp-rocm-build";

/// Install prefix for llama.cpp binaries.
const DEFAULT_INSTALL_PREFIX: &str = ".mlstack/components/llama-cpp";
const ACTIVE_GENERATION: &str = "active";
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
    _build_targets: Vec<String>,
    sha256: String,
}

fn uses_default_llama_source(config: &LlamaCppConfig) -> bool {
    config.repo_url() == DEFAULT_REPO_URL && config.branch == DEFAULT_BRANCH
}

#[cfg(any(unix, test))]
fn verified_public_asset(manifest: PublicLlamaManifest, revision: &str) -> Option<String> {
    (manifest.source_revision == revision
        && manifest.sha256.eq_ignore_ascii_case(PUBLIC_RELEASE_SHA256))
    .then_some(manifest.sha256)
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
}

impl Default for LlamaCppInstaller {
    fn default() -> Self {
        Self::new(LlamaCppConfig::default())
    }
}

impl LlamaCppInstaller {
    /// Create a new installer with the given config.
    pub fn new(config: LlamaCppConfig) -> Self {
        Self { config }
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
    fn record_verified_rocr_scope(&self, home: &str, scope: Option<&str>) -> Result<(), String> {
        let Some(rocr) = scope else {
            return Ok(());
        };
        let path = self.config.install_prefix_path(home).join(VERIFIED_VISIBILITY_FILENAME);
        let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&path)
            .map_err(|err| format!("create launcher device scope {}: {err}", path.display()))?;
        writeln!(file, "{rocr}")
            .and_then(|()| file.sync_all())
            .and_then(|()| fs::File::open(self.config.install_prefix_path(home))?.sync_all())
            .map_err(|err| format!("write launcher device scope {}: {err}", path.display()))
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
            resolve_active_generation_shell()
        } else {
            String::new()
        };
        let tool_select = if tool.is_empty() {
            "case \"${0##*/}\" in\n    llama-cli) LLAMA_TOOL=llama-cli ;;\n    llama-bench) LLAMA_TOOL=llama-bench ;;\n    *) LLAMA_TOOL=llama-server ;;\nesac\n".to_string()
        } else {
            format!("LLAMA_TOOL={}\n", shell_single_quote(tool))
        };
        let visibility_setup = llama_visibility_mask_shell("\"$HOME/.mlstack_env\"");
        let device_scope = verified_rocr_scope_shell();
        let library_setup = llama_library_path_setup();
        format!(
            "#!/bin/sh\n# rusty-stack Rusty Llama launcher: run llama-server with the stack env.\n{visibility_setup}LLAMA_HOME={home_expr}\nLLAMA_ROOT=$LLAMA_HOME\n{resolve_active}{device_scope}{library_setup}{tool_select}exec \"$LLAMA_HOME/bin/$LLAMA_TOOL\" \"$@\"\n"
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

        let mut generation = new_generation(&generations)?;
        let mut candidate = self.generation_config(generation.path())?;
        let strategy = candidate
            .check_pinned_public_release(home)
            .map(InstallStrategy::Prebuilt)
            .unwrap_or_else(|| candidate.resolve_install_strategy(home, None));
        let shared = crate::installer::load_mlstack_env_exports(home);
        let [(_, rocr), _, _] = crate::installer::selected_gpu_visibility(&shared);
        let inventory = crate::gpu::detect_amd_gpus();
        let require_scope = mixed_amd_gpu_topology(&inventory) || scope_required(&root)?;
        let planned_scope = || verified_generation_scope(&inventory, rocr.as_deref(), require_scope);
        let build_source = match strategy {
            InstallStrategy::Prebuilt(plan) => {
                progress(format!(
                    "llama-cpp install strategy selected: prebuilt ({})",
                    plan.arch
                ));
                let startup = match candidate.download_prebuilt_binary_in_home(&plan, home) {
                    Ok(()) => {
                        // A missing device identity cannot be repaired by rebuilding
                        // the same program. Stop before verification or publication.
                        candidate.record_verified_rocr_scope(home, planned_scope()?)?;
                        candidate.verify_generation_startup(home)
                    }
                    Err(err) => Err(err),
                };
                match startup {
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
            let scope = planned_scope()?;
            // Keep independent builds out of the historical shared /tmp path.
            let build = tempfile::Builder::new()
                .prefix("llama-build-")
                .tempdir()
                .map_err(|e| format!("create llama.cpp build tree: {e}"))?;
            candidate.config.build_dir = Some(utf8_path(&build.path().join("source"))?.into());
            candidate.run_source_install_inner(home, false)?;
            candidate.record_verified_rocr_scope(home, scope)?;
            candidate.verify_generation_startup(home)?;
        }
        let verification = verify_binary_from_bin(
            home,
            &root,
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
        if require_scope {
            require_verified_scope(&root)?;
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
        Ok(Self::new(config))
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
        if scope_required(root)? && !fs::symlink_metadata(generation.path().join(VERIFIED_VISIBILITY_FILENAME))
            .is_ok_and(|meta| meta.is_file())
        {
            return Err("cannot activate a generation without its verified GPU scope".into());
        }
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
    fn check_pinned_public_release(&self, home: &str) -> Option<PrebuiltInstallPlan> {
        if !cfg!(all(target_os = "linux", target_arch = "x86_64"))
            || !uses_default_llama_source(&self.config)
        {
            return None;
        }

        let archive = "llama-hip-linux-x86_64.tar.gz";
        let manifest = "llama-hip-linux-x86_64.json";
        let tag = format!("llama-hip-{DEFAULT_SOURCE_REVISION}");
        let base = format!("{PUBLIC_RELEASE_DOWNLOADS}/{tag}");
        const MANIFEST_LIMIT: usize = 16 * 1024;
        let file = NamedTempFile::new().ok()?;
        let url = format!("{base}/{manifest}?download=1");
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
        let home = std::env::var("HOME").map_err(|_| {
            "Cannot verify prebuilt runtime linkage without HOME; use the in-home installer path"
                .to_string()
        })?;
        self.download_prebuilt_binary_in_home(plan, &home)
    }

    fn download_prebuilt_binary_in_home(
        &self,
        plan: &PrebuiltInstallPlan,
        home: &str,
    ) -> Result<(), String> {
        self.extract_prebuilt_binary(plan)?;
        verify_binary_linkage(home, &plan.binary_path)
    }

    /// Download, checksum, and extract an archive without asserting runtime
    /// readiness. This allows delivery/extraction to be validated separately
    /// from ROCm library availability on the current host.
    fn extract_prebuilt_binary(&self, plan: &PrebuiltInstallPlan) -> Result<(), String> {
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
        let start = Instant::now();
        #[cfg(unix)]
        let public = if manifest.is_none() {
            self.check_pinned_public_release(home)
        } else {
            None
        };
        #[cfg(not(unix))]
        let public = None;
        let strategy = public
            .map(InstallStrategy::Prebuilt)
            .unwrap_or_else(|| self.resolve_install_strategy(home, manifest));
        match strategy {
            InstallStrategy::Prebuilt(plan) => match self.download_prebuilt_binary_in_home(&plan, home) {
                Ok(()) => {
                    self.submit_telemetry(home, start, true, Some(&plan.binary_path))
                        .ok();
                    Ok(())
                }
                Err(err) if err.contains("checksum mismatch") => {
                    log_warn(&format!("{err} Falling back to source compile."));
                    let result = self.run_source_install(home);
                    if result.is_ok() {
                        self.submit_telemetry(home, start, false, None).ok();
                    }
                    result
                }
                Err(err) => {
                    log_warn(&format!(
                        "Prebuilt download or runtime verification failed; using source compile: {err}"
                    ));
                    let result = self.run_source_install(home);
                    if result.is_ok() {
                        self.submit_telemetry(home, start, false, None).ok();
                    }
                    result
                }
            },
            InstallStrategy::Source(plan) => {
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
        self.run_source_install_inner(home, true)
    }

    fn run_source_install_inner(&self, home: &str, legacy_cleanup: bool) -> Result<(), String> {
        // Fail closed before touching the install prefix, downloading source, or
        // creating build output. Channel target lists are unions, so a known
        // GPU family is not enough: the selected exact architecture must occur
        // in the effective CMake GPU_TARGETS list.
        if let Some(error) = source_build_target_error(&self.config.gpu_arch, &self.config.channel) {
            return Err(error);
        }
        let shared = crate::installer::load_mlstack_env_exports(home);
        let [(_, rocr), (_, hip), (_, cuda)] = crate::installer::selected_gpu_visibility(&shared);
        validate_source_device_coverage(
            &self.config.gpu_arch,
            &self.config.channel,
            &crate::gpu::detect_amd_gpus(),
            rocr.as_deref(),
            hip.as_deref(),
            cuda.as_deref(),
        )?;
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
                verify_binary_linkage(home, &bin_path)?;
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
        &Path::new(home).join(DEFAULT_INSTALL_PREFIX),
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
fn verify_binary_linkage(home: &str, binary_path: &Path) -> Result<(), String> {
    if !binary_path.exists() {
        return Err(format!(
            "Binary not found at {} — install may have failed",
            binary_path.display()
        ));
    }

    let lib_dir = binary_path
        .parent()
        .and_then(Path::parent)
        .map(|prefix| prefix.join("lib"))
        .ok_or_else(|| format!("Cannot determine install lib directory for {}", binary_path.display()))?;

    // Match the launcher's loader setup exactly. Injecting /opt/rocm/lib here
    // could validate a different provider than the executable will actually use.
    let env_file = Path::new(home).join(".mlstack_env");
    let env_setup = format!(
        "{}\nLLAMA_HOME={}\nexport LLAMA_HOME\n{}{}",
        llama_visibility_mask_shell(&shell_single_quote(&env_file.display().to_string())),
        shell_single_quote(&lib_dir.parent().unwrap_or(Path::new(".")).display().to_string()),
        verified_rocr_scope_shell(),
        llama_library_path_setup(),
    );

    let ldd_output = |path: &Path| -> Result<String, String> {
        let script = format!("{}export LC_ALL=C\nexec ldd -- {}", env_setup, shell_single_quote(&path.display().to_string()));
        let output = std::process::Command::new("timeout")
            .args(["--kill-after=10", "30", "sh", "-c"])
            .arg(script)
            .env("HOME", home)
            .output()
            .map_err(|error| format!("failed to run ldd for {}: {error}", path.display()))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !output.status.success() {
            return Err(format!(
                "ldd failed for {} ({}): {}{}",
                path.display(), output.status, stdout.trim(),
                if stderr.trim().is_empty() { String::new() } else { format!("; {}", stderr.trim()) }
            ));
        }
        if !stderr.trim().is_empty() {
            return Err(format!("ldd emitted loader diagnostics for {}: {}", path.display(), stderr.trim()));
        }
        let combined = stdout.into_owned();
        let unresolved = combined.lines().filter(|line| {
            line.split_once("=>").is_some_and(|(_, target)| target.trim() == "not found")
                || (line.contains("version") && line.contains("not found"))
        }).collect::<Vec<_>>();
        if !unresolved.is_empty() {
            return Err(format!("Unresolved shared library while checking {}: {}", path.display(), unresolved.join("; ")));
        }
        Ok(combined)
    };

    fn versioned_soname_matches(soname: &str, family: &str) -> bool {
        soname == family || soname.strip_prefix(family).is_some_and(|suffix| {
            suffix.strip_prefix('.').is_some_and(|version|
                !version.is_empty() && version.chars().all(|c| c.is_ascii_digit() || c == '.')
            )
        })
    }

    fn has_resolved_rocm_provider(output: &str) -> bool {
        output.lines().any(|line| {
            let Some((soname, resolved)) = line.split_once("=>") else { return false; };
            let soname = soname.trim().to_ascii_lowercase();
            // Only the HIP runtime proves HIP linkage. ROCm siblings such as
            // HSA or rocBLAS can be present without an actual HIP backend.
            if !versioned_soname_matches(&soname, "libamdhip64.so") {
                return false;
            }
            // glibc reports a mapped address for both absolute and relative
            // provider paths. The sourced env can even change cwd, so validate
            // the loader's reported mapping, not a file in this Rust cwd.
            let Some((path, address)) = resolved.trim().rsplit_once(" (0x") else { return false; };
            !path.trim().is_empty()
                && address.strip_suffix(')').is_some_and(|hex| {
                    u64::from_str_radix(hex, 16).is_ok_and(|address| address != 0)
                })
        })
    }

    fn has_cuda_provider(output: &str) -> bool {
        output.lines().any(|line| {
            line.split_once("=>").is_some_and(|(soname, _)| {
                let soname = soname.trim().to_ascii_lowercase();
                versioned_soname_matches(&soname, "libcuda.so")
                    || versioned_soname_matches(&soname, "libcudart.so")
                    || soname.starts_with("libnvidia-")
            })
        })
    }

    // Inspect every installed executable, not only llama-cli, since all of
    // them are exposed to users and each can have distinct dependencies.
    let hip_backend = lib_dir.join("libggml-hip.so");
    let backend_present = match fs::symlink_metadata(&hip_backend) {
        Ok(_) if hip_backend.is_file() => true,
        Ok(_) => return Err(format!("HIP backend library is invalid: {}", hip_backend.display())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => return Err(format!("cannot inspect HIP backend {}: {error}", hip_backend.display())),
    };

    let mut paths = vec![binary_path.to_path_buf()];
    for tool in ["llama-server", "llama-bench"] {
        let path = lib_dir.parent().unwrap_or(Path::new(".")).join("bin").join(tool);
        match fs::symlink_metadata(&path) {
            Ok(_) if path.is_file() => paths.push(path),
            Ok(_) => return Err(format!("llama.cpp executable is invalid: {}", path.display())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {},
            Err(error) => return Err(format!("cannot inspect llama.cpp executable {}: {error}", path.display())),
        }
    }
    if backend_present {
        paths.push(hip_backend.clone());
    }

    let mut cli_has_rocm = false;
    let mut backend_has_rocm = false;
    for path in &paths {
        let output = ldd_output(path)?;
        if has_cuda_provider(&output) {
            return Err(format!(
                "CUDA contamination detected: {} links against libcuda/cudart. \
                 The binary was built with CUDA instead of ROCm/HIP — check CMake.",
                path.display()
            ));
        }
        if path == binary_path {
            cli_has_rocm = has_resolved_rocm_provider(&output);
        }
        if backend_present && path == &hip_backend {
            backend_has_rocm = has_resolved_rocm_provider(&output);
            if !backend_has_rocm {
                return Err(format!("HIP backend {} has no resolved ROCm runtime provider", path.display()));
            }
        }
    }

    if cli_has_rocm || backend_has_rocm {
        Ok(())
    } else {
        Err(format!(
            "ROCm/HIP linkage not found in {} or its HIP backend. Expected a resolved ROCm provider.",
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
    root: &Path,
    program: &str,
    args: &[&str],
) -> std::io::Result<std::process::Output> {
    let env_file = format!("{}/.mlstack_env", home);
    // The tool's shared libs (libggml*.so) install to a sibling `lib/` dir
    // (bin/../lib), NOT beside the binary. Without LD_LIBRARY_PATH pointing
    // there, the loader can't find them and `llama-cli --help` / `llama-bench`
    // fail to even start — false verification failures. Add the sibling lib/.
    let library_setup = Path::new(program)
        .parent()
        .and_then(|p| p.parent())
        .map(|prefix| {
            format!(
                "LLAMA_HOME={}\nLLAMA_ROOT={}\nexport LLAMA_HOME\n{}{}",
                shell_single_quote(&prefix.display().to_string()),
                shell_single_quote(&root.display().to_string()),
                verified_rocr_scope_shell(),
                if prefix.join("lib").is_dir() { llama_library_path_setup() } else { "" },
            )
        })
        .unwrap_or_default();
    // Single-quote every home-derived path interpolated into the bash script
    // (env_file, program) — they all come from `home`, so a home containing a
    // `'` would otherwise break the `source`/`exec` and produce a spurious
    // verification failure (and a static-analysis command-injection flag).
    let mut script = format!(
        "{}\n{}exec {}",
        llama_visibility_mask_shell(&shell_single_quote(&env_file)),
        library_setup,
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

fn llama_visibility_mask_shell(quoted_env_file: &str) -> String {
    crate::gpu::source_gpu_environment_shell(quoted_env_file)
}

#[cfg(unix)]
fn is_canonical_uuid_mask(mask: &str) -> bool {
    let mut seen = std::collections::HashSet::new();
    mask.split(',').all(|token| {
        token.strip_prefix("GPU-").is_some_and(|uuid| {
            !uuid.is_empty() && uuid.bytes().all(|byte| byte.is_ascii_hexdigit())
                && seen.insert(uuid.to_ascii_lowercase())
        })
    })
}

#[cfg(unix)]
fn mixed_amd_gpu_topology(inventory: &[crate::gpu::AmdGpu]) -> bool {
    inventory.iter().any(|gpu| gpu.is_integrated)
        && inventory.iter().any(|gpu| !gpu.is_integrated)
}

#[cfg(unix)]
fn verified_generation_scope<'a>(
    inventory: &[crate::gpu::AmdGpu],
    rocr: Option<&'a str>,
    required: bool,
) -> Result<Option<&'a str>, String> {
    // Verify the full physical layer independently of relative overrides.
    // A narrowed HIP subset retains the positions in this original base.
    let scope = rocr.filter(|mask| is_canonical_uuid_mask(mask) && mask.split(',').all(|token| {
        let mut matches = inventory.iter().filter(|gpu| {
            gpu.uuid.as_deref().is_some_and(|uuid| uuid.eq_ignore_ascii_case(token))
        });
        matches.next().is_some_and(|gpu| !gpu.is_integrated)
            && matches.next().is_none()
    }));
    if required && scope.is_none() {
        return Err("cannot activate llama.cpp without a verified discrete GPU scope; set ROCR_VISIBLE_DEVICES to the discrete GPU UUIDs".into());
    }
    Ok(scope)
}

#[cfg(unix)]
fn scope_required(root: &Path) -> Result<bool, String> {
    match fs::symlink_metadata(root.join(SCOPE_REQUIRED_FILENAME)) {
        Ok(_) => Ok(true),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(format!("inspect required GPU scope: {err}")),
    }
}

/// Keep requiring a scope when rolling back to a generation that did not
/// record one. This policy belongs to the install, not the active pointer.
#[cfg(unix)]
fn require_verified_scope(root: &Path) -> Result<(), String> {
    match fs::OpenOptions::new().write(true).create_new(true)
        .open(root.join(SCOPE_REQUIRED_FILENAME))
    {
        Ok(file) => file.sync_all().and_then(|()| fs::File::open(root)?.sync_all())
            .map_err(|err| format!("persist required GPU scope: {err}")),
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(err) => Err(format!("record required GPU scope: {err}")),
    }
}

fn resolve_active_generation_shell() -> String {
    format!(
        "_has_active=\nif [ -L \"$LLAMA_HOME/{ACTIVE_GENERATION}\" ] || [ -e \"$LLAMA_HOME/{ACTIVE_GENERATION}\" ]; then\n    _has_active=1\n    LLAMA_HOME=$(CDPATH= cd -P \"$LLAMA_HOME/{ACTIVE_GENERATION}\" && pwd -P) || exit 1\nfi\n"
    )
}

/// Use the launcher policy and pin the binary so Python cannot re-read a
/// switched active pointer while still using the old generation's scope.
pub(crate) fn benchmark_device_scope_shell() -> String {
    format!(
        "LLAMA_HOME=\"$HOME/{DEFAULT_INSTALL_PREFIX}\"\nLLAMA_ROOT=$LLAMA_HOME\n{}{}\
         _llama_bench=\"$LLAMA_HOME/bin/llama-bench\"\n\
         if [ ! -x \"$_llama_bench\" ] || [ ! -f \"$_llama_bench\" ]; then\n\
             _llama_bench=\n\
             if [ -z \"$_has_active\" ]; then\n\
                 _llama_bench=$(type -P llama-bench) || _llama_bench=\n\
             fi\n\
         fi\n\
         export RUSTY_STACK_LLAMA_BENCH=\"$_llama_bench\"\n",
        resolve_active_generation_shell(),
        verified_rocr_scope_shell(),
    )
}

/// Apply the UUID bound of the active generation with the original caller masks.
fn verified_rocr_scope_shell() -> String {
    let script = r#"
_scope_file="$LLAMA_HOME/REPLACE_VISIBILITY_FILENAME"
if [ -e "$_scope_file" ] || [ -L "$_scope_file" ]; then
    if [ -L "$_scope_file" ] || [ ! -f "$_scope_file" ]; then
        echo "[gpu-visibility] cannot read the installed GPU scope" >&2; exit 125
    fi
    {
        if ! IFS= read -r _scope || IFS= read -r _scope_extra || [ -n "$_scope_extra" ]; then
            echo "[gpu-visibility] invalid installed GPU scope record" >&2; exit 125
        fi
    } < "$_scope_file" || exit 125
    _scope_key=$(printf '%s' "$_scope" | LC_ALL=C tr A-F a-f) || exit 125
    _scope_tail=$_scope_key
    _scope_seen=,
    while :; do
        _scope_token=${_scope_tail%%,*}
        case "$_scope_token" in GPU-?*) ;; *) exit 125 ;; esac
        _scope_hex=${_scope_token#GPU-}
        case "$_scope_hex" in *[!A-Fa-f0-9]*) exit 125 ;; esac
        case "$_scope_seen" in *",$_scope_hex,"*) exit 125 ;; esac
        _scope_seen=$_scope_seen$_scope_hex,
        case "$_scope_tail" in *,*) _scope_tail=${_scope_tail#*,} ;; *) break ;; esac
    done
    if [ -n "$_had_rocr" ] && [ "$_saved_rocr" != "$_scope" ]; then
        _caller_key=$(printf '%s' "$_saved_rocr" | LC_ALL=C tr A-F a-f) || exit 125
        if [ "$_caller_key" != "$_scope_key" ]; then
            echo "[gpu-visibility] the requested ROCr mask differs from this generation's GPU scope" >&2; exit 125
        fi
    fi
    if [ -z "$_had_rocr$_had_hip$_had_cuda" ] && [ "${ROCR_VISIBLE_DEVICES-}" != "$_scope" ]; then
        _effective_key=$(printf '%s' "${ROCR_VISIBLE_DEVICES-}" | LC_ALL=C tr A-F a-f) || exit 125
        if [ "$_effective_key" != "$_scope_key" ]; then
            unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
        fi
    fi
    ROCR_VISIBLE_DEVICES=$_scope; export ROCR_VISIBLE_DEVICES
elif [ -n "${LLAMA_ROOT-}" ] &&
     { [ -e "$LLAMA_ROOT/REPLACE_REQUIRED_FILENAME" ] || [ -L "$LLAMA_ROOT/REPLACE_REQUIRED_FILENAME" ]; }; then
    echo "[gpu-visibility] this generation has no verified GPU scope" >&2; exit 125
fi
"#;
    script.replace("REPLACE_VISIBILITY_FILENAME", VERIFIED_VISIBILITY_FILENAME)
        .replace("REPLACE_REQUIRED_FILENAME", SCOPE_REQUIRED_FILENAME)
}

/// Add the active install's library directory exactly as the public launcher
/// does, retaining an existing path without creating an empty element.
fn llama_library_path_setup() -> &'static str {
    "case \"${LD_LIBRARY_PATH:-}\" in\n\
     \"$LLAMA_HOME/lib\"|\"$LLAMA_HOME/lib\":*) ;;\n\
     *) export LD_LIBRARY_PATH=\"$LLAMA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\" ;;\n\
     esac\n"
}

/// Wrap `s` in POSIX single quotes, escaping any embedded single quote via the
/// standard `'\''` sequence. Used for values interpolated into `bash -c`
/// scripts so a value containing shell-special characters (notably `'` in a
/// home-directory path) cannot break or inject into the script.
fn shell_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

pub fn verify_installed_binary(home: &str, fork_dir: &str) -> PostInstallVerification {
    let root = Path::new(home).join(DEFAULT_INSTALL_PREFIX);
    verify_binary_from_bin(home, &root, fork_dir, &resolve_install_bin_dir(home), false)
}

fn verify_binary_from_bin(
    home: &str,
    root: &Path,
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
            root,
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
                run_rocm_tool_with_env(home, root, bench_path.to_str().unwrap_or(""), &bench_args)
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
        if let Ok(out) = run_rocm_tool_with_env(home, root, rdna3_path.to_str().unwrap_or(""), &[]) {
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
/// not gate downloads of the pinned default prebuilt.
fn source_build_target_error(gpu_arch: &str, channel: &str) -> Option<String> {
    if gpu_arch.trim().is_empty() {
        return Some("Source compilation requires a non-empty GPU_ARCH. Set GPU_ARCH to the target for this build.".into());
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

fn validate_source_device_coverage(
    gpu_arch: &str,
    channel: &str,
    inventory: &[crate::gpu::AmdGpu],
    rocr: Option<&str>,
    hip: Option<&str>,
    cuda: Option<&str>,
) -> Result<(), String> {
    let (devices, error) = crate::gpu::select_discrete_gpus_for_visibility(inventory, rocr, hip, cuda);
    if let Some(error) = error {
        return Err(format!("Cannot resolve source-build device selection: {error}"));
    }
    let channel = RocmChannel::parse_channel(channel);
    let targets = HipArchs::from_gpu_arch(gpu_arch).gpu_targets_for_channel(channel.label());
    for device in devices {
        if !device.gfx_arch.as_deref().is_some_and(|arch| targets.split(';').any(|target| target == arch)) {
            return Err(format!(
                "Source-build targets {targets} do not cover the selected device at {}; adjust the source target or device selection before compiling.",
                device.pci_slot,
            ));
        }
    }
    Ok(())
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    #[path = "llama_cpp_linkage_tests.rs"]
    mod linkage_tests;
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
    fn source_validation_checks_exposed_devices_not_hidden_or_integrated_devices() {
        let gpu = |pci_slot: &str, ordinal, arch: &str, is_integrated| crate::gpu::AmdGpu {
            pci_slot: pci_slot.into(),
            pci_device_id: String::new(),
            marketing_name: None,
            gfx_arch: Some(arch.into()),
            is_integrated,
            uuid: None,
            runtime_gpu_ordinal: Some(ordinal),
            vram_bytes: None,
        };
        let gpus = [
            gpu("01:00.0", 0, "gfx1103", true),
            gpu("02:00.0", 1, "gfx1100", false),
            gpu("03:00.0", 2, "gfx1200", false),
        ];
        assert!(validate_source_device_coverage(
            "gfx1100", "latest", &gpus, Some("1,2"), None, None,
        ).unwrap_err().contains("03:00.0"));
        assert!(validate_source_device_coverage(
            "gfx1100", "latest", &gpus, Some("1,2"), Some("0"), Some("1"),
        ).is_ok());
        assert!(validate_source_device_coverage(
            "gfx1100", "latest", &gpus, None, None, Some("1"),
        ).is_ok());
    }

    #[test]
    fn blank_source_target_fails_before_network_or_build_commands() {
        for gpu_arch in ["", " ", "\t"] {
            let installer = LlamaCppInstaller::new(LlamaCppConfig {
                gpu_arch: gpu_arch.into(),
                ..Default::default()
            });
            let commands = installer.build_commands("/tmp/test-home");
            assert_eq!(commands.len(), 1);
            assert_eq!(commands[0].program, "sh");
            assert!(commands[0].args[1].contains("Source compilation requires a non-empty GPU_ARCH"));
            assert!(!commands[0].args[1].contains("git clone"));
        }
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
            _build_targets: vec!["gfx1100".into(), "gfx1101".into()],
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
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "downloads the pinned public GitHub release; no GPU runtime test"]
    fn public_release_downloads_and_extracts_the_exact_archive() {
        let prefix = tempfile::tempdir().unwrap();
        let installer = LlamaCppInstaller::new(LlamaCppConfig {
            gpu_arch: "gfx1201".into(),
            channel: "legacy".into(),
            install_prefix: Some(prefix.path().to_string_lossy().into_owned()),
            ..Default::default()
        });
        let plan = installer
            .check_pinned_public_release(prefix.path().to_str().unwrap())
            .expect("public release metadata must be anonymously reachable and pinned");
        assert_eq!(plan.sha256, PUBLIC_RELEASE_SHA256);
        assert_eq!(plan.install_prefix, prefix.path().to_str().unwrap());

        installer.extract_prebuilt_binary(&plan).unwrap();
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
        let result = verify_binary_linkage("/tmp", std::path::Path::new("/nonexistent/binary"));
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("not found"));
    }

    #[test]
    fn test_verify_binary_linkage_no_panic() {
        // Test with a known binary (bash) — should fail on ROCm linkage check
        // but should NOT panic
        let home = tempfile::tempdir().unwrap();
        let result = verify_binary_linkage(home.path().to_str().unwrap(), std::path::Path::new("/usr/bin/bash"));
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
        let relative_only = std::process::Command::new(&launcher)
            .env_clear()
            .env("HOME", home)
            .env("MASK_RESULT", &result)
            .env("HIP_VISIBLE_DEVICES", "1")
            .output()
            .unwrap();
        assert!(relative_only.status.success());
        assert_eq!(fs::read_to_string(&result).unwrap(), "0,1\n1\nUNSET\n");

        let status = std::process::Command::new(&launcher)
            .env("HOME", home)
            .env("MASK_RESULT", &result)
            .env("ROCR_VISIBLE_DEVICES", "")
            .env("HIP_VISIBLE_DEVICES", "GPU-abc")
            .env_remove("CUDA_VISIBLE_DEVICES")
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(fs::read_to_string(&result).unwrap(), "\nGPU-abc\nUNSET\n");
        fs::write(prefix.join(VERIFIED_VISIBILITY_FILENAME), "GPU-abc\n").unwrap();
        let run_scoped = |rocr: Option<&str>| {
            let mut cmd = std::process::Command::new(&launcher);
            cmd.env_clear()
                .env("HOME", home)
                .env("MASK_RESULT", &result)
                .env("HIP_VISIBLE_DEVICES", "0");
            if let Some(rocr) = rocr { cmd.env("ROCR_VISIBLE_DEVICES", rocr); }
            cmd.output().unwrap()
        };
        assert!(run_scoped(None).status.success());
        assert_eq!(fs::read_to_string(&result).unwrap(), "GPU-abc\n0\nUNSET\n");
        assert_eq!(run_scoped(Some("GPU-def")).status.code(), Some(125));

    }

    #[cfg(unix)]
    #[test]
    fn active_launcher_reads_the_device_scope_of_each_generation() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let inst = LlamaCppInstaller::with_defaults();
        let root = inst.config.install_prefix_path(home);
        fs::create_dir_all(&root).unwrap();
        let launcher = tmp.path().join("llama-serve");
        fs::write(&launcher, inst.launcher_script()).unwrap();
        fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755)).unwrap();

        let generations = root.join(GENERATIONS_DIR);
        fs::create_dir_all(&generations).unwrap();
        let first = fake_generation(&generations, r#"printf '%s' "${ROCR_VISIBLE_DEVICES-}""#);
        let second = fake_generation(&generations, r#"printf '%s' "${ROCR_VISIBLE_DEVICES-}""#);
        fs::write(first.path().join(VERIFIED_VISIBILITY_FILENAME), "GPU-aaa\n").unwrap();
        fs::write(second.path().join(VERIFIED_VISIBILITY_FILENAME), "GPU-bbb\n").unwrap();
        let active = root.join(ACTIVE_GENERATION);
        for (generation, expected) in [(first.path(), b"GPU-aaa"), (second.path(), b"GPU-bbb"), (first.path(), b"GPU-aaa")] {
            if active.is_symlink() { fs::remove_file(&active).unwrap(); }
            symlink(generation, &active).unwrap();
            let output = std::process::Command::new(&launcher)
                .env_clear().env("HOME", home).output().unwrap();
            assert!(output.status.success(), "{output:?}");
            assert_eq!(output.stdout, expected);
        }
    }

    #[cfg(unix)]
    #[test]
    fn mixed_host_requires_unique_discrete_uuid_scope() {
        let gpu = |uuid: &str, ordinal, is_integrated| crate::gpu::AmdGpu {
            pci_slot: String::new(),
            pci_device_id: String::new(),
            marketing_name: None,
            gfx_arch: None,
            vram_bytes: None,
            is_integrated,
            uuid: Some(uuid.into()),
            runtime_gpu_ordinal: Some(ordinal),
        };
        let apu = gpu("GPU-abc", 0, true);
        let discrete = gpu("GPU-def", 1, false);
        let inventory = [apu, discrete.clone()];
        assert!(mixed_amd_gpu_topology(&inventory));
        assert!(!mixed_amd_gpu_topology(std::slice::from_ref(&discrete)));
        for unverified in [None, Some("1"), Some("GPU-abc"), Some("GPU-abc,GPU-def"), Some("GPU-bad")] {
            assert!(verified_generation_scope(&inventory, unverified, true).is_err(), "{unverified:?}");
        }
        assert_eq!(verified_generation_scope(&inventory, Some("GPU-def"), true).unwrap(), Some("GPU-def"));
        assert_eq!(verified_generation_scope(&inventory, Some("GPU-DEF"), true).unwrap(), Some("GPU-DEF"));
        assert_eq!(verified_generation_scope(&[discrete], None, false).unwrap(), None);
        let ambiguous = [inventory[1].clone(), gpu("GPU-DEF", 2, false)];
        assert!(verified_generation_scope(&ambiguous, Some("GPU-def"), true).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn scope_required_blocks_unscoped_activation_and_rollback_before_child() {
        use std::os::unix::fs::symlink;
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().to_str().unwrap();
        let inst = LlamaCppInstaller::with_defaults();
        let root = inst.config.install_prefix_path(home);
        let generations = root.join(GENERATIONS_DIR);
        let public = tmp.path().join(".mlstack/bin");
        fs::create_dir_all(&generations).unwrap();
        fs::create_dir_all(&public).unwrap();
        fs::write(tmp.path().join(".mlstack_env"), "export ROCR_VISIBLE_DEVICES=1\n").unwrap();
        let active = root.join(ACTIVE_GENERATION);
        let old = fake_generation(&generations, "printf '%s' old");
        symlink(old.path(), &active).unwrap();
        require_verified_scope(&root).unwrap();
        let unscoped = fake_generation(&generations, "printf '%s' bad");
        assert!(inst.publish_generation(home, &root, &public, unscoped)
            .unwrap_err().contains("without its verified GPU scope"));
        assert_eq!(fs::read_link(&active).unwrap(), old.path());

        let verified = fake_generation(&generations, "printf '%s' \"$ROCR_VISIBLE_DEVICES\"");
        inst.generation_config(verified.path()).unwrap()
            .record_verified_rocr_scope(home, Some("GPU-def")).unwrap();
        assert!(!root.join(VERIFIED_VISIBILITY_FILENAME).exists());
        inst.publish_generation(home, &root, &public, verified).unwrap();
        let run = || std::process::Command::new(public.join(LAUNCHER_NAME))
            .env_clear().env("PATH", "/usr/bin:/bin").env("HOME", home).output().unwrap();
        assert_eq!(run().stdout, b"GPU-def");
        fs::remove_file(&active).unwrap();
        symlink(old.path(), &active).unwrap();
        let rollback = run();
        assert_eq!(rollback.status.code(), Some(125));
        assert!(rollback.stdout.is_empty());
        assert!(String::from_utf8_lossy(&rollback.stderr).contains("no verified GPU scope"));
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
}
