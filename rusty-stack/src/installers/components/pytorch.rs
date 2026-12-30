//! PyTorch installer — ports `scripts/install_pytorch_rocm.sh`.
//!
//! Constructs correct pip install commands with the right index URL for
//! ROCm version + Python version wheel selection.
//!
//! # Validation Assertion
//!
//! - **VAL-INSTALL-003**: PyTorch installer correct wheel selection

use std::fmt;

// ===========================================================================
// Types
// ===========================================================================

/// PyTorch release channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TorchChannel {
    /// Stable releases only.
    Stable,
    /// Latest (stable fallback to nightly).
    Latest,
    /// Nightly builds.
    Nightly,
}

impl fmt::Display for TorchChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TorchChannel::Stable => write!(f, "stable"),
            TorchChannel::Latest => write!(f, "latest"),
            TorchChannel::Nightly => write!(f, "nightly"),
        }
    }
}

impl TorchChannel {
    /// Parse from a choice number (1-3).
    pub fn from_choice(choice: u8) -> Option<Self> {
        match choice {
            1 => Some(TorchChannel::Stable),
            2 => Some(TorchChannel::Latest),
            3 => Some(TorchChannel::Nightly),
            _ => None,
        }
    }
}

/// AMD's PyTorch wheel index for ROCm 7.14 (TheRock) releases.
pub const AMD_WHL_MULTI_ARCH_INDEX: &str = "https://repo.amd.com/rocm/whl-multi-arch/";
/// AMD's PyTorch wheel index for ROCm 10.x (TheRock) releases.
pub const AMD_WHL_NEXT_INDEX: &str = "https://stable.repo.amd.com/rocm/whl-next/";

/// Installation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallMethod {
    /// Install globally.
    Global,
    /// Install in a virtual environment.
    Venv,
    /// Try global, fallback to venv.
    Auto,
}

impl fmt::Display for InstallMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InstallMethod::Global => write!(f, "global"),
            InstallMethod::Venv => write!(f, "venv"),
            InstallMethod::Auto => write!(f, "auto"),
        }
    }
}

/// Configuration for the PyTorch installer.
#[derive(Debug, Clone)]
pub struct PyTorchConfig {
    /// PyTorch release channel.
    pub channel: TorchChannel,
    /// Installation method.
    pub method: InstallMethod,
    /// Python binary to use.
    pub python_bin: String,
    /// Whether to force reinstall.
    pub force_reinstall: bool,
    /// Whether to run in dry-run mode.
    pub dry_run: bool,
}

impl Default for PyTorchConfig {
    fn default() -> Self {
        Self {
            channel: TorchChannel::Latest,
            method: InstallMethod::Auto,
            python_bin: "python3".to_string(),
            force_reinstall: false,
            dry_run: false,
        }
    }
}

/// A constructed pip install command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipCommand {
    /// The program to run.
    pub program: String,
    /// Arguments to pass.
    pub args: Vec<String>,
}

impl PipCommand {
    /// Format as a shell command string.
    pub fn to_command_string(&self) -> String {
        if self.args.is_empty() {
            self.program.clone()
        } else {
            format!("{} {}", self.program, self.args.join(" "))
        }
    }
}

// AMD installation guide documents the Linux triples on each TheRock runtime:
// https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html
// The audio release does not necessarily match the torch release.
type TorchTriple = (&'static str, &'static str, &'static str);
const ROCM_714: &[TorchTriple] = &[
    ("2.12.0", "0.27.0", "2.11.0"),
    ("2.11.0", "0.26.0", "2.11.0"),
    ("2.10.0", "0.25.0", "2.10.0"),
];
const ROCM_100: &[TorchTriple] = &[
    ("2.13.0", "0.28.0", "2.11.0.2"),
    ("2.12.0", "0.27.0", "2.11.0"),
    ("2.11.0", "0.26.0", "2.11.0"),
];
const ROCM_101: &[TorchTriple] = &[
    ("2.14.0", "0.29.0a0", "2.11.0.3"),
    ("2.13.0", "0.28.0", "2.11.0.2"),
    ("2.12.0", "0.27.0", "2.11.0"),
];
const ROCM_102: &[TorchTriple] = &[
    ("2.15.0", "0.29.2", "2.11.1"),
    ("2.14.0", "0.29.0", "2.11.0.3"),
    ("2.13.0", "0.28.0", "2.11.0.2"),
];

fn amd_wheel_matrix(rocm_version: &str) -> Option<(&'static str, &'static [TorchTriple])> {
    match rocm_version {
        "7.14.0" | "7.14.1" => Some((AMD_WHL_MULTI_ARCH_INDEX, ROCM_714)),
        "10.0.0" => Some((AMD_WHL_NEXT_INDEX, ROCM_100)),
        "10.1.0" => Some((AMD_WHL_NEXT_INDEX, ROCM_101)),
        "10.2.0" => Some((AMD_WHL_NEXT_INDEX, ROCM_102)),
        _ => None,
    }
}

/// A validated wheel triple from one AMD index for one exact ROCm runtime.
pub(crate) struct AmdTorchWheelPlan {
    /// Used to prevent subsequent PyPI dependency resolution replacing ROCm Torch.
    pub torch_pin: String,
    pub install: PipCommand,
    pub refresh: PipCommand,
}

/// The PyTorch installer.
pub struct PyTorchInstaller {
    config: PyTorchConfig,
}

impl PyTorchInstaller {
    /// Create a new PyTorch installer with the given config.
    pub fn new(config: PyTorchConfig) -> Self {
        Self { config }
    }

    /// Create with default config.
    pub fn with_defaults() -> Self {
        Self::new(PyTorchConfig::default())
    }

    // -----------------------------------------------------------------------
    // Index URL construction (VAL-INSTALL-003)
    // -----------------------------------------------------------------------

    /// Get the PyTorch index URL for a classic ROCm major.minor version.
    /// TheRock callers must use `amd_wheel_plan` with the full runtime version.
    ///
    /// Matches the logic in the original script:
    /// - ROCm 7.x: tries Radeon manylinux first, then PyTorch nightly
    /// - ROCm 6.4+: uses PyTorch nightly builds
    /// - ROCm 6.3: uses stable builds
    /// - ROCm 6.0-6.2: uses stable builds for 6.2
    /// - ROCm 5.x: uses stable builds for 5.7
    /// - Fallback: ROCm 6.3 stable
    pub fn legacy_index_url_for_rocm(&self, rocm_mm: &str) -> String {
        let mm: f32 = rocm_mm.parse().unwrap_or(7.2);
        if mm >= 7.0 {
            // PyTorch's OWN PEP 503 simple index for ROCm 7.x. NOT AMD's Radeon
            // manylinux listing (repo.radeon.com/rocm/manylinux/rocm-rel-X.Y/) —
            // that is a flat --find-links directory with no per-package /torch/
            // subpage, so `pip --index-url` against it fails with "No matching
            // distribution found for torch". PyTorch's index serves proper
            // manylinux wheels (torch-X.Y+rocm7.2) + torchvision/torchaudio.
            format!("https://download.pytorch.org/whl/rocm{rocm_mm}")
        } else if mm >= 6.4 {
            format!("https://download.pytorch.org/whl/nightly/rocm{rocm_mm}")
        } else if mm >= 6.3 {
            format!("https://download.pytorch.org/whl/rocm{rocm_mm}")
        } else if mm >= 6.0 {
            "https://download.pytorch.org/whl/rocm6.2".to_string()
        } else if mm >= 5.0 {
            "https://download.pytorch.org/whl/rocm5.7".to_string()
        } else {
            "https://download.pytorch.org/whl/rocm6.3".to_string()
        }
    }

    /// Get the PyTorch nightly index URL for a given ROCm version.
    pub fn nightly_index_url(&self, rocm_mm: &str) -> String {
        format!("https://download.pytorch.org/whl/nightly/rocm{rocm_mm}")
    }

    /// Get the Radeon manylinux index URL.
    pub fn radeon_index_url(&self, rocm_mm: &str) -> String {
        format!("https://repo.radeon.com/rocm/manylinux/rocm-rel-{rocm_mm}/")
    }

    /// Get the fallback index URL (ROCm 7.0 stable).
    pub fn fallback_index_url(&self) -> String {
        "https://download.pytorch.org/whl/rocm7.0".to_string()
    }

    // -----------------------------------------------------------------------
    // Command construction
    // -----------------------------------------------------------------------

    /// Resolve the exact AMD library set and construct interpreter-scoped
    /// commands. No generic version or fallback index is safe for TheRock.
    pub(crate) fn amd_wheel_plan(
        &self,
        rocm_version: &str,
        target_version: Option<&str>,
    ) -> Result<Option<AmdTorchWheelPlan>, String> {
        let mut parts = rocm_version.split('.');
        let major = parts.next().and_then(|v| v.parse::<u32>().ok());
        let minor = parts.next().and_then(|v| v.parse::<u32>().ok());
        let is_amd_wheel_family = matches!(major, Some(m) if m >= 10)
            || matches!((major, minor), (Some(7), Some(m)) if m >= 13);
        let Some((index, releases)) = amd_wheel_matrix(rocm_version) else {
            if is_amd_wheel_family {
                return Err(format!(
                    "No verified AMD PyTorch wheel set for ROCm {rocm_version}; refusing to use a different ROCm release"
                ));
            }
            return Ok(None);
        };

        let target_version = target_version.map(str::trim).filter(|v| !v.is_empty());
        let local = format!("+rocm{rocm_version}");
        let (torch, vision, audio) = match target_version {
            Some(target) => {
                let public = target.strip_suffix(&local).unwrap_or(target);
                *releases.iter().find(|(torch, _, _)| *torch == public)
                    .ok_or_else(|| {
                        let supported = releases.iter().map(|(torch, _, _)| *torch)
                            .collect::<Vec<_>>().join(", ");
                        format!(
                            "Planned PyTorch {target} has no verified wheel set for ROCm {rocm_version} (supported: {supported}); no packages were changed"
                        )
                    })?
            }
            None => releases[0],
        };

        // AMD's rocm selector is intentionally sdist-only; all other
        // dependencies, including the trio, must remain wheels. Only the
        // selector can build, using the already provisioned setuptools/wheel.
        let mut args = ["-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
            "--require-virtualenv", "install", "--no-cache-dir", "--only-binary=:all:",
            "--no-binary=rocm", "--no-build-isolation", "--check-build-dependencies",
            "--index-url", index]
            .into_iter().map(str::to_string).collect::<Vec<_>>();
        args.extend([
            format!("torch[device-all]=={torch}{local}"),
            format!("torchvision[device-all]=={vision}{local}"),
            format!("torchaudio=={audio}{local}"),
        ]);
        let install = PipCommand { program: self.config.python_bin.clone(), args };
        let mut refresh = install.clone();
        // First resolve/install the exact dependency graph without a purge. A
        // deliberate same-version refresh only reinstalls the three libraries,
        // not every already-satisfied dependency in the managed environment.
        refresh.args.extend(["--force-reinstall".into(), "--no-deps".into()]);
        Ok(Some(AmdTorchWheelPlan {
            torch_pin: format!("torch=={torch}{local}"),
            install,
            refresh,
        }))
    }


    /// Construct the classic ROCm command (TheRock needs exact wheel triples).
    ///
    /// This matches the original script's pip install logic:
    /// - Uses `uv pip install` if uv is available
    /// - Uses `python3 -m pip install` as fallback
    /// - Adds `--index-url` for the correct ROCm wheel index
    /// - Adds `--break-system-packages` for global installs
    /// - Installs torch, torchvision, torchaudio
    ///
    /// `target_version` (the planner/manifest target) pins torch to an exact
    /// version + `--upgrade` for update-driven installs, so pip actually advances
    /// the installed wheel instead of no-op'ing on an already-satisfied one. A
    /// `None`/empty target (fresh TUI install) leaves torch unpinned → latest.
    /// PEP 440: `torch==2.13.0` matches the ROCm wheel `2.13.0+rocm7.2`, so the
    /// pin resolves on the PyTorch ROCm index.
    pub fn build_legacy_install_command(
        &self,
        rocm_mm: &str,
        use_uv: bool,
        target_version: Option<&str>,
    ) -> PipCommand {
        let index_url = self.legacy_index_url_for_rocm(rocm_mm);
        let is_global = self.config.method == InstallMethod::Global
            || self.config.method == InstallMethod::Auto;

        // For global installs, always use python3 -m pip with --break-system-packages
        // instead of `uv pip install --system`, which fails on uv-managed Python
        // installations with "externally managed" errors.
        let effective_use_uv = use_uv && !is_global;

        let mut args = Vec::new();

        if effective_use_uv {
            args.push("pip".to_string());
            args.push("install".to_string());
        } else {
            args.push("-m".to_string());
            args.push("pip".to_string());
            args.push("install".to_string());
            if is_global {
                args.push("--break-system-packages".to_string());
            }
        }

        args.push("--no-cache".to_string());
        // Pin to the exact target + upgrade for update-driven installs. Without
        // this pip sees the installed wheel as already satisfying an unpinned
        // `torch` and exits 0 with the OLD version still active (the false-success
        // root cause). torchvision/torchaudio stay unpinned so pip's resolver
        // picks versions compatible with the pinned torch.
        let pin = target_version.map(str::trim).filter(|v| !v.is_empty());
        if pin.is_some() {
            args.push("--upgrade".to_string());
        }
        args.push("--index-url".to_string());
        args.push(index_url);
        let torch_name = "torch";
        match pin {
            Some(v) => args.push(format!("{torch_name}=={v}")),
            None => args.push(torch_name.to_string()),
        }
        args.push("torchvision".to_string());
        args.push("torchaudio".to_string());

        let program = if effective_use_uv {
            "uv".to_string()
        } else {
            self.config.python_bin.clone()
        };

        PipCommand { program, args }
    }

    /// Construct the fallback command when primary install fails.
    /// Tries the ROCm 7.0 stable index.
    pub fn build_fallback_command(&self, use_uv: bool) -> PipCommand {
        let is_global = self.config.method == InstallMethod::Global
            || self.config.method == InstallMethod::Auto;

        // For global installs, always use python3 -m pip with --break-system-packages
        // instead of `uv pip install --system`, which fails on uv-managed Python.
        let effective_use_uv = use_uv && !is_global;

        let mut args = Vec::new();
        if effective_use_uv {
            args.push("pip".to_string());
            args.push("install".to_string());
        } else {
            args.push("-m".to_string());
            args.push("pip".to_string());
            args.push("install".to_string());
            if is_global {
                args.push("--break-system-packages".to_string());
            }
        }

        args.push("--no-cache".to_string());
        args.push("--index-url".to_string());
        args.push(self.fallback_index_url());
        args.push("torch".to_string());
        args.push("torchvision".to_string());
        args.push("torchaudio".to_string());

        let program = if effective_use_uv {
            "uv".to_string()
        } else {
            self.config.python_bin.clone()
        };

        PipCommand { program, args }
    }

    /// Construct the common ML dependencies install command.
    ///
    /// The original script installs `torchsde` and `sentencepiece` after PyTorch.
    pub fn build_common_deps_command(&self, use_uv: bool) -> PipCommand {
        let is_global = self.config.method == InstallMethod::Global
            || self.config.method == InstallMethod::Auto;

        // For global installs, always use python3 -m pip with --break-system-packages
        // instead of `uv pip install --system`, which fails on uv-managed Python.
        let effective_use_uv = use_uv && !is_global;

        let mut args = Vec::new();
        if effective_use_uv {
            args.push("pip".to_string());
            args.push("install".to_string());
        } else {
            args.push("-m".to_string());
            args.push("pip".to_string());
            args.push("install".to_string());
            if is_global {
                args.push("--break-system-packages".to_string());
            }
        }
        args.push("--no-cache-dir".to_string());
        args.push("--upgrade".to_string());
        args.push("torchsde".to_string());
        args.push("sentencepiece".to_string());

        let program = if effective_use_uv {
            "uv".to_string()
        } else {
            self.config.python_bin.clone()
        };
        PipCommand { program, args }
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // --- VAL-INSTALL-003: PyTorch installer correct wheel selection ---

    #[test]
    fn test_index_url_rocm_72() {
        let installer = PyTorchInstaller::with_defaults();
        let url = installer.legacy_index_url_for_rocm("7.2");
        assert_eq!(url, "https://download.pytorch.org/whl/rocm7.2");
    }

    #[test]
    fn test_amd_wheel_plan_uses_verified_amd_index_and_exact_triple() {
        let installer = PyTorchInstaller::new(PyTorchConfig {
            python_bin: "/named/environment/bin/python".into(),
            ..Default::default()
        });
        for rocm in ["7.14.0", "7.14.1"] {
            let plan = installer.amd_wheel_plan(rocm, None).unwrap().unwrap();
            assert_eq!(plan.install.program, "/named/environment/bin/python");
            assert!(plan.install.args.contains(&AMD_WHL_MULTI_ARCH_INDEX.to_string()));
            for policy in ["--only-binary=:all:", "--no-binary=rocm",
                "--no-build-isolation", "--check-build-dependencies"] {
                assert!(plan.install.args.iter().any(|arg| arg == policy));
            }
            for requirement in [
                format!("torch[device-all]==2.12.0+rocm{rocm}"),
                format!("torchvision[device-all]==0.27.0+rocm{rocm}"),
                format!("torchaudio==2.11.0+rocm{rocm}"),
            ] {
                assert!(plan.install.args.contains(&requirement));
            }
            assert_eq!(plan.torch_pin, format!("torch==2.12.0+rocm{rocm}"));
            assert!(!plan.install.args.iter().any(|arg| arg == "--break-system-packages"
                || arg == "--extra-index-url" || arg == "--force-reinstall"));
            assert!(plan.refresh.args.ends_with(&["--force-reinstall".into(), "--no-deps".into()]));
        }

        let plan = installer.amd_wheel_plan("10.1.0", Some("2.14.0+rocm10.1.0")).unwrap().unwrap();
        assert!(plan.install.args.contains(&AMD_WHL_NEXT_INDEX.to_string()));
        assert!(plan.install.args.contains(&"torchvision[device-all]==0.29.0a0+rocm10.1.0".into()));
        assert!(plan.install.args.contains(&"torchaudio==2.11.0.3+rocm10.1.0".into()));
        assert!(installer.amd_wheel_plan("10.0.0", Some("2.13.0")).is_ok());
        assert!(installer.amd_wheel_plan("10.2.0", Some("2.15.0")).is_ok());
        assert!(installer.amd_wheel_plan("7.2.4", None).unwrap().is_none());
    }

    #[test]
    fn test_amd_wheel_plan_rejects_wrong_build_and_unverified_updates() {
        let installer = PyTorchInstaller::with_defaults();
        assert!(installer.amd_wheel_plan("7.14.1", Some("2.13.0")).is_err());
        assert!(installer.amd_wheel_plan("7.14.1", Some("2.12.0+rocm7.14.0")).is_err());
        assert!(installer.amd_wheel_plan("7.14.9", None).is_err());
        assert!(installer.amd_wheel_plan("10.1", None).is_err());
        assert!(installer.amd_wheel_plan("10.3.0", None).is_err());
    }

    #[test]
    fn test_index_url_rocm_70() {
        let installer = PyTorchInstaller::with_defaults();
        let url = installer.legacy_index_url_for_rocm("7.0");
        assert_eq!(url, "https://download.pytorch.org/whl/rocm7.0");
    }

    #[test]
    fn test_index_url_rocm_64() {
        let installer = PyTorchInstaller::with_defaults();
        let url = installer.legacy_index_url_for_rocm("6.4");
        assert_eq!(url, "https://download.pytorch.org/whl/nightly/rocm6.4");
    }

    #[test]
    fn test_index_url_rocm_63() {
        let installer = PyTorchInstaller::with_defaults();
        let url = installer.legacy_index_url_for_rocm("6.3");
        assert_eq!(url, "https://download.pytorch.org/whl/rocm6.3");
    }

    #[test]
    fn test_index_url_rocm_62() {
        let installer = PyTorchInstaller::with_defaults();
        let url = installer.legacy_index_url_for_rocm("6.2");
        assert_eq!(url, "https://download.pytorch.org/whl/rocm6.2");
    }

    #[test]
    fn test_index_url_rocm_57() {
        let installer = PyTorchInstaller::with_defaults();
        let url = installer.legacy_index_url_for_rocm("5.7");
        assert_eq!(url, "https://download.pytorch.org/whl/rocm5.7");
    }

    #[test]
    fn test_index_url_fallback() {
        let installer = PyTorchInstaller::with_defaults();
        let url = installer.legacy_index_url_for_rocm("4.0");
        assert_eq!(url, "https://download.pytorch.org/whl/rocm6.3");
    }

    #[test]
    fn test_nightly_index_url() {
        let installer = PyTorchInstaller::with_defaults();
        let url = installer.nightly_index_url("7.2");
        assert_eq!(url, "https://download.pytorch.org/whl/nightly/rocm7.2");
    }

    #[test]
    fn test_radeon_index_url() {
        let installer = PyTorchInstaller::with_defaults();
        let url = installer.radeon_index_url("7.2");
        assert_eq!(url, "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/");
    }

    #[test]
    fn test_build_install_command_uv_global_uses_pip() {
        // Global + uv: should use python3 -m pip (not uv --system) to avoid
        // "externally managed" errors on uv-managed Python installations.
        let installer = PyTorchInstaller::new(PyTorchConfig {
            method: InstallMethod::Global,
            ..Default::default()
        });
        let cmd = installer.build_legacy_install_command("7.2", true, None);
        assert_eq!(cmd.program, "python3");
        assert!(cmd.args.contains(&"-m".to_string()));
        assert!(cmd.args.contains(&"pip".to_string()));
        assert!(cmd.args.contains(&"install".to_string()));
        assert!(cmd.args.contains(&"--break-system-packages".to_string()));
        assert!(cmd.args.contains(&"--index-url".to_string()));
        assert!(cmd.args.iter().any(|a| a.contains("rocm7.2")));
        assert!(cmd.args.contains(&"torch".to_string()));
        // No target → unpinned, no --upgrade.
        assert!(!cmd.args.contains(&"--upgrade".to_string()));
        assert!(!cmd.args.iter().any(|a| a.starts_with("torch==")));
    }

    #[test]
    fn test_build_install_command_pip() {
        let installer = PyTorchInstaller::new(PyTorchConfig {
            method: InstallMethod::Global,
            python_bin: "python3".to_string(),
            ..Default::default()
        });
        let cmd = installer.build_legacy_install_command("6.4", false, None);
        assert_eq!(cmd.program, "python3");
        assert!(cmd.args.contains(&"-m".to_string()));
        assert!(cmd.args.contains(&"pip".to_string()));
        assert!(cmd.args.contains(&"--break-system-packages".to_string()));
        assert!(cmd.args.iter().any(|a| a.contains("rocm6.4")));
    }

    #[test]
    fn test_build_install_command_venv_no_break_system() {
        let installer = PyTorchInstaller::new(PyTorchConfig {
            method: InstallMethod::Venv,
            ..Default::default()
        });
        let cmd = installer.build_legacy_install_command("7.2", true, None);
        assert!(!cmd.args.contains(&"--break-system-packages".to_string()));
        assert!(!cmd.args.contains(&"--system".to_string()));
    }

    #[test]
    fn test_build_install_command_pins_target_for_update() {
        // An update-driven install pins torch to the manifest target + adds
        // --upgrade, so pip advances the wheel instead of no-op'ing on the
        // already-satisfied old one. torchvision/torchaudio stay unpinned.
        let installer = PyTorchInstaller::new(PyTorchConfig {
            method: InstallMethod::Global,
            ..Default::default()
        });
        let cmd = installer.build_legacy_install_command("7.2", false, Some("2.13.0"));
        assert!(cmd.args.contains(&"--upgrade".to_string()));
        assert!(cmd.args.contains(&"torch==2.13.0".to_string()));
        assert!(cmd.args.contains(&"torchvision".to_string()));
        assert!(cmd.args.contains(&"torchaudio".to_string()));
        // An empty/whitespace target is treated as "no target".
        let cmd_empty = installer.build_legacy_install_command("7.2", false, Some("   "));
        assert!(!cmd_empty.args.contains(&"--upgrade".to_string()));
        assert!(cmd_empty.args.contains(&"torch".to_string()));
    }

    #[test]
    fn test_build_fallback_command() {
        let installer = PyTorchInstaller::new(PyTorchConfig {
            method: InstallMethod::Global,
            ..Default::default()
        });
        let cmd = installer.build_fallback_command(true);
        assert!(cmd.args.iter().any(|a| a.contains("rocm7.0")));
        assert!(cmd.args.contains(&"torch".to_string()));
    }

    #[test]
    fn test_build_common_deps_command() {
        let installer = PyTorchInstaller::with_defaults();
        let cmd = installer.build_common_deps_command(true);
        assert!(cmd.args.contains(&"torchsde".to_string()));
        assert!(cmd.args.contains(&"sentencepiece".to_string()));
    }

    #[test]
    fn test_channel_from_choice() {
        assert_eq!(TorchChannel::from_choice(1), Some(TorchChannel::Stable));
        assert_eq!(TorchChannel::from_choice(2), Some(TorchChannel::Latest));
        assert_eq!(TorchChannel::from_choice(3), Some(TorchChannel::Nightly));
        assert_eq!(TorchChannel::from_choice(0), None);
    }
}
