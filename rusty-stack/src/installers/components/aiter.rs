//! AITER installer — ports `scripts/install_aiter.sh`.
//!
//! Constructs correct git clone URL/branch + pip install commands for
//! AMD Iterative Tensor Runtime (AITER). AITER depends on PyTorch and ROCm.
//!
//! # Validation Assertions
//!
//! - **VAL-INSTALL-016**: AITER correct git clone and pip install
//! - **VAL-INSTALL-046**: AITER declares dependency on PyTorch and ROCm

use std::path::PathBuf;

// ===========================================================================
// Types
// ===========================================================================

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

impl std::fmt::Display for InstallMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InstallMethod::Global => write!(f, "global"),
            InstallMethod::Venv => write!(f, "venv"),
            InstallMethod::Auto => write!(f, "auto"),
        }
    }
}

/// Configuration for the AITER installer.
#[derive(Debug, Clone)]
pub struct AiterConfig {
    /// ROCm version string (e.g., "7.2.0").
    pub rocm_version: String,
    /// GPU architecture (e.g., "gfx1100").
    pub gpu_arch: String,
    /// Python binary to use.
    pub python_bin: String,
    /// Installation method.
    pub method: InstallMethod,
    /// Whether to run in dry-run mode.
    pub dry_run: bool,
    /// Whether strict ROCm mode is enabled.
    pub strict_rocm: bool,
    /// Custom AITER repo URL (overrides default).
    pub repo_url: Option<String>,
}

impl Default for AiterConfig {
    fn default() -> Self {
        Self {
            rocm_version: "7.2.0".to_string(),
            gpu_arch: "gfx1100".to_string(),
            python_bin: "python3".to_string(),
            method: InstallMethod::Auto,
            dry_run: false,
            strict_rocm: true,
            repo_url: None,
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

impl ShellCommand {
    /// Format as a shell command string.
    pub fn to_command_string(&self) -> String {
        let env_prefix = self
            .env
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ");
        let cmd = if self.args.is_empty() {
            self.program.clone()
        } else {
            format!("{} {}", self.program, self.args.join(" "))
        };
        if env_prefix.is_empty() {
            cmd
        } else {
            format!("{env_prefix} {cmd}")
        }
    }
}

#[derive(serde::Deserialize)]
pub(crate) struct AiterWheelIdentity {
    pub(crate) version: String,
    pub(crate) provenance: String,
}

pub(crate) fn aiter_wheel_ownership(
    python: &std::path::Path,
    removal: Option<(&str, &str)>,
) -> anyhow::Result<String> {
    use anyhow::Context;
    let p = python.to_str().context("AITER interpreter path is not UTF-8")?;
    let installer = AiterInstaller::new(AiterConfig { python_bin: p.into(), ..Default::default() });
    let (mode, version) = removal.map_or(("identity", ""), |(version, _)| ("uninstall-owned", version));
    let mut cmd = installer.build_wheel_transaction_command(mode, std::path::Path::new(""), version, false);
    if let Some((_, proof)) = removal {
        cmd.args.push(proof.into());
    }
    let mut command = std::process::Command::new(cmd.program);
    command.args(cmd.args);
    let output = crate::proc_util::run_command_timeout(
        &mut command,
        "verify AITER wheel ownership",
        std::time::Duration::from_secs(if removal.is_some() { 120 } else { 15 }),
    ).context("AITER ownership verification did not complete")?;
    anyhow::ensure!(output.status.success(), "{}",
        String::from_utf8_lossy(&output.stderr).trim());
    Ok(String::from_utf8(output.stdout)?)
}

/// The AITER installer.
pub struct AiterInstaller {
    config: AiterConfig,
}

impl AiterInstaller {
    /// Create a new AITER installer with the given config.
    pub fn new(config: AiterConfig) -> Self {
        Self { config }
    }

    /// Create with default config.
    pub fn with_defaults() -> Self {
        Self::new(AiterConfig::default())
    }

    // -----------------------------------------------------------------------
    // Dependencies (VAL-INSTALL-046)
    // -----------------------------------------------------------------------

    /// AITER depends on PyTorch and ROCm.
    pub fn dependencies(&self) -> &[&str] {
        &["pytorch", "rocm"]
    }

    /// Validate that all dependencies are satisfied.
    pub fn validate_dependencies(&self, installed_components: &[&str]) -> anyhow::Result<()> {
        for dep in self.dependencies() {
            if !installed_components.contains(dep) {
                anyhow::bail!("AITER requires '{}' to be installed first", dep);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Git clone URL (VAL-INSTALL-016)
    // -----------------------------------------------------------------------

    /// Get the git clone URL for AITER.
    pub fn git_clone_url(&self) -> &str {
        self.config
            .repo_url
            .as_deref()
            .unwrap_or("https://github.com/ROCm/aiter.git")
    }

    /// Construct the git clone command.
    pub fn build_git_clone_command(&self, target_dir: &str) -> ShellCommand {
        ShellCommand {
            program: "git".to_string(),
            args: vec![
                "clone".to_string(),
                "--recursive".to_string(),
                self.git_clone_url().to_string(),
                target_dir.to_string(),
            ],
            env: vec![],
            working_dir: None,
        }
    }

    // -----------------------------------------------------------------------
    // Command construction (VAL-INSTALL-016)
    // -----------------------------------------------------------------------

    /// Construct the staged AITER prerequisite transaction for the selected venv.
    /// The resolver sees the exact existing distributions as constraints and
    /// may only add absent wheels; it cannot upgrade installed libraries/tools.
    pub fn build_deps_install_command(&self) -> ShellCommand {
        use crate::installers::common::managed_python_build_tools::guarded_component_prerequisites_command;
        let cmd = guarded_component_prerequisites_command(
            &self.config.python_bin,
            "AITER",
            &[
                "packaging", "pybind11", "pandas", "einops", "psutil", "numpy",
                "setuptools", "wheel", "typing-extensions", "cmake", "ninja",
            ],
        );
        ShellCommand {
            program: cmd.program,
            args: cmd.args,
            env: vec![],
            working_dir: None,
        }
    }

    /// Verify provenance, build a private wheel, and install it into the exact selected environment.
    pub(crate) fn build_wheel_transaction_command(
        &self,
        mode: &str,
        stage: &std::path::Path,
        version: &str,
        force: bool,
    ) -> ShellCommand {
        let args = vec![
            "-I".into(),
            "-B".into(),
            "-c".into(),
            include_str!("aiter_wheel_transaction.py").into(),
            mode.into(),
            stage.to_string_lossy().into_owned(),
            self.git_clone_url().into(),
            version.into(),
            (if force { "1" } else { "0" }).into(),
            include_str!("../common/component_python_wheels.py").into(),
        ];
        let primary_arch = self.resolve_primary_arch();
        let rocm_path = "/opt/rocm".to_string();

        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env: vec![
                ("PIP_CONFIG_FILE".to_string(), "/dev/null".to_string()),
                ("GPU_ARCH".to_string(), primary_arch.clone()),
                ("PYTORCH_ROCM_ARCH".to_string(), primary_arch),
                ("GPU_ARCHS".to_string(), self.config.gpu_arch.clone()),
                ("ROCM_PATH".to_string(), rocm_path),
                (
                    "HSA_OVERRIDE_GFX_VERSION".to_string(),
                    self.config
                        .gpu_arch
                        .split(';')
                        .next()
                        .map(|a| {
                            let raw = a.trim().strip_prefix("gfx").unwrap_or("1100");
                            match raw.len() {
                                4 => format!("{}.{}.{}", &raw[0..2], &raw[2..3], &raw[3..4]),
                                3 => format!("{}.{}.{}", &raw[0..1], &raw[1..2], &raw[2..3]),
                                _ => "11.0.0".to_string(),
                            }
                        })
                        .unwrap_or_else(|| "11.0.0".to_string()),
                ),
            ],
            working_dir: None,
        }
    }
    /// Construct the AITER JIT directory environment.
    pub fn aiter_jit_env(&self) -> Vec<(String, String)> {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        let jit_dir = format!("{home}/.mlstack/aiter/jit");
        vec![("AITER_JIT_DIR".to_string(), jit_dir)]
    }

    /// Resolve the primary GPU architecture (first item before semicolon).
    pub fn resolve_primary_arch(&self) -> String {
        self.config
            .gpu_arch
            .split(';')
            .next()
            .unwrap_or("gfx1100")
            .trim()
            .to_string()
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // --- VAL-INSTALL-016: AITER correct git clone and pip install ---

    #[test]
    fn test_git_clone_url() {
        let installer = AiterInstaller::with_defaults();
        assert_eq!(
            installer.git_clone_url(),
            "https://github.com/ROCm/aiter.git"
        );
    }

    #[test]
    fn test_git_clone_url_custom() {
        let installer = AiterInstaller::new(AiterConfig {
            repo_url: Some("https://example.com/aiter.git".to_string()),
            ..Default::default()
        });
        assert_eq!(installer.git_clone_url(), "https://example.com/aiter.git");
    }

    #[test]
    fn test_git_clone_command() {
        let installer = AiterInstaller::with_defaults();
        let cmd = installer.build_git_clone_command("/tmp/aiter");
        assert_eq!(cmd.program, "git");
        assert!(cmd.args.contains(&"clone".to_string()));
        assert!(cmd.args.contains(&"--recursive".to_string()));
        assert!(cmd.args.iter().any(|a| a.contains("ROCm/aiter")));
        assert!(cmd.args.contains(&"/tmp/aiter".to_string()));
    }

    #[test]
    fn test_deps_install_command() {
        use crate::installers::common::managed_python_build_tools::MANAGED_PYTHON_PACKAGES;
        for method in [InstallMethod::Global, InstallMethod::Venv, InstallMethod::Auto] {
            let installer = AiterInstaller::new(AiterConfig {
                python_bin: "/managed/env/bin/python".to_string(),
                method,
                ..Default::default()
            });
            let cmd = installer.build_deps_install_command();
            assert_eq!(cmd.program, "/managed/env/bin/python");
            assert_eq!(&cmd.args[..2], ["-I", "-c"]);
            assert_eq!(cmd.args[3], "AITER");
            let requirements: Vec<String> = serde_json::from_str(&cmd.args[4]).unwrap();
            assert_eq!(
                requirements,
                ["packaging", "pybind11", "pandas", "einops", "psutil", "numpy",
                 "setuptools", "wheel", "typing-extensions", "cmake", "ninja"]
            );
            assert_eq!(
                &cmd.args[5..],
                &MANAGED_PYTHON_PACKAGES.map(|(name, version)| format!("{name}=={version}"))
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn staged_aiter_deps_cannot_replace_installed_distributions() {
        use std::process::Command;
        if !matches!(
            Command::new("python3").args(["-I", "-c", "import pip"]).output(),
            Ok(output) if output.status.success()
        ) {
            // Rust-only hosts have no target Python packaging runtime.
            return;
        }
        let script = concat!(
            "__name__ = '__fixture__'\n",
            include_str!("../common/component_python_wheels.py"),
            r#"
def resolved(name, version):
    return {
        "metadata": {"name": name, "version": version},
        "download_info": {
            "url": f"https://example.invalid/{name.replace('-', '_')}-{version}-py3-none-any.whl",
            "archive_info": {"hashes": {"sha256": "a" * 64}},
        },
    }

initial = {"numpy": Version("1.26.4"), "setuptools": Version("79.0.1"),
           "torch": Version("2.11.0+rocm7.14")}
for scenario in ("success", "reinstall", "conflict", "drift"):
    installed = dict(initial)
    installed_versions = lambda: dict(installed)
    calls = []

    def fake_pip(action, *args):
        calls.append(action)
        if "--dry-run" in args:
            constraint = Path(args[args.index("--constraint") + 1]).read_text()
            for name, version in initial.items():
                assert f"{name}=={version}\n" in constraint
            assert "--ignore-installed" not in args
            if scenario == "conflict":
                raise subprocess.CalledProcessError(1, "fixture resolver")
            entry = resolved("numpy", "2.0") if scenario == "reinstall" else resolved("pandas", "2.1")
            Path(args[args.index("--report") + 1]).write_text(json.dumps({"install": [entry]}))
        elif action == "download":
            assert "--no-deps" in args and "--require-hashes" in args
            req = Path(args[args.index("--requirement") + 1]).read_text()
            assert req.startswith("pandas @ https://") and "numpy" not in req
            (Path(args[args.index("--dest") + 1]) / "pandas-2.1-py3-none-any.whl").touch()
            if scenario == "drift":
                installed["external"] = Version("1.0")
        else:
            assert scenario == "success"
            assert args[:2] == ("--no-index", "--no-deps")
            assert len(args) == 3 and args[2].endswith("/pandas-2.1-py3-none-any.whl")
            installed["pandas"] = Version("2.1")

    pip = fake_pip
    try:
        provision("AITER", ["numpy", "pandas"], {"setuptools": Version("79.0.1")})
    except (SystemExit, subprocess.CalledProcessError):
        assert scenario != "success"
        assert "pandas" not in installed and calls.count("install") == 1
    else:
        assert scenario == "success" and installed["pandas"] == Version("2.1")
        assert calls == ["install", "download", "install"]
    assert {name: installed[name] for name in initial} == initial

calls = []
installed = dict(initial, setuptools=Version("81.0"))
try:
    provision("AITER", ["numpy"], {"setuptools": Version("79.0.1")})
except SystemExit as error:
    assert "requires managed pin" in str(error)
    assert not calls
else:
    raise AssertionError("wrong managed pin was accepted")
"#
        );
        let output = Command::new("python3")
            .args(["-I", "-c", script])
            .output()
            .expect("run AITER staging fixture without network");
        assert!(
            output.status.success(),
            "AITER staging fixture failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[cfg(unix)]
    #[test]
    fn failed_aiter_build_or_wrong_wheel_preserves_existing_install() {
        use std::process::Command;
        if !matches!(
            Command::new("python3").args(["-I", "-c", "import pip"]).output(),
            Ok(output) if output.status.success()
        ) {
            return;
        }
        let script = concat!(
            "__name__ = '__fixture__'\n",
            include_str!("aiter_wheel_transaction.py"),
            r#"

def fixture():
    with tempfile.TemporaryDirectory(prefix="aiter-transaction-fixture-") as tmp:
        stage = Path(tmp)
        old = stage / "old-aiter.so"
        old.write_bytes(b"existing selected wheel")
        old_identity = ("0.1.19", ("file:///old/amd_aiter.whl", "a" * 64), "old record")
        calls = []
        globals()["incumbent"] = lambda repo, check_marker=True: old_identity
        try:
            preflight(stage, "amd/source", "0.1.20", True)
        except SystemExit as error:
            assert "fresh managed venv" in str(error)
        else:
            raise AssertionError("existing incompatible wheel was not refused")
        assert not calls and old.read_bytes() == b"existing selected wheel"
        globals()["incumbent"] = lambda repo, check_marker=True: None

        def failed(*args, **kwargs):
            raise subprocess.CalledProcessError(8, "fixture wheel build")
        globals()["stage_wheel"] = failed
        try:
            install(stage, stage, "amd/source", "0.1.20", True, "", {"pip": calls.append})
        except subprocess.CalledProcessError:
            pass
        else:
            raise AssertionError("compiler failure was ignored")
        assert not calls

        wheels = stage / "wheels"
        wheels.mkdir()
        wheel = wheels / "amd_aiter-0.1.20-py3-none-any.whl"
        builder = stage / "build-env/bin/python"
        globals()["stage_wheel"] = lambda *args: (wheels, builder, {})
        def make_wheel(version):
            with ZipFile(wheel, "w") as archive:
                archive.writestr("amd_aiter-0.1.20.dist-info/METADATA",
                                 f"Name: amd-aiter\nVersion: {version}\n")
                archive.writestr("aiter/__init__.py", "")
        make_wheel("0.1.22")
        try:
            install(stage, stage, "amd/source", "0.1.20", True, "", {"pip": calls.append})
        except SystemExit as error:
            assert "metadata disagree" in str(error)
        else:
            raise AssertionError("wrong wheel metadata was accepted")
        assert not calls

        make_wheel("0.1.20")
        actual_run = subprocess.run
        subprocess.run = lambda command, **kwargs: calls.append(tuple(command))
        globals()["check_runtime"] = failed
        try:
            install(stage, stage, "amd/source", "0.1.20", True, "",
                    {"pip": lambda *args: (_ for _ in ()).throw(AssertionError("target pip ran"))})
        except subprocess.CalledProcessError:
            pass
        else:
            raise AssertionError("staged runtime failure was ignored")
        assert len(calls) == 1 and calls[0][0] == str(builder)
        assert calls[0][-4:-1] == ("install", "--no-index", "--no-deps")
        assert calls[0][-1] == f"{wheel.as_uri()}#sha256={archive_digest(wheel)}"
        calls.clear()

        for concurrent_change in (False, True):
            current = None
            def fake_incumbent(repo, check_marker=True):
                return current
            def target_probe(python, venv, dependency_root, version, stage, **kwargs):
                nonlocal current
                if str(python) == str(builder):
                    return
                if concurrent_change:
                    current = old_identity
                raise subprocess.CalledProcessError(9, "target-only runtime failure")
            def target_pip(*args):
                nonlocal current
                calls.append(args)
                if args[0] == "install":
                    assert args == ("install", "--no-index", "--no-deps",
                                    f"{wheel.as_uri()}#sha256={archive_digest(wheel)}")
                    current = ("0.1.20", (wheel.as_uri(), archive_digest(wheel)), "record")
                else:
                    assert args == ("uninstall", "--yes", "amd-aiter")
                    current = None
            globals()["incumbent"] = fake_incumbent
            globals()["check_runtime"] = target_probe
            try:
                install(stage, stage, "amd/source", "0.1.20", True, "", {"pip": target_pip})
            except subprocess.CalledProcessError:
                pass
            else:
                raise AssertionError("target-only runtime failure was ignored")
            assert [call[0] for call in calls if call[0] in {"install", "uninstall"}] == (
                ["install"] if concurrent_change else ["install", "uninstall"])
            assert current == (old_identity if concurrent_change else None)
            calls.clear()

        subprocess.run = actual_run
        assert old.read_bytes() == b"existing selected wheel"

fixture()

class DirectOriginFixture:
    def __init__(self, document):
        self.document = document
    def read_text(self, name):
        return json.dumps(self.document)

digest = "a" * 64
assert direct_origin(DirectOriginFixture({
    "url": "file:///staged.whl",
    "archive_info": {"hashes": {"sha256": digest}, "hash": "sha256=" + digest.upper()},
})) == ("file:///staged.whl", digest)
assert direct_origin(DirectOriginFixture({
    "url": "file:///legacy.whl",
    "archive_info": {"hash": "sha256=" + digest},
})) == ("file:///legacy.whl", digest)
assert direct_origin(DirectOriginFixture({
    "url": "file:///missing-hash.whl",
    "archive_info": {},
})) is None
assert direct_origin(DirectOriginFixture({
    "url": "file:///contradictory.whl",
    "archive_info": {"hashes": {"sha256": "b" * 64}, "hash": "sha256=" + digest},
})) is None
for malformed in (
    None, [], {"url": None, "archive_info": {"hash": "sha256=" + digest}},
    {"url": "https://invalid.example/wheel.whl", "archive_info": {"hash": "sha256=" + digest}},
    {"url": "file:///staged.whl#sha256=" + digest, "archive_info": {"hash": "sha256=" + digest}},
    *({"url": "file:///staged.whl", "archive_info": invalid} for invalid in (
        None, [], {"hashes": None}, {"hashes": []}, {"hash": None}, {"hash": 1}, {"hash": ""},
        {"hashes": {"sha256": None}, "hash": "sha256=" + digest},
        {"hashes": {"sha256": 42}}, {"hashes": {"sha256": "g" * 64}},
    )),
):
    assert direct_origin(DirectOriginFixture(malformed)) is None, malformed
"#
        );
        let output = Command::new("python3").args(["-I", "-c", script]).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    }

    #[test]
    fn test_wheel_transaction_command_binds_expected_interpreter_and_variant() {
        let installer = AiterInstaller::new(AiterConfig {
            python_bin: "/selected/env/bin/python".into(),
            ..Default::default()
        });
        let cmd = installer.build_wheel_transaction_command(
            "install", std::path::Path::new("/tmp/private-aiter"), "0.1.20", true,
        );
        assert_eq!(cmd.program, "/selected/env/bin/python");
        assert_eq!(&cmd.args[..3], ["-I", "-B", "-c"]);
        assert_eq!(&cmd.args[4..9], ["install", "/tmp/private-aiter", "https://github.com/ROCm/aiter.git", "0.1.20", "1"]);
        assert!(cmd.env.iter().any(|(k, _)| k == "PYTORCH_ROCM_ARCH"));
    }

    #[test]
    fn test_aiter_jit_env() {
        let installer = AiterInstaller::with_defaults();
        let env = installer.aiter_jit_env();
        assert!(env.iter().any(|(k, _)| k == "AITER_JIT_DIR"));
        assert!(env.iter().any(|(_, v)| v.contains(".mlstack/aiter/jit")));
    }

    #[test]
    fn test_resolve_primary_arch() {
        let installer = AiterInstaller::new(AiterConfig {
            gpu_arch: "gfx1100;gfx1101;gfx1102".to_string(),
            ..Default::default()
        });
        assert_eq!(installer.resolve_primary_arch(), "gfx1100");
    }

    #[test]
    fn test_resolve_primary_arch_single() {
        let installer = AiterInstaller::new(AiterConfig {
            gpu_arch: "gfx1100".to_string(),
            ..Default::default()
        });
        assert_eq!(installer.resolve_primary_arch(), "gfx1100");
    }

    // --- VAL-INSTALL-046: AITER declares dependency on PyTorch and ROCm ---

    #[test]
    fn test_dependencies() {
        let installer = AiterInstaller::with_defaults();
        assert!(installer.dependencies().contains(&"pytorch"));
        assert!(installer.dependencies().contains(&"rocm"));
    }

    #[test]
    fn test_validate_dependencies_success() {
        let installer = AiterInstaller::with_defaults();
        assert!(installer
            .validate_dependencies(&["pytorch", "rocm"])
            .is_ok());
    }

    #[test]
    fn test_validate_dependencies_missing_pytorch() {
        let installer = AiterInstaller::with_defaults();
        let result = installer.validate_dependencies(&["rocm"]);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("pytorch"));
    }

    #[test]
    fn test_validate_dependencies_missing_rocm() {
        let installer = AiterInstaller::with_defaults();
        let result = installer.validate_dependencies(&["pytorch"]);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("rocm"));
    }
}
