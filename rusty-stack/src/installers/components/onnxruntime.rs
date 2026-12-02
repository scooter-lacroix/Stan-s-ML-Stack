//! ONNX Runtime installer — ports `scripts/build_onnxruntime_multi.sh`.
//!
//! Constructs correct cmake commands with ROCm integration and Python bindings,
//! builds from source using ONNX Runtime's build.sh, and pip installs from
//! the built wheel. Falls back to prebuilt wheel if available.
//!
//! ONNX Runtime depends on ROCm.
//!
//! # Validation Assertions
//!
//! - **VAL-INSTALL-010**: ONNX Runtime correct cmake command
//! - **VAL-INSTALL-011**: ONNX Runtime pip install from build output
//! - **VAL-INSTALL-014**: Source builds parse build output for errors
//! - **VAL-INSTALL-045**: ONNX Runtime declares dependency on ROCm

use crate::installers::common::RocmEnv;
use std::path::{Path, PathBuf};

// ===========================================================================
// Types
// ===========================================================================

/// GPU architecture specification for HIP builds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HipArchs {
    /// gfx1030 family.
    Gfx1030,
    /// gfx1100 family (gfx1100-gfx1103).
    Gfx1100,
    /// gfx1200 family (gfx1200-gfx1201).
    Gfx1200,
    /// Default fallback.
    Default,
}

impl HipArchs {
    /// Detect HIP architectures from a GPU arch string.
    pub fn from_gpu_arch(gpu_arch: &str) -> Self {
        if gpu_arch.starts_with("gfx103") {
            HipArchs::Gfx1030
        } else if gpu_arch.starts_with("gfx110") {
            HipArchs::Gfx1100
        } else if gpu_arch.starts_with("gfx120") {
            HipArchs::Gfx1200
        } else {
            HipArchs::Default
        }
    }

    /// Get the CMAKE_HIP_ARCHITECTURES string.
    pub fn cmake_hip_architectures(&self) -> &str {
        match self {
            HipArchs::Gfx1030 => "gfx1030",
            HipArchs::Gfx1100 => "gfx1100;gfx1101;gfx1102;gfx1103",
            HipArchs::Gfx1200 => "gfx1200;gfx1201",
            HipArchs::Default => "gfx1100",
        }
    }
}

/// ONNX Runtime install method.
///
/// **Option ordering:** [`MigraphxWheel`] is the primary/default (PyPI
/// `onnxruntime-migraphx`, current release); [`SourceBuild`] is the
/// alternative (custom/when no wheel exists). [`PrebuiltWheel`] identifies
/// the legacy wheel for diagnostics and cleanup, not new installs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnnxInstallMethod {
    /// **Option 1 (primary, default):** install the pinned
    /// `onnxruntime-migraphx` wheel from PyPI ([`PREBUILT_MIGRAPHX_VERSION`],
    /// currently 1.27.1). PyPI's Microsoft-published wheel ships the
    /// MIGraphXExecutionProvider built against ROCm and tracks the current
    /// release. The AMD manylinux repo (`repo.radeon.com`) is NOT used — it lags
    /// far behind (1.23.2 for ROCm 7.2.4) and fabricates 404 URLs for newer
    /// versions.
    #[default]
    MigraphxWheel,
    /// Build from source with MIGraphX against ROCm, targeting
    /// [`DEFAULT_ONNXRUNTIME_VERSION`]. Use when the PyPI wheel is unavailable
    /// or a custom build is required.
    SourceBuild,
    /// Legacy `onnxruntime-rocm` distribution. Its ROCm provider alone cannot
    /// satisfy strict MIGraphX inference verification; new installs refuse it.
    PrebuiltWheel,
}

/// Current ROCm-compatible ONNX Runtime release: the source-build target and
/// the version the bundled manifest proposes.
pub const DEFAULT_ONNXRUNTIME_VERSION: &str = "1.27.1";

/// Pinned prebuilt `onnxruntime-migraphx` wheel version installed from PyPI by
/// the default ([`OnnxInstallMethod::MigraphxWheel`]) path — the primary,
/// production-proven ROCm build that ships the MIGraphXExecutionProvider.
///
/// Tracks the current PyPI release line (1.27.1) and is kept in lock-step with
/// [`DEFAULT_ONNXRUNTIME_VERSION`] and the manifest's `onnx` target version
/// (`baseline_manifest.json`). That lock-step is load-bearing: the default
/// MIGraphX-wheel install path must land on exactly the version the post-install
/// honesty guard verifies against — otherwise an explicit
/// `rusty-stack update onnx` would install this pinned wheel but be reported as
/// failed because the detected version mismatches the manifest target.
///
/// The Rust `ort` crate's MIGraphX execution-provider builder exposes no
/// `with_model_cache_dir` / model-cache API in ANY released version (newest is
/// `ort 2.0.0-rc.12`), and the v2.0 "arbitrarily configurable" EP change left
/// MIGraphX out — so the version choice is driven by manifest/honesty-guard
/// alignment rather than an `ort` API benefit. The source-build path
/// ([`OnnxInstallMethod::SourceBuild`]) targets
/// [`DEFAULT_ONNXRUNTIME_VERSION`] when a custom build is actually required.
/// The AMD manylinux repo (`repo.radeon.com/rocm-rel-<release>`) is NOT used —
/// it lags far behind (still 1.23.2 for ROCm 7.2.4) and fabricates 404 URLs for
/// newer versions. Bump only when a newer wheel is verified to add real value
/// (and bump all three in lock-step: this constant,
/// [`DEFAULT_ONNXRUNTIME_VERSION`], and the manifest target).
pub const PREBUILT_MIGRAPHX_VERSION: &str = "1.27.1";

/// Env var selecting the ONNX install method
/// (`migraphx`/`source`). Default: [`OnnxInstallMethod::MigraphxWheel`].
/// Legacy values are recognized so the installer can explain why they fail.
pub const ONNX_INSTALL_METHOD_ENV: &str = "MLSTACK_ONNX_INSTALL_METHOD";

/// Env var overriding the prebuilt `onnxruntime-migraphx` version (else the
/// pinned [`PREBUILT_MIGRAPHX_VERSION`] is used).
pub const ONNX_VERSION_ENV: &str = "MLSTACK_ONNX_VERSION";

/// Resolve the ONNX install method from [`ONNX_INSTALL_METHOD_ENV`].
pub fn install_method_from_env() -> OnnxInstallMethod {
    match std::env::var(ONNX_INSTALL_METHOD_ENV)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "source" | "source-build" | "src" => OnnxInstallMethod::SourceBuild,
        "prebuilt" | "rocm" | "onnxruntime-rocm" => OnnxInstallMethod::PrebuiltWheel,
        _ => OnnxInstallMethod::MigraphxWheel,
    }
}

/// Refuse ROCm-only prebuilt wheels before cloning, downloading or modifying
/// the selected environment. Keeping the enum variant lets uninstall verify
/// historic ownership using the exact old distribution name.
pub(crate) fn validate_install_method(method: OnnxInstallMethod) -> anyhow::Result<()> {
    if method == OnnxInstallMethod::PrebuiltWheel {
        anyhow::bail!(
            "Legacy onnxruntime-rocm cannot pass Rusty's verified MIGraphX GPU inference. Set MLSTACK_ONNX_INSTALL_METHOD=migraphx (prebuilt) or source (local MIGraphX build). No ONNX Runtime package was changed."
        );
    }
    Ok(())
}

/// Resolve an overridden prebuilt version from [`ONNX_VERSION_ENV`], else `None`.
pub fn prebuilt_version_from_env() -> Option<String> {
    std::env::var(ONNX_VERSION_ENV)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Configuration for the ONNX Runtime installer.
#[derive(Debug, Clone)]
pub struct OnnxRuntimeConfig {
    /// Python binary to use.
    pub python_bin: String,
    /// Whether to run in dry-run mode.
    pub dry_run: bool,
    /// ROCm version string (e.g., "7.2.0").
    pub rocm_version: Option<String>,
    /// ROCm release for AMD repo URL (e.g., "7.2.4").
    pub rocm_release: Option<String>,
    /// GPU architecture string (e.g., "gfx1100").
    pub gpu_arch: Option<String>,
    /// Working directory for the build (defaults to /tmp/onnxruntime-rocm).
    pub workdir: Option<PathBuf>,
    /// Preinstalled Eigen path.
    pub eigen_path: Option<PathBuf>,
    /// Whether to use preinstalled Eigen.
    pub use_preinstalled_eigen: bool,
    /// Install method (default: MIGraphX wheel from PyPI).
    pub install_method: OnnxInstallMethod,
    /// ONNX Runtime wheel version. `None` uses the current bundled default.
    pub runtime_version: Option<String>,
    /// Pinned prebuilt `onnxruntime-migraphx` version for the default path.
    /// `None` uses [`PREBUILT_MIGRAPHX_VERSION`].
    pub prebuilt_version: Option<String>,
}

impl Default for OnnxRuntimeConfig {
    fn default() -> Self {
        Self {
            python_bin: "python3".to_string(),
            dry_run: false,
            rocm_version: None,
            rocm_release: None,
            gpu_arch: None,
            workdir: None,
            eigen_path: None,
            use_preinstalled_eigen: false,
            install_method: OnnxInstallMethod::default(),
            runtime_version: None,
            prebuilt_version: None,
        }
    }
}

impl OnnxRuntimeConfig {
    /// Get the working directory for the build.
    pub fn workdir(&self) -> PathBuf {
        self.workdir
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("onnxruntime-rocm"))
    }

    /// Get the effective GPU arch string.
    pub fn gpu_arch(&self) -> &str {
        self.gpu_arch.as_deref().unwrap_or("gfx1100")
    }

    /// Get the effective ROCm version string.
    pub fn rocm_version(&self) -> &str {
        self.rocm_version.as_deref().unwrap_or("7.2")
    }

    /// Get the effective ROCm release string (for AMD repo URL).
    pub fn rocm_release(&self) -> &str {
        self.rocm_release.as_deref().unwrap_or("7.2.4")
    }

    /// Get the effective ONNX Runtime wheel version.
    ///
    /// Filters an empty/whitespace `Some("")` to the default: a stale or
    /// untrimmed `ctx.target_version` would otherwise produce an invalid
    /// `git checkout v` (no tag suffix) on the source-build path. Mirrors
    /// [`prebuilt_version_from_env`]'s empty-filtering.
    pub fn runtime_version(&self) -> &str {
        match self.runtime_version.as_deref() {
            Some(v) if !v.trim().is_empty() => v,
            _ => DEFAULT_ONNXRUNTIME_VERSION,
        }
    }

    /// Get the pinned prebuilt `onnxruntime-migraphx` version for the default
    /// PyPI install path.
    pub fn prebuilt_version(&self) -> &str {
        self.prebuilt_version
            .as_deref()
            .unwrap_or(PREBUILT_MIGRAPHX_VERSION)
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

/// Actual selected-environment metadata, checked after ONNX verification.
#[derive(Debug, PartialEq, Eq, serde::Deserialize)]
pub(crate) struct OnnxWheelIdentity {
    pub distribution: String,
    pub version: String,
    pub provenance: Option<String>,
    pub newly_installed: bool,
}

/// Bound a removal to the exact version and origin recorded at install, not
/// to the operator's current install method or to a package name alone.
pub(crate) fn uninstall_receipted_wheel(
    python: &Path,
    distribution: &str,
    version: &str,
    provenance: &str,
) -> anyhow::Result<()> {
    let method = match distribution {
        "onnxruntime-migraphx" => OnnxInstallMethod::MigraphxWheel,
        "onnxruntime-rocm" => OnnxInstallMethod::PrebuiltWheel,
        _ => anyhow::bail!("unsupported ONNX Runtime ownership receipt for {distribution}"),
    };
    let installer = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
        python_bin: python.to_str().ok_or_else(|| anyhow::anyhow!("selected Python path is not UTF-8"))?.to_string(),
        install_method: method,
        ..Default::default()
    });
    if version.is_empty() || provenance.is_empty() {
        anyhow::bail!("ONNX Runtime receipt lacks exact version or wheel provenance");
    }
    let mut query = installer.wheel_command("owned", Some(version));
    query.args.push(provenance.to_string());
    installer.run_wheel_query(query)?;
    let mut uninstall = installer.wheel_command("uninstall-owned", Some(version));
    uninstall.args.push(provenance.to_string());
    installer.run_wheel_query(uninstall)?;
    Ok(())
}

/// The ONNX Runtime installer.
pub struct OnnxRuntimeInstaller {
    config: OnnxRuntimeConfig,
}

impl OnnxRuntimeInstaller {
    /// Create a new ONNX Runtime installer with the given config.
    pub fn new(config: OnnxRuntimeConfig) -> Self {
        Self { config }
    }

    /// Create with default config.
    pub fn with_defaults() -> Self {
        Self::new(OnnxRuntimeConfig::default())
    }

    /// Get the requested/effective runtime version for status reporting.
    pub fn runtime_version(&self) -> &str {
        self.config.runtime_version()
    }

    /// Get the pinned prebuilt `onnxruntime-migraphx` version installed by the
    /// default path.
    pub fn prebuilt_version(&self) -> &str {
        self.config.prebuilt_version()
    }

    // -----------------------------------------------------------------------
    // Dependencies (VAL-INSTALL-045)
    // -----------------------------------------------------------------------

    /// Get the list of required dependencies.
    ///
    /// ONNX Runtime depends on ROCm.
    pub fn dependencies(&self) -> &[&str] {
        &["rocm"]
    }

    /// Distribution names are not interchangeable: their files share one
    /// Python import namespace. The source MIGraphX recipe also uses the
    /// onnxruntime-migraphx distribution name (upstream setup.py).
    pub(crate) fn selected_distribution(&self) -> &'static str {
        match self.config.install_method {
            OnnxInstallMethod::MigraphxWheel | OnnxInstallMethod::SourceBuild => "onnxruntime-migraphx",
            OnnxInstallMethod::PrebuiltWheel => "onnxruntime-rocm",
        }
    }

    fn selected_version(&self) -> Option<&str> {
        match self.config.install_method {
            OnnxInstallMethod::MigraphxWheel => Some(self.config.prebuilt_version()),
            OnnxInstallMethod::SourceBuild => Some(self.config.runtime_version()),
            OnnxInstallMethod::PrebuiltWheel => self.config.runtime_version.as_deref()
                .map(str::trim).filter(|v| !v.is_empty()),
        }
    }

    fn wheel_command(&self, action: &str, version: Option<&str>) -> ShellCommand {
        ShellCommand {
            program: self.config.python_bin.clone(),
            args: [
                "-I",
                "-c",
                include_str!("onnx_runtime_wheel.py"),
                action,
                self.selected_distribution(),
                version.unwrap_or_default(),
                include_str!("../common/component_python_wheels.py"),
            ].map(str::to_string).to_vec(),
            env: vec![],
            working_dir: None,
        }
    }

    fn run_wheel_query(&self, cmd: ShellCommand) -> anyhow::Result<String> {
        let output = std::process::Command::new(&cmd.program).args(&cmd.args).output()?;
        if !output.status.success() {
            anyhow::bail!("{}", String::from_utf8_lossy(&output.stderr).trim());
        }
        Ok(String::from_utf8(output.stdout)?.trim().to_string())
    }

    /// Read distribution metadata without importing the ORT binary.
    pub(crate) fn probe_selected_install(&self) -> anyhow::Result<Option<String>> {
        let output = self.run_wheel_query(self.wheel_command("probe", self.selected_version()))?;
        Ok((!output.is_empty()).then_some(output))
    }

    pub(crate) fn verified_wheel_identity(&self, token: &Path) -> anyhow::Result<OnnxWheelIdentity> {
        let cmd = self.wheel_transaction_command("identity", token);
        Ok(serde_json::from_str(&self.run_wheel_query(cmd)?)?)
    }

    fn wheel_transaction_command(&self, action: &str, token: &Path) -> ShellCommand {
        let mut cmd = self.wheel_command(action, self.selected_version());
        cmd.args.push(token.to_string_lossy().into_owned());
        cmd
    }

    /// Stage the selected PyPI wheel before installing anything.
    pub(crate) fn build_downloaded_wheel_command(&self, token: &Path) -> ShellCommand {
        self.wheel_transaction_command("download", token)
    }

    /// Install the fresh source build output, after verifying the wheel.
    pub fn build_wheel_install_command(&self, token: &Path) -> ShellCommand {
        let mut cmd = self.wheel_transaction_command("built", token);
        cmd.args.push(self.config.workdir().join("onnxruntime/build/Linux/Release/dist")
            .to_string_lossy().into_owned());
        cmd
    }

    pub(crate) fn build_wheel_rollback_command(&self, token: &Path) -> ShellCommand {
        self.wheel_transaction_command("rollback", token)
    }

    /// Construct a provider validation command for AMD ONNX Runtime.
    pub fn build_provider_validation_command(&self) -> ShellCommand {
        let script = r#"
import ctypes
import os
import onnxruntime as ort

if not getattr(ort, "__version__", None) or not hasattr(ort, "get_available_providers"):
    raise SystemExit(f"ONNX Runtime import incomplete: {getattr(ort, '__file__', '<unknown>')}")

priority = ["MIGraphXExecutionProvider", "ROCMExecutionProvider"]
available = ort.get_available_providers()
selected = next((p for p in priority if p in available), None)
if selected is None:
    capi = os.path.join(os.path.dirname(ort.__file__), "capi")
    loader_errors = []
    for lib in ("libonnxruntime_providers_migraphx.so", "libonnxruntime_providers_rocm.so"):
        path = os.path.join(capi, lib)
        if os.path.exists(path):
            try:
                ctypes.CDLL(path)
            except OSError as exc:
                loader_errors.append(f"{lib}: {exc}")
    raise SystemExit(
        "ONNX Runtime AMD provider unavailable; expected MIGraphXExecutionProvider "
        f"or legacy ROCMExecutionProvider; available={available}; "
        f"loader_errors={loader_errors or 'none'}"
    )
print(f"ONNX Runtime AMD provider ready: {selected}; available={available}")
"#;

        ShellCommand {
            program: self.config.python_bin.clone(),
            args: vec!["-c".to_string(), script.trim().to_string()],
            env: vec![],
            working_dir: None,
        }
    }

    // -----------------------------------------------------------------------
    // MIGraphX compile smoke test (repeat_while_changes hang detection)
    // -----------------------------------------------------------------------

    /// Construct a Python compile-smoke command for the MIGraphX EP.
    ///
    /// Loads the embedded opset-13 dynamic-batch Gather/Squeeze/MatMul/Add
    /// graph (identity weights, unit bias). It requires no authoring packages.
    /// Creates a session with
    /// `MIGraphXExecutionProvider`, and runs ONE inference — the exact point
    /// where MIGraphX's `program::compile` pass loop runs lazily (session build
    /// succeeds in seconds; the first `run()` never returns when a pass suite
    /// fails to converge). A non-converging `repeat_while_changes` loop
    /// (MIGraphX 2.15.0 defect class, e.g. simplify_reshapes oscillating) fails
    /// the install with a clear message instead of hanging.
    ///
    /// **Two-layer hang protection** (a Python SIGALRM alone cannot preempt a
    /// hang inside MIGraphX's C++ compile — the handler only runs between
    /// bytecodes): (1) the embedded script arms a 90s `SIGALRM` for
    /// Python-level stalls and to produce a precise error, and (2) the whole
    /// command is wrapped in GNU `timeout 120` as an external hard kill that
    /// terminates the process even when the interpreter is blocked in native
    /// code. rusty-stack targets Linux/ROCm, where coreutils `timeout` is
    /// guaranteed.
    pub fn build_migraphx_compile_smoke_command(&self) -> ShellCommand {
        let mut probe = self.build_migraphx_probe(false, str::to_owned);
        let mut args = vec!["--kill-after=5s".to_owned(), "120s".to_owned(), probe.program];
        args.append(&mut probe.args);
        probe.program = "timeout".to_owned();
        probe.args = args;
        probe
    }

    /// Used by Rust's bounded verification runner. Unlike the install-time
    /// diagnostic, a legacy provider-only runtime is not a verified GPU run.
    pub(crate) fn build_migraphx_verification_command(
        &self, wrap: impl FnOnce(&str) -> String,
    ) -> ShellCommand {
        self.build_migraphx_probe(true, wrap)
    }

    fn build_migraphx_probe(
        &self, strict: bool, wrap: impl FnOnce(&str) -> String,
    ) -> ShellCommand {
        let script = r#"
import base64
import signal
import json
import os
import re
import sys

class CompileTimeout(Exception):
    pass

def _handler(signum, frame):
    raise CompileTimeout("MIGraphX compile/run exceeded 90s "
                         "(repeat_while_changes non-convergence)")

# SIGALRM is POSIX-only; rusty-stack targets Linux/ROCm so this is fine.
signal.signal(signal.SIGALRM, _handler)
signal.setitimer(signal.ITIMER_REAL, 90.0)

try:
    import onnxruntime as ort
except ImportError as exc:
    raise SystemExit(f"MIGraphX compile smoke test FAILED: onnxruntime unavailable: {exc}")

try:
    available = ort.get_available_providers()
    if "MIGraphXExecutionProvider" not in available and "ROCMExecutionProvider" in available:
        if len(sys.argv) > 2 and sys.argv[2] == "strict":
            raise SystemExit("ONNX verification requires MIGraphXExecutionProvider and an executable inference smoke; legacy ROCMExecutionProvider advertisement is unsupported")
        print("MIGraphX compile smoke test SKIPPED (no MIGraphXExecutionProvider; "
              "legacy ROCMExecutionProvider path)")
        raise SystemExit(0)
    if "MIGraphXExecutionProvider" not in available:
        raise SystemExit(f"MIGraphX compile smoke test FAILED: no MIGraphX or legacy ROCm provider: {available}")

    # NumPy is a runtime dependency, not an ONNX authoring dependency.
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit(f"MIGraphX compile smoke test FAILED: NumPy runtime dependency missing: {exc}")
    model_bytes = base64.b64decode(sys.argv[1], validate=True)

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.enable_profiling = True
    sess = ort.InferenceSession(
        model_bytes,
        opts,
        providers=[
            ("MIGraphXExecutionProvider", {"migraphx_exhaustive_tune": "0"}),
            "CPUExecutionProvider",
        ],
    )
    # ORT retries with CPU when an EP fails to initialise, and may retry on
    # EPFail mid-run: without these two lines a GPU-less host prints OK and
    # exits 0, silently defeating the one check that guards the compile-hang
    # fix. (1) require MIGraphX to have been CLAIMED, then (2) forbid the
    # fallback, so any runtime EP failure aborts instead of quietly running
    # the graph on the CPU.
    providers = sess.get_providers()
    if "MIGraphXExecutionProvider" not in providers:
        raise SystemExit(
            "MIGraphX compile smoke test FAILED: session fell back away from "
            f"MIGraphXExecutionProvider (providers={providers})"
        )
    sess.disable_fallback()
    try:
        sess.run(None, {"input": np.ones((1, 16, 32), dtype=np.float32)})
    finally:
        profile_path = sess.end_profiling()
    try:
        with open(profile_path, encoding="utf-8") as profile_file:
            profile = json.load(profile_file)
    finally:
        try:
            os.remove(profile_path)
        except OSError:
            pass
    # ORT's MIGraphX GetSubGraph names its MetaDef with the graph name, model
    # hash and partition id. GraphPartitioner uses that name as the fused
    # KernelDef's op name and adds a provider prefix and index to the node
    # name. The profiler emits that node name plus `_kernel_time` and records
    # the kernel's op/provider. A shorter MGXKernel op label is only evidence
    # when paired with the same smoke graph's fused execution event.
    graph_kernel = re.compile(
        r"(?:MIGraphXExecutionProvider_)?(MGXKernel_graph_smoke_[0-9]+_[0-9]+)"
        r"(?:_[0-9]+)?_kernel_time"
    )
    if not isinstance(profile, list):
        raise SystemExit("MIGraphX compile smoke test FAILED: malformed ORT profile")
    node_events = [
        event for event in profile
        if isinstance(event, dict)
        and event.get("cat") == "Node"
        and isinstance(event.get("args"), dict)
    ]
    migraphx_nodes = []
    for event in node_events:
        name = event.get("name")
        args = event["args"]
        if args.get("provider") != "MIGraphXExecutionProvider" or not isinstance(name, str):
            continue
        match = graph_kernel.fullmatch(name)
        if match and args.get("op_name") in ("MGXKernel", match[1]):
            migraphx_nodes.append(event)
    if not migraphx_nodes:
        assigned = sorted({
            f"{event['args'].get('provider', '<missing>')}:{event['args'].get('op_name', '<unknown>')} "
            f"name={event.get('name', '<missing>')}"
            for event in node_events
        })
        raise SystemExit(
            "MIGraphX compile smoke test FAILED: profiler did not show this graph's "
            "MGXKernel partition assigned to MIGraphXExecutionProvider "
            f"(node provider:op:name assignments={assigned})"
        )
    # A partial MIGraphX partition of Gather/Squeeze alone cannot exercise
    # matrix compilation if ORT assigned MatMul (or its fusion) elsewhere.
    if any(event["args"].get("provider") != "MIGraphXExecutionProvider"
           and event["args"].get("op_name") in ("MatMul", "Gemm", "FusedMatMul")
           for event in node_events):
        raise SystemExit(
            "MIGraphX compile smoke test FAILED: smoke matrix compute still executed outside MIGraphX"
        )
    print("MIGraphX compile smoke test VERIFIED: profiler confirms "
          f"{len(migraphx_nodes)} node(s) assigned to MIGraphXExecutionProvider")
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
"#;

        let mut args = Vec::new();
        if strict {
            args.push("-I".to_string());
        }
        args.extend([
            "-c".to_string(),
            wrap(script.trim()),
            include_str!("assets/migraphx-smoke.onnx.b64").trim().to_string(),
        ]);
        if strict {
            args.push("strict".to_string());
        }
        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env: vec![],
            working_dir: None,
        }
    }

    // -----------------------------------------------------------------------
    // Model optimizer (ORT graph optimization for quantized models)
    // -----------------------------------------------------------------------

    /// Construct the Python command to run ORT graph optimization on an ONNX model.
    ///
    /// Applies `ORT_ENABLE_ALL` optimization level which fuses quantized ops
    /// (DynamicQuantizeLinear, MatMulInteger, etc.) into custom ops that bypass
    /// MIGraphX's broken kernels. The optimized model is saved alongside the original.
    ///
    /// **CPU-only pre-opt** (verified 2026-08-09 on `qwen3-embed-0.6b-dynamic-uint8`):
    /// running an EP (MIGraphX/ROCM) inside the pre-opt session bakes
    /// EP-compiled nodes into the serialized graph (unserializable) and can hang
    /// in MIGraphX's compile loop. The optimized model is then loaded with the
    /// MIGraphX EP as usual — this offline pre-optimization is the verified
    /// workaround for the MIGraphX 2.15.0 `repeat_while_changes` compile hang /
    /// `find_concat_transpose` assertion (see `scripts/probe_migraphx_compile_hang.py` L8).
    pub fn build_model_optimizer_command(&self, model_path: &str) -> ShellCommand {
        let optimized_path = format!("{}.optimized", model_path);

        let script = format!(
            "import onnxruntime as ort; \
             opts = ort.SessionOptions(); \
             opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL; \
             opts.optimized_model_filepath = '{optimized_path}'; \
             ort.InferenceSession('{model_path}', opts, providers=['CPUExecutionProvider']); \
             print('Optimized (CPU pre-opt): {model_path} -> {optimized_path}')"
        );

        ShellCommand {
            program: self.config.python_bin.clone(),
            args: vec!["-c".to_string(), script],
            env: vec![],
            working_dir: None,
        }
    }

    // -----------------------------------------------------------------------
    // Git clone command
    // -----------------------------------------------------------------------

    /// Construct the git clone command for ONNX Runtime.
    ///
    /// The original script clones:
    /// `git clone --recursive https://github.com/microsoft/onnxruntime.git`
    pub fn build_git_clone_command(&self) -> ShellCommand {
        ShellCommand {
            program: "git".to_string(),
            args: vec![
                "clone".to_string(),
                "--recursive".to_string(),
                "https://github.com/microsoft/onnxruntime.git".to_string(),
            ],
            env: vec![],
            working_dir: Some(self.config.workdir()),
        }
    }

    /// Construct the git checkout command for the release tag matching the
    /// configured runtime version (e.g. `v1.27.1`).
    pub fn build_git_checkout_command(&self) -> ShellCommand {
        ShellCommand {
            program: "git".to_string(),
            args: vec![
                "checkout".to_string(),
                format!("v{}", self.config.runtime_version()),
            ],
            env: vec![],
            working_dir: Some(self.config.workdir().join("onnxruntime")),
        }
    }

    /// Construct the git submodule update command.
    pub fn build_git_submodule_command(&self) -> ShellCommand {
        ShellCommand {
            program: "git".to_string(),
            args: vec![
                "submodule".to_string(),
                "update".to_string(),
                "--init".to_string(),
                "--recursive".to_string(),
            ],
            env: vec![],
            working_dir: Some(self.config.workdir().join("onnxruntime")),
        }
    }

    // -----------------------------------------------------------------------
    // Build command (VAL-INSTALL-010)
    // -----------------------------------------------------------------------

    /// Construct the ONNX Runtime build.sh command with ROCm flags.
    ///
    /// The original script runs `./build.sh` with many flags:
    /// - `--config Release`
    /// - `--build_wheel`
    /// - `--parallel $(nproc)-1`
    /// - `--use_rocm --rocm_home /opt/rocm`
    /// - `--rocm_version 70200`
    /// - `--use_migraphx --migraphx_home /opt/rocm`
    /// - `--cmake_extra_defines CMAKE_HIP_ARCHITECTURES=...`
    /// - Various CMAKE isolation defines
    /// - `--allow_running_as_root`
    pub fn build_build_command(&self, rocm_env: &RocmEnv) -> ShellCommand {
        let rocm_path = rocm_env
            .path()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| "/opt/rocm".to_string());

        let fallback = HipArchs::from_gpu_arch(self.config.gpu_arch());
        let hip_archs = self.config.gpu_arch.as_deref()
            .unwrap_or_else(|| fallback.cmake_hip_architectures());
        let nproc = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(1))
            .unwrap_or(3);

        // ONNX Runtime v1.23+ dropped `--use_rocm`/`--rocm_home`/`--rocm_version`
        // (verified against v1.27.1's build.py — zero `use_rocm` references).
        // The MIGraphX EP is built with `--use_migraphx --migraphx_home`; CMake
        // locates ROCm via CMAKE_PREFIX_PATH (below) and targets the GPU arch
        // via CMAKE_HIP_ARCHITECTURES. Passing the removed flags would make
        // argparse reject the build outright.
        let mut args = vec![
            "--config".to_string(),
            "Release".to_string(),
            "--build_wheel".to_string(),
            "--parallel".to_string(),
            nproc.to_string(),
            "--skip_tests".to_string(),
            "--use_migraphx".to_string(),
            "--migraphx_home".to_string(),
            rocm_path.clone(),
        ];

        if self.config.use_preinstalled_eigen {
            if let Some(ref eigen_path) = self.config.eigen_path {
                args.push("--use_preinstalled_eigen".to_string());
                args.push("--eigen_path".to_string());
                args.push(eigen_path.to_string_lossy().to_string());
            }
        }

        // CMAKE extra defines
        let cmake_extra_defines = vec![
            format!(
                "CMAKE_HIP_ARCHITECTURES={}",
                hip_archs
            ),
            "CMAKE_CXX_STANDARD=20".to_string(),
            "onnxruntime_USE_EXTERNAL_ABSEIL=OFF".to_string(),
            "CMAKE_DISABLE_FIND_PACKAGE_re2=ON".to_string(),
            "CMAKE_FIND_PACKAGE_NO_PACKAGE_REGISTRY=ON".to_string(),
            "CMAKE_FIND_PACKAGE_NO_SYSTEM_PACKAGE_REGISTRY=ON".to_string(),
            "CMAKE_FIND_USE_PACKAGE_REGISTRY=OFF".to_string(),
            "CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF".to_string(),
            format!("CMAKE_PREFIX_PATH={}", rocm_path),
            "re2_DIR=RE2_DIR-NOTFOUND".to_string(),
            "CMAKE_POLICY_VERSION_MINIMUM=3.5".to_string(),
        ];

        for define in cmake_extra_defines {
            args.push("--cmake_extra_defines".to_string());
            args.push(define);
        }

        if self.config.use_preinstalled_eigen {
            if let Some(ref eigen_path) = self.config.eigen_path {
                args.push("--cmake_extra_defines".to_string());
                args.push(format!(
                    "FETCHCONTENT_SOURCE_DIR_EIGEN={}",
                    eigen_path.to_string_lossy()
                ));
                args.push("--cmake_extra_defines".to_string());
                args.push("FETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER".to_string());
            }
        }

        args.push("--allow_running_as_root".to_string());

        let env = vec![];

        ShellCommand {
            program: "./build.sh".to_string(),
            args,
            env,
            working_dir: Some(self.config.workdir().join("onnxruntime")),
        }
    }

    // -----------------------------------------------------------------------
    // Build error detection (VAL-INSTALL-014)
    // -----------------------------------------------------------------------

    /// Check build output for errors.
    ///
    /// Detects common build failure patterns and propagates as an error.
    pub fn check_build_output(
        &self,
        stdout: &str,
        stderr: &str,
        exit_code: i32,
    ) -> Result<(), String> {
        if exit_code != 0 {
            let error_patterns = [
                "CMake Error",
                "error:",
                "FAILED:",
                "fatal error:",
                "Build failed",
                "ninja: build stopped",
                "Could NOT find",
            ];

            let combined = format!("{}\n{}", stdout, stderr);
            let detected_errors: Vec<&str> = error_patterns
                .iter()
                .filter(|p| combined.contains(*p))
                .copied()
                .collect();

            if detected_errors.is_empty() {
                return Err(format!(
                    "ONNX Runtime build failed with exit code {} (no specific error pattern detected)",
                    exit_code
                ));
            }

            return Err(format!(
                "ONNX Runtime build failed with exit code {}. Detected errors: {}",
                exit_code,
                detected_errors.join(", ")
            ));
        }

        Ok(())
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    // --- VAL-INSTALL-010: ONNX Runtime correct cmake command ---

    #[test]
    fn source_build_uses_exact_non_rdna3_target_and_sdk_path() {
        let sdk = PathBuf::from("/sdk/rocm");
        let rocm_env = RocmEnv::from_known(Some(sdk), "7.14.1".into());
        for arch in ["gfx90a", "gfx1032", "gfx1201"] {
            let installer = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
                gpu_arch: Some(arch.to_owned()),
                ..Default::default()
            });
            let cmd = installer.build_build_command(&rocm_env);
            assert!(cmd.args.contains(&format!("CMAKE_HIP_ARCHITECTURES={arch}")));
            assert!(cmd.args.contains(&"CMAKE_PREFIX_PATH=/sdk/rocm".to_string()));
        }
    }

    #[test]
    fn test_build_command_uses_migraphx_recipe_not_use_rocm() {
        // ONNX Runtime v1.23+ dropped --use_rocm/--rocm_home/--rocm_version
        // (verified: v1.27.1 build.py has zero `use_rocm`). The source build
        // uses --use_migraphx --migraphx_home + cmake defines (CMAKE_PREFIX_PATH
        // + CMAKE_HIP_ARCHITECTURES).
        let installer = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            rocm_version: Some("7.2.0".to_string()),
            gpu_arch: Some("gfx1100".to_string()),
            ..Default::default()
        });
        let rocm_env = RocmEnv::from_known(Some(PathBuf::from("/opt/rocm")), "7.2.0".to_string());
        let cmd = installer.build_build_command(&rocm_env);

        assert_eq!(cmd.program, "./build.sh");
        assert!(cmd.args.contains(&"--use_migraphx".to_string()));
        assert!(cmd.args.contains(&"--migraphx_home".to_string()));
        assert!(cmd.args.contains(&"--build_wheel".to_string()));
        assert!(cmd.args.contains(&"--skip_tests".to_string()));
        assert!(cmd.args.contains(&"--allow_running_as_root".to_string()));
        assert!(cmd.args.iter().any(|a| a == "/opt/rocm"));
        // Removed flags must NOT appear (argparse would reject them outright).
        for removed in ["--use_rocm", "--rocm_home", "--rocm_version"] {
            assert!(
                !cmd.args.contains(&removed.to_string()),
                "removed flag {removed} must not appear: {:?}",
                cmd.args
            );
        }
    }

    #[test]
    fn test_build_command_has_hip_architectures() {
        let installer = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            gpu_arch: Some("gfx1100".to_string()),
            ..Default::default()
        });
        let rocm_env = RocmEnv::from_known(Some(PathBuf::from("/opt/rocm")), "7.2.0".to_string());
        let cmd = installer.build_build_command(&rocm_env);

        assert!(cmd
            .args
            .iter()
            .any(|a| a == "CMAKE_HIP_ARCHITECTURES=gfx1100"));
    }

    #[test]
    fn test_build_command_has_cmake_extra_defines() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let rocm_env = RocmEnv::from_known(Some(PathBuf::from("/opt/rocm")), "7.2.0".to_string());
        let cmd = installer.build_build_command(&rocm_env);

        assert!(cmd
            .args
            .iter()
            .any(|a| a.contains("onnxruntime_USE_EXTERNAL_ABSEIL=OFF")));
        assert!(cmd
            .args
            .iter()
            .any(|a| a.contains("CMAKE_DISABLE_FIND_PACKAGE_re2=ON")));
        assert!(cmd
            .args
            .iter()
            .any(|a| a.contains("CMAKE_POLICY_VERSION_MINIMUM=3.5")));
    }

    // --- C++20 standard fix (fix-onnx-cmake-cxx20) ---

    #[test]
    fn test_build_command_includes_cmake_cxx_standard_20() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let rocm_env = RocmEnv::from_known(Some(PathBuf::from("/opt/rocm")), "7.2.0".to_string());
        let cmd = installer.build_build_command(&rocm_env);

        // The cmake command must include CMAKE_CXX_STANDARD=20 to fix
        // C++20 standard library test failures during cmake configuration.
        assert!(
            cmd.args.iter().any(|a| a.contains("CMAKE_CXX_STANDARD=20")),
            "build command must include CMAKE_CXX_STANDARD=20 cmake extra define, got args: {:?}",
            cmd.args
        );
    }

    #[test]
    fn test_build_command_cmake_cxx_standard_is_cmake_extra_define() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let rocm_env = RocmEnv::from_known(Some(PathBuf::from("/opt/rocm")), "7.2.0".to_string());
        let cmd = installer.build_build_command(&rocm_env);

        // Find the CMAKE_CXX_STANDARD=20 arg and verify it's preceded by --cmake_extra_defines
        let define_idx = cmd
            .args
            .iter()
            .position(|a| a.contains("CMAKE_CXX_STANDARD=20"));
        assert!(
            define_idx.is_some(),
            "CMAKE_CXX_STANDARD=20 not found in args"
        );

        let idx = define_idx.unwrap();
        assert!(
            idx > 0 && cmd.args[idx - 1] == "--cmake_extra_defines",
            "CMAKE_CXX_STANDARD=20 must be preceded by --cmake_extra_defines"
        );
    }

    #[test]
    fn test_build_command_does_not_override_env_vars() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let rocm_env = RocmEnv::from_known(Some(PathBuf::from("/opt/rocm")), "7.2.0".to_string());
        let cmd = installer.build_build_command(&rocm_env);

        assert!(
            cmd.env.is_empty(),
            "ONNX build must inherit ~/.mlstack_env, got env: {:?}",
            cmd.env
        );
    }

    #[test]
    fn test_build_command_has_parallel_flag() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let rocm_env = RocmEnv::from_known(Some(PathBuf::from("/opt/rocm")), "7.2.0".to_string());
        let cmd = installer.build_build_command(&rocm_env);

        assert!(cmd.args.contains(&"--parallel".to_string()));
    }

    #[test]
    fn test_build_command_env_vars() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let rocm_env = RocmEnv::from_known(Some(PathBuf::from("/opt/rocm")), "7.2.0".to_string());
        let cmd = installer.build_build_command(&rocm_env);

        assert!(cmd.env.is_empty());
    }

    #[test]
    fn test_build_command_with_eigen() {
        let installer = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            use_preinstalled_eigen: true,
            eigen_path: Some(PathBuf::from("/usr/include/eigen3")),
            ..Default::default()
        });
        let rocm_env = RocmEnv::from_known(Some(PathBuf::from("/opt/rocm")), "7.2.0".to_string());
        let cmd = installer.build_build_command(&rocm_env);

        assert!(cmd.args.contains(&"--use_preinstalled_eigen".to_string()));
        assert!(cmd.args.iter().any(|a| a.contains("/usr/include/eigen3")));
        assert!(cmd
            .args
            .iter()
            .any(|a| a.contains("FETCHCONTENT_SOURCE_DIR_EIGEN")));
    }

    // --- VAL-INSTALL-011: ONNX Runtime pip install from build output ---

    #[test]
    fn test_wheel_install_command() {
        let installer = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            python_bin: "/managed/onnx/bin/python".into(),
            install_method: OnnxInstallMethod::SourceBuild,
            ..Default::default()
        });
        let cmd = installer.build_wheel_install_command(Path::new("/tmp/transaction.json"));
        assert_eq!(cmd.program, "/managed/onnx/bin/python");
        assert_eq!(&cmd.args[..2], ["-I", "-c"]);
        assert_eq!(&cmd.args[3..6], ["built", "onnxruntime-migraphx", DEFAULT_ONNXRUNTIME_VERSION]);
        assert_eq!(cmd.args[7], "/tmp/transaction.json");
        assert!(cmd.args[8].ends_with("onnxruntime/build/Linux/Release/dist"));
        assert!(!cmd.args[8].contains('*'));
    }

    #[cfg(unix)]
    #[test]
    fn onnx_wheel_guard_preserves_conflicting_distributions_and_reuses_exact_install() {
        use std::process::Command;

        if !matches!(
            Command::new("python3").args(["-I", "-c", "import pip"]).output(),
            Ok(output) if output.status.success()
        ) {
            return;
        }
        let fixture = concat!(
            "import hashlib\nif hasattr(hashlib, 'file_digest'): del hashlib.file_digest\n__name__ = '__fixture__'\n",
            include_str!("onnx_runtime_wheel.py"),
            r#"
from types import SimpleNamespace
from io import BytesIO

package = "onnxruntime-migraphx"
hash_fixture = b"onnx-runtime-wheel-" * 200000
assert sha256_file(BytesIO(hash_fixture)) == sha256(hash_fixture).hexdigest()
pin = Version("1.27.1")
dists = []
calls = []
module = Path(sys.prefix) / "lib" / "onnxruntime" / "__init__.py"
record = "onnxruntime/__init__.py,sha256=fixture,0"
metadata.distributions = lambda: dists
metadata.packages_distributions = lambda: {"onnxruntime": [dist.metadata["Name"] for dist in dists]}
util.find_spec = lambda name: SimpleNamespace(origin=str(module)) if dists else None

def dist(name, version="1.27.1", origin=None, wheel_record=record):
    return SimpleNamespace(
        metadata={"Name": name}, version=version, files=["onnxruntime/__init__.py"],
        locate_file=lambda _: module,
        read_text=lambda path: {"direct_url.json": json.dumps(origin), "RECORD": wheel_record}.get(path),
    )

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    wheel = root / "onnxruntime_migraphx-1.27.1-py3-none-any.whl"
    token = root / "artifact.json"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("onnxruntime_migraphx-1.27.1.dist-info/METADATA",
                         "Name: onnxruntime-migraphx\nVersion: 1.27.1\nRequires-Dist: numpy>=1\n")

    def provision(component, requirements, expected):
        assert component == "ONNX Runtime"
        assert requirements == ["numpy>=1"] and expected == {}
        calls.append("prerequisites")

    def pip(*args):
        if args == ("uninstall", "--yes", package):
            calls.append("rollback")
            dists.clear()
            return
        assert calls == ["prerequisites"]
        calls.append("install")
        chosen = json.loads(token.read_text())
        assert chosen["name"] == package and chosen["url"] == wheel.resolve().as_uri()
        assert chosen["archive_sha256"] == sha256(wheel.read_bytes()).hexdigest()
        assert args == ("install", "--no-index", "--no-deps",
                        f"{chosen['url']}#sha256={chosen['archive_sha256']}")
        dists.append(dist(package, origin={
            "url": chosen["url"], "archive_info": {"hashes": {"sha256": chosen["archive_sha256"]}},
        }))

    guarded = {"pip": pip, "provision": provision}
    for incompatible in (
        [dist("onnxruntime")], [dist("onnxruntime-gpu")], [dist("vendor-ort")],
        [dist(package, "1.26")], [dist(package), dist("onnxruntime")], [dist(package), dist(package)],
    ):
        dists[:] = incompatible
        try:
            install(root, package, pin, guarded, token)
        except SystemExit as error:
            assert "Nothing was removed" in str(error)
        else:
            raise AssertionError(f"conflicting import accepted: {incompatible}")
        assert not calls and dists == incompatible

    dists[:] = [dist(package)]
    assert detect(package, pin) == "1.27.1"
    install(root, package, pin, guarded, token)
    assert not calls and not token.exists()
    assert not identity(package, pin, token)["newly_installed"]
    rollback(package, token, guarded)
    assert len(dists) == 1 and not calls

    dists.clear()
    assert detect(package, pin) is None
    install(root, package, pin, guarded, token)
    assert calls == ["prerequisites", "install"]
    own = dists[0]
    assert detect(package, pin) == "1.27.1"
    current = identity(package, pin, token)
    assert current["newly_installed"] and "record-sha256=" in current["provenance"]
    for drift in (dist(package), dist(package, "2.0"), dist("onnxruntime"),
                  dist(package, origin=json.loads(own.read_text("direct_url.json")), wheel_record="replacement")):
        dists[:] = [drift]
        try:
            rollback(package, token, guarded)
        except SystemExit:
            pass
        else:
            raise AssertionError("rollback accepted drifted distribution")
        assert dists == [drift] and calls == ["prerequisites", "install"]
    dists[:] = [own]
    rollback(package, token, guarded)
    assert not dists and calls == ["prerequisites", "install", "rollback"]
"#
        );
        let output = Command::new("python3").args(["-I", "-c", fixture]).output().unwrap();
        assert!(
            output.status.success(),
            "ONNX Runtime fixture failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn legacy_install_is_rejected_before_wheel_staging() {
        let error = validate_install_method(OnnxInstallMethod::PrebuiltWheel).unwrap_err();
        let reason = error.to_string();
        assert!(reason.contains("MLSTACK_ONNX_INSTALL_METHOD=migraphx"));
        assert!(reason.contains("No ONNX Runtime package was changed"));
        assert!(validate_install_method(OnnxInstallMethod::MigraphxWheel).is_ok());
        assert!(validate_install_method(OnnxInstallMethod::SourceBuild).is_ok());
    }

    #[test]
    fn test_legacy_wheel_targets_only_rocm_distribution() {
        let installer = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            install_method: OnnxInstallMethod::PrebuiltWheel,
            ..Default::default()
        });
        let cmd = installer.build_downloaded_wheel_command(Path::new("/tmp/transaction.json"));
        assert_eq!(&cmd.args[3..6], ["download", "onnxruntime-rocm", ""]);
    }

    // --- Git commands ---

    #[test]
    fn test_git_clone_command() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let cmd = installer.build_git_clone_command();
        assert_eq!(cmd.program, "git");
        assert!(cmd.args.contains(&"clone".to_string()));
        assert!(cmd.args.contains(&"--recursive".to_string()));
        assert!(cmd.args.iter().any(|a| a.contains("microsoft/onnxruntime")));
    }

    #[test]
    fn test_git_checkout_command() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let cmd = installer.build_git_checkout_command();
        // Checks out the tag matching the configured runtime version (1.27.1),
        // not a stale hardcoded tag.
        assert!(cmd
            .args
            .contains(&format!("v{}", DEFAULT_ONNXRUNTIME_VERSION)));
        assert!(cmd.args.contains(&"v1.27.1".to_string()));
    }

    #[test]
    fn test_git_checkout_command_follows_runtime_version() {
        let installer = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            runtime_version: Some("1.25.0".to_string()),
            ..Default::default()
        });
        let cmd = installer.build_git_checkout_command();
        assert!(cmd.args.contains(&"v1.25.0".to_string()));
    }

    #[test]
    fn test_runtime_version_filters_empty_to_default() {
        // An untrimmed/stale ctx.target_version of Some("") must NOT fall through
        // as the tag — it would produce an invalid `git checkout v` (no suffix).
        // Empty/whitespace values resolve to DEFAULT_ONNXRUNTIME_VERSION.
        let empty = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            runtime_version: Some(String::new()),
            ..Default::default()
        });
        assert_eq!(empty.config.runtime_version(), DEFAULT_ONNXRUNTIME_VERSION);
        assert_ne!(empty.config.runtime_version(), "");
        let ws = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            runtime_version: Some("   ".to_string()),
            ..Default::default()
        });
        assert_eq!(ws.config.runtime_version(), DEFAULT_ONNXRUNTIME_VERSION);
        // And a real value is preserved.
        let real = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            runtime_version: Some("1.25.0".to_string()),
            ..Default::default()
        });
        assert_eq!(real.config.runtime_version(), "1.25.0");
    }

    // --- HipArchs ---

    #[test]
    fn test_hip_archs_gfx1030() {
        let archs = HipArchs::from_gpu_arch("gfx1030");
        assert_eq!(archs.cmake_hip_architectures(), "gfx1030");
    }

    #[test]
    fn test_hip_archs_gfx1100() {
        let archs = HipArchs::from_gpu_arch("gfx1100");
        assert_eq!(
            archs.cmake_hip_architectures(),
            "gfx1100;gfx1101;gfx1102;gfx1103"
        );
    }

    #[test]
    fn test_hip_archs_gfx1200() {
        let archs = HipArchs::from_gpu_arch("gfx1200");
        assert_eq!(archs.cmake_hip_architectures(), "gfx1200;gfx1201");
    }

    #[test]
    fn test_hip_archs_default() {
        let archs = HipArchs::from_gpu_arch("gfx900");
        assert_eq!(archs.cmake_hip_architectures(), "gfx1100");
    }

    // --- VAL-INSTALL-045: ONNX Runtime declares dependency on ROCm ---

    #[test]
    fn test_dependencies() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let deps = installer.dependencies();
        assert!(deps.contains(&"rocm"));
    }

    // --- VAL-INSTALL-014: Build error detection ---

    #[test]
    fn test_build_error_cmake() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let result = installer.check_build_output("", "CMake Error at cmake/CMakeLists.txt:42", 1);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("CMake Error"));
    }

    #[test]
    fn test_build_error_ninja() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let result =
            installer.check_build_output("ninja: build stopped: subcommand failed.", "", 1);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("ninja: build stopped"));
    }

    #[test]
    fn test_build_error_success() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let result = installer.check_build_output("Build succeeded", "", 0);
        assert!(result.is_ok());
    }

    // --- Config defaults ---

    #[test]
    fn test_config_defaults() {
        let config = OnnxRuntimeConfig::default();
        assert_eq!(config.python_bin, "python3");
        assert!(!config.dry_run);
        assert!(config.rocm_version.is_none());
        assert!(config.rocm_release.is_none());
        assert!(config.gpu_arch.is_none());
        assert!(config.workdir.is_none());
        assert!(!config.use_preinstalled_eigen);
        assert!(config.eigen_path.is_none());
        assert_eq!(config.install_method, OnnxInstallMethod::MigraphxWheel);
        assert_eq!(config.runtime_version(), DEFAULT_ONNXRUNTIME_VERSION);
        assert_eq!(config.prebuilt_version(), PREBUILT_MIGRAPHX_VERSION);
    }

    // --- MIGraphX wheel install (PyPI prebuilt, default path) ---

    #[test]
    fn test_prebuilt_version_defaults_to_pinned() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        assert_eq!(installer.prebuilt_version(), PREBUILT_MIGRAPHX_VERSION);
        // Lock-step invariant: the default wheel version matches the manifest
        // target + DEFAULT_ONNXRUNTIME_VERSION so the honesty guard verifies the
        // version the default path actually installs.
        assert_eq!(installer.prebuilt_version(), DEFAULT_ONNXRUNTIME_VERSION);
        assert_eq!(installer.prebuilt_version(), "1.27.1");
    }

    #[test]
    fn test_install_method_from_env() {
        let _env = crate::test_support::lock_env();
        std::env::remove_var(ONNX_INSTALL_METHOD_ENV);
        assert_eq!(install_method_from_env(), OnnxInstallMethod::MigraphxWheel);
        for (v, expected) in [
            ("source", OnnxInstallMethod::SourceBuild),
            ("SOURCE-BUILD", OnnxInstallMethod::SourceBuild),
            ("prebuilt", OnnxInstallMethod::PrebuiltWheel),
            ("rocm", OnnxInstallMethod::PrebuiltWheel),
            ("migraphx", OnnxInstallMethod::MigraphxWheel),
            ("", OnnxInstallMethod::MigraphxWheel),
        ] {
            if v.is_empty() {
                std::env::remove_var(ONNX_INSTALL_METHOD_ENV);
            } else {
                std::env::set_var(ONNX_INSTALL_METHOD_ENV, v);
            }
            assert_eq!(install_method_from_env(), expected, "for {v:?}");
        }
    }

    #[test]
    fn test_prebuilt_version_from_env_override() {
        let _env = crate::test_support::lock_env();
        std::env::remove_var(ONNX_VERSION_ENV);
        assert_eq!(prebuilt_version_from_env(), None);
        std::env::set_var(ONNX_VERSION_ENV, "  1.30.0  ");
        assert_eq!(prebuilt_version_from_env(), Some("1.30.0".to_string()));
        std::env::set_var(ONNX_VERSION_ENV, "   ");
        assert_eq!(prebuilt_version_from_env(), None);
    }

    #[test]
    fn test_prebuilt_version_overridable() {
        let installer = OnnxRuntimeInstaller::new(OnnxRuntimeConfig {
            prebuilt_version: Some("1.23.2".to_string()),
            ..Default::default()
        });
        assert_eq!(installer.prebuilt_version(), "1.23.2");
    }

    #[test]
    fn test_migraphx_wheel_is_pinned_and_runs_in_selected_python() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let cmd = installer.build_downloaded_wheel_command(Path::new("/tmp/transaction.json"));
        assert_eq!(cmd.program, "python3");
        assert_eq!(&cmd.args[..2], ["-I", "-c"]);
        assert_eq!(&cmd.args[3..6], ["download", "onnxruntime-migraphx", PREBUILT_MIGRAPHX_VERSION]);
        assert!(!cmd.args.iter().any(|arg| arg == "--force-reinstall" || arg == "--upgrade"));
    }

    // --- Provider validation / model optimizer ---

    #[test]
    fn test_provider_validation_command() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let cmd = installer.build_provider_validation_command();
        assert_eq!(cmd.program, "python3");
        assert!(cmd.args.contains(&"-c".to_string()));
        let script = &cmd.args[1];
        assert!(script.contains("MIGraphXExecutionProvider"));
        assert!(script.contains("ROCMExecutionProvider"));
        assert!(script.contains("ctypes.CDLL"));
        assert!(script.contains("loader_errors"));
        assert!(cmd.env.is_empty());
    }

    #[test]
    fn test_migraphx_compile_smoke_command() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let cmd = installer.build_migraphx_compile_smoke_command();
        // External hard kill first: GNU timeout wraps python -c script. A bare
        // SIGALRM cannot preempt a hang inside MIGraphX's C++ compile.
        assert_eq!(cmd.program, "timeout");
        assert_eq!(cmd.args[0], "--kill-after=5s");
        assert_eq!(cmd.args[1], "120s");
        assert_eq!(cmd.args[2], "python3");
        assert!(cmd.args.contains(&"-c".to_string()));
        let script = &cmd.args[4];
        assert!(script.contains("signal.SIGALRM")); // in-process guard
        assert!(script.contains("MIGraphXExecutionProvider"));
        assert!(
            script.find("get_available_providers").unwrap()
                < script.find("import numpy as np").unwrap(),
            "legacy provider detection must precede optional smoke setup"
        );
        assert!(script.contains("migraphx_exhaustive_tune"));
        assert!(script.contains("sess.run")); // exercises lazy Compile()
        assert!(script.contains("CPUExecutionProvider"));
        // R28: ORT's silent CPU retry must not be able to fake a pass. The
        // provider must be claimed AND the fallback forbidden before run().
        assert!(script.contains("sess.get_providers()"));
        assert!(script.contains("sess.disable_fallback()"));
        assert!(script.contains("opts.enable_profiling = True"));
        assert!(script.contains("sess.end_profiling()"));
        assert!(script.contains("MIGraphXExecutionProvider\" not in providers"));
        assert!(script.contains("event.get(\"cat\") == \"Node\""));
        assert!(script.contains("MGXKernel_graph_smoke_"));
        assert!(script.contains("did not show this graph's"));
        // guard must fire BEFORE inference, never after a CPU-run "OK".
        let guard_at = script
            .find("MIGraphXExecutionProvider\" not in providers")
            .expect("provider-membership assertion present");
        let fallback_at = script
            .find("sess.disable_fallback()")
            .expect("disable_fallback present");
        let run_at = script.find("sess.run(").expect("sess.run present");
        assert!(guard_at < run_at && fallback_at < run_at);
        // O1: a MISSING MODULE must FAIL, not skip. The step exists to prove the
        // graph compiled and ran; exiting 0 on ImportError recorded the EP as
        // available off a check that never executed (onnx/numpy can be absent
        // from the managed interpreter — components install with --no-deps).
        // Assert structurally rather than by string: the import handler must
        // raise, and it must come before anything that could claim success.
        let import_fail_at = script
            .find("NumPy runtime dependency missing")
            .expect("missing-module failure present");
        let assert_at = script
            .find("sess.disable_fallback()")
            .expect("disable_fallback present");
        assert!(
            import_fail_at < assert_at,
            "missing-module guard must precede the run path"
        );
        // The legacy ROCMExecutionProvider case KEEPS its benign skip: that
        // build cannot exhibit the lazy-compile hang, so failing it would break
        // a healthy install. Exactly one exit-0 skip must remain.
        assert_eq!(
            script.matches("SystemExit(0)").count(),
            1,
            "only the legacy ROCM-EP skip may exit 0"
        );
        let legacy_skip_at = script
            .find("no MIGraphXExecutionProvider")
            .expect("legacy skip reason present");
        let exit0_at = script.find("SystemExit(0)").expect("legacy skip present");
        assert!(
            legacy_skip_at < exit0_at,
            "the surviving exit-0 belongs to the legacy ROCM-EP skip"
        );
        assert!(script.contains("SKIPPED"));
        assert!(cmd.env.is_empty());
    }

    #[test]
    fn test_migraphx_smoke_uses_packaged_model_without_pip_or_onnx_authoring() {
        let cmd = OnnxRuntimeInstaller::with_defaults().build_migraphx_compile_smoke_command();
        let script = &cmd.args[4];
        assert!(script.contains("base64.b64decode(sys.argv[1], validate=True)"));
        assert!(!script.contains("from onnx import") && !script.contains("pip install"));
        assert!(cmd.args[5].len() > 4000);
    }

    #[cfg(unix)]
    #[test]
    fn smoke_requires_profiler_evidence_of_migraphx_node_placement() {
        use serde_json::json;
        use std::process::Command;

        let root = tempfile::tempdir().unwrap();
        let installer = OnnxRuntimeInstaller::with_defaults();
        let smoke = installer.build_migraphx_compile_smoke_command();
        let run = |profile: &serde_json::Value| {
            Command::new(&smoke.program)
                .args(&smoke.args)
                .env("PYTHONPATH", root.path())
                .env("PYTHONDONTWRITEBYTECODE", "1")
                .env("ONNX_SMOKE_TEST_PROFILE", profile.to_string())
                .output()
                .expect("timeout/python should execute")
        };

        // No numpy/onnx test doubles are present. A legacy ROCm runtime must
        // skip before importing either optional authoring dependency.
        std::fs::write(
            root.path().join("onnxruntime.py"),
            "__version__='test'\ndef get_available_providers(): return ['ROCMExecutionProvider']\n",
        )
        .unwrap();
        let legacy = run(&json!([]));
        assert!(
            legacy.status.success(),
            "legacy path should skip: {}",
            String::from_utf8_lossy(&legacy.stderr)
        );
        assert!(String::from_utf8_lossy(&legacy.stdout).contains("SKIPPED"));

        std::fs::write(
            root.path().join("numpy.py"),
            "float32=object()\ndef ones(*args, **kwargs): return object()\n",
        )
        .unwrap();
        std::fs::write(
            root.path().join("onnxruntime.py"),
            r#"
__version__='test'
def get_available_providers(): return ['MIGraphXExecutionProvider','CPUExecutionProvider']
class SessionOptions: pass
class S:
 def get_providers(self): return ['MIGraphXExecutionProvider','CPUExecutionProvider']
 def disable_fallback(self): self.fallback_disabled = True
 def run(self,*a): assert self.fallback_disabled
 def end_profiling(self):
  import os, tempfile
  with tempfile.NamedTemporaryFile(mode='w', delete=False) as f:
   f.write(os.environ['ONNX_SMOKE_TEST_PROFILE'])
   return f.name
def InferenceSession(model, options, **kwargs):
 assert options.enable_profiling is True
 assert isinstance(model, bytes) and len(model) > 4000
 return S()
"#,
        )
        .unwrap();

        let gpu = "MIGraphXExecutionProvider";
        let cpu = "CPUExecutionProvider";
        let name = "MIGraphXExecutionProvider_MGXKernel_graph_smoke_12345_0_1_kernel_time";
        let op = "MGXKernel_graph_smoke_12345_0";
        let event = |cat: &str, name: &str, provider: &str, op: &str| json!({"cat": cat, "name": name, "args": {"provider": provider, "op_name": op}});
        let fused = event("Node", name, gpu, op);
        let cpu_matmul = event("Node", "MatMul_0_kernel_time", cpu, "MatMul");
        for valid in [&fused, &event("Node", name, gpu, "MGXKernel")] {
            let output = run(&json!([valid]));
            assert!(
                output.status.success(),
                "MIGraphX node assignment must pass: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("profiler confirms"));
        }

        // An unrelated MIGraphX partition and a provider-owned copy/control
        // op are not evidence that this smoke graph reached the fused kernel.
        for invalid in [
            cpu_matmul.clone(),
            event("Node", name, cpu, op),
            event(
                "Node",
                "MGXKernel_graph_other_12345_0_kernel_time",
                gpu,
                "MGXKernel_graph_other_12345_0",
            ),
            event("Node", "MemcpyToHost_0_kernel_time", gpu, "MemcpyToHost"),
            event("Node", name, gpu, "Shape"),
            event("Node", name, gpu, "MGXKernel_graph_smoke_12345_9"),
            event("Node", "MGXKernel_graph_smoke_12345_0", gpu, op),
            event("Session", name, gpu, op),
        ] {
            let output = run(&json!([invalid]));
            assert!(
                !output.status.success(),
                "unrelated profile evidence must fail: {invalid}"
            );
            assert!(String::from_utf8_lossy(&output.stderr).contains("did not show this graph's"));
        }
        let partial_partition = run(&json!([fused, cpu_matmul]));
        assert!(!partial_partition.status.success());
        assert!(String::from_utf8_lossy(&partial_partition.stderr)
            .contains("smoke matrix compute still executed outside MIGraphX"));
    }

    #[test]
    fn test_model_optimizer_command() {
        let installer = OnnxRuntimeInstaller::with_defaults();
        let cmd = installer.build_model_optimizer_command("/path/to/model.onnx");
        assert_eq!(cmd.program, "python3");
        assert!(cmd.args.contains(&"-c".to_string()));
        let script = &cmd.args[1];
        // CPU-only pre-opt: running an EP here bakes in unserializable compiled
        // nodes and can hang (verified 2026-08-09, probe L8).
        assert!(script.contains("CPUExecutionProvider"));
        assert!(!script.contains("MIGraphXExecutionProvider"));
        assert!(!script.contains("ROCMExecutionProvider"));
        assert!(script.contains("ORT_ENABLE_ALL"));
        assert!(script.contains("/path/to/model.onnx"));
        assert!(script.contains("/path/to/model.onnx.optimized"));
        assert!(cmd.env.is_empty());
    }

    // --- OnnxInstallMethod ---

    #[test]
    fn test_install_method_default() {
        assert_eq!(
            OnnxInstallMethod::default(),
            OnnxInstallMethod::MigraphxWheel
        );
    }
}
