//! vLLM installer — ports `scripts/install_vllm_multi.sh`.
//!
//! Constructs correct git clone URL/branch + pip install commands for vLLM
//! with ROCm support. vLLM depends on PyTorch (validated via preflight check).
//!
//! # Validation Assertions
//!
//! - **VAL-INSTALL-015**: vLLM correct git clone and pip install
//! - **VAL-INSTALL-042**: vLLM declares dependency on PyTorch

/// Fallback vLLM version — used ONLY when PyPI is unreachable or no release
/// satisfies the user's version/age gate. Otherwise the installer resolves a
/// live version from PyPI (see `resolve_version_with_policy`) so no manual bump
/// is needed across releases. Also provides the `VLLM_VERSION_OVERRIDE` value
/// that suppresses vLLM's `+rocmNNN` build label (avoids pip's filename-vs-
/// metadata cascade).
const VLLM_SOURCE_VERSION: &str = "0.31.0";

/// Python: query PyPI for vLLM releases, apply the version-lag + age gate, and
/// print the selected version (empty if none qualifies). Run as
/// `python -c <this> <lag> <age>` (argv[1]=lag, argv[2]=age). Drops pre-releases,
/// sorts by version descending, then picks the newest release that is BOTH
/// beyond the newest `lag` AND at least `age` days old.
const VLLM_VERSION_POLICY_PY: &str = r#"
import json, urllib.request, sys, datetime
lag = int(sys.argv[1]); age = int(sys.argv[2])
try:
    from packaging.version import Version
except Exception:
    Version = None
data = json.load(urllib.request.urlopen('https://pypi.org/pypi/vllm/json', timeout=20))
rels = data.get('releases', {})
now = datetime.datetime.now(datetime.timezone.utc)
cands = []
for ver, files in rels.items():
    if not files:
        continue
    if Version:
        try:
            lv = Version(ver)
        except Exception:
            continue
        if lv.is_prerelease:
            continue
    ut = files[0].get('upload_time_iso_8601') or files[0].get('upload_time') or ''
    try:
        dt = datetime.datetime.fromisoformat(ut.replace('Z', '+00:00'))
    except Exception:
        continue
    # upload_time (legacy) is timezone-naive; coerce to UTC so now-dt works.
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    cands.append((ver, dt, lv if Version else None))
cands.sort(key=lambda x: (x[2] if Version else x[1]), reverse=True)
for idx, (ver, dt, _lv) in enumerate(cands):
    if idx < lag:
        continue
    if age > 0 and (now - dt).days < age:
        continue
    print(ver)
    sys.exit(0)
print('')
"#;

// ===========================================================================
// Types
// ===========================================================================

/// Installation method for vLLM.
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

/// Configuration for the vLLM installer.
#[derive(Debug, Clone)]

pub struct VllmConfig {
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
}

impl Default for VllmConfig {
    fn default() -> Self {
        Self {
            rocm_version: "7.2.0".to_string(),
            gpu_arch: "gfx1100".to_string(),
            python_bin: "python3".to_string(),
            method: InstallMethod::Auto,
            dry_run: false,
            strict_rocm: true,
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

/// Quote a path/word for a POSIX shell, but only when it needs it.
///
/// Why it exists: the launcher interpolated `python_bin` raw, so a configured
/// interpreter with a space in its path (`/home/ML User/venv/bin/python`)
/// became TWO shell words — the shell ran `/home/ML` and the launcher died
/// with "not found" instead of serving. Quoting only when necessary keeps the
/// default rendering byte-identical for ordinary paths.
///
/// The unquoted set is deliberately MINIMAL: alphanumerics plus `/ . _ -`, the
/// characters that cannot be read as anything but themselves in any shell
/// context. `@ % + = ,` used to ride along and that was too permissive —
/// `%`/`+`/`=` are operators in some shells (fish, csh; `=` also bites inside
/// `${...}` and assignment-looking words), so one stray character can turn an
/// interpreter path into a parse error or, worse, a silently different word.
/// No real path needs them, and anything outside the set is quoted, so no
/// valid interpreter can break.
fn shell_quote(value: &str) -> String {
    let plain = !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "/._-".contains(c));
    if plain {
        return value.to_string();
    }
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// The vLLM installer.
pub struct VllmInstaller {
    config: VllmConfig,
}

impl VllmInstaller {
    /// Sanitized launcher for the vLLM CLI (`~/.mlstack/bin/vllm-serve`).
    ///
    /// Why it exists: the operator shell's PYTHONPATH carries the RCCL
    /// overlay whose `sitecustomize.py` re-execs torch-bearing interpreters
    /// through ld.so. Transparent for plain runs, but it corrupts the
    /// multiprocessing spawn channel vLLM's EngineCore relies on — children
    /// died with `_pickle.UnpicklingError: unpickling stack underflow`
    /// before a single line of engine code ran (2026-08-26/27). This wrapper:
    /// - strips BOTH poison PYTHONPATH entries (onnxruntime build dir AND the
    ///   RCCL overlay python) plus the overlay env vars,
    /// - auto-keeps the RCCL shim ONLY when tensor-parallelism >1 is actually
    ///   requested (stock system librccl is broken; TP needs the overlay),
    /// - pins HIP visibility and clears CUDA_* deprecation sources,
    /// - sets the standing dual-GPU guards (HSA_ENABLE_SDMA=0,
    ///   KMP_DUPLICATE_LIB_OK=TRUE).
    pub fn launcher_script(&self) -> String {
        self.launcher_script_with_gpus(&crate::installer::detect_gpu_list())
    }

    /// Pure variant taking explicit GPU devices — unit-testable without probing.
    pub fn launcher_script_with_gpus(&self, gpus: &str) -> String {
        let python = shell_quote(&self.config.python_bin);
        format!(
            r#"#!/bin/sh
# rusty-stack vLLM launcher — sanitized environment for mp-spawn safety.
# See VllmInstaller::launcher_script docs; bypass with raw `vllm` at your own risk.
KEEP_RCCL="${{MLSTACK_VLLM_KEEP_RCCL:-}}"
TP_REQUESTED=""
# Walk the argument vector directly (NOT `printf '%s\n' "$@"`, which puts an
# option and its value on SEPARATE lines so `--tensor-parallel-size 2` never
# matched the old one-line regex). Separate and `=` forms both count, and the
# value is compared as a WHOLE INTEGER so `10` is TP>1 while `1` is not.
#
# The scan MUST NOT touch this script's own positional parameters: `"$@"` is
# passed through to `exec ... serve "$@"` below, and an earlier version looped
# `while [ "$#" -gt 0 ] ... shift`, which consumed the whole vector and launched
# vLLM with no model at all (reproduced: `MODEL --tensor-parallel-size 2 --port
# 9000` left ARGC=0). A function gets its own copy of "$@", so scanning inside
# one leaves the caller's arguments intact.
tp_from_args() {{
    for arg in "$@"; do
        case "$arg" in
            --tensor-parallel-size|--tp) _tp_expect=1 ;;
            --tensor-parallel-size=*|--tp=*) TP_VALUE="${{arg#*=}}" ;;
            *) if [ "${{_tp_expect:-}}" = 1 ]; then TP_VALUE="$arg"; _tp_expect=0; fi ;;
        esac
    done
}}
tp_from_args "$@"
case "$TP_VALUE" in
    ''|*[!0-9]*) ;;
    *) if [ "$TP_VALUE" -gt 1 ]; then TP_REQUESTED="$TP_VALUE"; fi ;;
esac
if [ -n "$TP_REQUESTED" ] && [ -z "$KEEP_RCCL" ]; then
    KEEP_RCCL=1
    echo "[vllm-serve] TP>1 requested: keeping stack RCCL overlay (stock librccl broken)"
fi

NEWPP=""
OLDIFS="$IFS"; IFS=':'
for d in $PYTHONPATH; do
    [ -z "$d" ] && continue
    case "$d" in
        "$HOME/onnxruntime_build/onnxruntime/build/Linux/Release") continue ;;
        "$HOME/.mlstack/components/rccl/active/python")
            [ -n "$KEEP_RCCL" ] || continue ;;
        *) ;;
    esac
    if [ -z "$NEWPP" ]; then NEWPP="$d"; else NEWPP="$NEWPP:$d"; fi
done
IFS="$OLDIFS"

if [ -z "$KEEP_RCCL" ]; then
    unset MLSTACK_RCCL_OVERLAY_DIR MLSTACK_RCCL_OVERLAY_PRELOAD MLSTACK_RCCL_OVERLAY_WRAPPER
fi

# GPU visibility: HIP is canonical on ROCm; CUDA_* triggers deprecation and
# PYTORCH_ROCM_DEVICE conflicts with explicit masks. An OPERATOR-provided
# visibility mask wins outright (shared-GPU workflows pin one card); absent
# that, all discrete GPUs are exposed and vLLM picks cuda:0.
#
# ROCR and HIP must be cleared TOGETHER. The managed env exports
# ROCR_VISIBLE_DEVICES=<physical> plus HIP_VISIBLE_DEVICES=<visible position>
# (env_setup::DeviceMask::hip_value) — HIP slot 0 is the dGPU only *after* ROCr
# has filtered and renumbered. Dropping ROCr while keeping an inherited HIP mask
# re-points HIP slot 0 at the physical iGPU, i.e. the exact device the installer
# excludes, so a relative HIP position is never left without its ROCr base.
if [ -n "${{HIP_VISIBLE_DEVICES:-}}" ]; then
    echo "[vllm-serve] honoring operator mask HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"
    # Keep ROCr only if it is actually there; a HIP-only operator pin is an
    # absolute selection and needs no ROCr base.
    if [ -z "${{ROCR_VISIBLE_DEVICES:-}}" ]; then
        unset ROCR_VISIBLE_DEVICES
    fi
elif [ -n "${{ROCR_VISIBLE_DEVICES:-}}" ]; then
    # ROCr-ONLY operator mask. This branch used to be unreachable: with HIP unset
    # the launcher overwrote the export with the install-time list and unset
    # ROCr, so on a shared multi-GPU host a launcher generated with both cards
    # exposed BOTH even though the operator had pinned one — and vLLM could
    # allocate on another workload's GPU. The operator's selection wins.
    #
    # Derive HIP from it rather than dropping it: ROCr filters and RENUMBERS, so
    # a single selected ordinal is slot 0 to every later layer (the
    # DeviceMask::hip_value rule). A GPU-<uuid> token is a device identity, not
    # a position, and stays verbatim.
    _sel="${{ROCR_VISIBLE_DEVICES%%,*}}"
    _sel=$(printf '%s' "$_sel" | tr -d ' ')
    case "$_sel" in
        GPU-*) export HIP_VISIBLE_DEVICES="$_sel" ;;
        *) export HIP_VISIBLE_DEVICES="0" ;;
    esac
    echo "[vllm-serve] deriving HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES from ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES"
else
    export HIP_VISIBLE_DEVICES="{gpus}"
    unset ROCR_VISIBLE_DEVICES
fi
unset CUDA_VISIBLE_DEVICES PYTORCH_ROCM_DEVICE
export HSA_ENABLE_SDMA=0
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONPATH="$NEWPP"

exec {python} -m vllm.entrypoints.cli.main serve "$@"
"#,
            gpus = gpus,
            python = python,
        )
    }

    /// Create a new vLLM installer with the given config.
    pub fn new(config: VllmConfig) -> Self {
        Self { config }
    }

    /// Create with default config.
    pub fn with_defaults() -> Self {
        Self::new(VllmConfig::default())
    }

    // -----------------------------------------------------------------------
    // Dependencies (VAL-INSTALL-042)
    // -----------------------------------------------------------------------

    /// vLLM depends on PyTorch.
    pub fn dependencies(&self) -> &[&str] {
        &["pytorch"]
    }

    /// Validate that all dependencies are satisfied.
    pub fn validate_dependencies(&self, installed_components: &[&str]) -> anyhow::Result<()> {
        for dep in self.dependencies() {
            if !installed_components.contains(dep) {
                anyhow::bail!("vLLM requires '{}' to be installed first", dep);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // ROCm detection helpers
    // -----------------------------------------------------------------------

    /// Detect ROCm major.minor version.
    pub fn detect_rocm_mm(&self) -> String {
        let v = &self.config.rocm_version;
        // Extract major.minor from version string
        let parts: Vec<&str> = v.split('.').collect();
        if parts.len() >= 2 {
            format!("{}.{}", parts[0], parts[1])
        } else {
            "7.2".to_string()
        }
    }

    /// Get the ROCm PyTorch wheel index URL.
    pub fn rocm_index_url(&self) -> String {
        let mm = self.detect_rocm_mm();
        format!("https://repo.radeon.com/rocm/manylinux/rocm-rel-{mm}/")
    }

    /// Get the vLLM ROCm wheels extra index URL.
    pub fn vllm_wheels_url(&self) -> &'static str {
        "https://wheels.vllm.ai/rocm/"
    }

    // -----------------------------------------------------------------------
    // Command construction (VAL-INSTALL-015)
    // -----------------------------------------------------------------------

    /// Construct the pip install command for vLLM from ROCm wheels.
    ///
    /// The original script uses:
    /// `pip install --no-cache-dir --no-deps vllm --extra-index-url https://wheels.vllm.ai/rocm/`
    pub fn build_vllm_install_command(&self) -> ShellCommand {
        let use_break = self.config.method == InstallMethod::Global
            || self.config.method == InstallMethod::Auto;

        let mut args = vec!["-m".to_string(), "pip".to_string(), "install".to_string()];
        if use_break {
            args.push("--break-system-packages".to_string());
        }
        args.extend([
            "--no-cache-dir".to_string(),
            "--no-deps".to_string(),
            "vllm".to_string(),
            "--extra-index-url".to_string(),
            self.vllm_wheels_url().to_string(),
        ]);

        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env: vec![],
        }
    }

    /// Construct the pip install command for vLLM dependencies.
    ///
    /// Installs the core dependencies needed by vLLM (excluding torch and xformers).
    pub fn build_deps_install_command(&self) -> ShellCommand {
        let use_break = self.config.method == InstallMethod::Global
            || self.config.method == InstallMethod::Auto;

        let mut args = vec!["-m".to_string(), "pip".to_string(), "install".to_string()];
        if use_break {
            args.push("--break-system-packages".to_string());
        }
        args.extend([
            "--no-cache-dir".to_string(),
            "--no-deps".to_string(),
            "--extra-index-url".to_string(),
            self.vllm_wheels_url().to_string(),
        ]);

        // vLLM 0.25.x direct deps from package metadata, excluding torch/triton/
        // xformers and CUDA/NVIDIA packages. `--no-deps` is intentional: vLLM is
        // torch-adjacent, so Rusty must not let transitive deps replace ROCm
        // stack packages or pull CUDA runtime wheels.
        let deps = [
            "aiohttp>=3.13.3",
            "amd-quark>=0.8.99",
            "anthropic>=0.71.0",
            "astor",
            "blake3",
            "boto3",
            "botocore",
            "cachetools",
            "cbor2",
            "cloudpickle",
            "datasets",
            "docstring-parser",
            "einops",
            "evaluate",
            "fastsafetensors>=0.3.2",
            "filelock>=3.16.1",
            "googleapis-common-protos",
            "hiredis",
            "httpx-sse",
            "humanize",
            "ijson",
            "importlib-metadata",
            "jmespath",
            "joblib",
            "jsonschema>=4.23.0",
            "libnacl",
            "loguru",
            "mcp",
            "mistral-common[image]>=1.11.5",
            "ml-dtypes",
            "model-hosting-container-standards>=0.1.14,<1.0.0",
            "msgspec",
            "colorama",
            "narwhals",
            "onnx-ir",
            "onnxscript",
            "onnxslim",
            "openai>=2.0.0",
            "openai-harmony>=0.0.3",
            "opentelemetry-api>=1.27.0",
            "opentelemetry-exporter-otlp>=1.27.0",
            "opentelemetry-exporter-otlp-proto-common>=1.27.0",
            "opentelemetry-exporter-otlp-proto-grpc>=1.27.0",
            "opentelemetry-exporter-otlp-proto-http>=1.27.0",
            "opentelemetry-proto>=1.27.0",
            "opentelemetry-sdk>=1.27.0",
            "opentelemetry-semantic-conventions>=0.59b0",
            "opentelemetry-semantic-conventions-ai>=0.4.1",
            "opentelemetry-util-http>=0.59b0",
            "opencv-python-headless>=4.13.0",
            "packaging>=24.2",
            "partial-json-parser",
            "peft",
            "pillow",
            "plotly",
            "prometheus-client>=0.18.0",
            "prometheus-fastapi-instrumentator>=8.0.0",
            "protobuf>=6.33.5,<7.0.0",
            "psutil",
            "py-cpuinfo",
            "pybase64",
            "pydantic-settings",
            "pytest-asyncio",
            "pyjwt",
            "python-json-logger",
            "python-dotenv",
            "python-multipart",
            "pyyaml",
            "pyzmq>=25.0.0",
            "redis",
            "regex",
            "requests>=2.26.0",
            "safetensors>=0.6.2",
            "s3transfer",
            "sentencepiece",
            "setproctitle",
            "setuptools-rust>=1.9.0",
            "setuptools-scm>=8",
            "six>=1.16.0",
            "sse-starlette",
            "starlette>=1.0.1",
            "supervisor",
            "tiktoken>=0.6.0",
            "timm>=1.0.17",
            "tokenizers>=0.21.1",
            "tqdm",
            "transformers>=5.5.3",
            "typing-extensions>=4.10",
            "uvicorn",
            "uvloop",
            "watchfiles",
            "zipp",
            "zstandard",
        ];
        for dep in deps {
            args.push(dep.to_string());
        }

        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env: vec![],
        }
    }

    /// Construct the pip install command for vLLM versioned dependencies.
    ///
    /// These have specific version pins from the original script.
    pub fn build_versioned_deps_command(&self) -> ShellCommand {
        let use_break = self.config.method == InstallMethod::Global
            || self.config.method == InstallMethod::Auto;

        let mut args = vec!["-m".to_string(), "pip".to_string(), "install".to_string()];
        if use_break {
            args.push("--break-system-packages".to_string());
        }
        args.extend([
            "--no-cache-dir".to_string(),
            "--no-deps".to_string(),
            "--extra-index-url".to_string(),
            self.vllm_wheels_url().to_string(),
        ]);

        // Versioned vLLM 0.25.x deps from package metadata, excluding torch/CUDA.
        let deps = [
            "apache-tvm-ffi==0.1.10",
            "compressed-tensors==0.17.0",
            "conch-triton-kernels==1.2.1",
            "depyf==0.20.0",
            "diskcache==5.6.3",
            "fastapi[standard]>=0.133.0,<0.137.0",
            "grpcio==1.84.0",
            "grpcio-reflection==1.84.0",
            "lark==1.2.2",
            "llguidance>=1.7.0,<1.8.0",
            "llvmlite>=0.47.0,<0.48.0",
            "lm-format-enforcer==0.11.3",
            "numba==0.65.0",
            "outlines-core==0.2.14",
            "runai-model-streamer[azure,gcs,s3]==0.15.7",
            "setuptools>=77.0.3,<80.0.0",
            "tensorizer==2.10.1",
            "tilelang==0.1.12",
            "torch-c-dlpack-ext",
            "xgrammar>=0.2.1,<1.0.0",
            "z3-solver>=4.13.0,<4.15.5",
        ];
        for dep in deps {
            args.push(dep.to_string());
        }

        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env: vec![],
        }
    }

    /// Validate that the vLLM dependency closure is internally consistent.
    ///
    /// This is intentionally read-only. It catches stale or missing packages
    /// after Rusty's `--no-deps` installs without allowing pip to mutate torch,
    /// ROCm, CUDA/NVIDIA libraries, or any other stack component.
    /// Closure-scoped dependency integrity gate.
    ///
    /// The shared managed environment legitimately carries cross-component
    /// conflicts from OTHER stacks (mcp-agent-mail, gradio-custom,
    /// pymupdf...). Raw `pip check` exits 1 on all of them and false-fails
    /// this install. This gate classifies: conflicts touching vLLM's own
    /// two-level importlib-metadata closure are FATAL; everything else is
    /// logged as `[integrity][env-noise]` stderr warnings and ignored.
    pub fn build_integrity_check_command(&self) -> ShellCommand {
        let script = r#"import re, subprocess, sys
from importlib.metadata import distribution

def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()

def closure(root, depth=2):
    seen, frontier = set(), [root]
    for _ in range(depth):
        nxt = []
        for name in frontier:
            key = norm(name)
            if key in seen:
                continue
            try:
                dist = distribution(key)
            except Exception:
                continue
            seen.add(key)
            for req in (dist.requires or []):
                base = re.split(r"[;\[<>=!~\s]", req)[0].strip()
                if base:
                    k = norm(base)
                    if k not in seen:
                        nxt.append(k)
        frontier = nxt
    return seen

mine = closure("vllm")
proc = subprocess.run([sys.executable, "-m", "pip", "check"],
                      capture_output=True, text=True)

# "pip check" exits 0 (consistent) or 1 (conflicts found). Anything else, or a
# run that produced nothing at all, means the CHECKER failed — reading only
# stdout turned that into "closure consistent" + exit 0, i.e. the previous
# command's failure silently became a pass. Fail loudly on it.
if proc.returncode not in (0, 1):
    why = (proc.stderr or "").strip() or "exit code {}".format(proc.returncode)
    print("[integrity] pip check could not run: " + why, file=sys.stderr)
    sys.exit(1)
if not (proc.stdout or "").strip():
    why = (proc.stderr or "").strip() or "no output"
    print("[integrity] pip check produced no result: " + why, file=sys.stderr)
    sys.exit(1)

relevant, noise = [], []
for line in (proc.stdout or "").splitlines():
    if not line.strip():
        continue
    who_m = re.match(r"^([A-Za-z0-9_.\-]+)", line)
    who = norm(who_m.group(1)) if who_m else ""
    # Ownership rule: fatal only when the COMPLAINING HOLDER belongs to
    # vLLM's own closure. A foreign dist complaining about versions our
    # resolver raised is cross-stack negotiation noise — its own arm
    # reconciles on its next install.
    if who in mine:
        relevant.append(line)
    else:
        noise.append(line)

for line in noise:
    print("[integrity][env-noise] " + line, file=sys.stderr)

if relevant:
    print("[integrity] vLLM closure conflicts:", file=sys.stderr)
    for line in relevant:
        print("[integrity]   " + line, file=sys.stderr)
    sys.exit(1)

print(
    "[integrity] vLLM closure consistent "
    f"({len(noise)} unrelated env conflict(s) logged as noise)"
)
sys.exit(0)"#;
        ShellCommand {
            program: self.config.python_bin.clone(),
            args: vec!["-c".to_string(), script.to_string()],
            env: vec![],
        }
    }

    /// Construct the Triton cache environment setup command.
    ///
    /// Sets up writable cache directories for Triton kernel compilation.
    pub fn triton_cache_env(&self) -> Vec<(String, String)> {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        let triton_home = format!("{home}/.cache/mlstack/triton");

        vec![
            ("MLSTACK_TRITON_HOME".to_string(), triton_home.clone()),
            ("TRITON_HOME".to_string(), triton_home.clone()),
            (
                "TRITON_CACHE_DIR".to_string(),
                format!("{triton_home}/cache"),
            ),
            ("TRITON_DUMP_DIR".to_string(), format!("{triton_home}/dump")),
            (
                "TRITON_OVERRIDE_DIR".to_string(),
                format!("{triton_home}/override"),
            ),
        ]
    }

    /// Install the build tools vLLM's source build needs (cmake/ninja/wheel/
    /// setuptools/patchelf). The env already supplies ROCm dev headers + torch;
    /// these are the remaining pip-installable build tools. (rust/cargo, if an
    /// optional dep ever needs it, is a system package — not pip-installable.)
    pub fn build_tools_install_command(&self) -> ShellCommand {
        let use_break = self.config.method == InstallMethod::Global
            || self.config.method == InstallMethod::Auto;
        let mut args = vec!["-m".to_string(), "pip".to_string(), "install".to_string()];
        if use_break {
            args.push("--break-system-packages".to_string());
        }
        args.extend([
            "--no-cache-dir".to_string(),
            "cmake".to_string(),
            "ninja".to_string(),
            "wheel".to_string(),
            "setuptools".to_string(),
            // vLLM's sdist setup.py imports these at metadata-generation time
            // (`ModuleNotFoundError: No module named 'setuptools_rust'`). cargo/
            // rustc are a system dep (present at /usr/bin/cargo) — not pip.
            "setuptools-rust".to_string(),
            "setuptools-scm".to_string(),
            "patchelf".to_string(),
            // vLLM 0.27.1 closure gaps the strict --no-deps install cannot
            // satisfy: resolver co-satisfies with the rest of the env (no
            // other component pins these lower).
            "pydantic>=2.12.0".to_string(),
            "mistral-common[image]>=1.11.6".to_string(),
        ]);
        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env: vec![],
        }
    }

    /// Build vLLM FROM SOURCE against the env's installed torch.
    ///
    /// The prebuilt ROCm wheel is compiled against a specific torch (e.g.
    /// 2.11.0) and ABI-breaks against the env's torch (e.g. 2.12.1+rocm7.2) —
    /// `vllm._C.abi3.so: undefined symbol: _ZNR5torch7Library4_defE…`. Building
    /// the sdist with `--no-build-isolation` compiles the C/HIP extensions
    /// against the ACTUAL installed torch, so the symbols match. `--no-deps`
    /// guarantees pip NEVER swaps the env's torch (vLLM pins torch==<other>).
    /// Heavy: compiles C++/HIP (tens of minutes). VLLM_TARGET_DEVICE=rocm picks
    /// the ROCm backend. Non-negotiable: the env's torch is the only torch.
    pub fn build_source_install_command(&self, version: &str) -> ShellCommand {
        let use_break = self.config.method == InstallMethod::Global
            || self.config.method == InstallMethod::Auto;
        let mut args = vec!["-m".to_string(), "pip".to_string(), "install".to_string()];
        if use_break {
            args.push("--break-system-packages".to_string());
        }
        // `--no-binary vllm` = build from sdist (NOT the prebuilt CUDA wheel);
        // the pinned `vllm==<ver>` is the requirement pip installs.
        let req = format!("vllm=={version}");
        args.extend([
            "--no-cache-dir".to_string(),
            "--no-deps".to_string(),
            "--no-build-isolation".to_string(),
            "--no-binary".to_string(),
            "vllm".to_string(),
            req,
        ]);
        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env: vec![
                // ROCm build backend — the REAL ROCm selector (independent of the
                // version label). Guarantees C/HIP compilation, never CUDA.
                ("VLLM_TARGET_DEVICE".to_string(), "rocm".to_string()),
                ("VLLM_USE_ROCM".to_string(), "1".to_string()),
                ("USE_ROCM".to_string(), "1".to_string()),
                // Suppress vLLM's `+rocmNNN` build label. setup.py appends
                // +rocmNNN (from the local ROCm version) which mismatches the
                // PyPI sdist filename (X.Y.Z) → pip cascades through every
                // release downloading 36MB each. VLLM_VERSION_OVERRIDE makes
                // get_vllm_version() return the exact version EARLY (before the
                // append), so metadata == filename → no cascade. The version is
                // pinned (VLLM_SOURCE_VERSION) so the override matches the sdist
                // pip fetches. ROCm is still guaranteed by VLLM_TARGET_DEVICE.
                ("VLLM_VERSION_OVERRIDE".to_string(), version.to_string()),
            ],
        }
    }

    /// Resolve the vLLM version to build, applying the user's supply-chain gate.
    ///
    /// Queries PyPI's release list (versions + upload dates), drops pre-releases,
    /// then picks the newest release satisfying BOTH: (a) not within the
    /// `version_lag` newest (lag=1 = skip the latest), AND (b) at least
    /// `min_age_days` old (0 = no age requirement). Falls back to
    /// `VLLM_SOURCE_VERSION` if PyPI is unreachable or no release qualifies.
    pub fn resolve_version_with_policy(&self, version_lag: u32, min_age_days: u32) -> String {
        let out = std::process::Command::new(&self.config.python_bin)
            .args([
                "-c",
                VLLM_VERSION_POLICY_PY,
                &version_lag.to_string(),
                &min_age_days.to_string(),
            ])
            .output();
        if let Ok(o) = out {
            if o.status.success() {
                let v = String::from_utf8_lossy(&o.stdout).trim().to_string();
                if v.chars()
                    .next()
                    .map(|c| c.is_ascii_digit())
                    .unwrap_or(false)
                {
                    return v;
                }
            }
        }
        VLLM_SOURCE_VERSION.to_string()
    }

    /// Construct the force-reinstall command for vLLM wheel repair.
    pub fn build_force_reinstall_command(&self) -> ShellCommand {
        let args = vec![
            "-m".to_string(),
            "pip".to_string(),
            "install".to_string(),
            "--break-system-packages".to_string(),
            "--no-cache-dir".to_string(),
            "--force-reinstall".to_string(),
            "--no-deps".to_string(),
            "--extra-index-url".to_string(),
            self.vllm_wheels_url().to_string(),
            "vllm".to_string(),
        ];

        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env: vec![],
        }
    }

    /// Construct the source rebuild command for vLLM.
    ///
    /// Used as a fallback when wheel install fails. Accepts the
    /// policy-resolved `version` (the same value `build_source_install_command`
    /// pins) so the fallback honors the `resolve_version_with_policy`
    /// version-lag / min-age supply-chain gate instead of silently installing
    /// the newest bare `vllm` from source. `VLLM_VERSION_OVERRIDE` is set for
    /// the same reason as the primary source-install path: it suppresses the
    /// `+rocmNNN` build label that mismatches the sdist filename and forces pip
    /// to cascade through every release.
    pub fn build_source_rebuild_command(&self, version: &str) -> ShellCommand {
        let use_break = self.config.method == InstallMethod::Global
            || self.config.method == InstallMethod::Auto;
        let mut args = vec!["-m".to_string(), "pip".to_string(), "install".to_string()];
        if use_break {
            args.push("--break-system-packages".to_string());
        }
        // `--no-binary vllm` = build from sdist (NOT the prebuilt CUDA wheel);
        // the pinned `vllm==<ver>` is the requirement pip installs.
        let req = format!("vllm=={version}");
        args.extend([
            "--no-cache-dir".to_string(),
            "--force-reinstall".to_string(),
            "--no-deps".to_string(),
            "--no-build-isolation".to_string(),
            "--no-binary".to_string(),
            "vllm".to_string(),
            req,
        ]);

        ShellCommand {
            program: self.config.python_bin.clone(),
            args,
            env: vec![
                ("VLLM_TARGET_DEVICE".to_string(), "rocm".to_string()),
                ("VLLM_USE_ROCM".to_string(), "1".to_string()),
                ("USE_ROCM".to_string(), "1".to_string()),
                ("VLLM_VERSION_OVERRIDE".to_string(), version.to_string()),
            ],
        }
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // --- VAL-INSTALL-015: vLLM correct git clone and pip install ---

    #[test]
    fn test_vllm_install_command() {
        let installer = VllmInstaller::new(VllmConfig {
            method: InstallMethod::Global,
            ..Default::default()
        });
        let cmd = installer.build_vllm_install_command();
        assert_eq!(cmd.program, "python3");
        assert!(cmd.args.contains(&"-m".to_string()));
        assert!(cmd.args.contains(&"pip".to_string()));
        assert!(cmd.args.contains(&"install".to_string()));
        assert!(cmd.args.contains(&"--break-system-packages".to_string()));
        assert!(cmd.args.contains(&"--no-cache-dir".to_string()));
        assert!(cmd.args.contains(&"--no-deps".to_string()));
        assert!(cmd.args.contains(&"vllm".to_string()));
        assert!(cmd.args.contains(&"--extra-index-url".to_string()));
        assert!(cmd.args.iter().any(|a| a == "https://wheels.vllm.ai/rocm/"));
    }

    #[test]
    fn test_vllm_install_command_venv() {
        let installer = VllmInstaller::new(VllmConfig {
            method: InstallMethod::Venv,
            ..Default::default()
        });
        let cmd = installer.build_vllm_install_command();
        // Venv should NOT have --break-system-packages
        assert!(!cmd.args.contains(&"--break-system-packages".to_string()));
        assert!(cmd.args.contains(&"vllm".to_string()));
    }

    #[test]
    fn test_vllm_wheels_url() {
        let installer = VllmInstaller::with_defaults();
        assert_eq!(installer.vllm_wheels_url(), "https://wheels.vllm.ai/rocm/");
    }

    #[test]
    fn test_rocm_index_url() {
        let installer = VllmInstaller::new(VllmConfig {
            rocm_version: "7.2.0".to_string(),
            ..Default::default()
        });
        assert_eq!(
            installer.rocm_index_url(),
            "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/"
        );
    }

    #[test]
    fn test_rocm_index_url_legacy_version() {
        let installer = VllmInstaller::new(VllmConfig {
            rocm_version: "7.0.0".to_string(),
            ..Default::default()
        });
        assert_eq!(
            installer.rocm_index_url(),
            "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.0/"
        );
    }

    #[test]
    fn test_detect_rocm_mm() {
        let installer = VllmInstaller::new(VllmConfig {
            rocm_version: "7.2.0".to_string(),
            ..Default::default()
        });
        assert_eq!(installer.detect_rocm_mm(), "7.2");
    }

    #[test]
    fn test_deps_install_command() {
        let installer = VllmInstaller::new(VllmConfig {
            method: InstallMethod::Global,
            ..Default::default()
        });
        let cmd = installer.build_deps_install_command();
        assert!(cmd.args.contains(&"--no-deps".to_string()));
        assert!(cmd.args.contains(&"transformers>=5.5.3".to_string()));
        assert!(cmd.args.contains(&"einops".to_string()));
        assert!(cmd.args.contains(&"amd-quark>=0.8.99".to_string()));
        assert!(cmd.args.contains(&"evaluate".to_string()));
        assert!(cmd.args.contains(&"colorama".to_string()));
        assert!(cmd.args.contains(&"onnx-ir".to_string()));
        assert!(cmd.args.contains(&"onnxscript".to_string()));
        assert!(cmd.args.contains(&"boto3".to_string()));
        assert!(cmd.args.contains(&"httpx-sse".to_string()));
        assert!(cmd
            .args
            .contains(&"opentelemetry-semantic-conventions>=0.59b0".to_string()));
        assert!(cmd.args.contains(&"protobuf>=6.33.5,<7.0.0".to_string()));
        assert!(cmd
            .args
            .contains(&"model-hosting-container-standards>=0.1.14,<1.0.0".to_string()));
        assert!(cmd.args.contains(&"uvloop".to_string()));
        assert!(!cmd.args.iter().any(|arg| arg == "torch"));
        assert!(!cmd.args.iter().any(|arg| arg == "triton"));
        assert!(!cmd.args.iter().any(|arg| arg == "triton-kernels"));
        assert!(!cmd
            .args
            .iter()
            .any(|arg| arg.to_ascii_lowercase().contains("nvidia")));
        assert!(!cmd
            .args
            .iter()
            .any(|arg| arg.to_ascii_lowercase().contains("cuda")));
    }

    #[test]
    fn test_versioned_deps_command() {
        let installer = VllmInstaller::with_defaults();
        let cmd = installer.build_versioned_deps_command();
        assert!(cmd.args.contains(&"--no-deps".to_string()));
        assert!(cmd
            .args
            .iter()
            .any(|a| a.starts_with("conch-triton-kernels==")));
        assert!(cmd.args.iter().any(|a| a.starts_with("xgrammar>=")));
        assert!(cmd
            .args
            .iter()
            .any(|a| a.starts_with("outlines-core==0.2.14")));
        assert!(cmd.args.iter().any(|a| a.starts_with("llguidance>=1.7.0")));
        assert!(cmd.args.iter().any(|a| a.starts_with("llvmlite>=0.47.0")));
        assert!(cmd.args.iter().any(|a| a.starts_with("grpcio==1.84.0")));
        assert!(cmd.args.contains(&"torch-c-dlpack-ext".to_string()));
        assert!(cmd.args.contains(&"z3-solver>=4.13.0,<4.15.5".to_string()));
        assert!(!cmd.args.iter().any(|arg| arg == "torch"));
        assert!(!cmd.args.iter().any(|arg| arg == "triton"));
        assert!(!cmd.args.iter().any(|arg| arg == "triton-kernels"));
        assert!(!cmd
            .args
            .iter()
            .any(|arg| arg.to_ascii_lowercase().contains("nvidia")));
        assert!(!cmd
            .args
            .iter()
            .any(|arg| arg.to_ascii_lowercase().contains("cuda")));
    }

    #[test]
    fn test_integrity_check_command_is_read_only_and_scoped() {
        let installer = VllmInstaller::with_defaults();
        let cmd = installer.build_integrity_check_command();
        // inline read-only classifier: no pip install/upgrade anywhere
        assert_eq!(cmd.program, "python3");
        assert_eq!(cmd.args.first().map(String::as_str), Some("-c"));
        assert_eq!(cmd.args.len(), 2);
        assert!(cmd.env.is_empty());
        let script = &cmd.args[1];
        for anchor in [
            "pip",
            "check",                  // still drives pip check ...
            "distribution(",          // ... over the importlib closure walk
            "[integrity][env-noise]", // unrelated conflicts: visible, non-fatal
            "vLLM closure conflicts", // own-closure conflicts: fatal
        ] {
            assert!(script.contains(anchor), "missing anchor {anchor}");
        }
        // guard rails: strictly a checker — must never mutate the env
        for forbidden in ["install ", "--upgrade", "--force-reinstall"] {
            let needle = format!("subprocess.run([sys.executable, \"-m\", \"pip\", \"{forbidden}");
            assert!(
                !script.contains(&needle.replace("\"", "")),
                "integrity script must not invoke pip {forbidden}"
            );
        }
    }

    #[test]
    fn test_force_reinstall_command() {
        let installer = VllmInstaller::with_defaults();
        let cmd = installer.build_force_reinstall_command();
        assert!(cmd.args.contains(&"--force-reinstall".to_string()));
        assert!(cmd.args.contains(&"--no-deps".to_string()));
        assert!(cmd.args.contains(&"vllm".to_string()));
    }

    #[test]
    fn test_source_rebuild_command() {
        let installer = VllmInstaller::with_defaults();
        let cmd = installer.build_source_rebuild_command("0.31.0");
        assert!(cmd.args.contains(&"--no-build-isolation".to_string()));
        assert!(cmd.args.contains(&"--no-binary".to_string()));
        // The fallback must pin the resolved version (supply-chain gate honored),
        // not install bare `vllm`.
        assert!(cmd.args.contains(&"vllm==0.31.0".to_string()));
        assert!(cmd
            .env
            .iter()
            .any(|(k, v)| k == "VLLM_TARGET_DEVICE" && v == "rocm"));
        assert!(cmd
            .env
            .iter()
            .any(|(k, v)| k == "VLLM_USE_ROCM" && v == "1"));
        // VLLM_VERSION_OVERRIDE must mirror the pinned version so pip does not
        // cascade through releases (same contract as the primary source install).
        assert!(cmd
            .env
            .iter()
            .any(|(k, v)| k == "VLLM_VERSION_OVERRIDE" && v == "0.31.0"));
    }

    #[test]
    fn test_triton_cache_env() {
        let installer = VllmInstaller::with_defaults();
        let env = installer.triton_cache_env();
        assert!(env.iter().any(|(k, _)| k == "TRITON_HOME"));
        assert!(env.iter().any(|(k, _)| k == "TRITON_CACHE_DIR"));
        assert!(env.iter().any(|(k, _)| k == "TRITON_DUMP_DIR"));
    }

    // --- VAL-INSTALL-042: vLLM declares dependency on PyTorch ---

    #[test]
    fn test_dependencies() {
        let installer = VllmInstaller::with_defaults();
        assert!(installer.dependencies().contains(&"pytorch"));
    }

    #[test]
    fn test_validate_dependencies_success() {
        let installer = VllmInstaller::with_defaults();
        assert!(installer
            .validate_dependencies(&["pytorch", "rocm"])
            .is_ok());
    }

    #[test]
    fn test_validate_dependencies_missing_pytorch() {
        let installer = VllmInstaller::with_defaults();
        let result = installer.validate_dependencies(&["rocm"]);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("pytorch"));
    }

    #[cfg(test)]
    mod launcher_tests {
        use super::*;

        /// Extract the GPU-visibility `if/elif/else` block verbatim, so the test
        /// exercises the shipped text instead of a copy that can drift.
        fn visibility_block(script: &str) -> String {
            let start = script
                .find("if [ -n \"${HIP_VISIBLE_DEVICES:-}\" ]")
                .expect("the launcher must contain the visibility branch");
            let tail = &script[start..];
            let end = tail
                .find("export HSA_ENABLE_SDMA=0")
                .expect("the visibility branch must be followed by the SDMA guard");
            tail[..end].to_string()
        }

        /// Run the shipped visibility block with the given operator mask and
        /// report `${HIP_VISIBLE_DEVICES}/${ROCR_VISIBLE_DEVICES}` afterwards.
        fn run_visibility_block(script: &str, hip: Option<&str>, rocr: Option<&str>) -> String {
            let block = visibility_block(script);
            // `{gpus}` is the format! placeholder the installer substitutes.
            let block = block.replace("{gpus}", "0,1");
            let body = format!(
                "HIP_VISIBLE_DEVICES='{hip}'\nexport HIP_VISIBLE_DEVICES\n\
                 ROCR_VISIBLE_DEVICES='{rocr}'\nexport ROCR_VISIBLE_DEVICES\n\
                 unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES\n\
                 {setup}\n{{ {block} }} >/dev/null 2>&1\n\
                 printf '%s/%s' \"${{HIP_VISIBLE_DEVICES-}}\" \"${{ROCR_VISIBLE_DEVICES-}}\"",
                hip = hip.unwrap_or(""),
                rocr = rocr.unwrap_or(""),
                setup = match (hip, rocr) {
                    (Some(h), Some(r)) => format!(
                        "export HIP_VISIBLE_DEVICES='{h}'; export ROCR_VISIBLE_DEVICES='{r}'"
                    ),
                    (Some(h), None) => format!("export HIP_VISIBLE_DEVICES='{h}'"),
                    (None, Some(r)) => format!("export ROCR_VISIBLE_DEVICES='{r}'"),
                    (None, None) => String::new(),
                },
            );
            let out = std::process::Command::new("sh")
                .arg("-c")
                .arg(&body)
                .output()
                .expect("sh must run the visibility block");
            assert!(
                out.status.success(),
                "visibility block failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
            String::from_utf8_lossy(&out.stdout).to_string()
        }

        /// A ROCr-ONLY operator mask must not be widened to the install-time GPU
        /// list. Before this branch existed, HIP unset sent control to the
        /// `else`, which exported `HIP_VISIBLE_DEVICES=<all install GPUs>` and
        /// unset ROCr — so a launcher built on a two-GPU host exposed both cards
        /// to vLLM even though the operator had pinned one, letting a shared
        /// host allocate on a GPU running someone else's work.
        ///
        /// Non-vacuity: delete the `elif` branch and this returns `0,1/` instead
        /// of `0/2`, which is exactly the widening being prevented.
        #[test]
        fn rocr_only_operator_mask_is_honored_not_widened() {
            let script = VllmInstaller::new(VllmConfig {
                python_bin: "/managed/python".to_string(),
                ..Default::default()
            })
            .launcher_script_with_gpus("0,1");

            // ROCr pins physical card 2, HIP is unset. ROCr filters and
            // renumbers, so the single survivor is slot 0 downstream.
            assert_eq!(
                run_visibility_block(&script, None, Some("2")),
                "0/2",
                "a ROCr-only pin must keep ROCr and derive HIP slot 0, not fall \
                 back to the install-time GPU list"
            );

            // A GPU uuid is an identity, not a position: it passes verbatim.
            assert_eq!(
                run_visibility_block(&script, None, Some("GPU-abc123")),
                "GPU-abc123/GPU-abc123",
                "a uuid token must not be renumbered to an ordinal"
            );

            // An explicit HIP pin still wins outright and needs no ROCr base.
            assert_eq!(
                run_visibility_block(&script, Some("1"), Some("2")),
                "1/2",
                "an operator HIP pin must be honored and an accompanying ROCr \
                 base kept"
            );
            assert_eq!(
                run_visibility_block(&script, Some("1"), None),
                "1/",
                "a HIP-only pin needs no ROCr base"
            );

            // No operator mask at all: the install-time list is the default.
            assert_eq!(
                run_visibility_block(&script, None, None),
                "0,1/",
                "with no operator mask the install-time GPU list applies and \
                 ROCr must be cleared"
            );
        }

        #[test]
        fn launcher_sanitizes_spawn_environment() {
            let inst = VllmInstaller::new(VllmConfig {
                python_bin: "/managed/python".to_string(),
                ..Default::default()
            });
            let script = inst.launcher_script_with_gpus("0,1");
            assert!(script.contains("unset CUDA_VISIBLE_DEVICES PYTORCH_ROCM_DEVICE"));
            assert!(script.contains("HIP_VISIBLE_DEVICES="));
            assert!(script.contains("HSA_ENABLE_SDMA=0"));
            assert!(script.contains("KMP_DUPLICATE_LIB_OK=TRUE"));
            assert!(script.contains("onnxruntime_build"));
            assert!(script.contains("rccl/active/python"));
            assert!(script.contains("MLSTACK_VLLM_KEEP_RCCL"));
            assert!(
                script.contains("exec \"/managed/python\"")
                    || script.contains("exec /managed/python")
            );
            assert!(script.contains("-m vllm.entrypoints.cli.main serve"));
        }

        /// Run the launcher's TP detection exactly as /bin/sh will, with a stubbed
        /// interpreter, and report whether the RCCL overlay was kept.
        ///
        /// The bug this guards (R32) was invisible to a string assertion: the old
        /// `printf '%s\\n' "$@" | grep` put an option and its value on SEPARATE
        /// lines, so the common `--tensor-parallel-size 2` form was never
        /// detected and the launcher stripped the overlay TP>1 requires.
        fn tp_kept(args: &[&str]) -> bool {
            let script = VllmInstaller::new(VllmConfig {
                python_bin: "/usr/bin/true".to_string(),
                ..Default::default()
            })
            .launcher_script_with_gpus("0,1");
            let dir = std::env::temp_dir().join(format!(
                "rusty-vllm-tp-{}-{}",
                std::process::id(),
                args.len()
            ));
            std::fs::create_dir_all(&dir).expect("temp dir");
            let path = dir.join("launcher.sh");
            std::fs::write(&path, script).expect("write launcher");
            let output = std::process::Command::new("/bin/sh")
                .arg(&path)
                .args(args)
                // MLSTACK_VLLM_KEEP_RCCL must be unset: the auto-detection is
                // exactly what decides whether the overlay survives.
                .env_remove("MLSTACK_VLLM_KEEP_RCCL")
                .output()
                .expect("run launcher");
            let _ = std::fs::remove_dir_all(&dir);
            String::from_utf8_lossy(&output.stdout).contains("TP>1 requested")
        }

        #[test]
        fn tensor_parallel_detection_covers_every_argument_form() {
            // All four forms the reviewer verified as FAILING or working, plus a
            // multi-digit value (whole-integer compare, not a [2-9] digit match).
            for args in [
                vec!["model", "--tensor-parallel-size", "2"],
                vec!["model", "--tensor-parallel-size=2"],
                vec!["model", "--tp", "2"],
                vec!["model", "--tp=2"],
                vec!["model", "--tensor-parallel-size", "10"],
            ] {
                assert!(tp_kept(&args), "TP>1 not detected for {args:?}");
            }
            // No false positives: TP=1 and an absent flag both leave the stock
            // (broken) librccl in place, which is the documented default.
            for args in [
                vec!["model"],
                vec!["model", "--tensor-parallel-size", "1"],
                vec!["model", "--tensor-parallel-size=1"],
                vec!["model", "--tp", "1"],
                vec!["model", "--tp=1"],
            ] {
                assert!(!tp_kept(&args), "false TP>1 positive for {args:?}");
            }
        }

        #[test]
        fn spaced_python_bin_stays_one_shell_word() {
            // `/home/ML User/venv/bin/python` interpolated RAW became two words:
            // the shell ran `/home/ML` and the launcher died before vLLM loaded.
            let inst = VllmInstaller::new(VllmConfig {
                python_bin: "/home/ML User/venv/bin/python".to_string(),
                ..Default::default()
            });
            let script = inst.launcher_script_with_gpus("0,1");
            assert!(
                script.contains("exec '/home/ML User/venv/bin/python' -m vllm.entrypoints.cli.main serve \"$@\""),
                "interpreter must be emitted as ONE quoted shell word"
            );
            // Module args and the caller's argv stay separate words.
            assert!(!script.contains(
                "'/home/ML User/venv/bin/python' -m vllm.entrypoints.cli.main serve '\"$@\"'"
            ));
            // An ordinary path renders unquoted — default output unchanged.
            let plain = VllmInstaller::with_defaults().launcher_script_with_gpus("0,1");
            assert!(plain.contains("exec python3 -m vllm.entrypoints.cli.main serve \"$@\""));
        }
    }

    /// Run the integrity gate's embedded classifier exactly as the installer
    /// will, against a stub `pip` on PYTHONPATH.
    fn run_integrity_gate(stub_pip_main: &str) -> std::process::Output {
        let installer = VllmInstaller::with_defaults();
        let cmd = installer.build_integrity_check_command();
        let dir = std::env::temp_dir().join(format!("rusty-vllm-integrity-{}", std::process::id()));
        let stub = dir.join("fake-pip");
        std::fs::create_dir_all(stub.join("pip")).expect("stub dir");
        std::fs::write(stub.join("pip/__init__.py"), "").expect("stub init");
        std::fs::write(stub.join("pip/__main__.py"), stub_pip_main).expect("stub main");
        // The gate shells out to `<python> -m pip check`; the stub package on
        // PYTHONPATH shadows the real one so the failure mode is reproducible.
        let output = std::process::Command::new(&cmd.program)
            .args(&cmd.args)
            .env("PYTHONPATH", &stub)
            .output()
            .expect("run integrity gate");
        let _ = std::fs::remove_dir_all(&dir);
        output
    }

    #[test]
    fn integrity_gate_fails_when_pip_check_cannot_run() {
        // R33: a pip check that dies (diagnostic on stderr, EMPTY stdout) used to
        // classify zero lines, print "closure consistent", and exit 0 — turning
        // the failure into a pass.
        let output = run_integrity_gate(
            "import sys
print('ModuleNotFoundError: No module named pip', file=sys.stderr)
sys.exit(2)
",
        );
        assert!(
            !output.status.success(),
            "checker failure must fail the gate; got {:?}",
            output.status
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("[integrity] pip check could not run:"),
            "stderr was {stderr:?}"
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            !stdout.contains("closure consistent"),
            "a failed checker must never report consistency; stdout was {stdout:?}"
        );
    }
}
