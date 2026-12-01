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
    /// - verifies the managed RCCL shim when tensor parallelism may be needed,
    ///   or proves the current native RCCL backend for an explicit TP=2,
    /// - pins HIP visibility and clears CUDA_* deprecation sources,
    /// - sets the standing dual-GPU guards (HSA_ENABLE_SDMA=0,
    ///   KMP_DUPLICATE_LIB_OK=TRUE).
    pub fn launcher_script(&self) -> String {
        let dgpus = crate::gpu::detect_amd_gpus()
            .into_iter()
            .filter(|gpu| !gpu.is_integrated)
            .collect::<Vec<_>>();
        let mask = crate::gpu::runtime_device_mask(&dgpus).unwrap_or_default();
        self.launcher_script_with_gpus(&mask)
    }

    /// Pure variant taking explicit GPU devices — unit-testable without probing.
    pub fn launcher_script_with_gpus(&self, gpus: &str) -> String {
        let python = shell_quote(&self.config.python_bin);
        let native_probe = shell_quote(crate::installers::components::rccl::PROBE_SOURCE);
        format!(
            r#"#!/bin/sh
# rusty-stack vLLM launcher — sanitized environment for mp-spawn safety.
# See VllmInstaller::launcher_script docs; bypass with raw `vllm` at your own risk.
# Native-only probe mode is set explicitly below; never trust an inherited switch.
unset RUSTY_RCCL_NATIVE_LAUNCH_GATE RUSTY_RCCL_NATIVE_INSTALLER_PROBE
KEEP_RCCL=""
NATIVE_RCCL_GATE=0
TP_REQUESTED=""
TP_SEEN=""
TP_VALUE=""
CONFIG_SEEN=""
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
            --tensor-parallel-size|--tensor_parallel_size|--tp|-tp) TP_SEEN=1; _tp_expect=1 ;;
            --tensor-parallel-size=*|--tensor_parallel_size=*|--tp=*|-tp=*) TP_SEEN=1; TP_VALUE="${{arg#*=}}" ;;
            --config) CONFIG_SEEN=1 ;;
            --config=*) CONFIG_SEEN=1 ;;
            *) if [ "${{_tp_expect:-}}" = 1 ]; then TP_VALUE="$arg"; _tp_expect=0; fi ;;
        esac
    done
}}
tp_from_args "$@"
case "$TP_VALUE" in
    ''|*[!0-9]*) [ -z "$TP_SEEN" ] || KEEP_RCCL=1 ;;
    *) if [ "$TP_VALUE" -gt 1 ]; then TP_REQUESTED="$TP_VALUE"; fi ;;
esac
if [ -n "$CONFIG_SEEN" ]; then
    # TP can be specified inside a vLLM config file. Parsing YAML with shell
    # would be unsound, so retain the RCCL overlay whenever config obscures it.
    KEEP_RCCL=1
    echo "[vllm-serve] config supplied: conservatively keeping stack RCCL overlay"
fi
# The only supported RCCL activation source is the managed active overlay,
# verified against its manifest. Never trust shell-provided overlay paths or
# stale receipts. An explicit TP=1 always disables the overlay.
if [ "${{TP_VALUE:-}}" = 1 ]; then KEEP_RCCL=""; fi
if [ -n "$TP_REQUESTED" ]; then
    KEEP_RCCL=1
    echo "[vllm-serve] TP>1 requested: checking for a verified RCCL backend"
fi
if [ -n "$KEEP_RCCL" ]; then
    RCCL_ROOT="$HOME/.mlstack/components/rccl/active"
    RCCL_LIB="$RCCL_ROOT/lib/librccl.so.1.0"
    RCCL_PY="$RCCL_ROOT/python"
    if [ ! -e "$RCCL_ROOT" ] && [ ! -L "$RCCL_ROOT" ]; then
        if [ "$TP_VALUE" = 2 ] && [ -z "$CONFIG_SEEN" ]; then
            NATIVE_RCCL_GATE=1
            KEEP_RCCL=""
            unset MLSTACK_RCCL_OVERLAY_LIB MLSTACK_RCCL_OVERLAY_SHA MLSTACK_RCCL_OVERLAY_SHA256
            unset MLSTACK_RCCL_OVERLAY_DIR MLSTACK_RCCL_OVERLAY_PRELOAD MLSTACK_RCCL_OVERLAY_WRAPPER
            unset MLSTACK_RCCL_LOADER_PID
            echo "[vllm-serve] no managed RCCL overlay; requiring a bounded native two-rank probe"
        else
            echo "[vllm-serve] managed RCCL overlay is absent; native proof only covers explicit TP=2" >&2
            exit 125
        fi
    else
        RCCL_SHA="$(sed -n 's/^sha256=//p' "$RCCL_ROOT/manifest" 2>/dev/null | head -n 1)"
        RCCL_ACTUAL="$(sha256sum "$RCCL_LIB" 2>/dev/null | awk '{{print $1}}')"
        if [ -z "$RCCL_SHA" ] || [ "$RCCL_SHA" != "$RCCL_ACTUAL" ] || [ ! -f "$RCCL_PY/sitecustomize.py" ]; then
            echo "[vllm-serve] managed RCCL overlay is invalid; refusing TP>1 launch" >&2
            exit 125
        fi
    fi
else
    unset MLSTACK_RCCL_OVERLAY_LIB MLSTACK_RCCL_OVERLAY_SHA256 MLSTACK_RCCL_OVERLAY_DIR MLSTACK_RCCL_OVERLAY_PRELOAD MLSTACK_RCCL_OVERLAY_WRAPPER
fi

NEWPP=""
# Split only on ':'; disable pathname expansion so an operator path such as
# '/opt/plugins/*' stays a literal PYTHONPATH segment. The explicit loop also
# preserves empty segments (which mean cwd to Python).
set -f
_pp_rest=${{PYTHONPATH-}}
_pp_more=1
while [ "$_pp_more" = 1 ]; do
    case "$_pp_rest" in
        *:*) d=${{_pp_rest%%:*}}; _pp_rest=${{_pp_rest#*:}} ;;
        *) d=$_pp_rest; _pp_more=0 ;;
    esac
    case "$d" in
        "$HOME/onnxruntime_build/onnxruntime/build/Linux/Release") continue ;;
        "$HOME/.mlstack/components/rccl/active/python") continue ;;
        *) ;;
    esac
    if [ -z "${{_pp_first+x}}" ]; then NEWPP="$d"; _pp_first=1; else NEWPP="$NEWPP:$d"; fi
done
set +f

if [ -n "$KEEP_RCCL" ]; then
    NEWPP="$RCCL_PY${{NEWPP:+:$NEWPP}}"
    export MLSTACK_RCCL_OVERLAY_LIB="$RCCL_LIB"
    export MLSTACK_RCCL_OVERLAY_SHA256="$RCCL_SHA"
    export RCCL_P2P_DISABLE=1 NCCL_P2P_DISABLE=1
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
rocr_to_hip() {{
    _sel=$1
    _mode=$2
    if [ "$_mode" = legacy-explicit ]; then
        case "$_sel" in
            "") return 0 ;;
            GPU-*) printf '%s' "$_sel"; return 0 ;;
            *GPU-*) return 1 ;;
        esac
    fi
    _tail=$_sel
    _positions=""
    _kind=""
    _i=0
    while :; do
        _piece=${{_tail%%,*}}
        if [ "$_mode" = native ]; then
            case "$_piece" in
                GPU-*)
                    _uuid=${{_piece#GPU-}}
                    case "$_uuid" in ""|*[!0-9a-f]*) return 1 ;; esac
                    _token_kind=uuid ;;
                *)
                    case "$_piece" in ""|*[!0-9]*|0[0-9]*) return 1 ;; esac
                    _token_kind=ordinal ;;
            esac
            [ -z "$_kind" ] || [ "$_kind" = "$_token_kind" ] || return 1
            _kind=$_token_kind
        fi
        [ -z "$_positions" ] && _positions=$_i || _positions="$_positions,$_i"
        _i=$((_i + 1))
        case "$_tail" in *,*) _tail=${{_tail#*,}} ;; *) break ;; esac
    done
    if [ "$_kind" = uuid ]; then printf '%s' "$_sel"; else printf '%s' "$_positions"; fi
}}
_mask_present=0
_mask_nonempty=0
_native_mask_kind=default
if [ "${{CUDA_VISIBLE_DEVICES+x}}" = x ]; then
    if [ "${{ROCR_VISIBLE_DEVICES+x}}" = x ] && [ -n "${{HIP_VISIBLE_DEVICES-}}" ] \
        && [ -n "$CUDA_VISIBLE_DEVICES" ] && [ "$CUDA_VISIBLE_DEVICES" = "$HIP_VISIBLE_DEVICES" ]; then
        _native_mask_kind=rocr
    else
        _native_mask_kind=unsupported
    fi
elif [ "${{ROCR_VISIBLE_DEVICES+x}}" = x ]; then
    _native_mask_kind=rocr
elif [ "${{HIP_VISIBLE_DEVICES+x}}" = x ]; then
    _native_mask_kind=unsupported
fi
for _name in HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; do
    eval "_is_set=\${{$_name+x}}; _value=\${{$_name-}}"
    if [ "$_is_set" = x ]; then
        _mask_present=1
        [ -n "$_value" ] && _mask_nonempty=1
    fi
done
if [ "$_mask_present" = 1 ] && [ "$_mask_nonempty" = 0 ]; then
    echo "[vllm-serve] all explicit GPU visibility masks are empty; refusing unfiltered GPU selection" >&2
    exit 125
elif [ "${{HIP_VISIBLE_DEVICES+x}}" = x ] && [ -n "$HIP_VISIBLE_DEVICES" ]; then
    echo "[vllm-serve] honoring operator mask HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"
    # The CUDA variable is an alias, not an additional HIP filter.
    unset CUDA_VISIBLE_DEVICES
elif [ "${{CUDA_VISIBLE_DEVICES+x}}" = x ] && [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    # CLR gives a nonempty HIP mask precedence over CUDA_VISIBLE_DEVICES. Keep
    # HIP unset when CUDA is the operator's active mask, including when ROCR is
    # also set: synthesizing HIP from ROCR would override and widen CUDA.
    # Preserve ROCR too so its physical-device restriction remains in force.
    unset HIP_VISIBLE_DEVICES
elif [ "${{ROCR_VISIBLE_DEVICES+x}}" = x ]; then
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
    _derive_mode=legacy-explicit
    [ "$NATIVE_RCCL_GATE" = 1 ] && _derive_mode=native
    if _hip_mask=$(rocr_to_hip "$ROCR_VISIBLE_DEVICES" "$_derive_mode"); then
        export HIP_VISIBLE_DEVICES="$_hip_mask"
    else
        unset HIP_VISIBLE_DEVICES
    fi
    echo "[vllm-serve] deriving HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES from ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES"
elif [ "${{CUDA_VISIBLE_DEVICES+x}}" = x ]; then
    # Preserve CUDA-only mask state. Do not widen it to the install-time ROCm
    # defaults and do not invent a physical ROCr mask from CUDA ordinals.
    unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
else
    if [ -z "{gpus}" ]; then
        echo "[vllm-serve] no verified discrete GPU mask; refusing guessed GPU ordinal" >&2
        exit 125
    fi
    export ROCR_VISIBLE_DEVICES="{gpus}"
    _derive_mode=legacy-default
    [ "$NATIVE_RCCL_GATE" = 1 ] && _derive_mode=native
    if _hip_mask=$(rocr_to_hip "$ROCR_VISIBLE_DEVICES" "$_derive_mode"); then
        export HIP_VISIBLE_DEVICES="$_hip_mask"
    else
        unset HIP_VISIBLE_DEVICES
    fi
fi
unset PYTORCH_ROCM_DEVICE
export HSA_ENABLE_SDMA=0
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONPATH="$NEWPP"

if [ "$NATIVE_RCCL_GATE" = 1 ]; then
    if [ "$TP_VALUE" != 2 ] || [ -n "$CONFIG_SEEN" ] || [ "$_native_mask_kind" = unsupported ]; then
        echo "[vllm-serve] native RCCL proof requires explicit TP=2 and an unambiguous physical ROCr mask" >&2
        exit 125
    fi
    case "${{LD_LIBRARY_PATH-}}" in *"$HOME/.mlstack/components/rccl/"*)
        echo "[vllm-serve] inherited LD_LIBRARY_PATH contains a managed RCCL path; refusing native proof" >&2
        exit 125 ;;
    esac
    case "${{LD_PRELOAD-}}" in *"$HOME/.mlstack/components/rccl/"*)
        echo "[vllm-serve] inherited LD_PRELOAD contains a managed RCCL path; refusing native proof" >&2
        exit 125 ;;
    esac
    _native_tokens=${{ROCR_VISIBLE_DEVICES-}}
    case "$_native_tokens" in *,*) _native_second=${{_native_tokens#*,}} ;; *)
        echo "[vllm-serve] native RCCL proof requires exactly two ROCr-visible devices" >&2
        exit 125 ;;
    esac
    case "$_native_second" in *,*|"") echo "[vllm-serve] native RCCL proof requires exactly two ROCr-visible devices" >&2; exit 125 ;; esac
    case "$_native_tokens" in ,*|*,) echo "[vllm-serve] native RCCL proof received an empty ROCr token" >&2; exit 125 ;; esac
    _native_first_token=${{_native_tokens%%,*}}
    if ! _native_expected_hip=$(rocr_to_hip "$_native_tokens" native) \
        || [ "${{HIP_VISIBLE_DEVICES-}}" != "$_native_expected_hip" ]; then
        echo "[vllm-serve] HIP mask does not exactly match two homogeneous ROCr tokens" >&2
        exit 125
    fi
    if [ -n "${{GPU_DEVICE_ORDINAL-}}" ]; then
        echo "[vllm-serve] inherited GPU_DEVICE_ORDINAL makes the native proof scope ambiguous" >&2
        exit 125
    fi
    unset GPU_DEVICE_ORDINAL
    # Use the same isolated venv imports for proof and serving. Also remove
    # Python overrides before spawning any workers that use plain Python.
    unset PYTHONPATH PYTHONHOME
    export PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1
    _native_override_set=${{VLLM_NCCL_SO_PATH+x}}
    _native_override=${{VLLM_NCCL_SO_PATH-}}
    unset VLLM_NCCL_SO_PATH
    if ! _native_output=$({python} -I -B -c {native_probe} --launch-gate 2>&1); then
        echo "[vllm-serve] bounded native two-rank RCCL probe failed; refusing TP=2 launch" >&2
        printf '%s\n' "$_native_output" >&2
        exit 125
    fi
    for _rank in 0 1; do
        if [ "$_rank" = 0 ]; then _native_token=$_native_first_token; else _native_token=$_native_second; fi
        if ! printf '%s\n' "$_native_output" | grep -F "RCCL_NATIVE_OK rank=$_rank token=$_native_token " >/dev/null; then
            echo "[vllm-serve] native RCCL probe omitted a required rank/token proof" >&2
            exit 125
        fi
    done
    _native_lib_count=$(printf '%s\n' "$_native_output" | grep -c '^RCCL_NATIVE_LIB=')
    _native_library=$(printf '%s\n' "$_native_output" | sed -n 's/^RCCL_NATIVE_LIB=//p')
    if [ "$_native_lib_count" != 1 ] || [ ! -f "$_native_library" ]; then
        echo "[vllm-serve] native RCCL proof did not report one usable library path" >&2
        exit 125
    fi
    case "$_native_library" in
        /*) ;;
        *) echo "[vllm-serve] native RCCL proof did not report an absolute library path" >&2; exit 125 ;;
    esac
    if [ "$_native_override_set" = x ] && [ "$_native_override" != "$_native_library" ]; then
        echo "[vllm-serve] VLLM_NCCL_SO_PATH conflicts with the proven native RCCL library: $_native_library" >&2
        exit 125
    fi
    # vLLM uses its own PyNccl loader; bind that loader to the exact RCCL
    # library both ranks proved instead of letting vLLM choose a different one.
    export VLLM_NCCL_SO_PATH="$_native_library"
    printf '%s\n' "$_native_output"
    echo "[vllm-serve] native RCCL passed two-rank TP=2 proof for current ROCr mask"
    exec {python} -I -m vllm.entrypoints.cli.main serve "$@"
fi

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
    /// Active dependency-graph integrity gate.
    ///
    /// The shared managed environment legitimately carries cross-component
    /// conflicts from OTHER stacks (mcp-agent-mail, gradio-custom,
    /// pymupdf...). Raw `pip check` exits 1 on all of them and false-fails
    /// this install. This gate classifies: conflicts touching vLLM's own
    /// active importlib-metadata dependency graph are FATAL; everything else is
    /// logged as `[integrity][env-noise]` stderr warnings and ignored.
    pub fn build_integrity_check_command(&self) -> ShellCommand {
        let script = r#"import re, subprocess, sys
from importlib.metadata import distribution, PackageNotFoundError
try:
    from packaging.requirements import Requirement
    from packaging.markers import default_environment
    from packaging.version import Version
except Exception as exc:
    print("[integrity] packaging metadata parser unavailable: " + str(exc), file=sys.stderr)
    sys.exit(1)

def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()

def closure(root):
    # Walk the complete active runtime dependency graph. A depth cap silently
    # misses deep vLLM transitives, while regex parsing misreads extras and
    # environment markers. Missing distributions or malformed metadata make
    # the scope unknowable, so fail closed rather than silently shrinking it.
    base_env = default_environment()
    seen, requested, todo = set(), {norm(root): {""}}, [(norm(root), "")]
    while todo:
        key, requested_extra = todo.pop()
        try:
            dist = distribution(key)
        except PackageNotFoundError as exc:
            raise RuntimeError("required distribution metadata missing for " + key) from exc
        except Exception as exc:
            raise RuntimeError("could not read distribution metadata for " + key + ": " + str(exc)) from exc
        seen.add(key)
        for raw in (dist.requires or []):
            try:
                req = Requirement(raw)
                contexts = {""} | requested.get(key, set())
                active = False
                for extra in contexts:
                    env = dict(base_env, extra=extra)
                    if req.marker is None or req.marker.evaluate(env):
                        active = True
                        break
                if not active:
                    continue
                dep = norm(req.name)
                if req.url is not None:
                    # PEP 508 direct references identify an artifact, not a
                    # version range. Do not claim integrity unless provenance
                    # can be established; this gate deliberately fails closed.
                    raise RuntimeError("cannot validate active direct-reference requirement " + repr(raw) + " from " + key)
                try:
                    dep_dist = distribution(dep)
                except PackageNotFoundError as exc:
                    raise RuntimeError("required distribution metadata missing for " + dep + " (required by " + key + ")") from exc
                except Exception as exc:
                    raise RuntimeError("could not read distribution metadata for " + dep + " (required by " + key + "): " + str(exc)) from exc
                try:
                    installed_version = Version(dep_dist.version)
                    if req.specifier and not req.specifier.contains(installed_version):
                        raise RuntimeError(key + " requires " + str(req) + ", but installed " + dep + " is " + str(installed_version))
                except RuntimeError:
                    raise
                except Exception as exc:
                    raise RuntimeError("invalid version metadata for " + dep + " required by " + key + ": " + repr(dep_dist.version) + ": " + str(exc)) from exc
            except Exception as exc:
                if isinstance(exc, RuntimeError):
                    raise
                raise RuntimeError("malformed requirement metadata in " + key + ": " + repr(raw) + ": " + str(exc)) from exc
            seen.add(dep)
            extras = set(req.extras) or {""}
            known = requested.setdefault(dep, set())
            added = extras - known
            if added:
                known.update(added)
                for extra in added:
                    todo.append((dep, extra))
    return seen

try:
    mine = closure("vllm")
except Exception as exc:
    print("[integrity] could not establish complete vLLM dependency closure: " + str(exc), file=sys.stderr)
    sys.exit(1)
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
    if line.strip().lower() == "no broken requirements found.":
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
                .find("rocr_to_hip() {")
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
                 unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES\n\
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
            assert_eq!(
                run_visibility_block(&script, None, Some("1,2")),
                "0,1/1,2",
                "ROCr multi-device masks must retain every selected device"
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

            // No operator mask: the verified physical ROCr selection anchors
            // HIP's derived post-filter positions.
            assert_eq!(
                run_visibility_block(&script, None, None),
                "0,1/0,1",
                "with no operator mask the canonical ROCr mask and derived HIP positions apply"
            );
            let apu_first =
                VllmInstaller::new(VllmConfig::default()).launcher_script_with_gpus("1,2");
            assert_eq!(
                run_visibility_block(&apu_first, None, None),
                "0,1/1,2",
                "noncompacted ROCr ordinals must not be rewritten as compact GPU positions"
            );
        }

        #[test]
        fn generated_launcher_preserves_multi_masks_cuda_empty_argv_and_literal_paths() {
            let dir =
                std::env::temp_dir().join(format!("vllm-launcher-e2e-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let fake_python = dir.join("fake-python");
            std::fs::write(&fake_python, r##"#!/bin/sh
printf 'HIP=%s|ROCR=%s|CUDA=%s|PYTHONPATH=%s|RCCL_LIB=%s|RCCL_SHA=%s|ARGC=%s\n' "${HIP_VISIBLE_DEVICES-__UNSET__}" "${ROCR_VISIBLE_DEVICES-__UNSET__}" "${CUDA_VISIBLE_DEVICES-__UNSET__}" "${PYTHONPATH-}" "${MLSTACK_RCCL_OVERLAY_LIB-__UNSET__}" "${MLSTACK_RCCL_OVERLAY_SHA256-__UNSET__}" "$#" > "$REC"
printf '<%s>\n' "$@" >> "$REC"
"##).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&fake_python, std::fs::Permissions::from_mode(0o755))
                    .unwrap();
            }
            let script = VllmInstaller::new(VllmConfig {
                python_bin: fake_python.to_string_lossy().into_owned(),
                ..Default::default()
            })
            .launcher_script_with_gpus("0,1,2");
            let launcher = dir.join("launch.sh");
            std::fs::write(&launcher, script).unwrap();
            let record = dir.join("record");
            let home = dir.join("home");
            let active = home.join(".mlstack/components/rccl/active");
            std::fs::create_dir_all(active.join("lib")).unwrap();
            std::fs::create_dir_all(active.join("python")).unwrap();
            std::fs::write(
                active.join("python/sitecustomize.py"),
                "# trusted fixture\n",
            )
            .unwrap();
            let library = active.join("lib/librccl.so.1.0");
            std::fs::write(&library, b"fake rccl overlay").unwrap();
            let digest = std::process::Command::new("sha256sum")
                .arg(&library)
                .output()
                .unwrap();
            let sha = String::from_utf8_lossy(&digest.stdout)
                .split_whitespace()
                .next()
                .unwrap()
                .to_string();
            std::fs::write(active.join("manifest"), format!("sha256={sha}\n")).unwrap();
            let run_with_tp = |rocr: Option<&str>, hip: Option<&str>, cuda: Option<&str>, tp: &str| {
                let mut cmd = std::process::Command::new("sh");
                cmd.arg(&launcher)
                    .args([tp, "2", "model", "--x", "a b"])
                    .env_clear()
                    .env("HOME", &home)
                    .env("REC", &record)
                    .env("PYTHONPATH", "/opt/plugins/*::/keep");
                if let Some(v) = rocr {
                    cmd.env("ROCR_VISIBLE_DEVICES", v);
                }
                if let Some(v) = hip {
                    cmd.env("HIP_VISIBLE_DEVICES", v);
                }
                if let Some(v) = cuda {
                    cmd.env("CUDA_VISIBLE_DEVICES", v);
                }
                let out = cmd.output().expect("run generated wrapper");
                if out.status.success() {
                    std::fs::read_to_string(&record).unwrap()
                } else {
                    format!(
                        "__EXIT_{}__:{}",
                        out.status.code().unwrap_or(-1),
                        String::from_utf8_lossy(&out.stderr)
                    )
                }
            };
            let run = |rocr, hip, cuda| run_with_tp(rocr, hip, cuda, "--tensor-parallel-size");
            let alias = run_with_tp(Some("1,2"), Some("1"), Some("0"), "--tensor_parallel_size");
            assert!(alias.contains("HIP=1|ROCR=1,2|CUDA=__UNSET__"));
            assert!(alias.contains("<--tensor_parallel_size>\n<2>"));
            assert!(alias.contains("RCCL_LIB=") && !alias.contains("RCCL_LIB=__UNSET__"),
                "underscore tensor-parallel alias must retain managed RCCL");
            let multi = run(Some("1,2"), None, None);
            assert!(multi.contains("HIP=0,1|ROCR=1,2|CUDA=__UNSET__"), "{multi}");
            assert!(
                multi.contains(&format!(
                    "PYTHONPATH={}:{}",
                    active.join("python").display(),
                    "/opt/plugins/*::/keep"
                )),
                "trusted overlay plus literal operator PYTHONPATH should be preserved: {multi}"
            );
            assert!(
                multi.contains("<--tensor-parallel-size>\n<2>\n<model>\n<--x>\n<a b>"),
                "argv was not preserved byte-for-byte: {multi}"
            );
            let clean = run(None, None, None);
            assert!(
                clean.contains("HIP=0,1,2|ROCR=0,1,2"),
                "clean shell must receive the verified fallback selection: {clean}"
            );
            let uuid_fixture = run(Some("GPU-a,GPU-b"), None, None);
            assert!(uuid_fixture.contains("HIP=GPU-a,GPU-b|ROCR=GPU-a,GPU-b"),
                "UUID-mask fixture did not preserve both GPU identities");
            let narrow = run(Some("1,2"), Some("1"), None);
            assert!(narrow.contains("HIP=1|ROCR=1,2"), "{narrow}");
            let empty = run(None, Some(""), None);
            assert!(
                empty.starts_with("__EXIT_125__:")
                    && empty.contains("all explicit GPU visibility masks are empty"),
                "an effectively empty explicit HIP selection must refuse: {empty}"
            );
            let cuda = run(None, None, Some("2"));
            assert!(
                cuda.contains("HIP=__UNSET__|ROCR=__UNSET__|CUDA=2"),
                "CUDA-only selection must not widen: {cuda}"
            );
            let cuda_with_rocr = run(Some("0,1"), None, Some("1"));
            assert!(
                cuda_with_rocr.contains("HIP=__UNSET__|ROCR=0,1|CUDA=1"),
                "do not synthesize HIP over an explicit CUDA mask: {cuda_with_rocr}"
            );
            let truly_empty = run(Some(""), None, Some(""));
            assert!(
                truly_empty.starts_with("__EXIT_125__:") && truly_empty.contains("all explicit GPU visibility masks are empty"),
                "an effectively empty explicit selection must refuse before invoking Python: {truly_empty}"
            );

            let mut tp1 = std::process::Command::new("sh");
            tp1.arg(&launcher)
                .args(["--tensor-parallel-size", "1", "model"])
                .env_clear()
                .env("HOME", &home)
                .env("REC", &record)
                .env(
                    "PYTHONPATH",
                    format!("{}:/keep", active.join("python").display()),
                )
                .env("MLSTACK_RCCL_OVERLAY_LIB", "/hostile/inherited/librccl.so")
                .env("MLSTACK_RCCL_OVERLAY_SHA256", "wrong");
            let out = tp1.output().unwrap();
            assert!(
                out.status.success(),
                "TP=1 must launch without any overlay dependency: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let rec = std::fs::read_to_string(&record).unwrap();
            assert!(
                rec.contains("PYTHONPATH=/keep"),
                "TP=1 must detach the active shim from PYTHONPATH: {rec}"
            );
            assert!(
                rec.contains("RCCL_LIB=__UNSET__|RCCL_SHA=__UNSET__"),
                "TP=1 must not inherit RCCL activation variables: {rec}"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[cfg(unix)]
        #[test]
        fn native_tp2_launch_requires_fresh_exact_probe_and_safe_mask() {
            use std::os::unix::fs::PermissionsExt;
            let dir = std::env::temp_dir().join(format!("vllm-native-rccl-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let fake_python = dir.join("fake-python");
            let home = dir.join("home");
            let cache = home.join(".mlstack/cache");
            std::fs::create_dir_all(&cache).unwrap();
            std::fs::create_dir_all(&dir).unwrap();
            // A forged cache entry must be irrelevant: the launcher embeds the
            // same source that the RCCL installer uses, rather than executing
            // a mutable on-disk helper.
            std::fs::write(cache.join("rccl-two-rank-probe.py"), "print('forged')\n").unwrap();
            let record = dir.join("record");
            let library = dir.join("native library/librccl.so.1");
            std::fs::create_dir_all(library.parent().unwrap()).unwrap();
            std::fs::write(&library, b"shell fixture").unwrap();
            std::fs::write(&fake_python, r#"#!/bin/sh
[ "$1" = "-I" ] || exit 31
shift
[ "${RUSTY_RCCL_NATIVE_LAUNCH_GATE-__UNSET__}" = __UNSET__ ] || exit 49
[ "${PYTHONPATH-__UNSET__}:${PYTHONHOME-__UNSET__}" = __UNSET__:__UNSET__ ] || exit 46
[ "${PYTHONNOUSERSITE-}" = 1 ] || exit 50
if [ "$1" = "-B" ]; then
    [ "${ROCR_VISIBLE_DEVICES-}" = 0,1 ] || exit 32
    [ "${HIP_VISIBLE_DEVICES-}" = 0,1 ] || exit 36
    [ "${CUDA_VISIBLE_DEVICES-__UNSET__}" = __UNSET__ ] || exit 41
    [ "$2" = "-c" ] || exit 37
    [ "$4" = "--launch-gate" ] || exit 38
    case "$3" in *"RCCL_NATIVE_OK"*) ;; *) exit 39 ;; esac
    [ "${ROCM_PATH-}" = /opt/rocm ] || exit 40
    [ -z "${MLSTACK_RCCL_OVERLAY_LIB-}" ] || exit 33
    [ -z "${MLSTACK_RCCL_OVERLAY_SHA256-}" ] || exit 34
    [ -z "${MLSTACK_RCCL_OVERLAY_DIR-}" ] || exit 42
    [ -z "${MLSTACK_RCCL_OVERLAY_PRELOAD-}" ] || exit 43
    [ -z "${MLSTACK_RCCL_OVERLAY_WRAPPER-}" ] || exit 44
    [ -z "${MLSTACK_RCCL_LOADER_PID-}" ] || exit 45
    case "${RCCL_P2P_DISABLE-}" in 1) exit 47 ;; esac
    case "${NCCL_P2P_DISABLE-}" in 1) exit 48 ;; esac
    case "${LD_LIBRARY_PATH-}:${LD_PRELOAD-}" in *".mlstack/components/rccl/"*) exit 35 ;; esac
    [ "${VLLM_NCCL_SO_PATH+x}" != x ] || exit 51
    printf 'RCCL_NATIVE_OK rank=0 token=0 name=Fixture0 sum=3.0 lib=/opt/rocm/lib/librccl.so.1\n'
    printf 'RCCL_NATIVE_OK rank=1 token=1 name=Fixture1 sum=3.0 lib=/opt/rocm/lib/librccl.so.1\n'
    case "${FIXTURE_PROOF-}" in
        missing) ;;
        duplicate) printf 'RCCL_NATIVE_LIB=%s\nRCCL_NATIVE_LIB=%s\n' "$LIBRARY" "$LIBRARY" ;;
        relative) printf 'RCCL_NATIVE_LIB=launch.sh\n' ;;
        absent) printf 'RCCL_NATIVE_LIB=%s/absent\n' "$HOME" ;;
        *) printf 'RCCL_NATIVE_LIB=%s\n' "$LIBRARY" ;;
    esac
    exit 0
fi
[ "${VLLM_NCCL_SO_PATH-}" = "$LIBRARY" ] || exit 52
printf 'LAUNCHED ROCR=%s HIP=%s RCCL=%s|%s PYTHONPATH=%s P2P=%s|%s argc=%s\n' "${ROCR_VISIBLE_DEVICES-}" "${HIP_VISIBLE_DEVICES-}" "${MLSTACK_RCCL_OVERLAY_LIB-__UNSET__}" "${MLSTACK_RCCL_OVERLAY_SHA256-__UNSET__}" "${PYTHONPATH-}" "${RCCL_P2P_DISABLE-}" "${NCCL_P2P_DISABLE-}" "$#" > "$REC"
printf '<%s>\n' "$@" >> "$REC"
"#).unwrap();
            std::fs::set_permissions(&fake_python, std::fs::Permissions::from_mode(0o755)).unwrap();
            let script = VllmInstaller::new(VllmConfig {
                python_bin: fake_python.to_string_lossy().into_owned(),
                ..Default::default()
            }).launcher_script_with_gpus("0,1");
            let launcher = dir.join("launch.sh");
            std::fs::write(&launcher, script).unwrap();
            let run = |args: &[&str], vars: &[(&str, &str)]| {
                let mut command = std::process::Command::new("sh");
                command.arg(&launcher).args(args).current_dir(&dir).env_clear().env("HOME", &home)
                    .env("LIBRARY", &library)
                    .env("REC", &record).env("PATH", std::env::var_os("PATH").unwrap());
                for (key, value) in vars { command.env(key, value); }
                command.output().unwrap()
            };
            let output = run(&["--tensor-parallel-size", "2", "model"], &[
                ("ROCM_PATH", "/opt/rocm"),
                ("ROCR_VISIBLE_DEVICES", "0,1"),
                ("HIP_VISIBLE_DEVICES", "0,1"),
                ("CUDA_VISIBLE_DEVICES", "0,1"),
                ("PYTHONPATH", "/keep"),
                ("PYTHONHOME", "/stale/python"),
                ("MLSTACK_RCCL_OVERLAY_LIB", "/stale/overlay/librccl.so"),
                ("MLSTACK_RCCL_OVERLAY_SHA", "stale"),
                ("MLSTACK_RCCL_OVERLAY_SHA256", "stale"),
                ("MLSTACK_RCCL_OVERLAY_DIR", "/stale/overlay"),
                ("MLSTACK_RCCL_OVERLAY_PRELOAD", "/stale/preload"),
                ("MLSTACK_RCCL_OVERLAY_WRAPPER", "/stale/wrapper"),
                ("MLSTACK_RCCL_LOADER_PID", "123"),
                ("RUSTY_RCCL_NATIVE_LAUNCH_GATE", "1"),
                ("RCCL_P2P_DISABLE", "operator-rccl"),
                ("NCCL_P2P_DISABLE", "operator-nccl"),
            ]);
            assert!(output.status.success(), "native two-rank proof rejected: {}",
                String::from_utf8_lossy(&output.stderr));
            let receipt = std::fs::read_to_string(&record).unwrap();
            assert!(receipt.contains("LAUNCHED ROCR=0,1 HIP=0,1 RCCL=__UNSET__|__UNSET__"));
            assert!(receipt.contains("PYTHONPATH= P2P=operator-rccl|operator-nccl"),
                "native mode must not add overlay Python or P2P settings: {receipt}");
            assert!(receipt.contains("<--tensor-parallel-size>\n<2>\n<model>"));

            let no_overlay_defaults = run(&["--tp=2", "model"], &[
                ("ROCM_PATH", "/opt/rocm"),
                ("ROCR_VISIBLE_DEVICES", "0,1"),
                ("HIP_VISIBLE_DEVICES", "0,1"),
                ("CUDA_VISIBLE_DEVICES", "0,1"),
            ]);
            assert!(no_overlay_defaults.status.success(), "normal equal mask aliases should pass");
            let clean_receipt = std::fs::read_to_string(&record).unwrap();
            assert!(clean_receipt.contains("PYTHONPATH= P2P=|"),
                "native mode must not inject overlay Python or P2P defaults: {clean_receipt}");

            // Explicitly narrowed HIP/CUDA visibility or TP>2 cannot be
            // blessed by a two-rank physical-device proof.
            let cuda = run(&["--tp", "2", "model"], &[("CUDA_VISIBLE_DEVICES", "0")]);
            assert_eq!(cuda.status.code(), Some(125));
            assert!(String::from_utf8_lossy(&cuda.stderr).contains("unambiguous physical ROCr mask"));
            let mismatched_aliases = run(&["--tp", "2", "model"], &[
                ("ROCR_VISIBLE_DEVICES", "0,1"),
                ("HIP_VISIBLE_DEVICES", "0,1"),
                ("CUDA_VISIBLE_DEVICES", "0"),
                ("ROCM_PATH", "/opt/rocm"),
            ]);
            assert_eq!(mismatched_aliases.status.code(), Some(125));
            let too_many = run(&["--tp", "3", "model"], &[]);
            assert_eq!(too_many.status.code(), Some(125));
            let configured = run(&["--tp", "2", "--config", "fixture.yaml"], &[]);
            assert_eq!(configured.status.code(), Some(125));
            let managed_ld = format!("/opt/rocm/lib:{}", home.join(".mlstack/components/rccl/active/lib").display());
            let overlay_env = run(&["--tp", "2", "model"], &[
                ("LD_LIBRARY_PATH", managed_ld.as_str()),
                ("ROCM_PATH", "/opt/rocm"),
            ]);
            assert_eq!(overlay_env.status.code(), Some(125));
            for mode in ["missing", "duplicate", "relative", "absent"] {
                let bad_proof = run(
                    &["--tp=2", "model"],
                    &[("ROCM_PATH", "/opt/rocm"), ("FIXTURE_PROOF", mode)],
                );
                assert_eq!(bad_proof.status.code(), Some(125), "accepted {mode} proof");
            }
            assert_eq!(std::fs::read_to_string(&record).unwrap(), clean_receipt,
                "a refusal path must stop before executing the serving module");
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[cfg(target_os = "linux")]
        #[test]
        fn native_tp2_real_python_import_mapping_and_timeout() {
            let dir = tempfile::tempdir().unwrap();
            let python = dir.path().join("managed venv/bin/python");
            let make_launcher = |name: &str, gpus: &str| {
                let path = dir.path().join(name);
                let script = VllmInstaller::new(VllmConfig {
                    python_bin: python.to_string_lossy().into_owned(),
                    ..Default::default()
                })
                .launcher_script_with_gpus(gpus);
                std::fs::write(&path, script).unwrap();
                path
            };
            let ordinals = make_launcher("ordinal launcher", "0,1");
            let uuids = make_launcher("UUID launcher", "GPU-ab12,GPU-cd34");
            let probe = dir.path().join("installer probe.py");
            std::fs::write(&probe, crate::installers::components::rccl::PROBE_SOURCE).unwrap();
            let output = std::process::Command::new("python3")
                .args(["-I", "-B", "-c"])
                .arg(include_str!("../../../tests/fixtures/vllm_native_rccl_fixture.py"))
                .arg(dir.path())
                .arg(&ordinals)
                .arg(&uuids)
                .arg(&probe)
                .output()
                .expect("Linux integration fixture needs Python 3");
            assert!(
                output.status.success(),
                "native RCCL fixture failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }

        #[test]
        fn launcher_sanitizes_spawn_environment() {
            let inst = VllmInstaller::new(VllmConfig {
                python_bin: "/managed/python".to_string(),
                ..Default::default()
            });
            let script = inst.launcher_script_with_gpus("0,1");
            assert!(script.contains("unset PYTORCH_ROCM_DEVICE"));
            assert!(script.contains("CUDA_VISIBLE_DEVICES+x"));
            assert!(script.contains("HIP_VISIBLE_DEVICES="));
            assert!(script.contains("HSA_ENABLE_SDMA=0"));
            assert!(script.contains("KMP_DUPLICATE_LIB_OK=TRUE"));
            assert!(script.contains("onnxruntime_build"));
            assert!(script.contains("rccl/active/python"));
            assert!(script.contains("MLSTACK_RCCL_OVERLAY_SHA256"));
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
                vec!["model", "-tp", "2"],
                vec!["model", "-tp=2"],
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
    fn run_integrity_gate(
        stub_pip_main: &str,
        extra_metadata: &[(&str, &str, &str, &str)],
    ) -> std::process::Output {
        let installer = VllmInstaller::with_defaults();
        let cmd = installer.build_integrity_check_command();
        let dir = tempfile::tempdir().expect("isolated integrity fixture");
        let stub = dir.path().join("fake-pip");
        std::fs::create_dir_all(stub.join("pip")).expect("stub dir");
        for (dist, name, version, requirements) in [
            (
                "vllm-0.0.dist-info",
                "vllm",
                "0.0",
                "Requires-Dist: layer-one[serve]; python_version >= '3'\nRequires-Dist: windows-leaf; sys_platform == 'win32'\n",
            ),
            (
                "layer_one-1.0.dist-info",
                "layer-one",
                "1.0",
                "Requires-Dist: layer-two; extra == 'serve'\nRequires-Dist: inactive-leaf; extra == 'unused'\n",
            ),
            (
                "layer_two-1.0.dist-info",
                "layer-two",
                "1.0",
                "Requires-Dist: deep-leaf\n",
            ),
            ("deep_leaf-1.0.dist-info", "deep-leaf", "1.0", ""),
            ("windows_leaf-1.0.dist-info", "windows-leaf", "1.0", ""),
            ("inactive_leaf-1.0.dist-info", "inactive-leaf", "1.0", ""),
        ]
        .into_iter()
        .chain(extra_metadata.iter().copied())
        {
            std::fs::create_dir_all(stub.join(dist)).expect("stub distribution metadata");
            let mut requirements = requirements.to_string();
            if !extra_metadata.is_empty() && name == "vllm" {
                requirements.push_str("Requires-Dist: fictional-a[serve]\n");
            }
            std::fs::write(
                stub.join(dist).join("METADATA"),
                format!("Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{requirements}\n"),
            )
            .expect("write stub metadata");
        }
        std::fs::write(stub.join("pip/__init__.py"), "").expect("stub init");
        std::fs::write(stub.join("pip/__main__.py"), stub_pip_main).expect("stub main");
        // The gate shells out to `<python> -m pip check`; the stub package on
        // PYTHONPATH shadows the real one so the failure mode is reproducible.
        let output = std::process::Command::new(&cmd.program)
            .args(&cmd.args)
            .env("PYTHONPATH", &stub)
            .output()
            .expect("run integrity gate");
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
            &[],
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

    #[test]
    fn integrity_gate_follows_deep_marker_aware_closure_and_ignores_inactive_marker() {
        let output = run_integrity_gate(
            "import sys\nprint('deep-leaf 1.0 has requirement missing-pkg<1, but you have missing-pkg 1.0')\nprint('inactive-leaf 1.0 has requirement missing-pkg<1, but you have missing-pkg 1.0')\nprint('windows-leaf 1.0 has requirement missing-pkg<1, but you have missing-pkg 1.0')\nsys.exit(1)\n",
            &[],
        );
        assert!(
            !output.status.success(),
            "deep transitive holder must be fatal"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("deep-leaf 1.0"),
            "deep closure holder should be fatal: {stderr}"
        );
        assert!(
            stderr.contains("[integrity][env-noise] windows-leaf"),
            "inactive platform marker must stay outside active closure: {stderr}"
        );
        assert!(
            stderr.contains("[integrity][env-noise] inactive-leaf"),
            "inactive extra marker must stay outside active closure: {stderr}"
        );
    }

    #[test]
    fn integrity_gate_checks_base_markers_when_an_extra_is_requested() {
        let output = run_integrity_gate(
            "print('No broken requirements found.')\n",
            &[
                ("fictional_a-1.0.dist-info", "fictional-a", "1.0",
                    "Requires-Dist: missing-base-canary; extra == ''\nRequires-Dist: fictional-b; extra == 'serve'\n"),
                ("fictional_b-1.0.dist-info", "fictional-b", "1.0", ""),
            ],
        );
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("missing-base-canary"));
    }

    #[test]
    fn integrity_gate_checks_active_extra_requirement_versions() {
        let no_broken = "print('No broken requirements found.')\n";

        let conflict = run_integrity_gate(
            no_broken,
            &[
                (
                    "fictional_a-1.0.dist-info",
                    "fictional-a",
                    "1.0",
                    "Requires-Dist: fictional-b>=2; extra == 'serve'\n",
                ),
                ("fictional_b-1.0.dist-info", "fictional-b", "1.0", ""),
            ],
        );
        assert!(
            !conflict.status.success(),
            "active extra's version conflict must fail integrity check"
        );
        let stderr = String::from_utf8_lossy(&conflict.stderr);
        assert!(
            stderr.contains("fictional-a requires fictional-b>=2"),
            "unexpected diagnostic: {stderr}"
        );
        assert!(
            !stderr.contains("No broken requirements found"),
            "pip success banner is not an environment conflict: {stderr}"
        );

        let valid = run_integrity_gate(
            no_broken,
            &[
                (
                    "fictional_a-1.0.dist-info",
                    "fictional-a",
                    "1.0",
                    "Requires-Dist: fictional-b>=1; extra == 'serve'\n",
                ),
                ("fictional_b-2.0.dist-info", "fictional-b", "2.0", ""),
            ],
        );
        assert!(
            valid.status.success(),
            "valid active extra should pass: {}",
            String::from_utf8_lossy(&valid.stderr)
        );
        assert!(String::from_utf8_lossy(&valid.stdout).contains("closure consistent"));
    }
}
