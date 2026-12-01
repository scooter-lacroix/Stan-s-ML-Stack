//! FreeToken installer — MoE-offload LLM serving engine (FlashML-org) with the
//! ROCm/HIP feature branch from the scooter-lacroix fork.
//!
//! FreeToken is installed into a DEDICATED venv (`~/.mlstack/venvs/freetoken`),
//! unlike most components that share `~/.mlstack/global`: its pins
//! (transformers>=5.5,<6, numpy<2.5, huggingface_hub>=1.5) are ahead of the
//! co-installed vllm/megatron/textgen set, and a serving engine should not
//! perturb the training stack. The venv interpreter is created from the SAME
//! managed base python, and torch comes from the SAME ROCm wheel index the
//! core pytorch installer uses — only the site-packages differ.
//!
//! # Validation Assertions
//!
//! - **VAL-INSTALL-050**: FreeToken installs into a dedicated venv under `~/.mlstack/venvs`
//! - **VAL-INSTALL-051**: FreeToken clones the ROCm fork pinned to `feature/rocm`
//! - **VAL-INSTALL-052**: FreeToken installs itself `--no-deps` with a curated dependency list (no CUDA wheels)
//! - **VAL-INSTALL-053**: FreeToken declares dependency on PyTorch and ROCm
//! - **VAL-INSTALL-054**: install-time HIP smoke test proves import + backend resolution + pinned memory + LRU kernel

use crate::installers::common::RocmEnv;
use std::path::{Path, PathBuf};
use std::process::Command;

// ===========================================================================
// Types
// ===========================================================================

/// The FreeToken fork the installer builds from.
pub const DEFAULT_REPO_URL: &str = "https://github.com/scooter-lacroix/FreeToken.git";
/// The ROCm/HIP integration branch on the fork.
pub const DEFAULT_BRANCH: &str = "feature/rocm";

/// The stack's onnxruntime build tree, relative to the user home.
///
/// The stack env prepends `$HOME/<this>` to PYTHONPATH, and it precedes the
/// venv's site-packages — so it shadows the venv's imports (numpy/torch). The
/// launcher shim exists to drop exactly this entry. ONE definition: the launcher
/// script interpolates it and the tests derive the same path from it, so the
/// script's idea of the entry and the tests' idea can never drift apart.
const ONNX_BUILD_DIR_SUFFIX: &str = "onnxruntime_build/onnxruntime/build/Linux/Release";

/// Configuration for the FreeToken installer.
#[derive(Debug, Clone)]
pub struct FreetokenConfig {
    /// Managed base python the venv is created from (`~/.mlstack/global/bin/python`).
    pub python_bin: String,
    /// venv location; defaults to `~/.mlstack/venvs/freetoken`. The environment
    /// probe override is not used as an install target.
    pub venv_dir: Option<PathBuf>,
    /// Source clone location; defaults to `~/.mlstack/freetoken`.
    pub clone_dir: Option<PathBuf>,
    /// Fork repo URL.
    pub repo_url: String,
    /// Fork branch to track.
    pub branch: String,
    /// Whether to force reinstall (purge venv + clone first).
    pub force_reinstall: bool,
    /// Whether to run in dry-run mode.
    pub dry_run: bool,
    /// ROCm series for the torch wheel index (e.g. "7.2"); resolved from the
    /// installed ROCm when None.
    pub rocm_series: Option<String>,
}

impl Default for FreetokenConfig {
    fn default() -> Self {
        Self {
            python_bin: "python3".to_string(),
            venv_dir: None,
            clone_dir: None,
            repo_url: DEFAULT_REPO_URL.to_string(),
            branch: DEFAULT_BRANCH.to_string(),
            force_reinstall: false,
            dry_run: false,
            rocm_series: None,
        }
    }
}

impl FreetokenConfig {
    /// venv directory (`~/.mlstack/venvs/freetoken`). The env variable is a
    /// probe hint only; callers may explicitly configure a different target.
    pub fn venv_dir(&self) -> PathBuf {
        self.venv_dir
            .clone()
            .unwrap_or_else(|| freetoken_default_venv_dir(&dirs_home()))
    }

    /// venv python binary.
    pub fn venv_python(&self) -> PathBuf {
        freetoken_venv_python_in(&self.venv_dir())
    }

    /// The `~/.mlstack/bin/ft` launcher shim the install writes.
    pub fn launcher_path(&self) -> PathBuf {
        freetoken_launcher_path(&dirs_home())
    }

    /// What the launcher `exec`s: the venv's `ft` entry point.
    pub fn launcher_target(&self) -> PathBuf {
        self.venv_dir().join("bin").join("ft")
    }

    /// Source clone directory (`~/.mlstack/freetoken`).
    pub fn clone_dir(&self) -> PathBuf {
        self.clone_dir
            .clone()
            .unwrap_or_else(|| dirs_home().join(".mlstack").join("freetoken"))
    }

    /// ROCm series, resolved from the installed ROCm when unset.
    pub fn resolved_rocm_series(&self) -> String {
        if let Some(s) = &self.rocm_series {
            return s.clone();
        }
        let env = RocmEnv::detect();
        if env.is_detected() && !env.version().is_empty() {
            let series = env.version_major_minor();
            if !series.is_empty() {
                return series;
            }
        }
        "7.2".to_string()
    }

    /// Torch wheel index for the resolved ROCm series.
    pub fn torch_index_url(&self) -> String {
        format!(
            "https://download.pytorch.org/whl/rocm{}",
            self.resolved_rocm_series()
        )
    }
}

fn dirs_home() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/root"))
}

// ===========================================================================
// FreeToken install locations — THE shared resolver
// ===========================================================================
//
// FreeToken is the one component whose artifacts live OUTSIDE the shared env:
// a dedicated venv plus a `~/.mlstack/bin/ft` shim. Every surface that asks
// "where is FreeToken / is it installed" (registry.rs, component_status.rs,
// uninstall.rs, the installer builders) must answer from the SAME paths, or a
// working install reads as broken on one screen and healthy on another. The
// functions below are that single source; nothing else in the crate may
// re-derive these three paths by hand.

/// The canonical dedicated venv: `<home>/.mlstack/venvs/freetoken`.
pub fn freetoken_default_venv_dir(home: &Path) -> PathBuf {
    home.join(".mlstack").join("venvs").join("freetoken")
}

/// A uniquely named, absolute generation path. Keep the temporary directory
/// alive during setup: virtualenv launchers embed their creation path and the
/// verified venv therefore cannot be moved after creation.
pub struct FreetokenGenerationCandidate {
    root: Option<tempfile::TempDir>,
    ownership_receipt: PathBuf,
    pub venv_dir: PathBuf,
    pub clone_dir: PathBuf,
}

impl FreetokenGenerationCandidate {
    pub fn new(home: &Path) -> std::io::Result<Self> {
        let parent = home.join(".mlstack/venvs");
        std::fs::create_dir_all(&parent)?;
        let root = tempfile::Builder::new()
            .prefix("freetoken-generation-")
            .tempdir_in(parent)?;
        std::fs::write(
            root.path().join(".rusty-stack-freetoken-generation"),
            "managed-generation-v1\n",
        )?;
        let owner_dir = home.join(".mlstack/freetoken-generation-owners");
        std::fs::create_dir_all(&owner_dir)?;
        let root_name = root.path().file_name().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "generation root has no name")
        })?;
        let ownership_receipt = owner_dir.join(format!("{}.owned", root_name.to_string_lossy()));
        let receipt_result = (|| {
            let mut receipt = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&ownership_receipt)?;
            use std::io::Write;
            writeln!(receipt, "{}", root.path().display())?;
            receipt.sync_all()
        })();
        if let Err(error) = receipt_result {
            let _ = std::fs::remove_file(&ownership_receipt);
            return Err(error);
        }
        Ok(Self {
            venv_dir: root.path().join("venv"),
            clone_dir: root.path().join("clone"),
            root: Some(root),
            ownership_receipt,
        })
    }

    /// Retain this generation only after its receipt has been published.
    pub fn retain(mut self) {
        if let Some(root) = self.root.take() {
            let _ = root.keep();
        }
    }
}

impl Drop for FreetokenGenerationCandidate {
    fn drop(&mut self) {
        // Failed/unpublished attempts must not leave a durable ownership claim.
        // Retained generations deliberately keep the sidecar for retryable
        // uninstall, including after a partial recursive removal.
        if self.root.is_some() {
            let _ = std::fs::remove_file(&self.ownership_receipt);
        }
    }
}

/// The interpreter inside a FreeToken venv: `<venv>/bin/python`.
pub fn freetoken_venv_python_in(venv_dir: &Path) -> PathBuf {
    venv_dir.join("bin").join("python")
}

/// Construct the one isolated Python import environment used by FreeToken
/// readiness and version probes. `-I` ignores ambient PYTHONPATH/user-site,
/// while env_clear prevents RCCL/LD overlays from changing package resolution.
pub fn freetoken_probe_command(python: &Path, home: &Path, code: &str) -> Command {
    let mut command = Command::new(python);
    command
        .args(["-I", "-c", code])
        .env_clear()
        .env("HOME", home)
        .env(
            "PATH",
            std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".to_string()),
        );
    command
}

/// The `~/.mlstack/bin/ft` launcher shim for `home` (the install RECEIPT).
pub fn freetoken_launcher_path(home: &Path) -> PathBuf {
    home.join(".mlstack").join("bin").join("ft")
}

/// Durable pointer to the active FreeToken generation. The first two lines are
/// the venv and clone paths; the launcher is a stable dispatcher that reads
/// this file. Replacing this one file is the generation switch.
pub fn freetoken_generation_receipt_path(home: &Path) -> PathBuf {
    home.join(".mlstack").join("freetoken-active")
}

/// Enumerate superseded generation roots created by `FreetokenGenerationCandidate`.
/// A durable sidecar (outside the venv tree) records ownership before install;
/// direct-child and real-parent checks constrain recursive removal. Keeping the
/// sidecar outside the target lets uninstall resume after a partial deletion
/// removes `pyvenv.cfg` or the in-tree marker. Legacy/custom venvs are not
/// inferred from a filename and remain governed by the active receipt.
pub fn owned_freetoken_generation_roots(home: &Path) -> Vec<(PathBuf, PathBuf)> {
    let mlstack_root = home.join(".mlstack");
    let root = home.join(".mlstack/venvs");
    let owner_dir = home.join(".mlstack/freetoken-generation-owners");
    // Do not traverse a redirected managed-root ancestor during recursive
    // deletion; the generation marker is meaningful only beneath real dirs.
    for directory in [&mlstack_root, &root] {
        let Ok(metadata) = std::fs::symlink_metadata(directory) else {
            return Vec::new();
        };
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Vec::new();
        }
    }
    let _owner_metadata = match std::fs::symlink_metadata(&owner_dir) {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => metadata,
        _ => return Vec::new(),
    };
    let Ok(entries) = std::fs::read_dir(&owner_dir) else {
        return Vec::new();
    };
    let Ok(canonical_root) = std::fs::canonicalize(&root) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let receipt_path = entry.path();
            let name = entry.file_name();
            let receipt_name = name.to_string_lossy();
            let root_name = receipt_name.strip_suffix(".owned")?;
            if !root_name.starts_with("freetoken-generation-") {
                return None;
            }
            let receipt_meta = std::fs::symlink_metadata(&receipt_path).ok()?;
            if !receipt_meta.is_file() || receipt_meta.file_type().is_symlink() {
                return None;
            }
            let contents = std::fs::read_to_string(&receipt_path).ok()?;
            let recorded = contents.strip_suffix('\n')?;
            let path = PathBuf::from(recorded);
            if path.parent() != Some(root.as_path())
                || path.file_name().and_then(|value| value.to_str()) != Some(root_name)
            {
                return None;
            }
            match std::fs::symlink_metadata(&path) {
                Ok(metadata) if metadata.file_type().is_symlink() => {}
                Ok(metadata) if metadata.is_dir() => {
                    let canonical = std::fs::canonicalize(&path).ok()?;
                    if canonical.parent() != Some(canonical_root.as_path()) {
                        return None;
                    }
                }
                Ok(_) => return None,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => return None,
            }
            Some((path, receipt_path))
        })
        .collect()
}

pub fn freetoken_active_generation(home: &Path) -> Option<(PathBuf, PathBuf)> {
    let contents = std::fs::read_to_string(freetoken_generation_receipt_path(home)).ok()?;
    // Match the dispatcher's line-oriented receipt exactly. Do not trim paths:
    // leading/trailing spaces can be valid path characters. CR/LF inside a
    // path cannot be represented and are rejected by the publisher too.
    let body = contents.strip_suffix('\n')?;
    let (venv, clone) = body.split_once('\n')?;
    if venv.is_empty()
        || clone.is_empty()
        || venv.chars().any(|ch| ch == '\r' || ch == '\n')
        || clone.chars().any(|ch| ch == '\r' || ch == '\n')
    {
        return None;
    }
    Some((PathBuf::from(venv), PathBuf::from(clone)))
}

/// Bounded, environment-sanitized check of the exact candidate `ft` entry
/// point. This runs before the launcher or receipt is changed, so a plain file
/// or a broken CLI cannot be activated as a generation.
pub fn freetoken_candidate_help_command(venv_dir: &Path, home: &Path) -> ShellCommand {
    let entrypoint = venv_dir.join("bin").join("ft");
    ShellCommand {
        program: "env".to_string(),
        args: vec![
            "-i".to_string(),
            format!("HOME={}", home.to_string_lossy()),
            format!(
                "PATH={}",
                std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".to_string())
            ),
            "PYTHONPATH=".to_string(),
            "PIP_CONFIG_FILE=/dev/null".to_string(),
            "timeout".to_string(),
            "--kill-after=5".to_string(),
            "30".to_string(),
            entrypoint.to_string_lossy().into_owned(),
            "--help".to_string(),
        ],
        env: vec![],
        working_dir: None,
    }
}

/// Atomically activate a fully tested candidate. A failed write/rename leaves
/// any prior receipt untouched, so the launcher and all consumers retain the
/// previous successful generation.
pub fn publish_freetoken_generation(
    home: &Path,
    venv: &Path,
    clone: &Path,
    staging_label: &str,
) -> std::io::Result<()> {
    let receipt = freetoken_generation_receipt_path(home);
    let parent = receipt.parent().expect("receipt path has parent");
    std::fs::create_dir_all(parent)?;
    if staging_label.is_empty()
        || !staging_label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "FreeToken receipt staging label must contain only ASCII letters, digits, '-' or '_'",
        ));
    }
    let staging = parent.join(format!(".freetoken-active-{staging_label}.tmp"));
    if venv.to_string_lossy().contains('\n')
        || venv.to_string_lossy().contains('\r')
        || clone.to_string_lossy().contains('\n')
        || clone.to_string_lossy().contains('\r')
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "FreeToken generation paths cannot contain newlines",
        ));
    }
    let contents = format!("{}\n{}\n", venv.display(), clone.display());
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staging)?;
    use std::io::Write;
    if let Err(error) = file
        .write_all(contents.as_bytes())
        .and_then(|()| file.sync_all())
    {
        let _ = std::fs::remove_file(&staging);
        return Err(error);
    }
    drop(file);
    if let Err(error) = std::fs::rename(&staging, &receipt) {
        let _ = std::fs::remove_file(&staging);
        return Err(error);
    }
    // Best-effort directory sync: rename is atomic even where directory fsync
    // is unsupported, while sync improves crash durability on Unix filesystems.
    if let Ok(dir) = std::fs::File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// The venv root of an override INTERPRETER path.
///
/// `FREETOKEN_VENV_PYTHON` names the interpreter (`<venv>/bin/python` — the
/// exact path `ComponentStatus` probes), so the venv is its grandparent. The
/// intermediate directory is not assumed to be `bin`: a bare directory value
/// resolves to itself, and a root path keeps itself.
pub fn freetoken_venv_from_interpreter(interpreter: &Path) -> PathBuf {
    match interpreter.parent().and_then(Path::parent) {
        Some(root) => root.to_path_buf(),
        None => interpreter.to_path_buf(),
    }
}

/// Why a resolved FreeToken venv may NOT be deleted, or `None` if it may be.
///
/// THE ownership rule for recursive deletion, shared by every caller that
/// removes a FreeToken venv — `uninstall.rs` and the installer's force-reinstall
/// path. It lives here, next to the path resolver, because the resolver is what
/// makes the danger: `freetoken_venv_from_interpreter` takes the GRANDPARENT of
/// the override interpreter, so a uv alias at `~/.local/bin/python` resolves to
/// `~/.local` and `remove_dir_all` would take the operator's whole tree.
///
/// The override is a PROBE hint — where to look for the interpreter — not an
/// ownership claim. Two independent gates, both required:
/// 1. strictly inside the managed root (`<home>/.mlstack`), the only place
///    Rusty writes;
/// 2. an actual virtualenv (`pyvenv.cfg` present).
///
/// `starts_with` is LEXICAL, so `<home>/.mlstack/../.local` satisfies the root
/// prefix while resolving outside it. Traversal components are therefore
/// rejected BEFORE the prefix test is allowed to mean anything.
pub fn freetoken_venv_removal_refusal(home: &Path, target: &Path) -> Option<String> {
    freetoken_venv_removal_refusal_with_receipt(home, target, None)
}

/// Removal gate that additionally accepts an exact path recorded by Rusty's
/// successful-install registry receipt. An environment override alone is never
/// evidence of ownership.
pub fn freetoken_venv_removal_refusal_with_receipt(
    home: &Path,
    target: &Path,
    recorded_location: Option<&Path>,
) -> Option<String> {
    let managed_root = home.join(".mlstack");
    if target
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Some(format!(
            "refusing to remove FreeToken venv {}: path contains a '..' traversal",
            target.display()
        ));
    }
    if target == managed_root || !target.starts_with(&managed_root) {
        return Some(format!(
            "refusing to remove FreeToken venv {}: not strictly inside the managed root {}",
            target.display(),
            managed_root.display()
        ));
    }
    let dedicated = freetoken_default_venv_dir(home);
    let recorded = recorded_location.is_some_and(|path| path == target);
    if target != dedicated && !recorded {
        return Some(format!(
            "refusing to remove FreeToken venv {}: no FreeToken ownership receipt (only the dedicated default {} is trusted)",
            target.display(), dedicated.display()
        ));
    }
    // Lexical containment is not PHYSICAL containment: an intermediate
    // directory under `.mlstack` can be a symlink to anywhere, so
    // `<home>/.mlstack/alias/unrelated-venv` passes the prefix test while
    // resolving to a directory outside the root — and `remove_dir_all`
    // follows it. (symlink_metadata on the target only sees the FINAL
    // component, which is a real directory, so it does not catch this.)
    // Resolve both sides and require containment to survive resolution.
    // Failure to canonicalize means the path does not exist or is not
    // walkable — the pyvenv.cfg gate below refuses that case anyway, so a
    // resolution error here is not a permit.
    if target.exists() {
        let real_target = match std::fs::canonicalize(target) {
            Ok(p) => p,
            Err(e) => {
                return Some(format!(
                    "refusing to remove FreeToken venv {}: cannot resolve path: {e}",
                    target.display()
                ))
            }
        };
        let real_root = match std::fs::canonicalize(&managed_root) {
            Ok(p) => p,
            Err(e) => {
                return Some(format!(
                    "refusing to remove FreeToken venv {}: cannot resolve managed root {}: {e}",
                    target.display(),
                    managed_root.display()
                ))
            }
        };
        if !real_target.starts_with(&real_root) {
            return Some(format!(
                "refusing to remove FreeToken venv {}: resolves to {} outside the managed root {} (symlinked ancestor)",
                target.display(),
                real_target.display(),
                real_root.display()
            ));
        }
    }
    let venv_cfg = target.join("pyvenv.cfg");
    match std::fs::metadata(&venv_cfg) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => {
            return Some(format!(
                "refusing to remove FreeToken venv {}: pyvenv.cfg is not a regular file",
                target.display()
            ))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Some(format!(
                "refusing to remove FreeToken venv {}: not a virtualenv (no pyvenv.cfg)",
                target.display()
            ))
        }
        Err(e) => {
            return Some(format!(
                "refusing to remove FreeToken venv {}: cannot inspect pyvenv.cfg: {e}",
                target.display()
            ))
        }
    }
    None
}

/// THE precedence rule for FreeToken's venv: a non-empty override wins,
/// otherwise the canonical `<home>/.mlstack/venvs/freetoken`.
///
/// Pure on purpose. The env read happens at the call sites, so the RULE is
/// testable without mutating process-global state — cargo runs unit tests on
/// parallel threads, and a `set_var` here would leak into whichever test
/// happened to be running beside it.
pub fn freetoken_venv_dir_for(override_python: Option<&str>, home: &Path) -> PathBuf {
    match override_python.map(str::trim).filter(|v| !v.is_empty()) {
        Some(interpreter) => freetoken_venv_from_interpreter(Path::new(interpreter)),
        None => freetoken_default_venv_dir(home),
    }
}

/// The `FREETOKEN_VENV_PYTHON` override, when exported and non-empty.
pub fn freetoken_venv_python_override() -> Option<String> {
    std::env::var("FREETOKEN_VENV_PYTHON")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// FreeToken's real interpreter: the `FREETOKEN_VENV_PYTHON` override when set,
/// else `<home>/.mlstack/venvs/freetoken/bin/python`.
///
/// `home` is the caller's already-resolved user home and stays the canonical
/// fallback — the registry is probed with an explicit home, so this must never
/// reach for `$HOME` on its own.
pub fn freetoken_resolved_venv_python(home: &Path) -> PathBuf {
    freetoken_venv_python_in(&freetoken_resolved_venv_dir(home))
}

/// Resolve the installed venv consistently with the persisted install receipt.
/// The receipt outranks a newly changed probe override so detection/uninstall
/// continue to refer to the actual installation, including versioned upgrades.
pub fn freetoken_resolved_venv_dir(home: &Path) -> PathBuf {
    let active = freetoken_active_generation(home);
    freetoken_resolved_venv_dir_from_snapshot(home, active.as_ref())
}

/// Resolve a venv from a caller's already-read receipt snapshot. Readiness and
/// version surfaces use this to avoid mixing two generations during an atomic
/// receipt switch.
pub fn freetoken_resolved_venv_dir_from_snapshot(
    home: &Path,
    active: Option<&(PathBuf, PathBuf)>,
) -> PathBuf {
    if let Some((venv, _)) = active {
        return venv.clone();
    }
    let registry_home = crate::core::registry::InstalledComponentRegistry::path()
        .parent()
        .map(Path::to_path_buf);
    if registry_home.as_deref() == Some(home.join(".mlstack").as_path()) {
        if let Some(location) = crate::core::registry::InstalledComponentRegistry::load()
            .get("freetoken")
            .and_then(|entry| entry.location.as_deref())
        {
            return PathBuf::from(location);
        }
    }
    freetoken_venv_dir_for(freetoken_venv_python_override().as_deref(), home)
}

/// Is the `~/.mlstack/bin/ft` shim a real install RECEIPT for this home?
///
/// Not "does the file exist": the shim is a stub that `exec`s the venv entry
/// point. Remove the venv and the stub survives, still `+x`, still on PATH — and
/// a bare `.exists()` check reported FreeToken installed off a launcher that
/// can only fail. A receipt therefore requires BOTH halves: the shim AND its
/// target. (`registry.rs` ORs the import probe with this, so a launcher without
/// its venv can never outvote a failed import.)
pub fn launcher_receipt_present(home: &Path) -> bool {
    let active = freetoken_active_generation(home);
    let venv = freetoken_resolved_venv_dir_from_snapshot(home, active.as_ref());
    launcher_receipt_present_at_snapshot(home, &venv, active.as_ref())
}

/// Receipt check for the supplied installed venv (used to test non-default
/// locations without changing process-global environment).
pub fn launcher_receipt_present_at(home: &Path, venv_dir: &Path) -> bool {
    let active = freetoken_active_generation(home);
    launcher_receipt_present_at_snapshot(home, venv_dir, active.as_ref())
}

/// Check launcher readiness against the same receipt snapshot used to resolve
/// `venv_dir`; legacy launchers remain supported when no active receipt exists.
pub fn launcher_receipt_present_at_snapshot(
    home: &Path,
    venv_dir: &Path,
    active: Option<&(PathBuf, PathBuf)>,
) -> bool {
    let launcher = freetoken_launcher_path(home);
    if !is_executable_file(&launcher)
        || !is_executable_file(&freetoken_venv_python_in(venv_dir))
        || !is_executable_file(&venv_dir.join("bin/ft"))
    {
        return false;
    }
    let Ok(contents) = std::fs::read_to_string(&launcher) else {
        return false;
    };
    match active {
        Some((active, _)) => active == venv_dir && contents.contains("freetoken-active"),
        // Backwards-compatible read of pre-receipt installs: their launcher
        // embeds the venv path directly. New launchers require a valid receipt,
        // so a malformed receipt cannot pass this fallback.
        None => {
            !contents.contains("freetoken-active")
                && contents.contains(&venv_dir.to_string_lossy().to_string())
        }
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// The device mask the install smoke test should run under: the operator's
/// `ROCR_VISIBLE_DEVICES` when exported, else the canonical discrete mask.
///
/// `None` means "nothing discrete is exposed". The canonical mask is derived
/// from the live discrete-GPU list and can refuse (a card with neither a uuid
/// nor a rocminfo ordinal); that must not fail the INSTALL, so the error becomes
/// `None` — the smoke test then runs with NO mask override instead of a
/// fabricated physical 0 that would execute on the iGPU.
pub fn freetoken_smoke_device_mask() -> Option<String> {
    if has_explicit_device_visibility() {
        return None;
    }
    let dgpus = crate::gpu::detect_discrete_amd_gpus();
    crate::gpu::runtime_device_mask(&dgpus).ok()
}

/// Where FreeToken was actually installed, as a registry `location` string.
///
/// `installer.rs` records `install_target_location()` (the named or global env)
/// for every component, but FreeToken never touches that env — its site lives
/// in the dedicated venv. Recording the global env made the registry claim a
/// location that holds no FreeToken at all (and `uninstall`/dep-reuse reasoned
/// about the wrong place). `home` is the caller's resolved user home.
pub fn freetoken_install_location(home: &Path) -> String {
    freetoken_active_generation(home)
        .map(|(venv, _)| venv)
        .unwrap_or_else(|| {
            freetoken_venv_dir_for(freetoken_venv_python_override().as_deref(), home)
        })
        .to_string_lossy()
        .into_owned()
}

/// Device env for the install smoke test.
///
/// Why this is not a constant: the smoke test used to pin
/// `ROCR_VISIBLE_DEVICES=0` — a raw PHYSICAL ordinal. On a host whose ROCr
/// enumeration lists the iGPU at 0 and the dGPU the stack selected at 1, that
/// runs the smoke on the iGPU (or on nothing), so the test passed or failed for
/// reasons unrelated to the serving device.
///
/// The mask is therefore the caller's — the operator's `ROCR_VISIBLE_DEVICES`
/// when set, else the canonical discrete-device mask
/// (`crate::gpu::runtime_device_mask`). "Visible device 0" is then a position
/// INSIDE that mask, and that is exactly how it is expressed:
///
/// - a comma-free (single-device) mask IS already the position, so it is used
///   verbatim at the ROCr layer — this is the common one-dGPU case, including
///   `ROCR=1`, which the old code replaced with the iGPU;
/// - a multi-device mask is narrowed to its FIRST token (a probe needs one card,
///   and it must never be a device the mask does not expose);
/// - an EMPTY mask means "nothing discrete is exposed" — no `ROCR` override is
///   emitted at all, rather than a fabricated 0 that would run on the iGPU.
///
/// The HIP/CUDA layer is NOT told the same thing as ROCr — see below.
fn smoke_test_device_env(discrete_mask: Option<&str>) -> Vec<(String, String)> {
    // An operator-set mask is a contract, including an explicit empty string.
    // Preserve every set layer exactly and do not synthesize missing layers.
    let inherited: Vec<_> = [
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ]
    .into_iter()
    .filter_map(|key| {
        std::env::var(key)
            .ok()
            .map(|value| (key.to_string(), value))
    })
    .collect();
    smoke_test_device_env_with_inherited(
        discrete_mask,
        &inherited,
        has_explicit_device_visibility(),
    )
}

fn smoke_test_device_env_with_inherited(
    discrete_mask: Option<&str>,
    inherited: &[(String, String)],
    explicit: bool,
) -> Vec<(String, String)> {
    if explicit {
        return inherited.to_vec();
    }
    let Some(mask) = discrete_mask.map(str::trim).filter(|m| !m.is_empty()) else {
        return Vec::new();
    };
    let selected = mask.split(',').next().unwrap_or(mask).trim();
    // ROCr is the FIRST filter and it RENUMBERS: once it has narrowed the
    // visible set to this one device, that device is position **0** to every
    // later layer. Passing the physical ordinal through unchanged (the previous
    // behaviour: `ROCR=1` → `HIP=1`) asked HIP for a second card that ROCr had
    // already filtered out, so the smoke test hid the very device it had just
    // selected and failed on a perfectly valid install. This is the same
    // `DeviceMask::hip_value()` rule the rest of the stack follows.
    //
    // A UUID token names a card outright rather than indexing ROCr's
    // enumeration, so it is not subject to renumbering and stays verbatim.
    let lower_layer = if selected.starts_with("GPU-") {
        selected.to_string()
    } else {
        "0".to_string()
    };
    vec![
        ("ROCR_VISIBLE_DEVICES".to_string(), selected.to_string()),
        ("HIP_VISIBLE_DEVICES".to_string(), lower_layer.clone()),
        ("CUDA_VISIBLE_DEVICES".to_string(), lower_layer),
    ]
}

fn has_explicit_device_visibility() -> bool {
    [
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
    ]
    .into_iter()
    .any(|key| std::env::var_os(key).is_some())
}

/// Quote `value` as exactly ONE word for `/bin/sh`, quoting only when needed.
///
/// Why: every path this module interpolates into a script is user-controlled.
/// `HOME=/home/ML User` rendered raw becomes TWO shell words, so the launcher's
/// `exec /home/ML User/… ` ran `/home/ML` and `ft` never started. Paths made of
/// shell-inert characters stay byte-identical to the old rendering; anything else
/// gets POSIX single quotes, with embedded quotes closed-escaped-reopened.
fn shell_quote(value: &str) -> String {
    let plain = !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "/._:@%+=,".contains(c));
    if plain {
        return value.to_string();
    }
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// The post-install torch check, run inside the venv.
///
/// `torch.version.hip` is the ONLY honest signal that the wheel pip resolved is
/// a ROCm build: the version string, the index it came from and the filename all
/// lie once a mirror is in play. A CUDA/CPU wheel sets `.cuda` (or neither) and
/// must stop the install here — with the resolved version printed so the operator
/// can see which candidate won — instead of surfacing 40 minutes later inside
/// the FreeToken HIP smoke test.
const TORCH_HIP_VERIFY_SNIPPET: &str = "import sys, torch
if not torch.version.hip:
    sys.exit(
        '[freetoken] REFUSING to continue: the torch that resolved is '
        + torch.__version__
        + ', not a ROCm/HIP build (torch.version.cuda='
        + str(torch.version.cuda)
        + '). --isolated plus pinned index flags mean the ROCm index itself served '
        'this wheel; clear a stale pip cache (PIP_NO_CACHE_DIR=1) and re-run.'
    )
print('[freetoken] torch', torch.__version__, 'is a HIP build', torch.version.hip)";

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

/// The FreeToken runtime dependencies, installed explicitly.
///
/// FreeToken's own `pyproject.toml` pins these ranges; we curate the same set
/// (minus torch/triton, which the venv gets from the ROCm index, and minus the
/// NVIDIA-only `[fi]`/`[sgl]` extras that have in-repo Triton fallbacks) so the
/// `--no-deps` self-install can never drag a CUDA wheel in transitively.
pub const FREETOKEN_DEPS: &[&str] = &[
    "apache-tvm-ffi==0.1.13.post3",
    "transformers>=5.5,<6",
    "einops>=0.8,<1",
    "fastapi>=0.115,<1",
    "gguf>=0.19,<1",
    "huggingface_hub>=1.5,<2",
    "msgpack>=1.1,<2",
    "modelscope>=1.37,<2",
    "numpy>=2.0,<2.5",
    "openai>=2.0,<3",
    "partial-json-parser>=0.2,<1",
    "prompt_toolkit>=3.0,<4",
    "pydantic>=2.9,<3",
    "pyzmq>=27,<28",
    "safetensors>=0.6,<1",
    "tqdm>=4.66,<5",
    "uvicorn>=0.30,<1",
    // build tools for the two CppExtensions
    "ninja",
    "packaging",
    "setuptools>=77",
    "wheel",
];

/// The FreeToken installer.
pub struct FreetokenInstaller {
    pub config: FreetokenConfig,
}

impl FreetokenInstaller {
    /// Create a new FreeToken installer with the given config.
    pub fn new(config: FreetokenConfig) -> Self {
        Self { config }
    }

    /// Create with default config.
    pub fn with_defaults() -> Self {
        Self::new(FreetokenConfig::default())
    }

    /// Dependency closure: FreeToken needs the ROCm platform and the managed
    /// python/pytorch base (the venv is created FROM the managed python and
    /// torch from the ROCm index, both owned by the core installers).
    pub fn dependencies(&self) -> &'static [&'static str] {
        &["pytorch", "rocm"]
    }

    /// Build environment for the extension compile: GPU arch identity and the
    /// HIP toolchain prefix. `__HIP_PLATFORM_AMD__` and `USE_ROCM` come from
    /// torch's cpp_extension on a HIP build; these are the stack-side inputs.
    pub fn build_env(&self, gpu_arch: &str, hsa_version: &str) -> Vec<(String, String)> {
        self.build_env_for_runtime(gpu_arch, Some(hsa_version), "/opt/rocm")
    }

    /// Runtime-aware FreeToken build inputs. New callers pass the selected
    /// ROCm prefix and only an explicitly verified HSA override; the legacy
    /// `build_env` API above remains source-compatible for existing consumers.
    pub fn build_env_for_runtime(
        &self,
        gpu_arch: &str,
        hsa_version: Option<&str>,
        rocm_prefix: &str,
    ) -> Vec<(String, String)> {
        let mut env = vec![
            ("GPU_ARCH".to_string(), gpu_arch.to_string()),
            ("PYTORCH_ROCM_ARCH".to_string(), gpu_arch.to_string()),
            ("ROCM_PATH".to_string(), rocm_prefix.to_string()),
            ("ROCM_HOME".to_string(), rocm_prefix.to_string()),
            // The stack env prepends component shims (onnxruntime builds, the
            // RCCL overlay) to PYTHONPATH that must not leak into the venv's
            // import resolution.
            ("PYTHONPATH".to_string(), String::new()),
        ];
        if let Some(version) = hsa_version.map(str::trim).filter(|value| !value.is_empty()) {
            env.push(("HSA_OVERRIDE_GFX_VERSION".to_string(), version.to_string()));
        }
        env
    }

    // -----------------------------------------------------------------------
    // Command builders
    // -----------------------------------------------------------------------

    /// Create (or re-use) the dedicated venv. `uv venv` is used because the
    /// managed python is a uv-managed build whose stdlib `venv` emits a broken
    /// `<exec_prefix>` layout; uv handles its own pythons correctly. Falls
    /// back to `python -m venv` when uv is not on PATH.
    pub fn build_venv_create_command(&self, uv_available: bool) -> ShellCommand {
        if uv_available {
            ShellCommand {
                program: "uv".to_string(),
                args: vec![
                    "venv".to_string(),
                    // --seed: uv venvs ship WITHOUT pip; the subsequent
                    // `python -m pip` steps need it seeded.
                    "--seed".to_string(),
                    "--python".to_string(),
                    self.config.python_bin.clone(),
                    self.config.venv_dir().to_string_lossy().to_string(),
                ],
                env: vec![],
                working_dir: None,
            }
        } else {
            ShellCommand {
                program: self.config.python_bin.clone(),
                args: vec![
                    "-m".to_string(),
                    "venv".to_string(),
                    self.config.venv_dir().to_string_lossy().to_string(),
                ],
                env: vec![],
                working_dir: None,
            }
        }
    }

    /// Install ROCm torch into the venv FIRST so every later dependency
    /// resolves against it (VAL-INSTALL-052: no CUDA wheel can satisfy torch),
    /// then PROVE the wheel is HIP before a single dependency is installed.
    ///
    /// Why the isolation dance: `--index-url` replaces pip's *primary* index
    /// only. An inherited `extra-index-url` (site-wide `pip.conf`, a user config,
    /// or `PIP_EXTRA_INDEX_URL` in the operator's shell) keeps participating in
    /// resolution, and its non-HIP `torch` candidate can win — pip happily picks
    /// a CPU/CUDA build off a mirror whose version string sorts higher, and the
    /// failure only surfaces minutes later as a confusing import or timeout.
    /// The package-name guard upstream cannot see resolved wheels either.
    ///
    /// So: `--isolated` (pip ignores config FILES and `PIP_*` env vars — verified
    /// against pip's `Configuration`: isolated mode loads no kind at all),
    /// `--no-cache-dir` (a cached wheel is selected without consulting any index,
    /// so an earlier non-HIP download could be replayed silently), and both index
    /// flags restated explicitly (an isolated run has no inherited index to add
    /// one back) pin resolution to THE ROCm index. `--isolated` does NOT ignore
    /// the command line — these flags still apply.
    ///
    /// `&&` and not a second command: the verification must gate the rest of the
    /// install. A non-zero exit aborts the sequence (and `run_shell_command`
    /// reports it), so a mismatched torch is an actionable failure here rather
    /// than a mystery at smoke-test time.
    pub fn build_torch_install_command(&self) -> ShellCommand {
        let venv_python = self.config.venv_python().to_string_lossy().to_string();
        let index_url = self.config.torch_index_url();
        ShellCommand {
            program: "bash".to_string(),
            args: vec![
                "-c".to_string(),
                format!(
                    "{python} -m pip install --isolated --no-cache-dir \
                        --index-url {index} --extra-index-url {index} torch && \
                     {python} -c {verify}",
                    python = shell_quote(&venv_python),
                    index = shell_quote(&index_url),
                    verify = shell_quote(TORCH_HIP_VERIFY_SNIPPET),
                ),
            ],
            env: vec![
                ("PYTHONPATH".to_string(), String::new()),
                // Belt AND braces with --isolated: PIP_CONFIG_FILE is resolved
                // inside the python process, after the flag parse that sets
                // isolated mode, so neutralise the variable as well.
                ("PIP_CONFIG_FILE".to_string(), "/dev/null".to_string()),
            ],
            working_dir: None,
        }
    }

    /// Install the curated runtime dependency set (single resolution pass).
    pub fn build_deps_install_command(&self) -> ShellCommand {
        let mut args = vec!["-m".to_string(), "pip".to_string(), "install".to_string()];
        args.extend(FREETOKEN_DEPS.iter().map(|s| s.to_string()));
        ShellCommand {
            program: self.config.venv_python().to_string_lossy().to_string(),
            args,
            env: vec![("PYTHONPATH".to_string(), String::new())],
            working_dir: None,
        }
    }

    /// Install flashlib with --no-deps (No-CUDA hard tenet). Its metadata
    /// requires nvidia-cutlass-dsl -> cuda-python/cuda-bindings for the CuTe
    /// primitives, none of which FreeToken touches: the slot_cache path
    /// (lru_ensure) is pure Triton, and flashlib loads primitives lazily, so
    /// the CUDA toolchain never loads. torch/triton (its other requirements)
    /// are already provided by the torch step.
    pub fn build_flashlib_install_command(&self) -> ShellCommand {
        ShellCommand {
            program: self.config.venv_python().to_string_lossy().to_string(),
            args: vec![
                "-m".to_string(),
                "pip".to_string(),
                "install".to_string(),
                "--no-deps".to_string(),
                "flashlib==0.3.0".to_string(),
            ],
            env: vec![("PYTHONPATH".to_string(), String::new())],
            working_dir: None,
        }
    }

    /// Clone the ROCm fork (idempotent; run through `git_clone_or_pull`).
    pub fn build_git_clone_command(&self) -> ShellCommand {
        ShellCommand {
            program: "git".to_string(),
            args: vec![
                "clone".to_string(),
                "--branch".to_string(),
                self.config.branch.clone(),
                "--single-branch".to_string(),
                self.config.repo_url.clone(),
                self.config.clone_dir().to_string_lossy().to_string(),
            ],
            env: vec![],
            working_dir: None,
        }
    }

    /// Install FreeToken itself: `--no-deps` scopes pip to the freetoken
    /// package only (its two CppExtensions compile through the HIP shim), and
    /// the curated deps + venv torch make the closure CUDA-free by
    /// construction.
    pub fn build_pip_install_command(&self, gpu_arch: &str, hsa_version: &str) -> ShellCommand {
        self.build_pip_install_command_for_runtime(gpu_arch, Some(hsa_version), "/opt/rocm")
    }

    /// Build against the resolved ROCm toolchain and verified device identity.
    pub fn build_pip_install_command_for_runtime(
        &self,
        gpu_arch: &str,
        hsa_version: Option<&str>,
        rocm_prefix: &str,
    ) -> ShellCommand {
        ShellCommand {
            program: self.config.venv_python().to_string_lossy().to_string(),
            args: vec![
                "-m".to_string(),
                "pip".to_string(),
                "install".to_string(),
                "-v".to_string(),
                "--no-build-isolation".to_string(),
                "--no-deps".to_string(),
                ".".to_string(),
            ],
            env: self.build_env_for_runtime(gpu_arch, hsa_version, rocm_prefix),
            working_dir: Some(self.config.clone_dir()),
        }
    }

    /// Install-time HIP smoke test (VAL-INSTALL-054). Proves on the metal,
    /// inside the venv, that: the torch build is HIP (not CUDA), the package
    /// imports, the engine's auto backend resolution lands on the pure-Triton
    /// path, mapped pinned memory works (the MoE zero-copy substrate), and
    /// flashlib's Triton LRU admission kernel runs. Two-layer hang protection
    /// mirrors the MIGraphX smoke test: an internal SIGALRM plus GNU timeout.
    ///
    /// The device mask is DERIVED, never assumed: `freetoken_smoke_device_mask`
    /// returns the operator's `ROCR_VISIBLE_DEVICES` when exported, else the
    /// canonical discrete mask. `build_smoke_test_command_for` takes an explicit
    /// mask for callers that already hold one (and for tests).
    pub fn build_smoke_test_command(&self) -> ShellCommand {
        let mask = freetoken_smoke_device_mask();
        self.build_smoke_test_command_with_env(smoke_test_device_env(mask.as_deref()))
    }

    /// The smoke test under an EXPLICIT, self-contained device mask.
    /// Unlike the production builder, this test-facing builder does not read
    /// process-global visibility variables.
    pub fn build_smoke_test_command_for(&self, discrete_mask: Option<&str>) -> ShellCommand {
        self.build_smoke_test_command_with_env(smoke_test_device_env_with_inherited(
            discrete_mask,
            &[],
            false,
        ))
    }

    fn build_smoke_test_command_with_env(&self, device_env: Vec<(String, String)>) -> ShellCommand {
        let script = r#"
import signal, sys

def _handler(signum, frame):
    raise TimeoutError("FreeToken HIP smoke test stalled")

signal.signal(signal.SIGALRM, _handler)
signal.setitimer(signal.ITIMER_REAL, 420.0)

import torch
assert torch.version.hip, f"expected a HIP torch build, got cuda={torch.version.cuda}"
assert not torch.version.cuda, "CUDA runtime leaked into the freetoken venv"

import freetoken
from freetoken.attention.base import AttnType
import freetoken.engine.engine as ee
backend = ee._resolve_auto_attention_backend(frozenset([AttnType.FULL]), False)
assert backend == "triton", f"auto backend resolved to {backend!r}, expected 'triton'"

from freetoken.kernel import _pinned_tensor
t = _pinned_tensor.alloc_pinned_tensor([4, 8], torch.bfloat16)
assert _pinned_tensor.host_ptr_identity(), "zero-copy pinned identity mapping failed"

from freetoken.moe.offload_cache import OffloadMoeCache
from freetoken.moe.offload_kernels import ensure_experts
cache = OffloadMoeCache(num_layers=2, num_experts=8, cache_size=12,
                        device=torch.device("cuda"), quant_format="bf16")
ids = torch.tensor([1, 3, 5], dtype=torch.int32, device="cuda")
ensure_experts(cache, 0, ids)
torch.cuda.synchronize()
assert int(cache.num_indices.item()) == 3, "slot cache admitted wrong count"

print("FREETOKEN_HIP_SMOKE_OK")
"#;
        ShellCommand {
            program: "timeout".to_string(),
            args: vec![
                "--kill-after=15".to_string(),
                "480".to_string(),
                self.config.venv_python().to_string_lossy().to_string(),
                "-c".to_string(),
                script.trim().to_string(),
            ],
            env: {
                let mut env = vec![("PYTHONPATH".to_string(), String::new())];
                env.extend(device_env);
                env
            },
            working_dir: None,
        }
    }

    /// Contents of the `~/.mlstack/bin/ft` launcher shim. Sanitizes PYTHONPATH
    /// by stripping only the onnxruntime-build entry (it shadows the venv's
    /// site-packages), while KEEPING the stack's RCCL overlay shim
    /// (`~/.mlstack/components/rccl/active/python` + its env vars): the stock
    /// system librccl is broken for multi-GPU collectives on this platform,
    /// and `--tensor-parallel-size 2` needs the repaired RCCL preloaded. The
    /// overlay sitecustomize re-execs through ld.so with inhibit-rpath, which
    /// is safe for the venv (verified: TP gloo+RCCL all_reduce on 2 GPUs).
    ///
    /// Two things in here are load-bearing and were both wrong:
    ///
    /// 1. **`for d in $PYTHONPATH`** (UNQUOTED) with `IFS=:`. The quoted form
    ///    `for d in "$PYTHONPATH"` is ONE word no matter what IFS says, so the
    ///    loop never split and the ONNX entry was never dropped. Unquoted, with
    ///    IFS restricted to ':' and pathname expansion DISABLED (`set -f`), the
    ///    expansion splits on colons only — a ':'-bearing entry can contain
    ///    nothing that needs globbing, and a '*'`/'?'` in a PYTHONPATH segment
    ///    stays literal instead of matching unrelated directories.
    /// 2. **The entry point is shell-quoted** (R16). `exec {} "$@"` with a raw
    ///    path made `HOME="/home/ML User"` run `/home/ML`; `"$@"` stays a
    ///    separate word so the wrapper still forwards argv verbatim.
    pub fn launcher_script(&self) -> String {
        format!(
            r#"#!/bin/sh
# rusty-stack freetoken launcher: exec the dedicated venv entry point.
# Strip ONLY the onnxruntime-build PYTHONPATH entry (it shadows venv imports);
# keep the RCCL overlay shim + vars -- the stock system librccl is broken for
# multi-GPU collectives, and TP>1 needs the stack's repaired RCCL preloaded.
MLSTACK_PY="$MLSTACK_PYTHON_BIN"; [ -n "$MLSTACK_PY" ] || MLSTACK_PY="$HOME/.mlstack/global/bin/python"
FT_RECEIPT="$HOME/.mlstack/freetoken-active"
{{
  IFS= read -r FT_VENV || {{ echo 'FreeToken active generation receipt is missing its venv path' >&2; exit 1; }}
  IFS= read -r FT_CLONE || {{ echo 'FreeToken active generation receipt is missing its clone path' >&2; exit 1; }}
  # `read` returns failure at EOF even when it assigned a final unterminated
  # line, so check both its status and the value it read.
  FT_EXTRA=
  if IFS= read -r FT_EXTRA || [ -n "$FT_EXTRA" ]; then echo 'FreeToken active generation receipt has extra lines' >&2; exit 1; fi
}} < "$FT_RECEIPT" || {{ echo 'FreeToken has no valid active generation receipt' >&2; exit 1; }}
[ -n "$FT_VENV" ] && [ -n "$FT_CLONE" ] || {{ echo 'FreeToken active generation receipt has an empty path' >&2; exit 1; }}
FT_CR=$(printf '\r')
case "$FT_VENV$FT_CLONE" in *"$FT_CR"*) echo 'FreeToken active generation receipt contains invalid CR characters' >&2; exit 1 ;; esac
ORPATH="$HOME/{onnx_build_dir}"
NEWPP=""
OLDIFS="$IFS"
# Unquoted $PYTHONPATH is the WHOLE fix for R17: split on ':' only, and with
# -f set no segment can be glob-expanded into unrelated directories.
set -f
IFS=:
for d in $PYTHONPATH; do
  [ -z "$d" ] && continue
  [ "$d" = "$ORPATH" ] && continue
  if [ -z "$NEWPP" ]; then NEWPP="$d"; else NEWPP="$NEWPP:$d"; fi
done
IFS="$OLDIFS"
set +f
PYTHONPATH="$NEWPP" exec "$FT_VENV/bin/ft" "$@"
"#,
            onnx_build_dir = ONNX_BUILD_DIR_SUFFIX,
        )
    }

    /// Scan build output for known failure patterns.
    pub fn check_build_output(&self, output: &str) -> Result<(), String> {
        let patterns = [
            "error: command",
            "FAILED:",
            "undefined reference",
            "ImportError:",
            "ModuleNotFoundError",
            "fatal error:",
            "RuntimeError: Error building extension",
        ];
        for p in patterns {
            if output.contains(p) {
                return Err(format!("FreeToken build failed (pattern {p:?} found)"));
            }
        }
        Ok(())
    }
}

// ===========================================================================
// Tests (VAL-INSTALL-050..054)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn generation_attempts_are_unique_and_failed_attempt_drop_preserves_old_files() {
        let dir = tempfile::tempdir().unwrap();
        let old = freetoken_default_venv_dir(dir.path());
        std::fs::create_dir_all(old.join("bin")).unwrap();
        std::fs::write(old.join("bin/python"), "old working interpreter").unwrap();
        let first = FreetokenGenerationCandidate::new(dir.path()).unwrap();
        let first_root = first.venv_dir.parent().unwrap().to_path_buf();
        let second = FreetokenGenerationCandidate::new(dir.path()).unwrap();
        let second_root = second.venv_dir.parent().unwrap().to_path_buf();
        assert_ne!(
            first_root, second_root,
            "same-process attempts must not collide"
        );
        assert!(first.venv_dir.is_absolute());
        assert!(second.venv_dir.is_absolute());
        std::fs::create_dir_all(first.venv_dir.join("bin")).unwrap();
        std::fs::write(first.venv_dir.join("bin/python"), "failed candidate").unwrap();
        drop(first);
        assert!(!first_root.exists(), "failed candidate must be cleaned up");
        drop(second);
        assert!(!second_root.exists());
        assert_eq!(
            std::fs::read_to_string(old.join("bin/python")).unwrap(),
            "old working interpreter"
        );
    }

    #[test]
    fn only_marked_direct_generation_roots_are_considered_owned() {
        let dir = tempfile::tempdir().unwrap();
        let generation = FreetokenGenerationCandidate::new(dir.path()).unwrap();
        let owned = generation.venv_dir.parent().unwrap().to_path_buf();
        generation.retain();
        let unmarked = dir
            .path()
            .join(".mlstack/venvs/freetoken-generation-user-data");
        std::fs::create_dir_all(&unmarked).unwrap();

        let roots = owned_freetoken_generation_roots(dir.path());
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0].0, owned);
        std::fs::remove_dir_all(owned).unwrap();
    }

    #[test]
    fn retained_candidate_is_stable_and_legacy_generation_is_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let base_venv = freetoken_default_venv_dir(dir.path());
        let base_clone = dir.path().join(".mlstack/freetoken");
        std::fs::create_dir_all(base_venv.join("bin")).unwrap();
        std::fs::write(base_venv.join("bin/python"), "old python").unwrap();
        std::fs::create_dir_all(&base_clone).unwrap();
        std::fs::write(base_clone.join("marker"), "old clone").unwrap();
        let candidate = FreetokenGenerationCandidate::new(dir.path()).unwrap();
        let candidate_root = candidate.venv_dir.parent().unwrap().to_path_buf();
        candidate.retain();
        assert!(
            candidate_root.is_dir(),
            "activated generation must stay in place"
        );
        assert_eq!(
            std::fs::read(base_venv.join("bin/python")).unwrap(),
            b"old python"
        );
        assert_eq!(
            std::fs::read(base_clone.join("marker")).unwrap(),
            b"old clone"
        );
        std::fs::remove_dir_all(candidate_root).unwrap();
    }

    #[test]
    fn active_generation_receipt_preserves_significant_path_spaces_and_rejects_malformed() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let spaced_venv = home.join(".mlstack/venvs/Free Token ");
        let spaced_clone = home.join(".mlstack/source clone ");
        publish_freetoken_generation(home, &spaced_venv, &spaced_clone, "spaces").unwrap();
        assert_eq!(
            freetoken_active_generation(home),
            Some((spaced_venv, spaced_clone))
        );

        let receipt = freetoken_generation_receipt_path(home);
        std::fs::write(&receipt, " /venv\n/clone\nextra\n").unwrap();
        assert_eq!(freetoken_active_generation(home), None);
        std::fs::write(&receipt, "/venv\r\n/clone\n").unwrap();
        assert_eq!(freetoken_active_generation(home), None);
        std::fs::write(&receipt, " /venv\n/clone\n").unwrap();
        assert_eq!(
            freetoken_active_generation(home),
            Some((PathBuf::from(" /venv"), PathBuf::from("/clone")))
        );
    }

    #[cfg(unix)]
    #[test]
    fn failed_or_non_executable_candidate_help_cannot_replace_active_generation() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let old_venv = home.join(".mlstack/venvs/old");
        let old_clone = home.join(".mlstack/old-source");
        std::fs::create_dir_all(&old_venv).unwrap();
        std::fs::create_dir_all(&old_clone).unwrap();
        let launcher = freetoken_launcher_path(home);
        std::fs::create_dir_all(launcher.parent().unwrap()).unwrap();
        let launcher_bytes = b"#!/bin/sh\n# rusty-stack freetoken launcher\nold\n";
        std::fs::write(&launcher, launcher_bytes).unwrap();
        publish_freetoken_generation(home, &old_venv, &old_clone, "old").unwrap();
        let receipt = freetoken_generation_receipt_path(home);
        let old_receipt = std::fs::read(&receipt).unwrap();

        let candidate = home.join(".mlstack/venvs/candidate");
        std::fs::create_dir_all(candidate.join("bin")).unwrap();
        let entrypoint = candidate.join("bin/ft");
        std::fs::write(&entrypoint, "#!/bin/sh\nexit 19\n").unwrap();
        std::fs::set_permissions(&entrypoint, std::fs::Permissions::from_mode(0o755)).unwrap();
        let cmd = freetoken_candidate_help_command(&candidate, home);
        let output = Command::new(cmd.program).args(cmd.args).output().unwrap();
        assert!(
            !output.status.success(),
            "failing --help unexpectedly passed"
        );
        assert_eq!(std::fs::read(&launcher).unwrap(), launcher_bytes);
        assert_eq!(std::fs::read(&receipt).unwrap(), old_receipt);
        assert_eq!(std::fs::read(old_venv.join("sentinel")).ok(), None);

        // A regular but non-executable `ft` file must not satisfy candidate
        // verification merely because Path::is_file() returns true.
        std::fs::write(&entrypoint, "plain non-executable file").unwrap();
        let cmd = freetoken_candidate_help_command(&candidate, home);
        let output = Command::new(cmd.program).args(cmd.args).output().unwrap();
        assert!(
            !output.status.success(),
            "non-executable --help unexpectedly passed"
        );
        assert_eq!(std::fs::read(&launcher).unwrap(), launcher_bytes);
        assert_eq!(std::fs::read(&receipt).unwrap(), old_receipt);

        // Missing target is not conflated with a regular but non-executable
        // file: the exact-entrypoint invocation must fail in either case.
        std::fs::remove_file(&entrypoint).unwrap();
        let cmd = freetoken_candidate_help_command(&candidate, home);
        let output = Command::new(cmd.program).args(cmd.args).output().unwrap();
        assert!(
            !output.status.success(),
            "missing --help target unexpectedly passed"
        );
        assert_eq!(std::fs::read(&launcher).unwrap(), launcher_bytes);
        assert_eq!(std::fs::read(&receipt).unwrap(), old_receipt);
    }

    #[test]
    fn failed_generation_receipt_publish_preserves_previous_active_pair() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let old_venv = home.join(".mlstack/venvs/old");
        let old_clone = home.join(".mlstack/old-clone");
        publish_freetoken_generation(home, &old_venv, &old_clone, "old").unwrap();
        let collision = home.join(".mlstack/.freetoken-active-blocked.tmp");
        std::fs::write(&collision, "leave me").unwrap();
        let new_venv = home.join(".mlstack/venvs/candidate");
        let new_clone = home.join(".mlstack/candidate-clone");
        assert!(publish_freetoken_generation(home, &new_venv, &new_clone, "blocked").is_err());
        assert_eq!(
            freetoken_active_generation(home),
            Some((old_venv, old_clone))
        );
        assert_eq!(std::fs::read_to_string(collision).unwrap(), "leave me");
    }

    fn config() -> FreetokenConfig {
        FreetokenConfig {
            python_bin: "/home/test/.mlstack/global/bin/python".to_string(),
            ..Default::default()
        }
    }

    /// VAL-INSTALL-050: dedicated venv under ~/.mlstack/venvs, separate from
    /// the shared global env.
    #[test]
    fn test_venv_layout() {
        let home = dirs_home();
        let inst = FreetokenInstaller::new(config());
        let venv = inst.config.venv_dir();
        // HOME-dependent on purpose (stack layout convention); assert the
        // structure RELATIVE to this home, not an absolute path.
        assert_eq!(venv, freetoken_default_venv_dir(&home), "{venv:?}");
        // R26: the old assertion was `!venv.contains("/global")`, which fails
        // spuriously whenever the HOME ITSELF contains "global"
        // (/home/globaluser -> /.mlstack/venvs/freetoken contains "/global").
        // Compare against the shared global env by PATH, so the shared env is
        // still rejected no matter what the home is called.
        assert_ne!(
            venv,
            home.join(".mlstack").join("global"),
            "must NOT be the shared global env"
        );
        assert!(inst
            .config
            .venv_python()
            .to_string_lossy()
            .ends_with("venvs/freetoken/bin/python"));
        assert!(inst
            .config
            .clone_dir()
            .to_string_lossy()
            .ends_with("/.mlstack/freetoken"));
    }

    /// VAL-INSTALL-051: clone from the ROCm fork, pinned to feature/rocm.
    #[test]
    fn test_git_clone_command() {
        let inst = FreetokenInstaller::new(config());
        let cmd = inst.build_git_clone_command();
        assert_eq!(cmd.program, "git");
        assert!(cmd.args.contains(&"--branch".to_string()));
        let branch_idx = cmd.args.iter().position(|a| a == "--branch").unwrap();
        assert_eq!(cmd.args[branch_idx + 1], "feature/rocm");
        assert!(cmd
            .args
            .contains(&"https://github.com/scooter-lacroix/FreeToken.git".to_string()));
    }

    /// VAL-INSTALL-052: self-install is --no-deps; the curated dep list
    /// contains no CUDA/NVIDIA artifacts.
    #[test]
    fn test_dep_closure_is_cuda_free() {
        let inst = FreetokenInstaller::new(config());

        let pip_cmd = inst.build_pip_install_command("gfx1100", "11.0.0");
        assert!(pip_cmd.args.contains(&"--no-deps".to_string()));
        assert!(pip_cmd.working_dir.is_some());

        for dep in FREETOKEN_DEPS {
            let d = dep.to_lowercase();
            assert!(!d.starts_with("nvidia-"), "CUDA dep in curated list: {dep}");
            assert!(
                !d.contains("+cu"),
                "CUDA wheel marker in curated list: {dep}"
            );
            assert!(
                !d.contains("sglang"),
                "sgl extra leaked into curated list: {dep}"
            );
            assert!(
                !d.contains("flashinfer"),
                "fi extra leaked into curated list: {dep}"
            );
        }
    }

    #[test]
    fn runtime_build_inputs_use_selected_rocm_and_omit_unverified_hsa() {
        let inst = FreetokenInstaller::new(config());
        let env = inst.build_env_for_runtime("gfx1030", None, "/home/test/.mlstack/rocm/7.14.1");
        let get = |key: &str| env.iter().find(|(name, _)| name == key).map(|(_, value)| value.as_str());
        assert_eq!(get("GPU_ARCH"), Some("gfx1030"));
        assert_eq!(get("ROCM_PATH"), Some("/home/test/.mlstack/rocm/7.14.1"));
        assert_eq!(get("ROCM_HOME"), Some("/home/test/.mlstack/rocm/7.14.1"));
        assert_eq!(get("HSA_OVERRIDE_GFX_VERSION"), None);
        assert_eq!(get("PYTHONPATH"), Some(""));
    }

    /// VAL-INSTALL-053: dependency closure declares pytorch + rocm.
    #[test]
    fn test_dependencies() {
        let inst = FreetokenInstaller::new(config());
        assert_eq!(inst.dependencies(), &["pytorch", "rocm"]);
    }

    /// VAL-INSTALL-054: smoke test asserts HIP torch, triton backend,
    /// pinned identity and the LRU kernel; wrapped in timeout.
    #[test]
    fn test_smoke_test_command() {
        let inst = FreetokenInstaller::new(config());
        let cmd = inst.build_smoke_test_command_for(Some("1"));
        assert_eq!(cmd.program, "timeout");
        assert_eq!(cmd.args[0], "--kill-after=15");
        assert_eq!(cmd.args[1], "480");
        let script = &cmd.args[cmd.args.len() - 1];
        assert!(script.contains("torch.version.hip"));
        assert!(script.contains("\"triton\""));
        assert!(script.contains("host_ptr_identity"));
        assert!(script.contains("ensure_experts"));
        // PYTHONPATH sanitized in the smoke env
        assert!(cmd
            .env
            .iter()
            .any(|(k, v)| k == "PYTHONPATH" && v.is_empty()));
    }

    /// Launcher shim: sanitized PYTHONPATH, venv ft entry point.
    #[test]
    fn test_launcher_script() {
        let inst = FreetokenInstaller::new(config());
        let script = inst.launcher_script();
        assert!(script.contains("onnxruntime_build"));
        assert!(!script.contains("unset MLSTACK_RCCL"));
        assert!(script.contains("$FT_VENV/bin/ft"));
        assert!(script.contains("$HOME/.mlstack/freetoken-active"));
    }

    /// R16: a venv path containing a space must reach `exec` as ONE word, and
    /// `"$@"` must stay a separate word (argv forwarded verbatim).
    #[test]
    fn test_launcher_quotes_the_entry_point() {
        let quoted_config = FreetokenConfig {
            python_bin: "/home/test/.mlstack/global/bin/python".to_string(),
            venv_dir: Some(PathBuf::from("/home/ML User/.mlstack/venvs/freetoken")),
            ..Default::default()
        };
        let script = FreetokenInstaller::new(quoted_config).launcher_script();
        // `&&` the argv: the header COMMENT also contains "exec ".
        assert!(script.contains("exec \"$FT_VENV/bin/ft\" \"$@\""));
        // Absolute paths containing spaces live in the receipt and are read as
        // one line by the dispatcher, never shell-interpolated into code.
        let plain_inst = FreetokenInstaller::new(config());
        let plain = plain_inst.launcher_script();
        assert!(plain.contains("exec \"$FT_VENV/bin/ft\" \"$@\""));
    }

    #[cfg(unix)]
    #[test]
    fn launcher_receipt_parser_requires_exactly_two_nonempty_lines() {
        use std::os::unix::fs::PermissionsExt;

        let home = tempfile::tempdir().unwrap();
        let mlstack = home.path().join(".mlstack");
        std::fs::create_dir_all(&mlstack).unwrap();
        let launcher = mlstack.join("launcher");
        std::fs::write(
            &launcher,
            FreetokenInstaller::new(config()).launcher_script(),
        )
        .unwrap();
        std::fs::set_permissions(&launcher, std::fs::Permissions::from_mode(0o755)).unwrap();
        let venv = home.path().join("generation with spaces/venv");
        let entrypoint = venv.join("bin/ft");
        std::fs::create_dir_all(entrypoint.parent().unwrap()).unwrap();
        let marker = home.path().join("args");
        std::fs::write(
            &entrypoint,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\n",
                marker.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&entrypoint, std::fs::Permissions::from_mode(0o755)).unwrap();
        let receipt = mlstack.join("freetoken-active");

        for malformed in [
            format!("{}\n", venv.display()),
            format!("{}\n\n", venv.display()),
            format!("{}\n/clone\nextra\n", venv.display()),
            format!("{}\n/clone\nextra", venv.display()),
            format!("{}\n/clone\r\n", venv.display()),
        ] {
            std::fs::write(&receipt, malformed).unwrap();
            let output = Command::new(&launcher)
                .env("HOME", home.path())
                .arg("--version")
                .output()
                .unwrap();
            assert!(!output.status.success(), "malformed receipt dispatched");
        }
        assert!(!marker.exists());

        std::fs::write(&receipt, format!("{}\n/clone\n", venv.display())).unwrap();
        let output = Command::new(&launcher)
            .env("HOME", home.path())
            .arg("--version")
            .output()
            .unwrap();
        assert!(output.status.success(), "valid receipt should dispatch");
        assert_eq!(std::fs::read_to_string(marker).unwrap(), "--version\n");
    }

    /// R16/R17: run the generated launcher for real. `ft` is a stub that
    /// reports its argv and the PYTHONPATH it was handed, which is exactly the
    /// two things the shim exists to get right.
    #[cfg(unix)]
    #[test]
    fn test_launcher_runs_with_a_space_in_home() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("ML User");
        let venv_bin = home.join(".mlstack/venvs/freetoken/bin");
        std::fs::create_dir_all(&venv_bin).expect("venv bin");
        let ft = venv_bin.join("ft");
        std::fs::write(&ft, "#!/bin/sh\nprintf '%s|' \"$PYTHONPATH\" \"$@\"\n").expect("write ft");
        std::fs::set_permissions(&ft, std::fs::Permissions::from_mode(0o755)).expect("chmod ft");
        publish_freetoken_generation(
            &home,
            &home.join(".mlstack/venvs/freetoken"),
            &home.join(".mlstack/freetoken"),
            "test",
        )
        .unwrap();

        let inst = FreetokenInstaller::new(FreetokenConfig {
            python_bin: "/home/test/.mlstack/global/bin/python".to_string(),
            venv_dir: Some(home.join(".mlstack/venvs/freetoken")),
            ..Default::default()
        });
        let launcher = dir.path().join("ft-launcher");
        std::fs::write(&launcher, inst.launcher_script()).expect("write launcher");

        let output = std::process::Command::new("/bin/sh")
            .arg(&launcher)
            .arg("serve")
            .arg("--flag")
            .env("HOME", &home)
            .env("PYTHONPATH", "/keep/a")
            .output()
            .expect("run launcher");
        assert!(
            output.status.success(),
            "launcher failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        // argv forwarded as separate words; PYTHONPATH still carries the
        // ':'-split entry (the split/rebuild path must not mangle it).
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "/keep/a|serve|--flag|"
        );
    }

    /// R17: the multi-entry split, executed for real against the ONNX entry the
    /// script derives from `$HOME` (so the fixture and the script cannot drift).
    #[cfg(unix)]
    #[test]
    fn test_launcher_pythonpath_split_keeps_order_and_drops_only_onnx() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("home");
        let venv_bin = home.join(".mlstack/venvs/freetoken/bin");
        std::fs::create_dir_all(&venv_bin).expect("venv bin");
        let ft = venv_bin.join("ft");
        std::fs::write(&ft, "#!/bin/sh\nprintf '%s\\n' \"$PYTHONPATH\"\n").expect("write ft");
        std::fs::set_permissions(&ft, std::fs::Permissions::from_mode(0o755)).expect("chmod ft");
        publish_freetoken_generation(
            &home,
            &home.join(".mlstack/venvs/freetoken"),
            &home.join(".mlstack/freetoken"),
            "test",
        )
        .unwrap();
        let launcher = dir.path().join("ft-launcher");
        std::fs::write(
            &launcher,
            FreetokenInstaller::new(FreetokenConfig {
                python_bin: "/home/test/.mlstack/global/bin/python".to_string(),
                venv_dir: Some(home.join(".mlstack/venvs/freetoken")),
                ..Default::default()
            })
            .launcher_script(),
        )
        .expect("write launcher");

        // A '*' that WOULD expand in the temp cwd must survive as a literal.
        let star_dir = dir.path().join("star");
        std::fs::create_dir_all(&star_dir).expect("star dir");
        std::fs::write(star_dir.join("globbed"), "").expect("star file");
        let onnx = home
            .join(ONNX_BUILD_DIR_SUFFIX)
            .to_string_lossy()
            .into_owned();
        let star_path = format!("{}/../star/globbed*", star_dir.display());
        let cases = [
            (format!("{onnx}:/keep/b"), "/keep/b".to_string()),
            (
                format!("/keep/a:{onnx}:/keep/b"),
                "/keep/a:/keep/b".to_string(),
            ),
            ("/keep/a:/keep/b".to_string(), "/keep/a:/keep/b".to_string()),
            (format!("/keep/a:{onnx}"), "/keep/a".to_string()),
            (format!(":{onnx}::/keep/b:"), "/keep/b".to_string()),
            (onnx.clone(), String::new()),
            // A real '*' next to a matching file: without `set -f` the split
            // would hand the entry point the EXPANDED name.
            (
                format!("{star_path}:/keep/b"),
                format!("{star_path}:/keep/b"),
            ),
        ];
        for (pythonpath, want) in cases {
            let output = std::process::Command::new("/bin/sh")
                .arg(&launcher)
                .current_dir(&star_dir)
                .env("HOME", &home)
                .env("PYTHONPATH", &pythonpath)
                .output()
                .expect("run launcher");
            assert!(
                output.status.success(),
                "launcher failed for {pythonpath:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&output.stdout).trim_end_matches('\n'),
                want,
                "PYTHONPATH {pythonpath:?}"
            );
        }
    }

    /// R18: the smoke env carries the SUPPLIED discrete mask; no physical 0.
    #[test]
    fn test_smoke_test_uses_the_supplied_mask() {
        let inst = FreetokenInstaller::new(config());
        let env_of = |mask: Option<&str>| {
            inst.build_smoke_test_command_for(mask)
                .env
                .into_iter()
                .collect::<std::collections::HashMap<_, _>>()
        };

        // Single-device ORDINAL mask: ROCr keeps the physical ordinal, but HIP
        // and CUDA get the post-ROCr VISIBLE SLOT (0), not the ordinal. ROCr has
        // already narrowed the visible set to one card, so that card is slot 0
        // to every later layer; re-stating `1` asked HIP for a card ROCr had
        // filtered out and hid the device the smoke test just selected.
        let rocr = env_of(Some("1"));
        assert_eq!(
            rocr.get("ROCR_VISIBLE_DEVICES").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            rocr.get("HIP_VISIBLE_DEVICES").map(String::as_str),
            Some("0")
        );
        assert_eq!(
            rocr.get("CUDA_VISIBLE_DEVICES").map(String::as_str),
            Some("0")
        );

        // Multi-device mask narrows to its FIRST ordinal — a device the mask
        // exposes, never a raw physical 0 — and again HIP/CUDA see slot 0.
        let multi = env_of(Some("1,2"));
        assert_eq!(
            multi.get("ROCR_VISIBLE_DEVICES").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            multi.get("HIP_VISIBLE_DEVICES").map(String::as_str),
            Some("0")
        );

        // A UUID names a card IDENTITY rather than a position, so it is not
        // subject to ROCr renumbering and passes through verbatim at every
        // layer.
        let uuid = env_of(Some("GPU-aaaa,GPU-bbbb"));
        assert_eq!(
            uuid.get("ROCR_VISIBLE_DEVICES").map(String::as_str),
            Some("GPU-aaaa")
        );
        assert_eq!(
            uuid.get("HIP_VISIBLE_DEVICES").map(String::as_str),
            Some("GPU-aaaa")
        );

        // Nothing discrete exposed: NO override at all, not a fabricated 0.
        let none = env_of(None);
        assert!(!none.contains_key("ROCR_VISIBLE_DEVICES"), "{none:?}");
        assert!(!none.contains_key("HIP_VISIBLE_DEVICES"), "{none:?}");
        assert!(!env_of(Some("   ")).contains_key("ROCR_VISIBLE_DEVICES"));

        let inherited = vec![
            ("ROCR_VISIBLE_DEVICES".into(), String::new()),
            ("HIP_VISIBLE_DEVICES".into(), "1".into()),
        ];
        let explicit = smoke_test_device_env_with_inherited(Some("0,1"), &inherited, true)
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>();
        assert_eq!(
            explicit.get("ROCR_VISIBLE_DEVICES").map(String::as_str),
            Some("")
        );
        assert_eq!(
            explicit.get("HIP_VISIBLE_DEVICES").map(String::as_str),
            Some("1")
        );
        assert!(
            !explicit.contains_key("CUDA_VISIBLE_DEVICES"),
            "do not synthesize a missing layer"
        );

        // The no-argument builder — what the installer calls — derives the same
        // thing from the operator env; it never emits a bare physical 0.
        let derived = inst.build_smoke_test_command();
        assert_eq!(derived.program, "timeout");
        assert!(derived
            .env
            .iter()
            .any(|(k, v)| k == "PYTHONPATH" && v.is_empty()));
    }

    /// R19: the torch step isolates itself from inherited index config and
    /// PROVES the wheel is HIP before the rest of the install runs.
    #[test]
    fn test_torch_install_is_isolated_and_verifies_hip() {
        let inst = FreetokenInstaller::new(config());
        let cmd = inst.build_torch_install_command();
        assert_eq!(
            cmd.program, "bash",
            "verification must be chained, not a 2nd command"
        );
        let script = &cmd.args[cmd.args.len() - 1];

        // Isolation: pip must not read config files or PIP_* index vars, and a
        // cached wheel must not be replayed.
        assert!(script.contains("--isolated"), "{script}");
        assert!(script.contains("--no-cache-dir"), "{script}");
        // Both index flags restated explicitly, pinned at the ROCm index.
        let index = inst.config.torch_index_url();
        assert!(index.contains("download.pytorch.org/whl/rocm"));
        assert_eq!(
            script.matches(&index).count(),
            2,
            "primary + extra restated: {script}"
        );
        assert!(!index.contains("cu1"));

        // HIP verification gates the sequence (`&&`), not a subsequent step.
        let verify_at = script.find("torch.version.hip").expect("HIP check present");
        assert!(
            script[verify_at..].contains("sys.exit"),
            "a missing hip version must fail: {script}"
        );
        assert!(
            script.find("&&").expect("chained") < verify_at,
            "verification must run after the install: {script}"
        );
        // PIP_CONFIG_FILE neutralised in the command env as well.
        assert!(cmd
            .env
            .iter()
            .any(|(k, v)| k == "PIP_CONFIG_FILE" && v == "/dev/null"));
    }

    /// R22: one resolver, override-first, `home` as the canonical fallback.
    #[test]
    fn test_freetoken_venv_resolver_honours_the_override() {
        let home = PathBuf::from("/home/host");
        // No override: the canonical layout under the SUPPLIED home.
        assert_eq!(
            freetoken_venv_dir_for(None, &home),
            home.join(".mlstack").join("venvs").join("freetoken")
        );
        // A blank/absent override must not win over the canonical layout.
        assert_eq!(
            freetoken_venv_dir_for(Some("   "), &home),
            freetoken_default_venv_dir(&home)
        );
        // Override: the interpreter's venv root, so the builders and the
        // registry/status probes agree on where FreeToken actually lives.
        assert_eq!(
            freetoken_venv_dir_for(Some("/opt/ft/venv/bin/python"), &home),
            PathBuf::from("/opt/ft/venv")
        );
        // Ugly but legal: the intermediate dir is not assumed to be `bin`.
        assert_eq!(
            freetoken_venv_dir_for(Some("/opt/ft/venv/posix/python"), &home),
            PathBuf::from("/opt/ft/venv")
        );

        // R24: the registry `location` is the DEDICATED VENV, never the shared
        // env `install_target_location()` reports — FreeToken is not installed
        // there at all. (installer.rs must record this for the freetoken id.)
        assert_eq!(
            freetoken_install_location(&home),
            home.join(".mlstack/venvs/freetoken").to_string_lossy()
        );
    }

    /// R21: a launcher whose TARGET is missing is not an install receipt.
    #[cfg(unix)]
    #[test]
    fn test_launcher_receipt_requires_the_venv_it_points_at() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let venv_python = freetoken_venv_python_in(&freetoken_default_venv_dir(&home));

        // Nothing at all.
        assert!(!launcher_receipt_present(&home));

        // The launcher alone: exactly the contradictory state the registry used
        // to read as "installed" while component_status said not installed.
        std::fs::create_dir_all(home.join(".mlstack/bin")).expect("bin dir");
        let launcher_target = freetoken_default_venv_dir(&home).join("bin/ft");
        std::fs::write(
            freetoken_launcher_path(&home),
            format!(
                "#!/bin/sh\nexec {} \"$@\"\n",
                shell_quote(&launcher_target.to_string_lossy())
            ),
        )
        .expect("launcher");
        std::fs::set_permissions(
            freetoken_launcher_path(&home),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        assert!(
            !launcher_receipt_present(&home),
            "launcher without its venv is not a receipt"
        );

        // The venv alone (broken launch path, but the install is intact).
        std::fs::create_dir_all(venv_python.parent().unwrap()).expect("venv bin");
        std::fs::write(&venv_python, "").expect("venv python");
        std::fs::set_permissions(&venv_python, std::fs::Permissions::from_mode(0o755)).unwrap();
        let entrypoint = venv_python.parent().unwrap().join("ft");
        std::fs::write(&entrypoint, "#!/bin/sh\n").expect("ft entry point");
        std::fs::set_permissions(entrypoint, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(launcher_receipt_present(&home));

        std::fs::set_permissions(
            freetoken_launcher_path(&home),
            std::fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        assert!(!launcher_receipt_present(&home), "non-executable launcher is not ready");
        std::fs::set_permissions(
            freetoken_launcher_path(&home),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        std::fs::set_permissions(
            venv_python.parent().unwrap().join("ft"),
            std::fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        assert!(!launcher_receipt_present(&home), "non-executable entry point is not ready");

        // Back to launcher-only.
        std::fs::remove_dir_all(home.join(".mlstack/venvs")).expect("remove venv");
        assert!(!launcher_receipt_present(&home));
    }

    /// flashlib installs --no-deps (its CUDA-target metadata would violate
    /// the No-CUDA tenet; the slot_cache path is pure Triton + lazy).
    #[test]
    fn test_flashlib_no_deps() {
        let inst = FreetokenInstaller::new(config());
        let cmd = inst.build_flashlib_install_command();
        assert!(cmd.args.contains(&"--no-deps".to_string()));
        assert!(cmd.args.contains(&"flashlib==0.3.0".to_string()));
    }

    /// Build output scanning rejects known failure patterns.
    #[test]
    fn test_check_build_output() {
        let inst = FreetokenInstaller::new(config());
        assert!(inst.check_build_output("ok build").is_ok());
        assert!(inst
            .check_build_output("RuntimeError: Error building extension")
            .is_err());
    }

    /// venv creation prefers uv (managed-python correctness) and falls back.
    #[test]
    fn test_venv_create_variants() {
        let inst = FreetokenInstaller::new(config());
        let uv_cmd = inst.build_venv_create_command(true);
        assert_eq!(uv_cmd.program, "uv");
        assert!(
            uv_cmd.args.contains(&"--seed".to_string()),
            "pip must be seeded"
        );
        assert!(uv_cmd.args.contains(&"--python".to_string()));
        let plain_cmd = inst.build_venv_create_command(false);
        assert!(plain_cmd.program.contains("python"));
        assert!(plain_cmd.args.contains(&"-m".to_string()));
    }

    /// The force-reinstall path deletes the venv too, so it must apply the SAME
    /// ownership rule as uninstall. It used to delete `inst.config.venv_dir()`
    /// unconditionally: with a `FREETOKEN_VENV_PYTHON` override at
    /// `~/.local/bin/python` the grandparent is `~/.local`, so `--force` wiped
    /// the operator's whole tree before the install even started.
    ///
    /// This pins the rule both callers now share, across the exact override
    /// shapes that resolve outside the managed root.
    #[test]
    fn force_reinstall_refuses_venv_outside_managed_root() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();

        // A uv alias: grandparent is ~/.local, well outside ~/.mlstack.
        let local_bin = home.join(".local/bin");
        std::fs::create_dir_all(&local_bin).unwrap();
        std::fs::write(local_bin.join("python"), "").unwrap();
        let alias_venv = freetoken_venv_from_interpreter(&local_bin.join("python"));
        assert_eq!(alias_venv, home.join(".local"));

        let reason = freetoken_venv_removal_refusal(home, &alias_venv)
            .expect("force reinstall must refuse a venv outside the managed root");
        assert!(
            reason.contains("not strictly inside the managed root"),
            "the refusal must name the ownership gate: {reason}"
        );

        // The managed root itself is not a venv target even with pyvenv.cfg.
        let managed_root = home.join(".mlstack");
        std::fs::create_dir_all(&managed_root).unwrap();
        std::fs::write(managed_root.join("pyvenv.cfg"), "").unwrap();
        assert!(
            freetoken_venv_removal_refusal(home, &managed_root).is_some(),
            "the managed root itself must never be a removal target"
        );

        // Traversal is rejected before the (lexical) prefix test can pass.
        let escaped = home.join(".mlstack/../.local/venv");
        std::fs::create_dir_all(&escaped).unwrap();
        std::fs::write(escaped.join("pyvenv.cfg"), "").unwrap();
        let reason = freetoken_venv_removal_refusal(home, &escaped)
            .expect("'..' must never authorise a recursive delete");
        assert!(
            reason.contains("'..' traversal"),
            "the refusal must name the traversal: {reason}"
        );

        // A real managed venv IS removable — otherwise the guard would break
        // force reinstall instead of protecting it.
        let real_venv = freetoken_default_venv_dir(home);
        std::fs::create_dir_all(&real_venv).unwrap();
        std::fs::write(real_venv.join("pyvenv.cfg"), "").unwrap();
        assert_eq!(
            freetoken_venv_removal_refusal(home, &real_venv),
            None,
            "the canonical managed venv must stay removable"
        );

        // SYMLINKED ANCESTOR (P1): `.mlstack/alias -> ~/.local` makes the
        // lexical prefix test pass for a directory that physically lives
        // outside the root. `remove_dir_all` follows it — reproduced:
        // `rm -rf .mlstack/alias/unrelated-venv` deleted the external venv,
        // and `symlink_metadata` on the target sees only the final component
        // (a real directory), so it does not catch this either. The resolved
        // containment check must refuse.
        #[cfg(unix)]
        {
            let external = home.join(".local/unrelated-venv");
            std::fs::create_dir_all(&external).unwrap();
            std::fs::write(external.join("pyvenv.cfg"), "").unwrap();
            std::fs::write(external.join("data.txt"), "precious").unwrap();
            let alias = home.join(".mlstack/alias");
            std::os::unix::fs::symlink(home.join(".local"), &alias).unwrap();
            let through_alias = alias.join("unrelated-venv");

            // Lexically the alias path IS inside the root...
            assert!(
                through_alias.starts_with(home.join(".mlstack")),
                "precondition: the alias path must pass the LEXICAL prefix test"
            );
            // ...and it IS a real directory with pyvenv.cfg, so every earlier
            // gate passes...
            assert!(through_alias.join("pyvenv.cfg").is_file());
            // ...so only the resolved-containment gate can refuse it.
            let reason = freetoken_venv_removal_refusal(home, &through_alias)
                .expect("a symlinked ancestor outside the root must be refused");
            assert!(
                reason.contains("ownership receipt") || reason.contains("symlinked ancestor"),
                "the refusal must name the ownership/containment gate: {reason}"
            );
            assert!(
                external.exists(),
                "the external venv must be untouched — this test never deletes"
            );
        }
    }

    #[test]
    fn free_token_override_needs_an_exact_install_receipt_for_removal() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let custom = home.join(".mlstack/venvs/custom-ft");
        std::fs::create_dir_all(&custom).unwrap();
        std::fs::write(custom.join("pyvenv.cfg"), "home = python\n").unwrap();
        assert!(freetoken_venv_removal_refusal(home, &custom).is_some());
        assert!(
            freetoken_venv_removal_refusal_with_receipt(home, &custom, Some(&custom)).is_none()
        );
        let unrelated = home.join(".mlstack/venvs/other");
        assert!(
            freetoken_venv_removal_refusal_with_receipt(home, &unrelated, Some(&custom)).is_some()
        );
    }
}
