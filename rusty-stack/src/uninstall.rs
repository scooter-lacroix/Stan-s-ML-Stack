//! Uninstall orchestrator — removes the Rusty-managed ML stack so a clean
//! reinstall is possible without manual purging.
//!
//! # Tenet (v0.3.0 remediation)
//!
//! "Reinstall functionality is currently broken and DOES NOT WORK. Rusty
//! uninstall AND force-reinstall options MUST be fully functional across shells
//! (fish, bash, zsh) AND across OS's (cross Linux distributions)."
//!
//! This module existed in v0.2.0 as dead primitives (`PackageManager::purge`,
//! `purge_component_packages`) that were never wired into a user-facing flow.
//! It is now a real `uninstall_stack()` reachable via `rusty uninstall`.
//!
//! # What it removes
//!
//! 1. Python ML packages (pip) installed by Rusty components.
//! 2. ROCm/amdgpu system packages via the detected package manager (apt/dnf/
//!    pacman/zypper) — cross-distro; skipped with `--keep-rocm`.
//! 3. `/opt/rocm` (sudo) — skipped with `--keep-rocm`.
//! 4. The env files Rusty wrote (`~/.mlstack_env`, the fish `conf.d` file) and
//!    the legacy `source ~/.mlstack_env` lines from `~/.bashrc` / `~/.zshrc` /
//!    `~/.config/fish/config.fish` (cross-shell).
//! 5. The installed-component registry (`~/.mlstack/installed.json`).
//!
//! Sudo steps shell out to `sudo` (the user authenticates); they are skipped
//! (with a warning) if not root and sudo is unavailable, so the command never
//! stalls on a hidden prompt.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::core::registry::{InstalledComponent, InstalledComponentRegistry};
use crate::installers::components::freetoken;
use crate::platform::environment::{
    command_on_path, mlstack_global_dir, resolve_user_home,
};

/// ROCm/amdgpu system-package name candidates tried across distros. The package
/// manager ignores names that aren't installed.
const ROCM_SYSTEM_PACKAGES: &[&str] = &[
    "rocm-hip-sdk",
    "rocm-opencl-sdk",
    "rocm-core",
    "rocm-dev",
    "rocm-opencl-runtime",
    "amdgpu",
    "amdgpu-dkms",
];

/// Options for [`uninstall_stack`].
#[derive(Debug, Clone, Default)]
pub struct UninstallOptions {
    /// Keep ROCm/amdgpu system packages and `/opt/rocm` (only remove Python +
    /// env/registry). Useful when reinstalling just the Python stack.
    pub keep_rocm: bool,
    /// Skip the interactive confirmation prompt.
    pub yes: bool,
    /// Also remove the `~/.mlstack/` data root (logs, cache, global venv).
    /// Off by default — preserves logs/diagnostics across reinstalls.
    pub purge_mlstack_dir: bool,
    /// Optional sudo password for the privileged steps (system-package purge,
    /// `/opt/rocm` removal). When set, privileged commands run via `sudo -A`
    /// with an askpass helper so they work without a TTY or cached credentials
    /// (which `sudo -n` cannot). When unset, falls back to `sudo -n`.
    pub sudo_password: Option<String>,
}

/// A summary of what uninstall did.
#[derive(Debug, Clone, Default)]
pub struct UninstallReport {
    pub pip_uninstall_attempted: Vec<String>,
    pub system_packages_purged: bool,
    pub opt_rocm_removed: bool,
    pub env_files_removed: Vec<String>,
    pub sourcing_lines_stripped: Vec<String>,
    pub registry_cleared: bool,
    pub warnings: Vec<String>,
}

impl UninstallReport {
    fn note(&mut self, msg: impl Into<String>) {
        self.warnings.push(msg.into());
    }
}

/// An absent default is safe only when the managed path is genuinely absent.
/// Never turn a substituted directory or an inspection failure into absence.
fn managed_directory_exists(path: &Path, inspected: std::io::Result<std::fs::Metadata>) -> anyhow::Result<bool> {
    match inspected {
        Ok(meta) if meta.is_dir() => Ok(true),
        Ok(_) => anyhow::bail!("{} is not a real directory", path.display()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn uninstall_registry(path: &Path) -> anyhow::Result<InstalledComponentRegistry> {
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(InstalledComponentRegistry::default())
        }
        Ok(metadata) if metadata.is_file() => {
            let raw = std::fs::read_to_string(path)?;
            let document: serde_json::Value = serde_json::from_str(&raw)?;
            // Registry loading elsewhere is intentionally permissive, but a
            // damaged document is not proof that recursive deletion is safe.
            anyhow::ensure!(document.get("components").is_some_and(serde_json::Value::is_array),
                "ownership registry has no components array");
            // Parse the original text, not Value: Value collapses duplicate
            // keys and could turn a malformed ledger into an empty ledger.
            Ok(serde_json::from_str(&raw)?)
        }
        Ok(_) => anyhow::bail!("ownership registry is not a regular file"),
        Err(error) => Err(error.into()),
    }
}

fn unrequested_named_envs_absent_or_empty(root: &Path) -> anyhow::Result<bool> {
    let envs = root.join("envs");
    if !managed_directory_exists(&envs, std::fs::symlink_metadata(&envs))? {
        return Ok(true);
    }
    Ok(std::fs::read_dir(envs)?.next().transpose()?.is_none())
}

/// Recheck real paths and the persisted ledger at the deletion boundary, not
/// just the earlier in-memory cleanup verdict. This is not a filesystem lock.
fn revalidate_data_purge(root: &Path, expects_absent_global: bool) -> anyhow::Result<bool> {
    let exists = managed_directory_exists(root, std::fs::symlink_metadata(root))?;
    if exists && expects_absent_global {
        let global = root.join("global");
        anyhow::ensure!(
            !managed_directory_exists(&global, std::fs::symlink_metadata(&global))?,
            "a global environment appeared during cleanup; preserving it"
        );
        anyhow::ensure!(unrequested_named_envs_absent_or_empty(root)?,
            "managed named environments now exist; preserving them and the data root");
        anyhow::ensure!(uninstall_registry(&root.join("installed.json"))?.is_empty(),
            "ownership receipts now exist; preserving the data root");
    }
    Ok(exists)
}

fn save_uninstall_registry(path: &Path, registry: &InstalledComponentRegistry) -> anyhow::Result<()> {
    let parent = path.parent().ok_or_else(|| anyhow::anyhow!("no registry parent"))?;
    let staged = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer_pretty(staged.as_file(), registry)?;
    staged.persist(path)?;
    Ok(())
}

/// Uninstall the Rusty-managed ML stack.
///
/// See the module docs for what is removed. Never panics; sudo steps degrade
/// gracefully when not root and sudo is unavailable.
pub fn uninstall_stack(opts: &UninstallOptions) -> anyhow::Result<UninstallReport> {
    uninstall_stack_with_host_cleanup(opts, purge_system_rocm)
}

fn uninstall_stack_with_host_cleanup(
    opts: &UninstallOptions,
    cleanup_host: impl FnOnce(&UninstallOptions, &mut UninstallReport),
) -> anyhow::Result<UninstallReport> {
    let mut report = UninstallReport::default();
    let home = resolve_user_home();

    if !opts.yes {
        // Caller (CLI) is expected to confirm; this is the non-interactive guard.
        eprintln!(
            "[uninstall] Proceeding (use --yes to skip this notice). keep_rocm={}, purge_dir={}",
            opts.keep_rocm, opts.purge_mlstack_dir
        );
    }

    // A named env is an explicit ownership boundary. Do not let a scoped
    // uninstall fall through to a discovered system interpreter, ROCm package
    // manager, shared shell files, FreeToken's home-wide launcher, or the
    // registry records belonging to other environments.
    if let Some(selector) = std::env::var_os("MLSTACK_ENV_NAME") {
        let Some(name) = selector.to_str()
            .and_then(crate::platform::environment::validated_named_env_name)
        else {
            report.note("invalid MLSTACK_ENV_NAME; refusing scoped uninstall outside the managed named-environment root");
            return Ok(report);
        };
        let Some((location, python)) =
            crate::platform::environment::managed_named_env_python(name)
        else {
            report.note("selected named environment is missing, symlinked, outside the managed env root, or does not resolve as its own Python venv; refusing scoped uninstall");
            return Ok(report);
        };
        uninstall_named_environment(&python, &location, &mut report);
        return Ok(report);
    }

    // A prior receipt is not enough if the current interpreter no longer
    // belongs to its recorded venv. Refuse an explicit invalid target or a
    // substituted global path before touching any Python or host state.
    let explicit = std::env::var_os("MLSTACK_PYTHON_BIN");
    let selection = (|| -> anyhow::Result<_> {
        let home = std::fs::canonicalize(&home)?;
        anyhow::ensure!(home.is_dir(), "user home is not a directory");
        let root = home.join(".mlstack");
        let root_exists = managed_directory_exists(&root, std::fs::symlink_metadata(&root))?;
        let global = root.join("global");
        let requested = if let Some(value) = explicit.as_ref() {
            let value = value.to_str().ok_or_else(|| anyhow::anyhow!("explicit Python path is not UTF-8"))?;
            anyhow::ensure!(!value.trim().is_empty(), "explicit Python path is empty");
            Some(PathBuf::from(value.trim()))
        } else if root_exists && managed_directory_exists(&global, std::fs::symlink_metadata(&global))? {
            Some(global.join("bin/python"))
        } else {
            None
        };
        let target = requested.map(|python| {
            let location = crate::platform::environment::managed_venv_dir_for_python(&python)
                .filter(|location| validate_removal_target(&python, location))
                .ok_or_else(|| anyhow::anyhow!("selected interpreter is not a verified isolated Rusty-managed venv"))?;
            Ok::<_, anyhow::Error>((python, location))
        }).transpose()?;
        Ok((root, global, target))
    })();
    let (root, global, target) = match selection {
        Ok(selection) => selection,
        Err(error) => {
            report.note(format!("could not validate the managed Python target: {error:#}; no cleanup was performed and ownership receipts were retained"));
            return Ok(report);
        }
    };
    if let Some((python, location)) = target.as_ref() {
        if *location != global {
            // A valid explicit named interpreter only authorizes its own scope.
            uninstall_named_environment(python, location, &mut report);
            return Ok(report);
        }
    }
    let receipt_path = root.join("installed.json");
    let registry = match uninstall_registry(&receipt_path) {
        Ok(registry) => registry,
        Err(error) => {
            report.note(format!("could not verify ownership receipts at {}: {error:#}; no cleanup was performed", receipt_path.display()));
            return Ok(report);
        }
    };
    let pip_cleanup = if let Some((python, location)) = target.as_ref() {
        uninstall_registered_packages(python, &location.to_string_lossy(), &registry, &mut report)
    } else {
        // No default venv was requested or found. This is a complete no-op, not
        // a pip error; independent FreeToken/SDK receipts still govern cleanup.
        ScopedPythonRemoval { complete: true, ..Default::default() }
    };
    let pip_succeeded = pip_cleanup.complete;

    // 1b. FreeToken's dedicated venv + launcher.
    //
    // Its artifacts are NOT pip packages in the shared env: the venv lives at
    // ~/.mlstack/venvs/freetoken and the shim at ~/.mlstack/bin/ft. Removing
    // only the registry entry (step 5) left both behind, so "uninstall" left a
    // runnable FreeToken that the registry no longer knew about. Remove the
    // two managed artifacts; the clone at ~/.mlstack/freetoken, logs and caches
    // are data, not install receipts, and stay unless --purge-mlstack-dir.
    let freetoken_receipt = registry.get("freetoken").map(|entry| entry.location.clone());
    let freetoken_removed = remove_freetoken_artifacts(
        &home,
        freetoken::freetoken_venv_python_override().as_deref(),
        freetoken_receipt.clone().flatten(),
        &mut report,
    );

    if !opts.keep_rocm {
        cleanup_host(opts, &mut report);
    } else {
        println!("[uninstall] --keep-rocm: leaving ROCm system packages and /opt/rocm in place");
    }

    // 4. Env files + shell sourcing lines.
    remove_env_files(&home, &mut report);
    strip_shell_sourcing(&home, &mut report);

    // 5. Registry.
    let mut registry = match managed_directory_exists(&root, std::fs::symlink_metadata(&root))
        .and_then(|_| uninstall_registry(&receipt_path))
    {
        Ok(registry) => registry,
        Err(error) => {
            report.note(format!("could not recheck ownership receipts at {}: {error:#}; refusing the full purge", receipt_path.display()));
            return Ok(report);
        }
    };
    let mut registry_complete = true;
    let sdk_cleanup = if opts.keep_rocm {
        None
    } else {
        let locations: Vec<_> = registry.iter().filter(|record| record.id == "rocm")
            .filter_map(|record| record.location.clone()).collect();
        Some(remove_owned_therock_generations(&home, &locations, &mut report))
    };
    if !registry.is_empty() {
        for (id, location) in &pip_cleanup.removed_receipts {
            registry.remove_at(id, location.as_deref());
        }
        if freetoken_removed {
            // Only clear the FreeToken receipt actually used for cleanup.
            // A fresh receipt at a different path belongs to another install.
            if let Some(location) = freetoken_receipt.as_ref() {
                registry.remove_at("freetoken", location.as_deref());
            }
        }
        if let Some((removed, _)) = sdk_cleanup.as_ref() {
            let path_removed = |location: &str| {
                removed.iter().any(|root| std::path::Path::new(location).starts_with(root))
                    || (report.opt_rocm_removed && std::path::Path::new(location) == std::path::Path::new("/opt/rocm"))
            };
            let removed_receipts: Vec<_> = registry.iter().filter(|record| record.id == "rocm")
                .filter_map(|record| record.location.as_deref().filter(|location| path_removed(location)))
                .map(str::to_owned).collect();
            for location in removed_receipts {
                registry.remove_at("rocm", Some(&location));
            }
        }
        if let Err(e) = save_uninstall_registry(&receipt_path, &registry) {
            registry_complete = false;
            report.note(format!("failed to update installed-component registry: {e}"));
        } else {
            report.registry_cleared = registry.is_empty();
        }
    }

    // Optional: ~/.mlstack data root.
    let sdk_clean = sdk_cleanup.as_ref().is_some_and(|(_, complete)| *complete);
    let named_scope_clear = if opts.purge_mlstack_dir && target.is_none() {
        match unrequested_named_envs_absent_or_empty(&root) {
            Ok(true) => true,
            Ok(false) => {
                report.note("managed named environments exist; preserving them and the data root");
                false
            }
            Err(error) => {
                report.note(format!("could not verify the named-environment directory: {error:#}; preserving the data root"));
                false
            }
        }
    } else {
        true
    };
    let safe_to_purge = pip_succeeded && freetoken_removed && registry_complete && registry.is_empty()
        && sdk_clean && named_scope_clear;
    if opts.purge_mlstack_dir && safe_to_purge {
        match revalidate_data_purge(&root, target.is_none()) {
            Ok(false) => {}
            Err(error) => report.note(format!("could not revalidate managed data root {}: {error:#}; refusing removal", root.display())),
            Ok(true) => match std::fs::remove_dir_all(&root) {
                Ok(()) => report.env_files_removed.push(format!("(dir) {}", root.display())),
                // The absent-global path has no validated interpreter proving
                // a full stack scope. Do not add a privileged deletion path.
                Err(error) if target.is_none() => report.note(format!(
                    "could not remove managed data root {}: {error}; no privileged deletion was attempted",
                    root.display()
                )),
                Err(_) => {
                    // Preserve the existing fallback for a verified global target.
                    let removed = run_privileged(
                        "rm",
                        &["-rf".to_string(), root.to_string_lossy().into_owned()],
                        opts.sudo_password.as_deref(),
                        &mut report,
                    );
                    if removed {
                        report.env_files_removed.push(format!("(dir, sudo) {}", root.display()));
                    }
                }
            }
        }
    }
    if opts.purge_mlstack_dir && !safe_to_purge {
        report.note("skipping --purge-mlstack-dir because --keep-rocm is set, cleanup could not be proven, or environments or receipts remain; preserving state");
    }

    Ok(report)
}

fn purge_system_rocm(opts: &UninstallOptions, report: &mut UninstallReport) {
    // 2. ROCm/amdgpu system packages (cross-distro) unless --keep-rocm.
    // Pre-filter to only the installed packages: apt/pacman exit non-zero
    // if ANY named package in the purge list is absent (e.g. amdgpu-dkms on
    // a partial stack), which would abort the whole purge and leave valid
    // packages (e.g. rocm-core) installed. dnf/yum tolerate missing names,
    // but filtering is harmless there too. Only purge what's present.
    let installed = filter_installed_system_packages(ROCM_SYSTEM_PACKAGES);
    if installed.is_empty() {
        report.note(
            "no ROCm/amdgpu system packages are installed — skipping system-package purge",
        );
    } else if let Some((pm, purge_args)) = build_system_purge_cmd(&installed) {
        println!("[uninstall] Purging ROCm/amdgpu system packages via {pm} …");
        let ran = run_privileged(&pm, &purge_args, opts.sudo_password.as_deref(), report);
        report.system_packages_purged = ran;
    } else {
        report.note("no supported system package manager detected (apt/dnf/pacman/zypper) — skipping ROCm system-package purge");
    }

    // 3. /opt/rocm (sudo).
    if PathBuf::from("/opt/rocm").exists() {
        println!("[uninstall] Removing /opt/rocm …");
        report.opt_rocm_removed = run_privileged(
            "rm",
            &["-rf".to_string(), "/opt/rocm".to_string()],
            opts.sudo_password.as_deref(),
            report,
        );
    }
}

/// Remove only Rusty-created wheel SDKs while holding the same advisory lock
/// as staged installs. Return actual removed prefixes for receipt cleanup.
fn remove_owned_therock_generations(
    home: &std::path::Path,
    registered_locations: &[String],
    report: &mut UninstallReport,
) -> (Vec<PathBuf>, bool) {
    use crate::installers::components::rocm::{THEROCK_GENERATION_OWNER_MAGIC, THEROCK_GENERATION_OWNER_SUFFIX};
    use std::{fs, io::ErrorKind, path::Path};
    let mut removed = Vec::new();
    let mut complete = true;
    let mlstack = home.join(".mlstack");
    let root = mlstack.join("rocm");
    let real_dir = |path: &Path| fs::symlink_metadata(path).is_ok_and(|m| m.is_dir());
    match fs::symlink_metadata(&root) {
        Err(error) if error.kind() == ErrorKind::NotFound => return (removed, true),
        Ok(metadata) if metadata.is_dir() && real_dir(&mlstack) => {}
        _ => {
            report.note("refusing to purge a non-directory or symlinked managed ROCm root");
            return (removed, false);
        }
    }
    let _lock = match crate::installers::components::rocm::lock_therock_sdk_root(&root) {
        Ok(lock) => lock,
        Err(error) => {
            report.note(format!("could not lock managed ROCm SDKs for uninstall: {error:#}"));
            return (removed, false);
        }
    };
    let generations = root.join(".generations");
    match fs::symlink_metadata(&generations) {
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Ok(meta) if meta.is_dir() => match fs::read_dir(&generations) {
            Ok(entries) => for entry in entries {
                let Ok(entry) = entry else { complete = false; continue };
                let name = entry.file_name();
                let Some(id) = name.to_str().and_then(|name| name.strip_suffix(THEROCK_GENERATION_OWNER_SUFFIX))
                    else { continue };
                let Some((version, nonce)) = id.split_once('-') else { continue };
                if !strict_sdk_version(version) || nonce.is_empty()
                    || !nonce.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
                    continue;
                }
                let marker = entry.path();
                if !entry.file_type().is_ok_and(|ty| ty.is_file())
                    || fs::read(&marker).ok().as_deref() != Some(THEROCK_GENERATION_OWNER_MAGIC) {
                    report.note(format!("ignoring unverified ROCm ownership marker {}", marker.display()));
                    complete = false;
                    continue;
                }
                let candidate = generations.join(id);
                if !remove_owned_sdk_directory(&candidate, report)
                    || !finish_sdk_removal(&root, version, &PathBuf::from(".generations").join(id).join("venv"), Some(&marker), report) {
                    complete = false;
                    continue;
                }
                removed.push(candidate);
            },
            Err(error) => {
                report.note(format!("could not enumerate managed ROCm SDKs: {error}"));
                complete = false;
            }
        },
        _ => {
            report.note("refusing to purge a symlinked or invalid ROCm generation directory");
            complete = false;
        }
    }
    // Historic direct version folders have no ownership sidecar. Only the
    // exact registered SDK and matching on-disk wheel layout prove ownership.
    let canonical_root = fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
    for location in registered_locations {
        let path = Path::new(location);
        let Some(relative) = path.strip_prefix(&root).ok().or_else(|| path.strip_prefix(&canonical_root).ok())
            else { continue };
        let Some(version) = relative.components().next().and_then(|first| first.as_os_str().to_str())
            else { continue };
        if !strict_sdk_version(version) || !real_dir(&root.join(version)) {
            continue;
        }
        let legacy = root.join(version);
        let sdk = crate::installers::components::rocm::therock_sdk_in_venv(&legacy, version);
        let proven = sdk.is_some_and(|sdk| {
            let prefix = sdk.prefix;
            prefix == path && fs::canonicalize(prefix).is_ok_and(|p| p.starts_with(canonical_root.join(version)))
        });
        if proven && remove_owned_sdk_directory(&legacy, report) {
            removed.push(legacy);
        } else {
            report.note(format!("historic ROCm SDK ownership could not be verified or removed: {location}"));
            complete = false;
        }
    }
    if let Ok(canonical) = fs::canonicalize(&root) {
        let alternate_paths: Vec<_> = removed.iter()
            .filter_map(|path| path.strip_prefix(&root).ok().map(|suffix| canonical.join(suffix)))
            .filter(|path| !removed.contains(path))
            .collect();
        removed.extend(alternate_paths);
    }
    (removed, complete)
}

fn strict_sdk_version(version: &str) -> bool {
    let parts = version.split('.').collect::<Vec<_>>();
    parts.len() == 3 && parts.iter().all(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
}

fn remove_owned_sdk_directory(path: &std::path::Path, report: &mut UninstallReport) -> bool {
    use std::{fs, io::ErrorKind};
    let result = match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => fs::remove_dir_all(path),
        Err(error) if error.kind() == ErrorKind::NotFound => return true,
        Ok(_) => {
            report.note(format!("refusing to remove non-directory SDK path {}", path.display()));
            return false;
        }
        Err(error) => Err(error),
    };
    match result {
        Ok(()) => true,
        Err(error) => {
            report.note(format!("failed to remove SDK {}: {error}", path.display()));
            false
        }
    }
}

fn finish_sdk_removal(root: &std::path::Path, version: &str, target: &std::path::Path, marker: Option<&std::path::Path>, report: &mut UninstallReport) -> bool {
    let active = root.join(format!("{version}.active"));
    if std::fs::read_link(&active).as_deref().ok() == Some(target) {
        if let Err(error) = std::fs::remove_file(&active) {
            report.note(format!("could not clear active SDK pointer {}: {error}", active.display()));
            return false;
        }
    }
    if let Some(marker) = marker {
        if let Err(error) = std::fs::remove_file(marker) {
            report.note(format!("could not clear SDK ownership marker {}: {error}", marker.display()));
            return false;
        }
    }
    true
}

fn validate_removal_target(python: &std::path::Path, expected: &std::path::Path) -> bool {
    // Do not canonicalize the interpreter itself: venv bin/python normally
    // symlinks to its base Python. Its enclosing bin and venv must be real.
    let Some(bin) = python.parent() else { return false };
    let Some(lexical_env) = bin.parent() else { return false };
    bin.file_name().is_some_and(|name| name == "bin")
        && std::fs::symlink_metadata(bin).is_ok_and(|m| m.is_dir() && !m.file_type().is_symlink())
        && std::fs::symlink_metadata(lexical_env).is_ok_and(|m| m.is_dir() && !m.file_type().is_symlink())
        && std::fs::canonicalize(lexical_env).ok().as_deref() == Some(expected)
}

/// Preserve any protected receipts; both uninstall entry points share the
/// same scoped package decisions and only clear receipts known to be removed.
fn uninstall_named_environment(python: &Path, location: &Path, report: &mut UninstallReport) {
    let Some(root) = location.parent().and_then(Path::parent) else {
        report.note("could not locate the named environment's ownership registry; refusing scoped uninstall");
        return;
    };
    let receipt_path = root.join("installed.json");
    let load = || {
        anyhow::ensure!(managed_directory_exists(root, std::fs::symlink_metadata(root))?,
            "named environment's managed root disappeared");
        uninstall_registry(&receipt_path)
    };
    let original = match load() {
        Ok(registry) => registry,
        Err(error) => {
            report.note(format!("could not verify named environment ownership receipts at {}: {error:#}; no scoped cleanup was performed", receipt_path.display()));
            return;
        }
    };
    let removal = uninstall_registered_packages(python, &location.to_string_lossy(), &original, report);
    if removal.removed_receipts.is_empty() {
        report.registry_cleared = original.is_empty();
        return;
    }
    let mut latest = match load() {
        Ok(registry) => registry,
        Err(error) => {
            report.note(format!("could not recheck named environment ownership receipts at {}: {error:#}; registry was not written", receipt_path.display()));
            return;
        }
    };
    let mut changed = false;
    for (id, location) in removal.removed_receipts {
        let path = location.as_deref();
        if let Some((before, now)) = original.get_at(&id, path).zip(latest.get_at(&id, path)) {
            if same_uninstall_receipt(before, now) {
                changed |= latest.remove_at(&id, path);
            } else {
                report.note(format!("{id} ownership changed during scoped uninstall; preserving its current receipt"));
            }
        }
    }
    if changed {
        if let Err(error) = save_uninstall_registry(&receipt_path, &latest) {
            report.note(format!("failed to update selected-environment ownership registry: {error}"));
            return;
        }
    }
    report.registry_cleared = latest.is_empty();
}

fn same_uninstall_receipt(before: &InstalledComponent, after: &InstalledComponent) -> bool {
    before.id == after.id
        && before.location == after.location
        && before.version == after.version
        && before.source_index == after.source_index
        && before.pip_packages == after.pip_packages
        && before.sealed == after.sealed
        && before.installed_at == after.installed_at
}

#[derive(Default)]
struct ScopedPythonRemoval {
    complete: bool,
    removed_receipts: Vec<(String, Option<String>)>,
}

fn is_onnx_runtime_receipt(record: &InstalledComponent) -> bool {
    matches!(record.id.as_str(), "onnx" | "onnxruntime")
}

fn is_onnx_runtime_package(package: &str) -> bool {
    let canonical = package.to_ascii_lowercase().replace('_', "-");
    canonical == "onnxruntime"
        || (canonical.starts_with("onnxruntime-") && !matches!(canonical.as_str(), "onnxruntime-extensions" | "onnxruntime-tools"))
        || matches!(canonical.as_str(), "ort-nightly" | "ort-nightly-gpu")
}

fn uninstall_onnx_receipt(python: &Path, record: &InstalledComponent) -> anyhow::Result<String> {
    let [distribution] = record.pip_packages.as_slice() else {
        anyhow::bail!("receipt does not name exactly one ONNX Runtime wheel");
    };
    let version = record.version.as_deref().ok_or_else(|| anyhow::anyhow!("receipt has no exact version"))?;
    let provenance = record.source_index.as_deref().ok_or_else(|| anyhow::anyhow!("receipt has no wheel provenance"))?;
    crate::installers::components::onnxruntime::uninstall_receipted_wheel(
        python, distribution, version, provenance,
    )?;
    Ok(distribution.clone())
}

fn is_aiter_package(package: &str) -> bool {
    matches!(package.to_ascii_lowercase().replace('_', "-").as_str(), "aiter" | "amd-aiter")
}

fn uninstall_aiter_receipt(python: &Path, record: &crate::core::registry::InstalledComponent) -> anyhow::Result<()> {
    use anyhow::Context;
    anyhow::ensure!(record.pip_packages.as_slice() == ["amd-aiter"],
        "legacy or conflicting AITER package label");
    let version = record.version.as_deref().context("AITER receipt has no installed version")?;
    let provenance = record.source_index.as_deref().context("AITER receipt has no wheel provenance")?;
    crate::installers::components::aiter::aiter_wheel_ownership(python, Some((version, provenance)))?;
    Ok(())
}

/// ONNX is kept out of the bulk pip command. The isolated verifier checks
/// the exact package/version + PEP 610 origin and RECORD before invoking pip.
fn uninstall_registered_packages(
    python: &Path,
    location: &str,
    registry: &InstalledComponentRegistry,
    report: &mut UninstallReport,
) -> ScopedPythonRemoval {
    let mut removal = ScopedPythonRemoval { complete: true, ..Default::default() };
    let mut ordinary_receipts = Vec::new();
    let mut packages = Vec::new();
    let mut protected_onnx = Vec::new();
    let mut protected_aiter = Vec::new();
    for record in registry.iter().filter(|record| record.location.as_deref() == Some(location)) {
        if is_onnx_runtime_receipt(record) {
            protected_onnx.push(record);
            continue;
        }
        if record.id == "aiter" {
            protected_aiter.push(record);
            continue;
        }
        let blocked_alias = record.pip_packages.iter().any(|package| is_onnx_runtime_package(package) || is_aiter_package(package));
        packages.extend(record.pip_packages.iter()
            .filter(|package| *package != "freetoken" && !is_onnx_runtime_package(package) && !is_aiter_package(package))
            .cloned());
        if blocked_alias {
            removal.complete = false;
            report.note(format!("{} claims a protected ONNX Runtime or AITER package without its own receipt; preserving that package and the receipt", record.id));
        } else {
            ordinary_receipts.push((record.id.clone(), record.location.clone()));
        }
    }

    packages.sort();
    packages.dedup();
    if packages.is_empty() {
        removal.removed_receipts.extend(ordinary_receipts);
    } else {
        report.pip_uninstall_attempted.extend(packages.iter().cloned());
        // Never bypass PEP 668 for a selected managed environment.
        let result = Command::new(python)
            .args(["-I", "-m", "pip", "--isolated", "uninstall", "-y"])
            .args(&packages)
            .status();
        match result {
            Ok(status) if status.success() => removal.removed_receipts.extend(ordinary_receipts),
            Ok(status) => {
                removal.complete = false;
                report.note(format!("selected-environment pip uninstall failed ({status}); ownership receipts were retained for retry"));
            }
            Err(error) => {
                removal.complete = false;
                report.note(format!("could not run selected-environment pip ({error}); ownership receipts were retained for retry"));
            }
        }
    }

    for record in protected_onnx {
        match uninstall_onnx_receipt(python, record) {
            Ok(package) => {
                report.pip_uninstall_attempted.push(package);
                removal.removed_receipts.push((record.id.clone(), record.location.clone()));
            }
            Err(error) => {
                removal.complete = false;
                report.note(format!(
                    "Preserving ONNX Runtime and its receipt in {location}: ownership could not be verified or safe uninstall did not complete ({error:#})"
                ));
            }
        }
    }
    for record in protected_aiter {
        match uninstall_aiter_receipt(python, record) {
            Ok(()) => {
                report.pip_uninstall_attempted.push("amd-aiter".into());
                removal.removed_receipts.push((record.id.clone(), record.location.clone()));
            }
            Err(error) => {
                removal.complete = false;
                report.note(format!(
                    "Preserving AITER and its receipt in {location}: ownership could not be verified or safe uninstall did not complete ({error:#})"
                ));
            }
        }
    }
    report.pip_uninstall_attempted.sort();
    report.pip_uninstall_attempted.dedup();
    removal
}

/// Build a (program, args) purge command for the detected package manager, or
/// `None` if no supported manager is on PATH.
fn build_system_purge_cmd(packages: &[&str]) -> Option<(String, Vec<String>)> {
    let (pm, verb) = if command_on_path("apt") {
        (
            "apt",
            vec!["purge".to_string(), "-y".to_string(), "-qq".to_string()],
        )
    } else if command_on_path("pacman") {
        // `-Rcn` cascade is unsafe — it removes ALL dependents, including
        // non-ROCm packages that happen to depend on ROCm libs. Instead,
        // enumerate the full ROCm package set explicitly and use `-Rn` (no
        // cascade) to guarantee only ROCm is removed.
        let full_set = enumerate_rocm_explicit_purge_set(packages);
        if full_set.is_empty() {
            // Nothing to purge (or enumeration failed — logged inside).
            return None;
        }
        let mut args = vec!["-Rn".to_string(), "--noconfirm".to_string()];
        args.extend(full_set.into_iter().map(|s| s.to_string()));
        return Some(("pacman".to_string(), args));
    } else if command_on_path("dnf") {
        ("dnf", vec!["remove".to_string(), "-y".to_string()])
    } else if command_on_path("zypper") {
        ("zypper", vec!["remove".to_string(), "-y".to_string()])
    } else if command_on_path("yum") {
        ("yum", vec!["remove".to_string(), "-y".to_string()])
    } else {
        return None;
    };
    let mut args = verb;
    args.extend(packages.iter().map(|s| s.to_string()));
    Some((pm.to_string(), args))
}

/// Enumerate the full set of ROCm packages to remove explicitly (targets +
/// their ROCm-internal dependents). Returns a sorted Vec of package names to
/// pass to `pacman -Rn`. Only includes packages matching the ROCm allowlist.
/// Non-ROCm dependents are excluded (logged to stderr).
fn enumerate_rocm_explicit_purge_set(targets: &[&str]) -> Vec<String> {
    let allowlist = rocm_allowlist_patterns();
    let mut to_remove: HashSet<String> = targets.iter().map(|s| s.to_string()).collect();
    let mut skipped_non_rocm: Vec<String> = Vec::new();

    for target in targets {
        let dependents = reverse_tree_pacman(target);
        for dep in dependents {
            if matches_rocm_allowlist(&dep, &allowlist) {
                to_remove.insert(dep);
            } else {
                skipped_non_rocm.push(dep);
            }
        }
    }

    if !skipped_non_rocm.is_empty() {
        eprintln!(
            "[uninstall] Skipping {} non-ROCm dependent(s) that would be caught by cascade: {:?}. Only ROCm packages are removed.",
            skipped_non_rocm.len(),
            skipped_non_rocm
        );
    }

    let mut sorted: Vec<_> = to_remove.into_iter().collect();
    sorted.sort();
    sorted.dedup();
    sorted
}

/// ROCm package name patterns — any package matching these prefixes/names is
/// considered part of the ROCm stack. This covers the full ROCm package
/// namespace on Arch (rocm-core, hip-*-, roc-*-, comgr, migraphx, miopen-hip,
/// rccl, rocwmma, hsa-*, amdgpu-*, libdrm_amd, etc.).
fn rocm_allowlist_patterns() -> Vec<&'static str> {
    vec![
        "rocm-",
        "hip",
        "roc",
        "hsa",
        "comgr",
        "migraphx",
        "miopen",
        "rccl",
        "amdgpu",
        "libdrm_amd",
        "rocwmma",
        "amd-comgr",
        "hsakmt",
        "hipfft",
        "hipsparse",
        "hipcub",
        "hiprand",
        "rocsolver",
        "rocprim",
        "rocrand",
        "rocfft",
        "llvm-libs",
    ]
}

/// True if pkg matches any ROCm allowlist pattern (prefix or exact match).
fn matches_rocm_allowlist(pkg: &str, allowlist: &[&str]) -> bool {
    allowlist
        .iter()
        .any(|pat| pkg.starts_with(pat) || pkg == pat.trim_end_matches('-'))
}

/// Compute the reverse dependency tree for `package` via `pactree -r`. Returns
/// all packages that depend on `package` (directly or transitively). Empty on
/// failure (pactree missing, or package not installed).
///
/// `--unique` (`-u`) is required: `pactree -r` defaults to a *tree* view with
/// box-drawing prefixes and indentation, so a naive line-by-line parse would
/// capture the structural glyphs / duplicated entries and the allowlist would
/// never see bare package names. `--unique` implies `--linear` (one package per
/// line, deduplicated) which is exactly the format the caller filters.
fn reverse_tree_pacman(package: &str) -> Vec<String> {
    if !command_on_path("pactree") {
        // pactree is part of pacman-contrib — assumed present on any ROCm
        // system (Arch installs the contrib package with base-devel).
        // If absent, we can't compute dependents safely — return empty to
        // avoid partial removal.
        eprintln!("[uninstall] pactree not found — cannot enumerate ROCm dependents for {package}. Skipping dependent enumeration.");
        return Vec::new();
    }

    Command::new("pactree")
        .args(["-r", "-u", package])
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                String::from_utf8(o.stdout).ok()
            } else {
                None
            }
        })
        .map(|s| {
            s.lines()
                .filter_map(|line| {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        None
                    } else {
                        Some(trimmed.to_string())
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Filter `candidates` to only those that are actually installed, using the
/// detected package manager's "is installed" query. This makes the purge
/// tolerant of partial stacks: apt/pacman exit non-zero if any named package in
/// a purge list is absent, so we only pass installed names. Returns the
/// original list verbatim if no manager is detected (let the purge path emit its
/// own "no manager" note).
fn filter_installed_system_packages<'a>(candidates: &[&'a str]) -> Vec<&'a str> {
    // Return the installed candidates with the same lifetime as the input
    // (ROCM_SYSTEM_PACKAGES is &'static, so the call site gets &'static strs).
    candidates
        .iter()
        .copied()
        .filter(|pkg| is_system_package_installed(pkg))
        .collect()
}

/// Is `pkg` installed according to the detected package manager?
fn is_system_package_installed(pkg: &str) -> bool {
    // dpkg-query: exit 0 iff installed. (apt-backed distros.)
    if command_on_path("dpkg-query") {
        return Command::new("dpkg-query")
            .args(["-W", "-f=${Status}", pkg])
            .output()
            .map(|o| {
                o.status.success()
                    && String::from_utf8_lossy(&o.stdout).contains("install ok installed")
            })
            .unwrap_or(false);
    }
    // pacman -Q: exit 0 iff installed.
    if command_on_path("pacman") {
        return Command::new("pacman")
            .args(["-Q", pkg])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
    }
    // rpm -q: exit 0 iff installed (dnf/yum/zypper all back onto rpm).
    if command_on_path("rpm") {
        return Command::new("rpm")
            .args(["-q", pkg])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
    }
    // No detector: assume installed so the purge is attempted (the purge path
    // will note "no manager" if none exists).
    true
}

/// Run a privileged command: directly if root, otherwise via sudo. Returns
/// `true` if it ran successfully. Never stalls on a hidden prompt.
///
/// When `sudo_password` is supplied, the command runs as `sudo -A` with a
/// temporary askpass helper (`SUDO_ASKPASS`), so it works with no TTY and no
/// cached credentials — the case `sudo -n` cannot handle (it fails whenever a
/// password is required, e.g. a normal desktop without NOPASSWD). When no
/// password is supplied, it falls back to `sudo -n` (cached/NOPASSWD only),
/// degrading to a warning rather than hanging in CI/CD or SSH-without-TTY.
fn run_privileged(
    program: &str,
    args: &[String],
    sudo_password: Option<&str>,
    report: &mut UninstallReport,
) -> bool {
    if is_root() {
        return run_command_status(program, args, None, report);
    }
    if !command_on_path("sudo") {
        report.note(format!(
            "skipping `{program} {args:?}` — not root and sudo unavailable",
        ));
        return false;
    }
    // Prefer askpass when a password is available — it works unattended where
    // `sudo -n` cannot. The Askpass guard keeps its temp files alive for the
    // duration of the (synchronous) command below.
    if let Some(pw) = sudo_password.filter(|p| !p.is_empty()) {
        match crate::installers::common::askpass::Askpass::new(pw) {
            Ok(helper) => {
                let mut sudo_args = vec!["-A".to_string(), program.to_string()];
                sudo_args.extend_from_slice(args);
                return run_command_status("sudo", &sudo_args, Some(helper.path()), report);
            }
            Err(e) => {
                report.note(format!(
                    "askpass setup failed ({e}); falling back to sudo -n"
                ));
            }
        }
    }
    // No password (or askpass failed) → non-interactive sudo: fail fast instead
    // of prompting when no cached credentials exist.
    let mut a = vec!["-n".to_string(), program.to_string()];
    a.extend_from_slice(args);
    run_command_status("sudo", &a, None, report)
}

/// Spawn `program args` (optionally with `SUDO_ASKPASS` set) and return whether
/// it succeeded. Records a note on failure.
fn run_command_status(
    program: &str,
    args: &[String],
    askpass_path: Option<&str>,
    report: &mut UninstallReport,
) -> bool {
    let mut cmd = Command::new(program);
    cmd.args(args);
    if let Some(p) = askpass_path {
        cmd.env("SUDO_ASKPASS", p);
    }
    match cmd.status() {
        Ok(s) if s.success() => true,
        Ok(s) => {
            report.note(format!("`{program}` exited non-zero ({s})"));
            false
        }
        Err(e) => {
            report.note(format!(
                "could not run `{program}` ({e}) — sudo may require a password (no TTY)"
            ));
            false
        }
    }
}

fn is_root() -> bool {
    crate::installers::common::utils::is_effective_root()
}

/// Resolve the FreeToken venv and decide whether it may be deleted.
///
/// The ownership RULE lives in `freetoken::freetoken_venv_removal_refusal` so the
/// installer's force-reinstall path enforces exactly the same rule — one
/// definition, two callers, no chance of one path being hardened and the other
/// forgotten. The target is resolved ONCE and returned even on refusal, so the
/// caller can tell "refused because it is not ours" (worth reporting, something
/// is there) from "refused because it does not exist" (just not installed) and
/// without a second, redundant resolution.
fn freetoken_venv_removal_decision(
    home: &std::path::Path,
    _override_python: Option<&str>,
    recorded_location: Option<&str>,
) -> (PathBuf, Option<String>) {
    // The override is an availability/probe hint, not a deletion target. A
    // recorded successful-install location wins even after that env var has
    // changed or disappeared; absent a receipt only the dedicated default is
    // eligible.
    let target = freetoken::freetoken_active_generation(home)
        .map(|(venv, _)| venv)
        .or_else(|| recorded_location.map(PathBuf::from))
        .unwrap_or_else(|| freetoken::freetoken_default_venv_dir(home));
    let active_path = freetoken::freetoken_active_generation(home).map(|(venv, _)| venv);
    let recorded_path = active_path
        .as_deref()
        .or_else(|| recorded_location.map(std::path::Path::new));
    let refusal =
        freetoken::freetoken_venv_removal_refusal_with_receipt(home, &target, recorded_path);
    (target, refusal)
}

/// Remove one managed artifact, distinguishing "absent" from "unremovable".
///
/// `symlink_metadata`: a symlinked venv is a pointer, and only the pointer
/// belongs to the install directory.
fn remove_managed_artifact(target: &std::path::Path, report: &mut UninstallReport) -> bool {
    let meta = match std::fs::symlink_metadata(target) {
        Ok(meta) => meta,
        // `NotFound` is the ordinary "FreeToken was never installed" case and
        // is silent. Any OTHER error (inaccessible parent, I/O) means an
        // artifact may well be there — skipping it strands a half-removed
        // install with no indication, so report it with the path.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return true,
        Err(e) => {
            report.note(format!(
                "could not inspect FreeToken artifact {}: {e}",
                target.display()
            ));
            return false;
        }
    };
    let removed = if meta.is_dir() {
        std::fs::remove_dir_all(target)
    } else {
        std::fs::remove_file(target)
    };
    match removed {
        Ok(()) => {
            report
                .env_files_removed
                .push(format!("(freetoken) {}", target.display()));
            true
        }
        Err(e) => {
            report.note(format!(
                "could not remove FreeToken artifact {}: {e}",
                target.display()
            ));
            false
        }
    }
}

/// Remove FreeToken's dedicated venv and its `~/.mlstack/bin/ft` launcher.
///
/// FreeToken is the one component installed OUTSIDE the shared env: a venv at
/// `~/.mlstack/venvs/freetoken` plus a launcher shim at `~/.mlstack/bin/ft`.
/// Neither is a pip package of the canonical interpreter, so the shared
/// `pip uninstall` never touched them and both survived a normal uninstall.
///
/// Scope: the two ARTIFACTS only. The clone at `~/.mlstack/freetoken`, logs and
/// caches are user data and are left alone (as `--purge-mlstack-dir` is what
/// takes the whole data root).
///
/// `override_python` is the `FREETOKEN_VENV_PYTHON` probe hint when exported.
/// It is passed IN rather than read here so the ownership decision stays pure
/// and unit-testable without mutating process-global env (cargo runs unit tests
/// on parallel threads). It can only ever NARROW what is deleted — see
/// [`freetoken_venv_removal_target`].
fn remove_freetoken_artifacts(
    home: &std::path::Path,
    override_python: Option<&str>,
    recorded_location: Option<String>,
    report: &mut UninstallReport,
) -> bool {
    let (venv, refusal) =
        freetoken_venv_removal_decision(home, override_python, recorded_location.as_deref());
    let owned_generations = freetoken::owned_freetoken_generation_roots(home);
    let generation_receipt = owned_generations
        .iter()
        .any(|(root, _)| venv == root.join("venv"));
    let mut complete = if generation_receipt {
        // The installation-time sidecar is durable ownership evidence even if
        // a prior partial remove_dir_all deleted pyvenv.cfg. Defer this exact
        // venv to the owned-generation retry below; do not weaken first-time
        // deletion checks for legacy/custom targets.
        true
    } else {
        match refusal {
            None => remove_managed_artifact(&venv, report),
            Some(reason) => match std::fs::symlink_metadata(&venv) {
                Ok(_) => {
                    report.note(reason);
                    false
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
                Err(e) => {
                    report.note(format!(
                        "could not inspect FreeToken venv {}: {e}; {reason}",
                        venv.display()
                    ));
                    false
                }
            },
        }
    };
    // Every successful generation is retained under a unique, marked root.
    // Removing only the active receipt's venv orphaned the previous generation
    // (and its torch/ROCm payload) after an upgrade. Clean only direct roots
    // carrying the installer ownership marker; legacy/custom paths are not
    // inferred from their names.
    for (generation, ownership_receipt) in owned_generations {
        if remove_managed_artifact(&generation, report) {
            if let Err(error) = std::fs::remove_file(&ownership_receipt) {
                if error.kind() != std::io::ErrorKind::NotFound {
                    report.note(format!(
                        "could not remove FreeToken generation ownership receipt {}: {error}",
                        ownership_receipt.display()
                    ));
                    complete = false;
                }
            }
        } else {
            // The external sidecar survives partial recursive deletion and
            // makes the exact owned path discoverable on the next retry.
            complete = false;
        }
    }
    // A launcher is a single file/symlink, never a directory tree. In
    // particular, an unrelated directory at ~/.mlstack/bin/ft must survive.
    let launcher = freetoken::freetoken_launcher_path(home);
    match std::fs::symlink_metadata(&launcher) {
        Ok(meta) if meta.is_dir() => {
            report.note(format!(
                "refusing to remove FreeToken launcher {}: path is a directory",
                launcher.display()
            ));
            complete = false;
        }
        Ok(meta) if meta.is_file() => match std::fs::read_to_string(&launcher) {
            Ok(contents) if contents.contains("rusty-stack freetoken launcher") => {
                complete &= remove_managed_artifact(&launcher, report)
            }
            Ok(_) => {
                report.note(format!(
                    "refusing to remove unrelated FreeToken launcher {}",
                    launcher.display()
                ));
                complete = false;
            }
            Err(e) => {
                report.note(format!(
                    "refusing to remove unreadable FreeToken launcher {}: {e}",
                    launcher.display()
                ));
                complete = false;
            }
        },
        Ok(_) => {
            report.note(format!(
                "refusing to remove non-regular FreeToken launcher {}",
                launcher.display()
            ));
            complete = false;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            report.note(format!(
                "could not inspect FreeToken launcher {}: {e}",
                launcher.display()
            ));
            complete = false;
        }
    }
    if complete {
        let receipt = freetoken::freetoken_generation_receipt_path(home);
        if let Err(error) = std::fs::remove_file(&receipt) {
            if error.kind() != std::io::ErrorKind::NotFound {
                report.note(format!(
                    "could not remove FreeToken generation receipt {}: {error}",
                    receipt.display()
                ));
                complete = false;
            }
        }
    }
    complete
}

/// Remove the env files Rusty wrote.
fn remove_env_files(home: &std::path::Path, report: &mut UninstallReport) {
    let targets = [
        home.join(".mlstack_env"),
        home.join(".config/fish/conf.d/mlstack_env.fish"),
        home.join(".rocm_env"),
    ];
    for t in targets {
        if t.exists() {
            match std::fs::remove_file(&t) {
                Ok(()) => report
                    .env_files_removed
                    .push(t.to_string_lossy().into_owned()),
                Err(e) => report.note(format!("could not remove {}: {e}", t.display())),
            }
        }
    }
}

/// Strip legacy `source ~/.mlstack_env` / `.mlstack_env` lines from shell rc
/// files (fish/bash/zsh). Idempotent: only rewrites if a line was actually
/// removed, and preserves the original trailing newline.
///
/// Only drops lines that actually SOURCE the env file — `source .mlstack_env`,
/// `. ~/.mlstack_env` (POSIX dot), or `bass source ...mlstack_env` (fish). A
/// bare mention of `.mlstack_env` in a comment/echo/assignment is NOT a source
/// line and is preserved. (The previous `t.contains(".")` condition was always
/// true for any `.mlstack_env` line and dropped everything mentioning it.)
fn strip_shell_sourcing(home: &std::path::Path, report: &mut UninstallReport) {
    let rcs = [
        home.join(".bashrc"),
        home.join(".zshrc"),
        home.join(".config/fish/config.fish"),
    ];
    let had_trailing_newline = |content: &str| content.ends_with('\n');
    for rc in rcs {
        let Ok(content) = std::fs::read_to_string(&rc) else {
            continue;
        };
        let mut filtered = String::with_capacity(content.len());
        let mut changed = false;
        for line in content.lines() {
            let t = line.trim();
            // A source line: it mentions .mlstack_env AND uses a source command
            // — `source`/`.` (POSIX dot-source at the start of the line)/`bass`
            // (fish wrapper). NOT a bare `.mlstack_env` mention (the old
            // `t.contains(".")` matched the dot in the filename itself).
            let is_source_line = t.contains(".mlstack_env")
                && (t.contains("source") || t.contains("bass") || t.starts_with(". "));
            if is_source_line {
                changed = true;
            } else {
                filtered.push_str(line);
                filtered.push('\n');
            }
        }
        if changed {
            // Preserve the original trailing-newline state. `content.lines()`
            // drops a trailing newline; we always re-add '\n' per line above, so
            // a file that originally ended without one would gain one — trim it
            // back to match. A file that ended with '\n' keeps it (the last
            // pushed '\n' stands in for the original terminator).
            if !had_trailing_newline(&content) && filtered.ends_with('\n') {
                filtered.pop();
            }
            let _ = std::fs::write(&rc, filtered);
            report
                .sourcing_lines_stripped
                .push(rc.to_string_lossy().into_owned());
        }
    }
}

/// Path to the managed global env (used by callers/tests).
pub fn global_env_dir() -> PathBuf {
    mlstack_global_dir()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn scoped_cleanup_keeps_externally_replaced_onnx_and_removes_other_owned_packages() {
        const WHEELS: &str = r#"
from pathlib import Path
import sys
from zipfile import ZipFile

def wheel(directory, name, module, marker):
    directory.mkdir()
    dist = name.replace("-", "_")
    info = dist + "-1.27.1.dist-info"
    entries = {
        f"{module}/__init__.py": f"raise RuntimeError({marker!r})\n",
        info + "/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.27.1\n",
        info + "/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    with ZipFile(directory / f"{dist}-1.27.1-py3-none-any.whl", "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
        archive.writestr(info + "/RECORD", "".join(name + ",,\n" for name in [*entries, info + "/RECORD"]))

root = Path(sys.argv[1])
wheel(root / "owned", "onnxruntime-migraphx", "onnxruntime", "Rusty")
wheel(root / "external", "onnxruntime-migraphx", "onnxruntime", "operator replacement")
wheel(root / "unrelated", "unrelated-fixture", "unrelated_fixture", "unrelated")
"#;
        let root = tempfile::tempdir().unwrap();
        let venv = root.path().join("env");
        if !matches!(
            Command::new("python3").args(["-m", "venv"]).arg(&venv).output(),
            Ok(output) if output.status.success()
        ) {
            return; // Rust-only hosts may lack bundled Python pip.
        }
        assert!(Command::new("python3").args(["-I", "-c", WHEELS])
            .arg(root.path()).status().unwrap().success());
        let python = venv.join("bin/python");
        let location = venv.to_string_lossy();
        let run = |args: &[&str]| {
            let output = Command::new(&python).args(args).output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            String::from_utf8(output.stdout).unwrap()
        };
        let local_install = |path: &Path| run(&[
            "-I", "-m", "pip", "--isolated", "install", "--force-reinstall",
            "--no-index", "--no-deps", path.to_str().unwrap(),
        ]);
        let wheel = "onnxruntime_migraphx-1.27.1-py3-none-any.whl";
        local_install(&root.path().join("owned").join(wheel));
        local_install(&root.path().join("unrelated/unrelated_fixture-1.27.1-py3-none-any.whl"));
        let identity = || {
            let current = run(&[
                "-I", "-c", include_str!("installers/components/onnx_runtime_wheel.py"),
                "identity", "onnxruntime-migraphx", "1.27.1",
                include_str!("installers/common/component_python_wheels.py"),
                root.path().join("no-token").to_str().unwrap(),
            ]);
            serde_json::from_str::<serde_json::Value>(&current).unwrap()
        };
        let mut registry = InstalledComponentRegistry::default();
        let receipt = |id: &str, package: &str, provenance: Option<String>| InstalledComponent {
            id: id.to_string(),
            source_index: provenance,
            version: Some("1.27.1".into()),
            location: Some(location.to_string()),
            pip_packages: vec![package.to_string()],
            sealed: false,
            installed_at: None,
        };
        registry.mark_installed(receipt(
            "onnx", "onnxruntime-migraphx", identity()["provenance"].as_str().map(str::to_owned),
        ));
        registry.mark_installed(receipt("unrelated", "unrelated-fixture", None));

        // Simulate the operator replacing Rusty's wheel with the same version
        // from a different origin after the Rusty ownership receipt was saved.
        local_install(&root.path().join("external").join(wheel));
        let mut report = UninstallReport::default();
        let removal = uninstall_registered_packages(&python, &location, &registry, &mut report);
        assert!(!removal.complete);
        assert_eq!(removal.removed_receipts, vec![("unrelated".to_string(), Some(location.to_string()))]);
        assert_eq!(report.pip_uninstall_attempted, ["unrelated-fixture"]);
        assert!(report.warnings.iter().any(|warning| warning.contains("Preserving ONNX Runtime")));
        let selected = identity();
        assert!(selected["provenance"].as_str().unwrap().contains("/external/"));

        // The exact wheel can be removed when the receipt does match.
        registry.mark_installed(receipt("onnx", "onnxruntime-migraphx",
            selected["provenance"].as_str().map(str::to_owned)));
        let matching = uninstall_registered_packages(
            &python, &location, &registry, &mut UninstallReport::default(),
        );
        assert!(matching.complete);
        assert!(matching.removed_receipts.iter().any(|(id, _)| id == "onnx"));
        run(&["-I", "-c", "import importlib.util; assert importlib.util.find_spec('onnxruntime') is None"]);
    }

    #[cfg(unix)]
    #[test]
    fn freetoken_only_purge_with_absent_global_preserves_other_ownership_guards() {
        use std::{
            cell::Cell,
            fs,
            os::unix::{ffi::OsStringExt, fs::{symlink, PermissionsExt}},
        };

        struct RestoreVars(Vec<(&'static str, Option<std::ffi::OsString>)>);
        impl Drop for RestoreVars {
            fn drop(&mut self) {
                for (key, old) in &self.0 {
                    match old {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }

        let _lock = crate::test_support::lock_env();
        let _restore = RestoreVars(["HOME", "MLSTACK_USER_HOME", "MLSTACK_ENV_NAME",
            "MLSTACK_PYTHON_BIN", "FREETOKEN_VENV_PYTHON", "PATH"]
            .into_iter().map(|key| (key, std::env::var_os(key))).collect());
        for key in ["MLSTACK_ENV_NAME", "MLSTACK_PYTHON_BIN", "FREETOKEN_VENV_PYTHON"] {
            std::env::remove_var(key);
        }
        let sandbox = tempfile::tempdir().unwrap();
        let fake_bin = sandbox.path().join("bin");
        fs::create_dir(&fake_bin).unwrap();
        let attempted = sandbox.path().join("ambient-executed");
        let fake_python = fake_bin.join("python");
        fs::write(&fake_python, format!("#!/bin/sh\nprintf attempted > '{}'\nexit 1\n", attempted.display())).unwrap();
        fs::set_permissions(&fake_python, fs::Permissions::from_mode(0o755)).unwrap();
        for name in ["python3", "pip", "pip3", "uv", "sudo", "apt", "rm"] {
            symlink(&fake_python, fake_bin.join(name)).unwrap();
        }
        std::env::set_var("PATH", &fake_bin);

        // This is the same user entry path except its host ROCm step is
        // deliberately replaced by an observation-only callback.
        let host_calls = Cell::new(0);
        let run = |keep_rocm| uninstall_stack_with_host_cleanup(
            &UninstallOptions { keep_rocm, yes: true, purge_mlstack_dir: true, ..Default::default() },
            |_, _| host_calls.set(host_calls.get() + 1),
        ).unwrap();
        let make_home = |name: &str| {
            let home = sandbox.path().join(name);
            fs::create_dir(&home).unwrap();
            std::env::set_var("HOME", &home);
            std::env::set_var("MLSTACK_USER_HOME", &home);
            home
        };
        let seed_freetoken = |home: &Path| {
            let venv = freetoken::freetoken_default_venv_dir(home);
            fs::create_dir_all(venv.join("bin")).unwrap();
            fs::write(venv.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();
            fs::write(venv.join("bin/python"), "").unwrap();
            fs::write(venv.join("bin/ft"), "").unwrap();
            let launcher = freetoken::freetoken_launcher_path(home);
            fs::create_dir_all(launcher.parent().unwrap()).unwrap();
            fs::write(launcher, "#!/bin/sh\n# rusty-stack freetoken launcher\n").unwrap();
            fs::write(home.join(".mlstack/retained-data"), "owned fixture").unwrap();
            let venv_path = venv.to_string_lossy().into_owned();
            let mut registry = InstalledComponentRegistry::default();
            registry.mark_installed(InstalledComponent {
                id: "freetoken".into(),
                version: None,
                source_index: None,
                location: Some(venv_path),
                sealed: false,
                installed_at: None,
                pip_packages: vec![],
            });
            registry
        };

        let clear = make_home("clear");
        seed_freetoken(&clear).save().unwrap();
        fs::create_dir(clear.join(".mlstack/envs")).unwrap(); // a genuine empty root does not block purge
        let report = run(false);
        assert!(!clear.join(".mlstack").exists(), "{:?}", report.warnings);
        assert!(report.registry_cleared);
        assert!(report.pip_uninstall_attempted.is_empty());
        assert_eq!(host_calls.get(), 1);

        let retained = make_home("nonempty");
        let mut registry = seed_freetoken(&retained);
        registry.mark_installed(InstalledComponent {
            id: "other-env-package".into(),
            version: None,
            source_index: None,
            location: Some("some other isolated venv".into()),
            sealed: false,
            installed_at: None,
            pip_packages: vec!["must-not-remove".into()],
        });
        registry.save().unwrap();
        let report = run(false);
        assert!(!report.registry_cleared);
        assert!(report.pip_uninstall_attempted.is_empty());
        assert!(retained.join(".mlstack/retained-data").is_file());
        assert!(InstalledComponentRegistry::load().get("other-env-package").is_some());
        assert!(InstalledComponentRegistry::load().get("freetoken").is_none());
        assert_eq!(host_calls.get(), 2);

        let keep = make_home("keep-rocm");
        seed_freetoken(&keep).save().unwrap();
        let report = run(true);
        assert!(keep.join(".mlstack/retained-data").is_file());
        assert!(report.warnings.iter().any(|warning| warning.contains("--keep-rocm")));
        assert_eq!(host_calls.get(), 2);

        let absent = make_home("absent-root");
        assert!(run(false).pip_uninstall_attempted.is_empty());
        assert!(!absent.join(".mlstack").exists());
        assert_eq!(host_calls.get(), 3);

        let blocked = make_home("blocked");
        let _ = seed_freetoken(&blocked);
        let refusal_before_cleanup = || {
            let report = run(false);
            assert!(!report.warnings.is_empty());
            assert!(report.pip_uninstall_attempted.is_empty());
            assert!(freetoken::freetoken_launcher_path(&blocked).is_file());
            assert_eq!(host_calls.get(), 3);
        };
        std::env::set_var("MLSTACK_PYTHON_BIN", &fake_python);
        refusal_before_cleanup();
        std::env::set_var("MLSTACK_PYTHON_BIN", "");
        refusal_before_cleanup();
        std::env::remove_var("MLSTACK_PYTHON_BIN");
        fs::write(blocked.join(".mlstack/global"), "not a venv").unwrap();
        refusal_before_cleanup();
        fs::remove_file(blocked.join(".mlstack/global")).unwrap();
        symlink(blocked.join("nonexistent"), blocked.join(".mlstack/global")).unwrap();
        refusal_before_cleanup();
        fs::remove_file(blocked.join(".mlstack/global")).unwrap();
        fs::rename(blocked.join(".mlstack"), blocked.join("other-root")).unwrap();
        symlink(blocked.join("other-root"), blocked.join(".mlstack")).unwrap();
        refusal_before_cleanup();
        fs::remove_file(blocked.join(".mlstack")).unwrap();
        fs::rename(blocked.join("other-root"), blocked.join(".mlstack")).unwrap();
        for selector in [
            std::ffi::OsString::from("../foreign"),
            std::ffi::OsString::from(""),
            std::ffi::OsString::from("   "),
            std::ffi::OsString::from_vec(vec![b'q', 0xff, b'a']),
        ] {
            std::env::set_var("MLSTACK_ENV_NAME", selector);
            refusal_before_cleanup();
        }
        std::env::remove_var("MLSTACK_ENV_NAME");
        let locked_root = blocked.join(".mlstack");
        fs::set_permissions(&locked_root, fs::Permissions::from_mode(0o000)).unwrap();
        let access = fs::symlink_metadata(locked_root.join("global"));
        if access.is_err_and(|error| error.kind() == std::io::ErrorKind::PermissionDenied) {
            let report = run(false);
            assert!(report.warnings.iter().any(|warning| warning.contains("could not validate")));
            assert!(report.pip_uninstall_attempted.is_empty());
            assert_eq!(host_calls.get(), 3);
        }
        fs::set_permissions(&locked_root, fs::Permissions::from_mode(0o755)).unwrap();
        let receipt = blocked.join(".mlstack/installed.json");
        fs::write(&receipt, "{").unwrap();
        refusal_before_cleanup();
        fs::write(&receipt, "{}").unwrap();
        refusal_before_cleanup();
        fs::remove_file(&receipt).unwrap();
        symlink(blocked.join("missing-receipt"), &receipt).unwrap();
        refusal_before_cleanup();

        let unwritable = make_home("registry-save-blocked");
        seed_freetoken(&unwritable).save().unwrap();
        let unwritable_root = unwritable.join(".mlstack");
        fs::set_permissions(&unwritable_root, fs::Permissions::from_mode(0o555)).unwrap();
        let test_write = fs::File::create_new(unwritable_root.join("write-probe"));
        if test_write.is_err_and(|error| error.kind() == std::io::ErrorKind::PermissionDenied) {
            let report = run(false);
            assert!(report.warnings.iter().any(|warning| warning.contains("failed to update installed-component registry")));
            assert!(unwritable_root.join("retained-data").is_file());
            assert!(InstalledComponentRegistry::load().get("freetoken").is_some());
        }
        fs::set_permissions(&unwritable_root, fs::Permissions::from_mode(0o755)).unwrap();

        let foreign = make_home("unreceipted-named");
        seed_freetoken(&foreign).save().unwrap();
        let named = foreign.join(".mlstack/envs/unreceipted");
        fs::create_dir_all(&named).unwrap();
        fs::write(named.join("pyvenv.cfg"), "keep this venv").unwrap();
        let report = run(false);
        assert!(report.pip_uninstall_attempted.is_empty());
        assert!(named.join("pyvenv.cfg").is_file());
        assert!(!freetoken::freetoken_launcher_path(&foreign).exists());
        assert!(report.warnings.iter().any(|warning| warning.contains("named environments exist")));

        let substituted = make_home("substituted-named-root");
        seed_freetoken(&substituted).save().unwrap();
        let named_link = substituted.join(".mlstack/envs");
        symlink(&named, &named_link).unwrap();
        let report = run(false);
        assert!(named_link.is_symlink());
        assert!(named.join("pyvenv.cfg").is_file());
        assert!(!freetoken::freetoken_launcher_path(&substituted).exists());
        assert!(report.warnings.iter().any(|warning| warning.contains("named-environment directory")));

        let receipt_changed = make_home("changed-freetoken-receipt");
        let original = seed_freetoken(&receipt_changed);
        let mut new_freetoken = original.get("freetoken").unwrap().clone();
        original.save().unwrap();
        new_freetoken.location = Some(receipt_changed.join(".mlstack/new-freetoken").to_string_lossy().into_owned());
        let new_location = new_freetoken.location.clone();
        let report = uninstall_stack_with_host_cleanup(
            &UninstallOptions { yes: true, purge_mlstack_dir: true, ..Default::default() },
            |_, _| {
                let mut later = InstalledComponentRegistry::default();
                later.mark_installed(new_freetoken);
                later.save().unwrap();
            },
        ).unwrap();
        assert!(!report.registry_cleared);
        assert!(receipt_changed.join(".mlstack/retained-data").is_file());
        assert_eq!(InstalledComponentRegistry::load().get("freetoken").unwrap().location, new_location);

        let concurrent_global = make_home("appearing-global");
        seed_freetoken(&concurrent_global).save().unwrap();
        let new_global = concurrent_global.join(".mlstack/global");
        let report = uninstall_stack_with_host_cleanup(
            &UninstallOptions { yes: true, purge_mlstack_dir: true, ..Default::default() },
            |_, _| {
                fs::create_dir(&new_global).unwrap();
                fs::write(new_global.join("pyvenv.cfg"), "new unreceipted global fixture").unwrap();
            },
        ).unwrap();
        assert!(report.pip_uninstall_attempted.is_empty());
        assert!(new_global.join("pyvenv.cfg").is_file());
        assert!(concurrent_global.join(".mlstack/retained-data").is_file());
        assert!(report.warnings.iter().any(|warning| warning.contains("global environment appeared")));

        let readonly_contents = make_home("no-privileged-absent-purge");
        seed_freetoken(&readonly_contents).save().unwrap();
        let locked = readonly_contents.join(".mlstack/nonempty-readonly");
        fs::create_dir(&locked).unwrap();
        let retained = locked.join("retained");
        fs::write(&retained, "unremovable fixture").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o555)).unwrap();
        if fs::File::create_new(locked.join("write-probe")).is_err_and(|error| error.kind() == std::io::ErrorKind::PermissionDenied) {
            let report = run(false);
            assert!(report.warnings.iter().any(|warning| warning.contains("no privileged deletion was attempted")));
            assert!(retained.is_file());
        }
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o755)).unwrap();
        let named_home = make_home("valid-named-selector");
        let mut named_registry = seed_freetoken(&named_home);
        let named_root = named_home.join(".mlstack/envs/project");
        fs::create_dir_all(named_root.join("bin")).unwrap();
        let named_root = named_root.canonicalize().unwrap();
        fs::write(named_root.join("pyvenv.cfg"), "include-system-site-packages = false\n").unwrap();
        // Fixture interpreter answers the normal private-prefix probe without
        // touching any real package manager or interpreter.
        let named_python = named_root.join("bin/python");
        fs::write(&named_python, format!(
            "#!/bin/sh\nif [ \"$1\" = '-I' ] && [ \"$2\" = '-c' ]; then\nprintf '%s\\n' '{}'\nelse\nprintf attempted > '{}'\nexit 1\nfi\n",
            named_root.display(), attempted.display(),
        )).unwrap();
        fs::set_permissions(&named_python, fs::Permissions::from_mode(0o755)).unwrap();
        named_registry.mark_installed(InstalledComponent {
            id: "named-metadata-only".into(),
            version: None,
            source_index: None,
            location: Some(named_root.to_string_lossy().into_owned()),
            sealed: false,
            installed_at: None,
            pip_packages: vec![],
        });
        named_registry.save().unwrap();
        let before_named = host_calls.get();
        std::env::set_var("MLSTACK_ENV_NAME", " project ");
        let report = run(false);
        std::env::remove_var("MLSTACK_ENV_NAME");
        assert!(report.pip_uninstall_attempted.is_empty());
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        assert_eq!(host_calls.get(), before_named);
        assert!(named_python.is_file());
        assert!(freetoken::freetoken_launcher_path(&named_home).is_file());
        let after_named = InstalledComponentRegistry::load();
        assert!(after_named.get("named-metadata-only").is_none());
        assert!(after_named.get("freetoken").is_some());

        let named_ledger = named_home.join(".mlstack/installed.json");
        let mut no_change = fs::read(&named_ledger).unwrap();
        no_change.extend_from_slice(b"\n\n");
        fs::write(&named_ledger, &no_change).unwrap();
        std::env::set_var("MLSTACK_ENV_NAME", "project");
        let report = run(false);
        assert!(report.pip_uninstall_attempted.is_empty());
        assert_eq!(fs::read(&named_ledger).unwrap(), no_change,
            "a named no-op must not rewrite the ledger");

        let malformed = b"{ invalid JSON: don't erase this evidence";
        fs::write(&named_ledger, malformed).unwrap();
        let report = run(false);
        std::env::remove_var("MLSTACK_ENV_NAME");
        assert!(report.pip_uninstall_attempted.is_empty());
        assert!(report.warnings.iter().any(|warning| warning.contains("no scoped cleanup was performed")));
        assert_eq!(fs::read(&named_ledger).unwrap(), malformed);
        assert_eq!(host_calls.get(), before_named);
        assert!(!attempted.exists(), "uninstall invoked an ambient interpreter or host command");
    }

    #[test]
    fn uninstall_final_purge_revalidation_refuses_new_named_env_and_fresh_ledger() {
        use std::fs;
        let home = tempfile::tempdir().unwrap();
        let root = home.path().join(".mlstack");
        fs::create_dir(&root).unwrap();
        let receipts = root.join("installed.json");
        fs::write(&receipts, r#"{"components":[]}"#).unwrap();
        assert!(revalidate_data_purge(&root, true).unwrap());

        let new_env = root.join("envs/new-named");
        fs::create_dir_all(&new_env).unwrap();
        assert!(revalidate_data_purge(&root, true).unwrap_err().to_string().contains("named environments"));
        fs::remove_dir(new_env).unwrap();

        fs::write(&receipts, r#"{"components":[{"id":"fresh-receipt"}]}"#).unwrap();
        assert!(revalidate_data_purge(&root, true).unwrap_err().to_string().contains("receipts now exist"));
        fs::write(&receipts, b"{}").unwrap();
        assert!(revalidate_data_purge(&root, true).unwrap_err().to_string().contains("no components array"));
        fs::write(&receipts, r#"{"components":[{"id":"first"}],"components":[]}"#).unwrap();
        assert!(revalidate_data_purge(&root, true).unwrap_err().to_string().contains("duplicate field"));
    }

    #[test]
    fn uninstall_absence_classification_rejects_inspection_errors() {
        use std::io::{Error, ErrorKind};
        let path = Path::new("/fixture/.mlstack/global");
        assert!(!managed_directory_exists(path, Err(Error::from(ErrorKind::NotFound))).unwrap());
        for kind in [ErrorKind::PermissionDenied, ErrorKind::NotADirectory, ErrorKind::Other] {
            assert!(managed_directory_exists(path, Err(Error::from(kind))).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn uninstall_target_preserves_python_symlink_but_rejects_replaced_venv_and_bin() {
        use std::{fs, os::unix::fs::symlink};
        let home = tempfile::tempdir().unwrap();
        let original = home.path().join("original");
        fs::create_dir_all(original.join("bin")).unwrap();
        let base = home.path().join("base-python");
        fs::write(&base, "").unwrap();
        symlink(base, original.join("bin/python")).unwrap();
        let real = original.canonicalize().unwrap();
        assert!(validate_removal_target(&original.join("bin/python"), &real));
        let replaced = home.path().join("replaced");
        symlink(&original, &replaced).unwrap();
        assert!(!validate_removal_target(&replaced.join("bin/python"), &real));
        let other = home.path().join("other");
        fs::create_dir(&other).unwrap();
        symlink(original.join("bin"), other.join("bin")).unwrap();
        assert!(!validate_removal_target(&other.join("bin/python"), &other.canonicalize().unwrap()));
    }

    #[cfg(unix)]
    #[test]
    fn sdk_uninstall_respects_markers_and_exact_active_generation() {
        use crate::installers::components::rocm::{THEROCK_GENERATION_OWNER_MAGIC, THEROCK_GENERATION_OWNER_SUFFIX};
        use std::{fs, os::unix::fs::symlink};
        let home = tempfile::tempdir().unwrap();
        let root = home.path().join(".mlstack/rocm");
        let generations = root.join(".generations");
        let removed = generations.join("7.14.1-abcd");
        let retained = generations.join("7.14.1-userUnowned");
        fs::create_dir_all(removed.join("venv")).unwrap();
        fs::create_dir_all(retained.join("venv")).unwrap();
        let marker = generations.join(format!("7.14.1-abcd{THEROCK_GENERATION_OWNER_SUFFIX}"));
        fs::write(&marker, THEROCK_GENERATION_OWNER_MAGIC).unwrap();
        let active = root.join("7.14.1.active");
        symlink(".generations/7.14.1-abcd/venv", &active).unwrap();
        let mut report = UninstallReport::default();
        let (did_remove, complete) = remove_owned_therock_generations(home.path(), &[], &mut report);
        assert!(complete, "{:?}", report.warnings);
        assert_eq!(did_remove, vec![removed.clone()]);
        assert!(!removed.exists() && !marker.exists() && fs::symlink_metadata(active).is_err());
        assert!(retained.is_dir());
    }

    #[test]
    fn build_system_purge_cmd_apt_when_present() {
        // Only meaningful on a Debian host; just ensure it doesn't panic and
        // returns either Some(apt...) or None.
        let cmd = build_system_purge_cmd(&["rocm-hip-sdk"]);
        if command_on_path("apt") {
            let (pm, args) = cmd.expect("apt present");
            assert_eq!(pm, "apt");
            assert!(args.contains(&"purge".to_string()));
            assert!(args.contains(&"rocm-hip-sdk".to_string()));
        }
    }

    #[test]
    fn strip_sourcing_removes_mlstack_lines() {
        let dir = tempfile::tempdir().unwrap();
        let rc = dir.path().join(".bashrc");
        std::fs::write(
            &rc,
            "# my rc\nsource \"$HOME/.mlstack_env\"\nexport FOO=bar\n. ~/.mlstack_env\n",
        )
        .unwrap();
        let mut report = UninstallReport::default();
        strip_shell_sourcing(dir.path(), &mut report);
        let after = std::fs::read_to_string(&rc).unwrap();
        assert!(
            !after.contains(".mlstack_env"),
            "sourcing lines removed: {after}"
        );
        assert!(
            after.contains("export FOO=bar"),
            "other lines preserved: {after}"
        );
        assert_eq!(report.sourcing_lines_stripped.len(), 1);
        // Trailing newline preserved (original ended with '\n').
        assert!(
            after.ends_with('\n'),
            "trailing newline preserved: {after:?}"
        );
    }

    #[test]
    fn strip_sourcing_preserves_non_source_mentions() {
        // D1 regression: a comment / echo / assignment that merely MENTIONS
        // .mlstack_env is NOT a source line and must be kept. The old
        // `t.contains(".")` matched the dot in the filename and dropped these.
        let dir = tempfile::tempdir().unwrap();
        let rc = dir.path().join(".bashrc");
        let original = "# see ~/.mlstack_env for env\necho loaded .mlstack_env\nMLSTACK_ENV_FILE=.mlstack_env\n";
        std::fs::write(&rc, original).unwrap();
        let mut report = UninstallReport::default();
        strip_shell_sourcing(dir.path(), &mut report);
        let after = std::fs::read_to_string(&rc).unwrap();
        assert_eq!(
            report.sourcing_lines_stripped.len(),
            0,
            "no source lines, no rewrite: {after:?}"
        );
        // File untouched (changed == false → no write at all).
        assert!(
            after.contains("# see ~/.mlstack_env for env"),
            "comment preserved: {after}"
        );
        assert!(
            after.contains("MLSTACK_ENV_FILE=.mlstack_env"),
            "assignment preserved: {after}"
        );
    }

    #[test]
    fn remove_freetoken_artifacts_removes_venv_and_launcher() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let venv = freetoken::freetoken_default_venv_dir(home);
        let venv_bin = venv.join("bin");
        std::fs::create_dir_all(&venv_bin).unwrap();
        // Uninstall only deletes something it can prove is a virtualenv.
        std::fs::write(venv.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();
        std::fs::write(venv_bin.join("python"), "").unwrap();
        std::fs::write(venv_bin.join("ft"), "").unwrap();
        let launcher = freetoken::freetoken_launcher_path(home);
        std::fs::create_dir_all(launcher.parent().unwrap()).unwrap();
        std::fs::write(&launcher, "#!/bin/sh\n# rusty-stack freetoken launcher\n").unwrap();
        // Data that must SURVIVE an ordinary uninstall.
        let clone = home.join(".mlstack/freetoken/README.md");
        std::fs::create_dir_all(clone.parent().unwrap()).unwrap();
        std::fs::write(&clone, "source").unwrap();
        let log = home.join(".mlstack/logs/freetoken.log");
        std::fs::create_dir_all(log.parent().unwrap()).unwrap();
        std::fs::write(&log, "log").unwrap();

        let mut report = UninstallReport::default();
        remove_freetoken_artifacts(home, None, None, &mut report);

        assert!(!freetoken::freetoken_default_venv_dir(home).exists());
        assert!(!launcher.exists());
        assert_eq!(
            report.env_files_removed.len(),
            2,
            "{:?}",
            report.env_files_removed
        );
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        // Logs, caches and the clone are not install receipts.
        assert!(clone.exists(), "the clone is user data");
        assert!(log.exists(), "logs survive");
    }

    #[test]
    fn freetoken_uninstall_removes_superseded_marked_generations_only() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let candidate = freetoken::FreetokenGenerationCandidate::new(home).unwrap();
        let old_generation = candidate.venv_dir.parent().unwrap().to_path_buf();
        std::fs::create_dir_all(candidate.venv_dir.join("bin")).unwrap();
        std::fs::write(candidate.venv_dir.join("pyvenv.cfg"), "home = /usr/bin\n").unwrap();
        candidate.retain();
        // Model an earlier partial removal that deleted in-tree markers/config
        // before failing; the external ownership receipt must still enable retry.
        std::fs::remove_file(old_generation.join(".rusty-stack-freetoken-generation")).unwrap();
        std::fs::remove_file(old_generation.join("venv/pyvenv.cfg")).unwrap();
        let unrelated = home.join(".mlstack/venvs/freetoken-generation-user");
        std::fs::create_dir_all(&unrelated).unwrap();
        std::fs::write(unrelated.join("important.txt"), "keep").unwrap();

        let mut report = UninstallReport::default();
        assert!(remove_freetoken_artifacts(home, None, None, &mut report));
        assert!(!old_generation.exists(), "superseded Rusty generation remains");
        assert_eq!(std::fs::read(unrelated.join("important.txt")).unwrap(), b"keep");
    }

    #[test]
    fn partial_freetoken_uninstall_keeps_custom_location_receipt_for_retry() {
        use crate::core::registry::{InstalledComponent, InstalledComponentRegistry};
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let custom = home.join(".mlstack/venvs/freetoken-custom");
        std::fs::create_dir_all(custom.join("bin")).unwrap();
        std::fs::write(custom.join("pyvenv.cfg"), "home=/usr/bin\n").unwrap();
        std::fs::write(custom.join("bin/python"), "").unwrap();
        let launcher = freetoken::freetoken_launcher_path(home);
        // An unexpected directory at the launcher path is refused, so the
        // registry must keep the custom venv's only durable location receipt.
        std::fs::create_dir_all(&launcher).unwrap();
        let mut registry = InstalledComponentRegistry::default();
        registry.mark_installed(InstalledComponent {
            id: "freetoken".into(),
            version: None,
            source_index: None,
            location: Some(custom.to_string_lossy().into_owned()),
            sealed: false,
            installed_at: None,
            pip_packages: vec!["freetoken".into()],
        });
        registry.mark_installed(InstalledComponent {
            id: "other".into(),
            version: None,
            source_index: None,
            location: Some("elsewhere".into()),
            sealed: false,
            installed_at: None,
            pip_packages: vec![],
        });
        let mut report = UninstallReport::default();
        assert!(!remove_freetoken_artifacts(
            home,
            None,
            Some(custom.to_string_lossy().into_owned()),
            &mut report
        ));
        registry.retain_only_freetoken();
        assert_eq!(
            registry
                .get("freetoken")
                .and_then(|r| r.location.as_deref()),
            Some(custom.to_str().unwrap())
        );
        assert!(registry.get("other").is_none());
        assert!(report
            .warnings
            .iter()
            .any(|w| w.contains("launcher") && w.contains("directory")));
        // After the operator removes the obstruction, retrying with the retained
        // receipt succeeds. The venv was already removed by the first pass.
        std::fs::remove_dir(&launcher).unwrap();
        let mut retry_report = UninstallReport::default();
        assert!(remove_freetoken_artifacts(
            home,
            None,
            registry.get("freetoken").and_then(|r| r.location.clone()),
            &mut retry_report,
        ));
        assert!(retry_report.warnings.is_empty());
    }

    /// A probe override is not used as a deletion target. The unrelated
    /// `~/.local` interpreter/tree survives, while the known dedicated launcher
    /// can still be removed.
    #[test]
    fn remove_freetoken_artifacts_refuses_override_outside_managed_root() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let local_bin = home.join(".local/bin");
        std::fs::create_dir_all(&local_bin).unwrap();
        let python_link = local_bin.join("python");
        std::fs::write(&python_link, "").unwrap();
        // Untouched bystander: proof the recursive delete never ran.
        let bystander = home.join(".local/lib/precious.txt");
        std::fs::create_dir_all(bystander.parent().unwrap()).unwrap();
        std::fs::write(&bystander, "do not delete me").unwrap();
        let launcher = freetoken::freetoken_launcher_path(home);
        std::fs::create_dir_all(launcher.parent().unwrap()).unwrap();
        std::fs::write(&launcher, "#!/bin/sh\n# rusty-stack freetoken launcher\n").unwrap();

        let mut report = UninstallReport::default();
        remove_freetoken_artifacts(home, python_link.to_str(), None, &mut report);

        assert!(
            home.join(".local").exists(),
            "~/.local must survive an uninstall"
        );
        assert!(bystander.exists(), "nothing under ~/.local may be deleted");
        assert!(python_link.exists(), "the interpreter must survive");
        assert!(report.warnings.is_empty(), "{:?}", report.warnings);
        // The launcher is still a legitimate managed artifact.
        assert!(
            !launcher.exists(),
            "the launcher is inside the managed root"
        );
    }

    /// Traversal in a probe override is not an install receipt and is never
    /// followed by uninstall.
    #[test]
    fn remove_freetoken_artifacts_refuses_parent_dir_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let escaped = home.join(".mlstack/../.local/venv");
        std::fs::create_dir_all(&escaped).unwrap();
        std::fs::write(escaped.join("pyvenv.cfg"), "").unwrap();
        let override_python = escaped.join("bin/python");

        let mut report = UninstallReport::default();
        remove_freetoken_artifacts(home, override_python.to_str(), None, &mut report);

        assert!(escaped.exists(), "'..' must never authorise a delete");
        assert!(
            report.warnings.is_empty(),
            "override is only a probe hint: {:?}",
            report.warnings
        );
    }

    /// A directory inside the managed root that is NOT a venv (no `pyvenv.cfg`)
    /// is not ours to delete — e.g. an override pointing at `~/.mlstack` itself.
    #[test]
    fn remove_freetoken_artifacts_refuses_non_venv_inside_root() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let not_a_venv = home.join(".mlstack/venvs/not-a-venv");
        std::fs::create_dir_all(not_a_venv.join("bin")).unwrap();
        let sentinel = not_a_venv.join("keep.txt");
        std::fs::write(&sentinel, "keep").unwrap();

        let mut report = UninstallReport::default();
        remove_freetoken_artifacts(
            home,
            not_a_venv.join("bin/python").to_str(),
            None,
            &mut report,
        );

        assert!(sentinel.exists(), "non-venv directories are not receipts");
        assert!(
            report.warnings.is_empty(),
            "override is only a probe hint: {:?}",
            report.warnings
        );
    }

    #[test]
    fn remove_freetoken_artifacts_is_a_noop_when_absent() {
        let dir = tempfile::tempdir().unwrap();
        let mut report = UninstallReport::default();
        remove_freetoken_artifacts(dir.path(), None, None, &mut report);
        assert!(report.env_files_removed.is_empty());
        assert!(
            report.warnings.is_empty(),
            "absent artifacts are not errors"
        );
    }

    #[test]
    fn remove_freetoken_artifacts_never_recurses_into_launcher_directory() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let launcher = freetoken::freetoken_launcher_path(home);
        let precious = launcher.join("valuable-data");
        std::fs::create_dir_all(&launcher).unwrap();
        std::fs::write(&precious, "keep").unwrap();
        let mut report = UninstallReport::default();
        remove_freetoken_artifacts(home, None, None, &mut report);
        assert!(
            precious.is_file(),
            "launcher directory must never be recursively removed"
        );
        assert!(report.warnings.iter().any(|w| w.contains("is a directory")));
    }

    /// A refused override that does not exist is simply "not installed" — it
    /// must not emit a warning for a venv the operator never had.
    #[test]
    fn remove_freetoken_artifacts_absent_override_is_silent() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let mut report = UninstallReport::default();
        remove_freetoken_artifacts(home, Some("/nonexistent/bin/python"), None, &mut report);
        assert!(report.env_files_removed.is_empty());
        assert!(
            report.warnings.is_empty(),
            "an absent override is not an error: {:?}",
            report.warnings
        );
    }

    #[test]
    fn remove_env_files_deletes_targets() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".mlstack_env"), "x").unwrap();
        let mut report = UninstallReport::default();
        remove_env_files(dir.path(), &mut report);
        assert!(!dir.path().join(".mlstack_env").exists());
        assert!(!report.env_files_removed.is_empty());
    }
}
