//! ROCm installer — ports `scripts/install_rocm.sh`.
//!
//! Constructs correct apt/dnf/pacman commands per distro family, with
//! channel selection (Legacy/Stable/Latest) producing correct version
//! pins and repository URLs.
//!
//! # Validation Assertions
//!
//! - **VAL-INSTALL-001**: ROCm installer correct package commands per distro
//! - **VAL-INSTALL-002**: ROCm channel selection correct version pins and repo URLs

use crate::installers::common::DistroFacade;
use std::fmt;
use std::path::{Path, PathBuf};

/// Return the AMD-supported Ubuntu codename for the legacy `amdgpu-install`
/// distribution endpoint. Debian's apt package manager is not enough to make
/// that endpoint valid; unsupported versions must not be pointed at Noble.
fn legacy_ubuntu_codename(distro: &DistroFacade) -> Result<&'static str, String> {
    if distro.id() != "ubuntu" {
        return Err(format!("Legacy ROCm apt installer supports Ubuntu 22.04/24.04 only, not {} {}", distro.id(), distro.version()));
    }
    match distro.version().split('.').next().unwrap_or("") {
        "22" if distro.version().starts_with("22.04") => Ok("jammy"),
        "24" if distro.version().starts_with("24.04") => Ok("noble"),
        _ => Err(format!("Legacy ROCm apt installer does not support Ubuntu {}", distro.version())),
    }
}

/// A single, verified TheRock SDK installation. The Python interpreter and SDK
/// prefix are discovered together from the same site-packages directory so
/// callers cannot accidentally combine metadata from one wheel with payload
/// files from another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TheRockSdk {
    pub python: PathBuf,
    pub prefix: PathBuf,
    pub version: String,
}

fn valid_therock_version(version: &str) -> bool {
    let mut parts = version.split('.');
    (0..3).all(|_| {
        parts.next().is_some_and(|part| {
            !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit())
        })
    }) && parts.next().is_none()
}

fn real_directory(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|metadata| metadata.is_dir())
}

pub(crate) const THEROCK_GENERATION_OWNER_SUFFIX: &str = ".rusty-owned";
pub(crate) const THEROCK_GENERATION_OWNER_MAGIC: &[u8] = b"rusty-therock-sdk-v1\n";

/// Stable advisory lock shared by wheel staging and explicit cleanup. Do not
/// remove the lock inode itself, or two callers can acquire different locks.
pub(crate) fn lock_therock_sdk_root(root: &Path) -> anyhow::Result<std::fs::File> {
    use anyhow::Context;
    anyhow::ensure!(real_directory(root), "ROCm SDK root is not a real directory: {}", root.display());
    let lock_path = root.join(".rusty-sdk.lock");
    match lock_path.symlink_metadata() {
        Ok(metadata) if metadata.is_file() => {}
        Ok(_) => anyhow::bail!("ROCm SDK lock is not a regular file: {}", lock_path.display()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true);
    #[cfg(all(unix, feature = "unix-deps"))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let lock = options.open(&lock_path)
        .with_context(|| format!("open ROCm SDK lock {}", lock_path.display()))?;
    anyhow::ensure!(lock.metadata()?.is_file(), "ROCm SDK lock is not a regular file: {}", lock_path.display());
    lock.try_lock()
        .map_err(|error| anyhow::anyhow!("ROCm SDK install/uninstall could not acquire {}: {error}; retry once the other operation finishes", lock_path.display()))?;
    Ok(lock)
}

fn ensure_sdk_directory(dir: &Path) -> anyhow::Result<()> {
    match std::fs::create_dir(dir) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && real_directory(dir) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Select one immutable generation without following pointers outside its
/// managed root. Historical installations were direct version directories;
/// continue to use those until a successful repair publishes a generation.
fn resolve_therock_sdk_venv(home: &Path, version: &str) -> Option<PathBuf> {
    if !valid_therock_version(version) {
        return None;
    }
    let mlstack = home.join(".mlstack");
    let root = mlstack.join("rocm");
    if !real_directory(&mlstack) || !real_directory(&root) {
        return None;
    }
    match root.join(format!("{version}.active")).read_link() {
        Ok(target) => {
            let mut parts = target.components();
            use std::path::Component::Normal;
            let (Some(Normal(generations)), Some(Normal(id)), Some(Normal(venv)), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return None;
            };
            let id = id.to_str()?;
            let nonce = id.strip_prefix(version)?.strip_prefix('-')?;
            if generations != ".generations"
                || venv != "venv"
                || nonce.is_empty()
                || !nonce.bytes().all(|byte| byte.is_ascii_alphanumeric())
            {
                return None;
            }
            let generations = root.join(generations);
            let generation = generations.join(id);
            let venv = generation.join(venv);
            (real_directory(&generations) && real_directory(&generation) && real_directory(&venv))
                .then_some(venv)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let historical = root.join(version);
            real_directory(&historical).then_some(historical)
        }
        Err(_) => None,
    }
}

const THEROCK_DEVEL_RECEIPT: &str = ".rusty-therock-devel-prefix";

/// The vendor creates files and links in the staged environment. Readers
/// subsequently validate this receipt and layout without invoking the SDK CLI.
fn validate_therock_devel_prefix(python_site: &Path, prefix: &Path) -> Option<PathBuf> {
    let prefix = prefix.canonicalize().ok()?;
    if prefix.parent() != Some(python_site)
        || !prefix.file_name()?.to_str()?.starts_with("_rocm_sdk_devel")
    {
        return None;
    }
    let contains = |path: &Path| {
        path.is_file() && path.canonicalize().is_ok_and(|real| real.starts_with(python_site))
    };
    for path in ["bin/hipcc", "bin/rocminfo", "include/hip/hip_runtime.h"] {
        if !contains(&prefix.join(path)) {
            return None;
        }
    }
    // TheRock has shipped both ordinary and host-triplet CMake paths.
    let is_hip_cmake = |root: &Path| {
        contains(&root.join("hip/hip-config.cmake"))
            || contains(&root.join("hip-lang/hip-lang-config.cmake"))
    };
    let cmake_exists = ["lib", "lib64"].iter().any(|lib| {
        let lib = prefix.join(lib);
        is_hip_cmake(&lib.join("cmake"))
            || std::fs::read_dir(&lib).is_ok_and(|entries| {
                entries.filter_map(Result::ok).any(|entry| is_hip_cmake(&entry.path().join("cmake")))
            })
    });
    cmake_exists.then_some(prefix)
}

fn recorded_therock_devel_sdk(venv: &Path, version: &str) -> Option<TheRockSdk> {
    let receipt = venv.join(THEROCK_DEVEL_RECEIPT);
    let meta = receipt.symlink_metadata().ok()?;
    if !meta.is_file() || meta.len() > 1024 {
        return None;
    }
    let recorded = std::fs::read_to_string(receipt).ok()?;
    let relative = Path::new(recorded.trim_end_matches(['\n', '\r']));
    if !relative.components().all(|component| matches!(component, std::path::Component::Normal(_))) {
        return None;
    }
    let venv = venv.canonicalize().ok()?;
    let prefix = venv.join(relative);
    let site = prefix.parent()?.canonicalize().ok()?;
    if !site.starts_with(&venv) || site.file_name()? != "site-packages" {
        return None;
    }
    let prefix = validate_therock_devel_prefix(&site, &prefix)?;
    let python = venv.join("bin/python");
    python.is_file().then(|| TheRockSdk { python, prefix, version: version.to_string() })
}

fn run_staged_therock_command(
    mut command: std::process::Command,
    label: &str,
    timeout: std::time::Duration,
) -> anyhow::Result<std::process::Output> {
    let output = crate::proc_util::run_command_timeout(&mut command, label, timeout)
        .ok_or_else(|| anyhow::anyhow!("{label} could not run or exceeded its probe budget"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if stderr.trim().is_empty() { stdout.trim() } else { stderr.trim() };
        let short_detail: String = detail.chars().take(1200).collect();
        anyhow::bail!("{label} failed ({}): {short_detail}", output.status);
    }
    Ok(output)
}

fn validate_staged_rocminfo(sdk: &TheRockSdk) -> anyhow::Result<()> {
    use anyhow::Context;
    let mut cmd = std::process::Command::new(sdk.prefix.join("bin/rocminfo"));
    cmd.env("ROCM_PATH", &sdk.prefix)
        .env("ROCM_HOME", &sdk.prefix)
        .env("HIP_PATH", &sdk.prefix)
        .env_remove("HSA_OVERRIDE_GFX_VERSION")
        .env_remove("HIP_CLANG_PATH")
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("LD_PRELOAD");
    for name in ["ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"] {
        cmd.env_remove(name);
    }
    let output = run_staged_therock_command(
        cmd,
        "staged TheRock rocminfo",
        std::time::Duration::from_secs(30),
    ).context("The old SDK remains active. Check AMDGPU/KFD availability and the current user's render/video access; group changes require a new login")?;
    anyhow::ensure!(
        crate::gpu::parse_rocminfo_text(&String::from_utf8_lossy(&output.stdout))
            .iter().any(|agent| agent.is_gpu && agent.gfx_arch.is_some()),
        "staged TheRock rocminfo did not report an AMD GPU agent; old SDK remains active"
    );
    Ok(())
}

/// A staged venv stays at its final path from creation onward. Relocating it
/// after installing wheels would invalidate their absolute shebangs. Only the
/// active pointer moves; prior generations may still be used by open shells.
pub(crate) struct StagedTheRockSdk {
    root: PathBuf,
    generation: Option<tempfile::TempDir>,
    owner_marker: PathBuf,
    version: String,
    _lock: std::fs::File,
}

impl StagedTheRockSdk {
    pub(crate) fn new(home: &Path, version: &str) -> anyhow::Result<Self> {
        anyhow::ensure!(valid_therock_version(version), "invalid TheRock SDK version {version}");
        let mlstack = home.join(".mlstack");
        let root = mlstack.join("rocm");
        let generations = root.join(".generations");
        ensure_sdk_directory(&mlstack)?;
        ensure_sdk_directory(&root)?;
        let lock = lock_therock_sdk_root(&root)?;
        ensure_sdk_directory(&generations)?;
        let generation = tempfile::Builder::new()
            .prefix(&format!("{version}-"))
            .tempdir_in(&generations)?;
        let id = generation.path().file_name().and_then(|name| name.to_str())
            .ok_or_else(|| anyhow::anyhow!("invalid ROCm SDK generation ID"))?;
        let owner_marker = generations.join(format!("{id}{THEROCK_GENERATION_OWNER_SUFFIX}"));
        let mut marker = std::fs::OpenOptions::new().write(true).create_new(true).open(&owner_marker)?;
        if let Err(error) = std::io::Write::write_all(&mut marker, THEROCK_GENERATION_OWNER_MAGIC)
            .and_then(|_| marker.sync_all())
        {
            let _ = std::fs::remove_file(&owner_marker);
            return Err(error.into());
        }
        Ok(Self {
            root, generation: Some(generation), owner_marker, version: version.to_string(), _lock: lock,
        })
    }

    fn generation_path(&self) -> &Path {
        self.generation.as_ref().expect("generation is being prepared").path()
    }

    pub(crate) fn venv(&self) -> PathBuf {
        self.generation_path().join("venv")
    }

    /// Prove uv created an isolated venv at the exact target before running
    /// pip, and return the selected interpreter's own site-packages directory.
    pub(crate) fn python_site(&self) -> anyhow::Result<PathBuf> {
        let venv = self.venv();
        let expected = venv.canonicalize()?;
        let config = std::fs::read_to_string(venv.join("pyvenv.cfg"))?;
        anyhow::ensure!(real_directory(&venv) && config.lines().filter_map(|line| line.split_once('='))
            .any(|(key, value)| key.trim() == "include-system-site-packages" && value.trim() == "false"),
            "staged ROCm SDK did not create its own isolated Python venv");
        let mut command = std::process::Command::new(venv.join("bin/python"));
        command.args(["-I", "-c", concat!(
            "import os, sys, sysconfig\n",
            "root = os.path.realpath(sys.prefix)\n",
            "site = os.path.realpath(sysconfig.get_path('purelib'))\n",
            "if (sys.prefix == sys.base_prefix or root != sys.argv[1]\n",
            "        or os.path.commonpath((site, root)) != root or site == root):\n",
            "    sys.exit(1)\n",
            "print(site)\n",
        )]).arg(&expected);
        let output = crate::proc_util::run_command_timeout(
            &mut command,
            "verify staged ROCm SDK Python environment",
            std::time::Duration::from_secs(10),
        ).filter(|output| output.status.success())
            .ok_or_else(|| anyhow::anyhow!("staged ROCm SDK Python does not target {}", venv.display()))?;
        let site = PathBuf::from(std::str::from_utf8(&output.stdout)?.trim_end_matches(['\n', '\r']));
        anyhow::ensure!(site != expected && site.starts_with(&expected),
            "staged ROCm SDK Python returned a site outside {}", venv.display());
        Ok(site)
    }

    /// Initialize the vendor devel layout and attest the exact staged SDK
    /// before ever exposing it through the version pointer.
    pub(crate) fn publish_verified(self, python_site: &Path) -> anyhow::Result<()> {
        use anyhow::Context;
        let version = self.version.clone();
        self.publish(|venv| {
            let venv_root = venv.canonicalize()?;
            anyhow::ensure!(
                python_site.starts_with(&venv_root) && python_site.file_name().is_some_and(|name| name == "site-packages"),
                "staged TheRock Python site does not belong to the staged venv"
            );
            let python = venv.join("bin/python");
            let vendor = |args: &[&str], label: &str, seconds: u64| {
                let mut cmd = std::process::Command::new(&python);
                cmd.args(["-I", "-m", "rocm_sdk"]).args(args).env("VIRTUAL_ENV", venv)
                    .env_remove("LD_LIBRARY_PATH").env_remove("LD_PRELOAD");
                run_staged_therock_command(cmd, label, std::time::Duration::from_secs(seconds))
            };
            let observed = vendor(&["version"], "staged TheRock SDK version", 15)?;
            anyhow::ensure!(std::str::from_utf8(&observed.stdout)?.trim() == version,
                "staged TheRock SDK package did not report expected version {version}");
            vendor(&["init"], "initialize staged TheRock development links", 180)?;
            let root = vendor(&["path", "--root"], "locate initialized staged TheRock prefix", 60)?;
            let root = Path::new(std::str::from_utf8(&root.stdout)?.trim_end_matches(['\n', '\r']));
            anyhow::ensure!(root.is_absolute(),
                "staged TheRock returned a non-absolute development prefix");
            let prefix = validate_therock_devel_prefix(python_site, root)
                .context("staged TheRock development prefix is outside its verified Python site or lacks HIP headers, CMake files, or runtime tools")?;
            let sdk = TheRockSdk { python, prefix, version };
            anyhow::ensure!(crate::component_status::therock_sdk_probe(&sdk),
                "staged TheRock hipcc failed verification; old SDK remains active");
            validate_staged_rocminfo(&sdk)?;
            let relative = sdk.prefix.strip_prefix(&venv_root)?;
            let mut receipt = std::fs::OpenOptions::new().write(true).create_new(true)
                .open(venv.join(THEROCK_DEVEL_RECEIPT))?;
            std::io::Write::write_all(&mut receipt, relative.as_os_str().as_encoded_bytes())?;
            Ok(())
        })
    }

    fn publish(mut self, verify: impl FnOnce(&Path) -> anyhow::Result<()>) -> anyhow::Result<()> {
        verify(&self.venv())?;
        #[cfg(unix)]
        {
            let pointer = self.root.join(format!("{}.active", self.version));
            match pointer.symlink_metadata() {
                Ok(metadata) if metadata.file_type().is_symlink() => {}
                Ok(_) => anyhow::bail!("refusing to replace non-symlink SDK pointer {}", pointer.display()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
            let target = PathBuf::from(".generations")
                .join(self.generation_path().file_name().expect("temp generation has a name"))
                .join("venv");
            let pending = self.generation_path().join(".activate");
            std::os::unix::fs::symlink(target, &pending)?;
            // Same filesystem and no intermediate unlinked state. On any
            // pre-publication failure, the guard removes only this attempt.
            std::fs::rename(pending, pointer)?;
            let _ = self.generation.take().expect("generation is being published").keep();
            Ok(())
        }
        #[cfg(not(unix))]
        anyhow::bail!("TheRock SDK activation is only supported on Unix")
    }
}

impl Drop for StagedTheRockSdk {
    fn drop(&mut self) {
        if let Some(generation) = self.generation.take() {
            // Keep the sidecar if removal fails; uninstall can retry even
            // after a partially removed directory no longer has its receipt.
            if generation.close().is_ok() {
                let _ = std::fs::remove_file(&self.owner_marker);
            }
        }
    }
}

/// Locate the selected TheRock SDK only when one site-packages tree contains
/// matching wheel metadata and the complete SDK payload. We intentionally do
/// not infer a prefix from a different Python site's `_rocm_sdk_core` folder.
pub fn active_therock_sdk(home: &Path, version: &str) -> Option<TheRockSdk> {
    let venv = resolve_therock_sdk_venv(home, version)?;
    if venv.file_name().is_some_and(|name| name == "venv") {
        return recorded_therock_devel_sdk(&venv, version);
    }
    // Only historical direct version directories can fall back to core; a
    // modern generation missing its attested devel receipt is not complete.
    therock_sdk_in_venv(&venv, version)
}

pub(crate) fn therock_sdk_in_venv(venv: &Path, version: &str) -> Option<TheRockSdk> {
    let python = venv.join("bin/python");
    if !python.is_file() {
        return None;
    }
    let normalized = version.replace('.', "_");
    let py_dirs = std::fs::read_dir(venv.join("lib")).ok()?;
    for py in py_dirs.filter_map(Result::ok) {
        let site = py.path().join("site-packages");
        let sdk = site.join("_rocm_sdk_core");
        let matching_dist = std::fs::read_dir(&site).ok().is_some_and(|entries| {
            entries.filter_map(Result::ok).any(|entry| {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                (name.starts_with(&format!("rocm_sdk_core-{version}"))
                    || name.starts_with(&format!("rocm_sdk_core_{normalized}")))
                    && name.ends_with(".dist-info")
            })
        });
        if !matching_dist
            || !matches!(
                std::fs::read_to_string(sdk.join(".info/version")),
                Ok(installed) if installed.trim() == version
            )
            || !sdk.join("bin/hipcc").is_file()
        {
            continue;
        }
        let has_library = std::fs::read_dir(sdk.join("lib")).is_ok_and(|entries| {
            entries.filter_map(Result::ok).any(|entry| {
                entry.path().is_file()
                    && entry.file_name().to_string_lossy().to_ascii_lowercase().contains(".so")
            })
        });
        if has_library {
            return Some(TheRockSdk { python, prefix: sdk, version: version.to_string() });
        }
    }
    None
}

/// Return the root containing the actual TheRock SDK files.
pub fn active_therock_sdk_prefix(home: &Path, version: &str) -> Option<PathBuf> {
    active_therock_sdk(home, version).map(|sdk| sdk.prefix)
}

/// The venv Python remains necessary for interpreter-based SDK/version probes.
pub fn active_therock_sdk_python(home: &Path, version: &str) -> Option<PathBuf> {
    active_therock_sdk(home, version).map(|sdk| sdk.python)
}

// ===========================================================================
// Types
// ===========================================================================

/// Classic (amdgpu-install) ROCm fallback for the Legacy channel.
pub const LEGACY_FALLBACK_VERSION: &str = "7.2.3";
/// TheRock multi-arch apt/rpm repo root (ROCm 7.14+).
pub const THEROCK_REPO_ROOT: &str = "https://repo.amd.com/rocm/packages-multi-arch";
/// TheRock multi-arch apt GPG key.
pub const THEROCK_GPG_URL: &str = "https://repo.amd.com/rocm/packages-multi-arch/gpg/rocm.gpg";
/// Fingerprint of AMD's multi-arch repo signing key (verified after download).
pub const THEROCK_GPG_FINGERPRINT: &str = "D0F004A0025A1145C7807FCD0701EAC4D5E02107";
/// Default runfile build id in `rocm-installer-<ver>-<build>.run`.
pub const RUNFILE_BUILD_DEFAULT: &str = "7";
/// TheRock multi-arch pip index (7.14.x).
pub const THEROCK_PIP_INDEX: &str = "https://repo.amd.com/rocm/whl-multi-arch/";
/// ROCm 10.x preview pip index.
pub const PREVIEW_PIP_INDEX: &str = "https://stable.repo.amd.com/rocm/whl-next/";
/// TheRock tarball root.
pub const THEROCK_TARBALL_ROOT: &str = "https://repo.amd.com/rocm/tarball-multi-arch";
/// Runfile installer root.
pub const RUNFILE_ROOT: &str = "https://repo.radeon.com/installer/rocm-runfile-installer";

/// ROCm release channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RocmChannel {
    /// ROCm 7.2.4 (7.2.3 fallback) — classic amdgpu-install line (Legacy).
    Legacy,
    /// ROCm 7.14.0 — TheRock (Stable).
    Stable,
    /// ROCm 7.14.1 — TheRock (Latest, default).
    Latest,
    /// ROCm 10.1.0 — TheRock Core SDK preview (pip/tarball only).
    Preview,
}

impl fmt::Display for RocmChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RocmChannel::Legacy => write!(f, "legacy"),
            RocmChannel::Stable => write!(f, "stable"),
            RocmChannel::Latest => write!(f, "latest"),
            RocmChannel::Preview => write!(f, "preview"),
        }
    }
}

impl RocmChannel {
    /// Parse from a choice number (1-4).
    pub fn from_choice(choice: u8) -> Option<Self> {
        match choice {
            1 => Some(RocmChannel::Legacy),
            2 => Some(RocmChannel::Stable),
            3 => Some(RocmChannel::Latest),
            4 => Some(RocmChannel::Preview),
            _ => None,
        }
    }

    /// Parse a channel name (`ROCM_CHANNEL`); unknown values yield `None`.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "legacy" => Some(RocmChannel::Legacy),
            "stable" => Some(RocmChannel::Stable),
            "latest" => Some(RocmChannel::Latest),
            "preview" => Some(RocmChannel::Preview),
            _ => None,
        }
    }

    /// Channel the installer targets: `ROCM_CHANNEL` from the environment,
    /// else from `~/.mlstack_env`, else [`RocmChannel::Latest`]. Shared by the
    /// installer and `rusty-stack update` so both resolve the same target.
    pub fn configured() -> Self {
        // An invalid assignment at a higher-precedence source is authoritative:
        // it stops the search and yields the default, never a stale lower one.
        if let Ok(v) = std::env::var("ROCM_CHANNEL") {
            if !v.trim().is_empty() {
                return Self::parse(&v).unwrap_or(RocmChannel::Latest);
            }
        }
        for home in Self::env_file_homes() {
            if let Ok(body) = std::fs::read_to_string(std::path::Path::new(&home).join(".mlstack_env")) {
                if let Some(found) = Self::channel_assignment(&body) {
                    return found.unwrap_or(RocmChannel::Latest);
                }
            }
        }
        RocmChannel::Latest
    }

    /// Home directories to search for `.mlstack_env`, in the installer's
    /// precedence: `MLSTACK_USER_HOME`, `HOME`, then the invoking user's
    /// passwd home (`SUDO_USER`, `USER`, `LOGNAME`). Empty values are skipped.
    fn env_file_homes() -> Vec<String> {
        // Same resolver the installer uses, so planning and apply agree.
        // Mirror `resolve_mlstack_user_home`: HOME is the preferred candidate.
        let preferred = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        crate::installer::candidate_mlstack_homes(&preferred)
    }

    /// Last `ROCM_CHANNEL` assignment in an env file body. Understands plain
    /// `export ROCM_CHANNEL=x`, the guarded form written by the env generator
    /// (`if [ -z "${ROCM_CHANNEL:-}" ]; then export ROCM_CHANNEL=x; fi`), and
    /// fish `set -gx ROCM_CHANNEL x`.
    pub fn channel_from_env_body(body: &str) -> Option<Self> {
        Self::channel_assignment(body).flatten()
    }

    /// `None` = no assignment; `Some(None)` = last assignment has an invalid value.
    fn channel_assignment(body: &str) -> Option<Option<Self>> {
        // The last recognized assignment is authoritative even when its value
        // is invalid (caller then applies the default), so wrap in Some().
        body.lines().rev().find_map(|l| {
            let l = l.trim();
            if l.starts_with('#') {
                return None;
            }
            // Only genuine assignment statements: `export ROCM_CHANNEL=x`,
            // `ROCM_CHANNEL=x` (spaces around `=` tolerated), the guarded
            // `... then export ROCM_CHANNEL=x`, and fish
            // `set -gx ROCM_CHANNEL x`. Other lines (echo, etc.) are ignored.
            let stmt = l.rsplit(|c| c == ';').find(|p| p.contains("ROCM_CHANNEL")).unwrap_or(l);
            let stmt = stmt.trim();
            let stmt = ["then ", "or ", "and "]
                .iter()
                .find_map(|p| stmt.strip_prefix(p))
                .unwrap_or(stmt)
                .trim();
            let raw = if let Some(r) = stmt
                .strip_prefix("export ROCM_CHANNEL=")
                .or_else(|| stmt.strip_prefix("ROCM_CHANNEL="))
            {
                r
            } else if let Some(r) = stmt
                // Spaced form: `export ROCM_CHANNEL = stable` or
                // `ROCM_CHANNEL = "latest"` (must still be an assignment).
                .strip_prefix("export ROCM_CHANNEL")
                .or_else(|| stmt.strip_prefix("ROCM_CHANNEL"))
                .map(str::trim_start)
                .and_then(|r| r.strip_prefix('='))
                .map(str::trim_start)
            {
                r
            } else if let Some(r) = stmt
                .strip_prefix("set -gx ROCM_CHANNEL ")
                .or_else(|| stmt.strip_prefix("set -x ROCM_CHANNEL "))
                .or_else(|| stmt.strip_prefix("set -Ux ROCM_CHANNEL "))
            {
                r
            } else {
                return None;
            };
            let v = raw
                .trim_start()
                .split(|c: char| c.is_whitespace() || c == ';')
                .next()
                .unwrap_or("")
                .trim_matches(|c| c == '"' || c == '\'');
            Some(Self::parse(v))
        })
    }

    /// Channel for a detected ROCm version string.
    pub fn for_version(version: &str) -> Self {
        let mut it = version.split('.');
        let major: u32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        let minor: u32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        let patch: u32 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        match (major, minor) {
            (10.., _) => RocmChannel::Preview,
            (7, 14..) if patch >= 1 || minor > 14 => RocmChannel::Latest,
            (7, 14..) => RocmChannel::Stable,
            _ => RocmChannel::Legacy,
        }
    }

    /// Inverse of [`Self::version`] for update planning: the channel whose
    /// pinned version equals `version` (e.g. `"7.14.1"` → Latest, `"7.2.4"` →
    /// Legacy). `None` when no channel pins that exact version.
    pub fn for_version_to_channel(version: &str) -> Option<Self> {
        let v = version.trim();
        [
            RocmChannel::Legacy,
            RocmChannel::Stable,
            RocmChannel::Latest,
            RocmChannel::Preview,
        ]
        .into_iter()
        .find(|c| c.version() == v)
    }

    /// True for TheRock-based releases (7.14+), which use the multi-arch repos.
    pub fn is_therock(&self) -> bool {
        !matches!(self, RocmChannel::Legacy)
    }

    /// Get the ROCm version string for this channel.
    pub fn version(&self) -> &'static str {
        match self {
            RocmChannel::Legacy => "7.2.4",
            RocmChannel::Stable => "7.14.0",
            RocmChannel::Latest => "7.14.1",
            RocmChannel::Preview => "10.1.0",
        }
    }

    /// Get the ROCm directory path component for this channel.
    pub fn dir_path(&self) -> &'static str {
        self.version()
    }

    /// Get the classic package version string used in amdgpu-install names.
    /// Only meaningful for the Legacy channel; TheRock uses `therock_pkg_revision`.
    pub fn pkg_version(&self) -> &'static str {
        match self {
            RocmChannel::Legacy => "7.2.4.70204-1",
            RocmChannel::Stable => "7.14.0",
            RocmChannel::Latest => "7.14.1",
            RocmChannel::Preview => "10.1.0",
        }
    }

    /// Get the major.minor version (e.g., "7.14") for repo URLs and package names.
    pub fn major_minor(&self) -> &'static str {
        match self {
            RocmChannel::Legacy => "7.2",
            RocmChannel::Stable | RocmChannel::Latest => "7.14",
            RocmChannel::Preview => "10.1",
        }
    }

    /// Get the version for this channel, with optional manifest override.
    ///
    /// If a manifest is loaded, uses the manifest version for the "rocm" component.
    /// Falls back to the hardcoded version if no manifest or manifest doesn't contain rocm.
    pub fn version_from_manifest(manifest: &crate::core::manifest::Manifest) -> String {
        manifest
            .components
            .iter()
            .find(|c| c.id == "rocm")
            .map(|c| c.version.clone())
            .unwrap_or_else(|| RocmChannel::Latest.version().to_string())
    }

    /// Get the package version for this channel, with optional manifest override.
    ///
    /// Classic (<7.14) releases map `7.2.4` -> `7.2.4.70204-1`; TheRock releases
    /// use the bare version.
    pub fn pkg_version_from_manifest(manifest: &crate::core::manifest::Manifest) -> String {
        let version = Self::version_from_manifest(manifest);
        if version == "6.4.3" {
            return "6.4.60403-1".to_string();
        }
        let parts: Vec<&str> = version.split('.').collect();
        if parts.len() >= 3 {
            let major: u64 = parts[0].parse().unwrap_or(7);
            let minor: u64 = parts[1].parse().unwrap_or(2);
            let patch: u64 = parts[2].parse().unwrap_or(0);
            // Same classification as `for_version`, so 8.x/9.x stay classic.
            if RocmChannel::for_version(&version).is_therock() {
                return version;
            }
            let build = format!("{major}{minor:02}{patch:02}");
            format!("{}.{build}-1", version)
        } else {
            RocmChannel::Latest.pkg_version().to_string()
        }
    }
}

/// Installation type selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RocmInstallType {
    /// ROCm runtime + basic tools.
    Standard,
    /// ROCm runtime only.
    Minimal,
    /// ROCm + development tools + libraries.
    Full,
    /// Select specific components.
    Custom,
}

impl fmt::Display for RocmInstallType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RocmInstallType::Standard => write!(f, "standard"),
            RocmInstallType::Minimal => write!(f, "minimal"),
            RocmInstallType::Full => write!(f, "full"),
            RocmInstallType::Custom => write!(f, "custom"),
        }
    }
}

/// Configuration for the ROCm installer.
#[derive(Debug, Clone)]
pub struct RocmConfig {
    /// Selected ROCm channel.
    pub channel: RocmChannel,
    /// Installation type.
    pub install_type: RocmInstallType,
    /// Whether to force reinstall.
    pub force_reinstall: bool,
    /// Whether to run in dry-run mode.
    pub dry_run: bool,
    /// Target GPU architecture (e.g. `gfx1100`) for TheRock per-arch packages.
    pub gfx_arch: String,
    /// Use the 7.2.3 classic build instead of 7.2.4 on the Legacy channel.
    pub legacy_fallback: bool,
}

impl Default for RocmConfig {
    fn default() -> Self {
        Self {
            channel: RocmChannel::Latest,
            install_type: RocmInstallType::Standard,
            force_reinstall: false,
            dry_run: false,
            gfx_arch: "gfx1100".to_string(),
            legacy_fallback: false,
        }
    }
}

/// Constructed command for a package manager operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageCommand {
    /// The program to run (e.g., "sudo", "apt-get").
    pub program: String,
    /// Arguments to pass.
    pub args: Vec<String>,
}

impl PackageCommand {
    /// Format as a shell command string.
    pub fn to_command_string(&self) -> String {
        if self.args.is_empty() {
            self.program.clone()
        } else {
            format!("{} {}", self.program, self.args.join(" "))
        }
    }
}

/// Constructed repository configuration for ROCm.
#[derive(Debug, Clone)]
pub struct RepoConfig {
    /// Repository type (e.g., "ubuntu", "rhel", "sle").
    pub repo_type: String,
    /// Repository URL.
    pub url: String,
    /// GPG key URL.
    pub gpg_key_url: String,
    /// Target file path for the repo config.
    pub file_path: String,
}

// GnuPG's colon output puts the primary fingerprint after "pub" and
// signing subkey fingerprints after "sub". Accept exactly one public primary
// and only its own fingerprint, never a fingerprint on a subkey.
const THEROCK_PRIMARY_PIN_AWK: &str = r#"
    $1 == "pub" { primary++; pending = 1; next }
    $1 == "sec" || $1 == "ssb" { secret++; next }
    $1 == "sub" { pending = 0; next }
    $1 == "fpr" && pending {
        if ($10 == expected) matches++;
        pending = 0;
    }
    END { exit !(primary == 1 && matches == 1 && secret == 0) }
"#;

/// Fetch and normalize the one pinned AMD key before writing package trust.
/// The root-only scratch directory and GnuPG home are never shared between
/// installs; neither package manager ever reads the untrusted download.
fn therock_repo_key_script(destination: &str, rpm: bool) -> String {
    let export_format = if rpm { "--armor" } else { "" };
    let rpm_import = if rpm {
        r#"rpm --import "$stage/trusted""#
    } else {
        ""
    };
    format!(
        r#"set -eu
umask 077
stage=$(mktemp -d /tmp/mlstack-rocm-key.XXXXXXXXXX)
trap 'rm -rf -- "$stage"' 0
trap 'exit 1' 1 2 15
key_home="$stage/gnupg"
mkdir -m 0700 "$key_home"
isolated_gpg() {{
    gpg --no-options --homedir "$key_home" --batch --no-tty --no-autostart "$@"
}}
verify_primary() {{
    isolated_gpg --with-colons --fingerprint --show-keys "$1" > "$stage/key-info" || return 1
    awk -F: -v expected='{THEROCK_GPG_FINGERPRINT}' '{THEROCK_PRIMARY_PIN_AWK}' "$stage/key-info" || {{
        printf '%s\n' 'ROCm repository key must contain only the pinned AMD primary key' >&2
        return 1
    }}
}}
wget -qO "$stage/downloaded" '{THEROCK_GPG_URL}'
verify_primary "$stage/downloaded"
# Normalize the verified key without writing it into even the isolated keyring.
isolated_gpg {export_format} --import-options import-minimal,import-export --import "$stage/downloaded" > "$stage/trusted"
test -s "$stage/trusted"
verify_primary "$stage/trusted"
install -D -m 0644 "$stage/trusted" '{destination}'
{rpm_import}
"#
    )
}

/// The ROCm installer.
pub struct RocmInstaller {
    config: RocmConfig,
}

impl RocmInstaller {
    /// Create a new ROCm installer with the given config.
    pub fn new(config: RocmConfig) -> Self {
        Self { config }
    }

    /// Create with default config (Latest channel, Standard install).
    pub fn with_defaults() -> Self {
        Self::new(RocmConfig::default())
    }

    /// Get the ROCm channel.
    pub fn channel(&self) -> RocmChannel {
        self.config.channel
    }

    /// Effective ROCm version, honouring the Legacy 7.2.3 fallback.
    pub fn effective_version(&self) -> &'static str {
        if self.config.channel == RocmChannel::Legacy && self.config.legacy_fallback {
            LEGACY_FALLBACK_VERSION
        } else {
            self.config.channel.version()
        }
    }

    fn classic_release(&self) -> &'static str {
        self.effective_version()
    }

    fn classic_pkg_version(&self) -> &'static str {
        if self.config.channel == RocmChannel::Legacy && self.config.legacy_fallback {
            "7.2.3.70203-1"
        } else {
            self.config.channel.pkg_version()
        }
    }

    // -----------------------------------------------------------------------
    // TheRock (7.14+) install methods
    // -----------------------------------------------------------------------

    /// Repo directory name for a distro on the TheRock multi-arch repo
    /// (e.g. `ubuntu2404`, `debian12`, `rhel9`, `sles16`). `None` if unsupported.
    pub fn therock_distro_dir(distro: &DistroFacade) -> Option<String> {
        let v = distro.version();
        let major = v.split('.').next().unwrap_or("");
        if distro.uses_apt() {
            if distro.id() == "debian" {
                return match major {
                    "12" | "13" => Some(format!("debian{major}")),
                    _ => None,
                };
            }
            let compact = v.replace('.', "");
            match compact.as_str() {
                "2204" | "2404" | "2604" => Some(format!("ubuntu{compact}")),
                _ => match distro.codename() {
                    "jammy" => Some("ubuntu2204".into()),
                    "noble" => Some("ubuntu2404".into()),
                    _ => None,
                },
            }
        } else if distro.uses_dnf() || distro.uses_yum() {
            match major {
                "8" | "9" | "10" => Some(format!("rhel{major}")),
                _ => None,
            }
        } else if distro.uses_zypper() {
            match major {
                "15" => Some("sles15".into()),
                "16" => Some("sles16".into()),
                _ => None,
            }
        } else {
            None
        }
    }

    /// Per-GPU metapackage name, e.g. `amdrocm7.14-gfx1100`.
    pub fn therock_package(&self) -> String {
        format!(
            "amdrocm{}-{}",
            self.config.channel.major_minor(),
            self.config.gfx_arch
        )
    }

    /// apt `Version` of the metapackage: `7.14.1` -> `7.14.1-*`.
    ///
    /// The glob is intentional: it pins the ROCm release but tracks the
    /// repo's latest packaging revision (`-0`, `-1`, ...) of that release.
    pub fn therock_apt_version_glob(&self) -> String {
        format!("{}-*", self.config.channel.version())
    }

    /// Commands that configure the TheRock apt repo (key, source) and install.
    pub fn therock_apt_commands(
        &self,
        distro: &DistroFacade,
    ) -> Result<Vec<PackageCommand>, String> {
        let dir = Self::therock_distro_dir(distro).ok_or_else(|| {
            format!(
                "ROCm {} has no apt repo for {} {} (supported: Ubuntu 22.04/24.04/26.04, Debian 12/13)",
                self.config.channel.version(),
                distro.id(),
                distro.version()
            )
        })?;
        let sh = |script: String| PackageCommand {
            program: "sudo".to_string(),
            args: vec!["sh".to_string(), "-c".to_string(), script],
        };
        let key_script = therock_repo_key_script("/etc/apt/keyrings/rocm-multi-arch.gpg", false);
        Ok(vec![
            sh(key_script),
            sh(format!(
                "echo 'deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm-multi-arch.gpg] {THEROCK_REPO_ROOT}/{dir} stable main' > /etc/apt/sources.list.d/rocm-multi-arch.list"
            )),
            PackageCommand {
                program: "sudo".to_string(),
                args: vec!["apt-get".to_string(), "update".to_string()],
            },
            PackageCommand {
                program: "sudo".to_string(),
                args: vec![
                    "apt-get".to_string(),
                    "install".to_string(),
                    "-y".to_string(),
                    format!("{}={}", self.therock_package(), self.therock_apt_version_glob()),
                ],
            },
        ])
    }

    /// Commands that configure the TheRock rpm repo and install (dnf / zypper).
    pub fn therock_rpm_commands(
        &self,
        distro: &DistroFacade,
    ) -> Result<Vec<PackageCommand>, String> {
        let dir = Self::therock_distro_dir(distro).ok_or_else(|| {
            format!(
                "ROCm {} has no rpm repo for {} {} (supported: RHEL 8/9/10, SLES 15/16)",
                self.config.channel.version(),
                distro.id(),
                distro.version()
            )
        })?;
        let url = format!("{THEROCK_REPO_ROOT}/{dir}/x86_64");
        let pkg = format!(
            "{}-{}",
            self.therock_package(),
            self.config.channel.version()
        );
        let sudo = |args: Vec<&str>| PackageCommand {
            program: "sudo".to_string(),
            args: args.into_iter().map(String::from).collect(),
        };
        let import_key = PackageCommand {
            program: "sudo".to_string(),
            args: vec![
                "sh".to_string(),
                "-c".to_string(),
                therock_repo_key_script("/etc/pki/rpm-gpg/rocm-multi-arch.gpg", true),
            ],
        };
        Ok(if distro.uses_zypper() {
            vec![
                import_key,
                sudo(vec![
                    "zypper",
                    "--non-interactive",
                    "addrepo",
                    "--refresh",
                    &url,
                    "rocm-multi-arch",
                ]),
                sudo(vec![
                    "zypper",
                    "--non-interactive",
                    "refresh",
                ]),
                sudo(vec!["zypper", "--non-interactive", "install", &pkg]),
            ]
        } else {
            // Write a conventional repo file rather than invoking the DNF4-only
            // `config-manager --add-repo` option. The same file is consumed by
            // DNF4 and DNF5, and package signature verification is explicit.
            let repo_file = format!(
                "[rocm-multi-arch]\nname=AMD ROCm TheRock multi-arch\nbaseurl={url}\nenabled=1\ngpgcheck=1\nrepo_gpgcheck=0\ngpgkey=file:///etc/pki/rpm-gpg/rocm-multi-arch.gpg\n"
            );
            vec![
                import_key,
                PackageCommand {
                    program: "sudo".to_string(),
                    args: vec![
                        "sh".into(), "-c".into(),
                        format!("mkdir -p /etc/yum.repos.d; umask 022; printf '%s' '{}' > /etc/yum.repos.d/rocm-multi-arch.repo", repo_file.replace('\'', "'\\''")),
                    ],
                },
                sudo(vec!["dnf", "install", "-y", &pkg]),
            ]
        })
    }

    /// pip requirement for the ROCm SDK on this channel
    /// (`rocm[libraries,devel,device-all]==7.14.1`).
    pub fn pip_requirement(&self) -> String {
        format!(
            "rocm[libraries,devel,device-all]=={}",
            self.config.channel.version()
        )
    }

    /// pip index URL for this channel (`None` for classic Legacy).
    pub fn pip_index_url(&self) -> Option<&'static str> {
        match self.config.channel {
            RocmChannel::Legacy => None,
            RocmChannel::Stable | RocmChannel::Latest => Some(THEROCK_PIP_INDEX),
            RocmChannel::Preview => Some(PREVIEW_PIP_INDEX),
        }
    }

    /// TheRock GPU family for tarball names (`gfx1100` -> `gfx110X-all`).
    pub fn therock_family(gfx: &str) -> Option<String> {
        let g = gfx.trim().to_ascii_lowercase();
        let fam = match g.as_str() {
            s if s.starts_with("gfx101") => "gfx101X-dgpu",
            s if s.starts_with("gfx103") => "gfx103X-all",
            s if s.starts_with("gfx110") => "gfx110X-all",
            s if s.starts_with("gfx115") => "gfx115X-all",
            s if s.starts_with("gfx120") => "gfx120X-all",
            "gfx908" => "gfx908",
            "gfx90a" => "gfx90a",
            "gfx942" | "gfx941" | "gfx940" => "gfx94X-dcgpu",
            "gfx950" => "gfx950-dcgpu",
            _ => return None,
        };
        Some(fam.to_string())
    }

    /// TheRock tarball URL for the configured GPU and channel.
    pub fn tarball_url(&self) -> Result<String, String> {
        let family = Self::therock_family(&self.config.gfx_arch).ok_or_else(|| {
            format!(
                "no TheRock tarball family known for GPU architecture '{}'",
                self.config.gfx_arch
            )
        })?;
        Ok(format!(
            "{THEROCK_TARBALL_ROOT}/therock-dist-linux-{family}-{}.tar.gz",
            self.config.channel.version()
        ))
    }

    /// Runfile installer URL (`rocm-installer-7.14.0-7.run`).
    ///
    /// The trailing number is the runfile build id; it defaults to
    /// [`RUNFILE_BUILD_DEFAULT`] and can be overridden with `ROCM_RUNFILE_BUILD`.
    pub fn runfile_url(&self) -> String {
        let build = std::env::var("ROCM_RUNFILE_BUILD")
            .ok()
            .map(|b| b.trim().to_string())
            .filter(|b| !b.is_empty() && b.chars().all(|c| c.is_ascii_digit()))
            .unwrap_or_else(|| RUNFILE_BUILD_DEFAULT.to_string());
        let v = self.config.channel.version();
        let mm = self.config.channel.major_minor();
        format!("{RUNFILE_ROOT}/rocm-rel-{mm}/rocm-installer-{v}-{build}.run")
    }

    // -----------------------------------------------------------------------
    // Repository URL construction (VAL-INSTALL-002)
    // -----------------------------------------------------------------------

    /// Get the amdgpu/ROCm repo base URL for the given distro and channel.
    ///
    /// For apt-based distros, the URL is:
    /// `https://repo.radeon.com/amdgpu/{major_minor}/ubuntu/{codename}`
    ///
    /// For RHEL-based distros:
    /// `https://repo.radeon.com/amdgpu/{major_minor}/rhel/{rhel_version}`
    ///
    /// For SUSE:
    /// `https://repo.radeon.com/amdgpu/{major_minor}/sle/{sles_version}`
    pub fn repo_base_url(&self, distro: &DistroFacade) -> Result<String, String> {
        let major_minor = self.config.channel.major_minor();
        if distro.uses_apt() {
            let codename = legacy_ubuntu_codename(distro)?;
            Ok(format!("https://repo.radeon.com/amdgpu/{major_minor}/ubuntu/{codename}"))
        } else if distro.uses_dnf() || distro.uses_yum() {
            let rhel_version = Self::rhel_version(distro).ok_or_else(|| format!("Legacy ROCm RPM installer is unsupported for {} {}", distro.id(), distro.version()))?;
            Ok(format!("https://repo.radeon.com/amdgpu/{major_minor}/rhel/{rhel_version}"))
        } else if distro.uses_zypper() {
            Ok(format!("https://repo.radeon.com/amdgpu/{major_minor}/sle/15.7"))
        } else {
            Err(format!("Legacy ROCm installer does not support {} ({})", distro.name(), distro.id()))
        }
    }

    /// Get the ROCm core repo URL for apt-based distros.
    pub fn rocm_core_repo_url(&self, _distro: &DistroFacade) -> String {
        let major_minor = self.config.channel.major_minor();
        format!("https://repo.radeon.com/rocm/apt/{major_minor}")
    }

    /// Get the GPG key URL.
    pub fn gpg_key_url(&self) -> &'static str {
        "https://repo.radeon.com/rocm/rocm.gpg.key"
    }

    /// Derive the RHEL major version from distro info.
    fn rhel_version(distro: &DistroFacade) -> Option<&'static str> {
        // AMD's legacy installer publishes RHEL-family URLs for RHEL, Rocky,
        // AlmaLinux and CentOS Stream, not Fedora (whose release number is not
        // a RHEL major version). Never silently map an unknown distro to RHEL 9.
        if !matches!(distro.id(), "rhel" | "rocky" | "almalinux" | "centos") {
            return None;
        }
        let v = distro.version();
        match v.split('.').next().unwrap_or("") {
            "10" => Some("10"),
            "9" => Some("9"),
            "8" => Some("8"),
            _ => None,
        }
    }

    // -----------------------------------------------------------------------
    // Package command construction (VAL-INSTALL-001)
    // -----------------------------------------------------------------------

    /// Construct the amdgpu-install package download URL for apt-based distros.
    pub fn amdgpu_install_deb_url(&self, distro: &DistroFacade) -> Result<String, String> {
        let release_dir = self.classic_release();
        let pkg_ver = self.classic_pkg_version();
        let codename = legacy_ubuntu_codename(distro)?;
        Ok(format!("https://repo.radeon.com/amdgpu-install/{release_dir}/ubuntu/{codename}/amdgpu-install_{pkg_ver}_all.deb"))
    }

    /// Construct the amdgpu-install RPM download URL.
    pub fn amdgpu_install_rpm_url(&self, rhel_version: &str) -> String {
        let release_dir = self.classic_release();
        let pkg_ver = self.classic_pkg_version();
        format!(
            "https://repo.radeon.com/amdgpu-install/{release_dir}/rhel/{rhel_version}/amdgpu-install-{pkg_ver}.el{rhel_version}.noarch.rpm"
        )
    }

    /// Construct the amdgpu-install SLES RPM download URL.
    pub fn amdgpu_install_sles_rpm_url(&self) -> String {
        let release_dir = self.classic_release();
        let pkg_ver = self.classic_pkg_version();
        format!(
            "https://repo.radeon.com/amdgpu-install/{release_dir}/sle/15.7/amdgpu-install-{pkg_ver}.noarch.rpm"
        )
    }

    /// Construct the apt-get install command for amdgpu-install.
    pub fn apt_install_commands(&self, distro: &DistroFacade) -> Result<Vec<PackageCommand>, String> {
        debug_assert!(
            !self.config.channel.is_therock(),
            "TheRock channels use therock_*_commands"
        );
        let deb_url = self.amdgpu_install_deb_url(distro)?;
        Ok(vec![
            // Download the .deb
            PackageCommand {
                program: "wget".to_string(),
                args: vec!["-q".to_string(), deb_url.clone()],
            },
            // Install it
            PackageCommand {
                program: "sudo".to_string(),
                args: vec![
                    "dpkg".to_string(),
                    "-i".to_string(),
                    format!("amdgpu-install_{}_all.deb", self.classic_pkg_version()),
                ],
            },
            // Update and install ROCm packages
            PackageCommand {
                program: "sudo".to_string(),
                args: vec!["apt-get".to_string(), "update".to_string()],
            },
            // Install ROCm metapackage based on install type
            self.apt_rocm_metapackage_command(),
        ])
    }

    /// Get the apt metapackage install command for the selected install type.
    fn apt_rocm_metapackage_command(&self) -> PackageCommand {
        let metapkg = match self.config.install_type {
            RocmInstallType::Standard => "rocm-libs",
            RocmInstallType::Minimal => "rocm-core",
            RocmInstallType::Full => "rocm-dev",
            RocmInstallType::Custom => "rocm-libs",
        };
        PackageCommand {
            program: "sudo".to_string(),
            args: vec![
                "apt-get".to_string(),
                "install".to_string(),
                "-y".to_string(),
                metapkg.to_string(),
            ],
        }
    }

    /// Construct the dnf install commands for ROCm.
    pub fn dnf_install_commands(&self, rhel_version: &str) -> Vec<PackageCommand> {
        debug_assert!(
            !self.config.channel.is_therock(),
            "TheRock channels use therock_*_commands"
        );
        let rpm_url = self.amdgpu_install_rpm_url(rhel_version);
        vec![
            PackageCommand {
                program: "sudo".to_string(),
                args: vec![
                    "dnf".to_string(),
                    "install".to_string(),
                    "-y".to_string(),
                    rpm_url,
                ],
            },
            self.dnf_rocm_metapackage_command(),
        ]
    }

    /// Get the dnf metapackage install command.
    fn dnf_rocm_metapackage_command(&self) -> PackageCommand {
        let metapkg = match self.config.install_type {
            RocmInstallType::Standard => "rocm-libs",
            RocmInstallType::Minimal => "rocm-core",
            RocmInstallType::Full => "rocm-dev",
            RocmInstallType::Custom => "rocm-libs",
        };
        PackageCommand {
            program: "sudo".to_string(),
            args: vec![
                "dnf".to_string(),
                "install".to_string(),
                "-y".to_string(),
                metapkg.to_string(),
            ],
        }
    }

    /// Construct the pacman install commands for ROCm on Arch.
    ///
    /// Arch uses AUR packages (yay/paru) for ROCm.
    /// Build the pacman/AUR (`yay`) install command for ROCm.
    ///
    /// `yay` MUST run as the user — makepkg refuses root and `yay` warns
    /// "Avoid running yay as root/sudo". This therefore returns a SINGLE
    /// user-space command, never wrapped in `sudo`. (A bare `sudo yay` with no
    /// operation defaults to `yay -Syu`, i.e. a full system upgrade, which is
    /// what previously aborted ROCm installs.) The caller feeds yay's internal
    /// `sudo pacman` non-interactively — e.g. `SUDO_ASKPASS` +
    /// `--sudoflags=-A`, as the installer's Arch path does.
    pub fn pacman_install_commands(&self, aur_helper: &str) -> Vec<PackageCommand> {
        let packages = self.pacman_rocm_packages();
        let mut args = vec![
            "-S".to_string(),
            "--needed".to_string(),
            "--noconfirm".to_string(),
        ];
        args.extend(packages);

        vec![PackageCommand {
            program: aur_helper.to_string(),
            args,
        }]
    }

    /// Get the list of ROCm AUR packages for pacman-based installs.
    pub fn pacman_rocm_packages(&self) -> Vec<String> {
        let mut pkgs = vec![
            "rocm-hip-sdk".to_string(),
            "rocminfo".to_string(),
            "rocm-smi-lib".to_string(),
            "hipblas".to_string(),
            "rocblas".to_string(),
            "hipsparselt".to_string(),
        ];
        // Add extra packages for Stable/Latest channels
        if self.config.channel != RocmChannel::Legacy {
            pkgs.push("rocm-opencl-sdk".to_string());
            pkgs.push("rccl".to_string());
            // rocwmma: RDNA3+ WMMA flash-attention backend (used by Rusty Llama's
            // fattn-wmma-f16). Optional at build time (the fork gates on it), but
            // install it so the WMMA FA path is available out of the box.
            pkgs.push("rocwmma".to_string());
        }
        pkgs
    }

    /// Construct the zypper install commands for ROCm on SUSE.
    pub fn zypper_install_commands(&self) -> Vec<PackageCommand> {
        debug_assert!(
            !self.config.channel.is_therock(),
            "TheRock channels use therock_*_commands"
        );
        let rpm_url = self.amdgpu_install_sles_rpm_url();
        vec![
            PackageCommand {
                program: "sudo".to_string(),
                args: vec![
                    "zypper".to_string(),
                    "--non-interactive".to_string(),
                    "install".to_string(),
                    rpm_url,
                ],
            },
            PackageCommand {
                program: "sudo".to_string(),
                args: vec![
                    "zypper".to_string(),
                    "--non-interactive".to_string(),
                    "install".to_string(),
                    "-y".to_string(),
                    "rocm-libs".to_string(),
                ],
            },
        ]
    }

    /// Get the repository configuration for apt-based distros.
    pub fn apt_repo_config(&self, distro: &DistroFacade) -> Result<RepoConfig, String> {
        let codename = legacy_ubuntu_codename(distro)?;
        let major_minor = self.config.channel.major_minor();
        Ok(RepoConfig {
            repo_type: "apt".to_string(),
            url: format!("deb [signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/{major_minor} {codename} main"),
            gpg_key_url: "https://repo.radeon.com/rocm/rocm.gpg.key".to_string(),
            file_path: "/etc/apt/sources.list.d/rocm.list".to_string(),
        })
    }

    /// Get the amdgpu repo configuration for apt-based distros.
    pub fn amdgpu_apt_repo_config(&self, distro: &DistroFacade) -> Result<RepoConfig, String> {
        let codename = legacy_ubuntu_codename(distro)?;
        let major_minor = self.config.channel.major_minor();
        Ok(RepoConfig {
            repo_type: "apt".to_string(),
            url: format!("deb [signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/amdgpu/{major_minor}/ubuntu/{codename} {codename} main"),
            gpg_key_url: "https://repo.radeon.com/rocm/rocm.gpg.key".to_string(),
            file_path: "/etc/apt/sources.list.d/amdgpu.list".to_string(),
        })
    }

    /// Get the ROCm preference pin configuration for apt.
    pub fn apt_pin_config(&self) -> (String, String) {
        (
            "Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n".to_string(),
            "/etc/apt/preferences.d/rocm-pin-600".to_string(),
        )
    }

    /// Build a command to check if a single package is installed on Arch/pacman.
    ///
    /// Returns a `PackageCommand` that runs `pacman -Qi <package>`.
    /// Exit code 0 means installed, non-zero means not installed.
    pub fn build_pacman_check_installed_command(package: &str) -> PackageCommand {
        PackageCommand {
            program: "pacman".to_string(),
            args: vec!["-Qi".to_string(), package.to_string()],
        }
    }

    /// Filter out packages that are already installed on Arch/pacman systems.
    ///
    /// For each package in `packages`, runs `pacman -Qi <pkg>` to check if
    /// it's installed. Returns only the packages that are NOT yet installed.
    /// In dry-run mode, returns all packages (no checks performed).
    pub fn filter_already_installed_pacman(packages: &[String]) -> Vec<String> {
        use std::process::Command;

        packages
            .iter()
            .filter(|pkg| {
                let status = Command::new("pacman").args(["-Qi", pkg.as_str()]).output();
                match status {
                    Ok(output) => !output.status.success(),
                    Err(_) => true, // If pacman fails to run, assume not installed
                }
            })
            .cloned()
            .collect()
    }

    /// Check if command output indicates a package is already up to date.
    ///
    /// yay/pacman output patterns that should be treated as success:
    /// - `warning: <pkg> is up to date -- skipping`
    /// - `<pkg> is up to date -- skipping`
    /// - `there is nothing to do`
    /// - `already installed`
    /// - `.rc files restored` (post-install message, not an error)
    pub fn is_up_to_date_output(output: &str) -> bool {
        let lower = output.to_lowercase();
        // yay/pacman "up to date" patterns
        lower.contains("up to date -- skipping")
            || lower.contains("up to date, skipping")
            || lower.contains("up to date -- reinstalling")
            || lower.contains("there is nothing to do")
            || lower.contains("already installed")
            // pacman -S on already-installed package
            || lower.contains("warning:") && lower.contains("up to date")
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::detection::{DistroFamily, DistroInfo, PackageManager};

    fn ubuntu_distro() -> DistroFacade {
        DistroFacade::from_info(DistroInfo {
            id: "ubuntu".to_string(),
            name: "Ubuntu 24.04 LTS".to_string(),
            version: "24.04".to_string(),
            codename: "noble".to_string(),
            family: DistroFamily::Debian,
            pkg_manager: PackageManager::Apt,
            id_like: "debian".to_string(),
        })
    }

    fn ubuntu_2204_distro() -> DistroFacade {
        DistroFacade::from_info(DistroInfo {
            id: "ubuntu".into(), name: "Ubuntu 22.04 LTS".into(), version: "22.04".into(),
            codename: "jammy".into(), family: DistroFamily::Debian,
            pkg_manager: PackageManager::Apt, id_like: "debian".into(),
        })
    }

    fn fedora_distro() -> DistroFacade {
        DistroFacade::from_info(DistroInfo {
            id: "fedora".to_string(),
            name: "Fedora Linux 41".to_string(),
            version: "41".to_string(),
            codename: String::new(),
            family: DistroFamily::Rhel,
            pkg_manager: PackageManager::Dnf,
            id_like: "fedora".to_string(),
        })
    }

    fn rhel9_distro() -> DistroFacade {
        DistroFacade::from_info(DistroInfo {
            id: "rhel".to_string(),
            name: "Red Hat Enterprise Linux 9".to_string(),
            version: "9.3".to_string(),
            codename: String::new(),
            family: DistroFamily::Rhel,
            pkg_manager: PackageManager::Dnf,
            id_like: "rhel".to_string(),
        })
    }

    fn suse_distro() -> DistroFacade {
        DistroFacade::from_info(DistroInfo {
            id: "opensuse-leap".to_string(),
            name: "openSUSE Leap 15.7".to_string(),
            version: "15.7".to_string(),
            codename: String::new(),
            family: DistroFamily::Suse,
            pkg_manager: PackageManager::Zypper,
            id_like: "suse".to_string(),
        })
    }

    // --- VAL-INSTALL-002: ROCm channel selection correct version pins ---

    #[test]
    fn test_channel_versions() {
        assert_eq!(RocmChannel::Legacy.version(), "7.2.4");
        assert_eq!(RocmChannel::Legacy.pkg_version(), "7.2.4.70204-1");
        assert_eq!(RocmChannel::Legacy.major_minor(), "7.2");
        assert_eq!(RocmChannel::Stable.version(), "7.14.0");
        assert_eq!(RocmChannel::Latest.version(), "7.14.1");
        assert_eq!(RocmChannel::Stable.major_minor(), "7.14");
        assert_eq!(RocmChannel::Preview.version(), "10.1.0");
        assert_eq!(RocmChannel::Preview.major_minor(), "10.1");
        assert!(!RocmChannel::Legacy.is_therock());
        assert!(RocmChannel::Preview.is_therock());
    }

    #[test]
    fn test_channel_from_choice() {
        assert_eq!(RocmChannel::from_choice(1), Some(RocmChannel::Legacy));
        assert_eq!(RocmChannel::from_choice(2), Some(RocmChannel::Stable));
        assert_eq!(RocmChannel::from_choice(3), Some(RocmChannel::Latest));
        assert_eq!(RocmChannel::from_choice(4), Some(RocmChannel::Preview));
        assert_eq!(RocmChannel::from_choice(0), None);
        assert_eq!(RocmChannel::from_choice(5), None);
    }

    #[test]
    fn test_channel_parse_and_for_version() {
        assert_eq!(RocmChannel::parse("Preview"), Some(RocmChannel::Preview));
        assert_eq!(RocmChannel::parse("bogus"), None);
        assert_eq!(RocmChannel::for_version("10.1.0"), RocmChannel::Preview);
        assert_eq!(RocmChannel::for_version("7.14.1"), RocmChannel::Latest);
        assert_eq!(RocmChannel::for_version("7.14.0"), RocmChannel::Stable);
        assert_eq!(RocmChannel::for_version("7.2.4"), RocmChannel::Legacy);
        assert_eq!(RocmChannel::for_version("6.4.3"), RocmChannel::Legacy);
    }

    #[test]
    fn test_legacy_fallback_723() {
        let i = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            legacy_fallback: true,
            ..Default::default()
        });
        assert_eq!(i.effective_version(), "7.2.3");
        assert!(i
            .amdgpu_install_deb_url(&ubuntu_distro()).unwrap()
            .contains("7.2.3/ubuntu/noble/amdgpu-install_7.2.3.70203-1_all.deb"));
    }

    #[test]
    fn test_therock_urls_and_package() {
        let i = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Stable,
            gfx_arch: "gfx1100".into(),
            ..Default::default()
        });
        assert_eq!(i.therock_package(), "amdrocm7.14-gfx1100");
        assert_eq!(i.pip_requirement(), "rocm[libraries,devel,device-all]==7.14.0");
        assert_eq!(
            i.pip_index_url(),
            Some("https://repo.amd.com/rocm/whl-multi-arch/")
        );
        assert_eq!(
            i.tarball_url().unwrap(),
            "https://repo.amd.com/rocm/tarball-multi-arch/therock-dist-linux-gfx110X-all-7.14.0.tar.gz"
        );
        assert_eq!(
            i.runfile_url(),
            "https://repo.radeon.com/installer/rocm-runfile-installer/rocm-rel-7.14/rocm-installer-7.14.0-7.run"
        );
    }

    #[test]
    fn test_therock_apt_commands_latest() {
        let i = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Latest,
            ..Default::default()
        });
        let cmds = i.therock_apt_commands(&ubuntu_distro()).unwrap();
        let all: String = cmds
            .iter()
            .map(|c| c.to_command_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(all.contains("packages-multi-arch/gpg/rocm.gpg"));
        assert!(all.contains("packages-multi-arch/ubuntu2404 stable main"));
        assert!(all.contains("amdrocm7.14-gfx1100=7.14.1-*"));
    }

    #[test]
    fn test_therock_rpm_and_distro_dir() {
        let i = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Latest,
            ..Default::default()
        });
        assert_eq!(
            RocmInstaller::therock_distro_dir(&ubuntu_distro()).as_deref(),
            Some("ubuntu2404")
        );
        assert_eq!(
            RocmInstaller::therock_distro_dir(&rhel9_distro()).as_deref(),
            Some("rhel9")
        );
        let cmds = i.therock_rpm_commands(&rhel9_distro()).unwrap();
        assert!(cmds
            .iter()
            .any(|c| c.to_command_string().contains("amdrocm7.14-gfx1100-7.14.1")));
        let repo_setup = cmds.iter().map(PackageCommand::to_command_string).collect::<Vec<_>>().join("\n");
        assert!(repo_setup.contains("gpgcheck=1"));
        assert!(repo_setup.contains("file:///etc/pki/rpm-gpg/rocm-multi-arch.gpg"));
        assert!(!repo_setup.contains("--add-repo"), "DNF4-only config-manager syntax must not be emitted");
        assert!(repo_setup.contains(THEROCK_GPG_FINGERPRINT));
    }

    #[test]
    fn test_therock_unknown_gpu_and_distro_error() {
        let i = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Latest,
            gfx_arch: "gfx9999".into(),
            ..Default::default()
        });
        assert!(i.tarball_url().is_err());
        assert_eq!(RocmInstaller::therock_family("gfx9999"), None);
    }

    #[test]
    fn test_therock_key_setup_uses_the_same_verified_artifact_for_each_package_manager() {
        let installer = RocmInstaller::new(RocmConfig::default());
        let apt = installer.therock_apt_commands(&ubuntu_distro()).unwrap();
        let rpm = installer.therock_rpm_commands(&rhel9_distro()).unwrap();
        for commands in [&apt, &rpm] {
            let key_setup = &commands[0];
            assert_eq!(key_setup.program, "sudo");
            assert_eq!(key_setup.args[0], "sh");
            assert_eq!(key_setup.args[1], "-c");
            let script = &key_setup.args[2];
            assert!(script.contains("mktemp -d /tmp/mlstack-rocm-key."));
            assert!(script.contains("trap 'rm -rf -- \"$stage\"' 0"));
            assert!(script.contains("--no-options --homedir \"$key_home\""));
            assert!(!script.contains("/tmp/rocm-multi-arch.gpg"));
            let inspect = script.find("verify_primary \"$stage/downloaded\"").unwrap();
            assert!(script.contains(&format!("expected='{THEROCK_GPG_FINGERPRINT}'")));
            let export = script.find("--import-options import-minimal,import-export").unwrap();
            let verify = script.find("verify_primary \"$stage/trusted\"").unwrap();
            let publish = script.find("install -D -m 0644 \"$stage/trusted\"").unwrap();
            assert!(inspect < export && export < verify && verify < publish);
        }
        assert!(!apt[0].args[2].contains("--armor"));
        assert!(!apt[0].args[2].contains("rpm --import"));
        assert!(apt[0].args[2].contains("'/etc/apt/keyrings/rocm-multi-arch.gpg'"));
        assert!(apt[1].args[2].contains("signed-by=/etc/apt/keyrings/rocm-multi-arch.gpg"));
        assert!(rpm[0].args[2].contains("--armor --import-options"));
        assert!(rpm[0].args[2].contains("rpm --import \"$stage/trusted\""));
        assert!(rpm[0].args[2].contains("'/etc/pki/rpm-gpg/rocm-multi-arch.gpg'"));
    }

    #[test]
    fn test_therock_key_pin_requires_exactly_one_matching_primary() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        fn accepted(records: &str) -> bool {
            let mut awk = Command::new("awk")
                .args([
                    "-F:",
                    "-v",
                    &format!("expected={THEROCK_GPG_FINGERPRINT}"),
                    THEROCK_PRIMARY_PIN_AWK,
                ])
                .stdin(Stdio::piped())
                .spawn()
                .expect("start awk key record validation");
            awk.stdin.take().unwrap().write_all(records.as_bytes()).unwrap();
            awk.wait().unwrap().success()
        }

        let pinned = format!("pub:::::::::\nfpr:::::::::{THEROCK_GPG_FINGERPRINT}:\n");
        let other = "0000000000000000000000000000000000000000";
        assert!(accepted(&pinned));
        assert!(accepted(&format!("{pinned}sub:::::::::\nfpr:::::::::{other}:\n")));
        assert!(!accepted(""));
        assert!(!accepted(&format!("pub:::::::::\nfpr:::::::::{other}:\n")));
        assert!(!accepted(&format!("{pinned}pub:::::::::\nfpr:::::::::{other}:\n")));
        assert!(!accepted(&format!(
            "pub:::::::::\nfpr:::::::::{other}:\nsub:::::::::\nfpr:::::::::{THEROCK_GPG_FINGERPRINT}:\n"
        )));
        assert!(!accepted(&format!("sec:::::::::\nfpr:::::::::{THEROCK_GPG_FINGERPRINT}:\n")));
    }

    #[test]
    fn test_pkg_version_classification_matches_for_version() {
        for v in ["8.0.0", "9.1.0", "7.2.4", "7.13.0"] {
            assert!(!RocmChannel::for_version(v).is_therock(), "{v}");
        }
        for v in ["7.14.0", "7.14.1", "10.1.0"] {
            assert!(RocmChannel::for_version(v).is_therock(), "{v}");
        }
    }

    #[test]
    fn test_preview_channel_consistency() {
        let ch = RocmChannel::from_choice(4).unwrap();
        assert_eq!(ch, RocmChannel::Preview);
        assert_eq!(ch.version(), "10.1.0");
        assert_eq!(ch.major_minor(), "10.1");
        let i = RocmInstaller::new(RocmConfig {
            channel: ch,
            ..Default::default()
        });
        assert_eq!(i.pip_requirement(), "rocm[libraries,devel,device-all]==10.1.0");
    }

    #[test]
    fn test_preview_pip_index() {
        let i = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Preview,
            ..Default::default()
        });
        assert_eq!(
            i.pip_index_url(),
            Some("https://stable.repo.amd.com/rocm/whl-next/")
        );
        assert_eq!(i.pip_requirement(), "rocm[libraries,devel,device-all]==10.1.0");
    }

    #[test]
    fn test_pkg_version_from_manifest_latest() {
        let manifest = crate::core::manifest::Manifest {
            schema_version: 2,
            sequence: 1,
            generated_at: "2026-05-31T00:00:00Z".to_string(),
            expires_at: None,
            min_runtime_version: String::new(),
            components: vec![crate::core::manifest::ManifestComponent {
                id: "rocm".to_string(),
                version: "7.2.4".to_string(),
                script: "scripts/install_rocm.sh".to_string(),
                category: crate::core::Category::Foundation,
                validation_tier: crate::core::ValidationTier::Validated,
                min_rocm_version: String::new(),
                dependencies: vec![],
                compatible_channels: vec!["latest".to_string()],
                exclusive_group: String::new(),
            }],
            signature: None,
        };

        assert_eq!(
            RocmChannel::pkg_version_from_manifest(&manifest),
            "7.2.4.70204-1"
        );
    }

    #[test]
    fn test_pkg_version_from_manifest_legacy() {
        let manifest = crate::core::manifest::Manifest {
            schema_version: 2,
            sequence: 1,
            generated_at: "2026-05-31T00:00:00Z".to_string(),
            expires_at: None,
            min_runtime_version: String::new(),
            components: vec![crate::core::manifest::ManifestComponent {
                id: "rocm".to_string(),
                version: "6.4.3".to_string(),
                script: "scripts/install_rocm.sh".to_string(),
                category: crate::core::Category::Foundation,
                validation_tier: crate::core::ValidationTier::Validated,
                min_rocm_version: String::new(),
                dependencies: vec![],
                compatible_channels: vec!["legacy".to_string()],
                exclusive_group: String::new(),
            }],
            signature: None,
        };

        assert_eq!(
            RocmChannel::pkg_version_from_manifest(&manifest),
            "6.4.60403-1"
        );
    }

    // --- VAL-INSTALL-001: ROCm installer correct package commands ---

    #[test]
    fn test_apt_install_commands_latest() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            install_type: RocmInstallType::Standard,
            ..Default::default()
        });
        let cmds = installer.apt_install_commands(&ubuntu_distro()).unwrap();
        assert_eq!(cmds.len(), 4);

        // wget download
        assert_eq!(cmds[0].program, "wget");
        assert!(cmds[0]
            .args
            .iter()
            .any(|a| a.contains("7.2.4/ubuntu/noble")));
        assert!(cmds[0].args.iter().any(|a| a.contains("7.2.4.70204-1")));
        assert_eq!(cmds[1].program, "sudo");
        assert!(cmds[1].args.contains(&"dpkg".to_string()));

        // apt-get update
        assert_eq!(cmds[2].program, "sudo");
        assert!(cmds[2].args.contains(&"update".to_string()));

        // rocm-libs metapackage
        assert_eq!(cmds[3].program, "sudo");
        assert!(cmds[3].args.contains(&"rocm-libs".to_string()));
    }

    #[test]
    fn test_apt_install_commands_full() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            install_type: RocmInstallType::Full,
            ..Default::default()
        });
        let cmds = installer.apt_install_commands(&ubuntu_distro()).unwrap();
        let meta_cmd = &cmds[3];
        assert!(meta_cmd.args.contains(&"rocm-dev".to_string()));
    }

    #[test]
    fn test_dnf_install_commands() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            install_type: RocmInstallType::Standard,
            ..Default::default()
        });
        let cmds = installer.dnf_install_commands("9");
        assert_eq!(cmds.len(), 2);

        // dnf install RPM
        assert_eq!(cmds[0].program, "sudo");
        assert!(cmds[0].args.iter().any(|a| a.contains("7.2.4/rhel/9")));
        assert!(cmds[0].args.iter().any(|a| a.contains("7.2.4.70204-1")));
        assert!(cmds[0].args.iter().any(|a| a.contains("el9")));

        // rocm-libs metapackage
        assert_eq!(cmds[1].program, "sudo");
        assert!(cmds[1].args.contains(&"rocm-libs".to_string()));
    }

    #[test]
    fn test_pacman_install_commands() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Latest,
            install_type: RocmInstallType::Standard,
            ..Default::default()
        });
        let cmds = installer.pacman_install_commands("yay");
        // Single user-space `yay` command — never a bare `sudo yay` (which
        // defaults to `yay -Syu`, a full system upgrade as root). Regression
        // guard for the malformed two-command [sudo yay, yay …] that aborted
        // ROCm installs on Arch.
        assert_eq!(
            cmds.len(),
            1,
            "pacman install must be a single user-space yay command"
        );
        assert_eq!(cmds[0].program, "yay");
        assert!(
            !cmds.iter().any(|c| c.program == "sudo"),
            "yay must not run under sudo"
        );
        assert!(cmds[0].args.contains(&"-S".to_string()));
        assert!(cmds[0].args.contains(&"--needed".to_string()));
        assert!(cmds[0].args.contains(&"--noconfirm".to_string()));
        // Should have packages for Latest channel
        let pkgs = installer.pacman_rocm_packages();
        assert!(pkgs.contains(&"rocm-hip-sdk".to_string()));
        assert!(pkgs.contains(&"rocminfo".to_string()));
        assert!(pkgs.contains(&"rocm-opencl-sdk".to_string())); // Latest gets extra
        assert!(pkgs.contains(&"rccl".to_string())); // Latest gets extra
        assert!(pkgs.contains(&"rocwmma".to_string())); // Latest: WMMA FA backend
        for p in &pkgs {
            assert!(cmds[0].args.contains(p), "yay args missing package {p}");
        }
    }

    #[test]
    fn test_pacman_legacy_no_extras() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            install_type: RocmInstallType::Standard,
            ..Default::default()
        });
        let pkgs = installer.pacman_rocm_packages();
        assert!(!pkgs.contains(&"rocm-opencl-sdk".to_string()));
        assert!(!pkgs.contains(&"rccl".to_string()));
        assert!(!pkgs.contains(&"rocwmma".to_string())); // Legacy (RDNA2): no WMMA
    }

    #[test]
    fn test_zypper_install_commands() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            install_type: RocmInstallType::Standard,
            ..Default::default()
        });
        let cmds = installer.zypper_install_commands();
        assert_eq!(cmds.len(), 2);
        assert_eq!(cmds[0].program, "sudo");
        assert!(cmds[0].args.iter().any(|a| a.contains("zypper")));
        assert!(cmds[0].args.iter().any(|a| a.contains("7.2.4/sle/15.7")));
        assert!(cmds[0].args.iter().any(|a| a.contains("7.2.4.70204-1")));
    }

    // --- Repo URL construction ---

    #[test]
    fn test_repo_base_url_ubuntu() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            ..Default::default()
        });
        let distro = ubuntu_distro();
        let url = installer.repo_base_url(&distro).unwrap();
        assert_eq!(url, "https://repo.radeon.com/amdgpu/7.2/ubuntu/noble");
    }

    #[test]
    fn test_repo_base_url_rhel() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            ..Default::default()
        });
        let distro = rhel9_distro();
        let url = installer.repo_base_url(&distro).unwrap();
        assert_eq!(url, "https://repo.radeon.com/amdgpu/7.2/rhel/9");
    }

    #[test]
    fn test_repo_base_url_fedora() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            ..Default::default()
        });
        let distro = fedora_distro();
        assert!(installer.repo_base_url(&distro).is_err(), "Fedora must not be mapped to an RHEL repo");
    }

    #[test]
    fn legacy_apt_uses_supported_ubuntu_release_and_rejects_debian() {
        let installer = RocmInstaller::new(RocmConfig { channel: RocmChannel::Legacy, ..Default::default() });
        assert!(installer.amdgpu_install_deb_url(&ubuntu_2204_distro()).unwrap().contains("/ubuntu/jammy/"));
        let debian = DistroFacade::from_info(DistroInfo {
            id: "debian".into(), version: "12".into(), codename: "bookworm".into(),
            family: DistroFamily::Debian, pkg_manager: PackageManager::Apt, ..Default::default()
        });
        assert!(installer.amdgpu_install_deb_url(&debian).is_err());
        assert!(installer.apt_install_commands(&debian).is_err());
    }

    #[cfg(unix)]
    fn fake_staged_sdk(stage: &StagedTheRockSdk, rocminfo_exit: u8) -> (PathBuf, PathBuf) {
        use std::os::unix::fs::PermissionsExt;

        fn write_tool(path: &Path, script: &str) {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, script).unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let venv = stage.venv();
        let site = venv.join("lib/python3.12/site-packages");
        let prefix = site.join("_rocm_sdk_devel_linux_x86_64");
        write_tool(&venv.join("bin/python"), concat!(
            "#!/bin/sh\n",
            "[ \"$1 $2 $3\" = '-I -m rocm_sdk' ] || exit 3\n",
            "case \"$4\" in\n",
            "  version) printf '7.14.1\\n' ;;\n",
            "  init) touch \"$VIRTUAL_ENV/init-ran\" ;;\n",
            "  path) [ \"$5\" = '--root' ] && [ -e \"$VIRTUAL_ENV/init-ran\" ] || exit 4;\n",
            "        printf '%s\\n' \"$VIRTUAL_ENV/lib/python3.12/site-packages/_rocm_sdk_devel_linux_x86_64\" ;;\n",
            "  *) exit 5 ;;\n",
            "esac\n",
        ));
        write_tool(&prefix.join("bin/hipcc"), "#!/bin/sh\nprintf 'HIP version: 7.14.60850-0000000\\n'\n");
        write_tool(&prefix.join("bin/rocminfo"), &format!(
            "#!/bin/sh\n[ \"$ROCM_PATH/bin/rocminfo\" = \"$0\" ] || exit 6\n\
             touch \"$ROCM_PATH/rocminfo-ran\"\nprintf 'HSA Agents\\n****\\nAgent 1\\nName: gfx1100\\nDevice Type: GPU\\n'\nexit {rocminfo_exit}\n"
        ));
        for relative in ["include/hip/hip_runtime.h", "lib/cmake/hip-lang/hip-lang-config.cmake"] {
            let path = prefix.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"fixture").unwrap();
        }
        (site.canonicalize().unwrap(), prefix.canonicalize().unwrap())
    }

    #[cfg(unix)]
    #[test]
    fn staged_rocminfo_failure_preserves_active_sdk_and_only_cleans_failed_owner() {
        let home = tempfile::tempdir().unwrap();
        let version = "7.14.1";
        let good = StagedTheRockSdk::new(home.path(), version).unwrap();
        let good_marker = good.owner_marker.clone();
        assert_eq!(std::fs::read(&good_marker).unwrap(), THEROCK_GENERATION_OWNER_MAGIC);
        let (good_site, good_prefix) = fake_staged_sdk(&good, 0);
        let good_venv = good.venv();
        good.publish_verified(&good_site).unwrap();
        assert!(good_prefix.join("rocminfo-ran").is_file());
        assert_eq!(active_therock_sdk_prefix(home.path(), version), Some(good_prefix.clone()));

        let bad = StagedTheRockSdk::new(home.path(), version).unwrap();
        let bad_marker = bad.owner_marker.clone();
        let (bad_site, _) = fake_staged_sdk(&bad, 7);
        let bad_venv = bad.venv();
        let err = bad.publish_verified(&bad_site).unwrap_err();
        let detail = format!("{err:#}");
        assert!(detail.contains("staged TheRock rocminfo") && detail.contains('7'), "{detail}");
        assert!(!bad_venv.exists());
        assert!(!bad_marker.exists());
        assert!(good_marker.is_file());
        assert!(good_venv.is_dir());
        // Structural inventory must not invoke the potentially mutating vendor
        // commands again. Replacing the fixture Python proves just that.
        std::fs::write(good_venv.join("bin/python"), "#!/bin/sh\nexit 99\n").unwrap();
        assert_eq!(active_therock_sdk_prefix(home.path(), version), Some(good_prefix));
    }

    #[cfg(unix)]
    #[test]
    fn sdk_staging_and_purge_share_one_lock_without_following_symlinks() {
        let home = tempfile::tempdir().unwrap();
        let stage = StagedTheRockSdk::new(home.path(), "7.14.1").unwrap();
        let root = home.path().join(".mlstack/rocm");
        assert!(lock_therock_sdk_root(&root).is_err());
        let marker = stage.owner_marker.clone();
        drop(stage);
        assert!(!marker.exists());
        drop(lock_therock_sdk_root(&root).unwrap());

        let lock_path = root.join(".rusty-sdk.lock");
        std::fs::remove_file(&lock_path).unwrap();
        let foreign = tempfile::NamedTempFile::new().unwrap();
        std::os::unix::fs::symlink(foreign.path(), lock_path).unwrap();
        assert!(lock_therock_sdk_root(&root).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn staged_sdk_repairs_atomically_without_relocating_or_removing_previous_venvs() {
        let home = tempfile::tempdir().unwrap();
        let version = "7.14.1";
        let historical = home.path().join(".mlstack/rocm").join(version);
        std::fs::create_dir_all(&historical).unwrap();
        std::fs::write(historical.join("known-good"), b"historical").unwrap();
        assert_eq!(resolve_therock_sdk_venv(home.path(), version), Some(historical.clone()));

        let first = StagedTheRockSdk::new(home.path(), version).unwrap();
        let first_path = first.venv();
        std::fs::create_dir(&first_path).unwrap();
        std::fs::write(first_path.join("known-good"), first_path.as_os_str().as_encoded_bytes()).unwrap();
        assert_eq!(resolve_therock_sdk_venv(home.path(), version), Some(historical.clone()));
        first.publish(|_| Ok(())).unwrap();
        assert_eq!(resolve_therock_sdk_venv(home.path(), version), Some(first_path.clone()));

        let failed_repair = StagedTheRockSdk::new(home.path(), version).unwrap();
        let failed_path = failed_repair.venv();
        std::fs::create_dir(&failed_path).unwrap();
        let result = failed_repair.publish(|_| anyhow::bail!("fixture verification failed"));
        assert!(result.is_err());
        assert!(!failed_path.exists(), "failed generation must be cleaned up");
        assert_eq!(resolve_therock_sdk_venv(home.path(), version), Some(first_path.clone()));

        let repair = StagedTheRockSdk::new(home.path(), version).unwrap();
        let repaired_path = repair.venv();
        std::fs::create_dir(&repaired_path).unwrap();
        repair.publish(|_| Ok(())).unwrap();
        assert_eq!(resolve_therock_sdk_venv(home.path(), version), Some(repaired_path));
        assert_eq!(std::fs::read(historical.join("known-good")).unwrap(), b"historical");
        assert_eq!(std::fs::read(first_path.join("known-good")).unwrap(), first_path.as_os_str().as_encoded_bytes());
    }

    #[cfg(unix)]
    #[test]
    fn sdk_generation_pointer_cannot_select_a_foreign_or_mismatched_venv() {
        let home = tempfile::tempdir().unwrap();
        let foreign = tempfile::tempdir().unwrap();
        let wrong_version = StagedTheRockSdk::new(home.path(), "7.14.0").unwrap();
        std::fs::create_dir(wrong_version.venv()).unwrap();
        wrong_version.publish(|_| Ok(())).unwrap();
        let root = home.path().join(".mlstack/rocm");
        let pointer = root.join("7.14.1.active");
        std::os::unix::fs::symlink(foreign.path(), &pointer).unwrap();
        assert_eq!(resolve_therock_sdk_venv(home.path(), "7.14.1"), None);

        std::fs::remove_file(&pointer).unwrap();
        std::os::unix::fs::symlink(root.join("7.14.0.active").read_link().unwrap(), &pointer).unwrap();
        assert_eq!(resolve_therock_sdk_venv(home.path(), "7.14.1"), None);
    }

    #[test]
    fn therock_sdk_prefix_requires_installed_matching_wheel_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join(".mlstack/rocm/7.14.1");
        std::fs::create_dir_all(prefix.join("bin")).unwrap();
        std::fs::write(prefix.join("bin/python"), "test interpreter").unwrap();
        assert_eq!(active_therock_sdk_prefix(dir.path(), "7.14.1"), None);
        let site = prefix.join("lib/python3.12/site-packages");
        std::fs::create_dir_all(site.join("rocm_sdk_core-7.14.1.dist-info")).unwrap();
        assert_eq!(active_therock_sdk_prefix(dir.path(), "7.14.1"), None, "metadata alone is not an SDK");
        let sdk = site.join("_rocm_sdk_core");
        std::fs::create_dir_all(sdk.join(".info")).unwrap();
        std::fs::write(sdk.join(".info/version"), "7.14.1\n").unwrap();
        std::fs::create_dir_all(sdk.join("bin")).unwrap();
        std::fs::write(sdk.join("bin/hipcc"), "#!/bin/sh\necho HIP version: 7.14.1\n").unwrap();
        std::fs::create_dir_all(sdk.join("lib")).unwrap();
        std::fs::write(sdk.join("lib/libamdhip64.so.1"), "test library").unwrap();
        assert_eq!(active_therock_sdk_prefix(dir.path(), "7.14.1"), Some(sdk));
        assert_eq!(active_therock_sdk_python(dir.path(), "7.14.1"), Some(prefix.join("bin/python")));
        assert_eq!(active_therock_sdk_prefix(dir.path(), "7.2.4"), None);
        assert_eq!(active_therock_sdk_prefix(dir.path(), "../7.14.1"), None);
    }

    #[test]
    fn therock_sdk_record_uses_one_site_for_metadata_and_payload() {
        let dir = tempfile::tempdir().unwrap();
        let venv = dir.path().join(".mlstack/rocm/7.14.1");
        std::fs::create_dir_all(venv.join("bin")).unwrap();
        std::fs::write(venv.join("bin/python"), "test interpreter").unwrap();
        let first_site = venv.join("lib/python3.12/site-packages");
        let first_sdk = first_site.join("_rocm_sdk_core");
        std::fs::create_dir_all(first_site.join("rocm_sdk_core-7.14.1.dist-info")).unwrap();
        std::fs::create_dir_all(first_sdk.join(".info")).unwrap();
        std::fs::write(first_sdk.join(".info/version"), "7.14.0\n").unwrap();
        std::fs::create_dir_all(first_sdk.join("bin")).unwrap();
        std::fs::write(first_sdk.join("bin/hipcc"), "stub").unwrap();
        std::fs::create_dir_all(first_sdk.join("lib")).unwrap();
        std::fs::write(first_sdk.join("lib/libamdhip64.so"), "library").unwrap();

        // A payload with the right version but no matching dist-info in its
        // own site must not be combined with the first site's wheel metadata.
        let second_site = venv.join("lib/python3.13/site-packages");
        let second_sdk = second_site.join("_rocm_sdk_core");
        std::fs::create_dir_all(second_sdk.join(".info")).unwrap();
        std::fs::write(second_sdk.join(".info/version"), "7.14.1\n").unwrap();
        std::fs::create_dir_all(second_sdk.join("bin")).unwrap();
        std::fs::write(second_sdk.join("bin/hipcc"), "stub").unwrap();
        std::fs::create_dir_all(second_sdk.join("lib")).unwrap();
        std::fs::write(second_sdk.join("lib/libamdhip64.so"), "library").unwrap();
        assert_eq!(active_therock_sdk(dir.path(), "7.14.1"), None);

        std::fs::create_dir_all(second_site.join("rocm_sdk_core-7.14.1.dist-info")).unwrap();
        let resolved = active_therock_sdk(dir.path(), "7.14.1").unwrap();
        assert_eq!(resolved.prefix, second_sdk);
        assert_eq!(resolved.python, venv.join("bin/python"));
        assert_eq!(resolved.version, "7.14.1");
    }

    #[test]
    fn therock_sdk_layout_rejects_wrong_payload_version_and_missing_split_libs() {
        let dir = tempfile::tempdir().unwrap();
        let venv = dir.path().join(".mlstack/rocm/7.14.1");
        let site = venv.join("lib/python3.12/site-packages");
        let sdk = site.join("_rocm_sdk_core");
        std::fs::create_dir_all(venv.join("bin")).unwrap();
        std::fs::write(venv.join("bin/python"), "test interpreter").unwrap();
        std::fs::create_dir_all(site.join("rocm_sdk_core-7.14.1.dist-info")).unwrap();
        std::fs::create_dir_all(sdk.join(".info")).unwrap();
        std::fs::write(sdk.join(".info/version"), "7.14.0\n").unwrap();
        std::fs::create_dir_all(sdk.join("bin")).unwrap();
        std::fs::write(sdk.join("bin/hipcc"), "stub").unwrap();
        std::fs::create_dir_all(sdk.join("lib")).unwrap();
        std::fs::write(sdk.join("lib/libamdhip64.so.1"), "test library").unwrap();
        assert_eq!(active_therock_sdk_prefix(dir.path(), "7.14.1"), None);
        std::fs::write(sdk.join(".info/version"), "7.14.1\n").unwrap();
        std::fs::remove_dir_all(sdk.join("lib")).unwrap();
        assert_eq!(active_therock_sdk_prefix(dir.path(), "7.14.1"), None);
    }

    #[test]
    fn test_repo_base_url_suse() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            ..Default::default()
        });
        let distro = suse_distro();
        let url = installer.repo_base_url(&distro).unwrap();
        assert_eq!(url, "https://repo.radeon.com/amdgpu/7.2/sle/15.7");
    }

    #[test]
    fn test_amdgpu_install_deb_url() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            ..Default::default()
        });
        let url = installer.amdgpu_install_deb_url(&ubuntu_distro()).unwrap();
        assert!(url.contains("7.2.4/ubuntu/noble"));
        assert!(url.contains("7.2.4.70204-1"));
        assert!(url.contains("ubuntu/noble"));
        assert!(url.ends_with(".deb"));
    }

    #[test]
    fn test_amdgpu_install_rpm_url() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            ..Default::default()
        });
        let url = installer.amdgpu_install_rpm_url("9");
        assert!(url.contains("7.2.4/rhel/9"));
        assert!(url.contains("7.2.4.70204-1"));
        assert!(url.contains("rhel/9"));
        assert!(url.ends_with(".noarch.rpm"));
    }

    #[test]
    fn test_apt_repo_config() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            ..Default::default()
        });
        let distro = ubuntu_distro();
        let repo = installer.apt_repo_config(&distro).unwrap();
        assert_eq!(repo.file_path, "/etc/apt/sources.list.d/rocm.list");
        assert!(repo.url.contains("rocm/apt/7.2"));
        assert!(repo.url.contains("noble"));
    }

    #[test]
    fn test_amdgpu_apt_repo_config() {
        let installer = RocmInstaller::new(RocmConfig {
            channel: RocmChannel::Legacy,
            ..Default::default()
        });
        let distro = ubuntu_distro();
        let repo = installer.amdgpu_apt_repo_config(&distro).unwrap();
        assert_eq!(repo.file_path, "/etc/apt/sources.list.d/amdgpu.list");
        assert!(repo.url.contains("amdgpu/7.2"));
    }

    #[test]
    fn test_apt_pin_config() {
        let installer = RocmInstaller::with_defaults();
        let (content, path) = installer.apt_pin_config();
        assert_eq!(path, "/etc/apt/preferences.d/rocm-pin-600");
        assert!(content.contains("Pin-Priority: 600"));
    }

    // --- Cross-channel parametric tests ---

    #[test]
    fn test_all_channels_version_consistency() {
        for choice in [1u8, 2, 3] {
            let ch = RocmChannel::from_choice(choice).unwrap();
            let config = RocmConfig {
                channel: ch,
                ..Default::default()
            };
            let installer = RocmInstaller::new(config);

            // Verify deb URL contains correct package version
            let deb_url = installer.amdgpu_install_deb_url(&ubuntu_distro()).unwrap();
            assert!(
                deb_url.contains(ch.pkg_version()),
                "deb URL for {:?} should contain pkg_version {}",
                ch,
                ch.pkg_version()
            );

            // Verify repo URL contains major_minor
            let distro = ubuntu_distro();
            let repo_url = installer.repo_base_url(&distro).unwrap();
            assert!(
                repo_url.contains(ch.major_minor()),
                "repo URL for {:?} should contain major_minor {}",
                ch,
                ch.major_minor()
            );
        }
    }

    #[test]
    fn test_install_type_metapackages() {
        for (itype, expected_pkg) in [
            (RocmInstallType::Standard, "rocm-libs"),
            (RocmInstallType::Minimal, "rocm-core"),
            (RocmInstallType::Full, "rocm-dev"),
            (RocmInstallType::Custom, "rocm-libs"),
        ] {
            let installer = RocmInstaller::new(RocmConfig {
                channel: RocmChannel::Legacy,
                install_type: itype,
                ..Default::default()
            });
            let cmds = installer.apt_install_commands(&ubuntu_distro()).unwrap();
            let meta_cmd = &cmds[3];
            assert!(
                meta_cmd.args.contains(&expected_pkg.to_string()),
                "Install type {:?} should use metapackage {}",
                itype,
                expected_pkg
            );
        }
    }

    // --- Up-to-date output detection ---

    #[test]
    fn test_is_up_to_date_yay_warning() {
        assert!(RocmInstaller::is_up_to_date_output(
            "warning: rocminfo is up to date -- skipping"
        ));
    }

    #[test]
    fn test_is_up_to_date_yay_warning_case_insensitive() {
        assert!(RocmInstaller::is_up_to_date_output(
            "WARNING: rocminfo is UP TO DATE -- skipping"
        ));
    }

    #[test]
    fn test_is_up_to_date_nothing_to_do() {
        assert!(RocmInstaller::is_up_to_date_output(
            " there is nothing to do\n"
        ));
    }

    #[test]
    fn test_is_up_to_date_already_installed() {
        assert!(RocmInstaller::is_up_to_date_output(
            "package already installed"
        ));
    }

    #[test]
    fn test_is_up_to_date_normal_output_is_false() {
        assert!(!RocmInstaller::is_up_to_date_output(
            "resolving dependencies...\nlooking for conflicting packages...\n"
        ));
    }

    #[test]
    fn test_is_up_to_date_error_output_is_false() {
        assert!(!RocmInstaller::is_up_to_date_output(
            "error: failed to prepare transaction\nerror: target not found: rocminfo"
        ));
    }

    #[test]
    fn test_is_up_to_date_empty_output_is_false() {
        assert!(!RocmInstaller::is_up_to_date_output(""));
    }

    #[test]
    fn test_is_up_to_date_pacman_skipping() {
        assert!(RocmInstaller::is_up_to_date_output(
            "warning: rocm-hip-sdk is up to date -- skipping"
        ));
    }

    // --- Pacman check-installed command construction ---

    #[test]
    fn test_build_pacman_check_installed_command() {
        let cmd = RocmInstaller::build_pacman_check_installed_command("rocminfo");
        assert_eq!(cmd.program, "pacman");
        assert_eq!(cmd.args, vec!["-Qi", "rocminfo"]);
    }

    #[test]
    fn test_build_pacman_check_installed_command_complex_pkg() {
        let cmd = RocmInstaller::build_pacman_check_installed_command("rocm-hip-sdk");
        assert_eq!(cmd.program, "pacman");
        assert!(cmd.args.contains(&"rocm-hip-sdk".to_string()));
    }
}

#[cfg(test)]
mod channel_env_tests {
    use super::RocmChannel;

    #[test]
    fn parses_plain_guarded_and_fish() {
        let f = RocmChannel::channel_from_env_body;
        assert_eq!(f("export ROCM_CHANNEL=stable\n"), Some(RocmChannel::Stable));
        assert_eq!(
            f("if [ -z \"${ROCM_CHANNEL:-}\" ]; then export ROCM_CHANNEL=legacy; fi"),
            Some(RocmChannel::Legacy)
        );
        assert_eq!(f("set -q ROCM_CHANNEL; or set -gx ROCM_CHANNEL preview"), Some(RocmChannel::Preview));
        assert_eq!(f("# export ROCM_CHANNEL=stable"), None);
        assert_eq!(f("export ROCM_CHANNEL=bogus"), None);
        // Spaces around `=` (plain and quoted values) are tolerated.
        assert_eq!(f("export ROCM_CHANNEL = stable"), Some(RocmChannel::Stable));
        assert_eq!(f("ROCM_CHANNEL = \"latest\""), Some(RocmChannel::Latest));
        // Mentions that are not assignments stay unrecognized.
        assert_eq!(f("export ROCM_CHANNEL_X=stable"), None);
        assert_eq!(f("grep ROCM_CHANNEL env"), None);
    }

    #[test]
    fn channel_env_last_invalid_assignment_wins() {
        assert_eq!(
            RocmChannel::channel_from_env_body("export ROCM_CHANNEL=stable\nexport ROCM_CHANNEL=bogus\n"),
            None
        );
    }

    #[test]
    fn invalid_assignment_is_distinct_from_missing() {
        assert_eq!(RocmChannel::channel_assignment("export ROCM_CHANNEL=bogus\n"), Some(None));
        assert_eq!(RocmChannel::channel_assignment("echo hi\n"), None);
    }

    #[test]
    fn last_assignment_wins() {
        assert_eq!(
            RocmChannel::channel_from_env_body("export ROCM_CHANNEL=stable\necho ROCM_CHANNEL=latest\n"),
            Some(RocmChannel::Stable)
        );
        assert_eq!(
            RocmChannel::channel_from_env_body("export ROCM_CHANNEL=stable\nexport ROCM_CHANNEL=\"latest\"\n"),
            Some(RocmChannel::Latest)
        );
    }

    #[test]
    fn version_round_trips_to_its_channel() {
        // Every channel's pinned version maps back to itself (update-apply
        // parity: the planned target selects the confirmed channel again).
        for channel in [
            RocmChannel::Legacy,
            RocmChannel::Stable,
            RocmChannel::Latest,
            RocmChannel::Preview,
        ] {
            assert_eq!(
                RocmChannel::for_version_to_channel(channel.version()),
                Some(channel)
            );
        }
        // Unpinned and unparsable inputs yield None (no channel guessed).
        assert_eq!(RocmChannel::for_version_to_channel("9.9.9"), None);
        assert_eq!(RocmChannel::for_version_to_channel("latest"), None);
        assert_eq!(RocmChannel::for_version_to_channel("  7.14.1  "), Some(RocmChannel::Latest));
    }
}
