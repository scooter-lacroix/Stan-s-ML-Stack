//! Trusted executable resolution for privilege transitions.
//!
//! Credential-bearing commands must never resolve `sudo` or its child tools
//! through the caller's `PATH`.  This module limits lookup to fixed system
//! locations and rejects executables/directories that a non-root account can
//! replace.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const SUDO_CANDIDATES: &[&str] = &["/usr/bin/sudo", "/bin/sudo", "/usr/local/bin/sudo"];

const SYSTEM_PATH_CANDIDATES: &[&str] = &[
    "/opt/rocm/bin",
    "/opt/rocm/hip/bin",
    "/usr/local/sbin",
    "/usr/local/bin",
    "/usr/sbin",
    "/usr/bin",
    "/sbin",
    "/bin",
];

/// Resolve `sudo` only from fixed, root-controlled system locations.
pub fn trusted_sudo() -> io::Result<PathBuf> {
    trusted_executable(SUDO_CANDIDATES, "sudo")
}

/// Build a minimal `PATH` containing only root-owned, non-writable system
/// directories. The inherited process environment is deliberately ignored.
pub fn trusted_system_path() -> io::Result<OsString> {
    let mut directories = Vec::new();
    for &candidate in SYSTEM_PATH_CANDIDATES {
        let path = Path::new(candidate);
        if matches!(is_trusted_directory(path), Ok(true)) {
            if let Ok(canonical) = fs::canonicalize(path) {
                if !directories.contains(&canonical) {
                    directories.push(canonical);
                }
            }
        }
    }

    if directories.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no trusted system PATH directories are available",
        ));
    }

    std::env::join_paths(directories).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("could not construct trusted system PATH: {error}"),
        )
    })
}

/// Resolve a helper from an explicit candidate list after checking its owner,
/// mode, and parent directories. Candidate lists must contain absolute paths.
pub(crate) fn trusted_executable(candidates: &[&str], description: &str) -> io::Result<PathBuf> {
    let mut found_untrusted = false;
    for &candidate in candidates {
        let path = Path::new(candidate);
        if !path.is_absolute() {
            continue;
        }
        match is_trusted_executable(path) {
            Ok(true) => return Ok(path.to_path_buf()),
            Ok(false) => found_untrusted = true,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(_) => found_untrusted = true,
        }
    }

    let (kind, detail) = if found_untrusted {
        (
            io::ErrorKind::PermissionDenied,
            format!("no root-controlled {description} executable is available"),
        )
    } else {
        (
            io::ErrorKind::NotFound,
            format!("{description} is not installed in a trusted system location"),
        )
    };
    Err(io::Error::new(kind, detail))
}

#[cfg(unix)]
fn is_trusted_executable(path: &Path) -> io::Result<bool> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let canonical = fs::canonicalize(path)?;
    let metadata = fs::metadata(&canonical)?;
    if !metadata.is_file()
        || metadata.uid() != 0
        || metadata.permissions().mode() & 0o022 != 0
        || metadata.permissions().mode() & 0o111 == 0
    {
        return Ok(false);
    }
    Ok(trusted_ancestors(path)? && trusted_ancestors(&canonical)?)
}

#[cfg(not(unix))]
fn is_trusted_executable(_path: &Path) -> io::Result<bool> {
    Ok(false)
}

#[cfg(unix)]
fn is_trusted_directory(path: &Path) -> io::Result<bool> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let canonical = match fs::canonicalize(path) {
        Ok(path) => path,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    let metadata = fs::metadata(&canonical)?;
    if !metadata.is_dir() || metadata.uid() != 0 || metadata.permissions().mode() & 0o022 != 0 {
        return Ok(false);
    }
    Ok(trusted_ancestors(path)? && trusted_ancestors(&canonical)?)
}

#[cfg(not(unix))]
fn is_trusted_directory(_path: &Path) -> io::Result<bool> {
    Ok(false)
}

#[cfg(unix)]
fn trusted_ancestors(path: &Path) -> io::Result<bool> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let Some(parent) = path.parent() else {
        return Ok(false);
    };
    for ancestor in parent.ancestors() {
        let metadata = fs::metadata(ancestor)?;
        if !metadata.is_dir() || metadata.uid() != 0 || metadata.permissions().mode() & 0o022 != 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn trusted_path_excludes_inherited_entries() {
        let path = match trusted_system_path() {
            Ok(path) => path,
            Err(error) => {
                assert_eq!(error.kind(), io::ErrorKind::NotFound);
                assert!(SYSTEM_PATH_CANDIDATES.iter().all(|candidate| {
                    !matches!(is_trusted_directory(Path::new(candidate)), Ok(true))
                }));
                return;
            }
        };
        let entries: Vec<_> = std::env::split_paths(&path).collect();
        assert!(!entries.is_empty());
        assert!(entries.iter().all(|entry| entry.is_absolute()));
        assert!(!entries.contains(&PathBuf::from("/tmp/attacker-bin")));
    }

    #[test]
    fn sudo_candidates_are_fixed_absolute_paths() {
        assert!(SUDO_CANDIDATES
            .iter()
            .all(|candidate| Path::new(candidate).is_absolute()));
        assert!(!SUDO_CANDIDATES.iter().any(|candidate| *candidate == "sudo"));
    }

    #[test]
    fn writable_executable_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let executable = dir.path().join("sudo");
        let mut file = fs::File::create(&executable).unwrap();
        file.write_all(b"#!/bin/sh\n").unwrap();
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o777)).unwrap();
        assert!(!is_trusted_executable(&executable).unwrap());
    }

    #[test]
    fn writable_parent_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let executable = dir.path().join("sudo");
        let mut file = fs::File::create(&executable).unwrap();
        file.write_all(b"#!/bin/sh\n").unwrap();
        fs::set_permissions(&executable, fs::Permissions::from_mode(0o755)).unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o777)).unwrap();
        assert!(!is_trusted_executable(&executable).unwrap());
    }
}
