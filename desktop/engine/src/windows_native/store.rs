//! Versioned, private install generations. A venv contains absolute launchers,
//! so its generation keeps the same path from creation through use. Only the
//! small current.json pointer changes. An interrupted install is never current.
use super::{
    install_lifecycle::PreparationError,
    paths::{child_dir, regular},
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ready {
    schema: u8,
    id: String,
    version: String,
    generation: String,
}

fn load(path: &Path) -> Result<Ready, String> {
    regular(path, false)?;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(4097)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 4096 {
        return Err("The component receipt is too large.".into());
    }
    serde_json::from_slice(&bytes).map_err(|_| "The component receipt is invalid.".into())
}
fn generation(name: &str) -> bool {
    name.strip_prefix("generation-")
        .is_some_and(|tail| tail.len() == 16 && tail.bytes().all(|b| b.is_ascii_alphanumeric()))
}

pub(super) fn directory(
    local: &Path,
    id: &str,
    version: &str,
    create: bool,
) -> Result<Option<PathBuf>, String> {
    regular(local, true)?;
    let mut path = local.to_owned();
    for name in ["Rusty Stack", "components", id, version] {
        if name.is_empty()
            || name == "."
            || name == ".."
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b" .-+".contains(&b))
        {
            return Err("Invalid compiled installation path.".into());
        }
        if create {
            path = child_dir(&path, name)?;
            continue;
        }
        path.push(name);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.to_string()),
            Ok(_) => regular(&path, true)?,
        }
    }
    Ok(Some(path))
}

pub(super) fn selected(
    dir: &Path,
    id: &str,
    version: &str,
) -> Result<Option<(String, PathBuf)>, String> {
    let pointer = dir.join("current.json");
    match fs::symlink_metadata(&pointer) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
        _ => {}
    };
    let ready = load(&pointer)?;
    if ready.schema != 1
        || ready.id != id
        || ready.version != version
        || !generation(&ready.generation)
    {
        return Err("The component pointer does not identify a valid installation.".into());
    }
    let base = dir.join(&ready.generation);
    regular(&base, true)?;
    if load(&base.join("installed.json"))? != ready {
        return Err("The selected generation and component receipts disagree.".into());
    }
    let payload = base.join("payload");
    regular(&payload, true)?;
    Ok(Some((ready.generation, payload)))
}
pub(super) fn selected_exact(
    dir: &Path,
    id: &str,
    version: &str,
    expected: &str,
) -> Result<(String, PathBuf), String> {
    let found = selected(dir, id, version)?.ok_or("No selected managed component exists.")?;
    if found.0 != expected {
        return Err("The reviewed component generation has changed. Refresh and retry.".into());
    }
    Ok(found)
}
pub(super) fn current(dir: &Path, id: &str, version: &str) -> Result<Option<PathBuf>, String> {
    Ok(selected(dir, id, version)?.map(|(_, p)| p))
}
pub(super) fn lease(dir: &Path, create: bool) -> Result<fs::File, String> {
    let name = dir.join(".operation");
    if name.exists() {
        regular(&name, false)?;
    }
    let f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(create)
        .truncate(false)
        .open(&name)
        .map_err(|e| format!("Could not access the component operation lock: {e}"))?;
    f.try_lock()
        .map_err(|_| "This component has another active operation; wait for it before retrying.")?;
    Ok(f)
}
pub(super) fn remove(dir: &Path, id: &str, version: &str, expect: &str) -> Result<PathBuf, String> {
    let (name, payload) = selected_exact(dir, id, version, expect)?;
    let suffix = name
        .strip_prefix("generation-")
        .ok_or("Unexpected generation identity.")?;
    let old = payload.parent().ok_or("Missing generation directory.")?;
    let dest = dir.join(format!("removed-{suffix}"));
    let tomb = dir.join(format!("removed-{suffix}.json"));
    if dest.try_exists().map_err(|e| e.to_string())?
        || tomb.try_exists().map_err(|e| e.to_string())?
    {
        return Err(
            "There is already a retained removal with this identity; nothing was overwritten."
                .into(),
        );
    }
    // Deactivate the selected generation before moving its complete, recoverable
    // directory. A crash can leave only an unregistered, never partially active
    // installation. Do not recursively delete user files, change a developer's
    // environment, or touch any other installation.
    let pointer = dir.join("current.json");
    fs::rename(&pointer, &tomb).map_err(|e| format!("Could not deactivate this component: {e}"))?;
    if let Err(e) = fs::rename(old, &dest) {
        return match fs::rename(&tomb,&pointer) {Ok(())=>Err(format!("Windows could not move the installation; it is still selected. Close any program using it and retry: {e}")),Err(restore)=>Err(format!("The component was deactivated but its files were not moved. Its recoverable pointer is {} ({restore}).",tomb.display()))};
    }
    Ok(dest)
}
pub(super) struct Stage {
    pub(crate) dir: tempfile::TempDir,
    pub(crate) payload: PathBuf,
    pub(crate) work: PathBuf,
}
impl Stage {
    pub(super) fn new(root: &Path) -> Result<Self, String> {
        let dir = tempfile::Builder::new()
            .prefix("generation-")
            .rand_bytes(16)
            .tempdir_in(root)
            .map_err(|e| e.to_string())?;
        let payload = child_dir(dir.path(), "payload")?;
        let work = child_dir(dir.path(), "work")?;
        Ok(Self { dir, payload, work })
    }
    fn abort(self, error: PreparationError) -> Result<Option<PathBuf>, String> {
        // The exact TempDir is owned by this unregistered attempt, never a
        // selected generation. Check close explicitly rather than trusting Drop.
        let path = self.dir.path().to_owned();
        let failure = match self.dir.close() {
            Ok(()) => error,
            Err(cleanup) => error.cleanup_failed(format!(
                "Could not remove temporary installation files at {}: {cleanup}.",
                path.display()
            )),
        };
        match failure {
            PreparationError::Canceled => Ok(None),
            PreparationError::Failed(error) => Err(error),
        }
    }

    #[cfg(test)]
    pub(super) fn publish(self, root: &Path, id: &str, version: &str) -> Result<PathBuf, String> {
        self.finish(root, id, version, Ok(()), || Ok(()))?
            .ok_or_else(|| "Unexpected test publication cancellation.".into())
    }

    /// None is a confirmed pre-publication cancellation, never best-effort
    /// cleanup. The caller keeps the component lease across finish.
    pub(super) fn finish(
        self,
        root: &Path,
        id: &str,
        version: &str,
        prepared: Result<(), PreparationError>,
        check: impl Fn() -> Result<(), PreparationError>,
    ) -> Result<Option<PathBuf>, String> {
        if let Err(error) = prepared.and_then(|()| check()) {
            return self.abort(error);
        }
        let name = self
            .dir
            .path()
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or("Invalid installation generation.")?;
        if !generation(name) {
            return Err("Unexpected installation generation name.".into());
        }
        let receipt = Ready {
            schema: 1,
            id: id.into(),
            version: version.into(),
            generation: name.into(),
        };
        let data = serde_json::to_vec(&receipt).map_err(|e| e.to_string())?;
        // Only this private, never-published scratch directory is cleaned.
        fs::remove_dir_all(&self.work)
            .map_err(|e| format!("Could not clean the temporary downloads: {e}"))?;
        let save = |f: &mut fs::File| -> Result<(), String> {
            f.write_all(&data)
                .and_then(|_| f.sync_all())
                .map_err(|e| e.to_string())
        };
        save(
            &mut fs::File::create_new(self.dir.path().join("installed.json"))
                .map_err(|e| e.to_string())?,
        )?;
        let mut pointer = tempfile::NamedTempFile::new_in(root).map_err(|e| e.to_string())?;
        save(pointer.as_file_mut())?;
        if let Err(error) = check() {
            let error = match pointer.close() {
                Ok(()) => error,
                Err(cleanup) => error.cleanup_failed(format!(
                    "Could not remove the pending installation receipt: {cleanup}."
                )),
            };
            return self.abort(error);
        }
        // This replacement commits the prepared generation. Cancellation
        // after the decision cannot turn a committed result into canceled.
        // If commit fails, the TempDir is dropped and old current remains.
        pointer
            .persist(root.join("current.json"))
            .map_err(|e| format!("Could not select the verified installation: {e}"))?;
        let _kept = self.dir.keep();
        Ok(Some(self.payload))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_exact_rejects_removed_and_replaced_generations_without_mutation() {
        let tmp = tempfile::tempdir().unwrap();
        let root = directory(tmp.path(), "rocm", "10.2.0", true)
            .unwrap()
            .unwrap();
        let first = Stage::new(&root)
            .unwrap()
            .publish(&root, "rocm", "10.2.0")
            .unwrap();
        let (first_id, first_path) = selected(&root, "rocm", "10.2.0").unwrap().unwrap();
        assert_eq!(first_path, first);
        assert_eq!(
            selected_exact(&root, "rocm", "10.2.0", &first_id)
                .unwrap()
                .1,
            first
        );
        let second = Stage::new(&root)
            .unwrap()
            .publish(&root, "rocm", "10.2.0")
            .unwrap();
        assert!(selected_exact(&root, "rocm", "10.2.0", &first_id).is_err());
        assert!(
            first.exists(),
            "A stale verification must not deactivate the old payload."
        );
        let (second_id, second_path) = selected(&root, "rocm", "10.2.0").unwrap().unwrap();
        assert_eq!(second, second_path);
        assert!(remove(&root, "rocm", "10.2.0", &first_id).is_err());
        assert_eq!(
            selected_exact(&root, "rocm", "10.2.0", &second_id)
                .unwrap()
                .1,
            second
        );
        remove(&root, "rocm", "10.2.0", &second_id).unwrap();
        assert!(selected_exact(&root, "rocm", "10.2.0", &second_id).is_err());
    }

    #[test]
    fn removing_selected_generation_preserves_old_sdk_in_both_install_orders() {
        for legacy_first in [true, false] {
            let root = tempfile::tempdir().unwrap();
            let legacy = root.path().join("hip-7.2-driver");
            let legacy_write = || {
                fs::create_dir(&legacy).unwrap();
                fs::write(legacy.join("sentinel"), b"legacy HIP untouched").unwrap();
            };
            if legacy_first {
                legacy_write()
            }
            let d = directory(root.path(), "rocm", "10.2.0", true)
                .unwrap()
                .unwrap();
            let key = lease(&d, true).unwrap();
            assert!(lease(&d, false).is_err());
            let a = Stage::new(&d).unwrap();
            fs::write(a.payload.join("owned"), b"sdk").unwrap();
            a.publish(&d, "rocm", "10.2.0").unwrap();
            if !legacy_first {
                legacy_write()
            }
            let (gen, p) = selected(&d, "rocm", "10.2.0").unwrap().unwrap();
            fs::write(p.join("user-added"), b"keep").unwrap();
            assert!(remove(&d, "rocm", "10.2.0", "generation-invalid").is_err());
            let removed = remove(&d, "rocm", "10.2.0", &gen).unwrap();
            assert!(current(&d, "rocm", "10.2.0").unwrap().is_none());
            assert!(!p.exists());
            assert_eq!(
                fs::read(removed.join("payload/user-added")).unwrap(),
                b"keep"
            );
            assert_eq!(
                fs::read(legacy.join("sentinel")).unwrap(),
                b"legacy HIP untouched"
            );
            drop(key);
        }
    }
    #[test]
    fn last_precommit_cancel_keeps_old_selection_and_cleans_all_staging() {
        let tmp = tempfile::tempdir().unwrap();
        let root = directory(tmp.path(), "rocm", "10.2.0", true)
            .unwrap()
            .unwrap();
        let _lease = lease(&root, true).unwrap();
        let old = Stage::new(&root)
            .unwrap()
            .publish(&root, "rocm", "10.2.0")
            .unwrap();
        let old_pointer = fs::read(root.join("current.json")).unwrap();
        let baseline_count = fs::read_dir(&root).unwrap().count();
        let staged = Stage::new(&root).unwrap();
        let path = staged.dir.path().to_owned();
        fs::write(staged.work.join("partial"), b"owned").unwrap();
        let checks = std::cell::Cell::new(0);
        let result = staged
            .finish(&root, "rocm", "10.2.0", Ok(()), || {
                let before = checks.get();
                checks.set(before + 1);
                if before == 0 {
                    Ok(())
                } else {
                    assert!(path.join("installed.json").exists());
                    assert_eq!(fs::read(root.join("current.json")).unwrap(), old_pointer);
                    Err(PreparationError::Canceled)
                }
            })
            .unwrap();
        assert_eq!(result, None);
        assert_eq!(checks.get(), 2);
        assert!(!path.exists());
        assert_eq!(fs::read_dir(&root).unwrap().count(), baseline_count);
        assert_eq!(current(&root, "rocm", "10.2.0").unwrap(), Some(old.clone()));
        assert_eq!(fs::read(root.join("current.json")).unwrap(), old_pointer);

        let (cancel, receiver) = tokio::sync::watch::channel(false);
        let calls = std::cell::Cell::new(0);
        let committed = Stage::new(&root)
            .unwrap()
            .finish(&root, "rocm", "10.2.0", Ok(()), || {
                let decision = super::super::install_lifecycle::check_install_request(&receiver);
                calls.set(calls.get() + 1);
                if calls.get() == 2 {
                    // A request after the final admission decision must not
                    // relabel the generation that this attempt commits.
                    cancel.send(true).unwrap();
                }
                decision
            })
            .unwrap()
            .unwrap();
        assert_eq!(calls.get(), 2);
        assert_ne!(old, committed);
        assert_eq!(current(&root, "rocm", "10.2.0").unwrap(), Some(committed));
    }

    #[test]
    fn uncertain_stage_cleanup_is_not_reported_as_canceled() {
        let tmp = tempfile::tempdir().unwrap();
        let root = directory(tmp.path(), "rocm", "10.2.0", true)
            .unwrap()
            .unwrap();
        let _lease = lease(&root, true).unwrap();
        let staged = Stage::new(&root).unwrap();
        let path = staged.dir.path().to_owned();
        fs::rename(&path, root.join("retained-fixture")).unwrap();
        fs::write(&path, b"unexpected file at former stage").unwrap();
        let error = staged
            .finish(
                &root,
                "rocm",
                "10.2.0",
                Err(PreparationError::Canceled),
                || panic!("failed stage cannot reach publication"),
            )
            .unwrap_err();
        assert!(error.contains("Cancellation cleanup could not be confirmed"));
        assert!(error.contains("Could not remove temporary installation files"));
        assert!(!root.join("current.json").exists());
        assert_eq!(fs::read(path).unwrap(), b"unexpected file at former stage");
    }

    #[test]
    fn discovery_never_creates_and_failure_never_displaces_a_generation() {
        let root = tempfile::tempdir().unwrap();
        assert!(directory(root.path(), "rocm", "10.2.0", false)
            .unwrap()
            .is_none());
        let dir = directory(root.path(), "rocm", "10.2.0", true)
            .unwrap()
            .unwrap();
        let a = Stage::new(&dir).unwrap();
        let expected = a.payload.clone();
        a.publish(&dir, "rocm", "10.2.0").unwrap();
        let failed = Stage::new(&dir).unwrap();
        let failed_path = failed.dir.path().to_owned();
        drop(failed);
        assert!(!failed_path.exists());
        assert_eq!(
            current(&dir, "rocm", "10.2.0").unwrap(),
            Some(expected.clone())
        );
        let b = Stage::new(&dir).unwrap();
        let new = b.publish(&dir, "rocm", "10.2.0").unwrap();
        assert_ne!(expected, new);
        assert!(expected.is_dir());
        assert_eq!(current(&dir, "rocm", "10.2.0").unwrap(), Some(new));
        fs::write(
            dir.join("current.json"),
            br#"{"schema":1,"id":"rocm","version":"10.2.0","generation":"../user"}"#,
        )
        .unwrap();
        assert!(current(&dir, "rocm", "10.2.0").is_err());
    }
}
