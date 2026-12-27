//! Native broker preparation from independently authenticated publisher bytes.
//! No OS authorization or install action comes from this module. A native
//! caller must hold the actual libapt/dpkg transaction locks across this review.
use super::*;

#[derive(PartialEq, Eq)]
struct LockedDatabaseSnapshot {
    status: probe::StatusIdentity,
    extended: Option<probe::StatusIdentity>,
    status_sha: String,
    extended_sha: Option<String>,
}
pub struct BrokerCatalog {
    pins: Pins,
    catalog: VerifiedCatalog,
    release_sha: String,
    verified_records: BTreeSet<usize>,
    snapshot: Option<LockedDatabaseSnapshot>,
    #[cfg(test)]
    fixture_root: Option<std::path::PathBuf>,
}
impl BrokerCatalog {
    /// Root-owned broker caller only. Normal OS authorization, executable
    /// ownership, and lock lifecycle are separately enforced by its entrypoint.
    pub fn authenticate(cancel: &AtomicBool) -> Result<Self> {
        if unsafe { libc::getuid() } != 0 || unsafe { libc::geteuid() } != 0 {
            return Err(ReviewState::UnsupportedHost);
        }
        host_os_admitted()?;
        // Root libapt must not be given untrusted system paths, even for its
        // initial lock and archive preparation. The C++ lane repeats the native
        // ownership/config check, and the final review re-reads held state.
        probe::status_identity()?;
        disk_info("/opt")?;
        disk_info("/var/cache/apt/archives")?;
        let p = pins()?;
        let key = fetch_small(KEY_URL, META_MAX, cancel)?;
        let sig = fetch_small(RELEASE_URL, META_MAX, cancel)?;
        let index = fetch_small(INDEX_URL, p.amd_index_bytes, cancel)?;
        let catalog = authenticate_with(&p, &key, &sig, &index, |key, signed, fpr| {
            probe::official_signature(key, signed, fpr, cancel)
        })?;
        Ok(Self {
            pins: p,
            catalog,
            release_sha: digest(&sig),
            verified_records: BTreeSet::new(),
            snapshot: None,
            #[cfg(test)]
            fixture_root: None,
        })
    }
    #[cfg(test)]
    pub fn actual_fixture(dir: &Path, cancel: &AtomicBool) -> Self {
        let p = pins().unwrap();
        let key = fs::read(dir.join("rocm.gpg.key")).unwrap();
        let sig = fs::read(dir.join("InRelease")).unwrap();
        let index = fs::read(dir.join("Packages.gz")).unwrap();
        let catalog = authenticate_with(&p, &key, &sig, &index, |k, s, f| {
            probe::actual_fixture_signature(k, s, f, cancel)
        })
        .unwrap();
        Self {
            pins: p,
            catalog,
            release_sha: digest(&sig),
            verified_records: BTreeSet::new(),
            snapshot: None,
            #[cfg(test)]
            fixture_root: None,
        }
    }
    #[cfg(test)]
    pub fn fixture_verified_records(&self) -> usize {
        self.verified_records.len()
    }
    #[cfg(test)]
    pub fn fixture_root(&mut self, root: std::path::PathBuf) {
        self.fixture_root = Some(root);
    }
    fn current_snapshot(&self, cancel: &AtomicBool) -> Result<LockedDatabaseSnapshot> {
        #[cfg(test)]
        if let Some(root) = &self.fixture_root {
            let status_path = root.join("status");
            let ext_path = root.join("extended_states");
            let identity = |p: &Path| -> Result<Option<probe::StatusIdentity>> {
                match fs::symlink_metadata(p) {
                    Ok(m)
                        if m.is_file()
                            && m.uid() == unsafe { libc::getuid() }
                            && m.mode() & 0o022 == 0
                            && m.nlink() == 1 =>
                    {
                        Ok(Some(probe::metadata_identity(&m)))
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
                    _ => Err(ReviewState::InventoryUnavailable),
                }
            };
            let status = identity(&status_path)?.ok_or(ReviewState::InventoryUnavailable)?;
            let extended = identity(&ext_path)?;
            let status_sha = probe::held_status_digest(&status_path, &status, cancel)?;
            let extended_sha = extended
                .as_ref()
                .map(|m| probe::held_status_digest(&ext_path, m, cancel))
                .transpose()?;
            if identity(&status_path)?.as_ref() != Some(&status) || identity(&ext_path)? != extended
            {
                return Err(ReviewState::SnapshotChanged);
            }
            return Ok(LockedDatabaseSnapshot {
                status,
                extended,
                status_sha,
                extended_sha,
            });
        }
        if unsafe { libc::getuid() } != 0 || unsafe { libc::geteuid() } != 0 {
            return Err(ReviewState::UnsupportedHost);
        }
        let status = probe::status_identity()?;
        let extended = probe::extended_state_identity()?;
        let status_sha = probe::status_digest(&status, cancel)?;
        let extended_sha = probe::extended_state_digest(&extended, cancel)?;
        if probe::status_identity()? != status || probe::extended_state_identity()? != extended {
            return Err(ReviewState::SnapshotChanged);
        }
        Ok(LockedDatabaseSnapshot {
            status,
            extended,
            status_sha,
            extended_sha,
        })
    }
    /// Native adapter calls this after actual kernel lock acquisition but
    /// BEFORE its fresh libapt cache loads dpkg status and auto/manual state.
    /// No caller may substitute its own snapshot or reuse an old one.
    pub fn capture_locked_snapshot(&mut self, cancel: &AtomicBool) -> bool {
        if self.snapshot.is_some() {
            return false;
        }
        let Ok(snapshot) = self.current_snapshot(cancel) else {
            return false;
        };
        self.snapshot = Some(snapshot);
        true
    }
    pub fn snapshot_unchanged(&self, cancel: &AtomicBool) -> bool {
        self.snapshot.as_ref().is_some_and(|original| {
            self.current_snapshot(cancel)
                .is_ok_and(|current| &current == original)
        })
    }
    /// Every actual native libapt selected-version package-file record must
    /// match the complete signed stanza. The native index is immutable recipe
    /// order, not a caller-supplied arbitrary package identity.
    pub fn verify_record(&mut self, index: usize, raw: &[u8]) -> bool {
        if self.snapshot.is_none() {
            return false;
        }
        let Some(pin) = self.catalog.pins.get(index) else {
            return false;
        };
        let Some(signed) = self.catalog.signed_rows.get(&pin.name) else {
            return false;
        };
        if raw.is_empty() || raw.len() > APT_LIMIT {
            return false;
        }
        let Ok(raw) = std::str::from_utf8(raw) else {
            return false;
        };
        if local_metadata(raw, pin, signed).is_err() {
            return false;
        }
        self.verified_records.insert(index);
        true
    }
    /// Independently read the actual held system inventory and compare its
    /// exact missing set and all signed records against the native plan's mask.
    /// The result is not evidence of locking by itself; only the broker owns
    /// the live native cache object. Never authorize mutation with it alone.
    pub fn confirm_observed(
        &self,
        mask: u16,
        reviewed: &[u8],
        cancel: &AtomicBool,
    ) -> std::result::Result<ExpectedInstallPlan, ConstraintError> {
        self.confirm_observed_inner(mask, reviewed, cancel, None)
    }
    /// Revalidate exact held archive bodies before crediting their already
    /// consumed cache bytes. A renderer cannot supply this allowance.
    pub fn confirm_after_acquisition(
        &self,
        mask: u16,
        reviewed: &[u8],
        cancel: &AtomicBool,
        held: &mut HeldBodySet,
    ) -> std::result::Result<ExpectedInstallPlan, ConstraintError> {
        held.revalidate(cancel)?;
        let (staged, sha) = held.staged_bytes_and_plan_sha()?;
        let fresh = self.confirm_observed_inner(mask, reviewed, cancel, Some(staged))?;
        if fresh.sha256()? != sha {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        Ok(fresh)
    }
    fn confirm_observed_inner(
        &self,
        mask: u16,
        reviewed: &[u8],
        cancel: &AtomicBool,
        staged: Option<u64>,
    ) -> std::result::Result<ExpectedInstallPlan, ConstraintError> {
        if mask == 0 || mask >> self.catalog.pins.len() != 0 {
            return Err(ConstraintError::IncompleteClosure);
        }
        if unsafe { libc::getuid() } != 0
            || unsafe { libc::geteuid() } != 0
            || host_os_admitted().is_err()
        {
            return Err(ConstraintError::Unverified);
        }
        if canceled(cancel).is_err() {
            return Err(ConstraintError::Canceled);
        }
        let bad = |_: ReviewState| ConstraintError::Unverified;
        if !self.snapshot_unchanged(cancel) {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        let db = probe::status_identity().map_err(bad)?;
        let all = probe::dpkg_inventory(cancel)
            .and_then(|v| inventory(&v))
            .map_err(bad)?;
        let (rows, legacy) = compare(&self.catalog.pins, &all);
        if !legacy.is_empty() || rows.iter().any(|r| r.existing == ExistingState::Conflict) {
            return Err(ConstraintError::IncompleteClosure);
        }
        // This initial supported route must not overwrite an unrecorded or
        // partial preexisting owner library tree.
        match fs::symlink_metadata(LIBRARY_ROOT.trim_end_matches("/lib")) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            _ => return Err(ConstraintError::IncompleteClosure),
        }
        let amd: BTreeSet<_> = rows
            .iter()
            .filter(|r| r.existing == ExistingState::Missing)
            .map(|r| r.pin.name.clone())
            .collect();
        let missing: BTreeSet<_> = self
            .catalog
            .pins
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1u16 << i) != 0)
            .map(|(i, _)| i)
            .collect();
        let expected: BTreeSet<_> = self
            .catalog
            .pins
            .iter()
            .enumerate()
            .filter(|(_, p)| amd.contains(&p.name))
            .map(|(i, _)| i)
            .collect();
        if self.verified_records != missing || missing != expected {
            return Err(ConstraintError::IncompleteClosure);
        }
        let dl = rows
            .iter()
            .filter(|r| r.existing == ExistingState::Missing)
            .map(|r| r.pin.download_bytes)
            .sum();
        let kib = rows
            .iter()
            .filter(|r| r.existing == ExistingState::Missing)
            .map(|r| r.pin.installed_kib)
            .sum();
        let (td, tb) = disk_info("/opt").map_err(bad)?;
        let (cd, cb) = disk_info("/var/cache/apt/archives").map_err(bad)?;
        let largest = rows
            .iter()
            .filter(|r| r.existing == ExistingState::Missing)
            .map(|r| r.pin.download_bytes)
            .max()
            .unwrap_or(0);
        if !acquisition_capacity(
            td == cd,
            (tb, cb),
            (dl, largest, kib),
            self.pins.minimum_free_bytes,
            staged,
        ) {
            return Err(ConstraintError::InsufficientCapacity);
        }
        if probe::status_identity().map_err(bad)? != db {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        let status = probe::status_digest(&db, cancel).map_err(|e| {
            if e == ReviewState::Canceled {
                ConstraintError::Canceled
            } else {
                ConstraintError::ChangedOrMalformed
            }
        })?;
        if !self.snapshot_unchanged(cancel) {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        let anchored = self
            .snapshot
            .as_ref()
            .ok_or(ConstraintError::ChangedOrMalformed)?;
        if status != anchored.status_sha {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        let changes = Changes {
            amd,
            additional: Vec::new(),
        };
        let fresh = install_contract::prepare(
            &self.pins,
            &self.catalog,
            &rows,
            &changes,
            &self.release_sha,
            &status,
            &anchored.extended_sha,
        )?;
        fresh.matches_fresh_constraint(reviewed)?;
        if canceled(cancel).is_err() {
            return Err(ConstraintError::Canceled);
        }
        Ok(fresh)
    }
}

/// The private promotion keeps the complete archive set plus one fresh copy
/// of the largest selected package. After exact held-body verification,
/// restore only those already-counted approved bytes to the original disk
/// review; never discount arbitrary existing files or count them twice.
fn acquisition_capacity(
    shared: bool,
    free: (u64, u64),
    sizes: (u64, u64, u64),
    floor: u64,
    staged: Option<u64>,
) -> bool {
    let (target, cache) = free;
    let (download, largest, installed_kib) = sizes;
    if download == 0 || largest == 0 || largest > download {
        return false;
    }
    if let Some(bytes) = staged {
        if bytes != download {
            return false;
        }
        let Some(virtual_cache) = cache.checked_add(bytes) else {
            return false;
        };
        let virtual_target = if shared {
            let Some(v) = target.checked_add(bytes) else {
                return false;
            };
            v
        } else {
            target
        };
        let Some(installed) = installed_kib.checked_mul(1024) else {
            return false;
        };
        let actual_target = if shared { target.min(cache) } else { target };
        actual_target >= installed
            && disk_enough(
                shared,
                virtual_target,
                virtual_cache,
                download,
                installed_kib,
                floor,
            )
    } else {
        let Some(peak) = download.checked_add(largest) else {
            return false;
        };
        let actual_cache = if shared { cache.min(target) } else { cache };
        actual_cache >= peak && disk_enough(shared, target, cache, download, installed_kib, floor)
    }
}
#[cfg(test)]
mod acquisition_capacity_tests {
    use super::*;
    #[test]
    fn verified_stage_capacity_has_copy_peak_without_double_counting() {
        // 4KiB compressed total, 3KiB largest, 8KiB installed, 12KiB floor.
        assert!(acquisition_capacity(
            true,
            (12288, 12288),
            (4096, 3072, 8),
            12288,
            None
        ));
        assert!(acquisition_capacity(
            true,
            (8192, 8192),
            (4096, 3072, 8),
            12288,
            Some(4096)
        ));
        assert!(!acquisition_capacity(
            true,
            (8191, 8191),
            (4096, 3072, 8),
            12288,
            Some(4096)
        ));
        assert!(!acquisition_capacity(
            true,
            (8192, 8192),
            (4096, 3072, 8),
            12288,
            Some(4095)
        ));
        assert!(!acquisition_capacity(
            false,
            (8192, 4096),
            (4096, 3072, 8),
            12288,
            None
        ));
        assert!(acquisition_capacity(
            false,
            (8192, 7168),
            (4096, 3072, 8),
            12288,
            None
        ));
        assert!(acquisition_capacity(
            false,
            (8192, 3072),
            (4096, 3072, 8),
            12288,
            Some(4096)
        ));
        assert!(!acquisition_capacity(
            false,
            (8191, 3072),
            (4096, 3072, 8),
            12288,
            Some(4096)
        ));
    }
}
