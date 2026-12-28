//! Exact approved package-body custody and atomic pre-mutation admission.
//! Native-only. The held file and admission cannot authorize escalation or
//! perform APT/dpkg. A future installed broker must retain its actual package
//! manager locks and opaque transaction until the native operation/readback.
use super::*;
use std::{
    ffi::CString,
    io::{Seek, SeekFrom},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::fs::OpenOptionsExt,
    },
    path::{Path, PathBuf},
    sync::atomic::AtomicU8,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
    uid: u32,
    gid: u32,
    mode: u32,
    links: u64,
    bytes: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}
fn file_identity(m: &fs::Metadata) -> FileIdentity {
    FileIdentity {
        dev: m.dev(),
        ino: m.ino(),
        uid: m.uid(),
        gid: m.gid(),
        mode: m.mode(),
        links: m.nlink(),
        bytes: m.len(),
        mtime: (m.mtime(), m.mtime_nsec()),
        ctime: (m.ctime(), m.ctime_nsec()),
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct DirIdentity {
    dev: u64,
    ino: u64,
    uid: u32,
    gid: u32,
    mode: u32,
}
fn dir_identity(m: &fs::Metadata) -> DirIdentity {
    DirIdentity {
        dev: m.dev(),
        ino: m.ino(),
        uid: m.uid(),
        gid: m.gid(),
        mode: m.mode(),
    }
}
fn trusted_dir(
    dir: &Path,
    owner: u32,
    all_parents: bool,
) -> std::result::Result<DirIdentity, ConstraintError> {
    let bad = ConstraintError::Unverified;
    if fs::canonicalize(dir).map_err(|_| bad)? != dir {
        return Err(bad);
    }
    let m = fs::symlink_metadata(dir).map_err(|_| bad)?;
    if !m.is_dir() || m.uid() != owner || m.mode() & 0o022 != 0 {
        return Err(bad);
    }
    if all_parents {
        for parent in dir.ancestors().skip(1) {
            let m = fs::symlink_metadata(parent).map_err(|_| bad)?;
            if !m.is_dir() || m.uid() != owner || m.mode() & 0o022 != 0 {
                return Err(bad);
            }
        }
    }
    Ok(dir_identity(&m))
}
fn pinned_leaf(dir: &fs::File, leaf: &CString) -> std::result::Result<fs::File, ConstraintError> {
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            leaf.as_ptr(),
            libc::O_PATH | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(ConstraintError::Unverified);
    }
    Ok(unsafe { fs::File::from_raw_fd(fd) })
}

/// Read-only custody of the exact reviewed inode in an owned archive
/// directory, not proof of privilege and not an exportable bearer token.
/// The opaque file stays held until the native consuming operation finishes.
#[derive(Debug)]
pub struct HeldBody {
    root: PathBuf,
    leaf: CString,
    dir: fs::File,
    dir_identity: DirIdentity,
    file: fs::File,
    identity: FileIdentity,
    witness: BodyWitness,
    plan_sha: String,
    owner: u32,
    trusted_parents: bool,
}
impl HeldBody {
    pub fn witness(&self) -> &BodyWitness {
        &self.witness
    }
    fn identity_current(&self) -> std::result::Result<(), ConstraintError> {
        let bad = ConstraintError::ChangedOrMalformed;
        if trusted_dir(&self.root, self.owner, self.trusted_parents).map_err(|_| bad)?
            != self.dir_identity
            || dir_identity(&self.dir.metadata().map_err(|_| bad)?) != self.dir_identity
        {
            return Err(bad);
        }
        let pinned = pinned_leaf(&self.dir, &self.leaf).map_err(|_| bad)?;
        let now = pinned.metadata().map_err(|_| bad)?;
        if !now.is_file()
            || file_identity(&now) != self.identity
            || file_identity(&self.file.metadata().map_err(|_| bad)?) != self.identity
        {
            return Err(bad);
        }
        Ok(())
    }
    /// Re-read the exact held file contents, even if filesystem timestamps
    /// coalesce same-size concurrent writes. Recheck pathname and inode before
    /// and after; root-held locks and ownership remain separate requirements.
    pub fn revalidate(&mut self, cancel: &AtomicBool) -> std::result::Result<(), ConstraintError> {
        if cancel.load(Ordering::Acquire) {
            return Err(ConstraintError::Canceled);
        }
        self.identity_current()?;
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|_| ConstraintError::Unverified)?;
        let actual = hash_exact(&mut self.file, self.witness.body_bytes, cancel)?;
        if actual != self.witness.sha256 {
            return Err(ConstraintError::BodyMismatch);
        }
        self.identity_current()?;
        if cancel.load(Ordering::Acquire) {
            return Err(ConstraintError::Canceled);
        }
        Ok(())
    }
}
impl ExpectedInstallPlan {
    /// Product helper only: exact fixed system archive directory and matching
    /// native APT basename. A renderer path is never accepted.
    pub fn hold_native_archive_body(
        &self,
        name: &str,
        native_path: &Path,
        cancel: &AtomicBool,
    ) -> std::result::Result<HeldBody, ConstraintError> {
        if unsafe { libc::getuid() } != 0 || unsafe { libc::geteuid() } != 0 {
            return Err(ConstraintError::Unverified);
        }
        self.hold_body_at(
            name,
            Path::new("/var/cache/apt/archives"),
            native_path,
            0,
            true,
            cancel,
        )
    }
    /// Exact fresh stage returned by the native broker, never by renderer
    /// request. All ancestor ownership and bytes are reverified by custody.
    pub fn hold_broker_stage_body(
        &self,
        name: &str,
        stage: &Path,
        cancel: &AtomicBool,
    ) -> std::result::Result<HeldBody, ConstraintError> {
        let stock = Path::new("/var/cache/apt/archives");
        let suffix = stage
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("rusty-stack-rocm-stage-"))
            .ok_or(ConstraintError::NotApprovedAddition)?;
        if unsafe { libc::getuid() != 0 || libc::geteuid() != 0 }
            || stage.parent() != Some(stock)
            || suffix.len() != 6
            || !suffix.bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return Err(ConstraintError::Unverified);
        }
        let seal = self
            .0
            .packages
            .iter()
            .find(|s| s.name == name && s.disposition == Disposition::Install)
            .ok_or(ConstraintError::NotApprovedAddition)?;
        let path = stage.join(format!("{}_{}_amd64.deb", seal.name, seal.version));
        self.hold_body_at(name, stage, &path, 0, true, cancel)
    }

    fn hold_body_at(
        &self,
        name: &str,
        root: &Path,
        native_path: &Path,
        owner: u32,
        all_parents: bool,
        cancel: &AtomicBool,
    ) -> std::result::Result<HeldBody, ConstraintError> {
        if cancel.load(Ordering::Acquire) {
            return Err(ConstraintError::Canceled);
        }
        let seal = self
            .0
            .packages
            .iter()
            .find(|s| s.name == name && s.disposition == Disposition::Install)
            .ok_or(ConstraintError::NotApprovedAddition)?;
        let basename = format!("{}_{}_amd64.deb", seal.name, seal.version);
        // Native APT final filename uses literal tilde for this pinned
        // version, unlike its HTTPS URI's %7e escape. No decode or path input
        // may produce a new leaf.
        if native_path != root.join(&basename) || seal.architecture != "amd64" {
            return Err(ConstraintError::NotApprovedAddition);
        }
        let identity_dir = trusted_dir(root, owner, all_parents)?;
        let dir = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(root)
            .map_err(|_| ConstraintError::Unverified)?;
        if dir_identity(&dir.metadata().map_err(|_| ConstraintError::Unverified)?) != identity_dir {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        let leaf =
            CString::new(basename.as_bytes()).map_err(|_| ConstraintError::NotApprovedAddition)?;
        let pinned = pinned_leaf(&dir, &leaf)?;
        let m = pinned.metadata().map_err(|_| ConstraintError::Unverified)?;
        if !m.is_file()
            || m.uid() != owner
            || m.mode() & 0o6022 != 0
            || m.nlink() != 1
            || m.len() != seal.body_bytes
        {
            return Err(ConstraintError::BodyMismatch);
        }
        let identity = file_identity(&m);
        let procfd = format!("/proc/self/fd/{}", pinned.as_raw_fd());
        let mut file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(procfd)
            .map_err(|_| ConstraintError::Unverified)?;
        if file_identity(&file.metadata().map_err(|_| ConstraintError::Unverified)?) != identity {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        let witness = self.verify_package_body(name, &mut file, cancel)?;
        let body = HeldBody {
            root: root.to_owned(),
            leaf,
            dir,
            dir_identity: identity_dir,
            file,
            identity,
            witness,
            plan_sha: self.sha256()?,
            owner,
            trusted_parents: all_parents,
        };
        body.identity_current()?;
        if cancel.load(Ordering::Acquire) {
            return Err(ConstraintError::Canceled);
        }
        Ok(body)
    }
    pub fn assemble_held_bodies(
        &self,
        bodies: Vec<HeldBody>,
    ) -> std::result::Result<HeldBodySet, ConstraintError> {
        let expected: BTreeMap<_, _> = self
            .0
            .packages
            .iter()
            .filter(|s| s.disposition == Disposition::Install)
            .map(|s| (s.name.as_str(), s))
            .collect();
        if expected.is_empty() || bodies.len() != expected.len() {
            return Err(ConstraintError::IncompleteClosure);
        }
        let plan_sha = self.sha256()?;
        let mut seen = BTreeSet::new();
        for b in &bodies {
            let w = &b.witness;
            let seal = expected
                .get(w.name.as_str())
                .ok_or(ConstraintError::NotApprovedAddition)?;
            if b.plan_sha != plan_sha
                || !seen.insert(w.name.as_str())
                || w.body_bytes != seal.body_bytes
                || w.sha256 != seal.body_sha256
            {
                return Err(ConstraintError::BodyMismatch);
            }
            b.identity_current()?;
        }
        Ok(HeldBodySet { bodies, plan_sha })
    }
}
#[derive(Debug)]
pub struct HeldBodySet {
    bodies: Vec<HeldBody>,
    plan_sha: String,
}
impl HeldBodySet {
    pub fn len(&self) -> usize {
        self.bodies.len()
    }
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }
    pub(crate) fn staged_bytes_and_plan_sha(
        &self,
    ) -> std::result::Result<(u64, &str), ConstraintError> {
        let bytes = self
            .bodies
            .iter()
            .try_fold(0u64, |sum, body| sum.checked_add(body.witness.body_bytes))
            .ok_or(ConstraintError::InsufficientCapacity)?;
        Ok((bytes, &self.plan_sha))
    }
    pub fn revalidate(&mut self, cancel: &AtomicBool) -> std::result::Result<(), ConstraintError> {
        for body in &mut self.bodies {
            body.revalidate(cancel)?;
        }
        Ok(())
    }
    /// Atomically admit only the verified native body set after a fresh
    /// trusted locked database/plan comparison. No callback, native execution,
    /// or release of body FDs occurs after admission here; a future installed
    /// helper may consume this object while keeping real APT locks held.
    pub fn admit(
        mut self,
        plan: &ExpectedInstallPlan,
        gate: &CommitGate,
        recheck: impl FnOnce(&ExpectedInstallPlan) -> bool,
    ) -> std::result::Result<AdmittedBodySet, ConstraintError> {
        if self.plan_sha != plan.sha256()? {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        if gate.state.load(Ordering::Acquire) != PENDING {
            return Err(ConstraintError::Canceled);
        }
        self.revalidate(gate.cancel_flag())?;
        if !recheck(plan) {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        // A final full read AFTER the trusted snapshot callback catches a
        // body changed during the snapshot or with coalesced timestamps.
        self.revalidate(gate.cancel_flag())?;
        for body in &self.bodies {
            body.identity_current()?;
        }
        if !gate.try_admit() {
            return Err(ConstraintError::Canceled);
        }
        Ok(AdmittedBodySet { held: self })
    }
}
/// Receipt of a race-safe local transition, not OS authorization or install
/// success. It retains all body FDs; no actual package-code execution exists
/// in this slice.
#[derive(Debug)]
pub struct AdmittedBodySet {
    held: HeldBodySet,
}
impl AdmittedBodySet {
    pub fn len(&self) -> usize {
        self.held.len()
    }
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }
}
const PENDING: u8 = 0;
const CANCELED: u8 = 1;
const ADMITTED: u8 = 2;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopDisposition {
    StoppedBeforeAdmission,
    AlreadyAdmitted,
}
#[derive(Debug)]
pub struct CommitGate {
    state: AtomicU8,
    cancel: AtomicBool,
}
impl Default for CommitGate {
    fn default() -> Self {
        Self::new()
    }
}
impl CommitGate {
    pub fn new() -> Self {
        Self {
            state: AtomicU8::new(PENDING),
            cancel: AtomicBool::new(false),
        }
    }
    fn cancel_flag(&self) -> &AtomicBool {
        &self.cancel
    }
    pub fn stop_requested(&self) -> bool {
        self.state.load(Ordering::Acquire) == CANCELED
    }
    pub fn request_stop(&self) -> StopDisposition {
        match self
            .state
            .compare_exchange(PENDING, CANCELED, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) | Err(CANCELED) => {
                self.cancel.store(true, Ordering::Release);
                StopDisposition::StoppedBeforeAdmission
            }
            Err(ADMITTED) => StopDisposition::AlreadyAdmitted,
            Err(_) => StopDisposition::AlreadyAdmitted,
        }
    }
    #[cfg(test)]
    pub(super) fn admit_for_protocol_test(&self) -> bool {
        self.try_admit()
    }
    fn try_admit(&self) -> bool {
        self.state
            .compare_exchange(PENDING, ADMITTED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(in crate::rocm_dependency_plan) use tests::actual_body_custody_fixture;
