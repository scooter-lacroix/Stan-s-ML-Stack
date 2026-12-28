//! Native-only identity and byte admission for the one qualified CPU recipe.
//! Paths are created/resolved by the native controller, never deserialized IPC.
//! The controller owns private attempt lifetime, acquisition, interpreter probe,
//! offline installation, worker execution, and atomic no-replace publication.
use crate::training_dataset::{DatasetManifest, StagedDataset};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    ffi::CString,
    fs::{File, Metadata, OpenOptions},
    io::{Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
        },
    },
    path::{Component, Path, PathBuf},
};

pub const RECIPE: &str = "smollm2-cpu-lora/v1";
pub const BASE: &str = "HuggingFaceTB/SmolLM2-135M@28e66ca6931668447a3bac213f23d990ad3b0e2b";
pub const LOCK_SHA256: &str = "215ccf412273cbf6559e783eb6271b5fd8542b7866a761f231ab25d7a11282fc";
pub const BASE_SHA256: &str = "977609f17a7817db2e8dbbfb85ed83c6b6ad4a17cb29313fc4f50a7444f65962";
pub const LOCK_BYTES: &[u8] = include_bytes!("training/runtime-lock.json");
const MAX_STATE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_RECEIPT_BYTES: u64 = 64 * 1024;
const MAX_PYTHON_BYTES: u64 = 128 * 1024 * 1024;
const JOB_SCHEMA: &str = "rusty-training-job/v1";
const CHECKPOINT_SCHEMA: &str = "rusty-training-checkpoint/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum TrainingIdentityError {
    Canceled,
    InvalidLock,
    UnsafePath,
    Unavailable,
    Changed,
    IdentityMismatch,
    InvalidSettings,
    InvalidReceipt,
}
impl std::fmt::Display for TrainingIdentityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Canceled => "Training preparation canceled.",
            Self::InvalidLock => "The built-in training dependency lock is invalid.",
            Self::UnsafePath => "The managed training input is not an eligible file or directory.",
            Self::Unavailable => "The managed training input or stage is unavailable.",
            Self::Changed => "A training input changed or failed its pinned digest check.",
            Self::IdentityMismatch => "Training inputs do not match the reviewed checkpoint.",
            Self::InvalidSettings => "The requested CPU training recipe is not supported.",
            Self::InvalidReceipt => "The training checkpoint receipt is invalid.",
        })
    }
}
impl std::error::Error for TrainingIdentityError {}
type E = TrainingIdentityError;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelAsset {
    pub name: String,
    pub sha256: String,
    pub size: u64,
    pub url: String,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Wheel {
    pub name: String,
    pub sha256: String,
    pub size: u64,
    pub url: String,
    pub package: String,
    pub version: String,
    pub source: String,
    pub expanded_bytes: u64,
    pub metadata_sha256: String,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Platform {
    pub architecture: String,
    pub implementation: String,
    pub minimum_glibc: String,
    pub os: String,
    pub python: String,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RuntimeLock {
    pub schema: String,
    pub recipe: String,
    pub base: String,
    pub platform: Platform,
    pub roots: std::collections::BTreeMap<String, String>,
    pub model_assets: Vec<ModelAsset>,
    pub wheels: Vec<Wheel>,
}

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
fn hex(value: &str, n: usize) -> bool {
    value.len() == n
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 255
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._+-".contains(&b))
}
pub fn runtime_lock() -> Result<RuntimeLock, E> {
    if digest(LOCK_BYTES) != LOCK_SHA256 {
        return Err(E::InvalidLock);
    }
    let lock: RuntimeLock = serde_json::from_slice(LOCK_BYTES).map_err(|_| E::InvalidLock)?;
    if lock.schema != "rusty-training-runtime-lock/v1"
        || lock.recipe != RECIPE
        || lock.base != BASE
        || lock.platform.os != "linux"
        || lock.platform.architecture != "x86_64"
        || lock.platform.implementation != "CPython"
        || lock.platform.python != "3.12"
        || lock.platform.minimum_glibc != "2.28"
        || lock.wheels.len() != 41
        || lock.model_assets.len() != 8
        || lock.roots.len() != 6
    {
        return Err(E::InvalidLock);
    }
    let mut names = HashSet::new();
    let mut packages = HashSet::new();
    for w in &lock.wheels {
        if !name(&w.name)
            || !w.name.ends_with(".whl")
            || !hex(&w.sha256, 64)
            || !hex(&w.metadata_sha256, 64)
            || w.size == 0
            || w.expanded_bytes == 0
            || !names.insert(&w.name)
            || !packages.insert(&w.package)
        {
            return Err(E::InvalidLock);
        }
    }
    names.clear();
    for m in &lock.model_assets {
        if !name(&m.name) || m.size == 0 || !hex(&m.sha256, 64) || !names.insert(&m.name) {
            return Err(E::InvalidLock);
        }
    }
    Ok(lock)
}
fn cstr(path: &std::ffi::OsStr) -> Result<CString, E> {
    CString::new(path.as_bytes()).map_err(|_| E::UnsafePath)
}
fn fd(
    dir: libc::c_int,
    path: &std::ffi::OsStr,
    flags: libc::c_int,
    mode: libc::mode_t,
) -> Result<File, E> {
    let path = cstr(path)?;
    let raw = unsafe {
        libc::openat(
            dir,
            path.as_ptr(),
            flags | libc::O_CLOEXEC | libc::O_NOFOLLOW,
            mode,
        )
    };
    if raw < 0 {
        return Err(E::Unavailable);
    }
    Ok(unsafe { File::from_raw_fd(raw) })
}
fn open_dir(path: &Path) -> Result<File, E> {
    if !path.is_absolute() || path.as_os_str().as_bytes().len() > 4096 {
        return Err(E::UnsafePath);
    }
    let mut current = fd(
        libc::AT_FDCWD,
        "/".as_ref(),
        libc::O_RDONLY | libc::O_DIRECTORY,
        0,
    )?;
    for part in path.components().skip(1) {
        let Component::Normal(part) = part else {
            return Err(E::UnsafePath);
        };
        current = fd(
            current.as_raw_fd(),
            part,
            libc::O_RDONLY | libc::O_DIRECTORY,
            0,
        )?;
    }
    Ok(current)
}
fn private_dir(dir: &File) -> Result<(), E> {
    let m = dir.metadata().map_err(|_| E::Unavailable)?;
    if !m.is_dir() || m.uid() != unsafe { libc::geteuid() } || m.mode() & 0o077 != 0 {
        return Err(E::UnsafePath);
    }
    Ok(())
}
fn child_dir(dir: &File, name: &str) -> Result<File, E> {
    fd(
        dir.as_raw_fd(),
        name.as_ref(),
        libc::O_DIRECTORY | libc::O_RDONLY,
        0,
    )
}
fn create_child(dir: &File, name: &str) -> Result<File, E> {
    let c = cstr(name.as_ref())?;
    if unsafe { libc::mkdirat(dir.as_raw_fd(), c.as_ptr(), 0o700) } != 0 {
        return Err(E::Unavailable);
    }
    let child = child_dir(dir, name)?;
    private_dir(&child)?;
    Ok(child)
}
fn regular(dir: &File, name: &str) -> Result<File, E> {
    if !self::name(name) {
        return Err(E::UnsafePath);
    }
    let held = fd(dir.as_raw_fd(), name.as_ref(), libc::O_PATH, 0)?;
    let before = held.metadata().map_err(|_| E::Unavailable)?;
    if !before.is_file() || before.nlink() != 1 {
        return Err(E::UnsafePath);
    }
    // Only the already-held ordinary inode is reopened for data I/O.
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(format!("/proc/self/fd/{}", held.as_raw_fd()))
        .map_err(|_| E::Unavailable)?;
    if !same_metadata(&before, &f.metadata().map_err(|_| E::Unavailable)?) {
        return Err(E::Changed);
    }
    Ok(f)
}
fn new_file(dir: &File, name: &str) -> Result<File, E> {
    if !self::name(name) {
        return Err(E::UnsafePath);
    }
    fd(
        dir.as_raw_fd(),
        name.as_ref(),
        libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL,
        0o600,
    )
}
fn same_metadata(a: &Metadata, b: &Metadata) -> bool {
    a.dev() == b.dev()
        && a.ino() == b.ino()
        && a.mode() == b.mode()
        && a.nlink() == b.nlink()
        && a.len() == b.len()
        && a.mtime() == b.mtime()
        && a.mtime_nsec() == b.mtime_nsec()
        && a.ctime() == b.ctime()
        && a.ctime_nsec() == b.ctime_nsec()
}
fn stream(
    mut input: File,
    exact: u64,
    mut output: Option<&mut File>,
    canceled: &mut impl FnMut() -> bool,
) -> Result<String, E> {
    let before = input.metadata().map_err(|_| E::Unavailable)?;
    if !before.is_file() || before.nlink() != 1 || before.len() != exact {
        return Err(E::Changed);
    }
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut seen = 0u64;
    loop {
        if canceled() {
            return Err(E::Canceled);
        }
        let n = input.read(&mut buffer).map_err(|_| E::Unavailable)?;
        if n == 0 {
            break;
        }
        seen = seen.checked_add(n as u64).ok_or(E::Changed)?;
        if seen > exact {
            return Err(E::Changed);
        }
        hasher.update(&buffer[..n]);
        if let Some(dest) = output.as_deref_mut() {
            dest.write_all(&buffer[..n]).map_err(|_| E::Unavailable)?;
        }
    }
    if seen != exact || !same_metadata(&before, &input.metadata().map_err(|_| E::Unavailable)?) {
        return Err(E::Changed);
    }
    if let Some(dest) = output {
        dest.sync_all().map_err(|_| E::Unavailable)?;
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}
fn copy_verified(
    src: &File,
    dst: &File,
    name: &str,
    size: u64,
    sha: &str,
    canceled: &mut impl FnMut() -> bool,
) -> Result<(), E> {
    let input = regular(src, name)?;
    let mut output = new_file(dst, name)?;
    if stream(input, size, Some(&mut output), canceled)? != sha {
        return Err(E::Changed);
    }
    Ok(())
}
fn write_new(dir: &File, name: &str, bytes: &[u8]) -> Result<(), E> {
    let mut f = new_file(dir, name)?;
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .map_err(|_| E::Unavailable)
}
fn python_identity(
    path: &Path,
    canceled: &mut impl FnMut() -> bool,
) -> Result<(PathBuf, String), E> {
    // Native interpreter discovery must already have positively checked CPython
    // 3.12/x86_64/glibc. Resolve its normal symlink once, then open without symlinks.
    let path = path.canonicalize().map_err(|_| E::Unavailable)?;
    let parent = open_dir(path.parent().ok_or(E::UnsafePath)?)?;
    let file = regular(
        &parent,
        path.file_name()
            .and_then(|s| s.to_str())
            .ok_or(E::UnsafePath)?,
    )?;
    let m = file.metadata().map_err(|_| E::Unavailable)?;
    if m.mode() & 0o111 == 0 || m.len() == 0 || m.len() > MAX_PYTHON_BYTES {
        return Err(E::UnsafePath);
    }
    Ok((path, stream(file, m.len(), None, canceled)?))
}

/// Byte-verified snapshots in the controller's previously-created private attempt.
/// A failed preparation is never runnable; the controller cleans that attempt.
/// No pre-existing runtime, cache content or path supplied by the renderer is trusted.
pub struct VerifiedTrainingInputs {
    python: PathBuf,
    python_sha256: String,
}
impl VerifiedTrainingInputs {
    pub fn python(&self) -> &Path {
        &self.python
    }
    pub fn python_sha256(&self) -> &str {
        &self.python_sha256
    }
    pub fn recheck_python(&self, mut canceled: impl FnMut() -> bool) -> Result<(), E> {
        let (path, sha) = python_identity(&self.python, &mut canceled)?;
        if path != self.python || sha != self.python_sha256 {
            return Err(E::Changed);
        }
        Ok(())
    }
}
pub fn stage_inputs(
    cache_root: &Path,
    destination: &Path,
    python: &Path,
    mut canceled: impl FnMut() -> bool,
) -> Result<VerifiedTrainingInputs, E> {
    let lock = runtime_lock()?;
    let (python, python_sha256) = python_identity(python, &mut canceled)?;
    let cache = open_dir(cache_root)?;
    let dest = open_dir(destination)?;
    private_dir(&dest)?;
    let source_wheels = child_dir(&cache, "wheels")?;
    let source_model = child_dir(&cache, "model")?;
    let wheels = create_child(&dest, "wheels")?;
    let model = create_child(&dest, "model")?;
    for w in lock.wheels {
        copy_verified(
            &source_wheels,
            &wheels,
            &w.name,
            w.size,
            &w.sha256,
            &mut canceled,
        )?;
    }
    for m in lock.model_assets {
        copy_verified(
            &source_model,
            &model,
            &m.name,
            m.size,
            &m.sha256,
            &mut canceled,
        )?;
    }
    if canceled() {
        return Err(E::Canceled);
    }
    write_new(&dest, "runtime-lock.json", LOCK_BYTES)?;
    Ok(VerifiedTrainingInputs {
        python,
        python_sha256,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DatasetIdentity {
    schema: String,
    bytes: u64,
    records: u32,
    longest_line_bytes: u32,
    sha256: String,
}
impl From<&DatasetManifest> for DatasetIdentity {
    fn from(m: &DatasetManifest) -> Self {
        Self {
            schema: m.schema().into(),
            bytes: m.bytes(),
            records: m.records(),
            longest_line_bytes: m.longest_line_bytes(),
            sha256: m.sha256().into(),
        }
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Settings {
    steps: u32,
    max_tokens: u32,
    seed: u32,
    rank: u32,
    alpha: u32,
    lr: f64,
    device: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TrainingIdentity {
    recipe: String,
    runtime_lock_sha256: String,
    python_sha256: String,
    base: String,
    dataset: DatasetIdentity,
    settings: Settings,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResumeIdentity {
    step: u32,
    state_sha256: String,
    producer_attempt_id: String,
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingJobRequest {
    schema: &'static str,
    job_id: String,
    attempt_id: String,
    identity: TrainingIdentity,
    resume: Option<ResumeIdentity>,
}
// Python's typed worker hashes sort_keys=True, compact separators, trailing LF.
// Recursively sort keys explicitly even when serde_json's preserve_order feature
// is enabled elsewhere in the desktop dependency graph.
fn canonical_json(value: &serde_json::Value, output: &mut Vec<u8>) -> Result<(), E> {
    match value {
        serde_json::Value::Object(map) => {
            output.push(b'{');
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort_unstable();
            for (index, key) in keys.into_iter().enumerate() {
                if index != 0 {
                    output.push(b',');
                }
                serde_json::to_writer(&mut *output, key).map_err(|_| E::InvalidSettings)?;
                output.push(b':');
                canonical_json(&map[key], output)?;
            }
            output.push(b'}');
        }
        serde_json::Value::Array(items) => {
            output.push(b'[');
            for (index, item) in items.iter().enumerate() {
                if index != 0 {
                    output.push(b',');
                }
                canonical_json(item, output)?;
            }
            output.push(b']');
        }
        scalar => serde_json::to_writer(&mut *output, scalar).map_err(|_| E::InvalidSettings)?,
    }
    Ok(())
}
impl TrainingIdentity {
    pub fn sha256(&self) -> Result<String, E> {
        let value = serde_json::to_value(self).map_err(|_| E::InvalidSettings)?;
        let mut bytes = Vec::new();
        canonical_json(&value, &mut bytes)?;
        bytes.push(b'\n');
        Ok(digest(&bytes))
    }
}

impl TrainingJobRequest {
    pub fn new(
        verified: &VerifiedTrainingInputs,
        dataset: &StagedDataset,
        steps: u32,
        job_id: &str,
        attempt_id: &str,
        resume: Option<&VerifiedCheckpoint>,
    ) -> Result<Self, E> {
        if !(1..=64).contains(&steps)
            || steps > dataset.manifest().records()
            || !hex(job_id, 32)
            || !hex(attempt_id, 32)
            || job_id == attempt_id
        {
            return Err(E::InvalidSettings);
        }
        let identity = TrainingIdentity {
            recipe: RECIPE.into(),
            runtime_lock_sha256: LOCK_SHA256.into(),
            python_sha256: verified.python_sha256.clone(),
            base: BASE.into(),
            dataset: dataset.manifest().into(),
            settings: Settings {
                steps,
                max_tokens: 128,
                seed: 9012,
                rank: 8,
                alpha: 16,
                lr: 0.0001,
                device: "cpu".into(),
            },
        };
        let resume = if let Some(checkpoint) = resume {
            let p = &checkpoint.receipt;
            if p.job_id != job_id
                || p.identity != identity
                || p.step == 0
                || p.step >= steps
                || p.producer_attempt_id == attempt_id
            {
                return Err(E::IdentityMismatch);
            }
            Some(ResumeIdentity {
                step: p.step,
                state_sha256: p.state_sha256.clone(),
                producer_attempt_id: p.producer_attempt_id.clone(),
            })
        } else {
            None
        };
        Ok(Self {
            schema: JOB_SCHEMA,
            job_id: job_id.into(),
            attempt_id: attempt_id.into(),
            identity,
            resume,
        })
    }
    pub fn job_id(&self) -> &str {
        &self.job_id
    }
    pub fn attempt_id(&self) -> &str {
        &self.attempt_id
    }
    pub fn identity(&self) -> &TrainingIdentity {
        &self.identity
    }
    pub fn steps(&self) -> u32 {
        self.identity.settings.steps
    }
    pub fn resumed_step(&self) -> u32 {
        self.resume.as_ref().map_or(0, |r| r.step)
    }
    pub fn write(&self, destination: &Path) -> Result<(), E> {
        let dir = open_dir(destination)?;
        private_dir(&dir)?;
        let encoded = serde_json::to_vec(self).map_err(|_| E::InvalidSettings)?;
        write_new(&dir, "request.json", &encoded)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CheckpointReceipt {
    schema: String,
    job_id: String,
    producer_attempt_id: String,
    identity: TrainingIdentity,
    step: u32,
    next_row: u32,
    base_sha256: String,
    state_sha256: String,
    state_bytes: u64,
}
impl CheckpointReceipt {
    pub fn state_sha256(&self) -> &str {
        &self.state_sha256
    }
    pub fn producer_attempt_id(&self) -> &str {
        &self.producer_attempt_id
    }
    pub fn step(&self) -> u32 {
        self.step
    }
}
/// A checkpoint is native-owned metadata and verified bytes, not a pathname
/// remembered from a prior picker. Resumption still requires a freshly sealed dataset.
pub struct VerifiedCheckpoint {
    receipt: CheckpointReceipt,
    receipt_bytes: Vec<u8>,
    directory: File,
}
impl VerifiedCheckpoint {
    pub fn directory_identity(&self) -> Result<(u64, u64), E> {
        let m = self.directory.metadata().map_err(|_| E::Unavailable)?;
        Ok((m.dev(), m.ino()))
    }
    pub fn receipt(&self) -> &CheckpointReceipt {
        &self.receipt
    }
    pub fn receipt_sha256(&self) -> String {
        digest(&self.receipt_bytes)
    }
    pub fn step(&self) -> u32 {
        self.receipt.step
    }
    pub fn state_sha256(&self) -> &str {
        &self.receipt.state_sha256
    }
    /// Copy and rehash old state into a fresh attempt, never overwrite existing output.
    pub fn stage_resume(
        &self,
        destination: &Path,
        request: &TrainingJobRequest,
        mut canceled: impl FnMut() -> bool,
    ) -> Result<(), E> {
        let expected = request.resume.as_ref().ok_or(E::IdentityMismatch)?;
        if request.job_id != self.receipt.job_id
            || request.identity != self.receipt.identity
            || expected.step != self.receipt.step
            || expected.state_sha256 != self.receipt.state_sha256
            || expected.producer_attempt_id != self.receipt.producer_attempt_id
            || request.attempt_id == self.receipt.producer_attempt_id
        {
            return Err(E::IdentityMismatch);
        }
        let dir = open_dir(destination)?;
        private_dir(&dir)?;
        let resume = create_child(&dir, "resume")?;
        copy_verified(
            &self.directory,
            &resume,
            "state.safetensors",
            self.receipt.state_bytes,
            &self.receipt.state_sha256,
            &mut canceled,
        )?;
        if canceled() {
            return Err(E::Canceled);
        }
        write_new(&resume, "receipt.json", &self.receipt_bytes)
    }
}
fn read_bounded(dir: &File, name: &str, cap: u64) -> Result<Vec<u8>, E> {
    let f = regular(dir, name)?;
    let before = f.metadata().map_err(|_| E::Unavailable)?;
    if before.len() == 0 || before.len() > cap {
        return Err(E::InvalidReceipt);
    }
    let mut buf = Vec::with_capacity(before.len() as usize);
    let mut limited = f.take(cap + 1);
    limited.read_to_end(&mut buf).map_err(|_| E::Unavailable)?;
    if buf.len() as u64 != before.len()
        || !same_metadata(
            &before,
            &limited.get_ref().metadata().map_err(|_| E::Unavailable)?,
        )
    {
        return Err(E::Changed);
    }
    Ok(buf)
}
/// Verify checkpoint bytes + receipt against the exact active or persisted job
/// identity. Caller must use the admitted job identity, not a newly parsed receipt.
pub fn verify_checkpoint(
    directory: &Path,
    request: &TrainingJobRequest,
    expected_step: u32,
    expected_receipt_sha256: &str,
    mut canceled: impl FnMut() -> bool,
) -> Result<VerifiedCheckpoint, E> {
    if !hex(expected_receipt_sha256, 64) || expected_step == 0 || expected_step > request.steps() {
        return Err(E::InvalidReceipt);
    }
    let dir = open_dir(directory)?;
    private_dir(&dir)?;
    let bytes = read_bounded(&dir, "receipt.json", MAX_RECEIPT_BYTES)?;
    if digest(&bytes) != expected_receipt_sha256 {
        return Err(E::Changed);
    }
    if expected_step < request.steps() {
        exact_roster(&dir, &["receipt.json", "state.safetensors"])?;
    }
    let r: CheckpointReceipt = serde_json::from_slice(&bytes).map_err(|_| E::InvalidReceipt)?;
    if r.schema != CHECKPOINT_SCHEMA
        || r.job_id != request.job_id
        || r.producer_attempt_id != request.attempt_id
        || r.identity != request.identity
        || r.step != expected_step
        || r.next_row != r.step
        || r.base_sha256 != BASE_SHA256
        || !hex(&r.state_sha256, 64)
        || r.state_bytes == 0
        || r.state_bytes > MAX_STATE_BYTES
    {
        return Err(E::IdentityMismatch);
    }
    if stream(
        regular(&dir, "state.safetensors")?,
        r.state_bytes,
        None,
        &mut canceled,
    )? != r.state_sha256
    {
        return Err(E::Changed);
    }
    Ok(VerifiedCheckpoint {
        receipt: r,
        receipt_bytes: bytes,
        directory: dir,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResultFile {
    name: String,
    bytes: u64,
    sha256: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResultReceipt {
    schema: String,
    job_id: String,
    producer_attempt_id: String,
    identity: TrainingIdentity,
    step: u32,
    base_sha256: String,
    state_sha256: String,
    adapter_sha256: String,
    files: Vec<ResultFile>,
}
impl ResultReceipt {
    pub fn adapter_sha256(&self) -> &str {
        &self.adapter_sha256
    }
    pub fn state_sha256(&self) -> &str {
        &self.state_sha256
    }
}
fn exact_roster(dir: &File, names: &[&str]) -> Result<(), E> {
    // Descriptor-rooted enumeration, not a pathname reopened after validation.
    let iter = std::fs::read_dir(format!("/proc/self/fd/{}", dir.as_raw_fd()))
        .map_err(|_| E::Unavailable)?;
    let mut seen = HashSet::new();
    for entry in iter {
        let entry = entry.map_err(|_| E::Unavailable)?;
        let name = entry.file_name().into_string().map_err(|_| E::UnsafePath)?;
        if !names.contains(&name.as_str()) || !seen.insert(name) {
            return Err(E::InvalidReceipt);
        }
    }
    if seen.len() != names.len() {
        return Err(E::InvalidReceipt);
    }
    Ok(())
}
/// Accept only the exact checkpoint/adapter files from this worker attempt.
/// The adapter semantic digest is the worker's tensor digest, not a file hash;
/// the two actual file hashes are independently verified before publication.
pub fn verify_result(
    directory: &Path,
    request: &TrainingJobRequest,
    expected_receipt_sha256: &str,
    expected_result_sha256: &str,
    expected_adapter_sha256: &str,
    canceled: impl FnMut() -> bool,
) -> Result<ResultReceipt, E> {
    verify_result_bound(
        directory,
        request,
        expected_receipt_sha256,
        expected_result_sha256,
        expected_adapter_sha256,
        canceled,
    )
    .map(|(receipt, _)| receipt)
}
/// Identity of the descriptor-rooted result verified above, for the native
/// publisher to compare to its already-pinned candidate before rename.
pub fn verify_result_bound(
    directory: &Path,
    request: &TrainingJobRequest,
    expected_receipt_sha256: &str,
    expected_result_sha256: &str,
    expected_adapter_sha256: &str,
    mut canceled: impl FnMut() -> bool,
) -> Result<(ResultReceipt, (u64, u64)), E> {
    if !hex(expected_result_sha256, 64) || !hex(expected_adapter_sha256, 64) {
        return Err(E::InvalidReceipt);
    }
    let checkpoint = verify_checkpoint(
        directory,
        request,
        request.steps(),
        expected_receipt_sha256,
        &mut canceled,
    )?;
    let dir = &checkpoint.directory;
    exact_roster(
        dir,
        &[
            "receipt.json",
            "state.safetensors",
            "result.json",
            "adapter",
        ],
    )?;
    let bytes = read_bounded(dir, "result.json", MAX_RECEIPT_BYTES)?;
    if digest(&bytes) != expected_result_sha256 {
        return Err(E::Changed);
    }
    let r: ResultReceipt = serde_json::from_slice(&bytes).map_err(|_| E::InvalidReceipt)?;
    if r.schema != "rusty-training-result/v1"
        || r.job_id != request.job_id
        || r.producer_attempt_id != request.attempt_id
        || r.identity != request.identity
        || r.step != request.steps()
        || r.base_sha256 != BASE_SHA256
        || r.state_sha256 != checkpoint.receipt.state_sha256
        || r.adapter_sha256 != expected_adapter_sha256
        || r.files.len() != 2
    {
        return Err(E::IdentityMismatch);
    }
    let adapter = child_dir(dir, "adapter")?;
    private_dir(&adapter)?;
    exact_roster(
        &adapter,
        &["adapter_config.json", "adapter_model.safetensors"],
    )?;
    for (name, max) in [
        ("adapter_config.json", MAX_RECEIPT_BYTES),
        ("adapter_model.safetensors", MAX_STATE_BYTES),
    ] {
        let full = format!("adapter/{name}");
        let mut matching = r.files.iter().filter(|f| f.name == full);
        let f = matching.next().ok_or(E::InvalidReceipt)?;
        if matching.next().is_some() || f.bytes == 0 || f.bytes > max || !hex(&f.sha256, 64) {
            return Err(E::InvalidReceipt);
        }
        if stream(regular(&adapter, name)?, f.bytes, None, &mut canceled)? != f.sha256 {
            return Err(E::Changed);
        }
    }
    Ok((r, checkpoint.directory_identity()?))
}
pub mod setup;
#[cfg(test)]
mod tests;
