//! One managed, fixed CPU training attempt. Native-only paths; no generic
//! command, renderer-selected executable, dataset pathname or output name.
mod cleanup;
mod process;

use crate::{
    training_dataset::StagedDataset,
    training_identity::{self as identity, TrainingIdentityError, TrainingJobRequest, BASE_SHA256},
};
use serde::{Deserialize, Serialize};
use std::{
    ffi::{CString, OsStr},
    fs::{self, File},
    io::Write,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{ffi::OsStrExt, fs::MetadataExt},
    },
    path::{Component, Path, PathBuf},
    process::Command,
    sync::{
        atomic::{AtomicU8, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

const PYTHON: &str = "/usr/bin/python3.12";
const UNSHARE: &str = "/usr/bin/unshare";
const WORKER: &[u8] = include_bytes!("training/worker.py");
const ISOLATE: &[u8] = include_bytes!("training/isolate.py");
const MAX_DATASET: u64 = 4 * 1024 * 1024;
const MAX_ROWS: u32 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum TrainingAvailability {
    Unsupported,
    PythonUnavailable,
    CacheUnavailable,
    ReadyForReview,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum TrainingRunError {
    Unavailable,
    InvalidReview,
    UnsafeDestination,
    RuntimeFailed,
    WorkerRefused,
    TimedOut,
    CleanupUncertain,
    PublicationUncertain,
    Canceled,
}
type E = TrainingRunError;
impl std::fmt::Display for E {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            E::Unavailable => "The pinned native training runtime or cache is unavailable.",
            E::InvalidReview => "The training recipe, dataset or checkpoint no longer matches the review.",
            E::UnsafeDestination => "A managed training directory is not an eligible private directory.",
            E::RuntimeFailed => "The isolated offline Python runtime could not be prepared.",
            E::WorkerRefused => "The fixed training worker refused or could not verify this attempt.",
            E::TimedOut => "The managed training operation exceeded its time budget.",
            E::CleanupUncertain => "Training process cleanup could not be confirmed. Close and restart before retrying.",
            E::PublicationUncertain => "The output publication could not be confirmed. Check the retained record before retrying.",
            E::Canceled => "Training was stopped.",
        })
    }
}
impl std::error::Error for E {}
impl From<TrainingIdentityError> for E {
    fn from(value: TrainingIdentityError) -> Self {
        match value {
            TrainingIdentityError::Canceled => E::Canceled,
            TrainingIdentityError::UnsafePath => E::UnsafeDestination,
            TrainingIdentityError::Unavailable => E::Unavailable,
            _ => E::InvalidReview,
        }
    }
}

#[derive(Default)]
pub struct TrainingControl(AtomicU8);
impl TrainingControl {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn request_pause(&self) -> bool {
        self.0
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
    pub fn request_stop(&self) -> bool {
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                (state < 2).then_some(2)
            })
            .is_ok()
    }
    /// From this point publication owns the result; Stop can no longer win.
    fn admit_publication(&self) -> Result<(), E> {
        self.0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                (state < 2).then_some(3)
            })
            .map(|_| ())
            .map_err(|_| E::Canceled)
    }
    pub fn is_stopped(&self) -> bool {
        self.0.load(Ordering::Acquire) == 2
    }
    fn pause_requested(&self) -> bool {
        self.0.load(Ordering::Acquire) == 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum TrainingStage {
    Preparing,
    InstallingRuntime,
    Loading,
    Training,
    Publishing,
}
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingProgress {
    pub stage: TrainingStage,
    pub step: u32,
    pub total: u32,
    pub loss: Option<f64>,
    pub tokens: Option<u32>,
}
#[derive(Debug, Clone, Serialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum TrainingOutcome {
    Completed {
        job_id: String,
        producer_attempt_id: String,
        result_receipt_sha256: String,
        adapter_sha256: String,
        state_sha256: String,
        cleanup_uncertain: bool,
    },
    Paused {
        job_id: String,
        producer_attempt_id: String,
        step: u32,
        checkpoint_receipt_sha256: String,
        state_sha256: String,
        cleanup_uncertain: bool,
    },
    Stopped {
        job_id: String,
    },
}
/// Persist the previous producer, receipt hash and completed position, never
/// a selected dataset pathname. The native controller reselects and seals it.
#[derive(Debug, Clone)]
pub struct ResumeSource {
    pub step: u32,
    pub receipt_sha256: String,
    pub producer_attempt_id: String,
}
/// Constructed only by the trusted native controller.
pub struct TrainingRunSpec {
    pub cache_root: PathBuf,
    pub jobs_root: PathBuf,
    pub python: PathBuf,
    pub steps: u32,
    pub job_id: String,
    pub attempt_id: String,
    pub resume: Option<ResumeSource>,
}

fn hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn cstr(s: &OsStr) -> Result<CString, E> {
    CString::new(s.as_bytes()).map_err(|_| E::UnsafeDestination)
}
fn open_dirfd(fd: i32, name: &OsStr) -> Result<File, E> {
    let name = cstr(name)?;
    // SAFETY: C path live, returns uniquely owned descriptor.
    let raw = unsafe {
        libc::openat(
            fd,
            name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
        )
    };
    if raw < 0 {
        return Err(E::UnsafeDestination);
    }
    Ok(unsafe { File::from_raw_fd(raw) })
}
fn lexical(path: &Path) -> bool {
    let bytes = path.as_os_str().as_bytes();
    path.is_absolute()
        && bytes.len() > 1
        && bytes[1..]
            .split(|b| *b == b'/')
            .all(|p| !p.is_empty() && p != b"." && p != b"..")
}
fn walk_dir(path: &Path) -> Result<File, E> {
    if !lexical(path) {
        return Err(E::UnsafeDestination);
    }
    let mut dir = open_dirfd(libc::AT_FDCWD, OsStr::new("/"))?;
    for p in path.components().skip(1) {
        let Component::Normal(name) = p else {
            return Err(E::UnsafeDestination);
        };
        dir = open_dirfd(dir.as_raw_fd(), name)?;
    }
    Ok(dir)
}
struct Directory {
    file: File,
    path: PathBuf,
    dev: u64,
    ino: u64,
}
impl Directory {
    fn from_file(file: File, path: PathBuf) -> Result<Self, E> {
        let meta = file.metadata().map_err(|_| E::UnsafeDestination)?;
        if !meta.is_dir() || meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
            return Err(E::UnsafeDestination);
        }
        Ok(Self {
            file,
            path,
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }
    fn open(path: &Path) -> Result<Self, E> {
        Self::from_file(walk_dir(path)?, path.to_owned())
    }
    fn named(&self) -> Result<(), E> {
        let current = Self::open(&self.path)?;
        if (current.dev, current.ino) != (self.dev, self.ino) {
            return Err(E::UnsafeDestination);
        }
        Ok(())
    }
    fn open_child(&self, name: &str) -> Result<Self, E> {
        self.named()?;
        Self::from_file(
            open_dirfd(self.file.as_raw_fd(), OsStr::new(name))?,
            self.path.join(name),
        )
    }
    fn mkdir(&self, name: &str) -> Result<Self, E> {
        self.named()?;
        let cname = cstr(OsStr::new(name))?;
        if unsafe { libc::mkdirat(self.file.as_raw_fd(), cname.as_ptr(), 0o700) } != 0 {
            return Err(E::UnsafeDestination);
        }
        let new = self.open_child(name)?;
        self.file.sync_all().map_err(|_| E::UnsafeDestination)?;
        Ok(new)
    }
    fn write_new(&self, name: &str, bytes: &[u8]) -> Result<(), E> {
        self.named()?;
        let cname = cstr(OsStr::new(name))?;
        let raw = unsafe {
            libc::openat(
                self.file.as_raw_fd(),
                cname.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600,
            )
        };
        if raw < 0 {
            return Err(E::UnsafeDestination);
        }
        let mut file = unsafe { File::from_raw_fd(raw) };
        file.write_all(bytes)
            .and_then(|_| file.sync_all())
            .map_err(|_| E::Unavailable)?;
        self.file.sync_all().map_err(|_| E::Unavailable)
    }
    fn absent(&self, name: &str) -> Result<bool, E> {
        self.named()?;
        match fs::symlink_metadata(self.path.join(name)) {
            Ok(_) => Ok(false),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(true),
            Err(_) => Err(E::UnsafeDestination),
        }
    }
    fn publish_rechecked(
        &self,
        name: &str,
        destination: &Directory,
        out: &str,
        verified: &Directory,
        mut check: impl FnMut(&Directory) -> Result<(), E>,
    ) -> Result<(), E> {
        // Called only after the final progress callback and publication CAS.
        // Re-read exact bytes before rename; no callback can intervene.
        verified.named()?;
        check(verified)?;
        self.publish(name, destination, out, verified)?;
        // Publication is irreversible. A failed readback is uncertain;
        // never remove a possibly published output or claim a clean abort.
        let published = destination
            .open_child(out)
            .map_err(|_| E::PublicationUncertain)?;
        if (published.dev, published.ino) != (verified.dev, verified.ino) {
            return Err(E::PublicationUncertain);
        }
        check(&published).map_err(|_| E::PublicationUncertain)?;
        published.named().map_err(|_| E::PublicationUncertain)
    }
    fn publish(
        &self,
        name: &str,
        destination: &Directory,
        out: &str,
        verified: &Directory,
    ) -> Result<(), E> {
        self.named()?;
        destination.named()?;
        let current = self.open_child(name)?;
        if (current.dev, current.ino) != (verified.dev, verified.ino) {
            return Err(E::UnsafeDestination);
        }
        let src = cstr(OsStr::new(name))?;
        let dst = cstr(OsStr::new(out))?;
        // SAFETY: fixed source/destination basenames relative to the two
        // held private directories. Never replace any previous result.
        if unsafe {
            libc::syscall(
                libc::SYS_renameat2,
                self.file.as_raw_fd(),
                src.as_ptr(),
                destination.file.as_raw_fd(),
                dst.as_ptr(),
                libc::RENAME_NOREPLACE,
            )
        } != 0
        {
            return Err(E::UnsafeDestination);
        }
        self.file
            .sync_all()
            .and_then(|_| destination.file.sync_all())
            .map_err(|_| E::PublicationUncertain)?;
        let published = destination
            .open_child(out)
            .map_err(|_| E::PublicationUncertain)?;
        if (published.dev, published.ino) != (verified.dev, verified.ino) {
            return Err(E::PublicationUncertain);
        }
        Ok(())
    }
}

fn trusted_system(path: &Path) -> bool {
    if path != Path::new(PYTHON) && path != Path::new(UNSHARE) {
        return false;
    }
    path.ancestors().all(|p| {
        fs::symlink_metadata(p).is_ok_and(|m| {
            m.uid() == 0
                && m.mode() & 0o022 == 0
                && !m.file_type().is_symlink()
                && if p == path {
                    m.is_file() && m.mode() & 0o111 != 0 && m.mode() & 0o6000 == 0
                } else {
                    m.is_dir()
                }
        })
    })
}
pub fn training_availability(cache_root: &Path, python: &Path) -> TrainingAvailability {
    if unsafe { libc::geteuid() } == 0 {
        return TrainingAvailability::Unsupported;
    }
    if python != Path::new(PYTHON) || !trusted_system(python) || !trusted_system(Path::new(UNSHARE))
    {
        return TrainingAvailability::PythonUnavailable;
    }
    let Ok(lock) = identity::runtime_lock() else {
        return TrainingAvailability::CacheUnavailable;
    };
    let Ok(cache) = Directory::open(cache_root) else {
        return TrainingAvailability::CacheUnavailable;
    };
    let (Ok(wheels), Ok(model)) = (cache.open_child("wheels"), cache.open_child("model")) else {
        return TrainingAvailability::CacheUnavailable;
    };
    let listed = |dir: &Directory, name: &str, size: u64| {
        fs::symlink_metadata(dir.path.join(name)).is_ok_and(|m| {
            m.is_file() && !m.file_type().is_symlink() && m.len() == size && m.nlink() == 1
        })
    };
    if !lock.wheels.iter().all(|w| listed(&wheels, &w.name, w.size))
        || !lock
            .model_assets
            .iter()
            .all(|m| listed(&model, &m.name, m.size))
    {
        return TrainingAvailability::CacheUnavailable;
    }
    // Advisory availability only; stage_inputs independently hashes every
    // body and interpreter before any process is admitted.
    TrainingAvailability::ReadyForReview
}
/// Fixed roster accounting. This remains a conservative free-space estimate,
/// not a promise about filesystem allocation, metadata or external activity.
pub struct TrainingDiskBudget {
    pub transfer_bytes: u64,
    pub expanded_wheel_bytes: u64,
    pub attempt_estimate_bytes: u64,
}
pub fn training_disk_budget() -> Result<TrainingDiskBudget, E> {
    let lock = identity::runtime_lock()?;
    let transfer_bytes = lock
        .wheels
        .iter()
        .map(|w| w.size)
        .chain(lock.model_assets.iter().map(|m| m.size))
        .try_fold(0_u64, |sum, size| sum.checked_add(size))
        .ok_or(E::Unavailable)?;
    let expanded_wheel_bytes = lock
        .wheels
        .iter()
        .map(|w| w.expanded_bytes)
        .try_fold(0_u64, |sum, size| sum.checked_add(size))
        .ok_or(E::Unavailable)?;
    // Private wheel/model copies, expanded venv wheel contents, three bounded
    // 32 MiB state/adapter copies, up to 4 MiB dataset, and 128 MiB overhead.
    let attempt_estimate_bytes = transfer_bytes
        .checked_add(expanded_wheel_bytes)
        .and_then(|sum| sum.checked_add((3 * 32 + 4 + 128) * 1024 * 1024))
        .ok_or(E::Unavailable)?;
    Ok(TrainingDiskBudget {
        transfer_bytes,
        expanded_wheel_bytes,
        attempt_estimate_bytes,
    })
}
impl TrainingDiskBudget {
    pub fn minimum_available_bytes(&self, cache_present: bool) -> Option<u64> {
        self.attempt_estimate_bytes.checked_add(if cache_present {
            0
        } else {
            self.transfer_bytes
        })
    }
}

/// Probe exactly the existing child isolation using no dataset, cache, venv,
/// or writable working directory. The embedded bootstrap returns before any
/// dependency execution. The same supervisor owns and reaps this child.
pub fn training_preflight(control: &TrainingControl) -> Result<(), E> {
    if control.is_stopped() {
        return Err(E::Canceled);
    }
    if unsafe { libc::geteuid() } == 0 {
        return Err(E::Unavailable);
    }
    let root = File::open("/").map_err(|_| E::Unavailable)?;
    let mut command = guarded_at("preflight", Path::new("/"), true)?;
    if process::supervise(
        &mut command,
        &root,
        None,
        None,
        control,
        Duration::from_secs(5),
        |_, _| Ok(()),
    )? {
        Ok(())
    } else {
        Err(E::Canceled)
    }
}

fn guarded(mode: &str, work: &Directory) -> Result<Command, E> {
    work.named()?;
    guarded_at(mode, &work.path, false)
}

fn guarded_at(mode: &str, work: &Path, inline: bool) -> Result<Command, E> {
    if !trusted_system(Path::new(PYTHON)) || !trusted_system(Path::new(UNSHARE)) {
        return Err(E::Unavailable);
    }
    let parent = fs::read_link("/proc/self/ns/net").map_err(|_| E::Unavailable)?;
    let mut command = Command::new(UNSHARE);
    command.args(["--user", "--map-current-user", "--net", PYTHON, "-I", "-S"]);
    if inline {
        command.args([
            "-c",
            std::str::from_utf8(ISOLATE).map_err(|_| E::Unavailable)?,
        ]);
    } else {
        command.arg("isolate.py");
    }
    command
        .arg(mode)
        .arg(parent)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("LC_ALL", "C.UTF-8")
        .env("HOME", work.join("home"))
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("TOKENIZERS_PARALLELISM", "false")
        .env("OMP_NUM_THREADS", "2")
        .env("MKL_NUM_THREADS", "2")
        .env("TORCHINDUCTOR_CACHE_DIR", work.join("inductor-cache"));
    Ok(command)
}
fn progress(
    cb: &mut impl FnMut(TrainingProgress),
    stage: TrainingStage,
    step: u32,
    total: u32,
    loss: Option<f64>,
    tokens: Option<u32>,
) {
    cb(TrainingProgress {
        stage,
        step,
        total,
        loss,
        tokens,
    });
}
#[derive(Debug, Deserialize)]
#[serde(
    tag = "event",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum Event {
    Started {
        job_id: String,
        attempt_id: String,
        next_row: u32,
        identity_sha256: String,
        base_sha256: String,
        initial_adapter_sha256: String,
    },
    Step {
        job_id: String,
        attempt_id: String,
        step: u32,
        row: u32,
        loss: f64,
        tokens: u32,
        adapter_sha256: String,
    },
    Paused {
        job_id: String,
        attempt_id: String,
        step: u32,
        state_sha256: String,
        receipt_sha256: String,
    },
    Completed {
        job_id: String,
        attempt_id: String,
        step: u32,
        state_sha256: String,
        receipt_sha256: String,
        result_sha256: String,
        adapter_sha256: String,
        base_sha256: String,
    },
    Stopped {
        job_id: String,
        attempt_id: String,
        step: u32,
    },
    Failed {
        job_id: String,
        attempt_id: String,
        reason: String,
    },
}
enum Terminal {
    Paused {
        step: u32,
        state: String,
        receipt: String,
    },
    Completed {
        state: String,
        receipt: String,
        result: String,
        adapter: String,
    },
    Stopped,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    Continue,
    Pause,
    Stop,
}
struct Protocol<'a> {
    request: &'a TrainingJobRequest,
    identity_sha: String,
    started: bool,
    step: u32,
    adapter: Option<String>,
    terminal: Option<Terminal>,
    boundary: Instant,
    sent: Option<Action>,
}
impl<'a> Protocol<'a> {
    fn new(request: &'a TrainingJobRequest) -> Result<Self, E> {
        Ok(Self {
            request,
            identity_sha: request.identity().sha256()?,
            started: false,
            step: request.resumed_step(),
            adapter: None,
            terminal: None,
            boundary: Instant::now(),
            sent: None,
        })
    }
    fn owner(&self, job: &str, attempt: &str) -> Result<(), E> {
        if job == self.request.job_id()
            && attempt == self.request.attempt_id()
            && self.terminal.is_none()
        {
            Ok(())
        } else {
            Err(E::WorkerRefused)
        }
    }
    fn send(&mut self, writer: Option<&mut File>, action: Action) -> Result<(), E> {
        process::send(
            writer,
            match action {
                Action::Continue => b"continue\n",
                Action::Pause => b"pause\n",
                Action::Stop => b"stop\n",
            },
        )?;
        self.sent = Some(action);
        Ok(())
    }
    fn line(
        &mut self,
        line: &[u8],
        writer: Option<&mut File>,
        control: &TrainingControl,
        cb: &mut impl FnMut(TrainingProgress),
    ) -> Result<(), E> {
        let ev: Event = serde_json::from_slice(line).map_err(|_| E::WorkerRefused)?;
        match ev {
            Event::Started {
                job_id,
                attempt_id,
                next_row,
                identity_sha256,
                base_sha256,
                initial_adapter_sha256,
            } => {
                self.owner(&job_id, &attempt_id)?;
                if self.started
                    || next_row != self.step
                    || identity_sha256 != self.identity_sha
                    || base_sha256 != BASE_SHA256
                    || !hex(&initial_adapter_sha256, 64)
                {
                    return Err(E::WorkerRefused);
                }
                self.started = true;
                self.adapter = (self.step == 0).then_some(initial_adapter_sha256);
                self.boundary = Instant::now();
                progress(
                    cb,
                    TrainingStage::Training,
                    self.step,
                    self.request.steps(),
                    None,
                    None,
                );
                self.send(
                    writer,
                    if control.is_stopped() {
                        Action::Stop
                    } else {
                        Action::Continue
                    },
                )?;
            }
            Event::Step {
                job_id,
                attempt_id,
                step,
                row,
                loss,
                tokens,
                adapter_sha256,
            } => {
                self.owner(&job_id, &attempt_id)?;
                if !self.started
                    || self.sent != Some(Action::Continue)
                    || step != self.step + 1
                    || step > self.request.steps()
                    || row != step - 1
                    || !loss.is_finite()
                    || loss < 0.0
                    || !(2..=128).contains(&tokens)
                    || !hex(&adapter_sha256, 64)
                    || self.adapter.as_ref() == Some(&adapter_sha256)
                    || self.boundary.elapsed() > Duration::from_secs(240)
                {
                    return Err(E::WorkerRefused);
                }
                self.step = step;
                self.adapter = Some(adapter_sha256);
                self.boundary = Instant::now();
                progress(
                    cb,
                    TrainingStage::Training,
                    step,
                    self.request.steps(),
                    Some(loss),
                    Some(tokens),
                );
                self.send(
                    writer,
                    if control.is_stopped() {
                        Action::Stop
                    } else if control.pause_requested() && step < self.request.steps() {
                        Action::Pause
                    } else {
                        Action::Continue
                    },
                )?;
            }
            Event::Paused {
                job_id,
                attempt_id,
                step,
                state_sha256,
                receipt_sha256,
            } => {
                self.owner(&job_id, &attempt_id)?;
                if !self.started
                    || self.sent != Some(Action::Pause)
                    || !control.pause_requested()
                    || step != self.step
                    || step == 0
                    || step >= self.request.steps()
                    || !hex(&state_sha256, 64)
                    || !hex(&receipt_sha256, 64)
                {
                    return Err(E::WorkerRefused);
                }
                self.terminal = Some(Terminal::Paused {
                    step,
                    state: state_sha256,
                    receipt: receipt_sha256,
                });
            }
            Event::Completed {
                job_id,
                attempt_id,
                step,
                state_sha256,
                receipt_sha256,
                result_sha256,
                adapter_sha256,
                base_sha256,
            } => {
                self.owner(&job_id, &attempt_id)?;
                if !self.started
                    || self.sent != Some(Action::Continue)
                    || step != self.step
                    || step != self.request.steps()
                    || !hex(&state_sha256, 64)
                    || !hex(&receipt_sha256, 64)
                    || !hex(&result_sha256, 64)
                    || base_sha256 != BASE_SHA256
                    || self.adapter.as_ref() != Some(&adapter_sha256)
                {
                    return Err(E::WorkerRefused);
                }
                self.terminal = Some(Terminal::Completed {
                    state: state_sha256,
                    receipt: receipt_sha256,
                    result: result_sha256,
                    adapter: adapter_sha256,
                });
            }
            Event::Stopped {
                job_id,
                attempt_id,
                step,
            } => {
                self.owner(&job_id, &attempt_id)?;
                if self.sent != Some(Action::Stop) || !control.is_stopped() || step != self.step {
                    return Err(E::WorkerRefused);
                }
                self.terminal = Some(Terminal::Stopped);
            }
            Event::Failed {
                job_id,
                attempt_id,
                reason,
            } => {
                self.owner(&job_id, &attempt_id)?;
                let _ = reason;
                return Err(E::WorkerRefused);
            }
        }
        Ok(())
    }
}

fn run_inner(
    spec: &TrainingRunSpec,
    staged: StagedDataset,
    control: &TrainingControl,
    cb: &mut impl FnMut(TrainingProgress),
) -> Result<TrainingOutcome, E> {
    if unsafe { libc::geteuid() } == 0
        || spec.python != Path::new(PYTHON)
        || !hex(&spec.job_id, 32)
        || !hex(&spec.attempt_id, 32)
        || spec.job_id == spec.attempt_id
        || spec.steps == 0
        || spec.steps > MAX_ROWS
        || spec.steps > staged.manifest().records()
        || staged.manifest().records() > MAX_ROWS
        || staged.manifest().bytes() > MAX_DATASET
    {
        return Err(E::InvalidReview);
    }
    // Reprove the exact current worker isolation at the engine boundary too:
    // direct callers and hosts changed since UI review must not stage files.
    training_preflight(control)?;
    if control.is_stopped() {
        return Err(E::Canceled);
    }
    let jobs = Directory::open(&spec.jobs_root)?;
    let job = if spec.resume.is_some() {
        jobs.open_child(&spec.job_id)?
    } else {
        jobs.mkdir(&spec.job_id)?
    };
    if !job.absent("result")? {
        return Err(E::InvalidReview);
    }
    let (attempts, checkpoints) = if spec.resume.is_some() {
        (job.open_child("attempts")?, job.open_child("checkpoints")?)
    } else {
        (job.mkdir("attempts")?, job.mkdir("checkpoints")?)
    };
    let attempt = attempts.mkdir(&spec.attempt_id)?;
    let result = run_attempt(spec, staged, control, cb, &job, &checkpoints, &attempt);
    finalize_attempt(result, &attempts, &spec.attempt_id, &attempt)
}

fn finalize_attempt(
    mut result: Result<TrainingOutcome, E>,
    attempts: &Directory,
    id: &str,
    attempt: &Directory,
) -> Result<TrainingOutcome, E> {
    // Every child supervisor returns CleanupUncertain if the exact owned
    // group cannot be confirmed gone. Never touch retained files in that
    // case, or when irreversible publication itself is uncertain.
    if matches!(result, Err(E::CleanupUncertain | E::PublicationUncertain)) {
        return result;
    }
    if cleanup::remove_attempt(attempts, id, attempt).is_err() {
        // A known verified publication stays known even if scratch
        // disposition is uncertain. Controller persists the receipt and
        // blocks further work until the retained stage is reconciled.
        match &mut result {
            Ok(
                TrainingOutcome::Completed {
                    cleanup_uncertain, ..
                }
                | TrainingOutcome::Paused {
                    cleanup_uncertain, ..
                },
            ) => *cleanup_uncertain = true,
            _ => return Err(E::CleanupUncertain),
        }
    }
    result
}

fn run_attempt(
    spec: &TrainingRunSpec,
    staged: StagedDataset,
    control: &TrainingControl,
    cb: &mut impl FnMut(TrainingProgress),
    job: &Directory,
    checkpoints: &Directory,
    attempt: &Directory,
) -> Result<TrainingOutcome, E> {
    for name in ["home", "inductor-cache"] {
        attempt.mkdir(name)?;
    }
    progress(cb, TrainingStage::Preparing, 0, spec.steps, None, None);
    attempt.named()?;
    let verified = identity::stage_inputs(&spec.cache_root, &attempt.path, &spec.python, || {
        control.is_stopped()
    })?;
    let old = if let Some(resume) = &spec.resume {
        if !hex(&resume.producer_attempt_id, 32)
            || resume.producer_attempt_id == spec.attempt_id
            || !hex(&resume.receipt_sha256, 64)
            || resume.step == 0
            || resume.step >= spec.steps
        {
            return Err(E::InvalidReview);
        }
        let old_request = TrainingJobRequest::new(
            &verified,
            &staged,
            spec.steps,
            &spec.job_id,
            &resume.producer_attempt_id,
            None,
        )?;
        let old_path = checkpoints.open_child(&format!("step-{}", resume.step))?;
        let checkpoint = identity::verify_checkpoint(
            &old_path.path,
            &old_request,
            resume.step,
            &resume.receipt_sha256,
            || control.is_stopped(),
        )?;
        if checkpoint.directory_identity()? != (old_path.dev, old_path.ino) {
            return Err(E::UnsafeDestination);
        }
        old_path.named()?;
        Some(checkpoint)
    } else {
        None
    };
    let request = TrainingJobRequest::new(
        &verified,
        &staged,
        spec.steps,
        &spec.job_id,
        &spec.attempt_id,
        old.as_ref(),
    )?;
    request.write(&attempt.path)?;
    if let Some(checkpoint) = old.as_ref() {
        checkpoint.stage_resume(&attempt.path, &request, || control.is_stopped())?;
    }
    attempt.write_new("worker.py", WORKER)?;
    attempt.write_new("isolate.py", ISOLATE)?;
    let lock = identity::runtime_lock()?;
    let mut requirements = String::new();
    for wheel in lock.wheels {
        requirements.push_str(&format!(
            "{}=={} --hash=sha256:{}\n",
            wheel.package, wheel.version, wheel.sha256
        ));
    }
    attempt.write_new("requirements.lock", requirements.as_bytes())?;
    for (mode, timeout) in [("venv", 120), ("install", 600), ("check", 60)] {
        if control.is_stopped() {
            return Err(E::Canceled);
        }
        progress(
            cb,
            TrainingStage::InstallingRuntime,
            request.resumed_step(),
            spec.steps,
            None,
            None,
        );
        verified.recheck_python(|| control.is_stopped())?;
        let mut cmd = guarded(mode, attempt)?;
        if !process::supervise(
            &mut cmd,
            &attempt.file,
            None,
            None,
            control,
            Duration::from_secs(timeout),
            |_, _| Ok(()),
        )? {
            return Err(E::Canceled);
        }
    }
    verified.recheck_python(|| control.is_stopped())?;
    progress(
        cb,
        TrainingStage::Loading,
        request.resumed_step(),
        spec.steps,
        None,
        None,
    );
    let mut cmd = guarded("worker", attempt)?;
    let mut protocol = Protocol::new(&request)?;
    let reader = staged.open_reader().map_err(|_| E::InvalidReview)?;
    let complete = process::supervise(
        &mut cmd,
        &attempt.file,
        Some(reader),
        Some(process::pipe()?),
        control,
        Duration::from_secs(30 * 60),
        |line, writer| protocol.line(line, writer, control, cb),
    )?;
    if !complete || control.is_stopped() {
        return Err(E::Canceled);
    }
    let terminal = protocol.terminal.ok_or(E::WorkerRefused)?;
    attempt.named()?;
    match terminal {
        Terminal::Stopped => Ok(TrainingOutcome::Stopped {
            job_id: spec.job_id.clone(),
        }),
        Terminal::Paused {
            step,
            state,
            receipt,
        } => {
            let candidate = attempt.open_child("checkpoint")?;
            let checked =
                identity::verify_checkpoint(&candidate.path, &request, step, &receipt, || {
                    control.is_stopped()
                })?;
            if checked.state_sha256() != state {
                return Err(E::WorkerRefused);
            }
            if checked.directory_identity()? != (candidate.dev, candidate.ino) {
                return Err(E::UnsafeDestination);
            }
            control.admit_publication()?;
            progress(cb, TrainingStage::Publishing, step, spec.steps, None, None);
            attempt.publish_rechecked(
                "checkpoint",
                checkpoints,
                &format!("step-{step}"),
                &candidate,
                |dir| {
                    let checked =
                        identity::verify_checkpoint(&dir.path, &request, step, &receipt, || false)?;
                    if checked.state_sha256() != state
                        || checked.directory_identity()? != (dir.dev, dir.ino)
                    {
                        return Err(E::WorkerRefused);
                    }
                    Ok(())
                },
            )?;
            Ok(TrainingOutcome::Paused {
                job_id: spec.job_id.clone(),
                producer_attempt_id: spec.attempt_id.clone(),
                step,
                checkpoint_receipt_sha256: receipt,
                state_sha256: state,
                cleanup_uncertain: false,
            })
        }
        Terminal::Completed {
            state,
            receipt,
            result,
            adapter,
        } => {
            let candidate = attempt.open_child("result")?;
            let (checked, verified_dir) = identity::verify_result_bound(
                &candidate.path,
                &request,
                &receipt,
                &result,
                &adapter,
                || control.is_stopped(),
            )?;
            if checked.state_sha256() != state {
                return Err(E::WorkerRefused);
            }
            if verified_dir != (candidate.dev, candidate.ino) {
                return Err(E::UnsafeDestination);
            }
            control.admit_publication()?;
            progress(
                cb,
                TrainingStage::Publishing,
                spec.steps,
                spec.steps,
                None,
                None,
            );
            attempt.publish_rechecked("result", job, "result", &candidate, |dir| {
                let (checked, bound) = identity::verify_result_bound(
                    &dir.path,
                    &request,
                    &receipt,
                    &result,
                    &adapter,
                    || false,
                )?;
                if checked.state_sha256() != state || bound != (dir.dev, dir.ino) {
                    return Err(E::WorkerRefused);
                }
                Ok(())
            })?;
            Ok(TrainingOutcome::Completed {
                job_id: spec.job_id.clone(),
                producer_attempt_id: spec.attempt_id.clone(),
                result_receipt_sha256: result,
                adapter_sha256: adapter,
                state_sha256: state,
                cleanup_uncertain: false,
            })
        }
    }
}

/// Blocking, one native-owned lease. Controller must reserve aggregate
/// staging/output budget and hold the shared host mutation slot throughout.
pub fn run_training(
    spec: TrainingRunSpec,
    staged: StagedDataset,
    control: Arc<TrainingControl>,
    mut on_progress: impl FnMut(TrainingProgress),
) -> Result<TrainingOutcome, TrainingRunError> {
    match run_inner(&spec, staged, &control, &mut on_progress) {
        Err(E::Canceled) => Ok(TrainingOutcome::Stopped {
            job_id: spec.job_id,
        }),
        result => result,
    }
}

#[cfg(test)]
mod tests;
