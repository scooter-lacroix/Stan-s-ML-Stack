//! Exact native training review, process ownership and scalar status.
use super::{Channel, InferenceCommands, Workbench};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, State};

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct DatasetFacts {
    schema: String,
    bytes: u64,
    records: u32,
    longest_line_bytes: u32,
    sha256: String,
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn id_valid(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn hash_valid(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl DatasetFacts {
    fn eligible(&self) -> bool {
        self.schema == "rusty-training-text-jsonl/v1"
            && self.bytes > 0
            && self.bytes <= 4 * 1024 * 1024
            && (1..=64).contains(&self.records)
            && self.longest_line_bytes > 0
            && u64::from(self.longest_line_bytes) <= self.bytes
            && u64::from(self.records) <= self.bytes
            && hash_valid(&self.sha256)
    }
}
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
enum Phase {
    Preparing,
    InstallingRuntime,
    Loading,
    Training,
    Publishing,
    Pausing,
    Stopping,
    Paused,
    Completed,
    Stopped,
    Failed,
    Interrupted,
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Phase {
    fn active(self) -> bool {
        matches!(
            self,
            Self::Preparing
                | Self::InstallingRuntime
                | Self::Loading
                | Self::Training
                | Self::Publishing
                | Self::Pausing
                | Self::Stopping
        )
    }
}
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct JobSnapshot {
    job_id: String,
    attempt_id: String,
    revision: u64,
    phase: Phase,
    steps: u32,
    step: u32,
    dataset: DatasetFacts,
    loss: Option<f64>,
    tokens: Option<u32>,
    checkpoint_receipt_sha256: Option<String>,
    state_sha256: Option<String>,
    result_receipt_sha256: Option<String>,
    adapter_sha256: Option<String>,
    error: Option<String>,
    #[serde(default)]
    prior_pause: Option<PausedCheckpoint>,
}
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PausedCheckpoint {
    producer_attempt_id: String,
    step: u32,
    receipt_sha256: String,
    state_sha256: String,
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl JobSnapshot {
    fn valid(&self) -> bool {
        let digest = |value: &Option<String>| value.as_deref().is_some_and(hash_valid);
        let no_check = self.checkpoint_receipt_sha256.is_none() && self.state_sha256.is_none();
        let no_result = self.result_receipt_sha256.is_none() && self.adapter_sha256.is_none();
        id_valid(&self.job_id)
            && id_valid(&self.attempt_id)
            && self.dataset.eligible()
            && (1..=self.dataset.records).contains(&self.steps)
            && self.step <= self.steps
            && self.loss.is_none_or(|v| v.is_finite() && v >= 0.0)
            && self.error.as_deref().is_none_or(|x| {
                matches!(
                    x,
                    "unavailable"
                        | "changed"
                        | "canceled"
                        | "failed"
                        | "cleanupUncertain"
                        | "recordUnavailable"
                        | "publicationUncertain"
                )
            })
            && self.prior_pause.as_ref().is_none_or(|p| {
                id_valid(&p.producer_attempt_id)
                    && p.producer_attempt_id != self.attempt_id
                    && p.step > 0
                    && p.step < self.steps
                    && hash_valid(&p.receipt_sha256)
                    && hash_valid(&p.state_sha256)
                    && !matches!(
                        self.phase,
                        Phase::Paused | Phase::Completed | Phase::Stopped
                    )
            })
            && match self.phase {
                Phase::Paused => {
                    self.step > 0
                        && self.step < self.steps
                        && digest(&self.checkpoint_receipt_sha256)
                        && digest(&self.state_sha256)
                        && no_result
                }
                Phase::Completed => {
                    self.step == self.steps
                        && digest(&self.result_receipt_sha256)
                        && digest(&self.adapter_sha256)
                        && digest(&self.state_sha256)
                        && self.checkpoint_receipt_sha256.is_none()
                }
                Phase::Failed if self.error.as_deref() == Some("recordUnavailable") => {
                    (no_check && no_result)
                        || (digest(&self.checkpoint_receipt_sha256)
                            && digest(&self.state_sha256)
                            && no_result)
                        || (digest(&self.result_receipt_sha256)
                            && digest(&self.adapter_sha256)
                            && digest(&self.state_sha256)
                            && self.checkpoint_receipt_sha256.is_none())
                }
                _ => no_check && no_result,
            }
    }
    fn advance(&mut self, phase: Phase) {
        self.revision = self.revision.saturating_add(1);
        self.phase = phase;
    }
}
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ReviewReceipt {
    id: String,
    job_id: String,
    attempt_id: String,
    dataset_id: String,
    dataset: DatasetFacts,
    recipe: &'static str,
    steps: u32,
    resume_step: u32,
}
#[derive(Serialize)]
pub(crate) struct Status {
    availability: &'static str,
    job: Option<JobSnapshot>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux {
    use super::super::{service, Activity};
    use super::*;
    use rusty_stack_desktop_engine::{
        training_dataset::{DatasetError, DatasetManifest},
        training_runner::{
            run_training, training_availability, ResumeSource, TrainingAvailability,
            TrainingControl, TrainingOutcome, TrainingProgress, TrainingRunError, TrainingRunSpec,
            TrainingStage,
        },
        Host,
    };
    use std::{
        ffi::{CString, OsStr},
        fs::File,
        io::{Read, Write},
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::{ffi::OsStrExt, fs::MetadataExt},
        },
        path::{Component, Path, PathBuf},
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc, Mutex, MutexGuard,
        },
        time::{Duration, Instant},
    };
    use tauri::Manager;
    use tokio::sync::watch;

    const RECORD: &str = "current-job.json";
    const MAX_RECORD: u64 = 16384;
    const REVIEW_LIFE: Duration = Duration::from_secs(600);
    fn fail() -> String {
        "trainingUnavailable".into()
    }
    fn fresh() -> Result<String, String> {
        service::InferenceServices::new_review_id().map_err(|_| fail())
    }
    fn supported(workbench: &Workbench) -> Result<(), String> {
        if workbench.host == Host::Linux {
            Ok(())
        } else {
            Err("trainingUnsupported".into())
        }
    }
    fn root(app: &AppHandle) -> Result<PathBuf, String> {
        Ok(app
            .path()
            .app_data_dir()
            .map_err(|_| fail())?
            .join("training"))
    }
    fn paths(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
        (
            root.join("runtime-v1"),
            root.join("jobs"),
            PathBuf::from("/usr/bin/python3.12"),
        )
    }
    fn facts(manifest: &DatasetManifest) -> DatasetFacts {
        DatasetFacts {
            schema: manifest.schema().to_owned(),
            bytes: manifest.bytes(),
            records: manifest.records(),
            longest_line_bytes: manifest.longest_line_bytes(),
            sha256: manifest.sha256().to_owned(),
        }
    }
    fn cstr(name: &OsStr) -> Result<CString, String> {
        CString::new(name.as_bytes()).map_err(|_| fail())
    }
    fn dir_ok(file: &File, private: bool) -> bool {
        let uid = unsafe { libc::geteuid() };
        file.metadata().is_ok_and(|m| {
            m.is_dir()
                && (if private {
                    m.uid() == uid && m.mode() & 0o077 == 0
                } else {
                    (m.uid() == uid || m.uid() == 0) && m.mode() & 0o022 == 0
                })
        })
    }
    // Walk actual directories from a held root. No symlink is followed,
    // and only the native application path can be created.
    fn open_root(path: &Path, create: bool) -> Result<Option<File>, String> {
        if !path.is_absolute() || unsafe { libc::geteuid() } == 0 {
            return Err(fail());
        }
        let mut parts = path.components();
        if parts.next() != Some(Component::RootDir) {
            return Err(fail());
        }
        let names = parts
            .map(|c| {
                if let Component::Normal(n) = c {
                    Ok(n)
                } else {
                    Err(fail())
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        if names.is_empty() || names.len() > 128 {
            return Err(fail());
        }
        let mut dir = File::open("/").map_err(|_| fail())?;
        for (i, name) in names.iter().enumerate() {
            if !dir_ok(&dir, false) {
                return Err(fail());
            }
            let name = cstr(name)?;
            let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC | libc::O_NOFOLLOW;
            let mut fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags) };
            if fd < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOENT) {
                if !create {
                    return Ok(None);
                }
                if unsafe { libc::mkdirat(dir.as_raw_fd(), name.as_ptr(), 0o700) } != 0
                    && std::io::Error::last_os_error().raw_os_error() != Some(libc::EEXIST)
                {
                    return Err(fail());
                }
                fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags) };
            }
            if fd < 0 {
                return Err(fail());
            }
            dir = unsafe { File::from_raw_fd(fd) };
            if !dir_ok(&dir, i + 1 == names.len()) {
                return Err(fail());
            }
        }
        Ok(Some(dir))
    }
    fn read_record(dir: &File) -> Result<Option<JobSnapshot>, String> {
        let name = CString::new(RECORD).map_err(|_| fail())?;
        let fd = unsafe {
            libc::openat(
                dir.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_NONBLOCK | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return if std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOENT) {
                Ok(None)
            } else {
                Err(fail())
            };
        }
        let file = unsafe { File::from_raw_fd(fd) };
        let meta = file.metadata().map_err(|_| fail())?;
        if !meta.is_file()
            || meta.uid() != unsafe { libc::geteuid() }
            || meta.mode() & 0o077 != 0
            || meta.nlink() != 1
            || meta.len() > MAX_RECORD
        {
            return Err(fail());
        }
        let mut bytes = Vec::new();
        file.take(MAX_RECORD + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| fail())?;
        if bytes.len() as u64 > MAX_RECORD {
            return Err(fail());
        }
        let record: JobSnapshot = serde_json::from_slice(&bytes).map_err(|_| fail())?;
        if !record.valid() {
            return Err(fail());
        }
        Ok(Some(record))
    }
    fn claim(dir: &File) -> Result<File, String> {
        if !dir_ok(dir, true) {
            return Err(fail());
        }
        let name = CString::new(".job.lock").map_err(|_| fail())?;
        let fd = unsafe {
            libc::openat(
                dir.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDWR
                    | libc::O_CREAT
                    | libc::O_NONBLOCK
                    | libc::O_NOFOLLOW
                    | libc::O_CLOEXEC,
                0o600,
            )
        };
        if fd < 0 {
            return Err(fail());
        }
        let file = unsafe { File::from_raw_fd(fd) };
        let m = file.metadata().map_err(|_| fail())?;
        if !m.is_file()
            || m.uid() != unsafe { libc::geteuid() }
            || m.mode() & 0o077 != 0
            || m.nlink() != 1
        {
            return Err(fail());
        }
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(
                if std::io::Error::last_os_error().raw_os_error() == Some(libc::EWOULDBLOCK) {
                    "trainingBusy".into()
                } else {
                    fail()
                },
            );
        }
        Ok(file)
    }
    fn write_record(
        dir: &File,
        predecessor: Option<&JobSnapshot>,
        snapshot: &JobSnapshot,
    ) -> Result<(), String> {
        if !snapshot.valid() || !dir_ok(dir, true) {
            return Err(fail());
        }
        // Refuse an unexpected existing inode, including a symlink/hardlink.
        if read_record(dir)?.as_ref() != predecessor {
            return Err("trainingStale".into());
        }
        let bytes = serde_json::to_vec(snapshot).map_err(|_| fail())?;
        if bytes.len() as u64 > MAX_RECORD {
            return Err(fail());
        }
        let tmp = CString::new(format!(
            ".receipt-{}-{}.tmp",
            snapshot.attempt_id, snapshot.revision
        ))
        .map_err(|_| fail())?;
        let dest = CString::new(RECORD).map_err(|_| fail())?;
        let fd = unsafe {
            libc::openat(
                dir.as_raw_fd(),
                tmp.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600,
            )
        };
        if fd < 0 {
            return Err(fail());
        }
        let mut file = unsafe { File::from_raw_fd(fd) };
        let result = (|| {
            file.write_all(&bytes).map_err(|_| fail())?;
            file.sync_all().map_err(|_| fail())?;
            if unsafe {
                libc::renameat(
                    dir.as_raw_fd(),
                    tmp.as_ptr(),
                    dir.as_raw_fd(),
                    dest.as_ptr(),
                )
            } != 0
            {
                return Err(fail());
            }
            dir.sync_all().map_err(|_| fail())
        })();
        if result.is_err() {
            unsafe { libc::unlinkat(dir.as_raw_fd(), tmp.as_ptr(), 0) };
        }
        result
    }
    struct Plan {
        receipt: ReviewReceipt,
        view: watch::Receiver<bool>,
        issued: Instant,
        resume: Option<ResumeSource>,
        predecessor: Option<JobSnapshot>,
    }
    struct Active {
        view: watch::Receiver<bool>,
        control: Arc<TrainingControl>,
        dataset_stop: Arc<AtomicBool>,
        events: Channel<JobSnapshot>,
        durable: JobSnapshot,
        previous_pause: Option<JobSnapshot>,
    }
    #[derive(Default)]
    struct Slot {
        persisted: Option<JobSnapshot>,
        uncertain: Option<JobSnapshot>,
        safe_recheck_predecessor: Option<Option<JobSnapshot>>,
        job: Option<JobSnapshot>,
        plan: Option<Plan>,
        active: Option<Active>,
    }
    #[derive(Default)]
    pub(in crate::inference_commands) struct Controller(Mutex<Slot>);
    impl Controller {
        fn lock(&self) -> MutexGuard<'_, Slot> {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }
        fn load(slot: &mut Slot, root: &Path) -> Result<(), String> {
            if slot.active.is_some() {
                return Ok(());
            }
            let disk = if let Some(dir) = open_root(root, false)? {
                let _claim = claim(&dir)?;
                let disk = read_record(&dir)?;
                if slot.uncertain.is_some() {
                    dir.sync_all().map_err(|_| fail())?;
                }
                disk
            } else {
                None
            };
            if let Some(expected) = slot.uncertain.as_ref() {
                let original = slot
                    .safe_recheck_predecessor
                    .as_ref()
                    .is_some_and(|p| p == &disk);
                if disk.as_ref() != Some(expected) && !original {
                    return Ok(());
                }
                slot.uncertain = None;
                slot.safe_recheck_predecessor = None;
            }
            slot.persisted = disk.clone();
            slot.job = disk;
            if let Some(job) = slot.job.as_mut() {
                if job.phase.active() {
                    job.advance(Phase::Interrupted);
                    job.error = Some("publicationUncertain".into());
                }
            }
            Ok(())
        }
        fn blocked(slot: &Slot) -> bool {
            slot.active.is_none()
                && (slot.uncertain.is_some()
                    || slot.job.as_ref().is_some_and(|j| {
                        j.prior_pause.is_some()
                            || matches!(
                                j.error.as_deref(),
                                Some(
                                    "publicationUncertain"
                                        | "recordUnavailable"
                                        | "cleanupUncertain"
                                )
                            )
                    }))
        }
        pub(in crate::inference_commands) fn retire_revoked(&self) {
            let mut slot = self.lock();
            if slot.plan.as_ref().is_some_and(|p| *p.view.borrow()) {
                slot.plan = None;
            }
            if let Some(active) = slot.active.as_ref().filter(|a| *a.view.borrow()) {
                active.dataset_stop.store(true, Ordering::Release);
                active.control.request_stop();
            }
        }
        fn progress(&self, attempt: &str, update: TrainingProgress) {
            let (events, snapshot) = {
                let mut slot = self.lock();
                let Some(active) = slot.active.as_ref() else {
                    return;
                };
                if *active.view.borrow() {
                    active.dataset_stop.store(true, Ordering::Release);
                    active.control.request_stop();
                }
                let events = active.events.clone();
                let Some(job) = slot
                    .job
                    .as_mut()
                    .filter(|j| j.attempt_id == attempt && j.phase.active())
                else {
                    return;
                };
                if update.total != job.steps
                    || update.step < job.step
                    || update.step > job.steps
                    || update.loss.is_some_and(|v| !v.is_finite() || v < 0.0)
                {
                    return;
                }
                let phase = match update.stage {
                    TrainingStage::Preparing => Phase::Preparing,
                    TrainingStage::InstallingRuntime => Phase::InstallingRuntime,
                    TrainingStage::Loading => Phase::Loading,
                    TrainingStage::Training => Phase::Training,
                    TrainingStage::Publishing => Phase::Publishing,
                };
                let next = if matches!(job.phase, Phase::Stopping | Phase::Pausing) {
                    job.phase
                } else {
                    phase
                };
                job.advance(next);
                job.step = update.step;
                job.loss = update.loss;
                job.tokens = update.tokens;
                (events, job.clone())
            };
            if events.send(snapshot).is_err() {
                let slot = self.lock();
                if slot.job.as_ref().is_some_and(|j| j.attempt_id == attempt) {
                    if let Some(active) = slot.active.as_ref() {
                        active.dataset_stop.store(true, Ordering::Release);
                        active.control.request_stop();
                    }
                }
            }
        }
        fn finish(
            &self,
            attempt: &str,
            root: &File,
            result: Result<TrainingOutcome, TrainingRunError>,
        ) {
            let mut slot = self.lock();
            if slot.active.is_none() || !slot.job.as_ref().is_some_and(|j| j.attempt_id == attempt)
            {
                return;
            }
            let active = slot.active.take().expect("current active attempt");
            let events = Some(active.events);
            let predecessor = active.durable;
            let previous_pause = active.previous_pause;
            let job = slot.job.as_mut().expect("current attempt");
            match result {
                Ok(TrainingOutcome::Completed {
                    job_id,
                    producer_attempt_id,
                    result_receipt_sha256,
                    adapter_sha256,
                    state_sha256,
                    cleanup_uncertain,
                }) if job_id == job.job_id
                    && producer_attempt_id == job.attempt_id
                    && hash_valid(&result_receipt_sha256)
                    && hash_valid(&adapter_sha256)
                    && hash_valid(&state_sha256) =>
                {
                    job.advance(Phase::Completed);
                    job.step = job.steps;
                    job.result_receipt_sha256 = Some(result_receipt_sha256);
                    job.adapter_sha256 = Some(adapter_sha256);
                    job.state_sha256 = Some(state_sha256);
                    job.prior_pause = None;
                    if cleanup_uncertain {
                        job.error = Some("cleanupUncertain".into());
                    }
                }
                Ok(TrainingOutcome::Paused {
                    job_id,
                    producer_attempt_id,
                    step,
                    checkpoint_receipt_sha256,
                    state_sha256,
                    cleanup_uncertain,
                }) if job_id == job.job_id
                    && producer_attempt_id == job.attempt_id
                    && step > 0
                    && step < job.steps
                    && hash_valid(&checkpoint_receipt_sha256)
                    && hash_valid(&state_sha256) =>
                {
                    job.advance(Phase::Paused);
                    job.step = step;
                    job.checkpoint_receipt_sha256 = Some(checkpoint_receipt_sha256);
                    job.state_sha256 = Some(state_sha256);
                    job.prior_pause = None;
                    if cleanup_uncertain {
                        job.error = Some("cleanupUncertain".into());
                    }
                }
                Ok(TrainingOutcome::Stopped { job_id }) if job_id == job.job_id => {
                    job.advance(Phase::Stopped);
                    job.prior_pause = None;
                }
                Err(TrainingRunError::CleanupUncertain) => {
                    job.advance(Phase::Failed);
                    job.error = Some("cleanupUncertain".into());
                }
                Err(TrainingRunError::PublicationUncertain) => {
                    job.advance(Phase::Failed);
                    job.error = Some("publicationUncertain".into());
                }
                Err(TrainingRunError::Unavailable) => {
                    job.advance(Phase::Failed);
                    job.error = Some("unavailable".into());
                }
                _ => {
                    job.advance(Phase::Failed);
                    job.error = Some("failed".into());
                }
            }
            let outcome = job.clone();
            // A definite failed resume (not uncertain cleanup/publication) may
            // restore the exact previous verified pause; keep the failed
            // attempt visible until an explicit status refresh.
            let intended = if outcome.phase == Phase::Failed
                && !matches!(
                    outcome.error.as_deref(),
                    Some("publicationUncertain" | "cleanupUncertain")
                ) {
                previous_pause.unwrap_or_else(|| outcome.clone())
            } else {
                outcome.clone()
            };
            let snapshot = if write_record(root, Some(&predecessor), &intended).is_err() {
                job.advance(Phase::Failed);
                job.error = Some("recordUnavailable".into());
                let projected = job.clone();
                slot.uncertain = Some(intended);
                projected
            } else {
                slot.persisted = Some(intended.clone());
                outcome
            };
            drop(slot);
            if let Some(events) = events {
                let _ = events.send(snapshot);
            }
        }
    }
    fn availability(root: &Path) -> &'static str {
        let (cache, _, python) = paths(root);
        match training_availability(&cache, &python) {
            TrainingAvailability::Unsupported => "unsupported",
            TrainingAvailability::PythonUnavailable => "pythonUnavailable",
            TrainingAvailability::CacheUnavailable => "cacheUnavailable",
            TrainingAvailability::ReadyForReview => "readyForReview",
        }
    }
    pub(super) async fn status(
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<Status, String> {
        supported(&workbench)?;
        inference.hub.ticket()?;
        let path = root(&app)?;
        let controller = inference.training_run.clone();
        tauri::async_runtime::spawn_blocking(move || {
            let mut slot = controller.lock();
            if let Err(error) = Controller::load(&mut slot, &path) {
                if error == "trainingBusy" {
                    return Ok(Status {
                        availability: "busy",
                        job: None,
                    });
                }
                return Err(error);
            }
            Ok(Status {
                availability: if Controller::blocked(&slot) {
                    "recheckRequired"
                } else {
                    availability(&path)
                },
                job: slot.job.clone(),
            })
        })
        .await
        .map_err(|_| fail())?
    }
    pub(super) fn review(
        dataset_id: String,
        steps: u32,
        resume_job_id: Option<String>,
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<ReviewReceipt, String> {
        supported(&workbench)?;
        let ticket = inference.hub.ticket()?;
        if !id_valid(&dataset_id) || resume_job_id.as_deref().is_some_and(|id| !id_valid(id)) {
            return Err("trainingStale".into());
        }
        let path = root(&app)?;
        if availability(&path) != "readyForReview" {
            return Err(fail());
        }
        let data = inference
            .training_data
            .review_manifest(&ticket.closed, &dataset_id)
            .map_err(|_| "trainingStale")?;
        let data = facts(&data);
        if !data.eligible() || !(1..=data.records).contains(&steps) {
            return Err("trainingInvalidRecipe".into());
        }
        let mut slot = inference.training_run.lock();
        Controller::load(&mut slot, &path)?;
        if slot.active.is_some() {
            return Err("trainingBusy".into());
        }
        if Controller::blocked(&slot) {
            return Err("trainingRecheckRequired".into());
        }
        let (job_id, resume_step, resume) = if let Some(id) = resume_job_id {
            let old = slot
                .job
                .as_ref()
                .filter(|j| {
                    j.job_id == id
                        && j.phase == Phase::Paused
                        && j.steps == steps
                        && j.dataset == data
                })
                .ok_or("trainingStale")?;
            (
                id,
                old.step,
                Some(ResumeSource {
                    step: old.step,
                    receipt_sha256: old
                        .checkpoint_receipt_sha256
                        .clone()
                        .ok_or("trainingStale")?,
                    producer_attempt_id: old.attempt_id.clone(),
                }),
            )
        } else {
            if slot.job.as_ref().is_some_and(|j| j.phase == Phase::Paused) {
                return Err("trainingPaused".into());
            }
            (fresh()?, 0, None)
        };
        let receipt = ReviewReceipt {
            id: fresh()?,
            job_id,
            attempt_id: fresh()?,
            dataset_id,
            dataset: data,
            recipe: "smollm2-cpu-v1",
            steps,
            resume_step,
        };
        let predecessor = slot.persisted.clone();
        slot.plan = Some(Plan {
            receipt: receipt.clone(),
            view: ticket.closed,
            issued: Instant::now(),
            resume,
            predecessor,
        });
        Ok(receipt)
    }
    pub(super) fn discard(
        id: String,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> bool {
        if supported(&workbench).is_err() {
            return false;
        }
        let Ok(ticket) = inference.hub.ticket() else {
            return false;
        };
        let mut slot = inference.training_run.lock();
        if slot
            .plan
            .as_ref()
            .is_some_and(|p| p.receipt.id == id && p.view.same_channel(&ticket.closed))
        {
            slot.plan = None;
            true
        } else {
            false
        }
    }
    struct CleanupGuard(Option<Activity>);
    impl Drop for CleanupGuard {
        fn drop(&mut self) {
            if let Some(activity) = self.0.take() {
                activity.protect_uncertain(None);
            }
        }
    }
    pub(super) async fn start(
        id: String,
        events: Channel<JobSnapshot>,
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<JobSnapshot, String> {
        supported(&workbench)?;
        let ticket = inference.hub.ticket()?;
        let activity = inference.hub.activity_for(&ticket, &workbench.operation)?;
        let path = root(&app)?;
        let (cache_root, jobs_root, python) = paths(&path);
        if availability(&path) != "readyForReview" {
            return Err(fail());
        }
        let controller = inference.training_run.clone();
        let mut slot = controller.lock();
        Controller::load(&mut slot, &path)?;
        if slot.active.is_some() {
            return Err("trainingBusy".into());
        }
        if Controller::blocked(&slot) {
            return Err("trainingRecheckRequired".into());
        }
        let current = slot.plan.as_ref().is_some_and(|p| {
            p.predecessor == slot.persisted
                && p.receipt.id == id
                && p.view.same_channel(&ticket.closed)
                && !*p.view.borrow()
                && p.issued.elapsed() <= REVIEW_LIFE
        });
        if !current {
            return Err("trainingStale".into());
        }
        let plan = slot.plan.take().expect("checked plan");
        let p = plan.receipt;
        // Consume only the native held review that was used for this exact plan.
        let (lease, data) = inference
            .training_data
            .begin_recheck(ticket.closed.clone(), &p.dataset_id, p.attempt_id.clone())
            .map_err(|_| "trainingStale")?;
        if facts(data.manifest()) != p.dataset {
            return Err("trainingStale".into());
        }
        let dir = open_root(&path, true)?.ok_or_else(fail)?;
        let claim = claim(&dir)?;
        let worker_claim = claim.try_clone().map_err(|_| fail())?;
        let panic_dir = dir.try_clone().map_err(|_| fail())?;
        if read_record(&dir)?.as_ref() != plan.predecessor.as_ref() {
            return Err("trainingStale".into());
        }
        let _jobs = open_root(&jobs_root, true)?.ok_or_else(fail)?;
        let control = Arc::new(TrainingControl::new());
        let prior_pause = if plan.resume.is_some() {
            let old = plan.predecessor.as_ref().ok_or("trainingStale")?;
            Some(PausedCheckpoint {
                producer_attempt_id: old.attempt_id.clone(),
                step: old.step,
                receipt_sha256: old
                    .checkpoint_receipt_sha256
                    .clone()
                    .ok_or("trainingStale")?,
                state_sha256: old.state_sha256.clone().ok_or("trainingStale")?,
            })
        } else {
            None
        };
        let snapshot = JobSnapshot {
            job_id: p.job_id.clone(),
            attempt_id: p.attempt_id.clone(),
            revision: 1,
            phase: Phase::Preparing,
            steps: p.steps,
            step: p.resume_step,
            dataset: p.dataset,
            loss: None,
            tokens: None,
            checkpoint_receipt_sha256: None,
            state_sha256: None,
            result_receipt_sha256: None,
            adapter_sha256: None,
            error: None,
            prior_pause,
        };
        ticket.ensure_open()?;
        // Persist the exact attempt marker before spawning. This retains the
        // previous verified pause while refusing automatic retry after a crash.
        if let Err(error) = write_record(&dir, plan.predecessor.as_ref(), &snapshot) {
            if error == "trainingStale" {
                return Err(error);
            }
            let mut projected = snapshot.clone();
            projected.advance(Phase::Failed);
            projected.error = Some("recordUnavailable".into());
            slot.job = Some(projected);
            // Only the exact original predecessor may be safely recovered:
            // no worker was spawned. If marker publication succeeded, it is
            // conservatively reported interrupted, never retried blindly.
            slot.uncertain = Some(snapshot.clone());
            slot.safe_recheck_predecessor = Some(plan.predecessor.clone());
            return Err(error);
        }
        slot.persisted = Some(snapshot.clone());
        let dataset_stop = lease.stop_signal();
        slot.job = Some(snapshot.clone());
        slot.active = Some(Active {
            view: ticket.closed.clone(),
            control: control.clone(),
            dataset_stop: dataset_stop.clone(),
            events,
            durable: snapshot.clone(),
            previous_pause: plan
                .predecessor
                .clone()
                .filter(|j| j.phase == Phase::Paused),
        });
        drop(slot);
        let spec = TrainingRunSpec {
            cache_root,
            jobs_root,
            python,
            steps: p.steps,
            job_id: p.job_id,
            attempt_id: p.attempt_id.clone(),
            resume: plan.resume,
        };
        let attempt = p.attempt_id;
        let worker_attempt = attempt.clone();
        let worker_controller = controller.clone();
        let worker_control = control.clone();
        tauri::async_runtime::spawn(async move {
            let mut close = ticket;
            let result = tauri::async_runtime::spawn_blocking(move || {
                let _claim = worker_claim;
                let mut guard = CleanupGuard(Some(activity));
                let output = match data.stage_for_training(|| lease.canceled()) {
                    Ok(staged) => run_training(spec, staged, worker_control.clone(), |p| {
                        worker_controller.progress(&worker_attempt, p)
                    }),
                    Err(DatasetError::Canceled) => Ok(TrainingOutcome::Stopped {
                        job_id: spec.job_id.clone(),
                    }),
                    Err(_) => Err(TrainingRunError::InvalidReview),
                };
                let uncertain = matches!(
                    &output,
                    Err(TrainingRunError::CleanupUncertain)
                        | Ok(TrainingOutcome::Completed {
                            cleanup_uncertain: true,
                            ..
                        } | TrainingOutcome::Paused {
                            cleanup_uncertain: true,
                            ..
                        })
                );
                // The shared activity and selection lease remain through
                // actual worker cleanup and durable terminal publication.
                worker_controller.finish(&worker_attempt, &dir, output);
                drop(lease);
                if !uncertain {
                    drop(guard.0.take());
                }
            });
            tokio::pin!(result);
            let joined = tokio::select! {
                biased;
                value=&mut result=>value,
                _=close.closed()=>{dataset_stop.store(true,Ordering::Release);control.request_stop();result.await}
            };
            if joined.is_err() {
                controller.finish(
                    &attempt,
                    &panic_dir,
                    Err(TrainingRunError::CleanupUncertain),
                );
            }
            drop(claim);
        });
        Ok(snapshot)
    }
    pub(super) fn control(
        job_id: String,
        attempt_id: String,
        pause: bool,
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<JobSnapshot, String> {
        supported(&workbench)?;
        let ticket = inference.hub.ticket()?;
        let path = root(&app)?;
        let mut slot = inference.training_run.lock();
        Controller::load(&mut slot, &path)?;
        let old = slot
            .job
            .as_ref()
            .filter(|j| j.job_id == job_id && j.attempt_id == attempt_id)
            .ok_or("trainingStale")?;
        if Controller::blocked(&slot) {
            return Err("trainingRecheckRequired".into());
        }
        if old.phase == Phase::Paused && !pause && slot.active.is_none() {
            let mut ended = old.clone();
            ended.advance(Phase::Stopped);
            ended.checkpoint_receipt_sha256 = None;
            ended.state_sha256 = None;
            let dir = open_root(&path, false)?.ok_or_else(fail)?;
            let _claim = claim(&dir)?;
            if let Err(error) = write_record(&dir, Some(old), &ended) {
                if error != "trainingStale" {
                    slot.safe_recheck_predecessor = Some(Some(old.clone()));
                    slot.uncertain = Some(ended);
                }
                return Err(error);
            }
            slot.persisted = Some(ended.clone());
            slot.job = Some(ended.clone());
            slot.plan = None;
            return Ok(ended);
        }
        let active = slot
            .active
            .as_ref()
            .filter(|a| a.view.same_channel(&ticket.closed) && !*a.view.borrow())
            .ok_or("trainingStale")?;
        if pause {
            if !matches!(old.phase, Phase::Loading | Phase::Training | Phase::Pausing) {
                return Err("trainingStale".into());
            }
            if !active.control.request_pause() {
                return Err("trainingPauseNotAccepted".into());
            }
        } else {
            if !active.control.request_stop() {
                return Err("trainingStopNotAccepted".into());
            }
            active.dataset_stop.store(true, Ordering::Release);
        }
        let job = slot.job.as_mut().expect("checked attempt");
        if job.phase != Phase::Stopping {
            job.advance(if pause {
                Phase::Pausing
            } else {
                Phase::Stopping
            });
        }
        Ok(job.clone())
    }
    pub(super) async fn setup_review(
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<serde_json::Value, String> {
        use rusty_stack_desktop_engine::training_setup::{review_setup, SetupState};
        supported(&workbench)?;
        let ticket = inference.hub.ticket()?;
        let activity = inference.hub.activity_for(&ticket, &workbench.operation)?;
        let path = root(&app)?;
        let id = inference.training_setup.begin(&ticket)?;
        let close = ticket.closed.clone();
        let result = tauri::async_runtime::spawn_blocking(move || {
            let _activity = activity;
            let _root = open_root(&path, true)?.ok_or_else(fail)?;
            review_setup(&path, || *close.borrow()).map_err(|_| fail())
        })
        .await
        .map_err(|_| fail())??;
        let facts = serde_json::to_value(result.facts()).map_err(|_| fail())?;
        let can_prepare = matches!(result.facts().state, SetupState::CanPrepare);
        inference
            .training_setup
            .complete(&ticket, &id, can_prepare.then_some(result))?;
        Ok(serde_json::json!({"id":if can_prepare {Some(id)}else{None},"facts":facts}))
    }
    pub(super) async fn setup_prepare(
        id: String,
        events: Channel<serde_json::Value>,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<&'static str, String> {
        use super::super::scoped_setup::CancelWhenDropped;
        use rusty_stack_desktop_engine::training_setup::{SetupError, SetupOutcome};
        supported(&workbench)?;
        let ticket = inference.hub.ticket()?;
        let activity = inference.hub.activity_for(&ticket, &workbench.operation)?;
        let Some((lease, review)) = inference.training_setup.take(&ticket, &id)? else {
            return Ok("stopped");
        };
        let _cancel = CancelWhenDropped(lease.cancel.clone());
        let close = ticket.closed.clone();
        let result = tauri::async_runtime::spawn_blocking(move || {
            let mut guard = CleanupGuard(Some(activity));
            let canceled = || *close.borrow() || lease.cancel.load(Ordering::Acquire);
            let result = review.prepare(canceled, |progress| {
                if serde_json::to_value(progress)
                    .ok()
                    .is_none_or(|value| events.send(value).is_err())
                {
                    lease.cancel.store(true, Ordering::Release);
                }
            });
            if !matches!(&result, Err(SetupError::CleanupUncertain)) {
                drop(guard.0.take());
            }
            result
        })
        .await
        .map_err(|_| fail())?;
        match result {
            Ok(SetupOutcome::Prepared) => Ok("prepared"),
            Ok(SetupOutcome::PublishedUnverified) => Ok("publishedUnverified"),
            Ok(SetupOutcome::Stopped) | Err(SetupError::Canceled) => Ok("stopped"),
            Err(SetupError::CleanupUncertain) => Err("trainingCleanupUncertain".into()),
            Err(_) => Err("trainingSetupFailed".into()),
        }
    }
    pub(super) fn setup_control(
        id: String,
        discard: bool,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> bool {
        if supported(&workbench).is_err() {
            return false;
        }
        inference.hub.ticket().is_ok_and(|ticket| {
            if discard {
                inference.training_setup.discard(&ticket, &id)
            } else {
                inference.training_setup.cancel(&ticket, &id)
            }
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::{
            fs,
            os::unix::fs::{symlink, PermissionsExt},
        };

        fn sample() -> JobSnapshot {
            JobSnapshot {
                job_id: "a".repeat(32),
                attempt_id: "b".repeat(32),
                revision: 3,
                phase: Phase::Paused,
                steps: 4,
                step: 2,
                dataset: DatasetFacts {
                    schema: "rusty-training-text-jsonl/v1".into(),
                    bytes: 80,
                    records: 4,
                    longest_line_bytes: 20,
                    sha256: "c".repeat(64),
                },
                loss: Some(1.25),
                tokens: Some(16),
                checkpoint_receipt_sha256: Some("d".repeat(64)),
                state_sha256: Some("e".repeat(64)),
                result_receipt_sha256: None,
                adapter_sha256: None,
                error: None,
                prior_pause: None,
            }
        }
        #[test]
        fn persistent_pause_receipt_is_exact_and_rejects_malformed_states() {
            let expected = sample();
            assert!(expected.valid());
            let dir = tempfile::tempdir().unwrap();
            fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
            let held = File::open(dir.path()).unwrap();
            let _claim = claim(&held).unwrap();
            write_record(&held, None, &expected).unwrap();
            assert_eq!(read_record(&held).unwrap(), Some(expected.clone()));
            let mut wrong = expected.clone();
            wrong.step = wrong.steps;
            assert!(!wrong.valid());
            assert!(write_record(&held, Some(&expected), &wrong).is_err());
            assert_eq!(read_record(&held).unwrap(), Some(expected.clone()));
            let mut ended = expected.clone();
            ended.advance(Phase::Stopped);
            ended.checkpoint_receipt_sha256 = None;
            ended.state_sha256 = None;
            write_record(&held, Some(&expected), &ended).unwrap();
            assert_eq!(read_record(&held).unwrap(), Some(ended));
        }
        #[test]
        fn record_claim_cas_and_exact_prior_receipt() {
            let dir = tempfile::tempdir().unwrap();
            fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
            let held = File::open(dir.path()).unwrap();
            let lock = claim(&held).unwrap();
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["claim_child", "--nocapture"])
                .env("TRAINING_TEST_LOCK_PATH", dir.path())
                .status()
                .unwrap();
            assert!(child.success());
            assert!(matches!(claim(&held), Err(e) if e=="trainingBusy"));
            let old = sample();
            write_record(&held, None, &old).unwrap();
            let mut next = old.clone();
            next.advance(Phase::Stopped);
            next.checkpoint_receipt_sha256 = None;
            next.state_sha256 = None;
            assert!(write_record(&held, None, &next).is_err());
            assert_eq!(read_record(&held).unwrap(), Some(old.clone()));
            write_record(&held, Some(&old), &next).unwrap();
            assert!(write_record(&held, Some(&old), &old).is_err());
            assert_eq!(read_record(&held).unwrap(), Some(next));
            drop(lock);
            assert!(claim(&held).is_ok());
        }
        #[test]
        fn claim_child() {
            if let Some(path) = std::env::var_os("TRAINING_TEST_LOCK_PATH") {
                let held = File::open(path).unwrap();
                assert!(matches!(claim(&held), Err(e) if e=="trainingBusy"));
            }
        }
        #[test]
        fn record_does_not_follow_a_symlink_or_replace_hardlinked_file() {
            let dir = tempfile::tempdir().unwrap();
            fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
            let held = File::open(dir.path()).unwrap();
            let other = dir.path().join("other");
            fs::write(&other, b"unchanged").unwrap();
            let pointer = dir.path().join(RECORD);
            symlink(&other, &pointer).unwrap();
            assert!(read_record(&held).is_err());
            assert!(write_record(&held, None, &sample()).is_err());
            fs::remove_file(&pointer).unwrap();
            fs::hard_link(&other, &pointer).unwrap();
            assert!(read_record(&held).is_err());
            assert!(write_record(&held, None, &sample()).is_err());
            assert_eq!(fs::read(other).unwrap(), b"unchanged");
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) use linux::Controller;

#[tauri::command]
pub(crate) async fn training_run_status(
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Status, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::status(app, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (app, workbench, inference);
        Ok(Status {
            availability: "unsupported",
            job: None,
        })
    }
}
#[tauri::command]
pub(crate) fn training_run_review(
    dataset_id: String,
    steps: u32,
    resume_job_id: Option<String>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<ReviewReceipt, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::review(dataset_id, steps, resume_job_id, app, workbench, inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (dataset_id, steps, resume_job_id, app, workbench, inference);
        Err("trainingUnsupported".into())
    }
}
#[tauri::command]
pub(crate) async fn training_run_start(
    id: String,
    events: Channel<JobSnapshot>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<JobSnapshot, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::start(id, events, app, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, events, app, workbench, inference);
        Err("trainingUnsupported".into())
    }
}
#[tauri::command]
pub(crate) fn training_run_discard(
    id: String,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::discard(id, workbench, inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, workbench, inference);
        false
    }
}
#[tauri::command]
pub(crate) fn training_run_pause(
    job_id: String,
    attempt_id: String,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<JobSnapshot, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::control(job_id, attempt_id, true, app, workbench, inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (job_id, attempt_id, app, workbench, inference);
        Err("trainingUnsupported".into())
    }
}
#[tauri::command]
pub(crate) fn training_run_stop(
    job_id: String,
    attempt_id: String,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<JobSnapshot, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::control(job_id, attempt_id, false, app, workbench, inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (job_id, attempt_id, app, workbench, inference);
        Err("trainingUnsupported".into())
    }
}

#[tauri::command]
pub(crate) async fn training_setup_review(
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<serde_json::Value, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::setup_review(app, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (app, workbench, inference);
        Err("trainingUnsupported".into())
    }
}
#[tauri::command]
pub(crate) async fn training_setup_prepare(
    id: String,
    events: Channel<serde_json::Value>,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<&'static str, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::setup_prepare(id, events, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, events, workbench, inference);
        Err("trainingUnsupported".into())
    }
}
#[tauri::command]
pub(crate) fn training_setup_cancel(
    id: String,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::setup_control(id, false, workbench, inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, workbench, inference);
        false
    }
}
#[tauri::command]
pub(crate) fn training_setup_discard(
    id: String,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::setup_control(id, true, workbench, inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, workbench, inference);
        false
    }
}
