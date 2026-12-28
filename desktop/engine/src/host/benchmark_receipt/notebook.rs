//! Local notebook of CLI-reported outcomes, deliberately not verified
//! benchmark history. Only a completed typed native observation can append.
//! No raw transcript, runtime/host identity, file paths or profile authority.
use super::{HostBenchmarkObservation, Metrics, Outcome, Reading, Rejection, Scope, MAX_SAFE};
use crate::{
    host::{Host, HostCheckReport},
    workstation_plan::{Benchmark, HostActionTarget},
};
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::Semaphore;

const CAPACITY: usize = 128;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PAGE: usize = 8;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SCAN_LIMIT: usize = 256;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const RECORD_BYTES: u64 = 8 * 1024;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const DIRECTORY: &str = "cli-reported-observations-v1";

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum NotebookStorage {
    Saved,
    Full,
    NotSaved,
    PublicationUnconfirmed,
    UnsupportedTarget,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
enum NativeScope {
    Linux,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
enum DirectTransport {
    BridgeCompleted,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
enum UnverifiedIdentity {
    Unverified,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
enum UnconfirmedCleanup {
    Unconfirmed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
enum UnusableReason {
    OutputTruncated,
    ExitContract,
    MalformedJson,
    OuterContract,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct NumericDevice {
    index: u64,
    memory_gb: Option<f64>,
    compute_units: Option<u64>,
}

// No duration for inventory, unavailable, or unsuccessful receipts. The
// only time/rate values admitted are those in a valid fixed performance case.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(
    tag = "status",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum ArchivedOutcome {
    Unusable {
        reason: UnusableReason,
    },
    Unavailable,
    Failed,
    RuntimeUnavailable,
    Inventory {
        probe_reported: bool,
        devices: Vec<NumericDevice>,
    },
    Memory {
        duration_ms: u64,
        peak: f64,
        samples: [f64; 4],
    },
    Matmul {
        duration_ms: u64,
        peak: f64,
        samples: [f64; 3],
        bf16: Option<f64>,
        fp32: f64,
    },
    Gemm {
        duration_ms: u64,
        peak: f64,
        samples: [f64; 3],
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NotebookRecord {
    version: u8,
    archive_id: String,
    recorded_ms: u64,
    benchmark: Benchmark,
    source_scope: NativeScope,
    transport: DirectTransport,
    cli_identity: UnverifiedIdentity,
    worker_cleanup: UnconfirmedCleanup,
    output_truncated: bool,
    diagnostics_truncated: bool,
    outcome: ArchivedOutcome,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NotebookRequest {
    pub before: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NotebookPage {
    pub records: Vec<NotebookRecord>,
    pub before: Option<String>,
    pub stored_records: usize,
    pub excluded_records: usize,
    pub capacity: usize,
}

impl Default for NotebookPage {
    fn default() -> Self {
        Self {
            records: Vec::new(),
            before: None,
            stored_records: 0,
            excluded_records: 0,
            capacity: CAPACITY,
        }
    }
}

#[derive(Clone)]
pub struct BenchmarkNotebook {
    path: PathBuf,
    reader: Arc<Semaphore>,
    writer: Arc<Semaphore>,
}

impl BenchmarkNotebook {
    pub fn supported(host: Host) -> bool {
        cfg!(all(target_os = "linux", target_arch = "x86_64")) && host == Host::Linux
    }
    /// Construct only from the native app-local data directory, not an IPC
    /// argument. No filesystem access on construction.
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            reader: Arc::new(Semaphore::new(1)),
            writer: Arc::new(Semaphore::new(1)),
        }
    }

    pub async fn save_terminal(&self, host: Host, report: &HostCheckReport) -> NotebookStorage {
        if !Self::supported(host) || !matches!(&report.target, HostActionTarget::Linux {}) {
            return NotebookStorage::UnsupportedTarget;
        }
        let Some(observation) = report.benchmark_observation.as_ref() else {
            return NotebookStorage::NotSaved;
        };
        if !matches!(observation.source_scope, Scope::Linux)
            || observation.exit_code != report.report.exit_code
            || observation.output_truncated != report.report.output_truncated
            || observation.diagnostics_truncated != report.report.diagnostics_truncated
        {
            return NotebookStorage::NotSaved;
        }
        let Some(record) = new_record(observation) else {
            return NotebookStorage::NotSaved;
        };
        let path = self.path.clone();
        self.publish(move || save_record(&path, &record)).await
    }

    async fn publish(
        &self,
        work: impl FnOnce() -> NotebookStorage + Send + 'static,
    ) -> NotebookStorage {
        // The terminal bridge has completed. Hold a separate, owned notebook
        // writer lease until blocking publication ends, even if its IPC future
        // disappears. This is NOT ownership of the host process/check permit.
        let Ok(permit) = self.writer.clone().try_acquire_owned() else {
            return NotebookStorage::NotSaved;
        };
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            work()
        })
        .await
        .unwrap_or(NotebookStorage::PublicationUnconfirmed)
    }

    pub async fn page(&self, host: Host, request: NotebookRequest) -> Result<NotebookPage, String> {
        if !Self::supported(host) {
            return Err("CLI-reported observations are unavailable on this target.".into());
        }
        if request
            .before
            .as_ref()
            .is_some_and(|id| archive_time(id).is_none())
        {
            return Err("Choose an observation notebook page from this app.".into());
        }
        let permit = self
            .reader
            .clone()
            .try_acquire_owned()
            .map_err(|_| "An observation notebook read is still finishing.")?;
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            read_page(&path, &request)
        })
        .await
        .map_err(|_| "The observation notebook could not be read.")?
    }
}

fn archive_time(id: &str) -> Option<u64> {
    let (time, random) = id.strip_prefix("cli-observation-")?.split_once('-')?;
    if time.len() != 20
        || !time.bytes().all(|b| b.is_ascii_digit())
        || random.len() != 32
        || !random
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return None;
    }
    let t = time.parse::<u64>().ok()?;
    (t <= 8_640_000_000_000_000).then_some(t)
}

fn new_record(observation: &HostBenchmarkObservation) -> Option<NotebookRecord> {
    use std::{
        fmt::Write as _,
        time::{SystemTime, UNIX_EPOCH},
    };
    if !matches!(observation.source_scope, Scope::Linux) {
        return None;
    }
    let recorded_ms = u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()?
            .as_millis(),
    )
    .ok()?;
    let mut random = [0; 16];
    getrandom::fill(&mut random).ok()?;
    let mut archive_id = format!("cli-observation-{recorded_ms:020}-");
    for b in random {
        write!(archive_id, "{b:02x}").ok()?;
    }
    let outcome = match &observation.outcome {
        Outcome::Unusable { reason } => ArchivedOutcome::Unusable {
            reason: match reason {
                Rejection::OutputTruncated => UnusableReason::OutputTruncated,
                Rejection::ExitContract => UnusableReason::ExitContract,
                Rejection::MalformedJson => UnusableReason::MalformedJson,
                Rejection::OuterContract => UnusableReason::OuterContract,
            },
        },
        Outcome::Receipt {
            reported_success,
            duration_ms,
            metrics,
        } => match metrics {
            Metrics::Unavailable if *reported_success => ArchivedOutcome::Unavailable,
            Metrics::Failed if !*reported_success => ArchivedOutcome::Failed,
            Metrics::RuntimeUnavailable if !*reported_success => {
                ArchivedOutcome::RuntimeUnavailable
            }
            Metrics::Inventory {
                probe_reported,
                devices,
            } if *reported_success => ArchivedOutcome::Inventory {
                probe_reported: *probe_reported,
                devices: devices
                    .iter()
                    .map(|d| NumericDevice {
                        index: d.index,
                        memory_gb: d.memory_gb,
                        compute_units: d.compute_units,
                    })
                    .collect(),
            },
            Metrics::Measured { reading } if *reported_success => match reading {
                Reading::Memory { peak, samples } => ArchivedOutcome::Memory {
                    duration_ms: *duration_ms,
                    peak: *peak,
                    samples: *samples,
                },
                Reading::Matmul {
                    peak,
                    samples,
                    bf16,
                    fp32,
                } => ArchivedOutcome::Matmul {
                    duration_ms: *duration_ms,
                    peak: *peak,
                    samples: *samples,
                    bf16: *bf16,
                    fp32: *fp32,
                },
                Reading::Gemm { peak, samples } => ArchivedOutcome::Gemm {
                    duration_ms: *duration_ms,
                    peak: *peak,
                    samples: *samples,
                },
            },
            _ => return None,
        },
    };
    let row = NotebookRecord {
        version: 1,
        archive_id,
        recorded_ms,
        benchmark: observation.benchmark,
        source_scope: NativeScope::Linux,
        transport: DirectTransport::BridgeCompleted,
        cli_identity: UnverifiedIdentity::Unverified,
        worker_cleanup: UnconfirmedCleanup::Unconfirmed,
        output_truncated: observation.output_truncated,
        diagnostics_truncated: observation.diagnostics_truncated,
        outcome,
    };
    validate(&row, &row.archive_id).then_some(row)
}

fn finite_rate(n: f64) -> bool {
    n.is_finite() && n > 0.0 && n <= MAX_SAFE as f64
}
fn sample_set<const N: usize>(duration: u64, peak: f64, samples: &[f64; N]) -> bool {
    duration <= MAX_SAFE
        && finite_rate(peak)
        && samples.iter().copied().all(finite_rate)
        && samples.iter().copied().fold(0.0_f64, f64::max) == peak
}
fn validate(row: &NotebookRecord, key: &str) -> bool {
    if row.version != 1 || row.archive_id != key || archive_time(key) != Some(row.recorded_ms) {
        return false;
    }
    if row.output_truncated
        && !matches!(
            &row.outcome,
            ArchivedOutcome::Unusable {
                reason: UnusableReason::OutputTruncated
            }
        )
    {
        return false;
    }
    match &row.outcome {
        ArchivedOutcome::Unusable { .. }
        | ArchivedOutcome::Unavailable
        | ArchivedOutcome::Failed
        | ArchivedOutcome::RuntimeUnavailable => true,
        ArchivedOutcome::Inventory { devices, .. } => {
            let mut seen = std::collections::HashSet::new();
            matches!(row.benchmark, Benchmark::GpuCapability)
                && devices.len() <= 64
                && devices.iter().all(|d| {
                    d.index <= MAX_SAFE
                        && seen.insert(d.index)
                        && d.memory_gb.is_none_or(finite_rate)
                        && d.compute_units.is_none_or(|n| n > 0 && n <= MAX_SAFE)
                })
        }
        ArchivedOutcome::Memory {
            duration_ms,
            peak,
            samples,
        } => {
            matches!(row.benchmark, Benchmark::MemoryBandwidth)
                && sample_set(*duration_ms, *peak, samples)
        }
        ArchivedOutcome::Matmul {
            duration_ms,
            peak,
            samples,
            bf16,
            fp32,
        } => {
            matches!(row.benchmark, Benchmark::TensorCore)
                && sample_set(*duration_ms, *peak, samples)
                && bf16.is_none_or(finite_rate)
                && finite_rate(*fp32)
        }
        ArchivedOutcome::Gemm {
            duration_ms,
            peak,
            samples,
        } => matches!(row.benchmark, Benchmark::Gemm) && sample_set(*duration_ms, *peak, samples),
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod native {
    use super::super::UniqueJson;
    use super::*;
    use crate::model_store::storage;
    use std::{
        fs::{self, File, OpenOptions},
        io::{Read, Write},
        os::{
            fd::AsRawFd,
            unix::fs::{MetadataExt, OpenOptionsExt},
        },
        path::{Component, Path},
    };

    fn message() -> String {
        "The app-owned observation notebook could not be safely accessed.".into()
    }
    type Result<T> = std::result::Result<T, String>;

    fn owned(meta: &fs::Metadata, private: bool) -> bool {
        // SAFETY: read-only effective UID lookup.
        meta.uid() == unsafe { libc::geteuid() }
            && if private {
                meta.mode() & 0o077 == 0
            } else {
                meta.mode() & 0o022 == 0
            }
    }
    fn identity(meta: &fs::Metadata) -> (u64, u64) {
        (meta.dev(), meta.ino())
    }
    fn regular(meta: &fs::Metadata) -> bool {
        meta.is_file() && owned(meta, true) && meta.nlink() == 1
    }
    fn same_regular(file: &File, path: &Path) -> bool {
        file.metadata()
            .ok()
            .zip(fs::symlink_metadata(path).ok())
            .is_some_and(|(a, b)| regular(&a) && regular(&b) && identity(&a) == identity(&b))
    }

    struct Held {
        original: PathBuf,
        anchor: PathBuf,
        file: File,
        identity: (u64, u64),
        private: bool,
    }
    impl Held {
        fn open(original: &Path, anchored: &Path, private: bool) -> Result<Self> {
            let before = fs::symlink_metadata(anchored).map_err(|_| message())?;
            if !before.is_dir() || !owned(&before, private) {
                return Err(message());
            }
            let file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(anchored)
                .map_err(|_| message())?;
            let meta = file.metadata().map_err(|_| message())?;
            if !meta.is_dir() || !owned(&meta, private) || identity(&meta) != identity(&before) {
                return Err(message());
            }
            let result = Self {
                original: original.to_owned(),
                anchor: PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd())),
                file,
                identity: identity(&meta),
                private,
            };
            if !result.current() {
                return Err(message());
            }
            Ok(result)
        }
        fn current(&self) -> bool {
            storage::validate_dir_chain(&self.original).is_ok()
                && fs::symlink_metadata(&self.original).is_ok_and(|m| {
                    m.is_dir() && owned(&m, self.private) && identity(&m) == self.identity
                })
        }
    }

    struct Roots {
        parent: Held,
        app: Held,
        notebook: Held,
    }
    impl Roots {
        fn current(&self) -> bool {
            self.parent.current() && self.app.current() && self.notebook.current()
        }
        fn sync(&self) -> bool {
            self.notebook.file.sync_all().is_ok()
                && self.app.file.sync_all().is_ok()
                && self.parent.file.sync_all().is_ok()
        }
    }

    fn locate(path: &Path, create: bool) -> Result<Option<Roots>> {
        if !path.is_absolute()
            || path
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
        {
            return Err(message());
        }
        let parent = path.parent().ok_or_else(message)?;
        // Never create missing external ancestors. Reads on an absent chain
        // return empty without even a lock file. Redirects are not absence.
        let mut ancestors = parent.ancestors().collect::<Vec<_>>();
        ancestors.reverse();
        for ancestor in ancestors {
            if !storage::dir_present(ancestor).map_err(|_| message())? {
                return if create { Err(message()) } else { Ok(None) };
            }
        }
        let parent = Held::open(parent, parent, false)?;
        let app_at = parent.anchor.join(path.file_name().ok_or_else(message)?);
        if !storage::dir_present(&app_at).map_err(|_| message())? {
            if !create {
                return Ok(None);
            }
            if !parent.current() {
                return Err(message());
            }
            storage::owned_dir(&app_at).map_err(|_| message())?;
        }
        let app = Held::open(path, &app_at, false)?;
        let root = path.join(DIRECTORY);
        let root_at = app.anchor.join(DIRECTORY);
        if !storage::dir_present(&root_at).map_err(|_| message())? {
            if !create {
                return Ok(None);
            }
            if !parent.current() || !app.current() {
                return Err(message());
            }
            storage::owned_dir(&root_at).map_err(|_| message())?;
        }
        let notebook = Held::open(&root, &root_at, true)?;
        let roots = Roots {
            parent,
            app,
            notebook,
        };
        if !roots.current() {
            return Err(message());
        }
        Ok(Some(roots))
    }

    struct Lease(File);
    impl Drop for Lease {
        fn drop(&mut self) {
            let _ = self.0.unlock();
        }
    }

    fn keys(root: &Path) -> Result<Vec<String>> {
        let mut names = Vec::new();
        for (i, entry) in fs::read_dir(root).map_err(|_| message())?.enumerate() {
            if i >= SCAN_LIMIT {
                return Err("The observation notebook contains too many entries.".into());
            }
            let name = entry.map_err(|_| message())?.file_name();
            if let Some(id) = name
                .to_str()
                .and_then(|s| s.strip_suffix(".json"))
                .filter(|s| archive_time(s).is_some())
            {
                names.push(id.to_owned());
            }
        }
        names.sort_unstable_by(|a, b| b.cmp(a));
        Ok(names)
    }

    pub(super) fn save_record(path: &Path, row: &NotebookRecord) -> NotebookStorage {
        save_with_sync(path, row, Roots::sync)
    }
    fn save_with_sync(
        path: &Path,
        row: &NotebookRecord,
        sync: impl FnOnce(&Roots) -> bool,
    ) -> NotebookStorage {
        if !validate(row, &row.archive_id) {
            return NotebookStorage::NotSaved;
        }
        let Ok(bytes) = serde_json::to_vec(row) else {
            return NotebookStorage::NotSaved;
        };
        if bytes.len() as u64 > RECORD_BYTES {
            return NotebookStorage::NotSaved;
        }
        let Ok(Some(roots)) = locate(path, true) else {
            return NotebookStorage::NotSaved;
        };
        let lock_at = roots.notebook.anchor.join(".notebook.lock");
        let Ok(lock) = storage::regular_open(&lock_at, true, true) else {
            return NotebookStorage::NotSaved;
        };
        if lock.try_lock().is_err() {
            return NotebookStorage::NotSaved;
        }
        let lease = Lease(lock);
        let current = || roots.current() && same_regular(&lease.0, &lock_at);
        if !current() {
            return NotebookStorage::NotSaved;
        }
        let Ok(existing) = keys(&roots.notebook.anchor) else {
            return NotebookStorage::NotSaved;
        };
        if existing.len() >= CAPACITY {
            return NotebookStorage::Full;
        }
        if existing.iter().any(|id| id == &row.archive_id) {
            return NotebookStorage::NotSaved;
        }
        let Ok(mut temporary) = tempfile::Builder::new()
            .prefix(".pending-")
            .tempfile_in(&roots.notebook.anchor)
        else {
            return NotebookStorage::NotSaved;
        };
        if temporary
            .write_all(&bytes)
            .and_then(|()| temporary.as_file().sync_all())
            .is_err()
            || !current()
            || !same_regular(temporary.as_file(), temporary.path())
        {
            return NotebookStorage::NotSaved;
        }
        let destination = roots
            .notebook
            .anchor
            .join(format!("{}.json", row.archive_id));
        let published = match temporary.persist_noclobber(&destination) {
            Ok(file) => file,
            Err(_) => {
                return if current()
                    && fs::symlink_metadata(&destination)
                        .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
                {
                    NotebookStorage::NotSaved
                } else {
                    NotebookStorage::PublicationUnconfirmed
                }
            }
        };
        let Ok(published_meta) = published.metadata() else {
            return NotebookStorage::PublicationUnconfirmed;
        };
        let published_stamp = stamp(&published_meta);
        if published_meta.len() != bytes.len() as u64
            || !same_regular(&published, &destination)
            || !sync(&roots)
            || !current()
            || !same_regular(&published, &destination)
            || !published
                .metadata()
                .is_ok_and(|meta| stamp(&meta) == published_stamp)
        {
            return NotebookStorage::PublicationUnconfirmed;
        }
        NotebookStorage::Saved
    }

    fn stamp(m: &fs::Metadata) -> (u64, u64, u64, i64, i64, i64, i64) {
        (
            m.dev(),
            m.ino(),
            m.len(),
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec(),
        )
    }

    fn read_record(root: &Path, key: &str) -> Option<NotebookRecord> {
        let path = root.join(format!("{key}.json"));
        let mut file = storage::regular_open(&path, false, false).ok()?;
        if !same_regular(&file, &path) {
            return None;
        }
        let before = file.metadata().ok()?;
        if before.len() > RECORD_BYTES {
            return None;
        }
        let mut bytes = Vec::new();
        Read::by_ref(&mut file)
            .take(RECORD_BYTES + 1)
            .read_to_end(&mut bytes)
            .ok()?;
        if bytes.len() as u64 > RECORD_BYTES
            || !same_regular(&file, &path)
            || stamp(&file.metadata().ok()?) != stamp(&before)
        {
            return None;
        }
        // Closed typed archive schema, including duplicates and optional/null
        // shape. Compare against its own canonical serialized fields so an
        // unknown or omitted nested key cannot be silently accepted.
        let UniqueJson(value): UniqueJson = serde_json::from_slice(&bytes).ok()?;
        let row: NotebookRecord = serde_json::from_value(value.clone()).ok()?;
        (serde_json::to_value(&row).ok()? == value
            && validate(&row, key)
            && same_regular(&file, &path)
            && stamp(&file.metadata().ok()?) == stamp(&before))
        .then_some(row)
    }

    pub(super) fn read_page(path: &Path, request: &NotebookRequest) -> Result<NotebookPage> {
        let mut page = NotebookPage::default();
        let Some(roots) = locate(path, false)? else {
            return Ok(page);
        };
        let mut names = keys(&roots.notebook.anchor)?;
        page.stored_records = names.len();
        names.retain(|id| request.before.as_ref().is_none_or(|before| id < before));
        let count = names.len().min(PAGE);
        for key in &names[..count] {
            if let Some(record) = read_record(&roots.notebook.anchor, key) {
                page.records.push(record);
            } else {
                page.excluded_records += 1;
            }
        }
        if names.len() > count {
            page.before = names.get(count - 1).cloned();
        }
        if !roots.current() {
            return Err(message());
        }
        Ok(page)
    }

    #[cfg(test)]
    mod tests;
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use native::{read_page, save_record};
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn save_record(_: &std::path::Path, _: &NotebookRecord) -> NotebookStorage {
    NotebookStorage::UnsupportedTarget
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn read_page(_: &std::path::Path, _: &NotebookRequest) -> Result<NotebookPage, String> {
    Err("CLI-reported observations are unavailable on this target.".into())
}
