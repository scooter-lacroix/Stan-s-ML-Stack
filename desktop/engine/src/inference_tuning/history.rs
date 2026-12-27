//! Durable, local, read-only copies of reports returned by the native tuning
//! authority. Archive identities are never run/review IDs; reading a receipt
//! cannot change an active profile, select a model, or launch a worker.
use super::{MeasuredAdvisory, RunReport};
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::Semaphore;

const CAPACITY: usize = 128;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PAGE: usize = 8;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const RECORD_BYTES: u64 = 32 * 1024;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SCAN_ENTRIES: usize = 256;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const DIRECTORY: &str = "local-benchmarks-v1";

#[derive(Clone)]
pub struct History {
    path: PathBuf,
    reader: Arc<Semaphore>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum HistoryStorage {
    Saved,
    Full,
    NotSaved,
    PublicationUnconfirmed,
}

/// Additive live-only receipts. Neither history publication nor advisory is
/// authority to apply a profile. The archived RunReport schema is unchanged.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryResult {
    #[serde(flatten)]
    report: RunReport,
    history_storage: HistoryStorage,
    cleanup_confirmed: bool,
    measured_advisory: MeasuredAdvisory,
}

impl HistoryResult {
    /// Call only after the owned-run cleanup is actually checked. Storage
    /// success/failure is independent of that cleanup and the recommendation.
    pub fn after_cleanup(
        report: RunReport,
        history_storage: HistoryStorage,
        cleanup_confirmed: bool,
    ) -> Self {
        let measured_advisory = MeasuredAdvisory::for_live_report(&report, cleanup_confirmed);
        Self {
            report,
            history_storage,
            cleanup_confirmed,
            measured_advisory,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HistoricalRun {
    pub version: u8,
    pub archive_id: String,
    pub recorded_ms: u64,
    pub cleanup_confirmed: bool,
    pub report: RunReport,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HistoryRequest {
    pub before: Option<String>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryPage {
    pub reports: Vec<HistoricalRun>,
    pub before: Option<String>,
    pub excluded_receipts: usize,
    pub stored_records: usize,
    pub capacity: usize,
}

impl Default for HistoryPage {
    fn default() -> Self {
        Self {
            reports: Vec::new(),
            before: None,
            excluded_receipts: 0,
            stored_records: 0,
            capacity: CAPACITY,
        }
    }
}

impl History {
    /// Only the app's native OS-specific data directory, never an IPC path.
    pub fn new(app_data: PathBuf) -> Self {
        Self {
            path: app_data,
            reader: Arc::new(Semaphore::new(1)),
        }
    }

    /// The caller has finished draining the worker. Uncertain cleanup is
    /// recorded independently; an archive write never changes run evidence.
    pub async fn save(&self, report: &RunReport, cleanup_confirmed: bool) -> HistoryStorage {
        let path = self.path.clone();
        let report = report.clone();
        tokio::task::spawn_blocking(move || save_at(path, report, cleanup_confirmed))
            .await
            .unwrap_or(HistoryStorage::PublicationUnconfirmed)
    }

    pub async fn page_while(
        &self,
        request: HistoryRequest,
        current: impl Fn() -> bool + Send + 'static,
    ) -> Result<HistoryPage, String> {
        if request
            .before
            .as_ref()
            .is_some_and(|id| archive_time(id).is_none())
        {
            return Err("Choose a local benchmark history page from this app.".into());
        }
        check_view(&current)?;
        let permit = self.reader.clone().try_acquire_owned().map_err(|_| {
            "A previous benchmark history read is still finishing. Try again shortly."
        })?;
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            read_page(path, &request, &current)
        })
        .await
        .map_err(|_| "The local benchmark history could not be read.".to_owned())?
    }
}

fn check_view(current: &dyn Fn() -> bool) -> Result<(), String> {
    if current() {
        Ok(())
    } else {
        Err("The local benchmark history view closed before its read finished.".into())
    }
}

fn digest(value: &str, n: usize) -> bool {
    value.len() == n
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn archive_time(id: &str) -> Option<u64> {
    let rest = id.strip_prefix("benchmark-")?;
    let (time, random) = rest.split_once('-')?;
    if time.len() != 20 || !time.bytes().all(|b| b.is_ascii_digit()) || !digest(random, 32) {
        return None;
    }
    let ms = time.parse::<u64>().ok()?;
    (ms <= 8_640_000_000_000_000).then_some(ms)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod native {
    use super::*;
    use crate::inference_tuning::{
        contract::check_slot_context, runner, Backend, CaseStatus, Distribution, Reading,
        RunRequest, Search, Summary, Unavailable, Workload, REQUEST_SECONDS,
    };
    use crate::model_store::storage;
    use std::{
        fmt::Write as _,
        fs::{self, File, OpenOptions},
        io::{Read, Write},
        os::{
            fd::AsRawFd,
            unix::fs::{MetadataExt, OpenOptionsExt},
        },
        path::{Component, Path},
        time::{SystemTime, UNIX_EPOCH},
    };

    fn message() -> String {
        "The app-owned benchmark history directory could not be safely read.".into()
    }

    fn located(app_data: &Path, create: bool) -> Result<Option<PathBuf>, String> {
        if !app_data.is_absolute()
            || app_data
                .components()
                .any(|p| matches!(p, Component::ParentDir | Component::CurDir))
        {
            return Err(message());
        }
        let root = app_data.join(DIRECTORY);
        if create {
            storage::prepare_app_data(app_data).map_err(|_| message())?;
            storage::owned_dir(&root).map_err(|_| message())?;
        } else {
            let mut chain = app_data.ancestors().collect::<Vec<_>>();
            chain.reverse();
            for ancestor in chain {
                if !storage::dir_present(ancestor).map_err(|_| message())? {
                    return Ok(None);
                }
            }
            storage::check_app_data(app_data).map_err(|_| message())?;
            if !storage::dir_present(&root).map_err(|_| message())? {
                return Ok(None);
            }
        }
        storage::validate_dir_chain(&root).map_err(|_| message())?;
        storage::private_dir(&root).map_err(|_| message())?;
        Ok(Some(root))
    }

    fn near(a: f64, b: f64) -> bool {
        a.is_finite() && b.is_finite() && (a - b).abs() <= a.abs().max(b.abs()).max(1.0) * 1e-12
    }

    fn distribution(a: Option<Distribution>, b: Option<Distribution>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.count == b.count
                    && near(a.min, b.min)
                    && near(a.median, b.median)
                    && near(a.max, b.max)
            }
            _ => false,
        }
    }

    fn summary_matches(a: &Summary, samples: &[Reading]) -> bool {
        let b = Summary::from_readings(samples);
        [
            (a.elapsed_ms, b.elapsed_ms),
            (a.first_output_ms, b.first_output_ms),
            (a.first_token_ms, b.first_token_ms),
            (a.request_tokens_per_second, b.request_tokens_per_second),
            (a.prefill_tokens_per_second, b.prefill_tokens_per_second),
            (a.decode_tokens_per_second, b.decode_tokens_per_second),
        ]
        .into_iter()
        .all(|(a, b)| distribution(a, b))
    }

    fn sample_valid(s: &Reading, workload: Workload) -> bool {
        let positive = |v: f64, cap: f64| v.is_finite() && v > 0.0 && v <= cap;
        (1..=workload.prompt_tokens).contains(&s.prompt_tokens)
            && (1..=workload.generate_tokens).contains(&s.generated_tokens)
            && positive(s.elapsed_ms, REQUEST_SECONDS as f64 * 1000.0)
            && s.first_output_ms.is_none_or(|v| positive(v, s.elapsed_ms))
            && s.first_token_ms.is_none_or(|v| positive(v, s.elapsed_ms))
            && positive(
                s.request_tokens_per_second,
                s.generated_tokens as f64 * 1_000_000.0,
            )
            && near(
                s.request_tokens_per_second,
                s.generated_tokens as f64 * 1000.0 / s.elapsed_ms,
            )
            && s.prefill_tokens_per_second
                .is_none_or(|v| positive(v, s.prompt_tokens as f64 * 1_000_000.0))
            && s.decode_tokens_per_second
                .is_none_or(|v| positive(v, s.generated_tokens as f64 * 1_000_000.0))
    }

    fn roster_matches(report: &RunReport) -> bool {
        let target = &report.target;
        let matches = |search| {
            runner::lay_out(
                &RunRequest {
                    target_id: target.id.clone(),
                    workload: report.workload,
                    search,
                },
                target,
            )
            .is_ok_and(|plans| {
                plans.len() == report.cases.len()
                    && plans.iter().zip(&report.cases).all(|(plan, actual)| {
                        plan.kind == actual.kind && plan.profile == actual.profile
                    })
            })
        };
        if report.cases.len() == 1 {
            return matches(Search::Baseline);
        }
        if !(3..=5).contains(&report.cases.len()) {
            return false;
        }
        target.parameters.iter().any(|option| {
            let alternatives = report.cases[1..report.cases.len() - 1]
                .iter()
                .map(|case| case.profile.value(option.parameter))
                .collect::<Option<Vec<_>>>();
            alternatives.is_some_and(|alternatives| {
                matches(Search::Sweep {
                    parameter: option.parameter,
                    alternatives,
                })
            })
        })
    }

    // No historical row can invent a later executed case after the native
    // loop stopped. Only an inter-case deadline/cancellation can independently
    // start or supersede a skipped suffix. A preparation or baseline failure
    // is represented as Failed/Cancelled in the first case, never Skipped.
    fn case_order_valid(report: &RunReport) -> bool {
        let mut skip = None;
        for (index, case) in report.cases.iter().enumerate() {
            if case.status == CaseStatus::Skipped {
                if index == 0
                    || case.reason.is_none()
                    || (skip != case.reason
                        && !matches!(
                            case.reason,
                            Some(Unavailable::Deadline | Unavailable::Cancelled)
                        ))
                {
                    return false;
                }
                skip = case.reason;
            } else {
                if skip.is_some() {
                    return false;
                }
                if runner::stops_cohort(index, case) {
                    skip = case.reason;
                }
            }
        }
        true
    }

    pub(super) fn validate(row: &HistoricalRun, key: &str) -> bool {
        row.version == 1
            && row.archive_id == key
            && archive_time(key) == Some(row.recorded_ms)
            && validate_report(&row.report)
    }

    pub(super) fn validate_report(report: &RunReport) -> bool {
        let target = &report.target;
        let run_number = report
            .id
            .strip_prefix("tuning-")
            .and_then(|s| s.parse::<u64>().ok());
        if !run_number.is_some_and(|n| n > 0 && report.id == format!("tuning-{n}"))
            || target.backend != Backend::LlamaCpp
            || !target
                .id
                .strip_prefix("native-")
                .is_some_and(|id| digest(id, 64))
            || !target.verified()
            // The verified GGUF context declaration is a positive signed
            // 32-bit value (the pinned owner rejects larger declarations).
            || target.model_training_context_tokens.is_some_and(|tokens| !(1..=i32::MAX as u32).contains(&tokens))
            || target.model_file_bytes > 9_007_199_254_740_991
            || !report.workload.valid(target)
            || !roster_matches(report)
            || !case_order_valid(report)
        {
            return false;
        }
        let baseline_slot = report
            .cases
            .first()
            .and_then(|c| c.effective_context_tokens);
        let matching = |entry: &super::super::CaseReport| {
            baseline_slot.is_some()
                && entry.effective_context_tokens == baseline_slot
                && entry.matching(report.workload)
        };
        let comparable_baseline = !report.cancelled
            && report.cases.first().is_some_and(matching)
            && report.cases.last().is_some_and(matching);

        report.cases.iter().all(|case| {
            let slot_ok = case.effective_context_tokens.is_some_and(|slot| {
                report.workload.fits_context(slot)
                    && target
                        .observed_slot_context_tokens
                        .is_none_or(|prior| prior == slot)
                    && check_slot_context(Some(slot), target.model_training_context_tokens).is_ok()
            });
            let shape = match case.status {
                CaseStatus::Completed => {
                    case.reason.is_none()
                        && slot_ok
                        && case.samples.len() == usize::from(report.workload.repeats)
                }
                CaseStatus::Cancelled => case.reason == Some(Unavailable::Cancelled),
                CaseStatus::Failed => {
                    case.reason.is_some() && case.reason != Some(Unavailable::Cancelled)
                }
                CaseStatus::Skipped => {
                    case.reason.is_some()
                        && case.samples.is_empty()
                        && case.effective_context_tokens.is_none()
                        && case.worker_peak_rss_bytes.is_none()
                }
            };
            shape
                && case.samples.len() <= usize::from(report.workload.repeats)
                && (case.effective_context_tokens.is_none() || slot_ok)
                && (case.samples.is_empty() || slot_ok)
                && case
                    .worker_peak_rss_bytes
                    .is_none_or(|bytes| bytes <= 9_007_199_254_740_991)
                && case
                    .samples
                    .iter()
                    .all(|s| sample_valid(s, report.workload))
                && summary_matches(&case.summary, &case.samples)
                && case.comparable == (comparable_baseline && matching(case))
        })
    }

    // The known app directory was checked root-first. Hold the exact
    // private directory inode and use only fixed child names beneath that
    // descriptor, so a concurrent pathname replacement cannot redirect
    // archive publication, locking, enumeration or reading.
    struct HeldDirectory {
        path: PathBuf,
        anchored: PathBuf,
        file: File,
        identity: (u64, u64),
    }
    impl HeldDirectory {
        fn open(path: PathBuf) -> Result<Self, String> {
            storage::validate_dir_chain(&path).map_err(|_| message())?;
            storage::private_dir(&path).map_err(|_| message())?;
            let before = fs::symlink_metadata(&path).map_err(|_| message())?;
            let file = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&path)
                .map_err(|_| message())?;
            let meta = file.metadata().map_err(|_| message())?;
            // SAFETY: read-only process UID observation, no pointer arguments.
            if !meta.is_dir()
                || meta.uid() != unsafe { libc::geteuid() }
                || meta.mode() & 0o077 != 0
                || (meta.dev(), meta.ino()) != (before.dev(), before.ino())
            {
                return Err(message());
            }
            let anchored = PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()));
            let held = Self {
                path,
                anchored,
                file,
                identity: (meta.dev(), meta.ino()),
            };
            if !held.current() {
                return Err(message());
            }
            Ok(held)
        }
        fn current(&self) -> bool {
            storage::validate_dir_chain(&self.path).is_ok()
                && storage::private_dir(&self.path).is_ok()
                && fs::symlink_metadata(&self.path)
                    .is_ok_and(|m| (m.dev(), m.ino()) == self.identity)
        }
    }

    #[cfg(test)]
    #[test]
    fn held_history_directory_refuses_a_replaced_path() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("app");
        let root = located(&path, true).unwrap().unwrap();
        let held = HeldDirectory::open(root.clone()).unwrap();
        let moved = path.join("moved");
        fs::rename(&root, &moved).unwrap();
        storage::owned_dir(&root).unwrap();
        assert!(!held.current());
        let identity = fs::metadata(&held.anchored).unwrap();
        let original = fs::symlink_metadata(&moved).unwrap();
        assert_eq!(
            (identity.dev(), identity.ino()),
            (original.dev(), original.ino())
        );
        assert_ne!(
            (identity.dev(), identity.ino()),
            (
                fs::symlink_metadata(&root).unwrap().dev(),
                fs::symlink_metadata(&root).unwrap().ino()
            )
        );
    }

    struct Lease(File);
    impl Drop for Lease {
        fn drop(&mut self) {
            let _ = self.0.unlock();
        }
    }

    // Include invalid but correctly named receipts in the count; never prune
    // or overwrite to make space. Bound all directory enumeration work.
    fn keys(root: &Path, current: &dyn Fn() -> bool) -> Result<Vec<String>, String> {
        let mut names = Vec::new();
        for (i, entry) in fs::read_dir(root).map_err(|_| message())?.enumerate() {
            check_view(current)?;
            if i >= SCAN_ENTRIES {
                return Err("Local benchmark history contains too many entries.".into());
            }
            let leaf = entry.map_err(|_| message())?.file_name();
            if let Some(id) = leaf
                .to_str()
                .and_then(|s| s.strip_suffix(".json"))
                .filter(|id| archive_time(id).is_some())
            {
                names.push(id.to_owned());
            }
        }
        check_view(current)?;
        names.sort_unstable();
        names.reverse();
        Ok(names)
    }

    fn new_archive(report: RunReport, cleanup_confirmed: bool) -> Option<HistoricalRun> {
        let recorded_ms = u64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()?
                .as_millis(),
        )
        .ok()?;
        let mut random = [0; 16];
        getrandom::fill(&mut random).ok()?;
        let mut archive_id = format!("benchmark-{recorded_ms:020}-");
        for byte in random {
            write!(archive_id, "{byte:02x}").ok()?;
        }
        Some(HistoricalRun {
            version: 1,
            archive_id,
            recorded_ms,
            cleanup_confirmed,
            report,
        })
    }

    pub(super) fn save_at(
        path: PathBuf,
        report: RunReport,
        cleanup_confirmed: bool,
    ) -> HistoryStorage {
        let Some(archive) = new_archive(report, cleanup_confirmed) else {
            return HistoryStorage::NotSaved;
        };
        save_record(&path, &archive)
    }

    fn durable_publication(held: &HeldDirectory, path: &Path) -> bool {
        let parent = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path);
        held.file.sync_all().is_ok() && parent.and_then(|dir| dir.sync_all()).is_ok()
    }

    pub(super) fn save_record(path: &Path, archive: &HistoricalRun) -> HistoryStorage {
        save_record_with_sync(path, archive, durable_publication)
    }

    fn save_record_with_sync(
        path: &Path,
        archive: &HistoricalRun,
        sync: impl FnOnce(&HeldDirectory, &Path) -> bool,
    ) -> HistoryStorage {
        if !validate(archive, &archive.archive_id) {
            return HistoryStorage::NotSaved;
        }
        let Ok(data) = serde_json::to_vec(archive) else {
            return HistoryStorage::NotSaved;
        };
        if data.len() as u64 > RECORD_BYTES {
            return HistoryStorage::NotSaved;
        }
        let Ok(Some(root)) = located(path, true) else {
            return HistoryStorage::NotSaved;
        };
        let Ok(held) = HeldDirectory::open(root) else {
            return HistoryStorage::NotSaved;
        };
        let Ok(lock) = storage::regular_open(&held.anchored.join(".history.lock"), true, true)
        else {
            return HistoryStorage::NotSaved;
        };
        if lock.try_lock().is_err() {
            return HistoryStorage::NotSaved;
        }
        let _lease = Lease(lock);
        let Ok(existing) = keys(&held.anchored, &|| true) else {
            return HistoryStorage::NotSaved;
        };
        if existing.len() >= CAPACITY {
            return HistoryStorage::Full;
        }
        if existing.iter().any(|key| key == &archive.archive_id) || !held.current() {
            return HistoryStorage::NotSaved;
        }
        let Ok(mut temporary) = tempfile::Builder::new()
            .prefix(".pending-")
            .tempfile_in(&held.anchored)
        else {
            return HistoryStorage::NotSaved;
        };
        if temporary
            .write_all(&data)
            .and_then(|()| temporary.as_file().sync_all())
            .is_err()
        {
            return HistoryStorage::NotSaved;
        }
        if !held.current() {
            return HistoryStorage::NotSaved;
        }
        let destination = held.anchored.join(format!("{}.json", archive.archive_id));
        if temporary.persist_noclobber(&destination).is_err() {
            // A failed publication may have linked the receipt before
            // reporting an error. Never claim absence when it is uncertain.
            return if held.current()
                && fs::symlink_metadata(&destination)
                    .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
            {
                HistoryStorage::NotSaved
            } else {
                HistoryStorage::PublicationUnconfirmed
            };
        }
        if !sync(&held, path) || !held.current() {
            return HistoryStorage::PublicationUnconfirmed;
        }
        HistoryStorage::Saved
    }

    #[cfg(test)]
    #[test]
    fn published_but_unsynced_receipt_is_never_claimed_durable() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("app");
        let row = super::tests::fixture(5);
        let state = save_record_with_sync(&path, &row, |held, _| {
            assert!(held.current());
            assert!(record(&held.anchored, &row.archive_id).is_some());
            false // Controlled directory-sync failure, after real publication.
        });
        assert_eq!(state, HistoryStorage::PublicationUnconfirmed);
        let page = read_page(path.clone(), &HistoryRequest::default(), &|| true).unwrap();
        assert_eq!(page.reports.len(), 1);
        assert_eq!(page.reports[0].archive_id, row.archive_id);
        assert_eq!(save_record(&path, &row), HistoryStorage::NotSaved);
    }

    fn record(root: &Path, key: &str) -> Option<HistoricalRun> {
        let mut data = Vec::new();
        storage::regular_open(&root.join(format!("{key}.json")), false, false)
            .ok()?
            .take(RECORD_BYTES + 1)
            .read_to_end(&mut data)
            .ok()?;
        if data.len() as u64 > RECORD_BYTES {
            return None;
        }
        let receipt: HistoricalRun = serde_json::from_slice(&data).ok()?;
        validate(&receipt, key).then_some(receipt)
    }

    pub(super) fn read_page(
        path: PathBuf,
        request: &HistoryRequest,
        current: &dyn Fn() -> bool,
    ) -> Result<HistoryPage, String> {
        check_view(current)?;
        let mut page = HistoryPage::default();
        let Some(root) = located(&path, false)? else {
            check_view(current)?;
            return Ok(page);
        };
        let held = HeldDirectory::open(root)?;
        let mut names = keys(&held.anchored, current)?;
        page.stored_records = names.len();
        names.retain(|id| request.before.as_ref().is_none_or(|before| id < before));
        let count = names.len().min(PAGE);
        for key in &names[..count] {
            check_view(current)?;
            if let Some(row) = record(&held.anchored, key) {
                page.reports.push(row);
            } else {
                page.excluded_receipts += 1;
            }
        }
        if names.len() > count {
            page.before = names.get(count - 1).cloned();
        }
        check_view(current)?;
        if !held.current() {
            return Err(message());
        }
        Ok(page)
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use native::{read_page, save_at};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn valid_native_report(report: &RunReport) -> bool {
    native::validate_report(report)
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn read_page(
    _path: PathBuf,
    _request: &HistoryRequest,
    _current: &dyn Fn() -> bool,
) -> Result<HistoryPage, String> {
    Err("Local benchmark history is unavailable on this target.".into())
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn save_at(_path: PathBuf, _report: RunReport, _cleanup_confirmed: bool) -> HistoryStorage {
    HistoryStorage::NotSaved
}
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::{
        inference_tuning::{
            Backend, CaseKind, CaseReport, CaseStatus, Fingerprint, Parameter, Profile, Sample,
            Setting, Summary, Target, Unavailable, Workload,
        },
        model_store::storage,
    };
    use std::{
        fs,
        os::unix::fs::{symlink, PermissionsExt},
        path::Path,
    };
    pub(super) fn fixture(n: u64) -> HistoricalRun {
        let workload = Workload::default();
        let profile = Profile {
            settings: vec![Setting {
                parameter: Parameter::CpuThreads,
                value: 4,
            }],
        };
        let reading = Sample {
            prompt_tokens: workload.prompt_tokens,
            generated_tokens: workload.generate_tokens,
            elapsed_us: 150_001,
            first_output_us: Some(31_000),
            first_token_us: None,
            prefill: None,
            decode: None,
        }
        .checked(workload)
        .unwrap();
        let samples = vec![reading; workload.repeats as usize];
        HistoricalRun {
            version: 1,
            archive_id: format!("benchmark-{n:020}-{}", "a".repeat(32)),
            recorded_ms: n,
            cleanup_confirmed: true,
            report: RunReport {
                id: "tuning-1".into(),
                target: Target {
                    id: format!("native-{}", "a".repeat(64)),
                    model: "Fixture model".into(),
                    backend: Backend::LlamaCpp,
                    runtime: "Pinned synthetic fixture".into(),
                    device: "Synthetic device, no measured GPU".into(),
                    fingerprint: Fingerprint {
                        model_receipt_sha256: "b".repeat(64),
                        runtime_sha256: "c".repeat(64),
                        hardware_sha256: "d".repeat(64),
                        environment_sha256: "e".repeat(64),
                    },
                    max_context_tokens: 4096,
                    observed_slot_context_tokens: Some(1024),
                    model_training_context_tokens: Some(4096),
                    model_file_bytes: 1024,
                    baseline: profile.clone(),
                    parameters: vec![],
                },
                workload,
                cancelled: false,
                invalidated_profile: false,
                cases: vec![CaseReport {
                    kind: CaseKind::Baseline,
                    profile,
                    status: CaseStatus::Completed,
                    reason: None,
                    effective_context_tokens: Some(1024),
                    summary: Summary::from_readings(&samples),
                    samples,
                    worker_peak_rss_bytes: Some(1024),
                    comparable: true,
                }],
            },
        }
    }
    async fn page(h: &History, before: Option<String>) -> HistoryPage {
        h.page_while(HistoryRequest { before }, || true)
            .await
            .unwrap()
    }
    fn leaf(root: &Path, row: &HistoricalRun) -> PathBuf {
        root.join(format!("{}.json", row.archive_id))
    }

    #[tokio::test]
    async fn restart_paging_no_clobber_and_separate_cleanup() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        let history = History::new(app.clone());
        assert!(page(&history, None).await.reports.is_empty());
        assert!(!app.exists());
        for n in 1..=10 {
            let mut row = fixture(n);
            if n == 8 {
                row.cleanup_confirmed = false;
            }
            assert_eq!(native::save_record(&app, &row), HistoryStorage::Saved);
        }
        let dir = app.join(DIRECTORY);
        let original = fs::read(leaf(&dir, &fixture(8))).unwrap();
        assert_eq!(
            native::save_record(&app, &fixture(8)),
            HistoryStorage::NotSaved
        );
        assert_eq!(fs::read(leaf(&dir, &fixture(8))).unwrap(), original);
        drop(history);
        let reopened = History::new(app);
        let first = page(&reopened, None).await;
        assert_eq!(first.stored_records, 10);
        assert_eq!(
            first
                .reports
                .iter()
                .map(|r| r.recorded_ms)
                .collect::<Vec<_>>(),
            (3..=10).rev().collect::<Vec<_>>()
        );
        assert!(!first.reports[2].cleanup_confirmed);
        assert_eq!(first.reports[2].report.id, "tuning-1");
        assert_ne!(first.reports[2].archive_id, first.reports[2].report.id);
        assert_eq!(first.reports[2].report.cases[0].samples.len(), 3);
        let last = page(&reopened, first.before).await;
        assert_eq!(
            last.reports
                .iter()
                .map(|r| r.recorded_ms)
                .collect::<Vec<_>>(),
            [2, 1]
        );
        assert!(last.before.is_none());
    }

    #[tokio::test]
    async fn failed_canceled_and_partial_reports_keep_the_original_evidence() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        let mut canceled = fixture(1);
        canceled.report.cancelled = true;
        let case = &mut canceled.report.cases[0];
        case.status = CaseStatus::Cancelled;
        case.reason = Some(Unavailable::Cancelled);
        case.samples.truncate(1);
        case.summary = Summary::from_readings(&case.samples);
        case.comparable = false;
        assert_eq!(native::save_record(&app, &canceled), HistoryStorage::Saved);
        let mut failed = fixture(2);
        failed.report.cases[0].status = CaseStatus::Failed;
        failed.report.cases[0].reason = Some(Unavailable::WorkerUnavailable);
        failed.report.cases[0].comparable = false;
        failed.cleanup_confirmed = false;
        assert_eq!(native::save_record(&app, &failed), HistoryStorage::Saved);
        let mut shortened = fixture(3);
        let sample = &mut shortened.report.cases[0].samples[0];
        sample.generated_tokens -= 1;
        sample.request_tokens_per_second =
            sample.generated_tokens as f64 * 1000.0 / sample.elapsed_ms;
        shortened.report.cases[0].summary =
            Summary::from_readings(&shortened.report.cases[0].samples);
        shortened.report.cases[0].comparable = false;
        assert_eq!(native::save_record(&app, &shortened), HistoryStorage::Saved);
        let rows = page(&History::new(app), None).await.reports;
        assert_eq!(rows.len(), 3);
        assert!(!rows[0].report.cases[0].comparable);
        assert!(!rows[1].cleanup_confirmed);
        assert_eq!(rows[2].report.cases[0].samples.len(), 1);
        assert!(rows[2].report.cancelled);
    }

    #[tokio::test]
    async fn malformed_and_unsafe_receipts_never_become_observations() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        assert_eq!(
            native::save_record(&app, &fixture(1)),
            HistoryStorage::Saved
        );
        let root = app.join(DIRECTORY);
        let external = temp.path().join("unrelated.json");
        fs::write(&external, b"synthetic foreign data").unwrap();
        symlink(&external, leaf(&root, &fixture(2))).unwrap();
        fs::hard_link(leaf(&root, &fixture(1)), leaf(&root, &fixture(3))).unwrap();
        let mut forged = fixture(4);
        forged.report.cases[0]
            .summary
            .elapsed_ms
            .as_mut()
            .unwrap()
            .median += 7.0;
        let path = leaf(&root, &forged);
        fs::write(&path, serde_json::to_vec(&forged).unwrap()).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        let oversized = leaf(&root, &fixture(5));
        fs::write(&oversized, vec![0u8; RECORD_BYTES as usize + 1]).unwrap();
        fs::set_permissions(&oversized, fs::Permissions::from_mode(0o600)).unwrap();
        let mut unknown = serde_json::to_value(fixture(6)).unwrap();
        unknown["report"]["userText"] = serde_json::json!("synthetic field");
        let path = leaf(&root, &fixture(6));
        fs::write(&path, serde_json::to_vec(&unknown).unwrap()).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        let last = page(&History::new(app.clone()), None).await;
        assert_eq!(last.excluded_receipts, 6);
        assert!(last.reports.is_empty());
        assert_eq!(fs::read(external).unwrap(), b"synthetic foreign data");
        let redirect = temp.path().join("redirect");
        symlink(&root, &redirect).unwrap();
        assert_eq!(
            History::new(redirect.clone())
                .save(&fixture(7).report, true)
                .await,
            HistoryStorage::NotSaved
        );
        assert!(History::new(redirect)
            .page_while(HistoryRequest::default(), || true)
            .await
            .is_err());
    }

    fn sweep_fixture(n: u64) -> HistoricalRun {
        let mut row = fixture(n);
        row.report.target.parameters = vec![super::super::SupportedParameter {
            parameter: Parameter::CpuThreads,
            values: vec![4, 8],
        }];
        let mut candidate = row.report.cases[0].clone();
        candidate.kind = CaseKind::Candidate;
        candidate.profile = candidate.profile.switched(Parameter::CpuThreads, 8);
        let mut repeat = row.report.cases[0].clone();
        repeat.kind = CaseKind::BaselineRepeat;
        row.report.cases.extend([candidate, repeat]);
        row
    }

    fn failed(case: &mut CaseReport, reason: Unavailable) {
        case.status = CaseStatus::Failed;
        case.reason = Some(reason);
        case.comparable = false;
    }

    fn skipped(case: &mut CaseReport, reason: Unavailable) {
        case.status = CaseStatus::Skipped;
        case.reason = Some(reason);
        case.samples.clear();
        case.summary = Summary::from_readings(&[]);
        case.effective_context_tokens = None;
        case.worker_peak_rss_bytes = None;
        case.comparable = false;
    }

    fn store_corrupt_fixture(app: &Path, row: &HistoricalRun) {
        assert_eq!(native::save_record(app, row), HistoryStorage::NotSaved);
        let path = leaf(&app.join(DIRECTORY), row);
        fs::write(&path, serde_json::to_vec(row).unwrap()).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    }

    #[tokio::test]
    async fn malformed_training_context_does_not_hide_valid_neighbor_receipts() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        let mut boundary = fixture(1);
        boundary.report.target.model_training_context_tokens = Some(i32::MAX as u32);
        assert_eq!(native::save_record(&app, &boundary), HistoryStorage::Saved);
        let mut missing = fixture(3);
        missing.report.target.model_training_context_tokens = None;
        assert_eq!(native::save_record(&app, &missing), HistoryStorage::Saved);
        let mut corrupt = fixture(2);
        corrupt.report.target.model_training_context_tokens = Some(i32::MAX as u32 + 1);
        store_corrupt_fixture(&app, &corrupt);
        let received = page(&History::new(app), None).await;
        assert_eq!(received.stored_records, 3);
        assert_eq!(received.excluded_receipts, 1);
        assert_eq!(
            received
                .reports
                .iter()
                .map(|r| r.recorded_ms)
                .collect::<Vec<_>>(),
            [3, 1]
        );
    }

    #[tokio::test]
    async fn cohort_stop_suffix_never_resumes_and_corrupt_receipts_do_not_hide_neighbors() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        // An ordinary failure in a non-baseline candidate does not end a cohort.
        let mut continued = sweep_fixture(1);
        failed(&mut continued.report.cases[1], Unavailable::InvalidEvidence);
        assert_eq!(native::save_record(&app, &continued), HistoryStorage::Saved);
        // A stop reason instead retains measurements and explicitly skips the tail.
        let mut stopped = sweep_fixture(3);
        failed(&mut stopped.report.cases[1], Unavailable::WorkerUnavailable);
        skipped(&mut stopped.report.cases[2], Unavailable::WorkerUnavailable);
        stopped.report.cases[0].comparable = false;
        assert_eq!(native::save_record(&app, &stopped), HistoryStorage::Saved);
        // Deadline and Stop may interrupt between cases and supersede a prior skip.
        let mut interrupted = sweep_fixture(5);
        interrupted.report.cancelled = true;
        interrupted.report.cases[0].comparable = false;
        skipped(&mut interrupted.report.cases[1], Unavailable::Deadline);
        skipped(&mut interrupted.report.cases[2], Unavailable::Cancelled);
        assert_eq!(
            native::save_record(&app, &interrupted),
            HistoryStorage::Saved
        );
        // Even a non-cohort error at the baseline stops the run.
        let mut baseline_failed = sweep_fixture(6);
        failed(
            &mut baseline_failed.report.cases[0],
            Unavailable::InvalidEvidence,
        );
        for case in &mut baseline_failed.report.cases[1..] {
            skipped(case, Unavailable::InvalidEvidence);
        }
        assert_eq!(
            native::save_record(&app, &baseline_failed),
            HistoryStorage::Saved
        );

        let mut resumed = sweep_fixture(2);
        failed(&mut resumed.report.cases[1], Unavailable::WorkerUnavailable);
        // First and last remain complete, apparently comparable, but the native
        // runner could never have executed the repeat after this stopping reason.
        store_corrupt_fixture(&app, &resumed);
        let mut impossible_skip = sweep_fixture(4);
        impossible_skip.report.cases[0].comparable = false;
        skipped(
            &mut impossible_skip.report.cases[1],
            Unavailable::InvalidEvidence,
        );
        skipped(
            &mut impossible_skip.report.cases[2],
            Unavailable::InvalidEvidence,
        );
        store_corrupt_fixture(&app, &impossible_skip);

        let received = page(&History::new(app), None).await;
        assert_eq!(received.stored_records, 6);
        assert_eq!(received.excluded_receipts, 2);
        assert_eq!(
            received
                .reports
                .iter()
                .map(|r| r.recorded_ms)
                .collect::<Vec<_>>(),
            [6, 5, 3, 1]
        );
        let resumed_normal = &received.reports[3].report;
        assert!(resumed_normal.cases[0].comparable && resumed_normal.cases[2].comparable);
        assert!(!resumed_normal.cases[1].comparable);
        assert_eq!(received.reports[2].report.cases[1].samples.len(), 3);
        assert_eq!(
            received.reports[2].report.cases[2].status,
            CaseStatus::Skipped
        );
    }

    #[tokio::test]
    async fn capacity_is_concurrent_no_eviction_and_reads_are_bounded() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        assert_eq!(
            native::save_record(&app, &fixture(1)),
            HistoryStorage::Saved
        );
        let root = app.join(DIRECTORY);
        let original = fs::read(leaf(&root, &fixture(1))).unwrap();
        for n in 2..CAPACITY as u64 {
            fs::write(leaf(&root, &fixture(n)), b"synthetic malformed receipt").unwrap();
        }
        let first = History::new(app.clone());
        let second = History::new(app.clone());
        let report = fixture(1000).report;
        let lock = storage::regular_open(&root.join(".history.lock"), true, true).unwrap();
        lock.try_lock().unwrap();
        assert_eq!(first.save(&report, true).await, HistoryStorage::NotSaved);
        lock.unlock().unwrap();
        let (a, b) = tokio::join!(first.save(&report, true), second.save(&report, true));
        assert_eq!(
            [a, b]
                .iter()
                .filter(|&&s| s == HistoryStorage::Saved)
                .count(),
            1
        );
        assert_eq!(first.save(&report, true).await, HistoryStorage::Full);
        assert_eq!(page(&second, None).await.stored_records, CAPACITY);
        assert_eq!(fs::read(leaf(&root, &fixture(1))).unwrap(), original);
        let permit = first.reader.clone().try_acquire_owned().unwrap();
        assert!(first
            .page_while(HistoryRequest::default(), || true)
            .await
            .is_err());
        drop(permit);
        assert!(first
            .page_while(HistoryRequest::default(), || false)
            .await
            .is_err());
        assert!(first
            .page_while(
                HistoryRequest {
                    before: Some("../other".into())
                },
                || true
            )
            .await
            .is_err());
        for n in 0..SCAN_ENTRIES {
            fs::write(root.join(format!("foreign-{n}")), b"fixture").unwrap();
        }
        assert!(first
            .page_while(HistoryRequest::default(), || true)
            .await
            .is_err());
        assert_eq!(first.save(&report, true).await, HistoryStorage::NotSaved);
    }

    #[test]
    fn live_storage_receipt_is_additive_and_never_archives_into_the_live_wire() {
        let row = fixture(1);
        for (state, value) in [
            (HistoryStorage::Saved, "saved"),
            (HistoryStorage::Full, "full"),
            (HistoryStorage::NotSaved, "notSaved"),
            (
                HistoryStorage::PublicationUnconfirmed,
                "publicationUnconfirmed",
            ),
        ] {
            for cleaned in [true, false] {
                let mut live = serde_json::to_value(HistoryResult::after_cleanup(
                    row.report.clone(),
                    state,
                    cleaned,
                ))
                .unwrap();
                let fields = live.as_object_mut().unwrap();
                assert_eq!(
                    fields.remove("historyStorage"),
                    Some(serde_json::json!(value))
                );
                assert_eq!(
                    fields.remove("cleanupConfirmed"),
                    Some(serde_json::json!(cleaned))
                );
                assert_eq!(
                    fields.remove("measuredAdvisory"),
                    Some(if cleaned {
                        serde_json::json!({"state":"inconclusive","reason":"noComparison"})
                    } else {
                        serde_json::json!({"state":"inconclusive","reason":"cleanupUnconfirmed"})
                    })
                );
                assert_eq!(live, serde_json::to_value(&row.report).unwrap());
                assert!(live.get("archiveId").is_none());
                let stored = serde_json::to_value(&row).unwrap();
                assert!(stored["report"].get("measuredAdvisory").is_none());
            }
        }
    }

    #[test]
    fn receipt_validation_rejects_bad_identity_order_context_counts_rates_and_flags() {
        let good = fixture(1);
        assert!(native::validate(&good, &good.archive_id));
        let mutations: &[fn(&mut HistoricalRun)] = &[
            |r| r.version = 2,
            |r| r.recorded_ms = 2,
            |r| r.report.id = r.archive_id.clone(),
            |r| r.report.target.id = "unbound".into(),
            |r| r.report.target.fingerprint.environment_sha256 = "unverified".into(),
            |r| r.report.cases[0].kind = CaseKind::Candidate,
            |r| r.report.cases[0].effective_context_tokens = Some(128),
            |r| r.report.cases[0].samples[0].prompt_tokens += 1,
            |r| r.report.cases[0].samples[0].elapsed_ms = 0.0,
            |r| r.report.cases[0].samples[0].request_tokens_per_second = 42.0,
            |r| r.report.cases[0].samples[0].first_output_ms = Some(1e6),
            |r| r.report.cases[0].summary.elapsed_ms.as_mut().unwrap().count += 1,
            |r| r.report.cases[0].status = CaseStatus::Skipped,
            |r| r.report.cancelled = true,
            |r| r.report.cases[0].comparable = false,
        ];
        for mutate in mutations {
            let mut row = good.clone();
            mutate(&mut row);
            assert!(!native::validate(&row, &row.archive_id));
        }
    }
}
