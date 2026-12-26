//! Local immutable receipts. Only fully verified bounded OBJ bodies may be
//! retained; never store other model answers, prompts, arbitrary import files,
//! author-supplied paths, or user chat transcripts.
use super::Report;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use super::{hex, protocol, Case, State, REPEATS};
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::Semaphore;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PAGE: usize = 12;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const RECORD_BYTES: u64 = 32 * 1024;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const DIRECTORY: &str = "local-evaluations-v1";

#[derive(Clone)]
pub struct History {
    path: PathBuf,
    reader: Arc<Semaphore>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SaveState {
    Saved,
    NotSaved,
    PublicationUnconfirmed,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct HistoryRequest {
    pub before: Option<String>,
    pub compare_to: Option<String>,
}

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HistoryPage {
    pub reports: Vec<Report>,
    pub before: Option<String>,
    pub excluded_receipts: usize,
    pub ranking: Option<Ranking>,
    pub comparison_issue: Option<ComparisonIssue>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ComparisonIssue {
    AnchorUnavailable,
    AnchorNotComparable,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Ranking {
    pub cohort_anchor: String,
    pub matching_complete_runs: usize,
    pub excluded_receipts: usize,
    pub entries: Vec<RankedRun>,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RankedRun {
    pub id: String,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_variant: Option<crate::model_store::ModelVariantProvenance>,
    pub model_sha256: String,
    pub passed: u16,
    pub checks: u16,
}

impl History {
    /// app_data comes from Tauri's app-specific OS directory, never IPC.
    pub fn new(app_data: PathBuf) -> Self {
        Self {
            path: app_data,
            reader: Arc::new(Semaphore::new(1)),
        }
    }

    pub(super) async fn save(&self, report: &Report) -> SaveState {
        let path = self.path.clone();
        let report = report.clone();
        tokio::task::spawn_blocking(move || save_at(path, &report))
            .await
            .unwrap_or(SaveState::PublicationUnconfirmed)
    }

    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    async fn page(&self, request: HistoryRequest) -> Result<HistoryPage, String> {
        self.page_while(request, || true).await
    }

    pub async fn page_while(
        &self,
        request: HistoryRequest,
        current: impl Fn() -> bool + Send + 'static,
    ) -> Result<HistoryPage, String> {
        for key in [&request.before, &request.compare_to].into_iter().flatten() {
            if !safe_id(key) {
                return Err("Choose a local model evaluation receipt from this app.".into());
            }
        }
        check_view(&current)?;
        let permit = self.reader.clone().try_acquire_owned().map_err(|_| {
            "A previous evaluation history read is still finishing. Try again shortly."
        })?;
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || {
            // Dropping an IPC waiter cannot stop a blocking syscall or
            // admit a second reader while this worker still owns its slot.
            let _permit = permit;
            read_page(path, &request, &current)
        })
        .await
        .map_err(|_| "The local evaluation history could not be read.")?
    }
}

fn check_view(current: &dyn Fn() -> bool) -> Result<(), &'static str> {
    if current() {
        Ok(())
    } else {
        Err("The local evaluation history view closed before its read finished.")
    }
}

fn safe_id(value: &str) -> bool {
    let (time, random) = value.split_once('-').unwrap_or_default();
    time.len() == 20 && time.bytes().all(|byte| byte.is_ascii_digit()) && digest(random, 32)
}
fn digest(value: &str, n: usize) -> bool {
    value.len() == n
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn validate(report: &Report, id: &str) -> bool {
    let identity = &report.identity;
    if report.id != id
        || !safe_id(id)
        || id[..20].parse::<u64>().ok() != Some(report.started_ms)
        || report.model.is_empty()
        || report.model.len() > 160
        || report.model.chars().any(char::is_control)
        || report
            .model_variant
            .as_ref()
            .is_some_and(|variant| !variant.valid())
        || report
            .cause
            .as_ref()
            .is_some_and(|cause| cause.len() > 320 || cause.chars().any(char::is_control))
        || !identity.valid_workload()
        || !REPEATS.contains(&identity.repeats)
        || identity.requested_context_tokens < super::MIN_CONTEXT
        || identity.effective_context_tokens.is_some() && !identity.has_exact_context()
        || report
            .refused_context_tokens
            .is_some_and(|context| context < 2 || context == identity.requested_context_tokens)
        || identity.protocol.len() > 256
        || identity.protocol.is_empty()
        || identity.configuration.len() > 512
        || identity.configuration.is_empty()
        || !digest(&identity.source_revision, 40)
        || [
            &identity.suite_sha256,
            &identity.runtime_sha256,
            &identity.model_sha256,
            &identity.tuning_hardware_sha256,
            &identity.environment_sha256,
        ]
        .into_iter()
        .any(|value| !digest(value, 64))
        || identity
            .host_scope_sha256
            .as_ref()
            .is_some_and(|hash| !digest(hash, 64))
        || report.cases.len() > usize::from(identity.repeats) * identity.roster_len()
        || (report.state == State::Completed
            && (!identity.has_exact_context()
                || report.refused_context_tokens.is_some()
                || report.cases.len() != usize::from(identity.repeats) * identity.roster_len()
                || report.cases.iter().any(|case| case.reading.is_none())))
    {
        return false;
    }
    for (
        index,
        Case {
            task_id,
            repeat,
            reading,
            unavailable,
        },
    ) in report.cases.iter().enumerate()
    {
        let (id, checks, round) = identity.position(index);
        if task_id != id
            || usize::from(*repeat) != round
            || (reading.is_some() == unavailable.is_some())
        {
            return false;
        }
        if let Some(reading) = reading {
            if !identity.valid_artifact(id, reading)
                || reading.score.checks != checks
                || reading.score.passed > reading.score.checks
                || reading.input_tokens == 0
                || reading
                    .input_tokens
                    .checked_add(protocol::OUTPUT_TOKENS)
                    .is_none_or(|total| {
                        identity
                            .effective_context_tokens
                            .is_none_or(|context| total >= context)
                    })
                || !(1..protocol::OUTPUT_TOKENS).contains(&reading.output_tokens)
                || reading.first_text_us == 0
                || reading.first_text_us > reading.elapsed_us
                || reading.elapsed_us > protocol::REQUEST_SECONDS * 1_000_000
            {
                return false;
            }
        }
    }
    true
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod native {
    use super::*;
    use crate::model_store::storage;
    use sha2::{Digest, Sha256};
    use std::{
        cmp::Reverse,
        collections::{BTreeMap, BinaryHeap},
        fs::{self, File},
        io::{BufRead, BufReader, Read, Write},
        path::{Component, Path},
    };

    fn located(app_data: &Path, create: bool) -> Result<Option<PathBuf>, String> {
        if !app_data.is_absolute()
            || app_data
                .components()
                .any(|part| matches!(part, Component::ParentDir | Component::CurDir))
        {
            return Err(message());
        }
        let root = app_data.join(DIRECTORY);
        if create {
            storage::prepare_app_data(app_data).map_err(|_| message())?;
            storage::owned_dir(&root).map_err(|_| message())?;
        } else {
            // Verify the directory chain root-first even when the history
            // does not exist. A missing child under a redirected directory
            // is not a trustworthy empty history.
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
    fn message() -> String {
        "The app-owned evaluation history directory could not be safely read.".into()
    }

    pub(super) fn save_at(path: PathBuf, report: &Report) -> SaveState {
        if !validate(report, &report.id) {
            return SaveState::NotSaved;
        }
        let Ok(Some(root)) = located(&path, true) else {
            return SaveState::NotSaved;
        };
        let Ok(data) = serde_json::to_vec(report) else {
            return SaveState::NotSaved;
        };
        if data.len() as u64 > RECORD_BYTES {
            return SaveState::NotSaved;
        }
        let Ok(mut temporary) = tempfile::Builder::new()
            .prefix(".pending-")
            .tempfile_in(&root)
        else {
            return SaveState::NotSaved;
        };
        if temporary
            .write_all(&data)
            .and_then(|()| temporary.as_file().sync_all())
            .is_err()
        {
            return SaveState::NotSaved;
        }
        // Atomic immutable publication. Cooperating writers cannot overwrite
        // one another, even across processes; readers never open staging files.
        if temporary
            .persist_noclobber(root.join(format!("{}.json", report.id)))
            .is_err()
        {
            return SaveState::NotSaved;
        }
        if File::open(&root)
            .and_then(|directory| directory.sync_all())
            .is_err()
            || File::open(&path)
                .and_then(|directory| directory.sync_all())
                .is_err()
        {
            return SaveState::PublicationUnconfirmed;
        }
        SaveState::Saved
    }

    fn record(
        root: &Path,
        key: &str,
        current: &dyn Fn() -> bool,
    ) -> Result<Option<Report>, String> {
        check_view(current)?;
        Ok(record_owned(root, key))
    }

    fn record_owned(root: &Path, key: &str) -> Option<Report> {
        let mut content = Vec::new();
        // regular_open rejects final symlinks, extra links and non-private
        // files before accepting a handle; parse only bounded owned bytes.
        storage::regular_open(&root.join(format!("{key}.json")), false, false)
            .ok()?
            .take(RECORD_BYTES + 1)
            .read_to_end(&mut content)
            .ok()?;
        if content.len() as u64 > RECORD_BYTES {
            return None;
        }
        let report: Report = serde_json::from_slice(&content).ok()?;
        validate(&report, key).then_some(report)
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
            page.comparison_issue = request
                .compare_to
                .as_ref()
                .map(|_| ComparisonIssue::AnchorUnavailable);
            return Ok(page);
        };
        let anchor = if let Some(id) = &request.compare_to {
            match record(&root, id, current)? {
                Some(report)
                    if report.score().is_some()
                        && report.identity.comparable_with(&report.identity) =>
                {
                    Some(report)
                }
                other => {
                    page.comparison_issue = Some(if other.is_some() {
                        ComparisonIssue::AnchorNotComparable
                    } else {
                        ComparisonIssue::AnchorUnavailable
                    });
                    None
                }
            }
        } else {
            None
        };
        let mut ranking = anchor.as_ref().map(|report| Ranking {
            cohort_anchor: report.id.clone(),
            matching_complete_runs: 0,
            excluded_receipts: 0,
            entries: Vec::new(),
        });
        let mut anchor_seen = false;
        let mut latest = BinaryHeap::<Reverse<String>>::with_capacity(PAGE + 2);
        let mut highest = BTreeMap::<(u16, String), RankedRun>::new();
        check_view(current)?;
        let mut files = fs::read_dir(&root).map_err(|_| message())?;
        loop {
            check_view(current)?;
            let Some(file) = files.next() else { break };
            let leaf = file.map_err(|_| message())?.file_name();
            let Some(id) = leaf
                .to_str()
                .and_then(|leaf| leaf.strip_suffix(".json"))
                .filter(|id| safe_id(id))
            else {
                continue;
            };
            if request
                .before
                .as_ref()
                .is_none_or(|before| id < before.as_str())
            {
                latest.push(Reverse(id.to_owned()));
                if latest.len() > PAGE + 1 {
                    latest.pop();
                }
            }
            if let Some((anchor, ranking)) = anchor.as_ref().zip(ranking.as_mut()) {
                let observed = record(&root, id, current)?;
                if id == anchor.id {
                    anchor_seen = observed.as_ref() == Some(anchor);
                }
                let Some(report) = observed else {
                    ranking.excluded_receipts += 1;
                    continue;
                };
                if let Some((passed, checks)) = report
                    .score()
                    .filter(|_| report.identity.comparable_with(&anchor.identity))
                {
                    ranking.matching_complete_runs += 1;
                    // Keep only bounded validated summaries; no second
                    // read of a possibly replaced row after selection.
                    highest.insert(
                        (passed, id.to_owned()),
                        RankedRun {
                            id: report.id,
                            model: report.model,
                            model_variant: report.model_variant,
                            model_sha256: report.identity.model_sha256,
                            passed,
                            checks,
                        },
                    );
                    if highest.len() > PAGE {
                        highest.pop_first();
                    }
                }
            }
        }
        let mut keys = latest.into_iter().map(|Reverse(id)| id).collect::<Vec<_>>();
        keys.sort_unstable_by(|a, b| b.cmp(a));
        // Advance by visited keys, not readable records. A full damaged
        // page cannot repeat itself or hide older verified receipts.
        page.before = (keys.len() > PAGE).then(|| keys[PAGE - 1].clone());
        for key in keys.iter().take(PAGE) {
            if let Some(report) = record(&root, key, current)? {
                page.reports.push(report);
            } else {
                page.excluded_receipts += 1;
            }
        }
        if let Some(mut ranking) = ranking {
            if anchor_seen {
                ranking.entries = highest.into_values().rev().collect();
                page.ranking = Some(ranking);
            } else {
                page.comparison_issue = Some(ComparisonIssue::AnchorUnavailable);
            }
        }
        check_view(current)?;
        Ok(page)
    }

    pub(super) fn host_observation() -> Option<String> {
        let mut boot = String::new();
        File::open("/proc/sys/kernel/random/boot_id")
            .ok()?
            .take(65)
            .read_to_string(&mut boot)
            .ok()?;
        let boot = boot.trim();
        if boot.len() != 36
            || !boot
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() || byte == b'-')
        {
            return None;
        }
        let mut cpu = String::new();
        // First reported logical CPU, no clocks/load or unrelated processes.
        let observed = File::open("/proc/cpuinfo").ok()?;
        let mut fields = std::collections::BTreeMap::new();
        let mut lines = BufReader::new(observed.take(8192));
        while lines.read_line(&mut cpu).ok()? != 0 {
            if cpu.trim().is_empty() {
                break;
            }
            if let Some((key, value)) = cpu.split_once(':') {
                let key = key.trim();
                let value = value.trim();
                if matches!(
                    key,
                    "vendor_id" | "cpu family" | "model" | "model name" | "stepping" | "microcode"
                ) && !value.is_empty()
                    && value.len() <= 128
                {
                    fields.insert(key.to_owned(), value.to_owned());
                }
            }
            cpu.clear();
        }
        if fields.len() != 6 {
            return None;
        }
        let mut sha = Sha256::new();
        sha.update(b"rusty-eval-same-boot-observation/v1\0");
        sha.update(boot.as_bytes());
        for (key, value) in fields {
            sha.update([0]);
            sha.update(key.as_bytes());
            sha.update([0]);
            sha.update(value.as_bytes());
        }
        Some(hex(&sha.finalize()))
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use native::{read_page, save_at};

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn read_page(
    _path: PathBuf,
    _request: &HistoryRequest,
    current: &dyn Fn() -> bool,
) -> Result<HistoryPage, String> {
    check_view(current)?;
    Ok(HistoryPage::default())
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn save_at(_path: PathBuf, _report: &Report) -> SaveState {
    SaveState::NotSaved
}

pub(super) async fn host_scope() -> Option<String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    return tokio::task::spawn_blocking(native::host_observation)
        .await
        .ok()
        .flatten();
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    None
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::inference_eval::{tasks, FixedWorkload, Framing, Identity, Origin, Reading, Score};
    use std::{fs, os::unix::fs::PermissionsExt};
    fn report(n: u64, model: &str) -> Report {
        let cases = (1..=2)
            .flat_map(|repeat| {
                tasks::TASKS.iter().map(move |task| Case {
                    task_id: task.id.into(),
                    repeat,
                    reading: Some(Reading {
                        score: Score {
                            passed: task.maximum(),
                            checks: task.maximum(),
                        },
                        artifact: task.artifact(tasks::VALID_OBJ),
                        input_tokens: 500,
                        output_tokens: 120,
                        first_text_us: 3,
                        elapsed_us: 9,
                    }),
                    unavailable: None,
                })
            })
            .collect();
        Report {
            id: format!("{n:020}-{:032x}", n),
            started_ms: n,
            model: model.into(),
            model_variant: None,
            identity: Identity {
                origin: Origin::OwnedRustyLlama,
                fixed_workload: Some(FixedWorkload::current().clone()),
                suite_sha256: "a".repeat(64),
                protocol: protocol::POLICY.into(),
                source_revision: "a".repeat(40),
                framing: Framing::RecognizedChatMl,
                runtime_sha256: "b".repeat(64),
                model_sha256: "c".repeat(64),
                host_scope_sha256: Some("d".repeat(64)),
                tuning_hardware_sha256: "e".repeat(64),
                environment_sha256: "f".repeat(64),
                requested_context_tokens: 4096,
                effective_context_tokens: Some(4096),
                configuration: "{}".into(),
                repeats: 2,
            },
            state: State::Completed,
            cause: None,
            worker_peak_rss_bytes: Some(1000),
            refused_context_tokens: None,
            cases,
        }
    }
    #[tokio::test]
    async fn original_nine_and_new_ten_reopen_unmodified_and_never_share_a_ranking() {
        let tmp = tempfile::tempdir().unwrap();
        let app = tmp.path().join("app");
        let history = History::new(app.clone());
        let mut old = report(1, "old simulation");
        old.identity.fixed_workload = None;
        old.cases.retain(|c| c.task_id != "preview-recovery");
        for case in &mut old.cases {
            if case.task_id == "watertight-obj" {
                case.task_id = "watertight-box".into();
                case.reading.as_mut().unwrap().artifact = None;
            }
        }
        let mut old2 = old.clone();
        old2.started_ms = 2;
        old2.id = format!("{:020}-{:032x}", 2, 2);
        let mut new = report(3, "new simulation");
        new.identity.suite_sha256 = env!("RUSTY_EVAL_COHORT_SHA256").into();
        let mut changed = report(4, "other prompts");
        changed
            .identity
            .fixed_workload
            .as_mut()
            .unwrap()
            .input_sha256[0] = "7".repeat(64);
        let mut incomplete = report(5, "unfinished");
        incomplete.state = State::Incomplete;
        incomplete.cases.pop();
        for item in [&old, &old2, &new, &changed, &incomplete] {
            assert_eq!(history.save(item).await, SaveState::Saved);
        }
        let mut mutated = new.clone();
        mutated
            .identity
            .fixed_workload
            .as_mut()
            .unwrap()
            .input_sha256[0] = "8".repeat(64);
        assert!(!validate(&mutated, &mutated.id));
        let mut relabeled = old.clone();
        relabeled.identity.suite_sha256 = new.identity.suite_sha256.clone();
        assert!(!validate(&relabeled, &relabeled.id));
        let mut reordered = new.clone();
        reordered.cases.swap(9, 10);
        assert!(reordered.score().is_none());
        assert!(!validate(&reordered, &reordered.id));
        let raw = fs::read(app.join(DIRECTORY).join(format!("{}.json", old.id))).unwrap();
        assert!(serde_json::from_slice::<serde_json::Value>(&raw)
            .unwrap()
            .get("identity")
            .unwrap()
            .get("fixedWorkload")
            .is_none());
        let reopened = History::new(app.clone());
        for (anchor, matches, checks) in [(&old, 2, 84), (&new, 1, 96), (&changed, 1, 96)] {
            let page = reopened
                .page(HistoryRequest {
                    before: None,
                    compare_to: Some(anchor.id.clone()),
                })
                .await
                .unwrap();
            assert_eq!(page.reports.len(), 5);
            assert_eq!(page.excluded_receipts, 0);
            let ranking = page.ranking.unwrap();
            assert_eq!(ranking.matching_complete_runs, matches);
            assert!(ranking.entries.iter().all(|r| r.checks == checks));
        }
        assert_eq!(
            fs::read(app.join(DIRECTORY).join(format!("{}.json", old.id))).unwrap(),
            raw
        );
    }

    #[tokio::test]
    async fn verified_obj_body_reopens_and_corrupted_or_cross_cohort_artifact_is_refused() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        let history = History::new(app.clone());
        let current = report(10, "current OBJ");
        assert_eq!(history.save(&current).await, SaveState::Saved);
        let path = app.join(DIRECTORY).join(format!("{}.json", current.id));
        let original = fs::read(&path).unwrap();
        let mut json: serde_json::Value = serde_json::from_slice(&original).unwrap();
        let legacy = report(11, "older JSON box");
        let mut old = serde_json::to_value(legacy).unwrap();
        old["identity"]["fixedWorkload"]["schema"] = "agenticTenV2".into();
        old["identity"]["suiteSha256"] =
            "ac5e61182eb1df3820b754aea7acebd6b76a4958f8941bdda4eb545e92cc0632".into();
        old["identity"]["fixedWorkload"]["inputSha256"][6] =
            "b881d8f0228b142400a1a7261dbf9a974ef96ddef2af166254188b2faa1c2b4b".into();
        for case in old["cases"].as_array_mut().unwrap() {
            if case["taskId"] == "watertight-obj" {
                case["taskId"] = "watertight-box".into();
                case["reading"].as_object_mut().unwrap().remove("artifact");
            }
        }
        let old: Report = serde_json::from_value(old).unwrap();
        assert_eq!(history.save(&old).await, SaveState::Saved);
        let old_path = app.join(DIRECTORY).join(format!("{}.json", old.id));
        let old_raw = fs::read(&old_path).unwrap();
        let reopened = History::new(app.clone());
        let page = reopened
            .page(HistoryRequest {
                before: None,
                compare_to: Some(current.id.clone()),
            })
            .await
            .unwrap();
        assert_eq!(page.reports.len(), 2);
        assert_eq!(page.ranking.unwrap().matching_complete_runs, 1);
        assert!(page.reports.contains(&current));
        assert_eq!(fs::read(&old_path).unwrap(), old_raw);
        let mut foreign = serde_json::to_value(&current).unwrap();
        foreign["cases"][0]["reading"]["artifact"] =
            foreign["cases"][6]["reading"]["artifact"].clone();
        let foreign: Report = serde_json::from_value(foreign).unwrap();
        assert!(!validate(&foreign, &foreign.id));
        assert!(foreign.score().is_none());
        let mut missing = json.clone();
        missing["cases"][6]["reading"]
            .as_object_mut()
            .unwrap()
            .remove("artifact");
        let missing: Report = serde_json::from_value(missing).unwrap();
        assert!(!validate(&missing, &missing.id));
        assert!(missing.score().is_none());
        let mut lower = json.clone();
        lower["cases"][6]["reading"]["score"]["passed"] = 3.into();
        let lower: Report = serde_json::from_value(lower).unwrap();
        assert!(!validate(&lower, &lower.id));
        let mut wrong_schema = json.clone();
        wrong_schema["identity"]["fixedWorkload"]["schema"] = "agenticTenV2".into();
        let wrong_schema: Report = serde_json::from_value(wrong_schema).unwrap();
        assert!(!validate(&wrong_schema, &wrong_schema.id));
        let retained = &mut json["cases"][6]["reading"]["artifact"];
        retained["content"] = retained["content"]
            .as_str()
            .unwrap()
            .replace("f 1 4 3 2", "f 1 2 3 4")
            .into();
        let corrupt = serde_json::to_vec(&json).unwrap();
        fs::write(&path, &corrupt).unwrap();
        let page = History::new(app)
            .page(HistoryRequest::default())
            .await
            .unwrap();
        assert_eq!(page.excluded_receipts, 1);
        assert_eq!(page.reports, [old]);
        assert_eq!(fs::read(&path).unwrap(), corrupt);
    }

    #[tokio::test]
    async fn maximum_obj_retention_fits_the_existing_receipt_and_page_caps() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        let history = History::new(app.clone());
        let mut body = tasks::VALID_OBJ.to_owned();
        body.push_str(&" ".repeat(tasks::OBJ_BYTES - body.len()));
        let artifact = tasks::TASKS[6].artifact(&body).unwrap();
        let mut record_sizes = Vec::new();
        for n in 1..=PAGE as u64 + 1 {
            let mut row = report(n, "bounded OBJ");
            row.identity.repeats = 3;
            let third = row.cases[..tasks::TASKS.len()]
                .iter()
                .cloned()
                .map(|mut case| {
                    case.repeat = 3;
                    case
                })
                .collect::<Vec<_>>();
            row.cases.extend(third);
            for case in &mut row.cases {
                if case.task_id == "watertight-obj" {
                    case.reading.as_mut().unwrap().artifact = Some(artifact.clone());
                }
            }
            let data = serde_json::to_vec(&row).unwrap();
            assert!(data.len() as u64 <= RECORD_BYTES);
            record_sizes.push(data.len());
            assert_eq!(history.save(&row).await, SaveState::Saved);
        }
        let page = History::new(app)
            .page(HistoryRequest::default())
            .await
            .unwrap();
        assert_eq!(page.reports.len(), PAGE);
        assert_eq!(page.excluded_receipts, 0);
        assert!(page.before.is_some());
        assert_eq!(
            page.reports
                .iter()
                .flat_map(|row| &row.cases)
                .filter_map(|case| case.reading.as_ref()?.artifact.as_ref())
                .count(),
            PAGE * 3
        );
        let page_bytes = serde_json::to_vec(&page).unwrap().len();
        assert!(page_bytes < PAGE * RECORD_BYTES as usize + 4096);
        println!("maximum OBJ fixture: {} retained body bytes per receipt; max record {} bytes; {} rows serialized to {page_bytes} bytes",
            3 * tasks::OBJ_BYTES, record_sizes.into_iter().max().unwrap(), PAGE);
    }

    #[tokio::test]
    async fn revoked_waiter_cannot_release_running_history_reader() {
        use std::{
            sync::{
                atomic::{AtomicBool, AtomicUsize, Ordering},
                Condvar, Mutex,
            },
            time::Duration,
        };
        use tokio::{sync::oneshot, time::timeout};

        let temporary = tempfile::tempdir().unwrap();
        let history = History::new(temporary.path().join("app"));
        let row = report(1, "synthetic");
        let key = row.id.clone();
        assert_eq!(history.save(&row).await, SaveState::Saved);

        let open = Arc::new(AtomicBool::new(true));
        let checkpoints = Arc::new(AtomicUsize::new(0));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let (at_record, arrived) = oneshot::channel();
        let worker = {
            let history = history.clone();
            let open = open.clone();
            let checkpoints = checkpoints.clone();
            let release = release.clone();
            let at_record = Mutex::new(Some(at_record));
            let key = key.clone();
            tokio::spawn(async move {
                history
                    .page_while(
                        HistoryRequest {
                            before: None,
                            compare_to: Some(key),
                        },
                        move || {
                            if checkpoints.fetch_add(1, Ordering::Relaxed) == 2 {
                                // The worker has passed both admission checks
                                // and entered record() for the fixture anchor.
                                at_record.lock().unwrap().take().unwrap().send(()).unwrap();
                                let (hold, wake) = &*release;
                                let (released, _) = wake
                                    .wait_timeout_while(
                                        hold.lock().unwrap(),
                                        Duration::from_secs(3),
                                        |released| !*released,
                                    )
                                    .unwrap();
                                assert!(*released, "the fixture did not release the record worker");
                            }
                            open.load(Ordering::Acquire)
                        },
                    )
                    .await
            })
        };
        timeout(Duration::from_secs(2), arrived)
            .await
            .unwrap()
            .unwrap();
        open.store(false, Ordering::Release);
        worker.abort();
        assert!(matches!(worker.await, Err(error) if error.is_cancelled()));
        assert_eq!(history.reader.available_permits(), 0);
        let next = history.clone().page(HistoryRequest::default()).await;
        assert!(matches!(next, Err(error) if error.contains("still finishing")));
        assert_eq!(checkpoints.load(Ordering::Relaxed), 3);

        let (hold, wake) = &*release;
        *hold.lock().unwrap() = true;
        wake.notify_one();
        let free = timeout(
            Duration::from_secs(2),
            history.reader.clone().acquire_owned(),
        )
        .await
        .unwrap()
        .unwrap();
        drop(free);
        assert_eq!(
            checkpoints.load(Ordering::Relaxed),
            3,
            "no more files after revocation"
        );
        let page = history
            .page(HistoryRequest {
                before: None,
                compare_to: Some(key.clone()),
            })
            .await
            .unwrap();
        assert_eq!(page.reports.as_slice(), &[row]);
        assert_eq!(page.ranking.unwrap().cohort_anchor, key);
    }

    #[tokio::test]
    async fn durable_pagination_and_identity_separation_after_reopen() {
        let temporary = tempfile::tempdir().unwrap();
        let app = temporary.path().join("app");
        let history = History::new(app.clone());
        let seed = report(1, "seed");
        assert_eq!(history.save(&seed).await, SaveState::Saved);
        let mut fixture = report(2, "fixture");
        fixture.identity.origin = Origin::Fixture;
        assert_eq!(history.save(&fixture).await, SaveState::Saved);
        let mut canceled = report(3, "canceled");
        canceled.state = State::Canceled;
        assert_eq!(history.save(&canceled).await, SaveState::Saved);
        let mut changed = report(4, "changed");
        changed.identity.suite_sha256 = "9".repeat(64);
        assert_eq!(history.save(&changed).await, SaveState::Saved);
        let mut other = report(5, "other");
        other.identity.model_sha256 = "9".repeat(64);
        other.cases[0].reading.as_mut().unwrap().score.passed -= 1;
        assert_eq!(history.save(&other).await, SaveState::Saved);
        for (index, framing) in [(6, Framing::ReviewedChatMl), (7, Framing::ReviewedLlama3)] {
            let mut different = report(index, "different prompt framing");
            different.identity.framing = framing;
            assert_eq!(history.save(&different).await, SaveState::Saved);
        }
        for index in 8..=21 {
            let mut unavailable = report(index, "other boot");
            unavailable.identity.host_scope_sha256 = Some("8".repeat(64));
            assert_eq!(history.save(&unavailable).await, SaveState::Saved);
        }
        assert_eq!(history.save(&seed).await, SaveState::NotSaved);
        let reopened = History::new(app);
        let page = reopened
            .page(HistoryRequest {
                before: None,
                compare_to: Some(seed.id.clone()),
            })
            .await
            .unwrap();
        let rank = page.ranking.unwrap();
        assert_eq!(rank.matching_complete_runs, 2);
        assert_eq!(rank.entries[0].id, seed.id);
        assert_eq!(rank.entries[1].id, other.id);
        assert_eq!(page.reports.len(), PAGE);
        let previous = reopened
            .page(HistoryRequest {
                before: page.before,
                compare_to: None,
            })
            .await
            .unwrap();
        assert_eq!(previous.reports.len(), 21 - PAGE);
        assert_eq!(previous.reports.last().unwrap(), &seed);
    }

    #[tokio::test]
    async fn variant_receipts_round_trip_same_cohort_without_relabeling_legacy() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        let history = History::new(app.clone());
        let title = "example/Model";
        let mut prior = report(1, title);
        prior.identity.suite_sha256 = "0".repeat(64);
        let mut q4 = report(2, title);
        let mut q8 = report(3, title);
        for (row, quant, digest) in [(&mut q4, "Q4_K_M", "1"), (&mut q8, "Q8_0", "2")] {
            row.identity.model_sha256 = digest.repeat(64);
            row.model_variant = Some(serde_json::from_value(serde_json::json!({
                "repository": title, "revision": "3".repeat(40), "entryFile": format!("Model-{quant}.gguf"),
                "fileCount": 1, "filenameQuantization": quant,
            })).unwrap());
        }
        for row in [&prior, &q4, &q8] {
            assert_eq!(history.save(row).await, SaveState::Saved);
        }
        let receipt_bytes =
            fs::read(app.join(DIRECTORY).join(format!("{}.json", prior.id))).unwrap();
        let legacy: serde_json::Value = serde_json::from_slice(&receipt_bytes).unwrap();
        assert!(legacy.get("modelVariant").is_none());

        let mut malformed = q4.clone();
        malformed.started_ms = 4;
        malformed.id = format!("{:020}-{:032x}", 4, 4);
        malformed.model_variant = Some(
            serde_json::from_value(serde_json::json!({
                "repository": title, "revision": "3".repeat(40), "entryFile": "Model-Q4_K_M.gguf",
                "fileCount": 1, "filenameQuantization": "Q8_0",
            }))
            .unwrap(),
        );
        assert_eq!(history.save(&malformed).await, SaveState::NotSaved);
        let invalid_path = app.join(DIRECTORY).join(format!("{}.json", malformed.id));
        let bytes = serde_json::to_vec(&malformed).unwrap();
        fs::write(&invalid_path, &bytes).unwrap();
        fs::set_permissions(&invalid_path, fs::Permissions::from_mode(0o600)).unwrap();

        let reopened = History::new(app.clone());
        let ranking = reopened
            .page(HistoryRequest {
                before: None,
                compare_to: Some(q4.id.clone()),
            })
            .await
            .unwrap();
        assert_eq!(ranking.reports, [q8.clone(), q4.clone(), prior.clone()]);
        assert_eq!(ranking.excluded_receipts, 1);
        let ranked = ranking.ranking.unwrap();
        assert_eq!(ranked.matching_complete_runs, 2);
        assert_eq!(ranked.entries[0].model_variant, q8.model_variant);
        assert_eq!(ranked.entries[1].model_variant, q4.model_variant);
        assert_eq!(ranked.entries[0].model_sha256, q8.identity.model_sha256);
        assert_eq!(ranked.entries[1].model_sha256, q4.identity.model_sha256);
        let legacy = reopened
            .page(HistoryRequest {
                before: None,
                compare_to: Some(prior.id.clone()),
            })
            .await
            .unwrap()
            .ranking
            .unwrap();
        assert_eq!(legacy.matching_complete_runs, 1);
        assert!(legacy.entries[0].model_variant.is_none());
        assert_eq!(
            fs::read(app.join(DIRECTORY).join(format!("{}.json", prior.id))).unwrap(),
            receipt_bytes
        );
        assert_eq!(fs::read(invalid_path).unwrap(), bytes);
    }

    #[tokio::test]
    async fn accepted_scope_and_capacity_refusals_are_saved_but_never_ranked() {
        let temp = tempfile::tempdir().unwrap();
        let app = temp.path().join("app");
        let history = History::new(app.clone());
        let baseline = report(1, "baseline");
        assert_eq!(history.save(&baseline).await, SaveState::Saved);
        let mut changed_host = report(2, "host drift");
        changed_host.cases.clear();
        changed_host.identity.effective_context_tokens = None;
        assert!(!changed_host.check_preflight_scope(Some(&"8".repeat(64))));
        assert_eq!(changed_host.state, State::Failed);
        assert!(changed_host
            .cause
            .as_deref()
            .unwrap()
            .contains("no runner was started"));
        assert_eq!(history.save(&changed_host).await, SaveState::Saved);
        let mut changed_capacity = report(3, "capacity drift");
        changed_capacity.cases.clear();
        changed_capacity.state = State::Incomplete;
        changed_capacity.identity.effective_context_tokens = None;
        changed_capacity.refused_context_tokens = Some(4095);
        assert_eq!(history.save(&changed_capacity).await, SaveState::Saved);
        let mut impossible_success = changed_capacity.clone();
        impossible_success.state = State::Completed;
        assert_eq!(history.save(&impossible_success).await, SaveState::NotSaved);
        let page = History::new(app)
            .page(HistoryRequest {
                before: None,
                compare_to: Some(baseline.id.clone()),
            })
            .await
            .unwrap();
        assert_eq!(page.reports, [changed_capacity, changed_host, baseline]);
        assert_eq!(page.ranking.unwrap().matching_complete_runs, 1);
    }

    #[tokio::test]
    async fn healthy_page_and_board_recover_among_unsafe_rows_without_touching_them() {
        let temporary = tempfile::tempdir().unwrap();
        let app = temporary.path().join("app");
        let history = History::new(app.clone());
        let early = report(1, "healthy earlier");
        let late = report(5, "healthy later");
        let shared = report(2, "not private");
        let symlinked = report(3, "must not follow");
        let truncated = report(4, "damaged");
        let missing = report(8, "no longer present");
        for row in [&early, &late, &shared] {
            assert_eq!(history.save(row).await, SaveState::Saved);
        }
        let root = app.join(DIRECTORY);
        let leaf = |record: &Report| root.join(format!("{}.json", record.id));
        let shared_path = leaf(&shared);
        let original = fs::read(&shared_path).unwrap();
        fs::set_permissions(&shared_path, fs::Permissions::from_mode(0o644)).unwrap();
        let outside = temporary.path().join("outside-receipt");
        let outside_data = serde_json::to_vec(&symlinked).unwrap();
        fs::write(&outside, &outside_data).unwrap();
        fs::set_permissions(&outside, fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&outside, leaf(&symlinked)).unwrap();
        let incomplete = b"{\"id\":";
        fs::write(leaf(&truncated), incomplete).unwrap();
        fs::set_permissions(leaf(&truncated), fs::Permissions::from_mode(0o600)).unwrap();

        let page = history
            .page(HistoryRequest {
                before: None,
                compare_to: Some(late.id.clone()),
            })
            .await
            .unwrap();
        assert_eq!(page.reports, vec![late.clone(), early.clone()]);
        assert_eq!(page.excluded_receipts, 3);
        assert!(page.comparison_issue.is_none());
        let rank = page.ranking.unwrap();
        assert_eq!(rank.excluded_receipts, 3);
        assert_eq!(rank.matching_complete_runs, 2);
        assert_eq!(
            rank.entries
                .iter()
                .map(|row| row.id.as_str())
                .collect::<Vec<_>>(),
            vec![late.id.as_str(), early.id.as_str()]
        );

        for bad in [&shared, &symlinked, &truncated, &missing] {
            let page = history
                .page(HistoryRequest {
                    before: None,
                    compare_to: Some(bad.id.clone()),
                })
                .await
                .unwrap();
            assert_eq!(
                page.comparison_issue,
                Some(ComparisonIssue::AnchorUnavailable)
            );
            assert!(page.ranking.is_none());
            assert_eq!(page.excluded_receipts, 3);
            assert_eq!(page.reports, vec![late.clone(), early.clone()]);
        }
        let older = history
            .page(HistoryRequest {
                before: Some(symlinked.id.clone()),
                compare_to: None,
            })
            .await
            .unwrap();
        assert_eq!(older.excluded_receipts, 1);
        assert_eq!(older.reports, vec![early.clone()]);

        for time in 20..32 {
            let damaged = leaf(&report(time, "unreadable"));
            fs::write(&damaged, b"not a receipt").unwrap();
            fs::set_permissions(&damaged, fs::Permissions::from_mode(0o600)).unwrap();
        }
        let newest = history.page(HistoryRequest::default()).await.unwrap();
        assert!(newest.reports.is_empty());
        assert_eq!(newest.excluded_receipts, PAGE);
        assert_eq!(
            newest.before.as_deref(),
            Some(report(20, "unused").id.as_str())
        );
        let older = history
            .page(HistoryRequest {
                before: newest.before,
                compare_to: None,
            })
            .await
            .unwrap();
        assert_eq!(older.reports, vec![late, early]);
        assert_eq!(older.excluded_receipts, 3);
        assert!(older.before.is_none());

        assert_eq!(history.save(&symlinked).await, SaveState::NotSaved);
        assert_eq!(fs::read(&shared_path).unwrap(), original);
        assert_eq!(
            fs::metadata(&shared_path).unwrap().permissions().mode() & 0o777,
            0o644
        );
        assert_eq!(fs::read_link(leaf(&symlinked)).unwrap(), outside);
        assert_eq!(fs::read(&outside).unwrap(), outside_data);
        assert_eq!(fs::read(leaf(&truncated)).unwrap(), incomplete);
        assert_eq!(fs::read_dir(&root).unwrap().count(), 5 + PAGE);

        let redirected = temporary.path().join("redirected");
        std::os::unix::fs::symlink(&app, &redirected).unwrap();
        assert!(History::new(redirected.clone())
            .page(HistoryRequest::default())
            .await
            .is_err());
        assert!(History::new(redirected.join("absent"))
            .page(HistoryRequest::default())
            .await
            .is_err());
    }
}
