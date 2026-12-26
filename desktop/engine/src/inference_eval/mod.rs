//! Fixed local model evaluations, separate from performance tuning and chat.
//! No renderer-supplied programs, paths, prompts, model outputs or receipts.
mod history;
#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod pipeline_tests;
mod protocol;
mod tasks;
mod workload;
use workload::FixedWorkload;

pub use history::{History, HistoryPage, HistoryRequest, SaveState};
pub use protocol::{CaseFailure, Framing, Reading};
pub use tasks::{ArtifactEvidence, ArtifactFormat, Category, Score};

use crate::model_store::ModelVariantProvenance;
use crate::{
    inference_service::{MemoryReview, RUSTY_LLAMA_SOURCE_REVISION},
    inference_tuning::{Backend, ManagerAuthority, Target, Unavailable},
};
use serde::{Deserialize, Serialize};
use std::{
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::{sync::watch, time::Instant};

const MIN_CONTEXT: u32 = protocol::OUTPUT_TOKENS + 2;
const START_SECONDS: u64 = 90;
const REPEATS: [u8; 2] = [2, 3];
const VERSION: &str = "rusty-local-eval/3";
pub fn suite() -> Suite {
    Suite {
        version: VERSION,
        sha256: env!("RUSTY_EVAL_COHORT_SHA256").into(),
        repeats: REPEATS,
        tasks: tasks::TASKS
            .iter()
            .enumerate()
            .map(|(i, task)| TaskInfo {
                input_sha256: &FixedWorkload::current().input_sha256[i],
                id: task.id,
                label: task.label,
                category: task.category,
                checks: task.maximum(),
            })
            .collect(),
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Suite {
    pub version: &'static str,
    pub sha256: String,
    pub repeats: [u8; 2],
    pub tasks: Vec<TaskInfo>,
}
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TaskInfo {
    pub input_sha256: &'static str,
    pub id: &'static str,
    pub label: &'static str,
    pub category: Category,
    pub checks: u8,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReviewRequest {
    pub target_id: String,
    pub repeats: u8,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Review {
    pub id: String,
    pub target: Target,
    model_variant: ModelVariantProvenance,
    pub suite_version: &'static str,
    pub tasks_per_round: usize,
    pub tasks: Vec<TaskInfo>,
    pub suite_sha256: String,
    pub framing: Framing,
    pub repeats: u8,
    pub requests: usize,
    pub output_token_budget_per_request: u32,
    pub max_operation_seconds: u64,
    pub memory: MemoryReview,
    pub comparable_host_available: bool,
    #[serde(skip)]
    host_sha256: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum State {
    Completed,
    Incomplete,
    Canceled,
    Failed,
    CleanupUnconfirmed,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Origin {
    OwnedRustyLlama,
    // Deliberately never written by the product; validation will not rank it.
    Fixture,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Identity {
    pub origin: Origin,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fixed_workload: Option<FixedWorkload>,
    pub suite_sha256: String,
    pub protocol: String,
    pub framing: Framing,
    pub source_revision: String,
    pub runtime_sha256: String,
    pub model_sha256: String,
    pub host_scope_sha256: Option<String>,
    pub tuning_hardware_sha256: String,
    pub environment_sha256: String,
    pub requested_context_tokens: u32,
    pub effective_context_tokens: Option<u32>,
    pub configuration: String,
    pub repeats: u8,
}

impl Identity {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn comparable_with(&self, other: &Self) -> bool {
        self.origin == Origin::OwnedRustyLlama
            && self.origin == other.origin
            && self.host_scope_sha256.is_some()
            && self.host_scope_sha256 == other.host_scope_sha256
            && self.tuning_hardware_sha256 == other.tuning_hardware_sha256
            && self.environment_sha256 == other.environment_sha256
            && self.suite_sha256 == other.suite_sha256
            && self.fixed_workload == other.fixed_workload
            && self.protocol == other.protocol
            && self.framing == other.framing
            && self.source_revision == other.source_revision
            && self.runtime_sha256 == other.runtime_sha256
            && self.has_exact_context()
            && other.has_exact_context()
            && self.requested_context_tokens == other.requested_context_tokens
            && self.effective_context_tokens == other.effective_context_tokens
            && self.configuration == other.configuration
            && self.repeats == other.repeats
    }

    pub(super) fn has_exact_context(&self) -> bool {
        self.effective_context_tokens == Some(self.requested_context_tokens)
    }

    fn from_review(review: &Review) -> Result<Self, String> {
        let target = &review.target;
        let configuration = serde_json::to_string(&target.baseline)
            .map_err(|_| "The local configuration could not be identified.")?;
        Ok(Self {
            origin: Origin::OwnedRustyLlama,
            fixed_workload: Some(FixedWorkload::current().clone()),
            suite_sha256: review.suite_sha256.clone(),
            protocol: protocol::POLICY.into(),
            framing: review.framing,
            source_revision: RUSTY_LLAMA_SOURCE_REVISION.into(),
            runtime_sha256: target.fingerprint.runtime_sha256.clone(),
            model_sha256: target.fingerprint.model_receipt_sha256.clone(),
            host_scope_sha256: review.host_sha256.clone(),
            tuning_hardware_sha256: target.fingerprint.hardware_sha256.clone(),
            environment_sha256: target.fingerprint.environment_sha256.clone(),
            requested_context_tokens: target.max_context_tokens,
            effective_context_tokens: None,
            configuration,
            repeats: review.repeats,
        })
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Case {
    pub task_id: String,
    pub repeat: u8,
    pub reading: Option<Reading>,
    pub unavailable: Option<CaseFailure>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Report {
    pub id: String,
    pub started_ms: u64,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model_variant: Option<ModelVariantProvenance>,
    pub identity: Identity,
    pub state: State,
    pub cause: Option<String>,
    pub worker_peak_rss_bytes: Option<u64>,
    pub refused_context_tokens: Option<u32>,
    pub cases: Vec<Case>,
}

impl Report {
    fn observe(&mut self, attempt: protocol::Attempt) -> Result<Reading, CaseFailure> {
        if let Some(observed) = attempt.effective_context {
            if observed == self.identity.requested_context_tokens {
                self.identity.effective_context_tokens = Some(observed);
            } else {
                self.refused_context_tokens = Some(observed);
                return Err(CaseFailure::ContextChanged);
            }
        }
        attempt.result
    }

    fn check_preflight_scope(&mut self, current: Option<&str>) -> bool {
        if current == self.identity.host_scope_sha256.as_deref() {
            return true;
        }
        self.identity.host_scope_sha256 = None;
        self.state = State::Failed;
        self.cause=Some("The observed host scope changed since review. Review the setup again; no runner was started.".into());
        false
    }

    /// Unranked reports have no denominator. Genuine wrong answers are still
    /// completed measurements; transport/cleanup/truncation are not wrong answers.
    pub fn score(&self) -> Option<(u16, u16)> {
        if self.identity.origin != Origin::OwnedRustyLlama
            || self.state != State::Completed
            || !self.identity.has_exact_context()
            || self.refused_context_tokens.is_some()
        {
            return None;
        }
        if !REPEATS.contains(&self.identity.repeats) || !self.identity.valid_workload() {
            return None;
        }
        let expected = self
            .identity
            .roster_len()
            .checked_mul(usize::from(self.identity.repeats))?;
        if self.cases.len() != expected {
            return None;
        }
        self.cases
            .iter()
            .enumerate()
            .try_fold((0u16, 0u16), |(a, b), (i, c)| {
                let reading = c.reading.as_ref()?;
                let score = reading.score;
                let (id, checks, repeat) = self.identity.position(i);
                if c.task_id != id
                    || usize::from(c.repeat) != repeat
                    || c.unavailable.is_some()
                    || score.checks != checks
                    || score.passed > checks
                    || !self.identity.valid_artifact(id, reading)
                {
                    return None;
                }
                Some((
                    a.checked_add(u16::from(score.passed))?,
                    b.checked_add(u16::from(score.checks))?,
                ))
            })
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ResultReceipt {
    pub review_id: String,
    pub report: Report,
    pub storage: SaveState,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Stage {
    Starting,
    Warmup,
    Running,
    Stopping,
    Recording,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub id: String,
    pub stage: Stage,
    pub recorded: usize,
    pub total: usize,
}

#[derive(Default)]
struct RunState {
    pending: Option<String>,
    review: Option<Review>,
    active: Option<(String, watch::Sender<bool>)>,
}

#[derive(Default)]
pub struct Evaluation(Mutex<RunState>);

struct Active<'a> {
    evaluation: &'a Evaluation,
    id: &'a str,
}
impl Drop for Active<'_> {
    fn drop(&mut self) {
        let _ = self.evaluation.close(self.id);
    }
}

impl Evaluation {
    fn state(&self) -> MutexGuard<'_, RunState> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub async fn preview(
        &self,
        authority: &Arc<ManagerAuthority>,
        request: ReviewRequest,
    ) -> Result<Review, String> {
        let id = format!("eval-{}", random_id()?);
        {
            let mut state = self.state();
            if state.active.is_some() {
                return Err(
                    "Finish or cancel the active model evaluation before reviewing another.".into(),
                );
            }
            state.pending = Some(id.clone());
            state.review = None;
        }
        if !REPEATS.contains(&request.repeats) {
            return Err("Choose two or three full measured rounds.".into());
        }
        let (target, proof, model_variant) = authority
            .evaluation_target()
            .await
            .map_err(|error| error.to_string())?;
        if target.id != request.target_id || target.backend != Backend::LlamaCpp {
            return Err(Unavailable::IdentityChanged.to_string());
        }
        let framing = Framing::from_proof(proof)
            .ok_or_else(|| Unavailable::UnsupportedBackend.to_string())?;
        if target.max_context_tokens < MIN_CONTEXT {
            return Err("Choose a larger explicit context in Services, start it and stop it cleanly. Model evaluation reserves 512 output tokens plus the fully tokenized task.".into());
        }
        let expected = protocol::ExpectedSlot {
            requested: target.max_context_tokens,
            trained: target.model_training_context_tokens,
        };
        if !expected.possible(expected.requested) {
            return Err("The fixed evaluation must reproduce the exact requested context. Choose a context within the verified model’s training limit in Services, then start and stop it cleanly.".into());
        }
        let memory = MemoryReview::observe(target.model_file_bytes).await;
        let host_sha256 = history::host_scope().await;
        let suite = suite();
        let requests = suite.tasks.len() * usize::from(request.repeats);
        let review = Review {
            id: id.clone(),
            target,
            model_variant,
            suite_sha256: suite.sha256,
            suite_version: suite.version,
            tasks_per_round: suite.tasks.len(),
            tasks: suite.tasks,
            framing,
            repeats: request.repeats,
            requests,
            output_token_budget_per_request: protocol::OUTPUT_TOKENS,
            max_operation_seconds: START_SECONDS * 2
                + protocol::REQUEST_SECONDS * (requests as u64 + 1)
                + 8,
            memory,
            comparable_host_available: host_sha256.is_some(),
            host_sha256,
        };
        let mut state = self.state();
        if state.pending.as_deref() != Some(id.as_str()) {
            return Err("A newer local evaluation review replaced this plan.".into());
        }
        state.pending = None;
        state.review = Some(review.clone());
        Ok(review)
    }

    pub fn check_consent(&self, id: &str, memory_acknowledged: bool) -> Result<(), String> {
        self.state()
            .review
            .as_ref()
            .filter(|review| review.id == id)
            .ok_or("The evaluation plan expired. Review the current settings again.")?
            .memory
            .approve(memory_acknowledged)
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    pub fn cancel(&self, id: &str) -> bool {
        let state = self.state();
        state
            .active
            .as_ref()
            .filter(|(active, _)| active == id)
            .is_some_and(|(_, stop)| !stop.send_replace(true))
    }

    fn close(&self, id: &str) -> bool {
        let mut state = self.state();
        if state
            .active
            .as_ref()
            .is_some_and(|(active, _)| active == id)
        {
            return state.active.take().is_some_and(|(_, stop)| *stop.borrow());
        }
        false
    }

    pub async fn run(
        &self,
        authority: &Arc<ManagerAuthority>,
        review_id: &str,
        memory_acknowledged: bool,
        history: &History,
        emit: &(dyn Fn(Progress) + Send + Sync),
    ) -> Result<ResultReceipt, String> {
        let started_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|duration| u64::try_from(duration.as_millis()).ok())
            .ok_or("The local clock could not label this evaluation.")?;
        let id = format!("{started_ms:020}-{}", random_id()?);
        let (review, approval, cancel) = {
            let mut state = self.state();
            if state.active.is_some() {
                return Err("A local model evaluation is already running.".into());
            }
            let review = state
                .review
                .as_ref()
                .filter(|review| review.id == review_id)
                .ok_or("Review the exact local evaluation before starting.")?;
            let approval = review
                .memory
                .approve(memory_acknowledged)
                .map_err(|error| error.to_string())?;
            let review = state.review.take().expect("review was just checked");
            let (stop, cancel) = watch::channel(false);
            state.active = Some((review.id.clone(), stop));
            (review, approval, cancel)
        };
        let active = Active {
            evaluation: self,
            id: &review.id,
        };
        let mut report = Report {
            id,
            started_ms,
            model: review.target.model.clone(),
            model_variant: Some(review.model_variant.clone()),
            identity: Identity::from_review(&review)?,
            state: State::Failed,
            cause: None,
            worker_peak_rss_bytes: None,
            refused_context_tokens: None,
            cases: Vec::with_capacity(review.requests),
        };
        let update = |stage, recorded| {
            emit(Progress {
                id: review.id.clone(),
                stage,
                recorded,
                total: review.requests,
            })
        };
        update(Stage::Starting, 0);
        // Independent preflight must finish and drain any blocking verification
        // even when cancellation arrives. OwnedLlamaAuthority checks the same
        // cancellation token and its exact reviewed target/libraries throughout.
        let before = history::host_scope().await;
        let start_allowed = report.check_preflight_scope(before.as_deref());
        if start_allowed && !*cancel.borrow() {
            match authority
                .prepare_evaluation(
                    &review.target,
                    approval,
                    cancel.clone(),
                    Instant::now() + Duration::from_secs(START_SECONDS),
                )
                .await
            {
                Err(error) => {
                    report.state = start_state(error);
                    report.cause = Some(error.to_string());
                }
                Ok(sweep) => {
                    match sweep
                        .reserve(
                            &review.target.baseline,
                            cancel.clone(),
                            Instant::now() + Duration::from_secs(START_SECONDS),
                        )
                        .await
                    {
                        Err(error) => {
                            report.state = start_state(error);
                            report.cause = Some(error.to_string());
                        }
                        Ok(worker) => {
                            // The worker owns stop/reap and is Send-only.
                            // Pending measurement borrows only its already
                            // authenticated, shared-capable transport grant.
                            let grant = worker.grant().clone();
                            run_cases(review.repeats, &cancel, &update, &mut report, |task| {
                                protocol::measure(
                                    &grant,
                                    task,
                                    review.framing,
                                    protocol::ExpectedSlot {
                                        requested: review.target.max_context_tokens,
                                        trained: review.target.model_training_context_tokens,
                                    },
                                    cancel.clone(),
                                    Instant::now() + Duration::from_secs(protocol::REQUEST_SECONDS),
                                )
                            })
                            .await;
                            if !*cancel.borrow() {
                                report.worker_peak_rss_bytes = tokio::time::timeout(
                                    Duration::from_millis(250),
                                    grant.process_peak_rss(),
                                )
                                .await
                                .ok()
                                .flatten()
                                .filter(|bytes| *bytes > 0);
                            }
                            drop(grant);
                            update(Stage::Stopping, report.cases.len());
                            if !matches!(
                                tokio::time::timeout(
                                    Duration::from_secs(8),
                                    worker.drain_after_interrupt()
                                )
                                .await,
                                Ok(Ok(()))
                            ) {
                                report.state = State::CleanupUnconfirmed;
                                report.cause =
                                    Some("The evaluation worker did not confirm cleanup.".into());
                            }
                        }
                    }
                }
            }
        }
        if start_allowed && history::host_scope().await != before {
            // Quality scores remain visible per case, but the run is not
            // comparable on a host with a changed/unknown observation.
            report.identity.host_scope_sha256 = None;
        }
        // Disarm exact cancellation atomically at the final recording boundary.
        // A request accepted before this point never produces completed rank.
        if self.close(&review.id) && report.state != State::CleanupUnconfirmed {
            report.state = State::Canceled;
            report.cause = None;
        }
        drop(active);
        update(Stage::Recording, report.cases.len());
        let storage = history.save(&report).await;
        Ok(ResultReceipt {
            review_id: review.id,
            report,
            storage,
        })
    }
}

fn start_state(reason: Unavailable) -> State {
    match reason {
        Unavailable::Cancelled => State::Canceled,
        // WorkerUnavailable can be emitted by any phase; only a separate
        // supervisor can confirm whether there is no worker left to protect.
        _ => State::Failed,
    }
}

async fn run_cases<F>(
    repeats: u8,
    cancel: &watch::Receiver<bool>,
    update: &impl Fn(Stage, usize),
    report: &mut Report,
    mut measure: impl FnMut(&'static tasks::Task) -> F,
) where
    F: std::future::Future<Output = protocol::Attempt>,
{
    let expected = usize::from(repeats) * tasks::TASKS.len();
    // One identical but unscored request makes first-use overhead explicit.
    // If it cannot produce a valid response we have no measured cohort.
    update(Stage::Warmup, 0);
    if let Err(error) = report.observe(measure(&tasks::TASKS[0]).await) {
        report.state = if error == CaseFailure::Canceled {
            State::Canceled
        } else {
            State::Incomplete
        };
        report.cause=Some(match error {
            CaseFailure::ContextChanged=>"The worker's actual context did not match the verified evaluation limits. No task was submitted. Review the context again.".into(),
            CaseFailure::Context=>"The warm-up task and reply allowance do not fit the verified context, including its final reserved token.".into(),
            _=>format!("The unscored warm-up could not complete ({error:?})."),
        });
        return;
    }
    'rounds: for repeat in 1..=repeats {
        for task in tasks::TASKS {
            if *cancel.borrow() {
                break 'rounds;
            }
            update(Stage::Running, report.cases.len());
            let (reading, unavailable) = match report.observe(measure(task).await) {
                Ok(reading) => (Some(reading), None),
                Err(error) => (None, Some(error)),
            };
            report.cases.push(Case {
                task_id: task.id.into(),
                repeat,
                reading,
                unavailable,
            });
            // Do not retry a failed transport/timeout or continue sending
            // requests on uncertain identity. Output limit and context are
            // trustworthy local incomplete readings, not authority errors.
            if matches!(
                unavailable,
                Some(
                    CaseFailure::Canceled
                        | CaseFailure::ContextChanged
                        | CaseFailure::Transport
                        | CaseFailure::Deadline
                        | CaseFailure::Protocol
                )
            ) {
                break 'rounds;
            }
        }
    }
    report.state = if *cancel.borrow() {
        State::Canceled
    } else if report.cases.len() == expected && report.cases.iter().all(|c| c.reading.is_some()) {
        State::Completed
    } else {
        State::Incomplete
    };
}

pub(super) fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(
        String::with_capacity(bytes.len() * 2),
        |mut result, byte| {
            use std::fmt::Write as _;
            let _ = write!(result, "{byte:02x}");
            result
        },
    )
}
fn random_id() -> Result<String, String> {
    let mut value = [0u8; 16];
    getrandom::fill(&mut value)
        .map_err(|_| "The system could not allocate an evaluation identity.")?;
    Ok(hex(&value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::ready;

    #[test]
    fn the_real_evaluation_future_can_move_between_runtime_threads() {
        fn require_send<T: Send>(_: T) {}

        // Type-check the real authority and Evaluation::run, without ever
        // opening an owned endpoint or polling the future.
        let _compile_only =
            |evaluation: &Evaluation, authority: &Arc<ManagerAuthority>, history: &History| {
                require_send(evaluation.run(authority, "compile-only", false, history, &|_| {}));
            };
    }

    #[test]
    fn exact_cancel_is_single_acceptance_and_cannot_reach_later_work() {
        let state = Evaluation::default();
        let (tx, rx) = watch::channel(false);
        state.state().active = Some(("active-a".into(), tx));
        assert!(!state.cancel("stale"));
        assert!(!*rx.borrow());
        assert!(state.cancel("active-a"));
        assert!(!state.cancel("active-a"));
        assert!(*rx.borrow());
        assert!(state.close("active-a"));
        let (tx, rx) = watch::channel(false);
        state.state().active = Some(("active-b".into(), tx));
        assert!(!state.cancel("active-a"));
        assert!(!state.close("active-a"));
        assert!(!*rx.borrow());
    }

    pub(super) fn create_report() -> Report {
        Report {
            id: "fixture-no-save".into(),
            started_ms: 0,
            model: "Fixture not a real model".into(),
            model_variant: None,
            identity: Identity {
                origin: Origin::Fixture,
                fixed_workload: Some(FixedWorkload::current().clone()),
                suite_sha256: suite().sha256,
                protocol: protocol::POLICY.into(),
                framing: Framing::ReviewedChatMl,
                source_revision: "0".repeat(40),
                runtime_sha256: "1".repeat(64),
                model_sha256: "2".repeat(64),
                host_scope_sha256: None,
                tuning_hardware_sha256: "3".repeat(64),
                environment_sha256: "4".repeat(64),
                requested_context_tokens: 1024,
                effective_context_tokens: None,
                configuration: "{}".into(),
                repeats: 2,
            },
            state: State::Failed,
            cause: None,
            worker_peak_rss_bytes: None,
            refused_context_tokens: None,
            cases: Vec::new(),
        }
    }

    fn good(task: &tasks::Task) -> Reading {
        Reading {
            score: Score {
                passed: task.maximum(),
                checks: task.maximum(),
            },
            artifact: task.artifact(tasks::VALID_OBJ),
            elapsed_us: 7,
            first_text_us: 4,
            input_tokens: 80,
            output_tokens: 32,
        }
    }

    #[tokio::test]
    async fn warmup_unscored_fixed_round_order_and_fixture_is_not_comparable() {
        let (_stop, cancel) = watch::channel(false);
        let mut report = create_report();
        let mut requests = Vec::new();
        run_cases(2, &cancel, &|_, _| {}, &mut report, |task| {
            requests.push(task.id);
            ready(protocol::Attempt {
                effective_context: Some(1024),
                result: Ok(good(task)),
            })
        })
        .await;
        assert_eq!(requests.len(), 1 + tasks::TASKS.len() * 2);
        assert_eq!(requests[0], tasks::TASKS[0].id);
        for round in 0..2 {
            assert_eq!(
                requests[1 + round * tasks::TASKS.len()..1 + (round + 1) * tasks::TASKS.len()],
                tasks::TASKS.iter().map(|task| task.id).collect::<Vec<_>>()
            );
        }
        assert_eq!(report.state, State::Completed);
        assert!(report.score().is_none());
    }

    #[tokio::test]
    async fn live_capacity_drift_stops_at_first_mismatch_and_preserves_previous_valid_evidence() {
        let (_stop, cancel) = watch::channel(false);
        let mut report = create_report();
        let mut requests = 0;
        run_cases(2, &cancel, &|_, _| {}, &mut report, |task| {
            requests += 1;
            ready(protocol::Attempt {
                effective_context: Some(if requests == 3 { 1023 } else { 1024 }),
                result: if requests == 3 {
                    Err(CaseFailure::ContextChanged)
                } else {
                    Ok(good(task))
                },
            })
        })
        .await;
        assert_eq!(requests, 3); // unscored warmup, first task, mismatch on second.
        assert_eq!(report.identity.effective_context_tokens, Some(1024));
        assert_eq!(report.refused_context_tokens, Some(1023));
        assert_eq!(report.state, State::Incomplete);
        assert!(report.cases[0].reading.is_some());
        assert_eq!(
            report.cases[1].unavailable,
            Some(CaseFailure::ContextChanged)
        );
        assert!(report.score().is_none());
    }

    #[tokio::test]
    async fn truncation_keeps_partial_evidence_but_protocol_failure_and_cancellation_stop_sends() {
        let (_stop, cancel) = watch::channel(false);
        let mut report = create_report();
        let mut count = 0;
        run_cases(2, &cancel, &|_, _| {}, &mut report, |task| {
            count += 1;
            ready(protocol::Attempt {
                effective_context: Some(1024),
                result: if count == 2 {
                    Err(CaseFailure::Truncated)
                } else if count == 4 {
                    Err(CaseFailure::Protocol)
                } else {
                    Ok(good(task))
                },
            })
        })
        .await;
        assert_eq!(count, 4);
        assert_eq!(report.state, State::Incomplete);
        assert_eq!(report.cases.len(), 3);
        assert_eq!(report.cases[0].unavailable, Some(CaseFailure::Truncated));
        assert_eq!(report.cases[2].unavailable, Some(CaseFailure::Protocol));
        assert!(report.score().is_none());

        let (stop, cancel) = watch::channel(false);
        let mut report = create_report();
        let mut count = 0;
        run_cases(2, &cancel, &|_, _| {}, &mut report, |task| {
            count += 1;
            if count == 3 {
                stop.send_replace(true);
            }
            ready(protocol::Attempt {
                effective_context: Some(1024),
                result: Ok(good(task)),
            })
        })
        .await;
        assert_eq!(count, 3);
        assert_eq!(report.state, State::Canceled);
        assert!(report.score().is_none());
    }
}
