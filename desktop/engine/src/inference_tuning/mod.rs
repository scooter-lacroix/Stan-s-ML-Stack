//! Typed, opt-in inference benchmarking. No user service, path, executable,
//! address or prompt can be supplied by the renderer. Worker adapters are Rust
//! only and must use the same trusted native launch/cleanup authority as serving.
mod advisory;
mod contract;
mod history;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod host_scope;
pub mod llama_backend;
pub mod llama_protocol;
mod manager;
mod metrics;
mod runner;
use crate::inference_service::{MemoryApproval, MemoryReview};
pub use advisory::{AdvisoryReason, MeasuredAdvisory};
pub use contract::*;
pub use history::{
    HistoricalRun, History, HistoryPage, HistoryRequest, HistoryResult, HistoryStorage,
};
pub use manager::{InteractivePlan, ManagerAuthority};
pub use metrics::*;
use serde::Serialize;
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};
use tokio::{sync::watch, time::Instant};

pub type AdapterFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, Unavailable>> + Send + 'a>>;

/// The adapter must exclusively reserve a new benchmarking worker (no attach,
/// no reuse of active chat processes) and re-attest target+profile at launch.
/// Dropping the start future or worker requests stop of its exact process;
/// ordinary interruption drains owned work instead of relying on Drop.
pub trait TuningBackend: Send + Sync {
    fn inventory(&self) -> AdapterFuture<'_, Inventory>;

    /// One on-demand reading from the same kernel source as interactive launch.
    fn review_memory(&self, model_file_bytes: u64) -> AdapterFuture<'_, MemoryReview> {
        Box::pin(async move { Ok(MemoryReview::observe(model_file_bytes).await) })
    }

    /// A stop or deadline must stop preparation, join any owned verifier,
    /// and release its file handles and admission before resolving. The
    /// caller keeps this future alive while its cleanup finishes.
    fn prepare<'a>(
        &'a self,
        target: &'a Target,
        memory: MemoryApproval,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> AdapterFuture<'a, Box<dyn TuningSweep + 'a>>;
}

/// An ephemeral prepared authority held only by one benchmark run. Each
/// case still obtains a new isolated process, socket, and stop-on-drop lease.
pub trait TuningSweep: Send + Sync {
    /// On stop/deadline, drain any owned reads and stage any born child for
    /// cleanup. The caller awaits startup even after it stops admission and
    /// explicitly drains any worker returned late.
    fn start<'a>(
        &'a self,
        profile: &'a Profile,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> AdapterFuture<'a, Box<dyn TuningWorker>>;
}

pub trait TuningWorker: Send {
    /// Must run the exact tokenized prompt family with no remote requests or
    /// prompt-cache carryover. Attest this request's effective capacity before
    /// dispatch; metrics without that exact proof are never eligible.
    fn measure<'a>(
        &'a mut self,
        request: &'a mut RequestCapacity,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> AdapterFuture<'a, Sample>;
    /// A single kernel observation before stopping one successfully measured case.
    /// No per-token monitor or background task. No data is not equivalent to zero.
    fn process_peak_rss(&mut self) -> AdapterFuture<'_, Option<u64>>;
    fn stop(self: Box<Self>) -> AdapterFuture<'static, ()>;
    /// Completion here means exact cleanup was observed; it does not turn a
    /// canceled or failed startup into a valid measured sample.
    fn drain_after_interrupt(self: Box<Self>) -> AdapterFuture<'static, ()> {
        self.stop()
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CasePlan {
    pub kind: CaseKind,
    pub profile: Profile,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Plan {
    pub id: String,
    pub target: Target,
    pub workload: Workload,
    pub memory: MemoryReview,
    pub cases: Vec<CasePlan>,
    pub maximum_seconds: u64,
    pub warmups_per_case: u8,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Stage {
    Starting,
    WarmingUp,
    Measuring,
    Stopping,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub run_id: String,
    pub case_index: usize,
    pub case_count: usize,
    pub stage: Stage,
    pub recorded_samples: usize,
    pub samples_per_case: u8,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ProfileAction {
    Apply,
    Revert,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProfilePlan {
    pub id: String,
    pub target: Target,
    pub action: ProfileAction,
    pub before: Option<Profile>,
    pub after: Option<Profile>,
    #[serde(skip)]
    effective_context_tokens: u32,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProfileState {
    pub target_id: String,
    pub fingerprint: Fingerprint,
    pub active: Option<Profile>,
    pub can_revert: bool,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Workspace {
    #[serde(flatten)]
    pub inventory: Inventory,
    pub profiles: Vec<ProfileState>,
    /// The latest report that can still provide a profile candidate on a
    /// current verified target. Omitted when the snapshot cannot be read;
    /// explicit null means there is no eligible candidate. Not authorization.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_profile_run_id: Option<Option<String>>,
}

#[derive(Clone)]
struct Applied {
    target: Target,
    active: Profile,
    previous: Option<Profile>,
    can_revert: bool,
    effective_context_tokens: u32,
}

impl Applied {
    fn receipt(&self) -> ProfileState {
        ProfileState {
            target_id: self.target.id.clone(),
            fingerprint: self.target.fingerprint.clone(),
            active: Some(self.active.clone()),
            can_revert: self.can_revert,
        }
    }
}

#[derive(Default)]
struct State {
    sequence: u64,
    pending_review: Option<u64>,
    run_plan: Option<Plan>,
    profile_plan: Option<ProfilePlan>,
    active: Option<(String, watch::Sender<bool>)>,
    recent: Option<RunReport>,
    applied: Option<Applied>,
}

impl State {
    fn applied_for(&self, target: &Target) -> Option<&Applied> {
        self.applied
            .as_ref()
            .filter(|entry| &entry.target == target)
    }

    fn reviewed_run(&self, id: &str, acknowledged: bool) -> Result<MemoryApproval, String> {
        if self.active.is_some() {
            return Err("Finish or cancel the active benchmark.".into());
        }
        let plan = self
            .run_plan
            .as_ref()
            .filter(|plan| plan.id == id)
            .ok_or("The benchmark plan expired. Review the current settings again.")?;
        if plan.memory.requires_acknowledgement && !acknowledged {
            return Err(
                "Acknowledge the memory advisory for this reviewed benchmark before starting."
                    .into(),
            );
        }
        plan.memory
            .approve(acknowledged)
            .map_err(|error| error.to_string())
    }

    fn reserve_review(&mut self) -> Result<u64, String> {
        // Starting either review invalidates both old kinds, even when
        // this request is later rejected or dropped before its lookup ends.
        self.pending_review = None;
        self.run_plan = None;
        self.profile_plan = None;
        if self.active.is_some() {
            return Err("Finish or cancel the active benchmark.".into());
        }
        self.sequence = self
            .sequence
            .checked_add(1)
            .ok_or("The session has exhausted its benchmark plans; restart Desktop.")?;
        self.pending_review = Some(self.sequence);
        Ok(self.sequence)
    }

    fn finish_review(&mut self, reservation: u64) -> Result<String, String> {
        if self.pending_review != Some(reservation) {
            return Err("A newer benchmark or profile review replaced this request.".into());
        }
        self.pending_review = None;
        Ok(format!("tuning-{reservation}"))
    }
}

struct ActiveRun<'a> {
    owner: &'a InferenceTuning,
    id: String,
}
impl Drop for ActiveRun<'_> {
    fn drop(&mut self) {
        if let Ok(mut state) = self.owner.state.lock() {
            if state.active.as_ref().is_some_and(|(id, _)| id == &self.id) {
                if let Some((_, cancel)) = state.active.take() {
                    cancel.send_replace(true);
                }
            }
        }
    }
}

pub struct InferenceTuning {
    backend: Arc<dyn TuningBackend>,
    state: Mutex<State>,
}

impl InferenceTuning {
    pub fn new(backend: Arc<dyn TuningBackend>) -> Self {
        Self {
            backend,
            state: Mutex::default(),
        }
    }

    fn state(&self) -> Result<MutexGuard<'_, State>, String> {
        self.state
            .lock()
            .map_err(|_| "The benchmark session is unavailable.".into())
    }

    pub async fn inventory(&self) -> Inventory {
        tokio::time::timeout(Duration::from_secs(8), self.backend.inventory())
            .await
            .unwrap_or(Err(Unavailable::Deadline))
            .unwrap_or_else(Inventory::unavailable)
            .validated()
    }

    pub async fn workspace(&self) -> Workspace {
        let inventory = self.inventory().await;
        let (profiles, latest_profile_run_id) = self
            .state()
            .map(|state| {
                let profiles = state
                    .applied
                    .as_ref()
                    .filter(|entry| inventory.targets.contains(&entry.target))
                    .map(Applied::receipt)
                    .into_iter()
                    .collect();
                let recent = state.recent.as_ref().filter(|run| {
                    state.active.is_none()
                        && !run.cancelled
                        && inventory.targets.contains(&run.target)
                        && run.cases.iter().any(|entry| {
                            entry.kind == CaseKind::Candidate
                                && entry.comparable
                                && entry.matching(run.workload)
                        })
                });
                (
                    profiles,
                    inventory
                        .unavailable
                        .is_none()
                        .then(|| recent.map(|run| run.id.clone())),
                )
            })
            .unwrap_or_default();
        Workspace {
            inventory,
            profiles,
            latest_profile_run_id,
        }
    }

    async fn lookup(&self, id: &str) -> Result<Target, String> {
        if !valid_id(id) {
            return Err("The requested benchmark target is unknown.".into());
        }
        let current = self.inventory().await;
        if let Some(reason) = current.unavailable {
            return Err(reason.to_string());
        }
        current
            .targets
            .into_iter()
            .find(|target| target.id == id)
            .ok_or_else(|| Unavailable::IdentityChanged.to_string())
    }

    async fn memory_review(&self, model_file_bytes: u64) -> Result<MemoryReview, String> {
        let observed = tokio::time::timeout(
            Duration::from_secs(8),
            self.backend.review_memory(model_file_bytes),
        )
        .await
        .unwrap_or(Err(Unavailable::Deadline))
        .map_err(|reason| reason.to_string())?;
        if observed.model_file_bytes != model_file_bytes {
            return Err(Unavailable::IdentityChanged.to_string());
        }
        Ok(observed)
    }

    pub async fn preview(&self, request: RunRequest) -> Result<Plan, String> {
        let reservation = self.state()?.reserve_review()?;
        let target = self.lookup(&request.target_id).await?;
        let cases = runner::lay_out(&request, &target)?;
        let memory = self.memory_review(target.model_file_bytes).await?;
        let mut state = self.state()?;
        let plan = Plan {
            id: state.finish_review(reservation)?,
            target,
            workload: request.workload,
            memory,
            cases,
            maximum_seconds: RUN_SECONDS,
            warmups_per_case: 1,
        };
        state.run_plan = Some(plan.clone());
        Ok(plan)
    }

    /// Check before the view consumes its confirmation. It still needs the
    /// same plan id and performs the same check again when taking the plan.
    pub fn check_run_consent(&self, id: &str, acknowledged: bool) -> Result<(), String> {
        self.state()?.reviewed_run(id, acknowledged).map(drop)
    }

    pub async fn run(
        &self,
        id: &str,
        confirmed: bool,
        memory_acknowledged: bool,
        progress: &(dyn Fn(Progress) + Send + Sync),
    ) -> Result<RunReport, String> {
        if !confirmed || !valid_id(id) {
            return Err("Review and confirm an actual benchmark plan first.".into());
        }
        let (plan, memory, applied_context, mut cancel, _active) = {
            let mut state = self.state()?;
            let memory = state.reviewed_run(id, memory_acknowledged)?;
            let plan = state.run_plan.take().ok_or("The benchmark plan expired.")?;
            let applied_context = state
                .applied_for(&plan.target)
                .map(|entry| entry.effective_context_tokens);
            let (signal, cancel) = watch::channel(false);
            state.active = Some((id.to_owned(), signal));
            state.recent = None;
            let active = ActiveRun {
                owner: self,
                id: id.to_owned(),
            };
            (plan, memory, applied_context, cancel, active)
        };
        let (current, resources) = tokio::select! {
            biased;
            _ = cancel.wait_for(|cancelled| *cancelled) => return Err(Unavailable::Cancelled.to_string()),
            evidence = async { tokio::join!(self.lookup(&plan.target.id), self.memory_review(plan.target.model_file_bytes)) } => evidence,
        };
        if current? != plan.target {
            return Err(Unavailable::IdentityChanged.to_string());
        }
        memory
            .accept_current(resources?)
            .map_err(|_| Unavailable::MemoryReviewChanged.to_string())?;
        let (mut report, disputed_applied_context) = runner::run(
            &*self.backend,
            plan,
            memory,
            applied_context,
            &cancel,
            progress,
        )
        .await;
        let mut state = self.state()?;
        // The active run excludes concurrent profile reviews/mutations, but
        // remove only a profile whose exact authority this run captured.
        if disputed_applied_context
            && state
                .applied_for(&report.target)
                .is_some_and(|entry| Some(entry.effective_context_tokens) == applied_context)
        {
            state.applied = None;
            report.invalidated_profile = true;
        }
        state.recent = Some(report.clone());
        Ok(report)
    }

    pub fn cancel(&self, id: &str) -> bool {
        self.state()
            .ok()
            .and_then(|state| {
                state
                    .active
                    .as_ref()
                    .filter(|(active, _)| active == id)
                    .map(|(_, signal)| !signal.send_replace(true))
            })
            .unwrap_or(false)
    }

    pub async fn profile_preview(&self, request: ProfileRequest) -> Result<ProfilePlan, String> {
        let (reservation, target_id) = {
            let mut state = self.state()?;
            let reservation = state.reserve_review()?;
            let target_id = match &request {
                ProfileRequest::UseCandidate { run_id, .. } => state
                    .recent
                    .as_ref()
                    .filter(|run| &run.id == run_id)
                    .map(|run| run.target.id.clone())
                    .ok_or("Only the latest measured run can change the profile.")?,
                ProfileRequest::Revert { target_id } => target_id.clone(),
            };
            (reservation, target_id)
        };
        let current = self.lookup(&target_id).await?;
        let mut state = self.state()?;
        let id = state.finish_review(reservation)?;
        let applied = state.applied_for(&current);
        let before = applied.map(|entry| entry.active.clone());
        let (action, after, effective_context_tokens) = match request {
            ProfileRequest::UseCandidate { run_id, case_index } => {
                let measured=state.recent.as_ref().filter(|run|run.target==current && run.id==run_id && !run.cancelled)
                    .and_then(|run|run.cases.get(case_index))
                    .filter(|entry|entry.kind==CaseKind::Candidate && entry.comparable)
                    .ok_or("Only a complete, comparable measurement on this exact target can be applied.")?;
                if before.as_ref() == Some(&measured.profile) {
                    return Err(
                        "This measured profile is already active for future app-owned launches."
                            .into(),
                    );
                }
                let effective = measured
                    .effective_context_tokens
                    .filter(|context| {
                        applied.is_none_or(|prior| prior.effective_context_tokens == *context)
                    })
                    .ok_or_else(|| Unavailable::EffectiveContextUnverified.to_string())?;
                (
                    ProfileAction::Apply,
                    Some(measured.profile.clone()),
                    effective,
                )
            }
            ProfileRequest::Revert { .. } => {
                let prior = applied
                    .filter(|entry| entry.can_revert)
                    .ok_or("No current profile can be reverted for this target.")?;
                (
                    ProfileAction::Revert,
                    prior.previous.clone(),
                    prior.effective_context_tokens,
                )
            }
        };
        let plan = ProfilePlan {
            id,
            target: current,
            action,
            before,
            after,
            effective_context_tokens,
        };
        state.profile_plan = Some(plan.clone());
        Ok(plan)
    }

    pub async fn profile_apply(&self, id: &str, confirmed: bool) -> Result<ProfileState, String> {
        if !confirmed || !valid_id(id) {
            return Err("Review and confirm the profile change first.".into());
        }
        let selection = {
            let state = self.state()?;
            state
                .profile_plan
                .as_ref()
                .filter(|plan| plan.id == id)
                .map(|plan| plan.target.clone())
                .ok_or("The profile review expired. Prepare a new review.")?
        };
        if self.lookup(&selection.id).await? != selection {
            return Err(Unavailable::IdentityChanged.to_string());
        }
        let mut state = self.state()?;
        if state.active.is_some()
            || !state
                .profile_plan
                .as_ref()
                .is_some_and(|plan| plan.id == id)
        {
            return Err("The profile review expired. Prepare a new review.".into());
        }
        let ProfilePlan {
            target,
            action,
            before,
            after,
            effective_context_tokens,
            ..
        } = state
            .profile_plan
            .take()
            .ok_or("The profile review expired.")?;
        let can_revert = matches!(action, ProfileAction::Apply);
        // Only one exact stopped generation can authorize a next launch.
        // Replacing it cannot preserve a previous profile from another target.
        state.applied = after.clone().map(|active| Applied {
            target,
            active,
            previous: if can_revert { before } else { None },
            can_revert,
            effective_context_tokens,
        });
        Ok(ProfileState {
            target_id: selection.id,
            fingerprint: selection.fingerprint,
            active: after,
            can_revert,
        })
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn has_applied_profile(&self, id: &str) -> bool {
        self.state().is_ok_and(|state| {
            state
                .applied
                .as_ref()
                .is_some_and(|entry| entry.target.id == id)
        })
    }

    /// Call only from the verified app-owned foreground launch path, after
    /// re-attesting exact Target. Never use an old frontend selection here.
    pub fn profile_for(&self, target: &Target) -> Option<ProfileState> {
        self.state().ok()?.applied_for(target).map(Applied::receipt)
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn lower_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut hex = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut hex, "{byte:02x}").expect("writing to String cannot fail");
    }
    hex
}

#[cfg(test)]
mod tests;
