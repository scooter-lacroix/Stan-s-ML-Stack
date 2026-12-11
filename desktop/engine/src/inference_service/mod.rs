//! Local inference lifecycle. The WebView chooses only a reviewed model ID
//! and typed options. Native code owns the executable, local socket credentials,
//! request routing, and every process group it stops.
mod memory;
pub(crate) mod prompt_format;
mod types;
pub use memory::{CgroupState, MemoryApproval, MemoryReview};
pub use prompt_format::{
    BuiltInPromptFormat, PromptFormatProof, PromptFormatProvenance, PromptFormatRequest,
};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod artifact;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod fork_payload;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod owner_install;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod readiness;

use crate::Host;
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};
use tokio::sync::watch;
pub use types::*;

/// Exact owner release; local state and installer output cannot select a
/// different publisher, build, or archive.
pub const RUSTY_LLAMA_SOURCE_REVISION: &str = "8317454b64456fd372b21f6218f435376578b49c";
pub const RUSTY_LLAMA_ARCHIVE_SHA256: &str =
    "2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7";

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const BUSY: &str = "Stop the current Rusty Stack service before starting another inference worker.";

#[derive(Clone)]
pub struct ReadyConnection {
    backend: Backend,
    fingerprint: Arc<ServiceFingerprint>,
    grant: crate::inference_http::OwnedHttpGrant,
    invalidation: watch::Receiver<bool>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    observed_slot_context_tokens: Option<u32>,
}

impl ReadyConnection {
    pub fn backend(&self) -> Backend {
        self.backend
    }
    pub fn fingerprint(&self) -> &ServiceFingerprint {
        &self.fingerprint
    }
    pub fn owned_http_grant(&self) -> Result<crate::inference_http::OwnedHttpGrant, ServiceError> {
        if *self.invalidation.borrow() {
            return Err(stale_service());
        }
        Ok(self
            .grant
            .clone()
            .with_prompt_format(self.fingerprint.prompt_format))
    }
    /// Capture the identity to compare with the eventual exact stop receipt.
    /// This does not itself prove worker cleanup or publish a stopped baseline.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn baseline_evidence(&self, service_id: &str) -> StoppedServiceEvidence {
        StoppedServiceEvidence {
            service_id: service_id.to_owned(),
            fingerprint: self.fingerprint.as_ref().clone(),
            observed_slot_context_tokens: self.observed_slot_context_tokens,
        }
    }

    pub fn invalidated(&self) -> watch::Receiver<bool> {
        self.invalidation.clone()
    }
}

pub struct InferenceServices {
    host: Host,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    home: PathBuf,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    verification: Arc<tokio::sync::Semaphore>,
    shared: Arc<Shared>,
}

struct Shared {
    slot: Mutex<Option<Slot>>,
    last_ready_stop: Mutex<Option<StoppedServiceEvidence>>,
}

struct Slot {
    snapshots: watch::Sender<Snapshot>,
    stop: watch::Sender<bool>,
    connection: Option<ReadyConnection>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    cleanup_uncertain: bool,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    ready_baseline: Option<StoppedServiceEvidence>,
}

impl Slot {
    fn busy(&self) -> bool {
        let busy = !self.snapshots.borrow().phase.is_terminal();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let busy = busy || self.cleanup_uncertain;
        busy
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Option<Slot>> {
        self.slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn last_ready_stop(&self) -> MutexGuard<'_, Option<StoppedServiceEvidence>> {
        self.last_ready_stop
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn request_stop(&self, id: &str, purpose: Purpose) -> Result<Snapshot, ServiceError> {
        let mut slot = self.lock();
        let user = slot.as_mut().ok_or_else(stale_service)?;
        let snapshot = user.snapshots.borrow();
        if snapshot.id != id || snapshot.purpose != purpose {
            return Err(stale_service());
        }
        if snapshot.phase.is_terminal() || snapshot.phase == Phase::Stopping {
            return Ok(snapshot.clone());
        }
        drop(snapshot);
        user.connection = None;
        user.stop.send_replace(true);
        user.snapshots.send_modify(|s| {
            s.revision += 1;
            s.phase = Phase::Stopping;
            s.detail = "Stopping the owned service and its processes…".into();
        });
        let stopping = user.snapshots.borrow().clone();
        Ok(stopping)
    }

    fn ready(&self, id: &str, purpose: Purpose) -> Result<ReadyConnection, ServiceError> {
        let slot = self.lock();
        let current = slot.as_ref().ok_or_else(stale_service)?;
        let snapshot = current.snapshots.borrow();
        if snapshot.id != id || snapshot.purpose != purpose {
            return Err(stale_service());
        }
        match &current.connection {
            Some(connection) if snapshot.phase == Phase::Ready && !*current.stop.borrow() => {
                Ok(connection.clone())
            }
            _ => Err(ServiceError::Unavailable(
                "The owned service is not ready.".into(),
            )),
        }
    }
}

fn stale_service() -> ServiceError {
    ServiceError::Stale("This service is no longer the owned active session.".into())
}

fn stale_baseline() -> ServiceError {
    ServiceError::Stale("The proven local baseline has changed. Start and cleanly stop an interactive service again before tuning.".into())
}

/// Rust-only one-sweep verifier. No reopening by an untrusted path, no
/// serialization, no process or socket is cached.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) struct SweepInputs {
    authority: Arc<Shared>,
    baseline: StoppedServiceEvidence,
    model: ServiceModel,
    seed: SweepSeed,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[derive(Clone)]
pub(super) struct SweepSeed {
    artifact: artifact::Artifact,
    store: crate::model_store::ModelStore,
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
struct SweepSeed;

pub struct StartedService {
    pub initial: Snapshot,
    pub updates: watch::Receiver<Snapshot>,
}

impl InferenceServices {
    pub fn new(host: Host, home: PathBuf) -> Self {
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = home;
        Self {
            host,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            home,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            verification: Arc::new(tokio::sync::Semaphore::new(1)),
            shared: Arc::new(Shared {
                slot: Mutex::new(None),
                last_ready_stop: Mutex::new(None),
            }),
        }
    }

    pub async fn inventory(&self) -> Inventory {
        let llama = match support(self.host, Backend::RustyLlama) {
            Ok(()) => self.inspect_llama().await,
            Err(detail) => unavailable(Backend::RustyLlama, Availability::Unsupported, detail),
        };
        let vllm = vllm_availability(self.host);
        Inventory {
            backends: [llama, vllm],
        }
    }

    async fn inspect_llama(&self) -> BackendInfo {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let home = self.home.clone();
            let Ok(verification) = self.verification.clone().try_acquire_owned() else {
                return unavailable(
                    Backend::RustyLlama,
                    Availability::Unverified,
                    RUNTIME_CHECK_BUSY,
                );
            };
            let inspected = tokio::task::spawn_blocking(move || {
                let _verification = verification;
                artifact::hint(&home)
            })
            .await;
            match inspected {
                Ok(Ok(())) => detected_llama(),
                Ok(Err(error)) => {
                    let state = if matches!(error, ServiceError::Missing(_)) {
                        Availability::Missing
                    } else {
                        Availability::Unverified
                    };
                    unavailable(Backend::RustyLlama, state, error.to_string())
                }
                Err(_) => unavailable(
                    Backend::RustyLlama,
                    Availability::Unverified,
                    "Could not inspect the managed Rusty Llama installation.",
                ),
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        unavailable(
            Backend::RustyLlama,
            Availability::Unsupported,
            "No pinned native release on this platform.",
        )
    }

    /// Explicit read-only integrity check; not launch or readiness authority.
    /// Receipts are never reused in startup or tuning admissions.
    pub async fn verify_runtime(
        &self,
        stop: watch::Receiver<bool>,
    ) -> Result<BackendInfo, ServiceError> {
        support(self.host, Backend::RustyLlama)
            .map_err(|reason| ServiceError::Unavailable(reason.into()))?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let permit = self
                .verification
                .clone()
                .try_acquire_owned()
                .map_err(|_| ServiceError::Busy(RUNTIME_CHECK_BUSY.into()))?;
            if self.has_active_worker() {
                return Err(ServiceError::Busy(
                    "Stop the local service before checking runtime files.".into(),
                ));
            }
            linux::verify_runtime(self.home.clone(), stop, permit).await?;
            Ok(BackendInfo {
                backend: Backend::RustyLlama,
                state: Availability::Available,
                detail: "Finished checking the pinned Rusty Llama files. Starting checks the bytes again; no service, GPU, or model was tested.".into(),
                provenance: Some(Provenance {
                    version: "llama-hip-8317454b (ROCm 7.2.1)",
                    revision: RUSTY_LLAMA_SOURCE_REVISION,
                    artifact_sha256: RUSTY_LLAMA_ARCHIVE_SHA256,
                    verification: Verification::PinnedArtifact,
                }),
                options: ServiceSettings::options(),
            })
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = stop;
            Err(ServiceError::Unavailable(
                "No pinned native release on this platform.".into(),
            ))
        }
    }

    pub fn new_review_id() -> Result<String, ServiceError> {
        random_hex::<16>()
    }

    pub fn validate_start_review(&self, request: &StartRequest) -> Result<(), ServiceError> {
        support(self.host, request.backend)
            .map_err(|reason| ServiceError::Unavailable(reason.into()))?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        request.settings.validate()?;
        Ok(())
    }

    // Only the desktop's exact, reviewed interactive adapter uses this
    // method. Benchmark launches carry their existing distinct admission.
    pub(crate) fn start_reviewed(
        &self,
        request: StartRequest,
        model: ServiceModel,
        baseline: Option<(&str, &str)>,
        memory: MemoryApproval,
    ) -> Result<StartedService, ServiceError> {
        let baseline = baseline
            .map(|(id, gpu)| self.baseline_for(&request, id, gpu))
            .transpose()?;
        self.start_owned(
            request,
            model,
            Purpose::Interactive,
            baseline,
            Some(memory),
            None,
        )
    }

    pub fn start(
        &self,
        request: StartRequest,
        model: ServiceModel,
    ) -> Result<StartedService, ServiceError> {
        self.start_owned(request, model, Purpose::Interactive, None, None, None)
    }

    /// Apply an accepted profile to the next explicitly requested interactive
    /// launch. A stale baseline or changed selectors cannot silently fall back.
    pub fn start_interactive_matching_scope(
        &self,
        request: StartRequest,
        model: ServiceModel,
        expected_service_id: &str,
        expected_gpu_scope_sha256: &str,
    ) -> Result<StartedService, ServiceError> {
        let baseline =
            self.baseline_for(&request, expected_service_id, expected_gpu_scope_sha256)?;
        self.start_owned(
            request,
            model,
            Purpose::Interactive,
            Some(baseline),
            None,
            None,
        )
    }

    pub fn status(&self) -> Option<Snapshot> {
        self.shared
            .lock()
            .as_ref()
            .map(|slot| slot.snapshots.borrow().clone())
    }

    /// Includes a worker whose cleanup cannot yet be safely confirmed.
    /// This does not allocate or copy its diagnostics.
    /// Backend-only wait on the current owned worker; not an IPC subscription.
    pub fn current_worker_updates(&self) -> Option<watch::Receiver<Snapshot>> {
        self.shared
            .lock()
            .as_ref()
            .map(|slot| slot.snapshots.subscribe())
    }

    /// Check only the exact managed owner release in this process namespace.
    /// No model, fallback executable, device, or service is opened by this check.
    pub async fn check_runtime_dependencies(
        &self,
        stop: watch::Receiver<bool>,
    ) -> Result<RuntimeDependencyCheck, ServiceError> {
        if support(self.host, Backend::RustyLlama).is_err() {
            return Ok(RuntimeDependencyState::Unsupported.into());
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let permit = self
                .verification
                .clone()
                .try_acquire_owned()
                .map_err(|_| ServiceError::Busy(RUNTIME_CHECK_BUSY.into()))?;
            if self.has_active_worker() {
                return Err(ServiceError::Busy(
                    "Stop the local service before checking runtime dependencies.".into(),
                ));
            }
            linux::dependency_check::check(self.home.clone(), stop, permit).await
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = stop;
            Ok(RuntimeDependencyState::Unsupported.into())
        }
    }

    pub fn has_active_worker(&self) -> bool {
        self.shared.lock().as_ref().is_some_and(Slot::busy)
    }

    pub fn stop(&self, id: &str) -> Result<Snapshot, ServiceError> {
        self.shared.request_stop(id, Purpose::Interactive)
    }

    /// Backend-only. The caller can never choose a host, URL, or credential.
    pub fn owned_http_grant(
        &self,
        id: &str,
    ) -> Result<crate::inference_http::OwnedHttpGrant, ServiceError> {
        self.ready_connection(id)?.owned_http_grant()
    }

    /// A clean, previously prepared interactive service is evidence of its
    /// model and exact runtime settings only. It is not a device or peak-RSS
    /// attestation and contains no live credential.
    pub fn latest_ready_stopped_fingerprint(&self) -> Option<ServiceFingerprint> {
        self.latest_ready_stopped().map(|item| item.fingerprint)
    }

    pub fn latest_ready_stopped(&self) -> Option<StoppedServiceEvidence> {
        self.shared.last_ready_stop().clone()
    }

    /// Read only the exact managed GPU selector receipt and ordered launch
    /// variables, without hardware probing or another full artifact hash.
    pub fn current_gpu_scope_sha256(&self) -> Result<String, ServiceError> {
        support(self.host, Backend::RustyLlama)
            .map_err(|reason| ServiceError::Unavailable(reason.into()))?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        return artifact::current_scope_digest(&self.home);
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err(ServiceError::Unavailable(
            "No qualified native Rusty Llama release.".into(),
        ))
    }

    /// Confirm cleanup of the already-stopped exact interactive worker
    /// before releasing a local external request reservation.
    pub(crate) async fn wait_after_stopping_messages(&self, id: &str) -> Result<(), ServiceError> {
        let mut updates = {
            let state = self.shared.lock();
            let Some(slot) = state.as_ref() else {
                return Ok(());
            };
            let snapshot = slot.snapshots.borrow();
            // A replacement can only be admitted after confirmed cleanup.
            // Do not watch or stop that unrelated worker.
            if snapshot.id != id {
                return Ok(());
            }
            if snapshot.purpose != Purpose::Interactive
                || (snapshot.phase != Phase::Stopping && !snapshot.phase.is_terminal())
            {
                return Err(stale_service());
            }
            slot.snapshots.subscribe()
        };
        updates
            .wait_for(|snapshot| snapshot.phase.is_terminal())
            .await
            .map_err(|_| stale_service())?;
        let state = self.shared.lock();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if state
            .as_ref()
            .is_some_and(|slot| slot.snapshots.borrow().id == id && slot.cleanup_uncertain)
        {
            return Err(ServiceError::Failed(
                "The exact local worker cleanup could not be confirmed.".into(),
            ));
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = state;
        Ok(())
    }

    /// Backend-only. Never serialize the address, secret, or watch receiver
    /// together as an IPC object. Consumers race I/O against invalidation.
    pub fn ready_connection(&self, id: &str) -> Result<ReadyConnection, ServiceError> {
        self.shared.ready(id, Purpose::Interactive)
    }

    pub fn reserve_tuning_worker(
        &self,
        request: StartRequest,
        model: ServiceModel,
    ) -> Result<TuningWorker, ServiceError> {
        self.start_tuning(request, model, None, None)
    }

    /// Reserve a separate worker bound atomically to the same observed,
    /// stopped service, then verify its effective selectors before spawn.
    pub fn reserve_tuning_worker_matching_scope(
        &self,
        request: StartRequest,
        model: ServiceModel,
        expected_service_id: &str,
        expected_gpu_scope_sha256: &str,
    ) -> Result<TuningWorker, ServiceError> {
        let baseline =
            self.baseline_for(&request, expected_service_id, expected_gpu_scope_sha256)?;
        self.start_tuning(request, model, Some(baseline), None)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn verify_sweep_inputs(
        &self,
        model: ServiceModel,
        store: crate::model_store::ModelStore,
        baseline: StoppedServiceEvidence,
        cancelled: impl Fn() -> bool,
    ) -> Result<SweepInputs, ServiceError> {
        support(self.host, Backend::RustyLlama)
            .map_err(|reason| ServiceError::Unavailable(reason.into()))?;
        let _permit = self.verification.try_acquire().map_err(|_| {
            ServiceError::Busy("The pinned runtime is already being checked.".into())
        })?;
        let fp = &baseline.fingerprint;
        if model.id() != fp.model_id
            || model.qualify_prompt(fp.prompt_format.request())? != fp.prompt_format
            || self.latest_ready_stopped().as_ref() != Some(&baseline)
        {
            return Err(stale_baseline());
        }
        let artifact =
            artifact::discover_cancelable(&self.home, &cancelled)?.sweep_case(&self.home)?;
        if artifact::scope_digest(&artifact.gpu_environment) != fp.gpu_scope_sha256
            || self.latest_ready_stopped().as_ref() != Some(&baseline)
        {
            return Err(stale_baseline());
        }
        model.check_sweep_case(&store)?;
        if cancelled() {
            return Err(ServiceError::Canceled("Sweep preparation canceled.".into()));
        }
        Ok(SweepInputs {
            authority: self.shared.clone(),
            baseline,
            model,
            seed: SweepSeed { artifact, store },
        })
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn reserve_verified_sweep_case(
        &self,
        request: StartRequest,
        sweep: &SweepInputs,
    ) -> Result<TuningWorker, ServiceError> {
        if !Arc::ptr_eq(&self.shared, &sweep.authority)
            || request.model_id != sweep.baseline.fingerprint.model_id
        {
            return Err(stale_baseline());
        }
        self.start_tuning(
            request,
            sweep.model.clone_for_sweep(),
            Some(sweep.baseline.clone()),
            Some(sweep.seed.clone()),
        )
    }

    fn baseline_for(
        &self,
        request: &StartRequest,
        expected_service_id: &str,
        expected_gpu_scope_sha256: &str,
    ) -> Result<StoppedServiceEvidence, ServiceError> {
        self.latest_ready_stopped()
            .filter(|evidence| {
                evidence.service_id == expected_service_id
                    && evidence.fingerprint.gpu_scope_sha256 == expected_gpu_scope_sha256
                    && evidence.fingerprint.model_id == request.model_id
            })
            .ok_or_else(stale_baseline)
    }

    fn start_tuning(
        &self,
        request: StartRequest,
        model: ServiceModel,
        baseline: Option<StoppedServiceEvidence>,
        sweep: Option<SweepSeed>,
    ) -> Result<TuningWorker, ServiceError> {
        let started = self.start_owned(request, model, Purpose::Tuning, baseline, None, sweep)?;
        Ok(TuningWorker {
            shared: self.shared.clone(),
            id: started.initial.id,
            snapshots: started.updates,
        })
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn start_owned(
        &self,
        request: StartRequest,
        model: ServiceModel,
        purpose: Purpose,
        baseline: Option<StoppedServiceEvidence>,
        memory: Option<MemoryApproval>,
        sweep: Option<SweepSeed>,
    ) -> Result<StartedService, ServiceError> {
        support(self.host, request.backend)
            .map_err(|reason| ServiceError::Unavailable(reason.into()))?;
        request.settings.validate()?;
        if request.model_id != model.id {
            return Err(ServiceError::Invalid(
                "The chosen model no longer matches its verified handle.".into(),
            ));
        }
        let prompt_format = model.qualify_prompt(request.prompt_format)?;
        if baseline
            .as_ref()
            .is_some_and(|prior| prior.fingerprint.prompt_format != prompt_format)
        {
            return Err(stale_baseline());
        }
        let verification = self.verification.clone().try_acquire_owned().map_err(|_| {
            ServiceError::Busy(
                "The pinned runtime is already being checked. Try again after it finishes.".into(),
            )
        })?;
        let Initial { started, stop } = self.admit(
            request.backend,
            model.id.clone(),
            purpose,
            baseline.as_ref(),
            prompt_format,
        )?;
        let key = started.initial.id.clone();
        let owner = self.shared.clone();
        let home = self.home.clone();
        let lease = linux::RunLease {
            id: key,
            shared: owner,
            stop,
            expected_scope: baseline.map(|item| item.fingerprint.gpu_scope_sha256),
            prompt_format,
            memory,
        };
        tokio::spawn(linux::run(
            lease,
            home,
            model,
            request.settings,
            verification,
            sweep,
        ));
        Ok(started)
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    fn start_owned(
        &self,
        request: StartRequest,
        _model: ServiceModel,
        _purpose: Purpose,
        _baseline: Option<StoppedServiceEvidence>,
        _memory: Option<MemoryApproval>,
        _sweep: Option<SweepSeed>,
    ) -> Result<StartedService, ServiceError> {
        Err(ServiceError::Unavailable(
            support(self.host, request.backend)
                .err()
                .unwrap_or("No pinned inference runtime is available on this platform.")
                .into(),
        ))
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn admit(
        &self,
        backend: Backend,
        model_id: String,
        purpose: Purpose,
        baseline: Option<&StoppedServiceEvidence>,
        prompt_format: PromptFormatProof,
    ) -> Result<Initial, ServiceError> {
        let mut slot = self.shared.lock();
        if slot.as_ref().is_some_and(Slot::busy) {
            return Err(ServiceError::Busy(BUSY.into()));
        }
        if baseline.is_some_and(|request| self.shared.last_ready_stop().as_ref() != Some(request)) {
            return Err(stale_baseline());
        }
        let id = random_hex::<16>()?;
        if purpose == Purpose::Interactive {
            self.shared.last_ready_stop().take();
        }
        let initial = Snapshot {
            id,
            revision: 0,
            backend,
            model_id,
            purpose,
            phase: Phase::Starting,
            prompt_format: Some(prompt_format),
            detail: "Checking the pinned runtime and approved model…".into(),
            logs: Vec::new(),
            logs_truncated: false,
        };
        let (snapshots, updates) = watch::channel(initial.clone());
        let (cancel, stop) = watch::channel(false);
        *slot = Some(Slot {
            snapshots,
            stop: cancel,
            connection: None,
            cleanup_uncertain: false,
            ready_baseline: None,
        });
        Ok(Initial {
            started: StartedService { initial, updates },
            stop,
        })
    }
}

impl Drop for InferenceServices {
    fn drop(&mut self) {
        if let Some(slot) = self.shared.lock().as_mut() {
            slot.connection = None;
            slot.stop.send_replace(true);
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct Initial {
    started: StartedService,
    stop: watch::Receiver<bool>,
}

/// Exclusive running test worker with a stop-on-drop lease. Starting it does
/// not change settings, stop another session, or record a tuning result.
pub struct TuningWorker {
    shared: Arc<Shared>,
    id: String,
    snapshots: watch::Receiver<Snapshot>,
}

impl TuningWorker {
    pub async fn wait_ready(
        &mut self,
        mut cancel: watch::Receiver<bool>,
        deadline: Duration,
    ) -> Result<ReadyConnection, ServiceError> {
        let terminal = async {
            loop {
                // Release the watch read guard before waiting or acquiring
                // the slot mutex; updates take that mutex before write-locking
                // the watch value. This future must also be Send for tuning.
                let phase = self.snapshots.borrow_and_update().phase;
                match phase {
                    Phase::Ready => return self.shared.ready(&self.id, Purpose::Tuning),
                    Phase::Failed => {
                        return Err(ServiceError::Failed(self.snapshots.borrow().detail.clone()))
                    }
                    Phase::Stopping | Phase::Stopped => {
                        return Err(ServiceError::Canceled(
                            self.snapshots.borrow().detail.clone(),
                        ))
                    }
                    Phase::Starting => {}
                }
                self.snapshots
                    .changed()
                    .await
                    .map_err(|_| stale_service())?;
            }
        };
        let result = tokio::select! {
            biased;
            _ = cancel.wait_for(|c| *c) => Err(ServiceError::Canceled("Tuning worker canceled.".into())),
            outcome = tokio::time::timeout(deadline, terminal) => outcome.unwrap_or_else(|_| Err(ServiceError::Failed("The isolated worker did not become ready within its deadline.".into()))),
        };
        if result.is_err() {
            let _ = self.stop();
        }
        result
    }

    pub fn stop(&self) -> Result<Snapshot, ServiceError> {
        self.shared.request_stop(&self.id, Purpose::Tuning)
    }

    /// Drain an interrupted launch by its own receipt rather than a new
    /// timeout. A natural exit need not be Stopped to have reaped safely.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) async fn drain_after_interrupt(&mut self) -> Result<(), ServiceError> {
        if let Err(error) = self.stop() {
            // A replaced slot is only admissible after confirmed cleanup.
            // Never redirect Stop to the new slot or trust a stale live view.
            if !self.snapshots.borrow().phase.is_terminal() {
                return Err(error);
            }
        }
        let terminal = self
            .snapshots
            .wait_for(|snapshot| snapshot.phase.is_terminal())
            .await
            .map_err(|_| stale_service())?;
        drop(terminal);
        let slot = self.shared.lock();
        if slot.as_ref().is_some_and(|slot| {
            let same = slot.snapshots.borrow().id == self.id;
            same && slot.busy()
        }) {
            return Err(ServiceError::Failed(
                "The isolated worker's cleanup could not be confirmed.".into(),
            ));
        }
        Ok(())
    }

    pub async fn stop_and_wait(&mut self, deadline: Duration) -> Result<Snapshot, ServiceError> {
        self.stop()?;
        let finished =
            tokio::time::timeout(deadline, self.snapshots.wait_for(|s| s.phase.is_terminal()))
                .await
                .map_err(|_| {
                    ServiceError::Failed(
                        "The isolated worker did not finish cleanup within its deadline.".into(),
                    )
                })?
                .map_err(|_| stale_service())?
                .clone();
        if finished.phase == Phase::Stopped {
            Ok(finished)
        } else {
            Err(ServiceError::Failed(finished.detail))
        }
    }
}

impl Drop for TuningWorker {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn support(host: Host, backend: Backend) -> Result<(), &'static str> {
    match (host, backend) {
        (Host::Windows, Backend::RustyLlama) => Err("The pinned Rusty Llama release contains a Linux ELF. No native Windows asset from that fork was verified, and the desktop does not substitute WSL or upstream builds."),
        (_, Backend::Vllm) => Err(vllm_detail(host)),
        (Host::Flatpak, Backend::RustyLlama) => Err(FLATPAK_LIMIT),
        (Host::Linux, Backend::RustyLlama) if cfg!(all(target_os = "linux", target_arch = "x86_64")) => Ok(()),
        (Host::Linux, Backend::RustyLlama) => Err("No pinned native Rusty Llama artifact is published for this OS/CPU platform."),
    }
}

const FLATPAK_LIMIT: &str = "The Flatpak cannot safely manage and attest a native host inference process here. Use a native Rusty Stack desktop build for managed local inference.";

fn vllm_detail(host: Host) -> &'static str {
    match host {
        Host::Windows => "Official vLLM does not provide a native Windows runtime. A WSL installation is separate and is not a desktop-managed inference service.",
        Host::Flatpak => FLATPAK_LIMIT,
        Host::Linux => "Managed vLLM needs a verified ROCm installation and local model bundle. The GGUF plugin and matching offline tokenizer/config are not yet qualified; no packages or models will be fetched.",
    }
}

fn vllm_availability(host: Host) -> BackendInfo {
    let state = if host == Host::Linux {
        Availability::Unverified
    } else {
        Availability::Unsupported
    };
    unavailable(Backend::Vllm, state, vllm_detail(host))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const RUNTIME_CHECK_BUSY: &str =
    "Rusty Llama files are already being checked. Try again when that check finishes.";

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn detected_llama() -> BackendInfo {
    BackendInfo {
        backend: Backend::RustyLlama,
        state: Availability::Detected,
        detail: "Managed files found. Their contents have not been checked. Desktop verifies the exact runtime again when you start a service.".into(),
        provenance: None,
        options: ServiceSettings::options(),
    }
}

fn unavailable(backend: Backend, state: Availability, detail: impl Into<String>) -> BackendInfo {
    BackendInfo {
        backend,
        state,
        detail: detail.into(),
        provenance: None,
        options: Vec::new(),
    }
}

fn random_hex<const N: usize>() -> Result<String, ServiceError> {
    let mut bits = [0; N];
    getrandom::fill(&mut bits).map_err(|_| {
        ServiceError::Failed("Could not create an isolated service identity.".into())
    })?;
    Ok(hex_bytes(&bits))
}

fn hex_bytes(bits: &[u8]) -> String {
    const HEX: &[u8] = b"0123456789abcdef";
    let mut text = String::with_capacity(bits.len() * 2);
    for &byte in bits {
        text.push(char::from(HEX[(byte >> 4) as usize]));
        text.push(char::from(HEX[(byte & 15) as usize]));
    }
    text
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
impl InferenceServices {
    /// Independent state-machine only fixture: creates no socket or process.
    pub(crate) fn fixture_serve_ready(&self) -> (String, watch::Receiver<bool>) {
        let format = PromptFormatProof::explicit_fixture(BuiltInPromptFormat::ChatMl);
        let Initial { started, stop } = self
            .admit(
                Backend::RustyLlama,
                "test-model".into(),
                Purpose::Interactive,
                None,
                format,
            )
            .unwrap();
        let id = started.initial.id;
        let fingerprint = Arc::new(ServiceFingerprint {
            source_revision: RUSTY_LLAMA_SOURCE_REVISION,
            artifact_sha256: RUSTY_LLAMA_ARCHIVE_SHA256,
            model_id: "test-model".into(),
            model_training_context_tokens: None,
            model_training_context_unverified: false,
            settings: ServiceSettings::default(),
            prompt_format: format,
            gpu_scope_sha256: "fixture-only".into(),
        });
        let grant = crate::inference_http::OwnedHttpGrant::new(
            1,
            "fixture".into(),
            "fixture".into(),
            stop.clone(),
        )
        .unwrap();
        let mut state = self.shared.lock();
        let slot = state.as_mut().unwrap();
        slot.connection = Some(ReadyConnection {
            backend: Backend::RustyLlama,
            fingerprint,
            grant,
            invalidation: stop.clone(),
            observed_slot_context_tokens: None,
        });
        slot.snapshots
            .send_modify(|status| status.phase = Phase::Ready);
        (id, stop)
    }

    pub(crate) fn fixture_serve_cleanup(&self, exact: &str, uncertain: bool) {
        let mut state = self.shared.lock();
        let slot = state.as_mut().unwrap();
        assert_eq!(slot.snapshots.borrow().id, exact);
        slot.connection = None;
        slot.stop.send_replace(true);
        slot.cleanup_uncertain = uncertain;
        slot.snapshots
            .send_modify(|status| status.phase = Phase::Stopped);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[tokio::test]
    async fn runtime_check_is_not_cached_authority_and_shares_the_native_slot() {
        let home = tempfile::tempdir().unwrap();
        let service = InferenceServices::new(Host::Linux, home.path().into());
        let hint = detected_llama();
        assert_eq!(hint.state, Availability::Detected);
        assert!(hint.provenance.is_none() && !hint.options.is_empty());
        let (_keep, stop) = watch::channel(false);
        let permit = service.verification.try_acquire().unwrap();
        assert!(matches!(
            service.verify_runtime(stop.clone()).await,
            Err(ServiceError::Busy(_))
        ));
        assert_eq!(
            service.inventory().await.backends[0].state,
            Availability::Unverified
        );
        drop(permit);
        assert!(matches!(
            service.verify_runtime(stop.clone()).await,
            Err(ServiceError::Missing(_))
        ));
        assert_eq!(
            service.inventory().await.backends[0].state,
            Availability::Missing
        );
        let (_keep, stopped) = watch::channel(true);
        assert!(matches!(
            service.verify_runtime(stopped).await,
            Err(ServiceError::Canceled(_))
        ));
        assert!(service.verification.try_acquire().is_ok());
        assert!(
            service.status().is_none(),
            "inventory and file checks never admit a service"
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[tokio::test]
    async fn trial_drain_requires_terminal_cleanup_and_does_not_target_replacements() {
        for uncertain in [false, true] {
            let home = tempfile::tempdir().unwrap();
            let service = InferenceServices::new(Host::Linux, home.path().into());
            let prompt = PromptFormatProof::explicit_fixture(BuiltInPromptFormat::ChatMl);
            let reserve = || {
                service.admit(
                    Backend::RustyLlama,
                    "fixture".into(),
                    Purpose::Tuning,
                    None,
                    prompt,
                )
            };
            let Initial { started, stop } = reserve().unwrap();
            let mut worker = TuningWorker {
                shared: service.shared.clone(),
                id: started.initial.id.clone(),
                snapshots: started.updates,
            };
            let outcome = {
                let drain = worker.drain_after_interrupt();
                tokio::pin!(drain);
                std::future::poll_fn(|cx| {
                    use std::future::Future;
                    assert!(drain.as_mut().poll(cx).is_pending());
                    std::task::Poll::Ready(())
                })
                .await;
                assert!(*stop.borrow());
                assert_eq!(service.status().unwrap().phase, Phase::Stopping);
                assert!(matches!(reserve(), Err(ServiceError::Busy(_))));
                // Simulate the native runner publishing its exact terminal
                // cleanup disposition. A dead child need not report Stopped.
                {
                    let mut state = service.shared.lock();
                    let slot = state.as_mut().unwrap();
                    slot.cleanup_uncertain = uncertain;
                    slot.snapshots
                        .send_modify(|snapshot| snapshot.phase = Phase::Failed);
                }
                drain.await
            };
            assert_eq!(outcome.is_err(), uncertain);
            if uncertain {
                assert!(matches!(reserve(), Err(ServiceError::Busy(_))));
            } else {
                let replacement = reserve().unwrap();
                assert_ne!(replacement.started.initial.id, worker.id);
                worker.drain_after_interrupt().await.unwrap();
                assert!(!*replacement.stop.borrow());
                assert_eq!(service.status().unwrap().phase, Phase::Starting);
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[tokio::test]
    async fn messages_cleanup_never_releases_an_uncertain_or_new_owned_worker() {
        for uncertain in [false, true] {
            let home = tempfile::tempdir().unwrap();
            let service = InferenceServices::new(Host::Linux, home.path().into());
            let prompt = PromptFormatProof::explicit_fixture(BuiltInPromptFormat::ChatMl);
            let spawn_fixture = || {
                service.admit(
                    Backend::RustyLlama,
                    "fixture".into(),
                    Purpose::Interactive,
                    None,
                    prompt,
                )
            };
            let initial = spawn_fixture().unwrap();
            let exact = initial.started.initial.id.clone();
            assert!(service.wait_after_stopping_messages(&exact).await.is_err());
            assert!(!*initial.stop.borrow());
            service.stop(&exact).unwrap();
            let waiter = service.wait_after_stopping_messages(&exact);
            tokio::pin!(waiter);
            std::future::poll_fn(|cx| {
                use std::future::Future;
                assert!(waiter.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            assert!(matches!(spawn_fixture(), Err(ServiceError::Busy(_))));
            {
                let mut state = service.shared.lock();
                let slot = state.as_mut().unwrap();
                slot.cleanup_uncertain = uncertain;
                slot.snapshots.send_modify(|s| s.phase = Phase::Failed);
            }
            assert_eq!(waiter.await.is_err(), uncertain);
            if let Ok(replacement) = spawn_fixture() {
                assert!(!uncertain);
                service.wait_after_stopping_messages(&exact).await.unwrap();
                assert!(!*replacement.stop.borrow());
                assert_eq!(service.status().unwrap().phase, Phase::Starting);
            } else {
                assert!(uncertain);
            }
        }
    }

    #[tokio::test]
    async fn unsupported_and_unqualified_backends_never_spawn_or_offer_settings() {
        let root = tempfile::tempdir().unwrap();
        let windows = InferenceServices::new(Host::Windows, root.path().to_path_buf());
        let inventory = windows.inventory().await;
        assert!(inventory.backends.iter().all(|backend| {
            backend.state == Availability::Unsupported && backend.options.is_empty()
        }));
        assert!(windows.status().is_none());
        let linux = InferenceServices::new(Host::Linux, root.path().to_path_buf());
        let vllm = &linux.inventory().await.backends[1];
        assert!(vllm.provenance.is_none());
        assert!(vllm.detail.contains("GGUF plugin"));
    }

    #[test]
    fn wire_request_rejects_renderer_paths_argv_base_url_and_unsigned_settings() {
        use serde_json::json;
        let allowed =
            json!({"backend":"rustyLlama","modelId":"gguf-test","settings":{"gpuLayers":0}});
        assert_eq!(
            serde_json::from_value::<StartRequest>(allowed.clone())
                .unwrap()
                .settings
                .gpu_layers,
            Some(0)
        );
        for forbidden in [
            "path",
            "executable",
            "args",
            "port",
            "baseUrl",
            "tokenizerPath",
            "chatTemplate",
        ] {
            let mut value = allowed.clone();
            value
                .as_object_mut()
                .unwrap()
                .insert(forbidden.into(), json!("ignored?"));
            assert!(serde_json::from_value::<StartRequest>(value).is_err());
        }
        let mut bad = allowed;
        bad["settings"]["gpuLayers"] = json!(-1);
        assert!(serde_json::from_value::<StartRequest>(bad).is_err());
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[tokio::test]
    async fn reservation_is_exclusive_and_old_id_never_stops_replacement() {
        let root = tempfile::tempdir().unwrap();
        let service = InferenceServices::new(Host::Linux, root.path().to_path_buf());
        let approved = || {
            ServiceModel::from_verified_store(crate::model_store::verified_fd_fixture(
                root.path(),
                1,
            ))
        };
        let model_id = approved().id().to_owned();
        let request = StartRequest {
            backend: Backend::RustyLlama,
            model_id: model_id.clone(),
            settings: ServiceSettings::default(),
            prompt_format: PromptFormatRequest::ExplicitBuiltIn {
                format: BuiltInPromptFormat::ChatMl,
                acknowledged: true,
            },
        };
        let unknown = StartRequest {
            prompt_format: PromptFormatRequest::ModelMetadata {},
            ..request.clone()
        };
        assert!(
            matches!(service.start(unknown,approved()),Err(ServiceError::Invalid(message)) if message.contains("Nothing was started"))
        );
        assert!(service.status().is_none() && !service.has_active_worker());
        let mut worker = service
            .reserve_tuning_worker(request.clone(), approved())
            .unwrap();
        fn require_send<T: Send>(_: T) {}
        let (_cancel, receive) = watch::channel(false);
        require_send(worker.wait_ready(receive, Duration::from_secs(1)));
        require_send(worker.stop_and_wait(Duration::from_secs(1)));
        assert!(service.has_active_worker());
        assert!(matches!(
            service.start(request.clone(), approved()),
            Err(ServiceError::Busy(_))
        ));
        assert!(matches!(
            service.stop(&worker.id),
            Err(ServiceError::Stale(_))
        ));
        let prior_id = worker.id.clone();
        let mut terminal = worker.snapshots.clone();
        drop(worker);
        let stopped = tokio::time::timeout(
            Duration::from_secs(3),
            terminal.wait_for(|state| state.phase.is_terminal()),
        )
        .await
        .unwrap()
        .unwrap()
        .clone();
        assert!(stopped.revision > 0);
        assert!(service.owned_http_grant(&prior_id).is_err());
        assert!(!service.has_active_worker());
        let now = service.start(request, approved()).unwrap();
        assert_ne!(now.initial.id, prior_id);
        assert!(matches!(
            service.stop(&prior_id),
            Err(ServiceError::Stale(_))
        ));
        assert!(service.status().is_some_and(|s| s.id == now.initial.id));
        assert!(service.ready_connection(&now.initial.id).is_err());
    }
}
