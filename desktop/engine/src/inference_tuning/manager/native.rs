use super::*;
use crate::{
    inference_service::{
        Backend as RuntimeBackend, MemoryReview, ServiceFingerprint, StoppedServiceEvidence,
        SweepInputs, TuningWorker,
    },
    inference_tuning::{
        explicit_benchmark_context, host_scope, llama_backend::OwnedLlamaLease, Profile, Target,
    },
    model_store::{Format, ModelError, ModelHandle, OwnedModel},
};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    time::Duration,
};
use tokio::{
    sync::{watch, Semaphore},
    task::{AbortHandle, JoinHandle},
    time::Instant,
};

#[derive(Clone)]
struct Witness {
    evidence: StoppedServiceEvidence,
    hardware: String,
}

struct Eligible {
    evidence: StoppedServiceEvidence,
    target: Target,
    handle: ModelHandle,
}

pub(super) struct Binding {
    pub(super) request: StartRequest,
    pub(super) service_id: String,
    pub(super) gpu_scope: String,
}

pub(super) struct Native {
    host: Host,
    models: ModelStore,
    witness: Mutex<Option<Witness>>,
    reading_model: Arc<Semaphore>,
    checking: Semaphore,
}

impl Native {
    pub(super) fn new(host: Host, models: ModelStore) -> Self {
        Self {
            host,
            models,
            witness: Mutex::new(None),
            reading_model: Arc::new(Semaphore::new(1)),
            checking: Semaphore::new(1),
        }
    }

    pub(super) async fn observe(&self, services: &InferenceServices, id: &str) {
        if self.host != Host::Linux {
            return;
        }
        let Ok(connection) = services.ready_connection(id) else {
            return;
        };
        if connection.backend() != RuntimeBackend::RustyLlama || !pinned(connection.fingerprint()) {
            return;
        }
        let Ok(scope) = host_scope::current().await else {
            return;
        };
        let Ok(mut slot) = self.witness.lock() else {
            return;
        };
        let evidence = connection.baseline_evidence(id);
        if services
            .ready_connection(id)
            .ok()
            .is_some_and(|live| live.baseline_evidence(id) == evidence)
        {
            *slot = Some(Witness {
                evidence,
                hardware: scope.hardware,
            });
        }
    }

    fn baseline(&self, services: &InferenceServices) -> Result<Witness, Unavailable> {
        if self.host != Host::Linux {
            return Err(Unavailable::UnsupportedBackend);
        }
        if services.has_active_worker() {
            return Err(Unavailable::ActiveService);
        }
        let witness = self
            .witness
            .lock()
            .map_err(|_| Unavailable::WorkerUnavailable)?
            .clone()
            .ok_or(Unavailable::ReadyBaselineRequired)?;
        let stopped = services
            .latest_ready_stopped()
            .ok_or(Unavailable::ReadyBaselineRequired)?;
        if witness.evidence != stopped {
            return Err(Unavailable::IdentityChanged);
        }
        Ok(witness)
    }

    async fn eligible(&self, services: &Arc<InferenceServices>) -> Result<Eligible, Unavailable> {
        self.eligible_checked(services, ContextReview::Benchmark, || Ok(()))
            .await
    }

    async fn eligible_checked(
        &self,
        services: &Arc<InferenceServices>,
        review: ContextReview,
        checkpoint: impl Fn() -> Result<(), Unavailable>,
    ) -> Result<Eligible, Unavailable> {
        self.eligible_projected(services, review, checkpoint, |_| Ok(()))
            .await
            .map(|(eligible, ())| eligible)
    }

    async fn eligible_projected<T>(
        &self,
        services: &Arc<InferenceServices>,
        review: ContextReview,
        checkpoint: impl Fn() -> Result<(), Unavailable>,
        project: impl FnOnce(&OwnedModel) -> Result<T, Unavailable>,
    ) -> Result<(Eligible, T), Unavailable> {
        checkpoint()?;
        let _permit = self
            .checking
            .try_acquire()
            .map_err(|_| Unavailable::WorkerUnavailable)?;
        let witness = self.baseline(services)?;
        let fp = &witness.evidence.fingerprint;
        let context = explicit_benchmark_context(fp.settings.context_size)?;
        review.accept_context(&witness.evidence)?;
        let handle =
            serde_json::from_value::<ModelHandle>(serde_json::Value::String(fp.model_id.clone()))
                .map_err(|_| Unavailable::InvalidEvidence)?;
        let (scope, metadata) = tokio::join!(
            host_scope::current(),
            self.models.owned_metadata(handle.clone())
        );
        checkpoint()?;
        let scope = scope?;
        let metadata = metadata.map_err(|_| Unavailable::IdentityChanged)?;
        if metadata.variant.format != Format::Gguf
            || metadata.handle != handle
            || metadata.variant.bytes == 0
        {
            return Err(Unavailable::IdentityChanged);
        }
        let managed_gpu_scope = current_gpu_scope(services).await?;
        checkpoint()?;
        if scope.hardware != witness.hardware
            || managed_gpu_scope != fp.gpu_scope_sha256
            || self.baseline(services)?.evidence != witness.evidence
        {
            return Err(Unavailable::IdentityChanged);
        }
        let target = target(&witness.evidence, &metadata, scope, context)?;
        Ok((
            Eligible {
                evidence: witness.evidence,
                target,
                handle,
            },
            project(&metadata)?,
        ))
    }

    pub(super) async fn inventory(
        &self,
        services: &Arc<InferenceServices>,
    ) -> Result<Inventory, Unavailable> {
        // One stopped-target observation serves both surfaces. A throughput-only
        // conflict never turns into evaluation authority, another model scan or a
        // selectable speed target. Evaluation requalifies independently on review.
        let current = self
            .eligible_checked(services, ContextReview::ModelEvaluation, || Ok(()))
            .await?;
        let speed = target::verify_benchmark_context(&current.evidence);
        Ok(Inventory::for_stopped_target(current.target, speed))
    }

    pub(super) async fn evaluation_target(
        &self,
        services: &Arc<InferenceServices>,
    ) -> Result<
        (
            Target,
            crate::inference_service::PromptFormatProof,
            ModelVariantProvenance,
        ),
        Unavailable,
    > {
        let (eligible, variant) = self
            .eligible_projected(
                services,
                ContextReview::ModelEvaluation,
                || Ok(()),
                |model| {
                    ModelVariantProvenance::from_owned(model).ok_or(Unavailable::InvalidEvidence)
                },
            )
            .await?;
        Ok((
            eligible.target,
            eligible.evidence.fingerprint.prompt_format,
            variant,
        ))
    }

    pub(super) async fn prepare<'a>(
        &'a self,
        services: &'a Arc<InferenceServices>,
        requested: &Target,
        intent: ContextReview,
        memory: MemoryApproval,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Box<dyn OwnedLlamaSweep + 'a>, Unavailable> {
        let mut stop = cancel.clone();
        let checkpoint = || preparation_checkpoint(&cancel, deadline);
        let current = drain_preflight(self.eligible_checked(services, intent, checkpoint), async {
            tokio::select! {
                biased;
                _ = stop.wait_for(|flag| *flag) => Unavailable::Cancelled,
                _ = tokio::time::sleep_until(deadline) => Unavailable::Deadline,
            }
        })
        .await?;
        checkpoint()?;
        if requested != &current.target {
            return Err(Unavailable::IdentityChanged);
        }
        let permit = Arc::clone(&self.reading_model)
            .try_acquire_owned()
            .map_err(|_| Unavailable::WorkerUnavailable)?;
        let import = self.models.clone();
        let abandoned = Arc::new(AtomicBool::new(false));
        let verifying = abandoned.clone();
        let checked = cancel.clone();
        let id = current.handle.clone();
        let bytes = current.target.model_file_bytes;
        let baseline = current.evidence.clone();
        let authority = services.clone();
        let verify = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let interrupted = || {
                *checked.borrow() || verifying.load(Ordering::Acquire) || Instant::now() >= deadline
            };
            let guard = import
                .resolve_for_runtime_cancelable(&id, interrupted)
                .map_err(prepare_model_error)?;
            if guard.receipt().variant.bytes != bytes {
                return Err(Unavailable::IdentityChanged);
            }
            authority
                .verify_sweep_inputs(
                    ServiceModel::from_verified_store(guard),
                    import,
                    baseline,
                    interrupted,
                )
                .map_err(service_error)
        });
        let inputs = finish_verification(verify, abandoned, async {
            tokio::select! {
                biased;
                _ = stop.wait_for(|flag| *flag) => Unavailable::Cancelled,
                _ = tokio::time::sleep_until(deadline) => Unavailable::Deadline,
            }
        })
        .await?;
        Ok(Box::new(Sweep {
            owner: self,
            services,
            reviewed: current,
            intent,
            inputs,
            memory,
        }))
    }

    pub(super) async fn profile_for(
        &self,
        services: &Arc<InferenceServices>,
        tuning: &InferenceTuning,
        request: &StartRequest,
    ) -> Result<Option<Binding>, ServiceError> {
        if self.host != Host::Linux || request.backend != RuntimeBackend::RustyLlama {
            return Ok(None);
        }
        // Typical launches without a selected profile perform no device/I/O
        // inspection. Only a matched measured authority pays for attestation.
        let Some(stopped) = services.latest_ready_stopped() else {
            return Ok(None);
        };
        if stopped.fingerprint.model_id != request.model_id
            || stopped.fingerprint.settings != request.settings
            || stopped.fingerprint.prompt_format.request() != request.prompt_format
        {
            return Ok(None);
        }
        let selection_id = selection_id(&stopped)?;
        if !tuning.has_applied_profile(&selection_id) {
            return Ok(None);
        }
        let current = self.eligible(services).await.map_err(profile_error)?;
        if current.evidence != stopped {
            return Err(profile_error(Unavailable::IdentityChanged));
        }
        let profile = tuning
            .profile_for(&current.target)
            .and_then(|state| state.active)
            .ok_or_else(|| profile_error(Unavailable::IdentityChanged))?;
        let settings = admitted_settings(&current.target, request.settings, &profile)
            .map_err(profile_error)?;
        Ok(Some(Binding {
            request: StartRequest {
                settings,
                ..request.clone()
            },
            service_id: stopped.service_id,
            gpu_scope: stopped.fingerprint.gpu_scope_sha256,
        }))
    }
}

impl ContextReview {
    fn accept_context(self, evidence: &StoppedServiceEvidence) -> Result<(), Unavailable> {
        match self {
            Self::Benchmark => target::verify_benchmark_context(evidence),
            // This particular prior observation is not an evaluation admission.
            // The fixed suite verifies the configured context on every worker request.
            Self::ModelEvaluation => Ok(()),
        }
    }
    fn accept_profile(self, baseline: &Profile, requested: &Profile) -> Result<(), Unavailable> {
        if self == Self::ModelEvaluation && baseline != requested {
            Err(Unavailable::InvalidEvidence)
        } else {
            Ok(())
        }
    }
}

struct Sweep<'a> {
    owner: &'a Native,
    services: &'a Arc<InferenceServices>,
    reviewed: Eligible,
    intent: ContextReview,
    inputs: SweepInputs,
    memory: MemoryApproval,
}

impl OwnedLlamaSweep for Sweep<'_> {
    fn reserve<'a>(
        &'a self,
        profile: &'a Profile,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> AdapterFuture<'a, Box<dyn OwnedLlamaLease>> {
        Box::pin(async move {
            // Re-attest stopped identity before a fresh child. The sweep's
            // owned inputs retain the model whose verified bytes matched
            // the reviewed target; there is no separate RAM eligibility gate.
            let checkpoint = || preparation_checkpoint(&cancel, deadline);
            // This bypasses only the speed review's prior-slot constraints.
            // Evaluation may never request an alternative launch profile.
            self.intent
                .accept_profile(&self.reviewed.target.baseline, profile)?;
            let current = self
                .owner
                .eligible_checked(self.services, self.intent, checkpoint)
                .await?;
            if current.target != self.reviewed.target || current.evidence != self.reviewed.evidence
            {
                return Err(Unavailable::IdentityChanged);
            }
            let settings = admitted_settings(
                &current.target,
                current.evidence.fingerprint.settings,
                profile,
            )?;
            checkpoint()?;
            // A read after preflight/earlier cases cannot rely on old headroom.
            // This is one observation per launch, never background polling.
            let observed_memory = MemoryReview::observe(current.target.model_file_bytes).await;
            checkpoint()?;
            self.memory
                .accept_current(observed_memory)
                .map_err(|_| Unavailable::MemoryReviewChanged)?;
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .ok_or(Unavailable::Deadline)?;
            let fp = current.evidence.fingerprint;
            let mut worker = self
                .services
                .reserve_verified_sweep_case(
                    StartRequest {
                        backend: RuntimeBackend::RustyLlama,
                        model_id: fp.model_id.clone(),
                        settings,
                        prompt_format: fp.prompt_format.request(),
                    },
                    &self.inputs,
                )
                .map_err(service_error)?;
            let granted = worker
                .wait_ready(cancel.clone(), remaining)
                .await
                .map_err(service_error)
                .and_then(|connection| {
                    checkpoint()?;
                    if connection.backend() != RuntimeBackend::RustyLlama
                        || connection.fingerprint() != &(ServiceFingerprint { settings, ..fp })
                    {
                        return Err(Unavailable::IdentityChanged);
                    }
                    connection.owned_http_grant().map_err(service_error)
                });
            let grant = match granted {
                Ok(grant) => grant,
                Err(error) => {
                    // wait_ready may have already requested Stop; this waits
                    // for the same identity and cannot target a replacement.
                    worker
                        .drain_after_interrupt()
                        .await
                        .map_err(|_| Unavailable::WorkerUnavailable)?;
                    return Err(checkpoint().err().unwrap_or(error));
                }
            };
            Ok(Box::new(Lease { worker, grant }) as Box<dyn OwnedLlamaLease>)
        })
    }
}

fn prepare_model_error(error: ModelError) -> Unavailable {
    match error.code {
        "busy" | "worker" => Unavailable::WorkerUnavailable,
        "cancelled" | "verifyCancelled" => Unavailable::Cancelled,
        _ => Unavailable::IdentityChanged,
    }
}

fn preparation_checkpoint(
    cancel: &watch::Receiver<bool>,
    deadline: Instant,
) -> Result<(), Unavailable> {
    if *cancel.borrow() || cancel.has_changed().is_err() {
        return Err(Unavailable::Cancelled);
    }
    if Instant::now() >= deadline {
        return Err(Unavailable::Deadline);
    }
    Ok(())
}

async fn drain_preflight<T>(
    work: impl std::future::Future<Output = Result<T, Unavailable>>,
    interruption: impl std::future::Future<Output = Unavailable>,
) -> Result<T, Unavailable> {
    tokio::pin!(work);
    let reason = tokio::select! {
        biased;
        reason = interruption => reason,
        result = &mut work => return result,
    };
    // Dropping eligible() detaches any submitted blocking metadata/host read
    // and prematurely releases its checking permit. Drain those reads; the
    // checkpoints prevent enqueueing a later phase once interrupted.
    let _ = work.await;
    Err(reason)
}

struct VerificationStop {
    abandoned: Arc<AtomicBool>,
    worker: AbortHandle,
}

impl VerificationStop {
    fn interrupt(&self) {
        self.abandoned.store(true, Ordering::Release);
        self.worker.abort();
    }
}

impl Drop for VerificationStop {
    fn drop(&mut self) {
        self.interrupt();
    }
}

async fn finish_verification<T>(
    mut worker: JoinHandle<Result<T, Unavailable>>,
    abandoned: Arc<AtomicBool>,
    interruption: impl std::future::Future<Output = Unavailable>,
) -> Result<T, Unavailable> {
    let guard = VerificationStop {
        abandoned,
        worker: worker.abort_handle(),
    };
    let reason = tokio::select! {
        biased;
        reason = interruption => reason,
        joined = &mut worker => return joined.map_err(|_| Unavailable::WorkerUnavailable)?,
    };
    // Aborting only stops a queued blocking task. A read already in the
    // kernel can finish later; keep the run nonterminal through its join.
    guard.interrupt();
    let _ = worker.await;
    Err(reason)
}

#[cfg(test)]
mod verification_tests {
    use super::*;

    #[test]
    fn shared_store_busy_and_cancelled_are_not_reported_as_changed_bytes() {
        for (code, expected) in [
            ("busy", Unavailable::WorkerUnavailable),
            ("worker", Unavailable::WorkerUnavailable),
            ("cancelled", Unavailable::Cancelled),
            ("verifyCancelled", Unavailable::Cancelled),
            ("integrity", Unavailable::IdentityChanged),
        ] {
            let error = ModelError {
                code,
                message: "not used to classify",
            };
            assert_eq!(prepare_model_error(error), expected);
        }
    }

    #[tokio::test]
    async fn interrupted_preflight_holds_checking_slot_until_started_read_is_drained() {
        for reason in [Unavailable::Cancelled, Unavailable::Deadline] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            use std::io::Write;
            file.write_all(b"metadata fixture").unwrap();
            let path = file.path().to_path_buf();
            let checking = Semaphore::new(1);
            let file_released = AtomicBool::new(false);
            let (entered, running) = tokio::sync::oneshot::channel();
            let (stop, interrupted) = tokio::sync::oneshot::channel();
            let (release, held) = std::sync::mpsc::channel();
            let preflight = async {
                let _permit = checking.try_acquire().unwrap();
                let contents = tokio::task::spawn_blocking(move || {
                    let file = std::fs::File::open(path).unwrap();
                    entered.send(()).unwrap();
                    held.recv().unwrap();
                    assert_eq!(file.metadata().unwrap().len(), 16);
                    drop(file);
                    17
                })
                .await
                .unwrap();
                file_released.store(true, Ordering::Release);
                Ok(contents)
            };
            let preparing = drain_preflight(preflight, async { interrupted.await.unwrap() });
            tokio::pin!(preparing);
            // Poll once to submit the read, then only again after the actual
            // file has been opened and the controlled stop/deadline arrives.
            std::future::poll_fn(|cx| {
                use std::future::Future;
                assert!(preparing.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            running.await.unwrap();
            stop.send(reason).unwrap();
            std::future::poll_fn(|cx| {
                use std::future::Future;
                assert!(preparing.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            assert!(checking.try_acquire().is_err());
            assert!(!file_released.load(Ordering::Acquire));
            release.send(()).unwrap();
            assert_eq!(preparing.await, Err(reason));
            assert!(file_released.load(Ordering::Acquire));
            assert!(checking.try_acquire().is_ok());
        }
    }

    #[test]
    fn preflight_checkpoints_refuse_later_work_after_stop_or_deadline() {
        let (control, cancellation) = watch::channel(false);
        let future = Instant::now() + std::time::Duration::from_secs(10);
        assert_eq!(preparation_checkpoint(&cancellation, future), Ok(()));
        assert_eq!(
            preparation_checkpoint(&cancellation, Instant::now()),
            Err(Unavailable::Deadline)
        );
        control.send_replace(true);
        assert_eq!(
            preparation_checkpoint(&cancellation, future),
            Err(Unavailable::Cancelled)
        );
        let (closed, cancellation) = watch::channel(false);
        drop(closed);
        assert_eq!(
            preparation_checkpoint(&cancellation, future),
            Err(Unavailable::Cancelled)
        );
    }

    #[tokio::test]
    async fn interruption_waits_for_actual_blocking_verification_release() {
        for reason in [Unavailable::Cancelled, Unavailable::Deadline] {
            let sem = Arc::new(Semaphore::new(1));
            let permit = sem.clone().try_acquire_owned().unwrap();
            let abandoned = Arc::new(AtomicBool::new(false));
            let (ready, entered) = tokio::sync::oneshot::channel();
            let (release, drain) = std::sync::mpsc::channel();
            let worker = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                ready.send(()).unwrap();
                drain.recv().unwrap();
                // A result after interruption must never turn into inputs.
                Ok(17)
            });
            entered.await.unwrap();

            let verification = finish_verification(worker, abandoned.clone(), async { reason });
            tokio::pin!(verification);
            // Deterministic single poll of actual join: there is no busy loop
            // or wall clock heuristic; the blocking body is held by the fixture.
            std::future::poll_fn(|cx| {
                use std::future::Future;
                assert!(verification.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            assert!(abandoned.load(Ordering::Acquire));
            assert!(
                sem.try_acquire().is_err(),
                "blocking verifier owns its lease"
            );
            release.send(()).unwrap();
            assert_eq!(verification.await, Err(reason));
            assert!(
                sem.try_acquire().is_ok(),
                "reported only after the lease dropped"
            );
        }
    }
}

struct Lease {
    worker: TuningWorker,
    grant: crate::inference_http::OwnedHttpGrant,
}
impl OwnedLlamaLease for Lease {
    fn grant(&self) -> &crate::inference_http::OwnedHttpGrant {
        &self.grant
    }
    fn stop(mut self: Box<Self>) -> AdapterFuture<'static, ()> {
        Box::pin(async move {
            self.worker
                .stop_and_wait(Duration::from_secs(7))
                .await
                .map(drop)
                .map_err(service_error)
        })
    }

    fn drain_after_interrupt(mut self: Box<Self>) -> AdapterFuture<'static, ()> {
        Box::pin(async move {
            self.worker
                .drain_after_interrupt()
                .await
                .map_err(service_error)
        })
    }
}
fn profile_error(reason: Unavailable) -> ServiceError {
    ServiceError::Stale(format!("The measured profile was not applied. {reason} Revert it in Benchmark & Tune or review new explicit launch options."))
}

fn service_error(error: ServiceError) -> Unavailable {
    match error {
        ServiceError::Busy(_) => Unavailable::ActiveService,
        ServiceError::Missing(_) | ServiceError::Stale(_) => Unavailable::IdentityChanged,
        ServiceError::Canceled(_) => Unavailable::Cancelled,
        _ => Unavailable::WorkerUnavailable,
    }
}

async fn current_gpu_scope(services: &Arc<InferenceServices>) -> Result<String, Unavailable> {
    // The manager does at most a bounded managed receipt read here. Launch
    // will compare this same captured scope inside its actual spawn path.
    let authority = services.clone();
    tokio::task::spawn_blocking(move || authority.current_gpu_scope_sha256())
        .await
        .map_err(|_| Unavailable::WorkerUnavailable)?
        .map_err(service_error)
}

mod target;
use target::{admitted_settings, pinned, selection_id, target};
