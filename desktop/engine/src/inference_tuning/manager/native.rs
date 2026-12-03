use super::*;
use crate::{
    inference_service::{
        Backend as RuntimeBackend, MemoryReview, ServiceFingerprint, StoppedServiceEvidence,
        SweepInputs, TuningWorker,
    },
    inference_tuning::{host_scope, llama_backend::OwnedLlamaLease, Profile, Target},
    model_store::{Format, ModelHandle},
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
        if services
            .ready_connection(id)
            .ok()
            .is_some_and(|live| live.fingerprint() == connection.fingerprint())
        {
            *slot = Some(Witness {
                evidence: StoppedServiceEvidence {
                    service_id: id.to_owned(),
                    fingerprint: connection.fingerprint().clone(),
                },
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
        let _permit = self
            .checking
            .try_acquire()
            .map_err(|_| Unavailable::WorkerUnavailable)?;
        let witness = self.baseline(services)?;
        let fp = &witness.evidence.fingerprint;
        let context = fp
            .settings
            .context_size
            .filter(|size| *size >= 17)
            .ok_or(Unavailable::ExplicitContextRequired)?;
        let handle =
            serde_json::from_value::<ModelHandle>(serde_json::Value::String(fp.model_id.clone()))
                .map_err(|_| Unavailable::InvalidEvidence)?;
        let (scope, metadata) = tokio::join!(
            host_scope::current(),
            self.models.owned_metadata(handle.clone())
        );
        let scope = scope?;
        let metadata = metadata.map_err(|_| Unavailable::IdentityChanged)?;
        if metadata.variant.format != Format::Gguf
            || metadata.handle != handle
            || metadata.variant.bytes == 0
        {
            return Err(Unavailable::IdentityChanged);
        }
        let managed_gpu_scope = current_gpu_scope(services).await?;
        if scope.hardware != witness.hardware
            || managed_gpu_scope != fp.gpu_scope_sha256
            || self.baseline(services)?.evidence != witness.evidence
        {
            return Err(Unavailable::IdentityChanged);
        }
        let target = target(&witness.evidence, &metadata, scope, context)?;
        Ok(Eligible {
            evidence: witness.evidence,
            target,
            handle,
        })
    }

    pub(super) async fn inventory(
        &self,
        services: &Arc<InferenceServices>,
    ) -> Result<Inventory, Unavailable> {
        let current = self.eligible(services).await?;
        Ok(Inventory {
            targets: vec![current.target],
            unavailable: None,
        })
    }

    pub(super) async fn prepare<'a>(
        &'a self,
        services: &'a Arc<InferenceServices>,
        requested: &Target,
        memory: MemoryApproval,
        cancel: watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Box<dyn OwnedLlamaSweep + 'a>, Unavailable> {
        let current = self.eligible(services).await?;
        if requested != &current.target {
            return Err(Unavailable::IdentityChanged);
        }
        let permit = Arc::clone(&self.reading_model)
            .try_acquire_owned()
            .map_err(|_| Unavailable::WorkerUnavailable)?;
        let import = self.models.clone();
        let verification_stop = VerificationStop::default();
        let abandoned = verification_stop.0.clone();
        let checked = cancel.clone();
        let id = current.handle.clone();
        let bytes = current.target.model_file_bytes;
        let baseline = current.evidence.clone();
        let authority = services.clone();
        let mut verify = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let interrupted = || {
                *checked.borrow() || abandoned.load(Ordering::Acquire) || Instant::now() >= deadline
            };
            let guard = import
                .resolve_for_runtime_cancelable(&id, interrupted)
                .map_err(|_| Unavailable::IdentityChanged)?;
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
        let cancelled = async {
            let mut outcome = cancel.clone();
            let _ = outcome.wait_for(|stopped| *stopped).await;
        };
        let inputs = tokio::select! {
            biased;
            _ = cancelled => return Err(Unavailable::Cancelled),
            _ = tokio::time::sleep_until(deadline) => return Err(Unavailable::Deadline),
            result = &mut verify => result.map_err(|_|Unavailable::WorkerUnavailable)??,
        };
        Ok(Box::new(Sweep {
            owner: self,
            services,
            reviewed: current,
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

struct Sweep<'a> {
    owner: &'a Native,
    services: &'a Arc<InferenceServices>,
    reviewed: Eligible,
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
            let current = self.owner.eligible(self.services).await?;
            if current.target != self.reviewed.target || current.evidence != self.reviewed.evidence
            {
                return Err(Unavailable::IdentityChanged);
            }
            let settings = admitted_settings(
                &current.target,
                current.evidence.fingerprint.settings,
                profile,
            )?;
            if *cancel.borrow() {
                return Err(Unavailable::Cancelled);
            }
            // A read after preflight/earlier cases cannot rely on old headroom.
            // This is one observation per launch, never background polling.
            self.memory
                .accept_current(MemoryReview::observe(current.target.model_file_bytes).await)
                .map_err(|_| Unavailable::MemoryReviewChanged)?;
            if *cancel.borrow() {
                return Err(Unavailable::Cancelled);
            }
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
            let connection = worker
                .wait_ready(cancel.clone(), remaining)
                .await
                .map_err(|e| {
                    if Instant::now() >= deadline {
                        Unavailable::Deadline
                    } else {
                        service_error(e)
                    }
                })?;
            if *cancel.borrow() {
                return Err(Unavailable::Cancelled);
            }
            if connection.backend() != RuntimeBackend::RustyLlama
                || connection.fingerprint() != &(ServiceFingerprint { settings, ..fp })
            {
                return Err(Unavailable::IdentityChanged);
            }
            let grant = connection.owned_http_grant().map_err(service_error)?;
            Ok(Box::new(Lease { worker, grant }) as Box<dyn OwnedLlamaLease>)
        })
    }
}

struct VerificationStop(Arc<AtomicBool>);
impl Default for VerificationStop {
    fn default() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }
}
impl Drop for VerificationStop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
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
