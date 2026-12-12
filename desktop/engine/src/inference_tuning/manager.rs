//! Production authority for the exact owned runtime and a reviewed local model.
//! The renderer cannot supply a lease, an external service, or a GPU receipt.
use super::{
    llama_backend::{LlamaBenchmark, OwnedLlamaAuthority, OwnedLlamaSweep},
    AdapterFuture, InferenceTuning, Inventory, Unavailable,
};
use crate::{
    inference_service::{
        InferenceServices, MemoryApproval, ServiceError, ServiceModel, ServiceSettings,
        StartRequest, StartedService,
    },
    model_store::{ModelStore, ModelVariantProvenance},
    Host,
};
use std::sync::Arc;

/// Exact effective launch choices and optional attested profile authority.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteractivePlan {
    request: StartRequest,
    baseline: Option<(String, String)>,
}

impl InteractivePlan {
    pub fn effective_settings(&self) -> ServiceSettings {
        self.request.settings
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ContextReview {
    Benchmark,
    ModelEvaluation,
}

pub struct ManagerAuthority {
    services: Arc<InferenceServices>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    native: native::Native,
}

impl ManagerAuthority {
    pub fn new(host: Host, services: Arc<InferenceServices>, models: ModelStore) -> Arc<Self> {
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = (host, models);
        Arc::new(Self {
            services,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            native: native::Native::new(host, models),
        })
    }

    pub fn tuning(self: &Arc<Self>) -> InferenceTuning {
        InferenceTuning::new(Arc::new(LlamaBenchmark(self.clone())))
    }

    pub(crate) async fn evaluation_target(
        &self,
    ) -> Result<
        (
            super::Target,
            crate::inference_service::PromptFormatProof,
            ModelVariantProvenance,
        ),
        Unavailable,
    > {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        return self.native.evaluation_target(&self.services).await;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Err(Unavailable::UnsupportedBackend)
    }

    pub(crate) fn prepare_evaluation<'a>(
        &'a self,
        target: &'a super::Target,
        memory: MemoryApproval,
        cancel: tokio::sync::watch::Receiver<bool>,
        deadline: tokio::time::Instant,
    ) -> AdapterFuture<'a, Box<dyn OwnedLlamaSweep + 'a>> {
        self.prepare_for(
            target,
            ContextReview::ModelEvaluation,
            memory,
            cancel,
            deadline,
        )
    }

    fn prepare_for<'a>(
        &'a self,
        target: &'a super::Target,
        intent: ContextReview,
        memory: MemoryApproval,
        cancel: tokio::sync::watch::Receiver<bool>,
        deadline: tokio::time::Instant,
    ) -> AdapterFuture<'a, Box<dyn OwnedLlamaSweep + 'a>> {
        Box::pin(async move {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            return self
                .native
                .prepare(&self.services, target, intent, memory, cancel, deadline)
                .await;
            #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
            {
                let _ = (target, intent, memory, cancel, deadline);
                Err(Unavailable::UnsupportedBackend)
            }
        })
    }

    /// Invoke from the service's typed Interactive Ready event only. Ignore
    /// an event after that generation stops or ceases to be the owned ready
    /// service. Native scope is not a proof of actual GPU selection or VRAM.
    pub async fn observe_ready(&self, service_id: &str) {
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = service_id;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        self.native.observe(&self.services, service_id).await;
    }

    /// Resolve prospective effective options without launching anything. If
    /// an applied profile qualifies, bind its exact stopped generation too.
    pub async fn plan_interactive(
        &self,
        tuning: &InferenceTuning,
        request: StartRequest,
    ) -> Result<InteractivePlan, ServiceError> {
        self.services.validate_start_review(&request)?;
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let _ = tuning;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(profile) = self
            .native
            .profile_for(&self.services, tuning, &request)
            .await?
        {
            self.services.validate_start_review(&profile.request)?;
            return Ok(InteractivePlan {
                request: profile.request,
                baseline: Some((profile.service_id, profile.gpu_scope)),
            });
        }
        Ok(InteractivePlan {
            request,
            baseline: None,
        })
    }

    /// Re-resolve applied profile authority at confirmation. A changed
    /// profile never silently substitutes settings the user didn't review.
    pub async fn start_interactive(
        &self,
        tuning: &InferenceTuning,
        request: StartRequest,
        model: ServiceModel,
        expected: InteractivePlan,
        memory: MemoryApproval,
    ) -> Result<StartedService, ServiceError> {
        let current = self.plan_interactive(tuning, request).await?;
        if current != expected {
            return Err(ServiceError::Stale(
                "The effective launch settings changed since review. Review this launch again."
                    .into(),
            ));
        }
        self.services.start_reviewed(
            current.request,
            model,
            current
                .baseline
                .as_ref()
                .map(|(id, gpu)| (id.as_str(), gpu.as_str())),
            memory,
        )
    }
}

impl OwnedLlamaAuthority for ManagerAuthority {
    fn inventory(&self) -> AdapterFuture<'_, Inventory> {
        Box::pin(async {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            return self.native.inventory(&self.services).await;
            #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
            Err(Unavailable::UnsupportedBackend)
        })
    }

    fn prepare<'a>(
        &'a self,
        target: &'a super::Target,
        memory: MemoryApproval,
        cancel: tokio::sync::watch::Receiver<bool>,
        deadline: tokio::time::Instant,
    ) -> AdapterFuture<'a, Box<dyn OwnedLlamaSweep + 'a>> {
        self.prepare_for(target, ContextReview::Benchmark, memory, cancel, deadline)
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod native;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn real_authority_reports_missing_interactive_baseline_and_no_flatpak_backend() {
        #[cfg(windows)]
        let root = tempfile::Builder::new()
            .prefix("RustyStack-TuningTest-")
            .tempdir_in(crate::windows_native::os::local_app_data().unwrap())
            .unwrap();
        #[cfg(not(windows))]
        let root = tempfile::tempdir().unwrap();
        // Match the actual Windows known-folder boundary; lack of a ready
        // baseline must never create a model store on any target.
        let store = ModelStore::new(root.path()).unwrap();
        for host in [Host::Linux, Host::Flatpak, Host::Windows] {
            let managers = Arc::new(InferenceServices::new(host, root.path().to_owned()));
            let authority = ManagerAuthority::new(host, managers, store.clone());
            // An invented event cannot establish a witness or spawn anything.
            authority.observe_ready("unowned-service-id").await;
            let workspace = authority.tuning().workspace().await;
            assert!(workspace.inventory.targets.is_empty() && workspace.profiles.is_empty());
            assert_eq!(
                workspace.inventory.unavailable,
                Some(
                    if cfg!(all(target_os = "linux", target_arch = "x86_64")) && host == Host::Linux
                    {
                        Unavailable::ReadyBaselineRequired
                    } else {
                        Unavailable::UnsupportedBackend
                    }
                )
            );
        }
        assert!(!root.path().join("models-v1").exists());
    }
}
