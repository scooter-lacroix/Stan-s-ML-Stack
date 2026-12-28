//! Local-window commands only. The renderer describes a typed workload, not
//! a native process, filesystem path, URL, credential, or host/WSL target.
pub(crate) mod core_workspace;
pub(crate) mod evaluation;
mod file_checks;
mod lifecycle;
pub(crate) mod local_serve;
mod owned_work;
pub(crate) mod owner_install;
pub(crate) mod rocm_dependencies;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod rocm_review_worker;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod scoped_setup;
pub(crate) mod training_data;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod training_data_controller;
mod training_data_types;
pub(crate) mod training_run;
use self::file_checks::{CheckFailure, Kind};
use self::lifecycle::{launch_intent, Activity, Exit, Hub, LaunchReview, ReviewKind};
pub(crate) use self::{file_checks::Started as FileCheckStarted, lifecycle::ViewTicket};
use crate::{models::Models, Workbench};
use rusty_stack_desktop_engine::{
    inference_chat as chat, inference_service as service, inference_tuning as tuning,
    model_store::{ModelError, ModelHandle, ModelStore, ModelVerification},
    Host,
};
use serde::{Serialize, Serializer};
use std::{path::PathBuf, sync::Arc, time::Duration};
use tauri::{ipc::Channel, AppHandle, ExitRequestApi, Manager, State};
use tokio::sync::OnceCell;

const CLEAN_EXIT: Duration = Duration::from_secs(10);

#[derive(Clone, Debug)]
pub(crate) struct Snapshot(Arc<ServiceReceipt>);

// Watching and reading keep the original raw snapshot/null representation
// except while a revoked view's work drains or cleanup latches until exit.
#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum ServiceObservation {
    RestartRequired {
        kind: ServiceObservationKind,
        snapshot: Option<Snapshot>,
    },
    CleanupPending {
        kind: ServiceObservationKind,
        snapshot: (),
    },
    Current(Option<Snapshot>),
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) enum ServiceObservationKind {
    RestartRequired,
    CleanupPending,
}

impl ServiceObservation {
    fn restart_required(snapshot: Option<Snapshot>) -> Self {
        Self::RestartRequired {
            kind: ServiceObservationKind::RestartRequired,
            snapshot,
        }
    }

    fn cleanup_pending() -> Self {
        Self::CleanupPending {
            kind: ServiceObservationKind::CleanupPending,
            snapshot: (),
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ServiceReceipt {
    id: String,
    revision: u64,
    backend: service::Backend,
    model_id: String,
    purpose: service::Purpose,
    phase: service::Phase,
    prompt_format: Option<service::PromptFormatProof>,
    detail: String,
    logs: Vec<service::LogEntry>,
    logs_truncated: bool,
}

impl Serialize for Snapshot {
    fn serialize<S: Serializer>(&self, encoder: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(encoder)
    }
}

impl From<service::Snapshot> for Snapshot {
    fn from(raw: service::Snapshot) -> Self {
        // Explicit renderer receipt: private transport authority stays in the
        // engine. New internal snapshot fields are not exported implicitly.
        Self(Arc::new(ServiceReceipt {
            id: raw.id,
            revision: raw.revision,
            backend: raw.backend,
            model_id: raw.model_id,
            purpose: raw.purpose,
            phase: raw.phase,
            prompt_format: raw.prompt_format,
            detail: raw.detail,
            logs: raw.logs,
            logs_truncated: raw.logs_truncated,
        }))
    }
}

#[derive(Default)]
pub(crate) struct InferenceCommands {
    services: OnceCell<Arc<service::InferenceServices>>,
    binding: OnceCell<Arc<Binding>>,
    hub: Arc<Hub>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    runtime_installer: Arc<owner_install::Controller>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    rocm_acquisition: Arc<rocm_dependencies::AcquisitionController>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    core_workspace: Arc<
        scoped_setup::Controller<
            rusty_stack_desktop_engine::linux_python_workspace::ReviewedTarget,
        >,
    >,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    local_serve: Arc<local_serve::Controller>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    training_data: Arc<training_data_controller::Controller>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    training_run: Arc<training_run::Controller>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    training_setup:
        Arc<scoped_setup::Controller<rusty_stack_desktop_engine::training_setup::ReviewedSetup>>,
    chats: chat::Chats,
    file_checks: file_checks::FileChecks,
    evaluation_history: OnceCell<rusty_stack_desktop_engine::inference_eval::History>,
    tuning_history: OnceCell<tuning::History>,
}

struct Binding {
    authority: Arc<tuning::ManagerAuthority>,
    tuning: tuning::InferenceTuning,
    eval: rusty_stack_desktop_engine::inference_eval::Evaluation,
}

impl InferenceCommands {
    pub(crate) fn startup_state(&self, host: Host) -> (bool, bool, bool) {
        let (restart_required, cleanup_pending) = self.hub.cleanup_state();
        (
            owned_work::native_available(host),
            restart_required,
            cleanup_pending,
        )
    }

    async fn services(
        &self,
        app: &AppHandle,
        host: Host,
    ) -> Result<&Arc<service::InferenceServices>, String> {
        self.services
            .get_or_try_init(|| async {
                let home = if host == Host::Linux {
                    app.path()
                        .home_dir()
                        .map_err(|_| "The native Linux home directory could not be located.")?
                } else {
                    // Engine inventory supplies the actual Windows/Flatpak
                    // unsupported reason. A WSL selection cannot alter host.
                    PathBuf::new()
                };
                Ok(Arc::new(service::InferenceServices::new(host, home)))
            })
            .await
    }

    async fn binding(
        &self,
        host: Host,
        services: &Arc<service::InferenceServices>,
        models: &ModelStore,
    ) -> &Arc<Binding> {
        self.binding
            .get_or_init(|| async {
                let authority =
                    tuning::ManagerAuthority::new(host, services.clone(), models.clone());
                let tuning = authority.tuning();
                Arc::new(Binding {
                    authority,
                    tuning,
                    eval: Default::default(),
                })
            })
            .await
    }

    pub(crate) fn model_check_ticket(&self) -> Result<ViewTicket, ModelError> {
        self.hub
            .ticket()
            .map_err(|_| model_check_error(CheckFailure::Closed))
    }

    pub(crate) async fn verify_model_files(
        &self,
        store: &ModelStore,
        ticket: ViewTicket,
        handle: ModelHandle,
        events: Channel<FileCheckStarted>,
    ) -> Result<ModelVerification, ModelError> {
        self.file_checks
            .run(Kind::Model, ticket, events, |stop| {
                store.verify_with_planning_cancelable(handle, stop)
            })
            .await
            .map_err(model_check_error)
    }

    pub(crate) fn cancel_model_file_check(&self, id: &str) -> bool {
        self.hub
            .ticket()
            .is_ok_and(|ticket| self.file_checks.cancel(Kind::Model, &ticket, id))
    }

    pub(crate) fn replace_renderer(&self, open: bool) {
        if let Some(chat) = self.hub.replace_view(open) {
            self.chats.cancel(&chat);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            self.runtime_installer.retire_revoked();
            self.rocm_acquisition.retire_revoked();
            self.core_workspace.retire_revoked();
            self.training_data.retire_revoked();
            self.training_run.retire_revoked();
            self.training_setup.retire_revoked();
            self.local_serve.retire();
        }
    }

    /// App run-loop hook, not IPC. Wait once for our own verified cleanup;
    /// never wait on external/manual terminals or unrelated host checks.
    pub(crate) fn exit_requested(&self, app: &AppHandle, code: Option<i32>, api: &ExitRequestApi) {
        let (action, chat) = self.hub.begin_exit();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        self.local_serve.retire();
        if let Some(id) = chat {
            self.chats.cancel(&id);
        }
        match action {
            Exit::Proceed => {}
            Exit::Draining => api.prevent_exit(),
            Exit::Defer => {
                api.prevent_exit();
                let hub = self.hub.clone();
                let app = app.clone();
                tauri::async_runtime::spawn(async move {
                    if tokio::time::timeout(CLEAN_EXIT, hub.wait_idle())
                        .await
                        .is_err()
                    {
                        eprintln!("Owned inference cleanup did not confirm before the Desktop exit deadline.");
                    }
                    hub.complete_exit();
                    app.exit(code.unwrap_or(0));
                });
            }
        }
    }
}

fn model_check_error(error: CheckFailure<ModelError>) -> ModelError {
    let (code, message) = match error {
        CheckFailure::Busy => ("busy", "An explicit file check is already running."),
        CheckFailure::Closed => (
            "verifyCancelled",
            "The view closed; the local model file check was canceled.",
        ),
        CheckFailure::Start => ("worker", "Could not start the owned model file check."),
        CheckFailure::Work(error) => return error,
    };
    ModelError { code, message }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ServiceInventory {
    native_local_supported: bool,
    #[serde(flatten)]
    inventory: service::Inventory,
}

#[tauri::command]
pub(crate) async fn inference_service_inventory(
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<ServiceInventory, String> {
    inference.hub.ticket()?;
    let inventory = inference
        .services(&app, workbench.host)
        .await?
        .inventory()
        .await;
    Ok(ServiceInventory {
        native_local_supported: owned_work::native_available(workbench.host),
        inventory,
    })
}

#[tauri::command]
pub(crate) async fn inference_runtime_verify(
    events: Channel<FileCheckStarted>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<service::BackendInfo, String> {
    let ticket = inference.hub.ticket()?;
    let services = inference.services(&app, workbench.host).await?;
    inference
        .file_checks
        .run(Kind::Runtime, ticket, events, |stop| {
            services.verify_runtime(stop)
        })
        .await
        .map_err(|error| match error {
            CheckFailure::Busy => "An explicit file check is already running.".into(),
            CheckFailure::Closed => "The view closed; the runtime file check was canceled.".into(),
            CheckFailure::Start => "Could not start the owned runtime file check.".into(),
            CheckFailure::Work(error) => error.to_string(),
        })
}

fn dependency_check_error(error: CheckFailure<service::ServiceError>) -> String {
    match error {
        CheckFailure::Busy | CheckFailure::Work(service::ServiceError::Busy(_)) => {
            "dependencyCheckBusy"
        }
        CheckFailure::Work(service::ServiceError::Canceled(_)) => "dependencyCheckCanceled",
        _ => "dependencyCheckUnverified",
    }
    .into()
}

/// Deliberate read-only check of the fixed pinned Linux runtime only.
/// Hold the system gate separately from the UI future through the exact
/// worker's bounded stop and reap. A cancel acknowledgment is not completion.
#[tauri::command]
pub(crate) async fn inference_runtime_dependencies(
    events: Channel<FileCheckStarted>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<service::RuntimeDependencyCheck, String> {
    owned_work::require_native(workbench.host, service::Backend::RustyLlama)
        .map_err(|_| "dependencyCheckUnverified")?;
    let ticket = inference
        .hub
        .ticket()
        .map_err(|_| "dependencyCheckUnverified")?;
    let services = inference
        .services(&app, workbench.host)
        .await
        .map_err(|_| "dependencyCheckUnverified")?
        .clone();
    let activity = inference
        .hub
        .activity_for(&ticket, &workbench.operation)
        .map_err(|_| {
            if inference.hub.cleanup_state().0 {
                "dependencyCheckUnverified"
            } else {
                "dependencyCheckBusy"
            }
        })?;
    inference
        .file_checks
        .run(
            Kind::RuntimeDependencies,
            ticket,
            events,
            move |stop| async move {
                tauri::async_runtime::spawn(async move {
                    let _activity = activity;
                    services.check_runtime_dependencies(stop).await
                })
                .await
                .map_err(|_| {
                    service::ServiceError::Failed(
                        "The local dependency check did not settle.".into(),
                    )
                })?
            },
        )
        .await
        .map_err(dependency_check_error)
}

#[tauri::command]
pub(crate) fn inference_runtime_dependencies_cancel(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    let ticket = inference
        .hub
        .ticket()
        .map_err(|_| "dependencyCheckUnverified")?;
    Ok(inference
        .file_checks
        .cancel(Kind::RuntimeDependencies, &ticket, &id))
}

#[tauri::command]
pub(crate) fn inference_runtime_cancel(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    let ticket = inference.hub.ticket()?;
    Ok(inference.file_checks.cancel(Kind::Runtime, &ticket, &id))
}

#[tauri::command]
pub(crate) async fn inference_model_lookup(
    model_id: String,
    app: AppHandle,
    models: State<'_, Models>,
) -> Result<rusty_stack_desktop_engine::model_store::OwnedModel, String> {
    let handle = owned_work::handle(&model_id)?;
    models
        .store(&app)
        .await
        .map_err(|e| e.message.to_owned())?
        .owned_metadata(handle)
        .await
        .map_err(|e| e.message.to_owned())
}

#[tauri::command]
pub(crate) async fn inference_preset_model_lookup(
    request: rusty_stack_desktop_engine::model_store::OwnedVariantIdentity,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    models: State<'_, Models>,
    inference: State<'_, InferenceCommands>,
) -> Result<rusty_stack_desktop_engine::model_store::OwnedModel, String> {
    owned_work::require_native(workbench.host, service::Backend::RustyLlama)?;
    inference
        .hub
        .ticket()?
        .until_closed(async {
            models
                .store(&app)
                .await
                .map_err(|e| e.message.to_owned())?
                .owned_variant_metadata(request)
                .await
                .map_err(|e| e.message.to_owned())
        })
        .await
}

#[tauri::command]
pub(crate) fn inference_service_status(
    inference: State<'_, InferenceCommands>,
) -> ServiceObservation {
    inference.hub.status()
}

/// Register one channel for this main WebView. It replaces the prior channel
/// and returns the current copy; no on-navigation watcher, polling, or task.
#[tauri::command]
pub(crate) fn inference_service_watch(
    events: Channel<ServiceObservation>,
    inference: State<'_, InferenceCommands>,
) -> Result<ServiceObservation, String> {
    inference.hub.observe(events)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ServiceLaunchReview {
    review_id: String,
    effective_settings: service::ServiceSettings,
    memory: service::MemoryReview,
}

/// Review reads only the owned receipt/file metadata and tiny kernel
/// counters. It holds no mutation permit and never hashes or starts a model.
#[tauri::command]
pub(crate) async fn inference_service_review(
    request: service::StartRequest,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    models: State<'_, Models>,
    inference: State<'_, InferenceCommands>,
) -> Result<ServiceLaunchReview, String> {
    owned_work::require_native(workbench.host, request.backend)?;
    let handle = owned_work::handle(&request.model_id)?;
    let ticket = inference.hub.ticket()?;
    let request = launch_intent(request);
    let id = service::InferenceServices::new_review_id().map_err(|e| e.to_string())?;
    inference.hub.begin_launch_review(&ticket, id.clone())?;
    let reviewed = ticket
        .clone()
        .until_closed(async {
            let services = inference.services(&app, workbench.host).await?;
            let store = models.store(&app).await.map_err(|e| e.message.to_owned())?;
            let binding = inference.binding(workbench.host, services, store).await;
            let plan = binding
                .authority
                .plan_interactive(&binding.tuning, request.clone())
                .await
                .map_err(|error| error.to_string())?;
            let receipt = store
                .owned_metadata(handle)
                .await
                .map_err(|e| e.message.to_owned())?;
            let memory = service::MemoryReview::observe(receipt.variant.bytes).await;
            Ok(LaunchReview {
                id,
                request,
                plan,
                memory,
            })
        })
        .await?;
    let result = ServiceLaunchReview {
        review_id: reviewed.id.clone(),
        effective_settings: reviewed.plan.effective_settings(),
        memory: reviewed.memory,
    };
    inference.hub.remember_launch(&ticket, reviewed)?;
    Ok(result)
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct LaunchConsent {
    confirmed: bool,
    review_id: String,
    memory_acknowledged: bool,
}

#[tauri::command]
pub(crate) async fn inference_service_start(
    request: service::StartRequest,
    consent: LaunchConsent,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    models: State<'_, Models>,
    inference: State<'_, InferenceCommands>,
) -> Result<Snapshot, String> {
    if !consent.confirmed {
        return Err("Review and confirm this exact local service launch first.".into());
    }
    owned_work::require_native(workbench.host, request.backend)?;
    let handle = owned_work::handle(&request.model_id)?;
    let ticket = inference.hub.ticket()?;
    let (services, store, binding) = ticket
        .clone()
        .until_closed(async {
            let services = inference.services(&app, workbench.host).await?.clone();
            let store = models
                .store(&app)
                .await
                .map_err(|e| e.message.to_owned())?
                .clone();
            let binding = inference
                .binding(workbench.host, &services, &store)
                .await
                .clone();
            Ok((services, store, binding))
        })
        .await?;
    let activity = inference.hub.activity_for(&ticket, &workbench.operation)?;
    let (plan, memory) = inference.hub.take_launch(
        &ticket,
        &consent.review_id,
        &request,
        consent.memory_acknowledged,
    )?;
    let hub = inference.hub.clone();
    // The IPC response is not the owner of admitted work. A WebView reload or
    // app exit explicitly cancels its own ticket; dropped replies cannot
    // strand a worker or release the exclusivity permit before cleanup.
    tauri::async_runtime::spawn(async move {
        let (model, activity) = owned_work::verify(store, handle, &ticket, activity).await?;
        ticket.ensure_open()?;
        let mut revoked = ticket.clone();
        let started = tokio::select! {
            biased;
            _ = revoked.closed() => return Err("The local inference window closed before launch.".into()),
            result = binding.authority.start_interactive(&binding.tuning, request, model, plan, memory) => {
                result.map_err(|error| error.to_string())?
            }
        };
        let public = Snapshot::from(started.initial);
        hub.publish_progress(public.clone());
        tauri::async_runtime::spawn(owned_work::supervise(
            services,
            binding,
            started.updates,
            ticket,
            activity,
            hub,
        ));
        Ok(public)
    })
    .await
    .map_err(|_| "Could not complete the native inference launch operation.".to_owned())?
}

#[tauri::command]
pub(crate) fn inference_service_stop(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<Snapshot, String> {
    inference.hub.ticket()?;
    let service = inference
        .services
        .get()
        .ok_or("No owned interactive service is running.")?;
    service
        .stop(&id)
        .map(Snapshot::from)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn inference_chat_begin(
    request: chat::ChatRequest,
    context: Option<chat::ContextAction>,
    inference: State<'_, InferenceCommands>,
) -> Result<chat::Reservation, String> {
    let ticket = inference.hub.ticket()?;
    let service = inference
        .services
        .get()
        .ok_or("Start a managed local service before sending a prompt.")?;
    let connection = service
        .ready_connection(&request.service_id)
        .map_err(|error| error.to_string())?;
    if connection.backend() != service::Backend::RustyLlama
        || connection.fingerprint().source_revision != service::RUSTY_LLAMA_SOURCE_REVISION
        || connection.fingerprint().artifact_sha256 != service::RUSTY_LLAMA_ARCHIVE_SHA256
    {
        return Err(
            "The active runtime is not qualified for measured local Playground requests.".into(),
        );
    }
    let grant = connection
        .owned_http_grant()
        .map_err(|error| error.to_string())?;
    let result = if let Some(action) = context {
        inference.chats.begin_context(request, grant, action)?
    } else {
        inference.chats.begin(request, grant)?
    };
    if let Err(error) = inference.hub.register_chat(&ticket, &result.request_id) {
        inference.chats.cancel(&result.request_id);
        return Err(error);
    }
    Ok(result)
}

#[tauri::command]
pub(crate) async fn inference_chat_stream(
    request_id: String,
    events: Channel<chat::ChatEvent>,
    inference: State<'_, InferenceCommands>,
) -> Result<(), String> {
    let mut ticket = inference.hub.claim_chat_stream(&request_id)?;
    let hub = inference.hub.clone();
    let chats = inference.chats.clone();
    tauri::async_runtime::spawn(async move {
        let result = tokio::select! {
            biased;
            _ = ticket.closed() => {
                chats.cancel(&request_id);
                Err("The local inference window closed; the chat request was canceled.".into())
            }
            result = chats.stream(&request_id, |value| events.send(value).is_ok()) => result,
        };
        hub.finish_chat(&request_id);
        result
    })
    .await
    .map_err(|_| "Could not complete the local chat request.")?
}

#[tauri::command]
pub(crate) fn inference_chat_cancel(
    request_id: String,
    inference: State<'_, InferenceCommands>,
) -> chat::CancelOutcome {
    inference
        .hub
        .cancel_chat(&request_id, |id| inference.chats.cancel(id))
}

async fn tuning_state(
    app: &AppHandle,
    workbench: &Workbench,
    models: &Models,
    inference: &InferenceCommands,
) -> Result<Arc<Binding>, String> {
    inference.hub.ticket()?;
    let services = inference.services(app, workbench.host).await?;
    let models = models.store(app).await.map_err(|e| e.message.to_owned())?;
    Ok(inference
        .binding(workbench.host, services, models)
        .await
        .clone())
}

async fn tuning_history<'a>(
    app: &AppHandle,
    inference: &'a InferenceCommands,
) -> Result<&'a tuning::History, String> {
    inference
        .tuning_history
        .get_or_try_init(|| async {
            app.path()
                .app_local_data_dir()
                .map(tuning::History::new)
                .map_err(|_| {
                    "The app’s own benchmark history directory could not be located.".into()
                })
        })
        .await
}

#[tauri::command]
pub(crate) async fn inference_tuning_history(
    request: tuning::HistoryRequest,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<tuning::HistoryPage, String> {
    owned_work::require_native(workbench.host, service::Backend::RustyLlama)?;
    let view = inference.hub.ticket()?;
    let history = tuning_history(&app, &inference).await?;
    let reader = view.clone();
    view.until_closed(history.page_while(request, move || {
        reader.closed.has_changed().is_ok() && !*reader.closed.borrow()
    }))
    .await
}

#[tauri::command]
pub(crate) async fn inference_tuning_inventory(
    app: AppHandle,
    workbench: State<'_, Workbench>,
    models: State<'_, Models>,
    inference: State<'_, InferenceCommands>,
) -> Result<tuning::Workspace, String> {
    if !owned_work::native_available(workbench.host) {
        return Ok(tuning::Workspace {
            inventory: tuning::Inventory::unavailable(tuning::Unavailable::UnsupportedBackend),
            profiles: Vec::new(),
            latest_profile_run_id: None,
        });
    }
    Ok(tuning_state(&app, &workbench, &models, &inference)
        .await?
        .tuning
        .workspace()
        .await)
}

#[tauri::command]
pub(crate) async fn inference_tuning_preview(
    request: tuning::RunRequest,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    models: State<'_, Models>,
    inference: State<'_, InferenceCommands>,
) -> Result<tuning::Plan, String> {
    owned_work::require_native(workbench.host, service::Backend::RustyLlama)?;
    let ticket = inference.hub.ticket()?;
    let binding = tuning_state(&app, &workbench, &models, &inference).await?;
    let plan = ticket
        .clone()
        .until_closed(binding.tuning.preview(request))
        .await?;
    inference
        .hub
        .remember_review(&ticket, ReviewKind::Benchmark, &plan.id)?;
    Ok(plan)
}

#[tauri::command]
pub(crate) async fn inference_tuning_run(
    plan_id: String,
    confirmed: bool,
    memory_acknowledged: bool,
    progress: Channel<tuning::Progress>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<tuning::HistoryResult, String> {
    if !confirmed {
        return Err("Review and confirm the benchmark first.".into());
    }
    let state = inference
        .binding
        .get()
        .ok_or("Review an eligible local benchmark first.")?
        .clone();
    state
        .tuning
        .check_run_consent(&plan_id, memory_acknowledged)?;
    let services = inference
        .services
        .get()
        .ok_or("The native inference manager is unavailable.")?
        .clone();
    let (ticket, activity) =
        inference
            .hub
            .reviewed_activity(&workbench.operation, ReviewKind::Benchmark, &plan_id)?;

    // Storage is optional and cannot prevent a reviewed benchmark. Only
    // a native report after the existing owned-run drain can enter history.
    let history = tuning_history(&app, &inference).await.ok().cloned();
    tauri::async_runtime::spawn(async move {
        let (report, cleanup_confirmed) = owned_work::run_tuning(
            services,
            state,
            plan_id,
            memory_acknowledged,
            progress,
            ticket,
            activity,
        )
        .await?;
        let history_storage = match history {
            Some(history) => history.save(&report, cleanup_confirmed).await,
            None => tuning::HistoryStorage::NotSaved,
        };
        Ok(tuning::HistoryResult::after_cleanup(
            report,
            history_storage,
            cleanup_confirmed,
        ))
    })
    .await
    .map_err(|_| "Could not complete the owned benchmark operation.".to_owned())?
}

#[tauri::command]
pub(crate) fn inference_tuning_cancel(
    run_id: String,
    inference: State<'_, InferenceCommands>,
) -> bool {
    inference
        .binding
        .get()
        .is_some_and(|binding| binding.tuning.cancel(&run_id))
}

#[tauri::command]
pub(crate) async fn inference_tuning_profile_preview(
    request: tuning::ProfileRequest,
    inference: State<'_, InferenceCommands>,
) -> Result<tuning::ProfilePlan, String> {
    let ticket = inference.hub.ticket()?;
    let binding = inference
        .binding
        .get()
        .ok_or("Review a measured benchmark result first.")?;
    let plan = ticket
        .clone()
        .until_closed(binding.tuning.profile_preview(request))
        .await?;
    inference
        .hub
        .remember_review(&ticket, ReviewKind::Profile, &plan.id)?;
    Ok(plan)
}

#[tauri::command]
pub(crate) async fn inference_tuning_profile_apply(
    plan_id: String,
    confirmed: bool,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<tuning::ProfileState, String> {
    if !confirmed {
        return Err("Review and confirm the measured profile first.".into());
    }
    let binding = inference
        .binding
        .get()
        .ok_or("Review a measured benchmark profile first.")?;
    let (ticket, _activity) =
        inference
            .hub
            .reviewed_activity(&workbench.operation, ReviewKind::Profile, &plan_id)?;
    ticket
        .until_closed(binding.tuning.profile_apply(&plan_id, confirmed))
        .await
}
