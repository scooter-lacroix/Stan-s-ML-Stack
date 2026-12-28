#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#[cfg(windows)]
mod first_window;
mod inference_commands;
mod models;
mod native_job;
#[cfg(any(windows, test))]
mod wsl_scope;
use rusty_stack_desktop_engine as engine;
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, MutexGuard,
};
use tauri::{Manager, State};
use tokio::sync::{watch, OnceCell, Semaphore};
#[cfg(windows)]
use wsl_scope::WslReview;

struct Workbench {
    // The app stays in the same host/Flatpak context for this process lifetime.
    host: engine::Host,
    check: Mutex<Option<watch::Sender<bool>>>,
    benchmark_notebook: OnceCell<engine::BenchmarkNotebook>,
    native: native_job::NativeJob,
    #[cfg(windows)]
    wsl: Mutex<WslReview>,
    probe: Semaphore,
    operation: Arc<Semaphore>,
    smoke: bool,
    initialized: AtomicBool,
}
impl Workbench {
    #[cfg(windows)]
    fn wsl_slot(&self) -> MutexGuard<'_, WslReview> {
        self.wsl
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn wsl_view(&self) -> Option<u64> {
        #[cfg(windows)]
        return self.wsl_slot().view();
        #[cfg(not(windows))]
        None
    }

    fn reviewed_wsl(&self, view: Option<u64>) -> Result<Option<Arc<engine::WslApproval>>, String> {
        #[cfg(windows)]
        {
            self.wsl_slot().approval(view)
        }
        #[cfg(not(windows))]
        {
            let _ = view;
            Ok(None)
        }
    }

    fn check_slot(&self) -> MutexGuard<'_, Option<watch::Sender<bool>>> {
        self.check
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn begin_terminal(&self) -> Result<tokio::sync::OwnedSemaphorePermit, String> {
        self.operation
            .clone()
            .try_acquire_owned()
            .map_err(|_| "Wait for the current check or terminal request to finish.".into())
    }

    fn begin_check(&self) -> Result<(watch::Receiver<bool>, Running<'_>), engine::RunError> {
        let operation = self
            .operation
            .try_acquire()
            .map_err(|_| "A terminal is being opened or another check is running.")?;
        let mut slot = self.check_slot();
        if slot.is_some() {
            return Err("Another check is still running. Cancel it or wait for the result.".into());
        }
        let (tx, rx) = watch::channel(false);
        *slot = Some(tx);
        Ok((
            rx,
            Running {
                workbench: self,
                _operation: operation,
            },
        ))
    }
}
struct Running<'a> {
    workbench: &'a Workbench,
    _operation: tokio::sync::SemaphorePermit<'a>,
}
impl Drop for Running<'_> {
    fn drop(&mut self) {
        // Clear the cancellation slot while the workstation is still reserved.
        self.workbench.check_slot().take();
    }
}

#[derive(Serialize)]
struct Startup {
    platform: &'static str,
    #[serde(rename = "windowsNative", skip_serializing_if = "Option::is_none")]
    windows_native: Option<engine::windows_native::Descriptor>,
    #[serde(rename = "wslView", skip_serializing_if = "Option::is_none")]
    wsl_view: Option<u64>,
    sandbox: &'static str,
    version: &'static str,
    catalog: &'static [engine::Component],
    #[serde(rename = "smokeRequired")]
    smoke_required: bool,
    #[serde(rename = "nativeInferenceSupported")]
    native_inference_supported: bool,
    #[serde(rename = "nativePythonWorkspaceSupported")]
    native_python_workspace_supported: bool,
    #[serde(rename = "nativeTrainingDataSupported")]
    native_training_data_supported: bool,
    #[serde(rename = "inferenceRestartRequired")]
    inference_restart_required: bool,
    #[serde(rename = "inferenceCleanupPending")]
    inference_cleanup_pending: bool,
    target: Option<engine::HostActionTarget>,
    runtime: engine::Runtime,
    capabilities: engine::Capabilities,
}

#[tauri::command]
fn startup(
    state: State<'_, Workbench>,
    inference: State<'_, inference_commands::InferenceCommands>,
) -> Result<Startup, String> {
    let host = state.host;
    let (native_inference_supported, inference_restart_required, inference_cleanup_pending) =
        inference.startup_state(host);
    let catalog = engine::catalog()?;
    if state.smoke {
        state.initialized.store(true, Ordering::Release);
    }
    Ok(Startup {
        platform: host.platform(),
        windows_native: engine::windows_native::descriptor(),
        wsl_view: state.wsl_view(),
        sandbox: host.sandbox(),
        version: env!("CARGO_PKG_VERSION"),
        catalog,
        smoke_required: state.smoke,
        native_python_workspace_supported: cfg!(all(target_os = "linux", target_arch = "x86_64"))
            && host == engine::Host::Linux,
        native_training_data_supported: cfg!(all(target_os = "linux", target_arch = "x86_64"))
            && host == engine::Host::Linux,
        native_inference_supported,
        inference_restart_required,
        inference_cleanup_pending,
        target: None,
        runtime: engine::Runtime {
            available: None,
            detail: "Not checked yet.".into(),
        },
        capabilities: engine::Capabilities::default(),
    })
}

#[tauri::command]
async fn probe_runtime(
    wsl_view: Option<u64>,
    state: State<'_, Workbench>,
) -> Result<engine::Probe, engine::HostCheckError> {
    let _job = state
        .probe
        .try_acquire()
        .map_err(|_| engine::RunError::from("A runtime check is already in progress."))?;
    let reviewed = state
        .reviewed_wsl(wsl_view)
        .map_err(engine::RunError::from)?;
    Ok(engine::probe(state.host, reviewed.as_deref()).await)
}

#[tauri::command]
async fn run_check(
    kind: engine::Check,
    wsl_view: Option<u64>,
    state: State<'_, Workbench>,
) -> Result<engine::HostCheckReport, engine::HostCheckError> {
    let (rx, _running) = state.begin_check()?;
    let reviewed = state
        .reviewed_wsl(wsl_view)
        .map_err(engine::RunError::from)?;
    engine::check(state.host, reviewed.as_deref(), kind, rx).await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HostCheckReply {
    #[serde(flatten)]
    report: engine::HostCheckReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    benchmark_history_storage: Option<engine::NotebookStorage>,
}

async fn benchmark_notebook<'a>(
    app: &tauri::AppHandle,
    state: &'a Workbench,
) -> Result<&'a engine::BenchmarkNotebook, String> {
    if !engine::BenchmarkNotebook::supported(state.host) {
        return Err("CLI-reported observations are unavailable on this target.".into());
    }
    state
        .benchmark_notebook
        .get_or_try_init(|| async {
            app.path()
                .app_local_data_dir()
                .map(engine::BenchmarkNotebook::new)
                .map_err(|_| {
                    "The app’s observation notebook directory could not be located.".to_owned()
                })
        })
        .await
}

#[tauri::command]
async fn run_host_check(
    request: engine::HostCheckRequest,
    wsl_view: Option<u64>,
    app: tauri::AppHandle,
    state: State<'_, Workbench>,
) -> Result<HostCheckReply, engine::HostCheckError> {
    let (rx, _running) = state.begin_check()?;
    let reviewed = state
        .reviewed_wsl(wsl_view)
        .map_err(engine::RunError::from)?;
    let report = engine::check_host(state.host, reviewed.as_deref(), request, rx).await?;
    // Only the actual terminal typed receipt is eligible. No new command is
    // dispatched and no renderer-provided JSON can request a save.
    let benchmark_history_storage = if report.benchmark_observation.is_some() {
        Some(if !engine::BenchmarkNotebook::supported(state.host) {
            engine::NotebookStorage::UnsupportedTarget
        } else if let Ok(notebook) = benchmark_notebook(&app, &state).await {
            // The check permit is retained while awaited normally. If the
            // caller leaves, the already-terminal notebook publication keeps
            // its own owned writer lease, not ownership of this check permit.
            notebook.save_terminal(state.host, &report).await
        } else {
            engine::NotebookStorage::NotSaved
        })
    } else {
        None
    };
    Ok(HostCheckReply {
        report,
        benchmark_history_storage,
    })
}

#[tauri::command]
async fn host_benchmark_history(
    request: engine::NotebookRequest,
    app: tauri::AppHandle,
    window: tauri::WebviewWindow,
    state: State<'_, Workbench>,
) -> Result<engine::NotebookPage, String> {
    if window.label() != "main" {
        return Err("CLI-reported observations are unavailable on this target.".into());
    }
    benchmark_notebook(&app, &state)
        .await?
        .page(state.host, request)
        .await
}

#[tauri::command]
fn cancel_check(wsl_view: Option<u64>, state: State<'_, Workbench>) -> bool {
    if state.host == engine::Host::Windows && state.reviewed_wsl(wsl_view).is_err() {
        return false;
    }
    state
        .check_slot()
        .as_ref()
        .is_some_and(|sender| sender.send(true).is_ok())
}

#[derive(Serialize)]
#[serde(untagged)]
enum HostActionFailure {
    WslReview { kind: &'static str, message: String },
    Regular(String),
}
impl From<String> for HostActionFailure {
    fn from(message: String) -> Self {
        Self::Regular(message)
    }
}
fn scope_failure(
    host: engine::Host,
    approval: Option<&engine::WslApproval>,
    message: String,
) -> HostActionFailure {
    if host == engine::Host::Windows && approval.is_none_or(|lease| !lease.is_active()) {
        HostActionFailure::WslReview {
            kind: "wslReview",
            message,
        }
    } else {
        HostActionFailure::Regular(message)
    }
}

#[tauri::command]
async fn preview_host_action(
    request: engine::HostActionRequest,
    wsl_view: Option<u64>,
    state: State<'_, Workbench>,
) -> Result<engine::HostActionPlan, HostActionFailure> {
    let reviewed = state
        .reviewed_wsl(wsl_view)
        .map_err(|message| scope_failure(state.host, None, message))?;
    engine::preview_host_action(state.host, reviewed.as_deref(), &request)
        .await
        .map_err(|message| scope_failure(state.host, reviewed.as_deref(), message))
}

#[tauri::command]
async fn open_host_terminal(
    request: engine::HostActionRequest,
    confirmed: bool,
    target: engine::HostActionTarget,
    wsl_view: Option<u64>,
    receipt: tauri::ipc::Channel<engine::TerminalReceipt>,
    state: State<'_, Workbench>,
) -> Result<(), HostActionFailure> {
    let operation = state.begin_terminal()?;
    let reviewed = state
        .reviewed_wsl(wsl_view)
        .map_err(|message| scope_failure(state.host, None, message))?;
    let launcher =
        engine::open_host_terminal(state.host, reviewed.as_deref(), request, confirmed, target)
            .await
            .map_err(|message| scope_failure(state.host, reviewed.as_deref(), message))?;
    tauri::async_runtime::spawn(async move {
        let report = launcher.receipt().await;
        drop(operation);
        // The window may have closed; this does not cancel an approved handoff.
        let _ = receipt.send(report);
    });
    Ok(())
}

#[tauri::command]
fn ui_ready(
    component_count: usize,
    app: tauri::AppHandle,
    state: State<'_, Workbench>,
) -> Result<(), String> {
    if state.smoke {
        if !state.initialized.load(Ordering::Acquire)
            || component_count == 0
            || component_count != engine::catalog()?.len()
        {
            return Err("Renderer did not initialize the bundled component catalog.".into());
        }
        app.exit(42); // deliberately distinct from closing the window or a launcher exiting 0
    }
    Ok(())
}

#[derive(Serialize)]
struct WslReviewOutcome {
    view: u64,
    approved: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

#[tauri::command]
async fn wsl_request_connection(
    wsl_view: Option<u64>,
    window: tauri::WebviewWindow,
    state: State<'_, Workbench>,
) -> Result<WslReviewOutcome, String> {
    #[cfg(windows)]
    {
        if window.label() != "main" || state.host != engine::Host::Windows {
            return Err("The native Windows workbench is required to review WSL.".into());
        }
        let _operation = state.begin_terminal()?;
        let _probe = state
            .probe
            .try_acquire()
            .map_err(|_| "Wait for the current runtime check to finish.")?;
        let owner = window
            .hwnd()
            .map_err(|_| "The Windows workbench is no longer available.")?
            .0 as usize;
        let epoch = {
            let mut slot = state.wsl_slot();
            slot.check_view(wsl_view)?;
            slot.reset()
        };
        let (reviewed, reason) = match engine::review_windows_wsl(owner, Arc::clone(&epoch)).await {
            Ok(reviewed) => (reviewed, None),
            Err(error) => (None, Some(error)),
        };
        let mut slot = state.wsl_slot();
        let view = slot
            .view()
            .ok_or("Reopen Rusty Stack to renew the WSL workbench.")?;
        let approved = slot.record(&epoch, reviewed)?;
        Ok(WslReviewOutcome {
            view,
            approved,
            reason,
        })
    }
    #[cfg(not(windows))]
    {
        let _ = (window, state, wsl_view);
        Err("WSL is a separate Windows target.".into())
    }
}

#[tauri::command]
fn wsl_disconnect(wsl_view: Option<u64>, state: State<'_, Workbench>) -> Option<u64> {
    #[cfg(windows)]
    {
        let mut slot = state.wsl_slot();
        if slot.check_view(wsl_view).is_err() {
            return None;
        }
        slot.reset();
        slot.view()
    }
    #[cfg(not(windows))]
    {
        let _ = (state, wsl_view);
        None
    }
}

#[tauri::command]
async fn windows_native_discover() -> Result<engine::windows_native::Discovery, String> {
    engine::windows_native::discover().await
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct NativeApplyRequest {
    job_id: native_job::JobId,
    id: String,
    operation: engine::windows_native::Operation,
    generation: Option<String>,
    backend: Option<String>,
    selection_revision: Option<String>,
}

#[tauri::command]
async fn windows_native_apply(
    request: NativeApplyRequest,
    progress: tauri::ipc::Channel<engine::windows_native::InstallProgress>,
    state: State<'_, Workbench>,
) -> Result<engine::windows_native::ComponentOutcome, String> {
    let _permit = state
        .operation
        .try_acquire()
        .map_err(|_| "Wait for the current workstation operation to finish.")?;
    let (_pending, rx) = state.native.begin(request.job_id)?;
    engine::windows_native::apply(
        request.id,
        request.operation,
        request.generation,
        request.backend,
        request.selection_revision,
        rx,
        std::sync::Arc::new(move |p| {
            let _ = progress.send(p);
        }),
    )
    .await
}
#[tauri::command]
fn windows_native_cancel(job_id: native_job::JobId, state: State<'_, Workbench>) -> bool {
    state.native.cancel(job_id)
}

#[cfg(windows)]
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct NativeImageRequest {
    job_id: native_job::JobId,
    generation: String,
    selection_revision: String,
    kind: engine::windows_native::graphics::ImageKind,
    settings: engine::windows_native::graphics::ImageSettings,
    backend: engine::windows_native::graphics::ImageBackend,
}

#[cfg(windows)]
#[tauri::command]
async fn windows_native_image(
    window: tauri::WebviewWindow,
    request: NativeImageRequest,
    progress: tauri::ipc::Channel<engine::windows_native::InstallProgress>,
    state: State<'_, Workbench>,
) -> Result<engine::windows_native::graphics::ImageOutcome, String> {
    let _permit = state
        .operation
        .try_acquire()
        .map_err(|_| "Wait for the current workstation operation to finish.")?;
    let hwnd = window
        .hwnd()
        .map_err(|_| "Could not identify the owned native window.")?
        .0 as isize;
    let (_pending, rx) = state.native.begin(request.job_id)?;
    engine::windows_native::graphics::image(
        hwnd,
        engine::windows_native::graphics::ReviewedImageSelection {
            generation: &request.generation,
            selection_revision: &request.selection_revision,
        },
        request.kind,
        request.settings,
        request.backend,
        rx,
        std::sync::Arc::new(move |p| {
            let _ = progress.send(p);
        }),
    )
    .await
}
#[cfg(not(windows))]
#[tauri::command]
fn windows_native_image() -> Result<(), String> {
    Err("The native graphics module is available only on Windows.".into())
}

fn main() {
    #[cfg(windows)]
    if std::env::args_os()
        .nth(1)
        .is_some_and(|s| s == "--windows-native-hip-check")
    {
        match engine::windows_native::run_probe_mode() {
            Ok(report) => println!("RUSTY-HIP/1 {report}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(4);
            }
        }
        return;
    }
    let smoke = std::env::args_os().skip(1).any(|arg| arg == "--smoke-test");
    let app = tauri::Builder::default()
        .setup(|app| {
            let window = app.get_webview_window("main").ok_or_else(|| {
                std::io::Error::other("configured main workbench window was not created")
            })?;
            #[cfg(windows)]
            engine::windows_native::graphics::register_resource_dir(&app.path().resource_dir()?)?;
            // On GTK the pre-map cached outer size is not a frame extent.
            // Linux uses the native builder’s work-area hint and compositor placement.
            #[cfg(windows)]
            if let Err(err) = first_window::fit(&window) {
                // Don't strand the user in an invisible process if the window
                // manager cannot supply or apply pre-show geometry.
                eprintln!("Initial window fitting unavailable: {err}");
            }
            window.show()?;
            Ok(())
        })
        .manage(models::Models::default())
        .manage(inference_commands::InferenceCommands::default())
        .on_page_load(|webview, payload| {
            if webview.label() == "main"
                && payload.event() == tauri::webview::PageLoadEvent::Started
            {
                #[cfg(windows)]
                webview.state::<Workbench>().wsl_slot().reset();
                webview
                    .state::<inference_commands::InferenceCommands>()
                    .replace_renderer(true);
            }
        })
        .on_window_event(|window, event| {
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Destroyed) {
                #[cfg(windows)]
                window.state::<Workbench>().wsl_slot().reset();
                window
                    .state::<inference_commands::InferenceCommands>()
                    .replace_renderer(false);
            }
        })
        .manage(Workbench {
            host: engine::Host::current(),
            check: Mutex::new(None),
            benchmark_notebook: OnceCell::new(),
            probe: Semaphore::new(1),
            native: native_job::NativeJob::default(),
            #[cfg(windows)]
            wsl: Mutex::new(WslReview::default()),
            operation: Arc::new(Semaphore::new(1)),
            smoke,
            initialized: AtomicBool::new(false),
        })
        .invoke_handler(tauri::generate_handler![
            startup,
            probe_runtime,
            run_check,
            run_host_check,
            host_benchmark_history,
            cancel_check,
            preview_host_action,
            open_host_terminal,
            wsl_request_connection,
            wsl_disconnect,
            windows_native_discover,
            windows_native_apply,
            windows_native_cancel,
            windows_native_image,
            ui_ready,
            models::model_search,
            models::model_inspect,
            models::model_recommend,
            models::model_compare_variants,
            models::model_review_download,
            models::model_download,
            models::model_cancel_download,
            models::model_list_owned,
            models::model_verify,
            models::model_cancel_verify,
            inference_commands::inference_service_inventory,
            inference_commands::owner_install::inference_owner_install_review,
            inference_commands::owner_install::inference_owner_install,
            inference_commands::owner_install::inference_owner_install_discard,
            inference_commands::owner_install::inference_owner_install_cancel,
            inference_commands::inference_runtime_verify,
            inference_commands::inference_runtime_dependencies,
            inference_commands::rocm_dependencies::inference_rocm_dependency_review,
            inference_commands::core_workspace::core_component_inventory,
            inference_commands::training_data::training_data_select,
            inference_commands::training_data::training_data_recheck,
            inference_commands::training_data::training_data_cancel,
            inference_commands::training_run::training_run_status,
            inference_commands::training_run::training_run_review,
            inference_commands::training_run::training_run_start,
            inference_commands::training_run::training_run_discard,
            inference_commands::training_run::training_run_pause,
            inference_commands::training_run::training_run_stop,
            inference_commands::training_run::training_setup_review,
            inference_commands::training_run::training_setup_prepare,
            inference_commands::training_run::training_setup_cancel,
            inference_commands::training_run::training_setup_discard,
            inference_commands::core_workspace::core_python_workspace_review,
            inference_commands::core_workspace::core_python_workspace_prepare,
            inference_commands::core_workspace::core_python_workspace_cancel,
            inference_commands::core_workspace::core_python_workspace_discard,
            inference_commands::inference_runtime_dependencies_cancel,
            inference_commands::rocm_dependencies::inference_rocm_dependency_review_cancel,
            inference_commands::rocm_dependencies::inference_rocm_dependency_prepare,
            inference_commands::rocm_dependencies::inference_rocm_dependency_prepare_cancel,
            inference_commands::rocm_dependencies::inference_rocm_dependency_prepare_discard,
            inference_commands::inference_runtime_cancel,
            inference_commands::inference_model_lookup,
            inference_commands::inference_preset_model_lookup,
            inference_commands::inference_service_status,
            inference_commands::inference_service_watch,
            inference_commands::inference_service_review,
            inference_commands::inference_service_start,
            inference_commands::inference_service_stop,
            inference_commands::local_serve::local_serve_review,
            inference_commands::local_serve::local_serve_discard,
            inference_commands::local_serve::local_serve_start,
            inference_commands::local_serve::local_serve_status,
            inference_commands::local_serve::local_serve_reveal,
            inference_commands::local_serve::local_serve_stop,
            inference_commands::inference_chat_begin,
            inference_commands::inference_chat_stream,
            inference_commands::inference_chat_cancel,
            inference_commands::evaluation::inference_eval_history,
            inference_commands::evaluation::inference_eval_preview,
            inference_commands::evaluation::inference_eval_run,
            inference_commands::evaluation::inference_eval_cancel,
            inference_commands::inference_tuning_history,
            inference_commands::inference_tuning_inventory,
            inference_commands::inference_tuning_preview,
            inference_commands::inference_tuning_run,
            inference_commands::inference_tuning_cancel,
            inference_commands::inference_tuning_profile_preview,
            inference_commands::inference_tuning_profile_apply,
        ])
        .build(tauri::generate_context!())
        .expect("start Rusty Stack Desktop");

    // Tauri 2 creates configured windows on Ready, before Rusty Stack's
    // setup callback. Do not let its default WebView2 bootstrap choose the
    // owner of the still-absent shell root. A refused preflight stays scoped
    // to Models: the normal store read will report actual current failures.
    #[cfg(windows)]
    if models::prepare_windows_shell_directory(app.handle()).is_err() {
        eprintln!("Windows Models shell-directory preparation unavailable.");
    }

    app.run(|app, event| {
        if let tauri::RunEvent::ExitRequested { api, code, .. } = event {
            app.state::<inference_commands::InferenceCommands>()
                .exit_requested(app, code, &api);
        }
    });
}

#[cfg(test)]
mod lease_tests {
    use super::*;

    #[test]
    fn ordinary_host_check_reply_preserves_existing_wire_without_notebook_field() {
        let reply = HostCheckReply {
            report: engine::HostCheckReport {
                target: engine::HostActionTarget::Linux {},
                report: engine::Report {
                    ok: true,
                    exit_code: Some(0),
                    output: "fixture".into(),
                    diagnostics: String::new(),
                    output_truncated: false,
                    diagnostics_truncated: false,
                },
                benchmark_observation: None,
            },
            benchmark_history_storage: None,
        };
        assert_eq!(
            serde_json::to_value(reply).unwrap(),
            serde_json::json!({
                "target":{"kind":"linux"},"ok":true,"exitCode":0,"output":"fixture","diagnostics":"",
                "outputTruncated":false,"diagnosticsTruncated":false
            })
        );
    }

    #[test]
    fn terminal_receipt_and_check_cannot_own_the_workstation_together() {
        let workbench = Workbench {
            host: engine::Host::Linux,
            check: Mutex::new(None),
            benchmark_notebook: OnceCell::new(),
            native: native_job::NativeJob::default(),
            #[cfg(windows)]
            wsl: Mutex::new(WslReview::default()),
            probe: Semaphore::new(1),
            operation: Arc::new(Semaphore::new(1)),
            smoke: false,
            initialized: AtomicBool::new(false),
        };
        {
            let _receipt = workbench.begin_terminal().unwrap();
            assert!(workbench.begin_check().is_err());
            assert!(workbench.begin_terminal().is_err());
            assert!(workbench.operation.try_acquire().is_err(), "native lease");
        }
        {
            let (_, _running) = workbench.begin_check().unwrap();
            assert!(workbench.begin_terminal().is_err());
        }
        assert!(workbench.begin_terminal().is_ok());
    }
}
