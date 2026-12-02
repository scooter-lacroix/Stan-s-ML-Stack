#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#[cfg(windows)]
mod first_window;
use rusty_stack_desktop_engine as engine;
use serde::Serialize;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex, MutexGuard,
};
use tauri::{Manager, State};
use tokio::sync::{watch, Semaphore};

struct Workbench {
    // The app stays in the same host/Flatpak context for this process lifetime.
    host: engine::Host,
    check: Mutex<Option<watch::Sender<bool>>>,
    native: Mutex<Option<watch::Sender<bool>>>,
    probe: Semaphore,
    operation: Semaphore,
    terminal: std::sync::Arc<Semaphore>,
    smoke: bool,
    initialized: AtomicBool,
}
impl Workbench {
    fn check_slot(&self) -> MutexGuard<'_, Option<watch::Sender<bool>>> {
        self.check
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}
struct Running<'a>(&'a Workbench);
impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.check_slot().take();
    }
}

#[derive(Serialize)]
struct Startup {
    platform: &'static str,
    #[serde(rename = "windowsNative", skip_serializing_if = "Option::is_none")]
    windows_native: Option<engine::windows_native::Descriptor>,
    sandbox: &'static str,
    version: &'static str,
    catalog: &'static [engine::Component],
    #[serde(rename = "smokeRequired")]
    smoke_required: bool,
    runtime: engine::Runtime,
    capabilities: engine::Capabilities,
}

#[tauri::command]
fn startup(state: State<'_, Workbench>) -> Result<Startup, String> {
    let host = state.host;
    let catalog = engine::catalog()?;
    if state.smoke {
        state.initialized.store(true, Ordering::Release);
    }
    Ok(Startup {
        platform: host.platform(),
        windows_native: engine::windows_native::descriptor(),
        sandbox: host.sandbox(),
        version: env!("CARGO_PKG_VERSION"),
        catalog,
        smoke_required: state.smoke,
        runtime: engine::Runtime {
            available: None,
            detail: "Not checked yet.".into(),
        },
        capabilities: engine::Capabilities::default(),
    })
}

#[tauri::command]
async fn probe_runtime(state: State<'_, Workbench>) -> Result<engine::Probe, String> {
    let _job = state
        .probe
        .try_acquire()
        .map_err(|_| "A runtime check is already in progress.")?;
    Ok(engine::probe(state.host).await)
}

#[tauri::command]
async fn run_check(
    kind: engine::Check,
    state: State<'_, Workbench>,
) -> Result<engine::Report, engine::RunError> {
    let _operation = state
        .operation
        .try_acquire()
        .map_err(|_| "A terminal is being opened or another check is running.")?;
    let rx = {
        let mut slot = state.check_slot();
        if slot.is_some() {
            return Err("Another check is still running. Cancel it or wait for the result.".into());
        }
        let (tx, rx) = watch::channel(false);
        *slot = Some(tx);
        rx
    };
    let _release = Running(&state);
    engine::check(state.host, kind, rx).await
}

#[tauri::command]
fn cancel_check(state: State<'_, Workbench>) -> bool {
    state
        .check_slot()
        .as_ref()
        .is_some_and(|sender| sender.send(true).is_ok())
}

#[tauri::command]
async fn open_terminal(
    action: engine::Action,
    components: Vec<String>,
    receipt: tauri::ipc::Channel<engine::TerminalReceipt>,
    state: State<'_, Workbench>,
) -> Result<(), String> {
    let _operation = state
        .operation
        .try_acquire()
        .map_err(|_| "Wait for the current check or terminal request to finish.")?;
    let terminal_slot = state
        .terminal
        .clone()
        .try_acquire_owned()
        .map_err(|_| "A previous terminal launcher is still running.")?;
    let launcher = engine::open_terminal(state.host, action, components).await?;
    tauri::async_runtime::spawn(async move {
        let report = launcher.receipt().await;
        drop(terminal_slot);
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

#[tauri::command]
async fn windows_native_discover() -> Result<engine::windows_native::Discovery, String> {
    engine::windows_native::discover().await
}
struct PendingNative<'a>(&'a Workbench);
impl Drop for PendingNative<'_> {
    fn drop(&mut self) {
        self.0
            .native
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
    }
}
#[tauri::command]
async fn windows_native_apply(
    id: String,
    operation: engine::windows_native::Operation,
    generation: Option<String>,
    backend: Option<String>,
    progress: tauri::ipc::Channel<engine::windows_native::InstallProgress>,
    state: State<'_, Workbench>,
) -> Result<engine::windows_native::Outcome, String> {
    let _permit = state
        .operation
        .try_acquire()
        .map_err(|_| "Wait for the current workstation operation to finish.")?;
    let (tx, rx) = watch::channel(false);
    *state
        .native
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(tx);
    let _pending = PendingNative(&state);
    engine::windows_native::apply(
        id,
        operation,
        generation,
        backend,
        rx,
        std::sync::Arc::new(move |p| {
            let _ = progress.send(p);
        }),
    )
    .await
}
#[tauri::command]
fn windows_native_cancel(state: State<'_, Workbench>) -> bool {
    state
        .native
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .is_some_and(|tx| tx.send(true).is_ok())
}

#[cfg(windows)]
#[tauri::command]
async fn windows_native_image(
    window: tauri::WebviewWindow,
    generation: String,
    kind: engine::windows_native::graphics::ImageKind,
    settings: engine::windows_native::graphics::ImageSettings,
    backend: engine::windows_native::graphics::ImageBackend,
    progress: tauri::ipc::Channel<engine::windows_native::InstallProgress>,
    state: State<'_, Workbench>,
) -> Result<engine::windows_native::Outcome, String> {
    let _permit = state
        .operation
        .try_acquire()
        .map_err(|_| "Wait for the current workstation operation to finish.")?;
    let hwnd = window
        .hwnd()
        .map_err(|_| "Could not identify the owned native window.")?
        .0 as isize;
    let (tx, rx) = watch::channel(false);
    *state
        .native
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(tx);
    let _pending = PendingNative(&state);
    engine::windows_native::graphics::image(
        hwnd,
        &generation,
        kind,
        settings,
        backend,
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
    tauri::Builder::default()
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
        .manage(Workbench {
            host: engine::Host::current(),
            check: Mutex::new(None),
            probe: Semaphore::new(1),
            native: Mutex::new(None),
            operation: Semaphore::new(1),
            terminal: std::sync::Arc::new(Semaphore::new(1)),
            smoke,
            initialized: AtomicBool::new(false),
        })
        .invoke_handler(tauri::generate_handler![
            startup,
            probe_runtime,
            run_check,
            cancel_check,
            open_terminal,
            windows_native_discover,
            windows_native_apply,
            windows_native_cancel,
            windows_native_image,
            ui_ready
        ])
        .run(tauri::generate_context!())
        .expect("start Rusty Stack Desktop");
}
