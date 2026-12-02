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

fn main() {
    let smoke = std::env::args_os().skip(1).any(|arg| arg == "--smoke-test");
    tauri::Builder::default()
        .setup(|app| {
            let window = app.get_webview_window("main").ok_or_else(|| {
                std::io::Error::other("configured main workbench window was not created")
            })?;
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
            ui_ready
        ])
        .run(tauri::generate_context!())
        .expect("start Rusty Stack Desktop");
}
