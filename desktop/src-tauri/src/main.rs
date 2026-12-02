#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
use rusty_stack_desktop_engine as engine;
use serde::Serialize;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex, MutexGuard,
};
use tauri::State;
use tokio::sync::{watch, Semaphore};

struct Workbench {
    check: Mutex<Option<watch::Sender<bool>>>,
    probe: Semaphore,
    launch: Semaphore,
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
    runtime: engine::Runtime,
    capabilities: engine::Capabilities,
}

#[tauri::command]
fn startup(state: State<'_, Workbench>) -> Result<Startup, String> {
    let host = engine::Host::current();
    let catalog = engine::catalog()?;
    state.initialized.store(true, Ordering::Release);
    Ok(Startup {
        platform: host.platform(),
        sandbox: host.sandbox(),
        version: env!("CARGO_PKG_VERSION"),
        catalog,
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
    Ok(engine::probe(engine::Host::current()).await)
}

#[tauri::command]
async fn run_check(
    kind: engine::Check,
    state: State<'_, Workbench>,
) -> Result<engine::Report, String> {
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
    engine::check(engine::Host::current(), kind, rx).await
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
    state: State<'_, Workbench>,
) -> Result<(), String> {
    let _job = state
        .launch
        .try_acquire()
        .map_err(|_| "A terminal is already being opened.")?;
    engine::open_terminal(engine::Host::current(), action, components).await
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
        .manage(Workbench {
            check: Mutex::new(None),
            probe: Semaphore::new(1),
            launch: Semaphore::new(1),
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
