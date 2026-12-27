use super::{
    lifecycle::terminal, service, tuning, Activity, Binding, Channel, Host, Hub, ModelStore,
    Snapshot, ViewTicket,
};
use rusty_stack_desktop_engine::model_store::ModelHandle;
use serde::{de::value, Deserialize};
use std::{sync::Arc, time::Duration};
use tokio::{
    sync::watch,
    time::{self, Instant},
};

const VERIFY_MODEL: Duration = Duration::from_secs(90);
const WAIT_AFTER_CANCEL: Duration = Duration::from_secs(8);

pub(super) fn native_available(host: Host) -> bool {
    cfg!(all(target_os = "linux", target_arch = "x86_64")) && host == Host::Linux
}

pub(super) fn require_native(host: Host, backend: service::Backend) -> Result<(), String> {
    if backend != service::Backend::RustyLlama {
        return Err("There is no independently verified native vLLM model/runtime integration on this host.".into());
    }
    if native_available(host) {
        return Ok(());
    }
    Err(match host {
        Host::Windows => "The pinned Rusty Llama service has no verified native Windows runtime. Desktop does not start WSL or upstream binaries instead.",
        Host::Flatpak => "This Flatpak cannot safely manage and verify the native host’s inference process.",
        Host::Linux => "There is no verified pinned native Rusty Llama runtime for this Linux architecture.",
    }.into())
}

pub(super) fn handle(id: &str) -> Result<ModelHandle, String> {
    ModelHandle::deserialize(value::StrDeserializer::<value::Error>::new(id))
        .map_err(|_| "Choose a model registered in this app’s local model library.".into())
}

pub(super) async fn verify(
    store: ModelStore,
    handle: ModelHandle,
    ticket: &ViewTicket,
    activity: Activity,
) -> Result<(service::ServiceModel, Activity), String> {
    let mut close = ticket.clone();
    let worker = ticket.clone();
    let deadline = Instant::now() + VERIFY_MODEL;
    // Activity moves into the file worker, including on cancellation,
    // timeout or abandoned IPC. No next native mutation can overlap a
    // blocking filesystem call still reading the owned model.
    let joined = tauri::async_runtime::spawn_blocking(move || {
        let verified = store
            .resolve_for_runtime_cancelable(&handle, || {
                *worker.closed.borrow() || Instant::now() >= deadline
            })
            .map_err(|error| error.message.to_owned())?;
        let model = service::ServiceModel::from_verified_store(verified);
        Ok((model, activity))
    });
    tokio::select! {
        biased;
        _=close.closed()=>Err("The local inference window closed while checking the owned model.".into()),
        _=time::sleep_until(deadline)=>Err("The owned model verification exceeded its 90-second limit. No service was started.".into()),
        result=joined=>result.map_err(|_|"Could not verify the registered local model.".to_owned())?,
    }
}

pub(super) async fn supervise(
    services: Arc<service::InferenceServices>,
    binding: Arc<Binding>,
    mut updates: watch::Receiver<service::Snapshot>,
    mut ticket: ViewTicket,
    activity: Activity,
    hub: Arc<Hub>,
) {
    let id = updates.borrow().id.clone();
    let mut ready_witnessed = false;
    let mut closing = false;
    let final_receipt = loop {
        if !closing && ticket.ensure_open().is_err() {
            closing = true;
            let _ = services.stop(&id);
        }
        let current = updates.borrow_and_update().clone();
        if current.phase == service::Phase::Ready && !ready_witnessed {
            ready_witnessed = true;
            // Capture the actual Ready generation without delaying an owned
            // stop on a slow observation or publishing Ready after a reload.
            tokio::select! {
                biased;
                _ = ticket.closed(), if !closing => {
                    closing = true;
                    let _ = services.stop(&id);
                    continue;
                }
                _ = time::timeout(Duration::from_secs(2), binding.authority.observe_ready(&id)) => {}
            }
            if updates.has_changed().unwrap_or(false) {
                continue;
            }
        }
        if terminal(current.phase) {
            // A terminal process phase alone cannot release the Workbench
            // mutation permit. Publish only after learning its disposition.
            break Some(Snapshot::from(current));
        }
        hub.publish_progress(Snapshot::from(current));
        tokio::select! {
            biased;
            _ = ticket.closed(), if !closing => {
                closing=true;
                let _=services.stop(&id);
            }
            result=updates.changed()=>if result.is_err(){break None;},
        }
    };
    if cleanup_confirmed(&services).await {
        activity.complete(final_receipt);
    } else {
        activity.protect_uncertain(final_receipt);
    }
}

pub(super) async fn run_tuning(
    services: Arc<service::InferenceServices>,
    binding: Arc<Binding>,
    plan: String,
    memory_acknowledged: bool,
    chan: Channel<tuning::Progress>,
    ticket: ViewTicket,
    activity: Activity,
) -> Result<(tuning::RunReport, bool), String> {
    ticket.ensure_open()?;
    let notify = |update| {
        if ticket.ensure_open().is_err() || chan.send(update).is_err() {
            binding.tuning.cancel(&plan);
        }
    };
    let close = ticket.clone();
    let run = binding
        .tuning
        .run(&plan, true, memory_acknowledged, &notify);
    tokio::pin!(run);
    let mut close = close;
    let result = tokio::select! {
        biased;
        // Poll the run first so its exact cancel ID is registered before the
        // close arm can signal it, yet never drop the run during cleanup.
        result=&mut run=>result,
        _=close.closed()=>{
            binding.tuning.cancel(&plan);
            (&mut run).await
        }
    };
    let cleaned = cleanup_confirmed(&services).await;
    if !cleaned {
        activity.protect_uncertain(None);
    }
    result.map(|report| (report, cleaned))
}

// A bounded wait only when a native worker still owns cleanup. There is no
// idle/polling task and no automatic recovery from an uncertain terminal.
pub(super) async fn cleanup_confirmed(services: &service::InferenceServices) -> bool {
    if !services.has_active_worker() {
        return true;
    }
    if let Some(mut updates) = services.current_worker_updates() {
        // The start future can be canceled before it returns its worker
        // lease; wait for the already-owned cleanup if it is still running.
        let _ = time::timeout(
            WAIT_AFTER_CANCEL,
            updates.wait_for(|value| terminal(value.phase)),
        )
        .await;
    }
    !services.has_active_worker()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binding_never_accepts_a_path_or_windows_target() {
        assert!(handle(&format!("gguf-{}", "ab".repeat(32))).is_ok());
        for value in [
            "/tmp/local.gguf",
            "C:\\fixture.gguf",
            "gguf-short",
            "http://127.0.0.1:5/",
        ] {
            assert!(handle(value).is_err());
        }
        for host in [Host::Windows, Host::Flatpak] {
            assert!(require_native(host, service::Backend::RustyLlama).is_err());
        }
        assert!(require_native(Host::Linux, service::Backend::Vllm).is_err());
    }
}
