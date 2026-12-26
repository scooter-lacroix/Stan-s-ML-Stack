//! Native, read-only review for the exact owner ROCm dependency recipe.
//! No install IPC exists until a system broker can bind an immutable approved transaction.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use super::{
    file_checks::{CheckFailure, Kind},
    owned_work,
    rocm_review_worker::{run_stoppable, WorkerFailure},
    service, FileCheckStarted, InferenceCommands,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::Workbench;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use rusty_stack_desktop_engine::rocm_dependency_plan::{self, Review};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use serde::Serialize;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use tauri::{ipc::Channel, State};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DependencyReview {
    pub dependencies: Review,
    // A truthful explicit blocker; it is not a mutable renderer capability.
    pub installation: BrokerState,
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) enum BrokerState {
    ExactTransactionBrokerUnavailable,
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn error(e: CheckFailure<WorkerFailure>) -> String {
    match e {
        CheckFailure::Busy => "rocmReviewBusy",
        CheckFailure::Work(WorkerFailure::Canceled) => "rocmReviewCanceled",
        _ => "rocmReviewUnconfirmed",
    }
    .into()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tauri::command]
pub(crate) async fn inference_rocm_dependency_review(
    events: Channel<FileCheckStarted>,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<DependencyReview, String> {
    owned_work::require_native(workbench.host, service::Backend::RustyLlama)
        .map_err(|_| "rocmReviewUnsupported")?;
    let ticket = inference
        .hub
        .ticket()
        .map_err(|_| "rocmReviewUnconfirmed")?;
    let activity = inference
        .hub
        .activity_for(&ticket, &workbench.operation)
        .map_err(|_| {
            if inference.hub.cleanup_state().0 {
                "rocmReviewUnconfirmed"
            } else {
                "rocmReviewBusy"
            }
        })?;
    let dependencies = inference
        .file_checks
        .run(
            Kind::RocmDependencyPlan,
            ticket,
            events,
            move |stop| async move {
                // The owned task retains the workstation activity even if the
                // renderer drops the invoke future or closes its view.
                tauri::async_runtime::spawn(async move {
                    let _activity = activity;
                    run_stoppable(stop, |cancel| rocm_dependency_plan::review_native(&cancel)).await
                })
                .await
                .map_err(|_| WorkerFailure::Unconfirmed)?
            },
        )
        .await
        .map_err(error)?;
    Ok(DependencyReview {
        dependencies,
        installation: BrokerState::ExactTransactionBrokerUnavailable,
    })
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tauri::command]
pub(crate) fn inference_rocm_dependency_review_cancel(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    let ticket = inference
        .hub
        .ticket()
        .map_err(|_| "rocmReviewUnconfirmed")?;
    Ok(inference
        .file_checks
        .cancel(Kind::RocmDependencyPlan, &ticket, &id))
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[tauri::command]
pub(crate) fn inference_rocm_dependency_review() -> Result<(), String> {
    Err("rocmReviewUnsupported".into())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[tauri::command]
pub(crate) fn inference_rocm_dependency_review_cancel() -> Result<bool, String> {
    Err("rocmReviewUnsupported".into())
}
