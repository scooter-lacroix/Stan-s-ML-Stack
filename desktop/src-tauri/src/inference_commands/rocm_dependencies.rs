//! Exact native ROCm review and acquisition-only preparation. No installation
//! IPC exists; an ordinary unqualified desktop cannot invoke a privileged helper.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use super::{
    file_checks::{CheckFailure, Kind},
    owned_work,
    rocm_review_worker::{run_stoppable, WorkerFailure},
    scoped_setup::{CancelWhenDropped, Controller},
    service, FileCheckStarted, InferenceCommands,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::Workbench;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use rusty_stack_desktop_engine::{
    rocm_acquisition_client::{self, AcquisitionReceipt, AcquisitionResult},
    rocm_dependency_plan::{self, ExpectedInstallPlan, Review},
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use serde::Serialize;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::sync::atomic::Ordering;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use tauri::{ipc::Channel, State};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) type AcquisitionController = Controller<ExpectedInstallPlan>;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DependencyReview {
    pub dependencies: Review,
    // This only describes availability of the acquisition-only route on
    // this exact packaging build; it never authorizes a system installation.
    pub installation: BrokerState,
    #[serde(skip_serializing_if = "Option::is_none")]
    preparation_id: Option<String>,
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) enum BrokerState {
    ExactTransactionBrokerUnavailable,
    ExactArchivePreparationAvailable,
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
    let controller = inference.rocm_acquisition.clone();
    let id = controller
        .begin(&ticket)
        .map_err(|_| "rocmReviewUnconfirmed")?;
    let view = ticket.clone();
    inference
        .file_checks
        .run(
            Kind::RocmDependencyPlan,
            ticket,
            events,
            move |stop| async move {
                // Hold the shared activity through native constraint publication.
                // If ordinary distribution is not qualified, preserve the complete
                // existing read-only check, with no runnable acquisition receipt.
                tauri::async_runtime::spawn(async move {
                    let _activity = activity;
                    let (dependencies, constraint) = run_stoppable(stop, |cancel| {
                        if rocm_acquisition_client::available() {
                            let prepared = rocm_dependency_plan::review_install_constraint(&cancel);
                            (prepared.review, prepared.constraint)
                        } else {
                            (rocm_dependency_plan::review_native(&cancel), None)
                        }
                    })
                    .await?;
                    let can_prepare = constraint.is_some();
                    controller
                        .complete(&view, &id, constraint)
                        .map_err(|_| WorkerFailure::Unconfirmed)?;
                    Ok(DependencyReview {
                        dependencies,
                        installation: if can_prepare {
                            BrokerState::ExactArchivePreparationAvailable
                        } else {
                            BrokerState::ExactTransactionBrokerUnavailable
                        },
                        preparation_id: can_prepare.then_some(id),
                    })
                })
                .await
                .map_err(|_| WorkerFailure::Unconfirmed)?
            },
        )
        .await
        .map_err(error)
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

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tauri::command]
pub(crate) async fn inference_rocm_dependency_prepare(
    id: String,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<AcquisitionReceipt, String> {
    owned_work::require_native(workbench.host, service::Backend::RustyLlama)
        .map_err(|_| "rocmReviewUnsupported")?;
    let mut ticket = inference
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
    let Some((lease, reviewed)) = inference
        .rocm_acquisition
        .take(&ticket, &id)
        .map_err(|_| "rocmPreparationReviewRequired")?
    else {
        return Ok(AcquisitionReceipt::new(
            AcquisitionResult::AcquisitionStoppedNotInstalled,
        ));
    };
    let signal = lease.cancel.clone();
    let cancel = CancelWhenDropped(signal.clone());
    let view = ticket.clone();
    // The worker owns the activity, single-use review and control pipe even
    // if the renderer abandons its IPC. Stop joins the actual child, not just
    // its local future. Only an unconfirmed cleanup latches the native gate.
    let mut joined = tauri::async_runtime::spawn_blocking(move || {
        let _lease = lease;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rocm_acquisition_client::prepare(reviewed, || {
                *view.closed.borrow() || signal.load(Ordering::Acquire)
            })
        }))
        .unwrap_or_else(|_| {
            AcquisitionReceipt::new(AcquisitionResult::NativeOwnerOrStageCleanupUncertain)
        });
        if result.cleanup_uncertain() {
            activity.protect_uncertain(None);
        }
        result
    });
    tokio::select! {
        result = &mut joined => result,
        _ = ticket.closed() => { cancel.0.store(true, Ordering::Release); joined.await }
    }
    .map_err(|_| "rocmReviewUnconfirmed".into())
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tauri::command]
pub(crate) fn inference_rocm_dependency_prepare_cancel(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    let ticket = inference
        .hub
        .ticket()
        .map_err(|_| "rocmReviewUnconfirmed")?;
    Ok(inference.rocm_acquisition.cancel(&ticket, &id))
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tauri::command]
pub(crate) fn inference_rocm_dependency_prepare_discard(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    let ticket = inference
        .hub
        .ticket()
        .map_err(|_| "rocmReviewUnconfirmed")?;
    Ok(inference.rocm_acquisition.discard(&ticket, &id))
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
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[tauri::command]
pub(crate) fn inference_rocm_dependency_prepare() -> Result<(), String> {
    Err("rocmReviewUnsupported".into())
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[tauri::command]
pub(crate) fn inference_rocm_dependency_prepare_cancel() -> Result<bool, String> {
    Err("rocmReviewUnsupported".into())
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[tauri::command]
pub(crate) fn inference_rocm_dependency_prepare_discard() -> Result<bool, String> {
    Err("rocmReviewUnsupported".into())
}
