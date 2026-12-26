//! Named, per-user Python preparation or one reviewed pinned MPI4Py wheel. No command, directory, Python,
//! environment name or network authority comes from the renderer.
use super::{Channel, InferenceCommands, Workbench};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, State};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Offer {
    state: &'static str,
    destination: &'static str,
    python_version: Option<&'static str>,
    id: Option<String>,
    mpi: Option<MpiOffer>,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MpiOffer {
    version: &'static str,
    bytes: u64,
    sha256: &'static str,
    source: &'static str,
    library: String,
    implementation: &'static str,
}
#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) enum CoreRecipe {
    #[default]
    Workspace,
    Mpi4py,
}

#[derive(Clone, Serialize)]
pub(crate) struct Progress {
    stage: &'static str,
}
#[derive(Serialize)]
pub(crate) struct ResultState {
    state: &'static str,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux {
    use super::*;
    use crate::inference_commands::{scoped_setup::CancelWhenDropped, Activity};
    use rusty_stack_desktop_engine::{linux_python_workspace as python, Host};
    use std::{
        path::PathBuf,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
    };
    use tauri::Manager;

    // The child supervisor may report that an owned process could not be reaped.
    // Never drop the shared mutation permit in that case (including an unwind).
    fn guarded<T>(
        activity: Activity,
        work: impl FnOnce() -> Result<T, python::Error>,
    ) -> Result<T, python::Error> {
        struct UntilSettled(Option<Activity>);
        impl Drop for UntilSettled {
            fn drop(&mut self) {
                if let Some(a) = self.0.take() {
                    a.protect_uncertain(None);
                }
            }
        }
        let mut guard = UntilSettled(Some(activity));
        let result = work();
        if !matches!(result, Err(python::Error::CleanupUncertain)) {
            drop(guard.0.take());
        }
        result
    }
    fn admission_error(inference: &InferenceCommands) -> &'static str {
        if inference.hub.cleanup_state().0 {
            "workspaceRestartRequired"
        } else {
            "workspaceBusy"
        }
    }
    fn workspace_error(e: python::Error) -> &'static str {
        match e {
            python::Error::CleanupUncertain => "workspaceRestartRequired",
            python::Error::StageRetained => "workspaceStageRetained",
            python::Error::Stale | python::Error::NotReviewable => "workspaceStale",
            python::Error::PackageUnavailable => "workspacePackageUnavailable",
            python::Error::PackageIntegrity => "workspacePackageIntegrity",
            python::Error::MpiUnverified => "workspaceMpiUnverified",
            _ => "workspaceUnverified",
        }
    }
    fn home(app: &AppHandle, workbench: &Workbench) -> Result<PathBuf, String> {
        if workbench.host != Host::Linux {
            return Err("workspaceUnsupported".into());
        }
        app.path()
            .home_dir()
            .map_err(|_| "workspaceUnavailable".to_owned())
    }
    fn describe(state: python::ReviewState) -> &'static str {
        match state {
            python::ReviewState::CanPrepare => "canPrepare",
            python::ReviewState::PreviouslyPrepared => "previouslyPrepared",
            python::ReviewState::ExistingUnmanaged => "existingUnmanaged",
            python::ReviewState::Interrupted => "interrupted",
            python::ReviewState::PythonUnavailable => "pythonUnavailable",
            python::ReviewState::MpiUnavailable => "mpiUnavailable",
            python::ReviewState::DestinationUnavailable => "destinationUnavailable",
            python::ReviewState::Unverified => "unverified",
        }
    }
    pub(super) async fn review(
        recipe: CoreRecipe,
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<Offer, String> {
        let home = home(&app, &workbench)?;
        let ticket = inference.hub.ticket().map_err(|_| "workspaceUnavailable")?;
        let activity = inference
            .hub
            .activity_for(&ticket, &workbench.operation)
            .map_err(|_| admission_error(&inference))?;
        let controller = &inference.core_workspace;
        let id = controller
            .begin(&ticket)
            .map_err(|_| admission_error(&inference))?;
        let worker = ticket.clone();
        let signal = Arc::new(AtomicBool::new(false));
        let _cancel = CancelWhenDropped(signal.clone());
        let screened = tauri::async_runtime::spawn_blocking(move || {
            guarded(activity, || {
                python::review_for_recipe(
                    &home,
                    match recipe {
                        CoreRecipe::Workspace => python::Recipe::Workspace,
                        CoreRecipe::Mpi4py => python::Recipe::Mpi4py,
                    },
                    &|| *worker.closed.borrow() || signal.load(Ordering::Acquire),
                )
            })
        })
        .await
        .map_err(|_| "workspaceRestartRequired")?
        .map_err(workspace_error)?;
        let facts = screened.facts();
        let state = describe(facts.state);
        let eligible = state == "canPrepare";
        let offer = Offer {
            state,
            destination: facts.destination,
            python_version: facts.python_version,
            id: eligible.then(|| id.clone()),
            mpi: if eligible {
                screened.mpi_review().map(|m| MpiOffer {
                    version: m.version,
                    bytes: m.bytes,
                    sha256: m.sha256,
                    source: m.source,
                    library: m.library,
                    implementation: m.implementation,
                })
            } else {
                None
            },
        };
        controller
            .complete(&ticket, &id, eligible.then_some(screened))
            .map_err(|_| "workspaceStale")?;
        Ok(offer)
    }
    pub(super) async fn apply(
        id: String,
        progress: Channel<Progress>,
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<ResultState, String> {
        let home = home(&app, &workbench)?;
        let mut ticket = inference.hub.ticket().map_err(|_| "workspaceUnavailable")?;
        let activity = inference
            .hub
            .activity_for(&ticket, &workbench.operation)
            .map_err(|_| admission_error(&inference))?;
        let Some((lease, reviewed)) = inference
            .core_workspace
            .take(&ticket, &id)
            .map_err(|_| "workspaceStale")?
        else {
            return Ok(ResultState { state: "stopped" });
        };
        let signal = lease.cancel.clone();
        let cancel = CancelWhenDropped(signal.clone());
        let worker = ticket.clone();
        let mut task = tauri::async_runtime::spawn_blocking(move || {
            let _lease = lease;
            guarded(activity, || {
                python::prepare_reviewed(
                    &home,
                    reviewed,
                    &|| *worker.closed.borrow() || signal.load(Ordering::Acquire),
                    &|stage| {
                        let stage = match stage {
                            python::Progress::CreatingEnvironment => "creatingEnvironment",
                            python::Progress::SeedingPip => "seedingPip",
                            python::Progress::DownloadingComponent => "downloadingComponent",
                            python::Progress::InstallingComponent => "installingComponent",
                            python::Progress::VerifyingComponent => "verifyingComponent",
                            python::Progress::Verifying => "verifying",
                            python::Progress::Publishing => "publishing",
                        };
                        let _ = progress.send(Progress { stage });
                    },
                )
            })
        });
        let result = tokio::select! {
            res=&mut task=>res,
            _=ticket.closed()=>{cancel.0.store(true,Ordering::Release);task.await}
        }
        .map_err(|_| "workspaceRestartRequired")?
        .map_err(workspace_error)?;
        Ok(ResultState {
            state: match result {
                python::Outcome::Prepared => "prepared",
                python::Outcome::PreparedWithDiagnostics => "preparedWithDiagnostics",
                python::Outcome::Stopped => "stopped",
                python::Outcome::PublishedUnverified => "needsRescan",
            },
        })
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::inference_commands::Hub;
        use tokio::sync::Semaphore;
        #[test]
        fn only_settled_workspace_work_reopens_workstation_gate() {
            for (outcome, latch) in [
                (Ok(()), false),
                (Err(python::Error::Stopped), false),
                (Err(python::Error::Stale), false),
                (Err(python::Error::StageRetained), false),
                (Err(python::Error::CleanupUncertain), true),
            ] {
                let hub = Arc::new(Hub::default());
                let gate = Arc::new(Semaphore::new(1));
                let (_view, active) = hub.activity(&gate).unwrap();
                assert_eq!(guarded(active, || outcome), outcome);
                assert_eq!(hub.cleanup_state().0, latch);
                assert_eq!(gate.available_permits(), usize::from(!latch));
                assert_eq!(hub.activity(&gate).is_ok(), !latch);
            }
        }
    }
}
/// No renderer arguments. This does not acquire any host/WSL authority or
/// run an installer, executable, Python module, network or GPU operation.
#[tauri::command]
pub(crate) async fn core_component_inventory(
    app: AppHandle,
    workbench: State<'_, Workbench>,
) -> Result<serde_json::Value, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use tauri::Manager;
        if workbench.host != rusty_stack_desktop_engine::Host::Linux {
            return Err("coreInventoryUnsupported".into());
        }
        let home = app
            .path()
            .home_dir()
            .map_err(|_| "coreInventoryUnavailable")?;
        let permit = workbench
            .operation
            .clone()
            .try_acquire_owned()
            .map_err(|_| "coreInventoryBusy")?;
        tauri::async_runtime::spawn_blocking(move || {
            let _permit = permit;
            let inventory =
                rusty_stack_desktop_engine::linux_python_workspace::scan_core_components(&home);
            serde_json::to_value(inventory).map_err(|_| "coreInventoryUnavailable".into())
        })
        .await
        .map_err(|_| "coreInventoryUnavailable")?
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (app, workbench);
        Err("coreInventoryUnsupported".into())
    }
}

#[tauri::command]
pub(crate) async fn core_python_workspace_review(
    recipe: Option<CoreRecipe>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Offer, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::review(recipe.unwrap_or_default(), app, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (recipe, app, workbench, inference);
        Err("workspaceUnsupported".into())
    }
}
#[tauri::command]
pub(crate) async fn core_python_workspace_prepare(
    id: String,
    progress: Channel<Progress>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<ResultState, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::apply(id, progress, app, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, progress, app, workbench, inference);
        Err("workspaceUnsupported".into())
    }
}
#[tauri::command]
pub(crate) fn core_python_workspace_cancel(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let ticket = inference.hub.ticket()?;
        Ok(inference.core_workspace.cancel(&ticket, &id))
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, inference);
        Ok(false)
    }
}
#[tauri::command]
pub(crate) fn core_python_workspace_discard(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let ticket = inference.hub.ticket()?;
        Ok(inference.core_workspace.discard(&ticket, &id))
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, inference);
        Ok(false)
    }
}
