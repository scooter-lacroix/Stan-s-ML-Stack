//! A typed install of one owner-published runtime. The renderer cannot choose a
//! repository, URL, path, process, or executable. Preparing an offer only reads.
use super::{Channel, InferenceCommands, Workbench};
use serde::Serialize;
use tauri::{AppHandle, State};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Offer {
    state: &'static str,
    destination: String,
    archive_bytes: u64,
    installed_bytes: u64,
    required_bytes: u64,
    available_bytes: u64,
    source_revision: &'static str,
    id: Option<String>,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Transfer {
    phase: &'static str,
    bytes: u64,
    total: u64,
}

#[derive(Serialize)]
pub(crate) struct Installed {
    outcome: &'static str,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux {
    use super::*;
    #[cfg(test)]
    use crate::inference_commands::ViewTicket;
    use crate::inference_commands::{owned_work, service};
    use service::owner_install as pinned;
    use std::{
        io::{self, ErrorKind},
        path::PathBuf,
        sync::atomic::Ordering,
    };
    use tauri::Manager;
    #[cfg(test)]
    use {std::sync::Arc, tokio::sync::watch};

    pub(in crate::inference_commands) type Controller =
        crate::inference_commands::scoped_setup::Controller<pinned::ReviewedTarget>;
    use crate::inference_commands::scoped_setup::CancelWhenDropped;
    fn home(app: &AppHandle) -> Result<PathBuf, String> {
        app.path()
            .home_dir()
            .map_err(|_| "Desktop could not identify this Linux home.".to_owned())
    }
    fn readable(e: io::Error) -> String {
        match e.kind(){
            ErrorKind::Interrupted=>"The operation was stopped or interrupted. Check this computer before trying again.",
            ErrorKind::AlreadyExists=>"Files already occupy this component folder. No files were replaced. Refresh inventory and verify them.",
            ErrorKind::PermissionDenied=>"Desktop could not read or write its local component folder. Check access and whether the volume permits executable files.",
            ErrorKind::StorageFull=>"There is not enough free space for this install. Free space and check this computer again.",
            ErrorKind::InvalidInput=>"The reviewed component location changed. Check this computer again.",
            ErrorKind::InvalidData=>"The download or component layout did not match the pinned owner release. No replacement was authorized.",
            ErrorKind::TimedOut=>"The release download timed out. Check your connection and review another attempt.",
            _=>"Rusty Llama setup did not confirm an installation. Check this computer before retrying.",
        }.to_owned()
    }
    pub(super) async fn review(
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<Offer, String> {
        owned_work::require_native(workbench.host, service::Backend::RustyLlama)?;
        let ticket = inference.hub.ticket()?;
        let home = home(&app)?;
        let controller = &inference.runtime_installer;
        let id = controller.begin(&ticket)?;
        let target = tauri::async_runtime::spawn_blocking(move || pinned::review_target(&home))
            .await
            .map_err(|_| "Could not complete the read-only installation check.")?
            .map_err(readable)?;
        let facts = target.facts();
        let state = if facts.existing {
            "existing"
        } else if facts.read_only {
            "readOnly"
        } else if facts.no_exec {
            "noExec"
        } else if facts.available_bytes < facts.estimated_disk_bytes {
            "lowSpace"
        } else {
            "ready"
        };
        let offer = Offer {
            state,
            destination: facts.destination.display().to_string(),
            archive_bytes: facts.archive_bytes,
            installed_bytes: facts.installed_bytes,
            required_bytes: facts.estimated_disk_bytes,
            available_bytes: facts.available_bytes,
            source_revision: service::RUSTY_LLAMA_SOURCE_REVISION,
            id: (state == "ready").then(|| id.clone()),
        };
        controller.complete(&ticket, &id, (state == "ready").then_some(target))?;
        Ok(offer)
    }
    pub(super) async fn apply(
        id: String,
        progress: Channel<Transfer>,
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<Installed, String> {
        owned_work::require_native(workbench.host, service::Backend::RustyLlama)?;
        let mut ticket = inference.hub.ticket()?;
        let home = home(&app)?;
        let activity = inference.hub.activity_for(&ticket, &workbench.operation)?;
        if inference
            .services(&app, workbench.host)
            .await?
            .has_active_worker()
        {
            return Err("Stop the currently owned service before installing Rusty Llama.".into());
        }
        let Some((lease, reviewed)) = inference.runtime_installer.take(&ticket, &id)? else {
            return Ok(Installed { outcome: "stopped" });
        };
        let signal = lease.cancel.clone();
        let cancel = CancelWhenDropped(signal.clone());
        let worker = ticket.clone();
        // Activity and lease live inside the blocking worker. If the request is
        // abandoned, a new review cannot overlap filesystem/transport cleanup.
        let mut join = tauri::async_runtime::spawn_blocking(move || {
            let _activity = activity;
            let _lease = lease;
            let open = signal.clone();
            let mut prior = None;
            pinned::install_reviewed(
                &home,
                reviewed,
                || pinned::open_pinned_archive(open),
                || *worker.closed.borrow() || signal.load(Ordering::Acquire),
                |p| {
                    let (phase, bytes, total) = match p {
                        pinned::Progress::Downloaded { bytes, total } => {
                            ("downloading", bytes, total)
                        }
                        pinned::Progress::Staged { bytes, total } => ("staging", bytes, total),
                    };
                    // Bound IPC work by completed percentage changes, keeping
                    // the actual byte totals and both phase completions.
                    let key = (phase, bytes.saturating_mul(100) / total.max(1));
                    if prior != Some(key) {
                        prior = Some(key);
                        let _ = progress.send(Transfer {
                            phase,
                            bytes,
                            total,
                        });
                    }
                },
            )
        });
        let result = tokio::select! {
            res=&mut join=>res,
            _=ticket.closed()=>{cancel.0.store(true,Ordering::Release);join.await}
        }
        .map_err(|_| {
            "The installation result is unknown. Check this computer; do not retry blindly."
        })?;
        Ok(Installed {
            outcome: match result {
                Ok(pinned::Published::Complete) => "installed",
                Ok(pinned::Published::VisibleNeedsRescan) => "rescan",
                Err(err)
                    if err.kind() == ErrorKind::Interrupted && cancel.0.load(Ordering::Acquire) =>
                {
                    "stopped"
                }
                Err(err) => return Err(readable(err)),
            },
        })
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        struct TestHome(PathBuf);
        impl TestHome {
            fn new() -> Self {
                use std::os::unix::fs::DirBuilderExt;
                let path = std::env::temp_dir().join(format!(
                    "rusty-reviewed-target-{}",
                    service::InferenceServices::new_review_id().unwrap()
                ));
                std::fs::DirBuilder::new()
                    .mode(0o700)
                    .create(&path)
                    .unwrap();
                Self(path)
            }
            fn target(&self) -> Option<pinned::ReviewedTarget> {
                Some(pinned::review_target(&self.0).unwrap())
            }
        }
        impl Drop for TestHome {
            fn drop(&mut self) {
                std::fs::remove_dir(&self.0).unwrap();
            }
        }
        fn view() -> (watch::Sender<bool>, ViewTicket) {
            let (send, closed) = watch::channel(false);
            (send, ViewTicket { closed })
        }
        #[test]
        fn exact_current_view_and_completed_review_required_once() {
            let home = TestHome::new();
            let c = Arc::new(Controller::default());
            let (_first, v) = view();
            let (_other, w) = view();
            let old = c.begin(&v).unwrap();
            let now = c.begin(&v).unwrap();
            assert!(c.complete(&v, &old, home.target()).is_err());
            assert!(c.take(&v, &now).is_err());
            c.complete(&v, &now, home.target()).unwrap();
            assert!(c.take(&w, &now).is_err());
            let (lease, _target) = c.take(&v, &now).unwrap().unwrap();
            assert!(!c.discard(&v, &now));
            assert!(!lease.cancel.load(Ordering::Acquire));
            assert!(c.begin(&v).is_err());
            assert!(!c.cancel(&w, &now));
            assert!(!c.cancel(&v, &old));
            assert!(c.cancel(&v, &now));
            assert!(lease.cancel.load(Ordering::Acquire));
            drop(lease);
            assert!(c.take(&v, &now).is_err());
        }
        #[test]
        fn stop_overtaking_apply_never_opens_source_and_replies_once() {
            let home = TestHome::new();
            let c = Arc::new(Controller::default());
            let (_a, v) = view();
            let (_b, w) = view();
            let id = c.begin(&v).unwrap();
            c.complete(&v, &id, home.target()).unwrap();
            assert!(c.cancel(&v, &id));
            assert!(c.complete(&v, &id, home.target()).is_err());
            assert!(c.take(&w, &id).is_err());
            assert!(c.take(&v, &id).unwrap().is_none());
            assert!(c.take(&v, &id).is_err());
        }
        #[test]
        fn refusal_and_dismissal_cannot_be_promoted_to_install() {
            let home = TestHome::new();
            let c = Arc::new(Controller::default());
            let (sender, v) = view();
            let x = c.begin(&v).unwrap();
            c.complete(&v, &x, None).unwrap();
            assert!(c.take(&v, &x).is_err());
            let y = c.begin(&v).unwrap();
            assert!(c.discard(&v, &y));
            assert!(c.complete(&v, &y, home.target()).is_err());
            let z = c.begin(&v).unwrap();
            c.complete(&v, &z, home.target()).unwrap();
            sender.send_replace(true);
            assert!(c.take(&v, &z).is_err());
        }
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) use linux::Controller;

#[tauri::command]
pub(crate) async fn inference_owner_install_review(
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Offer, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::review(app, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (app, workbench, inference);
        Err("This package does not manage that archive.".into())
    }
}
#[tauri::command]
pub(crate) async fn inference_owner_install(
    id: String,
    progress: Channel<Transfer>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Installed, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::apply(id, progress, app, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, progress, app, workbench, inference);
        Err("This package does not manage that archive.".into())
    }
}
#[tauri::command]
pub(crate) fn inference_owner_install_discard(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let ticket = inference.hub.ticket()?;
        Ok(inference.runtime_installer.discard(&ticket, &id))
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, inference);
        Ok(false)
    }
}
#[tauri::command]
pub(crate) fn inference_owner_install_cancel(
    id: String,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let ticket = inference.hub.ticket()?;
        Ok(inference.runtime_installer.cancel(&ticket, &id))
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, inference);
        Ok(false)
    }
}
