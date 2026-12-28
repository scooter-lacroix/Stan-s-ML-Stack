//! Native-confirmed dataset preparation only. No trainer, runtime, copying,
//! model invocation, arbitrary renderer path, or persistent dataset record.
use super::{
    training_data_types::{Error, Progress, Receipt},
    Channel, InferenceCommands, Workbench,
};
use tauri::{AppHandle, State};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux {
    use super::*;
    use crate::inference_commands::{
        scoped_setup::CancelWhenDropped, service, training_data_controller::Lease,
    };
    use gtk::{glib, prelude::*};
    use rusty_stack_desktop_engine::{training_dataset::Selection, Host};
    use std::{cell::RefCell, ffi::OsStr, path::PathBuf, rc::Rc, time::Duration};
    use tauri::Manager;
    use tokio::sync::oneshot;

    fn supported(workbench: &Workbench) -> Result<(), Error> {
        if workbench.host == Host::Linux {
            Ok(())
        } else {
            Err(Error::Unsupported)
        }
    }
    fn fresh_id() -> Result<String, Error> {
        service::InferenceServices::new_review_id().map_err(|_| Error::Unavailable)
    }
    fn progress(
        events: &Channel<Progress>,
        lease: &Lease,
        stage: &'static str,
    ) -> Result<(), Error> {
        if lease.canceled() {
            return Err(Error::Canceled);
        }
        events
            .send(Progress {
                id: lease.id().to_owned(),
                stage,
            })
            .map_err(|_| Error::Canceled)
    }

    // This asynchronous stock GTK chooser is parented to the bundled local
    // main window. Only NativeDialog's affirmative response supplies a path.
    // Neither this chooser nor its path is a renderer-controlled input.
    type Chosen = Result<(Lease, PathBuf), Error>;
    async fn choose(app: &AppHandle, lease: Lease) -> Chosen {
        let window = app.get_webview_window("main").ok_or(Error::Unavailable)?;
        let parent_window = window.clone();
        let (tx, rx) = oneshot::channel::<Chosen>();
        window.run_on_main_thread(move || {
            if tx.is_closed() || lease.canceled() {
                let _ = tx.send(Err(Error::Canceled));
                return;
            }
            if !gtk::is_initialized_main_thread() {
                let _ = tx.send(Err(Error::Unavailable));
                return;
            }
            let Ok(parent) = parent_window.gtk_window() else {
                let _ = tx.send(Err(Error::Unavailable));
                return;
            };
            let dialog = gtk::FileChooserNative::new(
                Some("Choose a local training dataset"), Some(&parent),
                gtk::FileChooserAction::Open, Some("Validate selected file"), Some("Cancel"),
            );
            dialog.set_modal(true);
            dialog.set_local_only(true);
            dialog.set_select_multiple(false);
            dialog.set_create_folders(false);
            dialog.set_preview_widget_active(false);
            let filter = gtk::FileFilter::new();
            filter.set_name(Some("UTF-8 JSON Lines (*.jsonl)"));
            filter.add_pattern("*.jsonl");
            filter.add_pattern("*.JSONL");
            dialog.add_filter(filter);
            // The dialog remains owner of the lease until closed. A caller
            // dropping its response cannot allow a second dialog to open.
            let pending = Rc::new(RefCell::new(Some((tx, lease))));
            let response_pending = pending.clone();
            dialog.connect_response(move |dialog, response| {
                let item = response_pending.borrow_mut().take();
                let Some((tx, lease)) = item else { return; };
                let result = if tx.is_closed() || lease.canceled() || response != gtk::ResponseType::Accept {
                    Err(Error::Canceled)
                } else if let Some(path) = dialog.filename().filter(|path| {
                    matches!(path.extension(), Some(ext) if ext == OsStr::new("jsonl") || ext == OsStr::new("JSONL"))
                }) {
                    Ok((lease, path))
                } else {
                    Err(Error::Unavailable)
                };
                dialog.destroy();
                let _ = tx.send(result);
            });
            // Only while this picker exists; no background polling on idle
            // app or during the byte scan. View reload/cancel/abandon closes it.
            let cancel_dialog = dialog.clone();
            glib::timeout_add_local(Duration::from_millis(80), move || {
                let close = match pending.borrow().as_ref() {
                    None => return glib::ControlFlow::Break,
                    Some((tx, lease)) => tx.is_closed() || lease.canceled(),
                };
                if close {
                    let item = pending.borrow_mut().take();
                    if let Some((tx, lease)) = item {
                        cancel_dialog.destroy();
                        let _ = tx.send(Err(Error::Canceled));
                        drop(lease);
                    }
                    glib::ControlFlow::Break
                } else {
                    glib::ControlFlow::Continue
                }
            });
            dialog.show();
        }).map_err(|_| Error::Unavailable)?;
        rx.await.map_err(|_| Error::Unavailable)?
    }

    pub(super) async fn select(
        events: Channel<Progress>,
        app: AppHandle,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<Receipt, Error> {
        supported(&workbench)?;
        let ticket = inference.hub.ticket().map_err(|_| Error::Stale)?;
        let lease = inference.training_data.begin(ticket.closed, fresh_id()?)?;
        // If the invoke is abandoned during the native chooser or the
        // blocking scan, request cancellation; the lease stays with the work.
        let _cancel = CancelWhenDropped(lease.stop_signal());
        progress(&events, &lease, "choosing")?;
        let (lease, path) = choose(&app, lease).await?;
        progress(&events, &lease, "checking")?;
        tauri::async_runtime::spawn_blocking(move || {
            if lease.canceled() {
                return Err(Error::Canceled);
            }
            // Pin the affirmative native path off the main thread, before
            // reading content. No intermediary renderer or general file API.
            let selected = Selection::from_native_selection(&path)?;
            let data = selected.validate(|| lease.canceled())?;
            lease.finish(data, false)
        })
        .await
        .map_err(|_| Error::Unavailable)?
    }

    pub(super) async fn recheck(
        id: String,
        events: Channel<Progress>,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> Result<Receipt, Error> {
        supported(&workbench)?;
        let ticket = inference.hub.ticket().map_err(|_| Error::Stale)?;
        // The renderer's token refers only to the current held review.
        // A new operation ID prevents a late Stop from canceling this recheck.
        let (lease, data) =
            inference
                .training_data
                .begin_recheck(ticket.closed, &id, fresh_id()?)?;
        let _cancel = CancelWhenDropped(lease.stop_signal());
        progress(&events, &lease, "rechecking")?;
        tauri::async_runtime::spawn_blocking(move || {
            data.revalidate(|| lease.canceled())?;
            lease.finish(data, true)
        })
        .await
        .map_err(|_| Error::Unavailable)?
    }

    pub(super) fn cancel(
        id: String,
        workbench: State<'_, Workbench>,
        inference: State<'_, InferenceCommands>,
    ) -> bool {
        if supported(&workbench).is_err() {
            return false;
        }
        inference
            .hub
            .ticket()
            .is_ok_and(|ticket| inference.training_data.cancel(&ticket.closed, &id))
    }
}

/// Caller can ask for a native dialog, never choose its returned path.
#[tauri::command]
pub(crate) async fn training_data_select(
    events: Channel<Progress>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Receipt, Error> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::select(events, app, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (events, app, workbench, inference);
        Err(Error::Unsupported)
    }
}
#[tauri::command]
pub(crate) async fn training_data_recheck(
    id: String,
    events: Channel<Progress>,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Receipt, Error> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::recheck(id, events, workbench, inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, events, workbench, inference);
        Err(Error::Unsupported)
    }
}
#[tauri::command]
pub(crate) fn training_data_cancel(
    id: String,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::cancel(id, workbench, inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (id, workbench, inference);
        false
    }
}
