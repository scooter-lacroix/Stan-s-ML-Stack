//! Typed local-webview boundary for the app-owned model evaluation lane.
use super::{owned_work, tuning_state, InferenceCommands, ReviewKind};
use crate::{models::Models, Workbench};
use rusty_stack_desktop_engine::{inference_eval as eval, inference_service};
use tauri::{ipc::Channel, AppHandle, Manager, State};

async fn history<'a>(
    app: &AppHandle,
    inference: &'a InferenceCommands,
) -> Result<&'a eval::History, String> {
    inference
        .evaluation_history
        .get_or_try_init(|| async {
            app.path()
                .app_local_data_dir()
                .map(eval::History::new)
                .map_err(|_| {
                    "The app’s own evaluation history directory could not be located.".into()
                })
        })
        .await
}

#[derive(serde::Serialize)]
pub(crate) struct Listing {
    suite: eval::Suite,
    page: eval::HistoryPage,
}

#[tauri::command]
pub(crate) async fn inference_eval_history(
    request: eval::HistoryRequest,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Listing, String> {
    owned_work::require_native(workbench.host, inference_service::Backend::RustyLlama)?;
    let view = inference.hub.ticket()?;
    let history = history(&app, &inference).await?;
    let reader = view.clone();
    let page = view
        .until_closed(history.page_while(request, move || {
            reader.closed.has_changed().is_ok() && !*reader.closed.borrow()
        }))
        .await?;
    Ok(Listing {
        suite: eval::suite(),
        page,
    })
}

#[tauri::command]
pub(crate) async fn inference_eval_preview(
    request: eval::ReviewRequest,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    models: State<'_, Models>,
    inference: State<'_, InferenceCommands>,
) -> Result<eval::Review, String> {
    owned_work::require_native(workbench.host, inference_service::Backend::RustyLlama)?;
    let ticket = inference.hub.ticket()?;
    let binding = tuning_state(&app, &workbench, &models, &inference).await?;
    let review = ticket
        .clone()
        .until_closed(binding.eval.preview(&binding.authority, request))
        .await?;
    inference
        .hub
        .remember_review(&ticket, ReviewKind::Evaluation, &review.id)?;
    Ok(review)
}

#[tauri::command]
pub(crate) async fn inference_eval_run(
    review_id: String,
    confirmed: bool,
    memory_acknowledged: bool,
    events: Channel<eval::Progress>,
    app: AppHandle,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<eval::ResultReceipt, String> {
    owned_work::require_native(workbench.host, inference_service::Backend::RustyLlama)?;
    if !confirmed {
        return Err("Review and confirm the exact evaluation first.".into());
    }
    let binding = inference
        .binding
        .get()
        .ok_or("Review the verified local evaluation first.")?
        .clone();
    binding
        .eval
        .check_consent(&review_id, memory_acknowledged)?;
    let services = inference
        .services
        .get()
        .ok_or("The native inference manager is unavailable.")?
        .clone();
    let history = history(&app, &inference).await?.clone();
    let (ticket, activity) = inference.hub.reviewed_activity(
        &workbench.operation,
        ReviewKind::Evaluation,
        &review_id,
    )?;

    tauri::async_runtime::spawn(async move {
        ticket.ensure_open()?;
        let mut close = ticket.clone();
        let emit = |value| {
            if ticket.ensure_open().is_err() || events.send(value).is_err() {
                binding.eval.cancel(&review_id);
            }
        };
        let run = binding.eval.run(
            &binding.authority,
            &review_id,
            memory_acknowledged,
            &history,
            &emit,
        );
        tokio::pin!(run);
        let result = tokio::select! {
            biased;
            result=&mut run=>result,
            _=close.closed()=>{
                binding.eval.cancel(&review_id);
                (&mut run).await
            }
        };
        if !owned_work::cleanup_confirmed(&services).await {
            activity.protect_uncertain(None);
        }
        result
    })
    .await
    .map_err(|_| "Could not complete the owned evaluation operation.".to_owned())?
}

#[tauri::command]
pub(crate) fn inference_eval_cancel(
    review_id: String,
    inference: State<'_, InferenceCommands>,
) -> bool {
    inference
        .binding
        .get()
        .is_some_and(|binding| binding.eval.cancel(&review_id))
}
