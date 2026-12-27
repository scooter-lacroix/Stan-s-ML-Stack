//! Only the bundled local workbench can use these typed operations. The
//! renderer cannot choose a filesystem path, arbitrary URL or credential.
use crate::inference_commands::{FileCheckStarted, InferenceCommands};
use rusty_stack_desktop_engine::model_store as store;
use std::path::PathBuf;
use tauri::{ipc::Channel, AppHandle, Manager, State};
use tokio::sync::OnceCell;

#[derive(Default)]
pub(crate) struct Models(OnceCell<store::ModelStore>);
type Result<T> = std::result::Result<T, store::ModelError>;
impl Models {
    pub(crate) async fn store(&self, app: &AppHandle) -> Result<&store::ModelStore> {
        self.0
            .get_or_try_init(|| async {
                let directory = shell_data_directory(app)?;
                store::ModelStore::new(&directory)
            })
            .await
    }
}
fn shell_data_directory(app: &AppHandle) -> Result<PathBuf> {
    app.path()
        .app_local_data_dir()
        .map_err(|_| store::ModelError {
            code: "storage",
            message: "The app’s local model directory could not be located.",
        })
}

#[cfg(windows)]
pub(crate) fn prepare_windows_shell_directory(app: &AppHandle) -> Result<()> {
    store::ModelStore::prepare_windows_shell_directory(&shell_data_directory(app)?)
}

#[tauri::command]
pub(crate) async fn model_search(
    request: store::SearchRequest,
    app: AppHandle,
    models: State<'_, Models>,
) -> Result<store::SearchResults> {
    models.store(&app).await?.search(request).await
}
#[tauri::command]
pub(crate) async fn model_inspect(
    request: store::InspectRequest,
    app: AppHandle,
    models: State<'_, Models>,
) -> Result<store::ModelDetails> {
    models.store(&app).await?.inspect(request).await
}
#[tauri::command]
pub(crate) async fn model_recommend(
    request: store::RecommendRequest,
    app: AppHandle,
    models: State<'_, Models>,
) -> Result<store::Recommendation> {
    // No inferred GPU memory or backend from unrelated component scans.
    models
        .store(&app)
        .await?
        .recommend(request, store::RuntimeFacts::default())
        .await
}
#[tauri::command]
pub(crate) async fn model_compare_variants(
    request: store::CompareRequest,
    app: AppHandle,
    models: State<'_, Models>,
) -> Result<store::VariantComparison> {
    models.store(&app).await?.compare_variants(request).await
}
#[tauri::command]
pub(crate) async fn model_review_download(
    request: store::DownloadReviewRequest,
    app: AppHandle,
    models: State<'_, Models>,
) -> Result<store::DownloadPlan> {
    models.store(&app).await?.review_download(request).await
}
#[tauri::command]
pub(crate) async fn model_download(
    request: store::DownloadRequest,
    progress: Channel<store::DownloadProgress>,
    app: AppHandle,
    models: State<'_, Models>,
) -> Result<store::OwnedModel> {
    models
        .store(&app)
        .await?
        .download(request, move |value| progress.send(value).is_ok())
        .await
}
#[tauri::command]
pub(crate) fn model_cancel_download(
    review_id: store::ReviewId,
    models: State<'_, Models>,
) -> Result<bool> {
    match models.0.get() {
        Some(store) => store.cancel_download(&review_id),
        None => Ok(false),
    }
}
#[tauri::command]
pub(crate) async fn model_list_owned(
    request: Option<store::OwnedModelsRequest>,
    app: AppHandle,
    models: State<'_, Models>,
) -> Result<store::OwnedModelsPage> {
    models
        .store(&app)
        .await?
        .list_owned(request.unwrap_or_default())
        .await
}
#[tauri::command]
pub(crate) async fn model_verify(
    handle: store::ModelHandle,
    events: Channel<FileCheckStarted>,
    app: AppHandle,
    models: State<'_, Models>,
    inference: State<'_, InferenceCommands>,
) -> Result<store::ModelVerification> {
    let ticket = inference.model_check_ticket()?;
    let store = models.store(&app).await?;
    inference
        .verify_model_files(store, ticket, handle, events)
        .await
}

#[tauri::command]
pub(crate) fn model_cancel_verify(id: String, inference: State<'_, InferenceCommands>) -> bool {
    inference.cancel_model_file_check(&id)
}
