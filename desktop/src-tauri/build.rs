const COMMANDS: &[&str] = &[
    "startup",
    "probe_runtime",
    "run_check",
    "run_host_check",
    "cancel_check",
    "preview_host_action",
    "open_host_terminal",
    "ui_ready",
    "model_search",
    "model_inspect",
    "model_recommend",
    "model_review_download",
    "model_download",
    "model_cancel_download",
    "model_list_owned",
    "model_verify",
    "windows_native_discover",
    "windows_native_apply",
    "windows_native_cancel",
    "windows_native_image",
];
fn main() {
    tauri_build::try_build(
        tauri_build::Attributes::new()
            .app_manifest(tauri_build::AppManifest::new().commands(COMMANDS)),
    )
    .expect("validate desktop configuration and command permissions");
}
