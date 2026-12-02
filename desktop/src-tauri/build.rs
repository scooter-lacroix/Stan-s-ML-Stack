const COMMANDS: &[&str] = &[
    "startup",
    "probe_runtime",
    "run_check",
    "cancel_check",
    "open_terminal",
    "ui_ready",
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
