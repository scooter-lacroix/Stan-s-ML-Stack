#![cfg(target_os = "linux")]

#[path = "../vendor/wry/src/webkitgtk/appimage_scope.rs"]
mod appimage_scope;

const _: fn() -> Option<std::path::PathBuf> = appimage_scope::current;
