//! GUI-independent command and data policy. No generic command, executable, path,
//! or shell string can be supplied by the renderer.
mod catalog;
mod host;
#[cfg(unix)]
mod host_env;
pub mod inference_chat;
pub mod inference_eval;
pub mod inference_http;
pub mod inference_service;
pub mod inference_tuning;
mod install_options;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod linux_python_workspace;
pub mod local_serve;
pub mod model_store;
mod process;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod rocm_acquisition_client;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod rocm_dependency_plan;
mod terminal;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod training_dataset;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod training_identity;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod training_runner;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use training_identity::setup as training_setup;
mod workstation_plan;
#[cfg(any(windows, test))]
mod wsl;
pub use catalog::{catalog, checked_selection, Component};
#[cfg(windows)]
pub use host::review_windows_wsl;
pub use host::wsl_approval::WslApproval;
pub use host::{
    check, check_host, open_host_terminal, preview_host_action, probe, BenchmarkNotebook,
    Capabilities, Check, Host, HostBenchmarkObservation, HostCheckError, HostCheckReport,
    NotebookPage, NotebookRecord, NotebookRequest, NotebookStorage, Probe, Runtime,
};
pub use install_options::InstallOptions;
pub use process::{Report, RunError};
pub use terminal::{Terminal, TerminalReceipt};
pub use workstation_plan::{
    Benchmark, Disposition, HostActionPlan, HostActionRequest, HostActionTarget, HostCheckRequest,
    InstallTarget, VerifyMode,
};

#[cfg(any(windows, test))]
pub mod window_bounds;

#[cfg(windows)]
mod windows_acl;
pub mod windows_native;
#[cfg(windows)]
mod windows_python;
