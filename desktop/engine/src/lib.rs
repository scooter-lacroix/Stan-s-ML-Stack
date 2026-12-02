//! GUI-independent command and data policy. No generic command, executable, path,
//! or shell string can be supplied by the renderer.
mod catalog;
mod host;
#[cfg(unix)]
mod host_env;
mod process;
mod terminal;
#[cfg(any(windows, test))]
mod wsl;
pub use catalog::{catalog, checked_selection, Component};
pub use host::{check, open_terminal, probe, Action, Capabilities, Check, Host, Probe, Runtime};
pub use process::{Report, RunError};
pub use terminal::{Terminal, TerminalReceipt};

#[cfg(any(windows, test))]
pub mod window_bounds;

pub mod windows_native;
#[cfg(windows)]
mod windows_python;
