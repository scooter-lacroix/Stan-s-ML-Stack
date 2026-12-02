//! GUI-independent command and data policy. No generic command, executable, path,
//! or shell string can be supplied by the renderer.
mod catalog;
mod host;
mod process;
pub use catalog::{catalog, checked_selection, Component};
pub use host::{check, open_terminal, probe, Action, Capabilities, Check, Host, Probe, Runtime};
pub use process::Report;
