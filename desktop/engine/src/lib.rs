//! GUI-independent policy. This crate is testable without a window server.
mod catalog;
pub use catalog::{catalog, checked_selection, Component};
