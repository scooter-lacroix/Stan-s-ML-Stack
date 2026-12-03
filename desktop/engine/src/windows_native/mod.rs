//! Original native Windows targets, independent of WSL. The renderer can request
//! only a named, compiled recipe; it cannot supply paths, programs, flags, URLs,
//! environment variables or a security policy.
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::watch;

#[cfg(any(windows, test))]
mod archive;
#[cfg(windows)]
pub mod graphics;
#[cfg(windows)]
mod hip;
#[cfg(any(windows, test))]
mod install_lifecycle;
#[cfg(windows)]
mod installer;
#[cfg(windows)]
pub(crate) mod os;
#[cfg(any(windows, test))]
mod paths;
#[cfg(any(windows, test))]
mod store;
#[cfg(windows)]
pub use hip::run_probe_mode;
#[cfg(windows)]
pub(crate) use install_lifecycle::{check_install_request, PreparationError};
#[cfg(windows)]
pub(crate) use installer::download;
#[cfg(windows)]
pub(crate) use os::run_owned;

/// An unavailable offer is still a registered recipe for checking or removing
/// its existing managed generation. Availability is independent of local state.
#[derive(Debug, Serialize)]
#[serde(tag = "state", rename_all = "camelCase")]
pub enum InstallAvailability {
    Available,
    Unavailable { reason: &'static str },
}
impl InstallAvailability {
    fn is_available(&self) -> bool {
        matches!(self, Self::Available)
    }

    #[cfg(any(windows, test))]
    fn admit(&self, operation: Operation) -> Result<(), &'static str> {
        match (self, operation) {
            (Self::Unavailable { reason }, Operation::Install) => Err(reason),
            _ => Ok(()),
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ComponentRecipe {
    pub id: &'static str,
    pub name: &'static str,
    pub version: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
    pub source: &'static str,
    pub download_bytes: u64,
    pub install_label: &'static str,
    #[serde(skip_serializing_if = "InstallAvailability::is_available")]
    pub install_availability: InstallAvailability,
    pub verification: &'static str,
    pub scope: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_kinds: Option<&'static [&'static str]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub credits: Option<&'static str>,
}
#[derive(Debug, Serialize)]
pub struct Descriptor {
    pub schema: u8,
    pub components: Vec<&'static ComponentRecipe>,
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub id: &'static str,
    pub status: &'static str,
    pub detail: String,
    pub location: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub managed_generation: Option<String>,
}
#[derive(Debug, Serialize)]
pub struct Discovery {
    pub components: Vec<Status>,
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Outcome {
    pub ok: bool,
    pub summary: String,
    pub detail: String,
    pub location: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancelled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub managed_generation: Option<String>,
}
#[derive(Debug, Clone, Serialize)]
pub struct InstallProgress {
    pub stage: &'static str,
    pub done: u64,
    pub total: Option<u64>,
}
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Operation {
    Install,
    Verify,
    Remove,
}
pub type Observer = dyn Fn(InstallProgress) + Send + Sync;
#[cfg(windows)]
pub(crate) struct Context<'a> {
    pub work: &'a std::path::Path,
    pub payload: &'a std::path::Path,
    pub cancel: watch::Receiver<bool>,
    pub progress: &'a Observer,
}
pub fn descriptor() -> Option<Descriptor> {
    #[cfg(windows)]
    {
        Some(Descriptor {
            schema: 1,
            components: installer::recipes().collect(),
        })
    }
    #[cfg(not(windows))]
    {
        None
    }
}

pub async fn discover() -> Result<Discovery, String> {
    #[cfg(windows)]
    {
        tokio::task::spawn_blocking(installer::discover)
            .await
            .map_err(|_| "Windows discovery did not finish.")?
    }
    #[cfg(not(windows))]
    {
        Err("Native Windows setup is available only in the Windows desktop installation.".into())
    }
}
pub async fn apply(
    id: String,
    operation: Operation,
    generation: Option<String>,
    backend: Option<String>,
    cancel: watch::Receiver<bool>,
    progress: Arc<Observer>,
) -> Result<Outcome, String> {
    #[cfg(windows)]
    {
        installer::apply(
            &id,
            operation,
            generation.as_deref(),
            backend.as_deref(),
            cancel,
            progress,
        )
        .await
    }
    #[cfg(not(windows))]
    {
        let _ = (id, operation, generation, backend, cancel, progress);
        Err("This operation requires a native Windows desktop installation.".into())
    }
}

#[cfg(test)]
mod availability_tests {
    use super::*;

    #[test]
    fn blocked_offer_refuses_only_install() {
        let offer = InstallAvailability::Unavailable {
            reason: "Pinned release unavailable.",
        };
        assert_eq!(
            offer.admit(Operation::Install),
            Err("Pinned release unavailable.")
        );
        assert_eq!(offer.admit(Operation::Verify), Ok(()));
        assert_eq!(offer.admit(Operation::Remove), Ok(()));
        assert_eq!(
            InstallAvailability::Available.admit(Operation::Install),
            Ok(())
        );
    }
}
