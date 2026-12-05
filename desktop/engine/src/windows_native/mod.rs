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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_generation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selection_revision: Option<String>,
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
/// The component command may attest a selection mutation separately from
/// its shared operation result. Image and verification results cannot.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ComponentOutcome {
    #[serde(flatten)]
    result: Outcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    selection_revision: Option<String>,
}
#[cfg(windows)]
impl From<Outcome> for ComponentOutcome {
    fn from(result: Outcome) -> Self {
        Self {
            result,
            selection_revision: None,
        }
    }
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
    #[serde(rename = "restoreSelection")]
    RestoreSelection,
}

#[cfg(any(windows, test))]
fn reviewed_revision(op: Operation, revision: Option<&str>) -> Result<Option<&str>, &'static str> {
    match (op, revision) {
        (Operation::RestoreSelection | Operation::Remove, Some(revision))
            if store::bound_revision(revision)
                || matches!(op, Operation::Remove) && revision == store::INITIAL_REVISION =>
        {
            Ok(Some(revision))
        }
        (Operation::RestoreSelection | Operation::Remove, _) => {
            Err("Check this PC and review the current selection or removal attempt first.")
        }
        (_, None) => Ok(None),
        (_, Some(_)) => Err("A selection revision is not part of this operation."),
    }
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
    selection_revision: Option<String>,
    cancel: watch::Receiver<bool>,
    progress: Arc<Observer>,
) -> Result<ComponentOutcome, String> {
    #[cfg(windows)]
    {
        installer::apply(
            &id,
            operation,
            generation.as_deref(),
            backend.as_deref(),
            selection_revision.as_deref(),
            cancel,
            progress,
        )
        .await
    }
    #[cfg(not(windows))]
    {
        let _ = (
            id,
            operation,
            generation,
            backend,
            selection_revision,
            cancel,
            progress,
        );
        Err("This operation requires a native Windows desktop installation.".into())
    }
}

#[cfg(test)]
mod availability_tests {
    use super::*;

    #[test]
    fn only_the_reviewed_component_mutations_accept_a_valid_selection_revision() {
        let bound = "1234567890abcdef1234567890abcdef";
        assert_eq!(
            reviewed_revision(Operation::Remove, Some("initial")),
            Ok(Some("initial"))
        );
        for op in [Operation::Remove, Operation::RestoreSelection] {
            assert_eq!(reviewed_revision(op, Some(bound)), Ok(Some(bound)));
            for invalid in [
                None,
                Some(""),
                Some("INITIAL"),
                Some("1234567890ABCDEF1234567890ABCDEF"),
                Some("1234567890abcdef1234567890abcde"),
                Some("1234567890abcdef1234567890abcd/f"),
            ] {
                assert!(reviewed_revision(op, invalid).is_err());
            }
        }
        assert!(reviewed_revision(Operation::RestoreSelection, Some("initial")).is_err());
        for op in [Operation::Install, Operation::Verify] {
            assert_eq!(reviewed_revision(op, None), Ok(None));
            assert!(reviewed_revision(op, Some(bound)).is_err());
        }
    }

    #[test]
    fn recovery_attestation_is_flattened_without_altering_other_receipts() {
        let result = |revision| ComponentOutcome {
            result: Outcome {
                ok: true,
                summary: "Selected again.".into(),
                detail: "Fixture only.".into(),
                location: Some("C:/Fixture/Component".into()),
                cancelled: None,
                managed_generation: Some("generation-0123456789ABCDEF".into()),
            },
            selection_revision: revision,
        };
        let revision = "1234567890abcdef1234567890abcdef";
        let proof = serde_json::to_value(result(Some(revision.into()))).unwrap();
        let plain = serde_json::to_value(result(None)).unwrap();
        assert_eq!(proof["selectionRevision"], revision);
        assert!(proof.get("result").is_none());
        assert_eq!(proof["managedGeneration"], "generation-0123456789ABCDEF");
        assert!(plain.get("selectionRevision").is_none());
        assert_eq!(plain["ok"], true);
    }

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
        assert_eq!(offer.admit(Operation::RestoreSelection), Ok(()));
        assert_eq!(
            InstallAvailability::Available.admit(Operation::Install),
            Ok(())
        );
    }
}
