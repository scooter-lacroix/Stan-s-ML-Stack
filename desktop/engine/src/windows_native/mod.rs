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
    #[serde(rename = "frameworkReview")]
    pub framework_review: Option<crate::catalog::core_framework::CoreFrameworkReview>,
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
/// Selection mutations and graphics Verify can attest the exact selection
/// occurrence separately from the shared operation result.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ComponentOutcome {
    #[serde(flatten)]
    result: Outcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    selection_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invalidated_selection_revision: Option<String>,
    /// The exact non-graphics generation a Verify could positively determine
    /// was no longer selected. Unreadable state does not produce this fact.
    #[serde(skip_serializing_if = "Option::is_none")]
    invalidated_managed_generation: Option<String>,
}
#[cfg(any(windows, test))]
impl ComponentOutcome {
    fn finished_removal(
        name: &str,
        outcome: store::FinishedRemoval,
        generation: String,
        revision: String,
    ) -> Self {
        use store::FinishedRemoval;
        let (ok, retained, summary, detail) = match outcome {
            FinishedRemoval::Completed(retained) => (
                true,
                retained,
                format!("{name} removal completed."),
                concat!(
                    "The reviewed installation remains inactive. Its files are in the displayed ",
                    "retained folder, not deleted. Other installations, system settings and PATH were not changed."
                ).into(),
            ),
            FinishedRemoval::ReceiptPending { retained, detail } => (
                false,
                retained,
                format!("{name} files retained; removal receipt unconfirmed."),
                format!(
                    "The installation remains inactive and its files are in the retained folder. The completed removal receipt could not be confirmed. Check this PC before taking another action: {detail}"
                ),
            ),
        };
        Self {
            selection_revision: Some(revision),
            invalidated_selection_revision: None,
            invalidated_managed_generation: None,
            result: Outcome {
                ok,
                summary,
                detail,
                location: Some(retained.display().to_string()),
                cancelled: None,
                managed_generation: Some(generation),
            },
        }
    }

    fn stale_graphics_selection(generation: &str, selection_revision: &str) -> Self {
        Self {
            result: graphics_selection_changed(generation),
            selection_revision: None,
            invalidated_selection_revision: Some(selection_revision.to_owned()),
            invalidated_managed_generation: None,
        }
    }

    fn stale_managed_selection(generation: &str) -> Self {
        Self {
            result: Outcome {
                ok: false,
                summary: "The reviewed generation is no longer selected.".into(),
                detail: "Nothing was run. Check this PC to see the current installation before taking another action.".into(),
                location: None,
                cancelled: None,
                managed_generation: None,
            },
            selection_revision: None,
            invalidated_selection_revision: None,
            invalidated_managed_generation: Some(generation.to_owned()),
        }
    }
}

#[cfg(any(windows, test))]
fn graphics_selection_changed(generation: &str) -> Outcome {
    Outcome {
        ok: false,
        summary: "The reviewed graphics selection changed.".into(),
        detail: "No result was published. Check this PC, then verify a backend for the current installation.".into(),
        location: None,
        cancelled: None,
        managed_generation: Some(generation.to_owned()),
    }
}

#[cfg(windows)]
impl From<Outcome> for ComponentOutcome {
    fn from(result: Outcome) -> Self {
        Self {
            result,
            selection_revision: None,
            invalidated_selection_revision: None,
            invalidated_managed_generation: None,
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
    #[serde(rename = "finishRemoval")]
    FinishRemoval,
    #[serde(rename = "finalizeRemovalReceipt")]
    FinalizeRemovalReceipt,
}

#[cfg(any(windows, test))]
const AMD_NR_STAGE_ID: &str = "amd-nr-stage";

#[cfg(any(windows, test))]
fn reviewed_revision<'a>(
    id: &str,
    op: Operation,
    revision: Option<&'a str>,
) -> Result<Option<&'a str>, &'static str> {
    if id == AMD_NR_STAGE_ID && matches!(op, Operation::Verify) {
        return revision
            .filter(|value| store::valid_selection_revision(value))
            .map(Some)
            .ok_or("Check this PC and verify the current graphics selection.");
    }
    match (op, revision) {
        (
            Operation::FinishRemoval
            | Operation::FinalizeRemovalReceipt
            | Operation::RestoreSelection
            | Operation::Remove,
            Some(revision),
        ) if store::bound_revision(revision)
            || matches!(op, Operation::Remove) && revision == store::INITIAL_REVISION =>
        {
            Ok(Some(revision))
        }
        (
            Operation::FinishRemoval
            | Operation::FinalizeRemovalReceipt
            | Operation::RestoreSelection
            | Operation::Remove,
            _,
        ) => Err("Check this PC and review the current selection or removal attempt first."),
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
            framework_review: crate::catalog::core_framework::framework_review(
                crate::Host::Windows,
            ),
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
            reviewed_revision("rocm", Operation::Remove, Some("initial")),
            Ok(Some("initial"))
        );
        for op in [
            Operation::Remove,
            Operation::RestoreSelection,
            Operation::FinishRemoval,
            Operation::FinalizeRemovalReceipt,
        ] {
            assert_eq!(reviewed_revision("rocm", op, Some(bound)), Ok(Some(bound)));
            for invalid in [
                None,
                Some(""),
                Some("INITIAL"),
                Some("1234567890ABCDEF1234567890ABCDEF"),
                Some("1234567890abcdef1234567890abcde"),
                Some("1234567890abcdef1234567890abcd/f"),
            ] {
                assert!(reviewed_revision("rocm", op, invalid).is_err());
            }
        }
        assert!(reviewed_revision("rocm", Operation::RestoreSelection, Some("initial")).is_err());
        assert!(reviewed_revision("rocm", Operation::FinishRemoval, Some("initial")).is_err());
        assert!(matches!(
            serde_json::from_str::<Operation>(r#""finishRemoval""#),
            Ok(Operation::FinishRemoval)
        ));
        assert!(
            reviewed_revision("rocm", Operation::FinalizeRemovalReceipt, Some("initial")).is_err()
        );
        assert!(matches!(
            serde_json::from_str::<Operation>(r#""finalizeRemovalReceipt""#),
            Ok(Operation::FinalizeRemovalReceipt)
        ));
        for op in [Operation::Install, Operation::Verify] {
            assert_eq!(reviewed_revision("rocm", op, None), Ok(None));
            assert!(reviewed_revision("rocm", op, Some(bound)).is_err());
        }
    }

    #[test]
    fn graphics_verification_alone_requires_the_current_selection_revision() {
        let bound = "1234567890abcdef1234567890abcdef";
        for revision in [store::INITIAL_REVISION, bound] {
            assert_eq!(
                reviewed_revision(AMD_NR_STAGE_ID, Operation::Verify, Some(revision)),
                Ok(Some(revision))
            );
            assert!(reviewed_revision("rocm", Operation::Verify, Some(revision)).is_err());
            assert!(
                reviewed_revision(AMD_NR_STAGE_ID, Operation::Install, Some(revision)).is_err()
            );
        }
        for invalid in [None, Some("INITIAL"), Some(""), Some("invalid/path")] {
            assert!(reviewed_revision(AMD_NR_STAGE_ID, Operation::Verify, invalid).is_err());
        }
    }

    #[test]
    fn retained_removal_with_unconfirmed_receipt_has_exact_non_success_location() {
        let generation = "generation-A9z0V1q2KsA6xp7L";
        let revision = "12".repeat(16);
        let path = format!(
            "C:/Fixture/{}/removed-A9z0V1q2KsA6xp7L",
            "owned/".repeat(125)
        );
        let result = ComponentOutcome::finished_removal(
            "Fixture SDK",
            store::FinishedRemoval::ReceiptPending {
                retained: path.clone().into(),
                detail: "Fixture receipt failed.".into(),
            },
            generation.into(),
            revision.clone(),
        );
        let value = serde_json::to_value(result).unwrap();
        assert_eq!(value["ok"], false);
        assert_eq!(value["managedGeneration"], generation);
        assert_eq!(value["selectionRevision"], revision);
        assert_eq!(value["location"], path);
        assert!(!value["detail"].as_str().unwrap().contains(&path));
        assert!(value.get("cancelled").is_none());
        assert!(value.get("invalidatedManagedGeneration").is_none());
        assert!(value.get("invalidatedSelectionRevision").is_none());
    }

    #[test]
    fn stale_managed_selection_has_its_own_exact_non_mutating_receipt() {
        let generation = "generation-A9z0V1q2KsA6xp7L";
        let value =
            serde_json::to_value(ComponentOutcome::stale_managed_selection(generation)).unwrap();
        assert_eq!(value["invalidatedManagedGeneration"], generation);
        assert_eq!(value["ok"], false);
        assert_eq!(value["location"], serde_json::Value::Null);
        for other in [
            "cancelled",
            "managedGeneration",
            "selectionRevision",
            "invalidatedSelectionRevision",
        ] {
            assert!(value.get(other).is_none());
        }
    }

    #[test]
    fn selection_attestation_is_flattened_without_altering_other_receipts() {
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
            invalidated_selection_revision: None,
            invalidated_managed_generation: None,
        };
        let revision = "1234567890abcdef1234567890abcdef";
        let proof = serde_json::to_value(result(Some(revision.into()))).unwrap();
        let plain = serde_json::to_value(result(None)).unwrap();
        assert_eq!(proof["selectionRevision"], revision);
        assert!(proof.get("result").is_none());
        assert_eq!(proof["managedGeneration"], "generation-0123456789ABCDEF");
        assert!(plain.get("selectionRevision").is_none());
        assert!(plain.get("invalidatedManagedGeneration").is_none());
        assert_eq!(plain["ok"], true);
    }

    #[test]
    fn stale_graphics_receipt_only_invalidates_the_reviewed_selection() {
        let generation = "generation-0123456789ABCDEF";
        let revision = "1234567890abcdef1234567890abcdef";
        let receipt = serde_json::to_value(ComponentOutcome::stale_graphics_selection(
            generation, revision,
        ))
        .unwrap();
        assert_eq!(receipt["ok"], false);
        assert_eq!(receipt["managedGeneration"], generation);
        assert_eq!(receipt["invalidatedSelectionRevision"], revision);
        assert!(receipt["location"].is_null());
        for field in [
            "selectionRevision",
            "cancelled",
            "invalidatedGraphicsBackend",
            "result",
        ] {
            assert!(receipt.get(field).is_none(), "{field}");
        }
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
