//! A local comparison of one already inspected immutable Hub revision. No
//! model reads, network, runtime scan, review tickets or service activation.
use super::{
    busy, hub, run_blocking, stale, Access, ModelDetails, ModelStore, Result, Session, VariantId,
};
use crate::inference_service::CgroupState;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CompareRequest {
    pub variant_id: VariantId,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum PlanningBasis {
    HostAvailable,
    SystemAndProcessLimit,
    Unavailable,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ComparisonCapacity {
    pub basis: PlanningBasis,
    pub planning_bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ComparedVariant {
    pub variant_id: VariantId,
    pub weight_bytes: u64,
    pub ram_floor_bytes: u64,
    pub downloadable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ComparisonPackaging {
    NativeLinux,
    OfflineFlatpak,
    NoManagedLlamaAdapter,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VariantComparison {
    pub repo: String,
    pub revision: String,
    pub capacity: ComparisonCapacity,
    pub packaging: ComparisonPackaging,
    pub variants: Vec<ComparedVariant>,
}

pub(super) fn planning_floor(weights: u64) -> u64 {
    weights
        .saturating_add(weights / 5)
        .saturating_add(512 * 1024 * 1024)
}

impl ComparisonCapacity {
    fn from_observations(host: Option<u64>, state: CgroupState, remaining: Option<u64>) -> Self {
        let (basis, planning_bytes) = match (host, state, remaining) {
            (Some(host), CgroupState::Limited, Some(remaining)) => (
                PlanningBasis::SystemAndProcessLimit,
                Some(host.min(remaining)),
            ),
            (Some(host), CgroupState::NoVisibleLimit, None) => {
                (PlanningBasis::HostAvailable, Some(host))
            }
            _ => (PlanningBasis::Unavailable, None),
        };
        Self {
            basis,
            planning_bytes,
        }
    }

    pub(super) fn on_blocking_worker() -> Self {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            use crate::inference_service::MemoryReview;
            // One bounded kernel reading for the whole comparison, not one
            // hash, /proc read, or network request per variant.
            let sample = MemoryReview::on_blocking_worker(0);
            Self::from_observations(
                sample.host_available_bytes,
                sample.cgroup_state,
                sample.cgroup_headroom_bytes,
            )
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            // Only host availability is observed; never infer adapter memory,
            // a Windows job limit, or readiness from it.
            Self::from_observations(super::available_ram(), CgroupState::NoVisibleLimit, None)
        }
    }
}

fn packaging() -> ComparisonPackaging {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if std::path::Path::new("/.flatpak-info").is_file() {
            ComparisonPackaging::OfflineFlatpak
        } else {
            ComparisonPackaging::NativeLinux
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        ComparisonPackaging::NoManagedLlamaAdapter
    }
}

fn cached<'a>(session: &'a Session, anchor: &VariantId) -> Result<&'a ModelDetails> {
    session
        .details
        .iter()
        .find(|m| m.variants.iter().any(|v| &v.id == anchor))
        .ok_or_else(stale)
}

impl ModelStore {
    pub async fn compare_variants(&self, request: CompareRequest) -> Result<VariantComparison> {
        self.compare_snapshot(request, ComparisonCapacity::on_blocking_worker)
            .await
    }

    pub(super) async fn capacity_snapshot<T: Send + 'static>(
        &self,
        anchor: &VariantId,
        observe: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T> {
        {
            let session = self.inner.session()?;
            cached(&session, anchor)?;
        }
        let permit = self
            .inner
            .capacity_slot
            .clone()
            .try_acquire_owned()
            .map_err(|_| busy())?;
        // The blocking reader, not its awaiter, owns the permit. Leaving a
        // view or abandoning an IPC call cannot stack operating-system reads.
        run_blocking(move || {
            let _reader = permit;
            Ok(observe())
        })
        .await
    }

    pub(super) async fn compare_snapshot(
        &self,
        request: CompareRequest,
        observe: impl FnOnce() -> ComparisonCapacity + Send + 'static,
    ) -> Result<VariantComparison> {
        let (capacity, packaging) = self
            .capacity_snapshot(&request.variant_id, move || (observe(), packaging()))
            .await?;
        // A public repository can change its access/license without changing its
        // Git SHA. Derive every row from the current inspection after the await.
        // No mutex is held across the OS sampling or the packaging probe.
        let session = self.inner.session()?;
        let model = cached(&session, &request.variant_id)?;
        let access = model.access == Access::Public
            && model
                .license
                .as_deref()
                .is_some_and(hub::downloadable_license);
        let variants = model
            .variants
            .iter()
            .map(|v| ComparedVariant {
                variant_id: v.id.clone(),
                weight_bytes: v.bytes,
                ram_floor_bytes: planning_floor(v.bytes),
                downloadable: access && v.downloadable,
            })
            .collect();
        Ok(VariantComparison {
            repo: model.repo.clone(),
            revision: model.revision.clone(),
            capacity,
            packaging,
            variants,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn observations_use_one_limiting_reading_never_guess_missing_scope() {
        for (host, state, remaining, basis, bytes) in [
            (
                Some(8),
                CgroupState::Limited,
                Some(3),
                PlanningBasis::SystemAndProcessLimit,
                Some(3),
            ),
            (
                Some(3),
                CgroupState::Limited,
                Some(8),
                PlanningBasis::SystemAndProcessLimit,
                Some(3),
            ),
            (
                Some(3),
                CgroupState::Limited,
                Some(0),
                PlanningBasis::SystemAndProcessLimit,
                Some(0),
            ),
            (
                Some(8),
                CgroupState::NoVisibleLimit,
                None,
                PlanningBasis::HostAvailable,
                Some(8),
            ),
            (
                Some(8),
                CgroupState::Unavailable,
                None,
                PlanningBasis::Unavailable,
                None,
            ),
            (
                Some(8),
                CgroupState::Limited,
                None,
                PlanningBasis::Unavailable,
                None,
            ),
            (
                None,
                CgroupState::Limited,
                Some(5),
                PlanningBasis::Unavailable,
                None,
            ),
        ] {
            let v = ComparisonCapacity::from_observations(host, state, remaining);
            assert_eq!((v.basis, v.planning_bytes), (basis, bytes));
        }
        assert_eq!(planning_floor(u64::MAX), u64::MAX);
    }
}
