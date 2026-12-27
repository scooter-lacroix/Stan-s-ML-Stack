//! Read-only planning after the existing explicit, full SHA-attested local
//! verification. No model loading, reservation, runtime, VRAM or fit witness.
use super::{compare::ComparisonCapacity, OwnedModel, VerifiedModel};
use serde::Serialize;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelVerification {
    #[serde(flatten)]
    pub model: OwnedModel,
    pub local_planning: Option<LocalPlanning>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextPlan {
    pub context_tokens: u32,
    pub logical_fp16_kv_bytes: u64,
    pub illustrative_cpu_budget_bytes: u64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalPlanning {
    pub declared_context_tokens: Option<u32>,
    pub context_ambiguous: bool,
    pub logical_fp16_kv_bytes_per_token: Option<u64>,
    pub model_file_bytes: u64,
    pub provisional_file_floor_bytes: u64,
    pub capacity: ComparisonCapacity,
    pub choices: Vec<ContextPlan>,
    pub largest_listed_within_budget: Option<u32>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn build(
    model_file_bytes: u64,
    context: (Option<u32>, bool),
    logical_fp16_kv_bytes_per_token: Option<u64>,
    capacity: ComparisonCapacity,
) -> LocalPlanning {
    let floor = super::compare::planning_floor(model_file_bytes);
    let mut choices = Vec::new();
    if let (Some(limit), Some(kv)) = (context.0, logical_fp16_kv_bytes_per_token) {
        if !context.1 {
            for tokens in [512, 1024, 2048, 4096, 8192, 16384, 32768] {
                if tokens > limit {
                    break;
                }
                let Some(logical) = kv.checked_mul(u64::from(tokens)) else {
                    break;
                };
                let Some(budget) = floor.checked_add(logical) else {
                    break;
                };
                choices.push(ContextPlan {
                    context_tokens: tokens,
                    logical_fp16_kv_bytes: logical,
                    illustrative_cpu_budget_bytes: budget,
                });
            }
        }
    }
    let largest = capacity.planning_bytes.and_then(|ram| {
        choices
            .iter()
            .rev()
            .find(|row| row.illustrative_cpu_budget_bytes <= ram)
            .map(|row| row.context_tokens)
    });
    LocalPlanning {
        declared_context_tokens: context.0,
        context_ambiguous: context.1,
        logical_fp16_kv_bytes_per_token,
        model_file_bytes,
        provisional_file_floor_bytes: floor,
        capacity,
        choices,
        largest_listed_within_budget: largest,
    }
}

pub(super) fn observe(verified: &VerifiedModel) -> Option<LocalPlanning> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        Some(build(
            verified.receipt().variant.bytes,
            verified.training_context.facts(),
            verified.kv_geometry.logical_fp16_bytes_per_token(),
            ComparisonCapacity::on_blocking_worker(),
        ))
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = verified;
        None
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::model_store::PlanningBasis;
    #[test]
    fn bounded_choices_use_declared_context_and_not_a_fit_claim() {
        let cap = |bytes: Option<u64>| ComparisonCapacity {
            basis: if bytes.is_some() {
                PlanningBasis::SystemAndProcessLimit
            } else {
                PlanningBasis::Unavailable
            },
            planning_bytes: bytes,
        };
        let base = super::super::compare::planning_floor(100);
        let data = build(
            100,
            (Some(4096), false),
            Some(4096),
            cap(Some(base + 4096 * 1024)),
        );
        assert_eq!(
            data.choices
                .iter()
                .map(|v| v.context_tokens)
                .collect::<Vec<_>>(),
            [512, 1024, 2048, 4096]
        );
        assert_eq!(data.choices[1].logical_fp16_kv_bytes, 4096 * 1024);
        assert_eq!(data.largest_listed_within_budget, Some(1024));
        assert_eq!(
            build(100, (Some(4096), false), Some(4096), cap(None)).largest_listed_within_budget,
            None
        );
        assert!(build(100, (None, true), Some(4096), cap(Some(u64::MAX)))
            .choices
            .is_empty());
        assert!(build(100, (Some(4096), false), None, cap(Some(u64::MAX)))
            .choices
            .is_empty());
        assert!(
            build(u64::MAX, (Some(4096), false), Some(1), cap(Some(u64::MAX)))
                .choices
                .is_empty()
        );
        assert!(
            build(100, (Some(511), false), Some(4096), cap(Some(u64::MAX)))
                .choices
                .is_empty()
        );
    }
}
