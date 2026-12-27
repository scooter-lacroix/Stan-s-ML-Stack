pub mod core_framework;

use serde::{Deserialize, Serialize};
use std::{collections::HashSet, sync::OnceLock};

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all(serialize = "camelCase"))]
pub struct Component {
    pub id: String,
    pub version: String,
    pub category: String,
    pub validation_tier: String,
    #[serde(default)]
    pub dependencies: Vec<String>,
    #[serde(default)]
    pub exclusive_group: String,
    #[serde(default)]
    pub min_rocm_version: String,
}

#[derive(Deserialize)]
struct Baseline {
    components: Vec<Component>,
}

pub fn catalog() -> Result<&'static [Component], String> {
    static CATALOG: OnceLock<Result<Vec<Component>, String>> = OnceLock::new();
    CATALOG
        .get_or_init(|| {
            serde_json::from_str::<Baseline>(include_str!(
                "../../../rusty-stack/src/core/fixtures/baseline_manifest.json"
            ))
            .map(|source| source.components)
            .map_err(|e| format!("Could not read the bundled component catalog: {e}"))
        })
        .as_deref()
        .map_err(Clone::clone)
}

/// Match exact stable manifest identifiers. Never turn input into a CLI option.
/// Reject conflicts rather than silently changing the user's selection.
pub fn checked_selection(ids: &[String]) -> Result<(), String> {
    let components = catalog()?;
    if ids.is_empty() || ids.len() > components.len() {
        return Err("Select at least one component, at most once each.".into());
    }
    let mut seen = HashSet::with_capacity(ids.len());
    let mut groups = HashSet::new();
    for id in ids {
        let entry = components
            .iter()
            .find(|c| c.id == *id)
            .filter(|c| {
                c.id.as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphanumeric)
                    && c.id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
            .ok_or("This selection contains an unknown component. Refresh the catalog.")?;
        if !seen.insert(&entry.id) {
            return Err(format!("{} was selected twice.", entry.id));
        }
        if !entry.exclusive_group.is_empty() && !groups.insert(&entry.exclusive_group) {
            return Err(format!(
                "Choose only one implementation in {}.",
                entry.exclusive_group
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn strings(ids: &[&str]) -> Vec<String> {
        ids.iter().map(|id| id.to_string()).collect()
    }

    #[test]
    fn canonical_manifest_roundtrips_and_each_id_is_selectable() {
        let all = catalog().unwrap();
        let ids: HashSet<_> = all.iter().map(|c| &c.id).collect();
        assert_eq!(ids.len(), all.len());
        assert!(all.iter().any(|c| c.id == "llama-cpp"));
        for entry in all {
            checked_selection(std::slice::from_ref(&entry.id)).unwrap();
            assert!(entry.dependencies.iter().all(|d| ids.contains(d)));
            let object = serde_json::to_value(entry).unwrap();
            assert!(object["validationTier"].is_string());
            assert!(object.get("script").is_none());
        }
    }

    #[test]
    fn refuse_empty_flags_duplicates_unknowns_and_mutually_exclusive_groups() {
        for ids in [
            &[][..],
            &["--yes"],
            &["rocm;echo nope"],
            &["rocm", "rocm"],
            &["UNKNOWN"],
            &["flash-attn-ck", "flash-attn-triton"],
        ] {
            assert!(checked_selection(&strings(ids)).is_err(), "{ids:?}");
        }
        assert!(checked_selection(&strings(&["rocm", "pytorch", "llama-cpp"])).is_ok());
    }
}
