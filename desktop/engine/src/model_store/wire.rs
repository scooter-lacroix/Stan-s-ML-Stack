use serde::{Deserialize, Serialize};
use std::fmt;
#[cfg(test)]
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelError {
    pub code: &'static str,
    pub message: &'static str,
}
impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message)
    }
}
impl std::error::Error for ModelError {}
pub(crate) fn err(code: &'static str, message: &'static str) -> ModelError {
    ModelError { code, message }
}
pub(crate) type Result<T> = std::result::Result<T, ModelError>;

pub(crate) fn hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn token(value: &str, prefix: &str) -> bool {
    value.strip_prefix(prefix).is_some_and(|tail| hex(tail, 64))
}
macro_rules! identifier {
    ($name:ident, $prefix:literal) => {
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
        #[serde(transparent)]
        pub struct $name(String);
        impl $name {
            pub(crate) fn from_digest(digest: &str) -> Self {
                debug_assert!(hex(digest, 64));
                Self(format!("{}{}", $prefix, digest))
            }
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(
                de: D,
            ) -> std::result::Result<Self, D::Error> {
                let id = String::deserialize(de)?;
                if token(&id, $prefix) {
                    Ok(Self(id))
                } else {
                    Err(serde::de::Error::custom("Invalid typed model identifier"))
                }
            }
        }
    };
}
identifier!(ModelHandle, "gguf-");
identifier!(VariantId, "variant-");
identifier!(ReviewId, "review-");
impl ModelHandle {
    /// Parse the opaque installed model ID without accepting any path or URL.
    pub fn parse(value: &str) -> Result<Self> {
        if token(value, "gguf-") {
            Ok(Self(value.to_owned()))
        } else {
            Err(err(
                "modelId",
                "The supplied ID is not a managed model handle.",
            ))
        }
    }
}

impl VariantId {
    pub(crate) fn handle(&self) -> ModelHandle {
        ModelHandle::from_digest(&self.as_str()[8..])
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PublisherFilter {
    #[default]
    Any,
    Unsloth,
    Bartowski,
}
impl PublisherFilter {
    pub(crate) fn author(self) -> Option<&'static str> {
        match self {
            Self::Any => None,
            Self::Unsloth => Some("unsloth"),
            Self::Bartowski => Some("bartowski"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Publisher {
    Unsloth,
    Bartowski,
    Other,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Access {
    Public,
    Gated,
    Unverified,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Format {
    Gguf,
    Safetensors,
    Unknown,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default)]
    pub publisher: PublisherFilter,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InspectRequest {
    pub repo: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DownloadReviewRequest {
    pub repo: String,
    pub revision: String,
    pub variant_id: VariantId,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct DownloadRequest {
    pub review_id: ReviewId,
    pub confirmed: bool,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RecommendRequest {
    pub variant_id: VariantId,
    pub context_tokens: u32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Listing {
    pub repo: String,
    pub publisher: Publisher,
    pub downloads: u64,
    pub likes: u64,
    pub format: Format,
    pub license: Option<String>,
    pub access: Access,
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchResults {
    pub items: Vec<Listing>,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelFile {
    pub name: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelVariant {
    pub id: VariantId,
    pub label: String,
    pub format: Format,
    pub quantization: Option<String>,
    pub bytes: u64,
    pub files: Vec<ModelFile>,
    pub downloadable: bool,
    pub reason: Option<String>,
    pub architecture: Option<String>,
    pub context_length: Option<u32>,
    pub parameters: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDetails {
    pub repo: String,
    pub revision: String,
    pub publisher: Publisher,
    pub license: Option<String>,
    pub access: Access,
    pub format: Format,
    pub base_model: Option<String>,
    pub variants: Vec<ModelVariant>,
    pub truncated: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum StorageScope {
    AppLocalData,
    AppUserData,
}
impl StorageScope {
    pub(crate) fn current() -> Self {
        if cfg!(windows) {
            Self::AppLocalData
        } else {
            Self::AppUserData
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadPlan {
    pub review_id: ReviewId,
    pub repo: String,
    pub revision: String,
    pub license: String,
    pub publisher: Publisher,
    pub variant: ModelVariant,
    pub free_bytes: u64,
    pub required_bytes: u64,
    pub resumable_bytes: u64,
    pub owned: bool,
    pub storage_scope: StorageScope,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Integrity {
    NotChecked,
    Verified,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OwnedModel {
    pub handle: ModelHandle,
    pub repo: String,
    pub revision: String,
    pub license: String,
    pub variant: ModelVariant,
    pub integrity: Integrity,
    pub storage_scope: StorageScope,
}

/// Immutable model identity for restoring a local draft. It doesn't carry a
/// prior handle or authorize any fetch, verification claim, or launch.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OwnedVariantIdentity {
    pub repo: String,
    pub revision: String,
    pub variant_id: VariantId,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OwnedModelsRequest {
    pub cursor: Option<ModelHandle>,
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OwnedModelsPage {
    pub items: Vec<OwnedModel>,
    pub next_cursor: Option<ModelHandle>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum DownloadStage {
    Downloading,
    Verifying,
    Complete,
}
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgress {
    pub stage: DownloadStage,
    pub bytes: u64,
    pub total_bytes: u64,
    pub resumed_bytes: u64,
    pub review_id: ReviewId,
}

pub struct VerifiedModel {
    pub(super) model: OwnedModel,
    #[cfg(test)]
    pub(super) entrypoint: std::path::PathBuf,
    pub(super) _files: Vec<VerifiedShard>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) chat_metadata: super::chat_metadata::ChatMetadata,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) training_context: super::gguf::TrainingContext,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) kv_geometry: super::gguf::KvGeometry,
}

/// Retains the actual read-only verified inode, not a path to reopen. On
/// Windows the handle also retains the existing deny-write/deny-delete lease.
pub(super) struct VerifiedShard {
    pub(super) _file: std::fs::File,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) stamp: super::launch_view::ShardStamp,
}
impl VerifiedModel {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn chat_metadata(&self) -> super::chat_metadata::ChatMetadata {
        self.chat_metadata
    }
    #[cfg(test)]
    pub(super) fn entrypoint(&self) -> &Path {
        &self.entrypoint
    }
    pub fn receipt(&self) -> &OwnedModel {
        &self.model
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RuntimeFacts {
    pub available_ram_bytes: Option<u64>,
    pub dedicated_vram_bytes: Option<u64>,
    pub rusty_llama_verified: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Recommendation {
    pub planning_basis: super::compare::PlanningBasis,
    pub context_tokens: u32,
    pub model_context_limit: Option<u32>,
    pub weights_bytes: u64,
    pub estimated_ram_floor_bytes: u64,
    pub estimated_full_offload_vram_floor_bytes: u64,
    pub available_ram_bytes: Option<u64>,
    pub dedicated_vram_bytes: Option<u64>,
    pub ram: &'static str,
    pub vram: &'static str,
    pub runtime: &'static str,
    pub notes: Vec<&'static str>,
}
