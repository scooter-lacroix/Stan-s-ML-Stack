use super::{PromptFormatProof, PromptFormatRequest};
use crate::model_store::VerifiedModel;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Backend {
    RustyLlama,
    Vllm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Availability {
    /// Managed layout detected; no file-byte proof at this phase.
    Detected,
    Available,
    Missing,
    Unverified,
    Unsupported,
}

/// Read-only loader diagnosis. A positive result is not a launch grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeDependencyCheck {
    pub state: RuntimeDependencyState,
    pub missing_dependency: Option<RocmDependency>,
}

impl From<RuntimeDependencyState> for RuntimeDependencyCheck {
    fn from(state: RuntimeDependencyState) -> Self {
        Self {
            state,
            missing_dependency: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum RuntimeDependencyState {
    ResolvedAtCheck,
    MissingPinnedRuntime,
    PinnedFilesUnverified,
    MissingRocmDependency,
    AbiVersionRejected,
    Unverified,
    Unsupported,
}

/// Never echo a loader-supplied name; only the pinned release roster is public.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum RocmDependency {
    #[serde(rename = "libhipblas.so.3")]
    Hipblas,
    #[serde(rename = "librocblas.so.5")]
    Rocblas,
    #[serde(rename = "libamdhip64.so.7")]
    Amdhip64,
    #[serde(rename = "librocsolver.so.0")]
    Rocsolver,
    #[serde(rename = "libhipblaslt.so.1")]
    Hipblaslt,
    #[serde(rename = "librocprofiler-register.so.0")]
    RocprofilerRegister,
    #[serde(rename = "libhsa-runtime64.so.1")]
    HsaRuntime64,
    #[serde(rename = "libroctx64.so.4")]
    Roctx64,
    #[serde(rename = "librocroller.so.1")]
    Rocroller,
    #[serde(rename = "libamd_comgr.so.3")]
    AmdComgr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Verification {
    PinnedArtifact,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Provenance {
    pub version: &'static str,
    pub revision: &'static str,
    pub artifact_sha256: &'static str,
    pub verification: Verification,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendInfo {
    pub backend: Backend,
    pub state: Availability,
    pub detail: String,
    pub provenance: Option<Provenance>,
    pub options: Vec<OptionInfo>,
}

#[derive(Debug, Serialize)]
pub struct Inventory {
    pub backends: [BackendInfo; 2],
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OptionInfo {
    pub key: &'static str,
    pub label: &'static str,
    pub min: u32,
    pub max: u32,
    /// None means use the exact runtime's own default, not zero.
    pub default_value: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ServiceSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_threads: Option<u32>,
}

impl ServiceSettings {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn options() -> Vec<OptionInfo> {
        [
            ("contextSize", "Context size", 1, 1_048_576),
            ("gpuLayers", "GPU layers", 0, 512),
            ("cpuThreads", "CPU threads", 1, logical_cpus()),
        ]
        .into_iter()
        .map(|(key, label, min, max)| OptionInfo {
            key,
            label,
            min,
            max,
            default_value: None,
        })
        .collect()
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn validate(self) -> Result<(), ServiceError> {
        for (value, min, max, name) in [
            (self.context_size, 1, 1_048_576, "Context size"),
            (self.gpu_layers, 0, 512, "GPU layers"),
            (self.cpu_threads, 1, logical_cpus(), "CPU threads"),
        ] {
            if value.is_some_and(|value| !(min..=max).contains(&value)) {
                return Err(ServiceError::Invalid(format!(
                    "{name} must be between {min} and {max}."
                )));
            }
        }
        Ok(())
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn logical_cpus() -> u32 {
    std::thread::available_parallelism()
        .ok()
        .and_then(|count| u32::try_from(count.get()).ok())
        .unwrap_or(1)
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StartRequest {
    pub backend: Backend,
    pub model_id: String,
    #[serde(default)]
    pub settings: ServiceSettings,
    #[serde(default)]
    pub prompt_format: PromptFormatRequest,
}

/// Rust-only model selected by a checked local receipt. There is no
/// constructor from any caller-supplied path or unrelated lifetime guard.
pub struct ServiceModel {
    pub(super) id: String,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    verified: std::sync::Arc<VerifiedModel>,
}

impl ServiceModel {
    pub fn from_verified_store(verified: VerifiedModel) -> Self {
        Self {
            id: verified.receipt().handle.as_str().to_owned(),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            verified: std::sync::Arc::new(verified),
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn verified_file_bytes(&self) -> u64 {
        self.verified.receipt().variant.bytes
    }

    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn into_launch_view(
        self,
    ) -> Result<(String, crate::model_store::launch_view::ModelLaunchView), ServiceError> {
        self.launch_view(false, || false)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn launch_view(
        self,
        strict: bool,
        canceled: impl Fn() -> bool,
    ) -> Result<(String, crate::model_store::launch_view::ModelLaunchView), ServiceError> {
        let view = self
            .verified
            .launch_view(strict, canceled)
            .map_err(|error| ServiceError::Unavailable(error.message.into()))?;
        Ok((self.id, view))
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn check_sweep_case(
        &self,
        store: &crate::model_store::ModelStore,
    ) -> Result<(), ServiceError> {
        store
            .check_sweep_current(&self.verified)
            .map_err(|error| ServiceError::Stale(error.message.into()))
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn clone_for_sweep(&self) -> Self {
        Self {
            id: self.id.clone(),
            verified: self.verified.clone(),
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn qualify_prompt(
        &self,
        request: PromptFormatRequest,
    ) -> Result<PromptFormatProof, ServiceError> {
        super::prompt_format::qualify(self.verified.chat_metadata(), request)
    }

    pub fn id(&self) -> &str {
        &self.id
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Phase {
    Starting,
    Ready,
    Stopping,
    Stopped,
    Failed,
}

impl Phase {
    pub(super) fn is_terminal(self) -> bool {
        matches!(self, Self::Stopped | Self::Failed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Purpose {
    Interactive,
    Tuning,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum LogStream {
    Stdout,
    Stderr,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LogEntry {
    pub stream: LogStream,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    pub id: String,
    pub revision: u64,
    pub backend: Backend,
    pub model_id: String,
    pub purpose: Purpose,
    pub phase: Phase,
    pub prompt_format: Option<PromptFormatProof>,
    pub detail: String,
    pub logs: Vec<LogEntry>,
    pub logs_truncated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "message", rename_all = "camelCase")]
pub enum ServiceError {
    Invalid(String),
    Missing(String),
    Unavailable(String),
    Busy(String),
    Stale(String),
    Canceled(String),
    Failed(String),
}

impl fmt::Display for ServiceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(s)
            | Self::Missing(s)
            | Self::Unavailable(s)
            | Self::Busy(s)
            | Self::Stale(s)
            | Self::Canceled(s)
            | Self::Failed(s) => formatter.write_str(s),
        }
    }
}

impl std::error::Error for ServiceError {}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ServiceFingerprint {
    pub source_revision: &'static str,
    pub artifact_sha256: &'static str,
    pub model_id: String,
    pub settings: ServiceSettings,
    pub prompt_format: PromptFormatProof,
    /// File declaration carried only by exact owned generation; never Hub metadata.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[serde(skip)]
    pub(crate) model_training_context_tokens: Option<u32>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[serde(skip)]
    pub(crate) model_training_context_unverified: bool,
    /// Exact effective launch inputs only. Not measured hardware or VRAM.
    pub gpu_scope_sha256: String,
}

/// A previously ready interactive session which stopped and cleaned up.
/// No grant, model path, PID, or GPU selector enters this value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoppedServiceEvidence {
    pub service_id: String,
    pub fingerprint: ServiceFingerprint,
    /// Optional per-slot context from this exact authenticated Ready worker.
    /// Launch flags do not populate this, and failed/uncertain stops do not
    /// produce a baseline receipt.
    pub observed_slot_context_tokens: Option<u32>,
}
