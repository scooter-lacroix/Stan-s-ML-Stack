//! Closed, app-owned choices for the one authenticated Rusty Llama build.
//! GGUF metadata is declarative evidence, never an executable template.
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
use super::ServiceError;
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
use crate::model_store::chat_metadata::ChatMetadata;
use serde::{Deserialize, Serialize};

// HuggingFaceTB/SmolLM2-135M-Instruct at a5cf62c9a838db1be8f34394f02edb89f718a9ed,
// SHA-256 of tokenizer_config.json's decoded 368-byte chat_template (five LF).
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
const SMOL_CHAT: [u8; 32] = [
    0x87, 0x2b, 0xe4, 0x9d, 0xbb, 0x63, 0x80, 0x44, 0xad, 0x01, 0xb6, 0x03, 0x88, 0xf4, 0x8d, 0x46,
    0x9f, 0xf2, 0x98, 0x0e, 0x5f, 0x0d, 0xcc, 0xdc, 0x22, 0xec, 0x90, 0x7d, 0xb5, 0x4d, 0x07, 0x88,
];

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum BuiltInPromptFormat {
    ChatMl,
    Llama3,
}

impl BuiltInPromptFormat {
    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
    pub(crate) const fn cli_name(self) -> &'static str {
        match self {
            Self::ChatMl => "chatml",
            Self::Llama3 => "llama3",
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::ChatMl => "ChatML",
            Self::Llama3 => "Llama 3",
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum PromptFormatRequest {
    ModelMetadata {},
    ExplicitBuiltIn {
        format: BuiltInPromptFormat,
        acknowledged: bool,
    },
}

impl Default for PromptFormatRequest {
    fn default() -> Self {
        Self::ModelMetadata {}
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum PromptFormatProvenance {
    MatchedModelMetadata,
    UserSelected,
}

// Not deserializable. Construct only after digest-bound metadata or an
// explicitly reviewed finite selection has been checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PromptFormatProof {
    format: BuiltInPromptFormat,
    provenance: PromptFormatProvenance,
}

impl PromptFormatProof {
    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
    pub(crate) const fn format(self) -> BuiltInPromptFormat {
        self.format
    }

    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
    pub(crate) const fn request(self) -> PromptFormatRequest {
        match self.provenance {
            PromptFormatProvenance::MatchedModelMetadata => PromptFormatRequest::ModelMetadata {},
            PromptFormatProvenance::UserSelected => PromptFormatRequest::ExplicitBuiltIn {
                format: self.format,
                acknowledged: true,
            },
        }
    }

    pub(crate) const fn fixed_system_preamble(self) -> Option<&'static str> {
        if matches!(
            self.provenance,
            PromptFormatProvenance::MatchedModelMetadata
        ) {
            // Exact supported user/assistant portion of the pinned publisher
            // format. This is code-reviewed application text; it is never
            // read from an asset, interpolated, or executed.
            Some("You are a helpful AI assistant named SmolLM, trained by Hugging Face")
        } else {
            None
        }
    }

    #[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
    pub(crate) const fn explicit_fixture(format: BuiltInPromptFormat) -> Self {
        Self {
            format,
            provenance: PromptFormatProvenance::UserSelected,
        }
    }
}

#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
pub(crate) fn qualify(
    metadata: ChatMetadata,
    request: PromptFormatRequest,
) -> Result<PromptFormatProof, ServiceError> {
    let matched = matches!(
        metadata,
        ChatMetadata::Declared {
            sha256: SMOL_CHAT,
            smol_framing: true
        }
    )
    .then_some(BuiltInPromptFormat::ChatMl);
    let (format,provenance)=match request {
        PromptFormatRequest::ModelMetadata {} => (
            matched.ok_or_else(||ServiceError::Invalid(
                "This model has no recognized chat format in its verified GGUF metadata. Nothing was started. Choose a known chat model or review a compatible built-in under Advanced prompt format.".into()))?,
            PromptFormatProvenance::MatchedModelMetadata
        ),
        PromptFormatRequest::ExplicitBuiltIn {format,acknowledged:true} if matched.is_none_or(|known|known==format) => (
            format,PromptFormatProvenance::UserSelected
        ),
        PromptFormatRequest::ExplicitBuiltIn {acknowledged:false,..} =>
            return Err(ServiceError::Invalid("Acknowledge the advanced prompt format before launching.".into())),
        PromptFormatRequest::ExplicitBuiltIn {..} =>
            return Err(ServiceError::Invalid("The selected format contradicts this model’s recognized metadata. Use the recognized model format or choose a different model.".into())),
    };
    Ok(PromptFormatProof { format, provenance })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json};

    #[test]
    fn auto_recognizes_only_exact_verified_declaration_and_sentinels() {
        let required = ChatMetadata::Declared {
            sha256: SMOL_CHAT,
            smol_framing: true,
        };
        let recognized = qualify(required, PromptFormatRequest::default()).unwrap();
        assert_eq!(recognized.format(), BuiltInPromptFormat::ChatMl);
        assert_eq!(
            recognized.provenance,
            PromptFormatProvenance::MatchedModelMetadata
        );
        assert!(recognized.fixed_system_preamble().is_some());
        for metadata in [
            ChatMetadata::Missing,
            ChatMetadata::Unrecognized,
            ChatMetadata::Declared {
                sha256: SMOL_CHAT,
                smol_framing: false,
            },
            ChatMetadata::Declared {
                sha256: [1; 32],
                smol_framing: true,
            },
        ] {
            assert!(qualify(metadata, PromptFormatRequest::default()).is_err());
        }
        let override_other = PromptFormatRequest::ExplicitBuiltIn {
            format: BuiltInPromptFormat::Llama3,
            acknowledged: true,
        };
        assert!(qualify(required, override_other).is_err());
        let explicit = qualify(ChatMetadata::Missing, override_other).unwrap();
        assert_eq!(explicit.format().cli_name(), "llama3");
        assert_eq!(explicit.request(), override_other);
        assert!(explicit.fixed_system_preamble().is_none());
        assert!(qualify(
            ChatMetadata::Missing,
            PromptFormatRequest::ExplicitBuiltIn {
                format: BuiltInPromptFormat::ChatMl,
                acknowledged: false
            }
        )
        .is_err());
    }

    #[test]
    fn wire_never_accepts_renderer_code_paths_urls_or_missing_consent() {
        for bad in [
            json!({"kind":"explicitBuiltIn","format":"chatml","acknowledged":true}),
            json!({"kind":"explicitBuiltIn","format":"http://localhost/provider","acknowledged":true}),
            json!({"kind":"explicitBuiltIn","format":"{arbitrary template}","acknowledged":true}),
            json!({"kind":"explicitBuiltIn","format":"chatMl"}),
            json!({"kind":"modelMetadata","template":"{% set example = 1 %}"}),
            json!({"kind":"explicitBuiltIn","format":"llama3","acknowledged":true,"path":"/tmp/sample"}),
        ] {
            assert!(from_value::<PromptFormatRequest>(bad).is_err());
        }
        let accepted = from_value::<PromptFormatRequest>(
            json!({"kind":"explicitBuiltIn","format":"chatMl","acknowledged":true}),
        )
        .unwrap();
        assert_eq!(
            qualify(ChatMetadata::Unrecognized, accepted)
                .unwrap()
                .format()
                .cli_name(),
            "chatml"
        );
    }
}
