//! A bounded, digest-only observation of a checked GGUF header. Do not execute,
//! tokenize, interpolate, return, or persist the embedded template.
use sha2::{Digest, Sha256};

pub(super) const TEMPLATE_LIMIT: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ChatMetadata {
    #[default]
    Missing,
    Unrecognized,
    Declared {
        sha256: [u8; 32],
        smol_framing: bool,
    },
}

#[derive(Default)]
pub(super) struct Scan {
    pub(super) template: Option<[u8; 32]>,
    pub(super) bos: Option<u32>,
    pub(super) eos: Option<u32>,
    pub(super) sentinels: Option<bool>,
    pub(super) evidence_unambiguous: bool,
}

impl Scan {
    pub(super) fn new() -> Self {
        Self {
            evidence_unambiguous: true,
            ..Self::default()
        }
    }

    pub(super) fn record_template(&mut self, bytes: &[u8]) {
        if self.template.is_some() {
            self.evidence_unambiguous = false;
        }
        self.template = Some(Sha256::digest(bytes).into());
    }

    pub(super) fn finish(self) -> ChatMetadata {
        if !self.evidence_unambiguous {
            return ChatMetadata::Unrecognized;
        }
        let Some(sha256) = self.template else {
            return ChatMetadata::Missing;
        };
        ChatMetadata::Declared {
            sha256,
            smol_framing: self.bos == Some(1)
                && self.eos == Some(2)
                && self.sentinels == Some(true),
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl ChatMetadata {
    pub(super) fn corroborate(self, additional: Self) -> Self {
        match (self, additional) {
            (first, Self::Missing) => first,
            (
                Self::Declared {
                    sha256,
                    smol_framing: true,
                },
                Self::Declared {
                    sha256: other,
                    smol_framing,
                },
            ) if sha256 == other => Self::Declared {
                sha256,
                smol_framing,
            },
            _ => Self::Unrecognized,
        }
    }
}
