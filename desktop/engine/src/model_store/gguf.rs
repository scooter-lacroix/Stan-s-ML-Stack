//! Only the bounded metadata required to establish text GGUF and split identity.
//! The optional chat and training-context observations use only the verified header.
//! No model template, tensor, tokenizer, or remote configuration is executed.
use super::{
    chat_metadata::{ChatMetadata, Scan, TEMPLATE_LIMIT},
    wire::{err, ModelError, Result},
};
use std::io::{self, Read};

const HEADER_LIMIT: u64 = 64 * 1024 * 1024;
fn format_err() -> ModelError {
    err("format","The verified bytes did not contain the reviewed supported GGUF architecture or shard identity.")
}

/// Only a positive GGUF_TYPE_UINT32 from the supported llama architecture is
/// evidence. Missing is different from conflicting or malformed. A secondary
/// shard may omit the key, but cannot introduce or override the main shard.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum TrainingContext {
    #[default]
    Absent,
    Declared(u32),
    Ambiguous,
}
impl TrainingContext {
    fn record(&mut self, value: Option<u32>) {
        *self = match (*self, value) {
            (Self::Absent, Some(value @ 1..)) if i32::try_from(value).is_ok() => {
                Self::Declared(value)
            }
            _ => Self::Ambiguous,
        };
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn corroborate(self, later: Self) -> Self {
        if later == Self::Absent || self == later {
            self
        } else {
            Self::Ambiguous
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn facts(self) -> (Option<u32>, bool) {
        match self {
            Self::Absent => (None, false),
            Self::Declared(tokens) => (Some(tokens), false),
            Self::Ambiguous => (None, true),
        }
    }
}

/// Optional, SHA-attested logical full-attention geometry. The pinned llama
/// owner accepts per-layer head arrays; deliberately decline such models and
/// unrecognized/alternate attention/cache layouts instead of guessing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct KvGeometry {
    blocks: TrainingContext,
    embedding: TrainingContext,
    heads: TrainingContext,
    kv_heads: TrainingContext,
    key: TrainingContext,
    value: TrainingContext,
    unsupported: bool,
}
impl KvGeometry {
    fn field(&mut self, name: &[u8]) -> Option<&mut TrainingContext> {
        match name {
            b"llama.block_count" => Some(&mut self.blocks),
            b"llama.embedding_length" => Some(&mut self.embedding),
            b"llama.attention.head_count" => Some(&mut self.heads),
            b"llama.attention.head_count_kv" => Some(&mut self.kv_heads),
            b"llama.attention.key_length" => Some(&mut self.key),
            b"llama.attention.value_length" => Some(&mut self.value),
            _ => None,
        }
    }
    fn unsupported_key(name: &[u8]) -> bool {
        // These standard attention metadata properties do not alter logical
        // K/V dimensions; all other unrecognized attention forms are refused.
        (name.starts_with(b"llama.attention.")
            && !matches!(
                name,
                b"llama.attention.layer_norm_epsilon"
                    | b"llama.attention.layer_norm_rms_epsilon"
                    | b"llama.attention.max_alibi_bias"
                    | b"llama.attention.clamp_kqv"
            ))
            || name.starts_with(b"llama.ssm.")
            || name.starts_with(b"llama.recurrent.")
            || name.starts_with(b"llama.nextn")
            || name == b"llama.embedding_length_per_layer_input"
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn corroborate(self, later: Self) -> Self {
        Self {
            blocks: self.blocks.corroborate(later.blocks),
            embedding: self.embedding.corroborate(later.embedding),
            heads: self.heads.corroborate(later.heads),
            kv_heads: self.kv_heads.corroborate(later.kv_heads),
            key: self.key.corroborate(later.key),
            value: self.value.corroborate(later.value),
            unsupported: self.unsupported || later.unsupported,
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn logical_fp16_bytes_per_token(&self) -> Option<u64> {
        if self.unsupported {
            return None;
        }
        let (blocks, _) = self.blocks.facts();
        let (embedding, _) = self.embedding.facts();
        let (heads, _) = self.heads.facts();
        let (kv_heads, _) = self.kv_heads.facts();
        let (blocks, embedding, heads, kv_heads) = (blocks?, embedding?, heads?, kv_heads?);
        if blocks > 512
            || embedding > 65536
            || heads > 1024
            || kv_heads > heads
            || heads % kv_heads != 0
            || embedding % heads != 0
        {
            return None;
        }
        // Exact owner revision 8317454: absent key/value length defaults to
        // n_embd/n_head; malformed or duplicate declarations do not default.
        let head = embedding / heads;
        let dimension = |field: TrainingContext| match field {
            TrainingContext::Absent => Some(head),
            TrainingContext::Declared(n) => Some(n),
            TrainingContext::Ambiguous => None,
        };
        let (key, value) = (dimension(self.key)?, dimension(self.value)?);
        if key == 0 || value == 0 || key > 8192 || value > 8192 {
            return None;
        }
        u64::from(blocks)
            .checked_mul(u64::from(kv_heads))?
            .checked_mul(u64::from(key).checked_add(u64::from(value))?)?
            .checked_mul(2) // logical FP16 K and V, one stream, all layers
    }
}

struct Scanner<R>(R);
impl<R: Read> Scanner<R> {
    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.0.read_exact(&mut bytes).map_err(|_| format_err())?;
        Ok(bytes)
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read()?))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read()?))
    }
    fn skip(&mut self, count: u64) -> Result<()> {
        if count > HEADER_LIMIT
            || io::copy(&mut (&mut self.0).take(count), &mut io::sink())
                .map_err(|_| format_err())?
                != count
        {
            return Err(format_err());
        }
        Ok(())
    }
    fn string(&mut self, max: usize) -> Result<Vec<u8>> {
        let length = usize::try_from(self.u64()?).map_err(|_| format_err())?;
        if length > max {
            return Err(format_err());
        }
        let mut v = vec![0; length];
        self.0.read_exact(&mut v).map_err(|_| format_err())?;
        Ok(v)
    }
    fn fixed(kind: u32) -> Option<u64> {
        match kind {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }
    fn skip_value(&mut self, kind: u32, depth: u8) -> Result<()> {
        if let Some(size) = Self::fixed(kind) {
            return self.skip(size);
        }
        match kind {
            8 => {
                let count = self.u64()?;
                self.skip(count)
            }
            9 if depth < 2 => {
                let element = self.u32()?;
                let count = self.u64()?;
                if count > 2_000_000 {
                    return Err(format_err());
                }
                if let Some(size) = Self::fixed(element) {
                    return self.skip(count * size);
                }
                for _ in 0..count {
                    self.skip_value(element, depth + 1)?;
                }
                Ok(())
            }
            _ => Err(format_err()),
        }
    }
}

pub(super) fn verify_identity(
    file: impl Read,
    index: usize,
    shards: usize,
    observe_launch: bool,
) -> Result<(ChatMetadata, TrainingContext, KvGeometry)> {
    let mut reader = Scanner(std::io::BufReader::with_capacity(
        16 * 1024,
        file.take(HEADER_LIMIT),
    ));
    if &reader.read::<4>()? != b"GGUF" || !matches!(reader.u32()?, 2 | 3) {
        return Err(format_err());
    }
    let tensors = reader.u64()?;
    let pairs = reader.u64()?;
    if tensors == 0 || tensors > 1_048_576 || pairs == 0 || pairs > 4096 {
        return Err(format_err());
    }
    let mut architecture = None;
    let mut model_type = None;
    let mut split_number = None;
    let mut split_count = None;
    let mut chat = Scan::new();
    let mut context = TrainingContext::Absent;
    let mut geometry = KvGeometry::default();
    for _ in 0..pairs {
        let key = reader.string(256)?;
        let kind = reader.u32()?;
        match key.as_slice() {
            b"general.architecture" if kind == 8 && architecture.is_none() => {
                architecture = Some(reader.string(40)?)
            }
            b"general.type" if kind == 8 && model_type.is_none() => {
                model_type = Some(reader.string(40)?)
            }
            b"split.no" if kind == 2 && split_number.is_none() => {
                split_number = Some(usize::from(reader.u16()?))
            }
            b"split.count" if kind == 2 && split_count.is_none() => {
                split_count = Some(usize::from(reader.u16()?))
            }
            b"general.architecture" | b"general.type" | b"split.no" | b"split.count" => {
                return Err(format_err())
            }
            b"llama.context_length" if observe_launch => {
                if kind == 4 {
                    context.record(Some(reader.u32()?));
                } else {
                    context.record(None);
                    reader.skip_value(kind, 0)?;
                }
            }
            name if observe_launch && geometry.field(name).is_some() => {
                let field = geometry.field(name).expect("recognized geometry field");
                if kind == 4 {
                    field.record(Some(reader.u32()?));
                } else {
                    field.record(None);
                    reader.skip_value(kind, 0)?;
                }
            }
            name if observe_launch && KvGeometry::unsupported_key(name) => {
                geometry.unsupported = true;
                reader.skip_value(kind, 0)?;
            }
            b"tokenizer.chat_template" if observe_launch => {
                if kind == 8 {
                    let len = reader.u64()?;
                    if len == 0 || len > TEMPLATE_LIMIT as u64 {
                        chat.evidence_unambiguous = false;
                        reader.skip(len)?;
                    } else {
                        let mut bytes = vec![0; len as usize];
                        reader.0.read_exact(&mut bytes).map_err(|_| format_err())?;
                        chat.record_template(&bytes);
                    }
                } else {
                    chat.evidence_unambiguous = false;
                    reader.skip_value(kind, 0)?;
                }
            }
            key if observe_launch && key.starts_with(b"tokenizer.chat_template.") => {
                chat.evidence_unambiguous = false;
                reader.skip_value(kind, 0)?;
            }
            b"tokenizer.ggml.bos_token_id" if observe_launch && kind == 4 => {
                if chat.bos.replace(reader.u32()?).is_some() {
                    chat.evidence_unambiguous = false;
                }
            }
            b"tokenizer.ggml.eos_token_id" if observe_launch && kind == 4 => {
                if chat.eos.replace(reader.u32()?).is_some() {
                    chat.evidence_unambiguous = false;
                }
            }
            b"tokenizer.ggml.bos_token_id" | b"tokenizer.ggml.eos_token_id" if observe_launch => {
                chat.evidence_unambiguous = false;
                reader.skip_value(kind, 0)?;
            }
            b"tokenizer.ggml.tokens" if observe_launch && kind == 9 => {
                let element = reader.u32()?;
                let count = reader.u64()?;
                if count > 2_000_000 {
                    return Err(format_err());
                }
                let mut matched = false;
                if element == 8 && count >= 3 {
                    reader.skip_value(8, 1)?;
                    let bos = token_is(&mut reader, b"<|im_start|>")?;
                    let eos = token_is(&mut reader, b"<|im_end|>")?;
                    matched = bos && eos;
                    for _ in 3..count {
                        reader.skip_value(8, 1)?;
                    }
                } else if let Some(width) = Scanner::<std::io::Empty>::fixed(element) {
                    reader.skip(count * width)?;
                } else {
                    for _ in 0..count {
                        reader.skip_value(element, 1)?;
                    }
                }
                if chat.sentinels.replace(matched).is_some() {
                    chat.evidence_unambiguous = false;
                }
            }
            b"tokenizer.ggml.tokens" if observe_launch => {
                chat.evidence_unambiguous = false;
                reader.skip_value(kind, 0)?;
            }
            _ => reader.skip_value(kind, 0)?,
        }
    }
    if (index == 0 && architecture.is_none())
        || architecture.is_some_and(|a| a != b"llama")
        || model_type.is_some_and(|t| t != b"model")
    {
        return Err(format_err());
    }
    if shards > 1 {
        if split_number != Some(index) || split_count != Some(shards) {
            return Err(format_err());
        }
    } else if split_number.is_some_and(|n| n != 0) || split_count.is_some_and(|n| n != 1) {
        return Err(format_err());
    }
    Ok((chat.finish(), context, geometry))
}

fn token_is<R: Read, const N: usize>(reader: &mut Scanner<R>, expected: &[u8; N]) -> Result<bool> {
    let len = reader.u64()?;
    if len != expected.len() as u64 {
        reader.skip(len)?;
        return Ok(false);
    }
    Ok(&reader.read::<N>()? == expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn append_string(bytes: &mut Vec<u8>, value: &[u8]) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value);
    }

    fn synthetic(templates: &[&[u8]], tok2: &[u8], eos: u32) -> Vec<u8> {
        let mut payload = b"GGUF".to_vec();
        payload.extend(3u32.to_le_bytes());
        payload.extend(1u64.to_le_bytes());
        payload.extend((4 + templates.len() as u64).to_le_bytes());
        append_string(&mut payload, b"general.architecture");
        payload.extend(8u32.to_le_bytes());
        append_string(&mut payload, b"llama");
        append_string(&mut payload, b"tokenizer.ggml.bos_token_id");
        payload.extend(4u32.to_le_bytes());
        payload.extend(1u32.to_le_bytes());
        append_string(&mut payload, b"tokenizer.ggml.eos_token_id");
        payload.extend(4u32.to_le_bytes());
        payload.extend(eos.to_le_bytes());
        append_string(&mut payload, b"tokenizer.ggml.tokens");
        payload.extend(9u32.to_le_bytes());
        payload.extend(8u32.to_le_bytes());
        payload.extend(3u64.to_le_bytes());
        for value in [b"base".as_slice(), b"<|im_start|>", tok2] {
            append_string(&mut payload, value);
        }
        for template in templates {
            append_string(&mut payload, b"tokenizer.chat_template");
            payload.extend(8u32.to_le_bytes());
            append_string(&mut payload, template);
        }
        payload
    }

    #[test]
    fn only_verified_declarations_supply_format_hints_even_if_base_has_same_sentinels() {
        use sha2::{Digest, Sha256};
        let code = b"{% never executed %}\nexample";
        let exact = synthetic(&[code], b"<|im_end|>", 2);
        assert_eq!(
            verify_identity(exact.as_slice(), 0, 1, true).unwrap().0,
            ChatMetadata::Declared {
                sha256: Sha256::digest(code).into(),
                smol_framing: true
            }
        );
        assert_eq!(
            verify_identity(exact.as_slice(), 0, 1, false).unwrap().0,
            ChatMetadata::Missing
        );
        for (bytes, eos) in [(b"ordinary".as_slice(), 2), (b"<|im_end|>".as_slice(), 1)] {
            let incompatible = synthetic(&[code], bytes, eos);
            assert!(matches!(
                verify_identity(incompatible.as_slice(), 0, 1, true)
                    .unwrap()
                    .0,
                ChatMetadata::Declared {
                    smol_framing: false,
                    ..
                }
            ));
        }
        let base = synthetic(&[], b"<|im_end|>", 2);
        assert_eq!(
            verify_identity(base.as_slice(), 0, 1, true).unwrap().0,
            ChatMetadata::Missing
        );
        let duplicate = synthetic(&[code, code], b"<|im_end|>", 2);
        assert_eq!(
            verify_identity(duplicate.as_slice(), 0, 1, true).unwrap().0,
            ChatMetadata::Unrecognized
        );
        let oversized = vec![b'x'; TEMPLATE_LIMIT + 1];
        let with_large_template = synthetic(&[&oversized], b"<|im_end|>", 2);
        assert_eq!(
            verify_identity(with_large_template.as_slice(), 0, 1, true)
                .unwrap()
                .0,
            ChatMetadata::Unrecognized
        );
        assert!(verify_identity(&exact[..exact.len() - 1], 0, 1, true).is_err());
    }
}
