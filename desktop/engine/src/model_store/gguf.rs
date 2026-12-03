//! Only the bounded metadata required to establish text GGUF and split identity.
//! No template, tensor, tokenizer, or remote configuration is interpreted.
use super::wire::{err, ModelError, Result};
use std::io::{self, Read};

const HEADER_LIMIT: u64 = 64 * 1024 * 1024;
fn format_err() -> ModelError {
    err("format","The verified bytes did not contain the reviewed supported GGUF architecture or shard identity.")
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

pub(super) fn verify_identity(file: impl Read, index: usize, shards: usize) -> Result<()> {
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
    Ok(())
}
