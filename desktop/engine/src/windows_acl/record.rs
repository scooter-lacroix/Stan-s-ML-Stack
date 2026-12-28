//! Bounded byte reader for the self-relative MS-DTYP §§2.4.2–2.4.6 layout.
//! Any policy decisions on a *valid* owner or ACE belong to the two callers.
use std::ops::Range;

const DESCRIPTOR_BYTES: usize = 20;
const DACL_HEADER_BYTES: usize = 8;
const ACE_PREFIX_BYTES: usize = 8;
const SID_PREFIX_BYTES: usize = 8;
const DACL_PRESENT: u16 = 0x0004;
const DACL_PROTECTED: u16 = 0x1000;
const SELF_RELATIVE: u16 = 0x8000;
const REQUIRED_CONTROL: u16 = DACL_PRESENT | SELF_RELATIVE;
const KNOWN_FILE_ACE_FLAGS: u8 = 0x1f;

fn word(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn dword(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn sid_record(bytes: &[u8]) -> Option<&[u8]> {
    let (&revision, &count) = (bytes.first()?, bytes.get(1)?);
    if revision != 1 || count > 15 {
        return None;
    }
    bytes.get(..SID_PREFIX_BYTES + usize::from(count) * 4)
}

pub(crate) fn token_sid_range(
    data: &[u8],
    address: usize,
    storage: usize,
    header_size: usize,
) -> Option<Range<usize>> {
    let start = address.checked_sub(storage)?;
    if start < header_size || !start.is_multiple_of(4) {
        return None;
    }
    let len = sid_record(data.get(start..)?)?.len();
    Some(start..start + len)
}

fn descriptor_offset(header: &[u8], field: usize) -> Option<usize> {
    let at = dword(header, field)? as usize;
    (at >= DESCRIPTOR_BYTES && at.is_multiple_of(4)).then_some(at)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AceKind {
    Allow,
    Deny,
}

pub(crate) struct Ace<'a> {
    pub(crate) kind: AceKind,
    pub(crate) flags: u8,
    pub(crate) mask: u32,
    pub(crate) trustee: &'a [u8],
}

impl<'a> Ace<'a> {
    fn take(bytes: &mut &'a [u8]) -> Option<Self> {
        let len = usize::from(word(bytes, 2)?);
        let (record, remaining) = bytes.split_at_checked(len)?;
        let kind = match *record.first()? {
            0 => AceKind::Allow,
            1 => AceKind::Deny,
            // Object-specific, audit, and conditional/callback records aren't
            // plain file rights. Their different layouts aren't trusted here.
            _ => return None,
        };
        let flags = *record.get(1)?;
        if flags & !KNOWN_FILE_ACE_FLAGS != 0 {
            return None;
        }
        let sid_bytes = record.get(ACE_PREFIX_BYTES..)?;
        let trustee = sid_record(sid_bytes)?;
        if trustee.len() != sid_bytes.len() {
            return None;
        }
        *bytes = remaining;
        Some(Self {
            kind,
            flags,
            mask: dword(record, 4)?,
            trustee,
        })
    }
}

pub(crate) struct Dacl<'a> {
    pub(crate) owner: &'a [u8],
    pub(crate) protected: bool,
    pub(crate) count: u16,
    entries: &'a [u8],
}

impl<'a> Dacl<'a> {
    pub(crate) fn read(bytes: &'a [u8]) -> Option<Self> {
        let header = bytes.get(..DESCRIPTOR_BYTES)?;
        let control = word(header, 2)?;
        if header[0] != 1 || control & REQUIRED_CONTROL != REQUIRED_CONTROL {
            return None;
        }
        let owner_at = descriptor_offset(header, 4)?;
        let acl_at = descriptor_offset(header, 16)?;
        let owner = sid_record(bytes.get(owner_at..)?)?;
        let tail = bytes.get(acl_at..)?;
        let acl = tail.get(..usize::from(word(tail, 2)?))?;
        // Both supported ACL revisions permit basic allow/deny ACEs.
        if !matches!(acl.first()?, 2 | 4)
            || (owner_at < acl_at + acl.len() && acl_at < owner_at + owner.len())
        {
            return None;
        }
        Some(Self {
            owner,
            protected: control & DACL_PROTECTED != 0,
            count: word(acl, 4)?,
            entries: acl.get(DACL_HEADER_BYTES..)?,
        })
    }

    pub(crate) fn all(&self, mut keep: impl FnMut(Ace<'a>) -> bool) -> bool {
        let mut rest = self.entries;
        // Remaining bytes after the last declared ACE are allocated slack,
        // not another ACE. Every declared entry must be valid.
        (0..self.count).all(|_| Ace::take(&mut rest).is_some_and(&mut keep))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_sid_extent_must_be_inside_the_actual_returned_buffer() {
        let mut record = [0; 40];
        record[16..28].copy_from_slice(&[1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0]);
        assert_eq!(token_sid_range(&record[..28], 116, 100, 16), Some(16..28));
        assert_eq!(token_sid_range(&record[..27], 116, 100, 16), None);
        for address in [0, 99, 100, 104, 112, 115, 117, 128, 140, usize::MAX] {
            assert_eq!(token_sid_range(&record, address, 100, 16), None);
        }
        record[17] = 16;
        assert_eq!(token_sid_range(&record, 116, 100, 16), None);
    }
}
