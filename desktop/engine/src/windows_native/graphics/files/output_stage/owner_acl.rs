//! Validate only the owner-only descriptor that this application creates.
//! MS-DTYP §§2.4.2–2.4.6: GetKernelObjectSecurity returns contiguous,
//! self-relative bytes; no value read from that record becomes a pointer.

const DESCRIPTOR_BYTES: usize = 20;
const ACL_BYTES: usize = 8;
const ALLOW_ACE_PREFIX_BYTES: usize = 8;
const SID_PREFIX_BYTES: usize = 8;
const DESCRIPTOR_REVISION: u8 = 1;
const SID_REVISION: u8 = 1;
const MAX_SID_SUB_AUTHORITIES: u8 = 15;
const DACL_PRESENT: u16 = 0x0004;
const DACL_PROTECTED: u16 = 0x1000;
const SELF_RELATIVE: u16 = 0x8000;
const REQUIRED_CONTROL: u16 = DACL_PRESENT | DACL_PROTECTED | SELF_RELATIVE;
const ACCESS_ALLOWED_ACE_TYPE: u8 = 0;

fn word(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn dword(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

pub(super) fn sid_record(bytes: &[u8]) -> Option<&[u8]> {
    let (&revision, &count) = (bytes.first()?, bytes.get(1)?);
    if revision != SID_REVISION || count > MAX_SID_SUB_AUTHORITIES {
        return None;
    }
    bytes.get(..SID_PREFIX_BYTES + usize::from(count) * 4)
}

fn descriptor_offset(header: &[u8], field: usize) -> Option<usize> {
    let at = dword(header, field)? as usize;
    (at >= DESCRIPTOR_BYTES && at.is_multiple_of(4)).then_some(at)
}

pub(super) fn matches(
    descriptor: &[u8],
    expected_sid: &[u8],
    ace_flags: u8,
    access_mask: u32,
) -> bool {
    validate(descriptor, expected_sid, ace_flags, access_mask).is_some()
}

fn validate(descriptor: &[u8], expected_sid: &[u8], ace_flags: u8, access_mask: u32) -> Option<()> {
    let header = descriptor.get(..DESCRIPTOR_BYTES)?;
    if header[0] != DESCRIPTOR_REVISION || word(header, 2)? & REQUIRED_CONTROL != REQUIRED_CONTROL {
        return None;
    }
    let owner_at = descriptor_offset(header, 4)?;
    let acl_at = descriptor_offset(header, 16)?;
    let owner = sid_record(descriptor.get(owner_at..)?)?;
    let acl_tail = descriptor.get(acl_at..)?;
    let acl = acl_tail.get(..usize::from(word(acl_tail, 2)?))?;
    // ACL_REVISION and ACL_REVISION_DS both permit an ACCESS_ALLOWED_ACE.
    // Space allocated to the ACL after the counted ACE is not an entry.
    if owner != expected_sid
        || !(matches!(acl.first()?, 2 | 4) && word(acl, 4)? == 1)
        || (owner_at < acl_at + acl.len() && acl_at < owner_at + owner.len())
    {
        return None;
    }
    let ace_tail = acl.get(ACL_BYTES..)?;
    let ace = ace_tail.get(..usize::from(word(ace_tail, 2)?))?;
    if *ace.first()? != ACCESS_ALLOWED_ACE_TYPE
        || *ace.get(1)? != ace_flags
        || dword(ace, 4)? != access_mask
        || ace.get(ALLOW_ACE_PREFIX_BYTES..)? != expected_sid
    {
        return None;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWNER: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0];
    const FLAGS: u8 = 0x03;
    const MASK: u32 = 0x001f01ff;

    fn descriptor(acl_offset: u32, owner_offset: u32) -> Vec<u8> {
        let mut bytes = vec![0; 64];
        bytes[0] = DESCRIPTOR_REVISION;
        bytes[2..4].copy_from_slice(&REQUIRED_CONTROL.to_le_bytes());
        bytes[4..8].copy_from_slice(&owner_offset.to_le_bytes());
        bytes[16..20].copy_from_slice(&acl_offset.to_le_bytes());
        let owner = owner_offset as usize;
        bytes[owner..owner + OWNER.len()].copy_from_slice(&OWNER);
        let acl = acl_offset as usize;
        bytes[acl] = 2;
        bytes[acl + 2..acl + 4].copy_from_slice(&28u16.to_le_bytes());
        bytes[acl + 4..acl + 6].copy_from_slice(&1u16.to_le_bytes());
        bytes[acl + 9] = FLAGS;
        bytes[acl + 10..acl + 12].copy_from_slice(&20u16.to_le_bytes());
        bytes[acl + 12..acl + 16].copy_from_slice(&MASK.to_le_bytes());
        bytes[acl + 16..acl + 28].copy_from_slice(&OWNER);
        bytes
    }

    #[test]
    fn accepts_the_exact_owner_in_either_documented_field_order() {
        for (acl, owner) in [(20, 48), (32, 20)] {
            assert!(matches(&descriptor(acl, owner), &OWNER, FLAGS, MASK));
        }
        let mut bytes = descriptor(32, 20);
        bytes[34] = 32; // Four unused bytes inside the allocated ACL.
        assert!(matches(&bytes, &OWNER, FLAGS, MASK));
    }

    #[test]
    fn rejects_truncated_offsets_and_any_departure_from_the_exact_acl_policy() {
        let good = descriptor(32, 20);
        for n in 0..60 {
            assert!(!matches(&good[..n], &OWNER, FLAGS, MASK));
        }
        let changes = [
            (0, 2),     // descriptor revision
            (2, 0),     // DACL not present
            (3, 0x80),  // not DACL-protected
            (3, 0x10),  // not self-relative
            (4, 0),     // absent owner
            (4, 21),    // unaligned owner
            (4, 48),    // owner record overlaps the acl
            (7, 0xff),  // owner out of range
            (16, 0),    // null DACL
            (16, 33),   // unaligned DACL
            (19, 0xff), // DACL out of range
            (20, 2),    // unknown owner SID format
            (21, 16),   // too many SID subauthorities
            (28, 19),   // wrong owner SID
            (32, 0),    // wrong ACL revision
            (34, 27),   // ACE exceeds declared ACL
            (34, 33),   // ACL exceeds actual record
            (36, 0),    // no entries
            (36, 2),    // extra entry
            (40, 1),    // not access-allowed type
            (41, 1),    // missing inheritance
            (42, 12),   // truncated ACE
            (44, 0),    // wrong access mask
            (56, 19),   // wrong trustee SID
        ];
        for (byte, value) in changes {
            let mut bad = good.clone();
            bad[byte] = value;
            assert!(!matches(&bad, &OWNER, FLAGS, MASK), "changed byte {byte}");
        }
    }
}
