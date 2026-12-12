//! Exact freshly-created staging ACL, stricter than the inherited Models store.
use crate::windows_acl::record::{AceKind, Dacl};

pub(super) fn matches(
    descriptor: &[u8],
    expected_sid: &[u8],
    ace_flags: u8,
    access_mask: u32,
) -> bool {
    Dacl::read(descriptor).is_some_and(|dacl| {
        dacl.owner == expected_sid
            && dacl.protected
            && dacl.count == 1
            && dacl.all(|ace| {
                ace.kind == AceKind::Allow
                    && ace.flags == ace_flags
                    && ace.mask == access_mask
                    && ace.trustee == expected_sid
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const DESCRIPTOR_REVISION: u8 = 1;
    const REQUIRED_CONTROL: u16 = 0x9004;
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
