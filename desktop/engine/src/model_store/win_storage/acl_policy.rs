//! Membership policy for the model store, not a reimplementation of Windows
//! AccessCheck. The operating system still decides the caller's actual rights.
use crate::windows_acl::record::{AceKind, Dacl};

const LOCAL_SYSTEM: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0];
const ADMINISTRATORS: [u8; 16] = [1, 2, 0, 0, 0, 0, 0, 5, 32, 0, 0, 0, 32, 2, 0, 0];
// FILE_ALL_ACCESS is the complete standard/specific file-rights mask.
// Allow the SDK's four GENERIC_* bits and ACCESS_SYSTEM_SECURITY too. A
// reserved bit is not treated as a known file permission.
const FILE_ALL_ACCESS: u32 = 0x001f01ff;
const GENERIC_RIGHTS: u32 = 0xf0000000;
const ACCESS_SYSTEM_SECURITY: u32 = 0x01000000;
const FILE_RIGHTS: u32 = FILE_ALL_ACCESS | GENERIC_RIGHTS | ACCESS_SYSTEM_SECURITY;
const MAX_MODEL_ACES: u16 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rejection {
    UnreadableAcl,
    DifferentOwner,
    OutsideGrant,
    NoGrant,
}

pub(super) fn verify(descriptor: &[u8], user: &[u8]) -> Result<(), Rejection> {
    let dacl = Dacl::read(descriptor).ok_or(Rejection::UnreadableAcl)?;
    if dacl.owner != user {
        return Err(Rejection::DifferentOwner);
    }
    if !(1..=MAX_MODEL_ACES).contains(&dacl.count) {
        return Err(Rejection::UnreadableAcl);
    }
    let mut has_grant = false;
    let mut invalid = Rejection::UnreadableAcl;
    if !dacl.all(|ace| {
        if ace.mask & !FILE_RIGHTS != 0 {
            return false;
        }
        if ace.kind == AceKind::Deny {
            return true;
        }
        let trusted =
            ace.trustee == user || ace.trustee == LOCAL_SYSTEM || ace.trustee == ADMINISTRATORS;
        // Never use a deny (or its position) to justify an outside grant.
        if !trusted {
            invalid = Rejection::OutsideGrant;
            return false;
        }
        has_grant |= ace.mask != 0;
        true
    }) {
        return Err(invalid);
    }
    has_grant.then_some(()).ok_or(Rejection::NoGrant)
}

#[cfg(test)]
mod tests {
    use super::*;

    const USER: &[u8] = &[1, 1, 0, 0, 0, 0, 0, 5, 27, 0, 0, 0];
    const EVERYONE: &[u8] = &[1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    const CREATOR_OWNER: &[u8] = &[1, 1, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0];
    const USERS: &[u8] = &[1, 2, 0, 0, 0, 0, 0, 5, 32, 0, 0, 0, 33, 2, 0, 0];

    fn matches(descriptor: &[u8], user: &[u8]) -> bool {
        verify(descriptor, user).is_ok()
    }

    type TestAce<'a> = (u8, u8, u32, &'a [u8]);

    fn descriptor(aces: &[TestAce<'_>]) -> Vec<u8> {
        for_owner(USER, aces)
    }

    fn for_owner(owner: &[u8], aces: &[TestAce<'_>]) -> Vec<u8> {
        let mut bytes = vec![0; 20];
        bytes[0] = 1;
        bytes[2..4].copy_from_slice(&0x8004u16.to_le_bytes());
        bytes[4..8].copy_from_slice(&20u32.to_le_bytes());
        bytes[16..20].copy_from_slice(&(20 + owner.len() as u32).to_le_bytes());
        bytes.extend_from_slice(owner);
        let acl_at = bytes.len();
        bytes.extend_from_slice(&[2, 0, 0, 0]);
        bytes.extend_from_slice(&(aces.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&[0, 0]);
        for (kind, flags, mask, sid) in aces {
            bytes.extend_from_slice(&[*kind, *flags]);
            bytes.extend_from_slice(&((8 + sid.len()) as u16).to_le_bytes());
            bytes.extend_from_slice(&mask.to_le_bytes());
            bytes.extend_from_slice(sid);
        }
        let size = (bytes.len() - acl_at) as u16;
        bytes[acl_at + 2..acl_at + 4].copy_from_slice(&size.to_le_bytes());
        bytes
    }

    #[test]
    fn profile_defaults_and_valid_denies_do_not_require_a_protected_dacl() {
        // The ordinary inherited full-access pattern in a user profile.
        let mut entries = vec![
            (0, 0x13, FILE_ALL_ACCESS, USER),
            (0, 0x13, FILE_ALL_ACCESS, LOCAL_SYSTEM.as_slice()),
            (0, 0x13, FILE_ALL_ACCESS, ADMINISTRATORS.as_slice()),
        ];
        assert!(matches(&descriptor(&entries), USER));
        // Deny changes neither membership nor the safety of trusted grants;
        // the OS still decides whether a concrete open is permitted.
        entries.insert(0, (1, 0, 0x10000, EVERYONE));
        assert!(matches(&descriptor(&entries), USER));
        entries.reverse();
        assert!(matches(&descriptor(&entries), USER));
        assert!(!matches(&descriptor(&entries), EVERYONE));
    }

    #[test]
    fn administrators_are_not_the_current_owner_even_with_a_user_only_grant() {
        let entries = [(0, 0x03, FILE_ALL_ACCESS, USER)];
        assert_eq!(
            verify(&for_owner(&ADMINISTRATORS, &entries), USER),
            Err(Rejection::DifferentOwner)
        );
        assert_eq!(verify(&descriptor(&entries), USER), Ok(()));
    }

    #[test]
    fn no_unknown_principal_or_acl_order_can_broaden_access() {
        for trustee in [EVERYONE, CREATOR_OWNER, USERS] {
            for mask in [
                0x00000001, 0x00000040, 0x00010000, 0x00040000, 0x00080000, 0x10000000, 0x40000000,
            ] {
                let mut entries = [
                    (0, 0x13, FILE_ALL_ACCESS, USER),
                    (1, 0, FILE_RIGHTS, trustee),
                    (0, 0x0b, mask, trustee),
                ];
                assert!(!matches(&descriptor(&entries), USER));
                entries.reverse();
                assert!(!matches(&descriptor(&entries), USER));
            }
        }
        assert!(!matches(
            &descriptor(&[(1, 0, FILE_ALL_ACCESS, EVERYONE)]),
            USER
        ));
        assert!(!matches(&descriptor(&[(0, 0, 0, USER)]), USER));
        assert!(!matches(
            &descriptor(&[(0, 0, FILE_ALL_ACCESS, USER); 17]),
            USER
        ));
        assert!(matches(&descriptor(&[(0, 0, FILE_RIGHTS, USER)]), USER));
    }

    #[test]
    fn unknown_ace_types_flags_masks_and_all_short_records_fail_closed() {
        let good = descriptor(&[(0, 0x13, FILE_ALL_ACCESS, USER)]);
        for limit in 0..good.len() {
            assert!(!matches(&good[..limit], USER));
        }
        for (at, value) in [
            (2, 0),
            (16, 0),
            (16, 33),
            (36, 0),
            (36, 2),
            (40, 2),
            (40, 5),
            (40, 9),
            (41, 0x20),
            (42, 19),
            (42, 21),
            (46, 0x3f),
            (47, 0x02),
            (49, 16),
            (56, 44),
        ] {
            let mut bad = good.clone();
            bad[at] = value;
            assert!(!matches(&bad, USER), "changed {at} to {value}");
        }
    }
}
