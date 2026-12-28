use super::*;
use std::io::Cursor;

fn fixture() -> (Pins, VerifiedCatalog, Vec<PackageReview>, Changes) {
    let p = pins().unwrap();
    let roster = expected(&p).unwrap();
    let signed_rows=roster.iter().map(|pin|{
        let raw=format!("Package: {}\nVersion: {}\nArchitecture: {}\nFilename: {}\nSHA256: {}\nSize: {}\nInstalled-Size: {}\nDepends: libc6\n",pin.name,pin.version,pin.architecture,pin.filename,pin.sha256,pin.download_bytes,pin.installed_kib);
        (pin.name.clone(),records(&raw).unwrap().remove(0))
    }).collect();
    let vendor_names = roster.iter().map(|p| p.name.clone()).collect();
    let catalog = VerifiedCatalog {
        pins: roster,
        vendor_names,
        signed_rows,
    };
    let (rows, legacy) = compare(&catalog.pins, &[]);
    assert!(legacy.is_empty());
    let changes = Changes {
        amd: catalog.vendor_names.clone(),
        additional: Vec::new(),
    };
    (p, catalog, rows, changes)
}
pub(super) fn prepare_fixture() -> ExpectedInstallPlan {
    let (p, catalog, rows, changes) = fixture();
    prepare(
        &p,
        &catalog,
        &rows,
        &changes,
        &"a".repeat(64),
        &"b".repeat(64),
        &None,
    )
    .unwrap()
}
#[test]
fn exact_canonical_constraint_not_bearer_or_mutable_json() {
    let plan = prepare_fixture();
    let bytes = plan.canonical_bytes().unwrap();
    assert_eq!(plan.matches_fresh_constraint(&bytes), Ok(()));
    assert_eq!(plan.sha256().unwrap(), digest(&bytes));
    let cancel = AtomicBool::new(false);
    assert!(!Review::new().installation_authorized);
    let text = String::from_utf8(bytes.clone()).unwrap();
    // Canonical syntax is part of the constraint. No duplicate/unknown field
    // behavior or alternate encoding may widen an approved transaction.
    for wrong in [
        text.replacen("\"schema\":2", "\"schema\":2,\"schema\":2", 1),
        text.replacen("\"schema\":2", "\"schema\":2,\"arbitraryInstall\":true", 1),
        text.replacen("\"schema\":2", "\"schema\": 2", 1),
        text.trim_end().to_owned(),
        text.replace(&"a".repeat(64), &"c".repeat(64)),
        text.replace(&"b".repeat(64), &"d".repeat(64)),
        text.replace("alreadyRecorded", "install"),
        text.replace("rocm-core-rpath7.2.1", "other-package"),
        "x".repeat(MAX_CONSTRAINT + 1),
    ] {
        if wrong != text {
            assert_eq!(
                plan.matches_fresh_constraint(wrong.as_bytes()),
                Err(ConstraintError::ChangedOrMalformed)
            );
        }
    }
    let mut wire = plan.0.clone();
    wire.packages.swap(0, 1);
    assert_eq!(
        plan.matches_fresh_constraint(&encode(&wire).unwrap()),
        Err(ConstraintError::ChangedOrMalformed)
    );
    assert_eq!(
        plan.verify_package_body("other", Cursor::new(b"nothing"), &cancel),
        Err(ConstraintError::NotApprovedAddition)
    );
}
#[test]
fn complete_roster_and_exact_signed_metadata_or_no_constraint() {
    let (p, mut cat, mut rows, mut change) = fixture();
    let release = "a".repeat(64);
    let status = "b".repeat(64);
    let baseline = prepare(&p, &cat, &rows, &change, &release, &status, &None).unwrap();
    // A missing state file and a present empty one are distinct approval
    // identities even if both contain no auto/manual package records.
    let present_empty = prepare(
        &p,
        &cat,
        &rows,
        &change,
        &release,
        &status,
        &Some(digest(b"")),
    )
    .unwrap();
    assert_eq!(
        present_empty.matches_fresh_constraint(&baseline.canonical_bytes().unwrap()),
        Err(ConstraintError::ChangedOrMalformed)
    );
    let stale = baseline.canonical_bytes().unwrap();
    let old = String::from_utf8(stale)
        .unwrap()
        .replace("\"schema\":2", "\"schema\":1");
    assert_eq!(
        baseline.matches_fresh_constraint(old.as_bytes()),
        Err(ConstraintError::ChangedOrMalformed)
    );

    // Duplicate package, altered metadata, unapproved addition/removal, or
    // mismatch in recorded config state must not become an install plan.
    rows.push(rows[0].clone());
    assert!(prepare(&p, &cat, &rows, &change, &release, &status, &None).is_err());
    rows.pop();
    change.additional.push(UnreviewedAddition {
        name: "libexample".into(),
        version: "1".into(),
        architecture: "amd64".into(),
    });
    assert!(prepare(&p, &cat, &rows, &change, &release, &status, &None).is_err());
    change.additional.clear();
    let name = rows[0].pin.name.clone();
    change.amd.remove(&name);
    assert!(prepare(&p, &cat, &rows, &change, &release, &status, &None).is_err());
    rows[0].existing = ExistingState::ExactPackage;
    assert!(prepare(&p, &cat, &rows, &change, &release, &status, &None).is_err());
    let pin = rows[0].pin.clone();
    rows[0].observed.push(ObservedPackage {
        name: name.clone(),
        architecture: "amd64".into(),
        version: pin.version.clone(),
        configured: true,
    });
    let current = prepare(&p, &cat, &rows, &change, &release, &status, &None).unwrap();
    assert_eq!(
        current.matches_fresh_constraint(&baseline.canonical_bytes().unwrap()),
        Err(ConstraintError::ChangedOrMalformed)
    );
    assert_eq!(
        current.verify_package_body(&name, Cursor::new(b"nothing"), &AtomicBool::new(false)),
        Err(ConstraintError::NotApprovedAddition)
    );
    let before = current.canonical_bytes().unwrap();
    cat.signed_rows
        .get_mut(&name)
        .unwrap()
        .insert("depends".into(), "changed".into());
    let changed = prepare(&p, &cat, &rows, &change, &release, &status, &None).unwrap();
    assert_eq!(
        changed.matches_fresh_constraint(&before),
        Err(ConstraintError::ChangedOrMalformed)
    );
    cat.signed_rows
        .get_mut(&name)
        .unwrap()
        .insert("sha256".into(), "f".repeat(64));
    assert!(prepare(&p, &cat, &rows, &change, &release, &status, &None).is_err());
}
#[test]
fn bounded_stream_exact_length_byte_changes_and_cancel() {
    let cancel = AtomicBool::new(false);
    let body = vec![42u8; 65537];
    assert_eq!(
        hash_exact(&body[..], body.len() as u64, &cancel).unwrap(),
        digest(&body)
    );
    assert_eq!(
        hash_exact(&body[..], body.len() as u64 - 1, &cancel),
        Err(ConstraintError::BodyMismatch)
    );
    assert_eq!(
        hash_exact(&body[..], body.len() as u64 + 1, &cancel),
        Err(ConstraintError::BodyMismatch)
    );
    struct OverRead {
        seen: u64,
    }
    impl Read for OverRead {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.seen += 1;
            Ok(buf.len() + 1)
        }
    }
    assert_eq!(
        hash_exact(OverRead { seen: 0 }, 1, &cancel),
        Err(ConstraintError::BodyMismatch)
    );
    struct CancelDuring<'a>(&'a AtomicBool);
    impl Read for CancelDuring<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            buf[0] = 42;
            self.0.store(true, Ordering::Release);
            Ok(1)
        }
    }
    assert_eq!(
        hash_exact(CancelDuring(&cancel), 1, &cancel),
        Err(ConstraintError::Canceled)
    );
    assert_eq!(
        hash_exact(&body[..], body.len() as u64, &cancel),
        Err(ConstraintError::Canceled)
    );
}
#[test]
fn native_constraint_does_not_admit_canceled_or_unsupported_host() {
    let stopped = review_install_constraint(&AtomicBool::new(true));
    assert_eq!(stopped.review.state, ReviewState::Canceled);
    assert!(!stopped.review.installation_authorized);
    assert!(stopped.constraint.is_none());
    if host_admitted().is_err() {
        let denied = review_install_constraint(&AtomicBool::new(false));
        assert!(denied.constraint.is_none());
        assert!(!denied.review.installation_authorized);
        assert!(matches!(
            denied.review.state,
            ReviewState::UnsupportedHost | ReviewState::HostEvidenceUnavailable
        ));
    }
}
