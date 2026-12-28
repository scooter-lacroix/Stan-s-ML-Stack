use super::*;
use std::{
    os::unix::fs::symlink,
    sync::{Arc, Barrier},
    thread,
};

#[test]
fn stop_vs_commit_admission_atomic_and_irreversible_after_admit() {
    for _ in 0..100 {
        let gate = Arc::new(CommitGate::new());
        let barrier = Arc::new(Barrier::new(2));
        let worker = thread::spawn({
            let gate = Arc::clone(&gate);
            let barrier = Arc::clone(&barrier);
            move || {
                barrier.wait();
                gate.try_admit()
            }
        });
        barrier.wait();
        let stopped = gate.request_stop();
        let admitted = worker.join().unwrap();
        assert_eq!(admitted, stopped == StopDisposition::AlreadyAdmitted);
        assert_eq!(gate.stop_requested(), !admitted);
        assert!(!gate.try_admit());
        assert_eq!(gate.request_stop(), stopped);
    }
}
fn one_body_plan(
    p: &Pins,
    catalog: &VerifiedCatalog,
    release: &str,
    extended: Option<String>,
) -> ExpectedInstallPlan {
    let (mut rows, legacy) = compare(&catalog.pins, &[]);
    assert!(legacy.is_empty());
    let mut amd = BTreeSet::new();
    for row in &mut rows {
        if row.pin.name == "rocm-core-rpath7.2.1" {
            amd.insert(row.pin.name.clone());
        } else {
            row.existing = ExistingState::ExactPackage;
            row.observed = vec![ObservedPackage {
                name: row.pin.name.clone(),
                architecture: "amd64".into(),
                version: row.pin.version.clone(),
                configured: true,
            }];
        }
    }
    assert_eq!(amd.len(), 1);
    prepare(
        p,
        catalog,
        &rows,
        &Changes {
            amd,
            additional: Vec::new(),
        },
        release,
        &"b".repeat(64),
        &extended,
    )
    .unwrap()
}
/// Use the actual authenticated AMD catalog, actual signed body and only a
/// synthetic already-recorded roster. No package extraction or execution.
pub(in crate::rocm_dependency_plan) fn actual_body_custody_fixture(
    p: &Pins,
    catalog: &VerifiedCatalog,
    release: &str,
    body: &Path,
) {
    let before = fs::read(body).unwrap();
    assert_eq!(before.len(), 29_140);
    let plan = one_body_plan(p, catalog, release, Some("c".repeat(64)));
    let other = one_body_plan(p, catalog, release, Some("d".repeat(64)));
    assert_eq!(
        other.matches_fresh_constraint(&plan.canonical_bytes().unwrap()),
        Err(ConstraintError::ChangedOrMalformed)
    );
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let path = root.join("rocm-core-rpath7.2.1_7.2.1.70201-81~24.04_amd64.deb");
    let cancel = AtomicBool::new(false);
    let uid = unsafe { libc::getuid() };
    let name = "rocm-core-rpath7.2.1";
    let write = || fs::write(&path, &before).unwrap();
    let hold = || plan.hold_body_at(name, &root, &path, uid, false, &cancel);
    write();
    let mut held = hold().unwrap();
    assert_eq!(
        held.witness().sha256(),
        "d25ef0c49da9af08fb5b3d9c05ea16369a62ddb54428cdc3518c078474d45d1a"
    );
    assert_eq!(held.witness().bytes(), 29_140);
    held.revalidate(&cancel).unwrap();
    assert!(plan
        .hold_body_at("hipblas-rpath7.2.1", &root, &path, uid, false, &cancel)
        .is_err());
    assert!(plan
        .hold_body_at(name, &root, &root.join("other.deb"), uid, false, &cancel)
        .is_err());
    assert!(
        other.assemble_held_bodies(vec![held]).is_err(),
        "cannot reuse body custody across review SHA"
    );
    assert!(plan.assemble_held_bodies(Vec::new()).is_err());
    let body_a = hold().unwrap();
    let body_b = hold().unwrap();
    assert!(
        plan.assemble_held_bodies(vec![body_a, body_b]).is_err(),
        "duplicate must fail"
    );
    let mut held = hold().unwrap();
    let moved = root.join("old.deb");
    fs::rename(&path, &moved).unwrap();
    write();
    assert!(
        held.revalidate(&cancel).is_err(),
        "same exact body new inode"
    );
    drop(held);
    fs::remove_file(&moved).unwrap();
    let mut held = hold().unwrap();
    let mut changed = before.clone();
    changed[10] ^= 1;
    fs::write(&path, &changed).unwrap();
    assert!(
        held.revalidate(&cancel).is_err(),
        "same-length changed body"
    );
    // Model the filesystem timestamp-coalescence case explicitly: even
    // when metadata equals the pinned stamp, the full held body rehash
    // must reject the modified bytes (witness SHA remains unchanged).
    held.identity = file_identity(&held.file.metadata().unwrap());
    assert_eq!(held.revalidate(&cancel), Err(ConstraintError::BodyMismatch));

    drop(held);
    assert!(hold().is_err(), "body wrong SHA");
    fs::write(&path, &before[..before.len() - 1]).unwrap();
    assert!(hold().is_err(), "short");
    let mut longer = before.clone();
    longer.push(0);
    fs::write(&path, &longer).unwrap();
    assert!(hold().is_err(), "large");
    fs::remove_file(&path).unwrap();
    symlink(body, &path).unwrap();
    assert!(hold().is_err(), "symlink");
    fs::remove_file(&path).unwrap();
    let fifo = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    assert!(hold().is_err(), "FIFO");
    fs::remove_file(&path).unwrap();
    write();
    fs::hard_link(&path, &moved).unwrap();
    assert!(hold().is_err(), "hardlink");
    fs::remove_file(&moved).unwrap();
    let body = hold().unwrap();
    let gate = CommitGate::new();
    assert_eq!(gate.request_stop(), StopDisposition::StoppedBeforeAdmission);
    let set = plan.assemble_held_bodies(vec![body]).unwrap();
    assert_eq!(
        set.admit(&plan, &gate, |_| panic!("no callback after Stop"))
            .unwrap_err(),
        ConstraintError::Canceled
    );
    let body = hold().unwrap();
    let set = plan.assemble_held_bodies(vec![body]).unwrap();
    let gate = CommitGate::new();
    assert!(
        set.admit(&plan, &gate, |_| {
            fs::write(&path, &changed).unwrap();
            true
        })
        .is_err(),
        "postreview body mutation"
    );
    assert_eq!(gate.request_stop(), StopDisposition::StoppedBeforeAdmission);
    write();
    let body = hold().unwrap();
    let set = plan.assemble_held_bodies(vec![body]).unwrap();
    let gate = CommitGate::new();
    let admitted = set.admit(&plan, &gate, |_| true).unwrap();
    assert_eq!(admitted.len(), 1);
    assert_eq!(gate.request_stop(), StopDisposition::AlreadyAdmitted);
    drop(admitted);
    assert_eq!(fs::read(&path).unwrap(), before);
    eprintln!("actual approved body custody {} bytes; inode/length/SHA/path/Cancel negatives, exact review-bound admission; no package mutation",before.len());
}
