use super::*;
use crate::training_dataset::Selection;
use std::{
    fs,
    os::unix::fs::{symlink, PermissionsExt},
};
fn dir(parent: &Path, name: &str) -> PathBuf {
    let path = parent.join(name);
    fs::create_dir(&path).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
    path
}
fn verified() -> VerifiedTrainingInputs {
    VerifiedTrainingInputs {
        python: PathBuf::from("/native/python"),
        python_sha256: "a".repeat(64),
    }
}
fn dataset(parent: &Path, name: &str, bytes: &[u8]) -> StagedDataset {
    let path = parent.join(name);
    fs::write(&path, bytes).unwrap();
    Selection::from_native_selection(&path)
        .unwrap()
        .validate(|| false)
        .unwrap()
        .stage_for_training(|| false)
        .unwrap()
}
fn request(input: &VerifiedTrainingInputs, data: &StagedDataset) -> TrainingJobRequest {
    TrainingJobRequest::new(input, data, 2, &"1".repeat(32), &"2".repeat(32), None).unwrap()
}
#[test]
fn embedded_exact_closure_and_wire_schema() {
    let lock = runtime_lock().unwrap();
    assert_eq!(lock.wheels.len(), 41);
    assert_eq!(lock.model_assets.len(), 8);
    assert_eq!(lock.wheels.iter().map(|w| w.size).sum::<u64>(), 263444416);
    let t = tempfile::tempdir().unwrap();
    let d = dataset(
        t.path(),
        "rows",
        b"{\"text\":\"one\"}\n{\"text\":\"two\"}\n",
    );
    let r = request(&verified(), &d);
    let value = serde_json::to_value(&r).unwrap();
    assert_eq!(value["schema"], JOB_SCHEMA);
    assert_eq!(value["identity"]["runtimeLockSha256"], LOCK_SHA256);
    assert_eq!(
        value["identity"]["dataset"]["sha256"],
        d.manifest().sha256()
    );
    assert_eq!(value["identity"]["settings"]["lr"].as_f64(), Some(0.0001));
    assert!(value["resume"].is_null());
    assert_eq!(
        r.identity().sha256().unwrap(),
        "d403fdaeb1bd1cc75b95f283240f6f7354537fd17567e0a43f4cf50b3de3eace"
    );
    let out = dir(t.path(), "attempt");
    r.write(&out).unwrap();
    assert!(r.write(&out).is_err());
    assert!(
        TrainingJobRequest::new(&verified(), &d, 3, &"1".repeat(32), &"2".repeat(32), None)
            .is_err()
    );
    assert!(
        TrainingJobRequest::new(&verified(), &d, 2, &"1".repeat(32), &"1".repeat(32), None)
            .is_err()
    );
}
#[test]
fn exact_file_copy_refuses_link_wrong_digest_replacement_existing_and_cancel() {
    let t = tempfile::tempdir().unwrap();
    let src = dir(t.path(), "source");
    let dst = dir(t.path(), "destination");
    let source = open_dir(&src).unwrap();
    let dest = open_dir(&dst).unwrap();
    fs::write(src.join("good"), b"exact").unwrap();
    copy_verified(&source, &dest, "good", 5, &digest(b"exact"), &mut || false).unwrap();
    assert_eq!(fs::read(dst.join("good")).unwrap(), b"exact");
    assert!(copy_verified(&source, &dest, "good", 5, &digest(b"exact"), &mut || false).is_err());
    let fifo = src.join("fifo");
    let fifo_name = cstr(fifo.as_os_str()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(fifo_name.as_ptr(), 0o600) }, 0);
    assert_eq!(regular(&source, "fifo").unwrap_err(), E::UnsafePath);
    symlink(src.join("good"), src.join("link")).unwrap();
    assert!(copy_verified(&source, &dest, "link", 5, &digest(b"exact"), &mut || false).is_err());
    fs::hard_link(src.join("good"), src.join("hard")).unwrap();
    assert!(regular(&source, "hard").is_err());
    fs::remove_file(src.join("hard")).unwrap();
    fs::write(src.join("other"), b"wrong").unwrap();
    assert_eq!(
        copy_verified(&source, &dest, "other", 5, &digest(b"exact"), &mut || false).unwrap_err(),
        E::Changed
    );
    fs::write(src.join("cancel"), b"exact").unwrap();
    assert_eq!(
        copy_verified(&source, &dest, "cancel", 5, &digest(b"exact"), &mut || true).unwrap_err(),
        E::Canceled
    );
    let p = src.join("good");
    let mut calls = 0;
    let actual = stream(regular(&source, "good").unwrap(), 5, None, &mut || {
        calls += 1;
        if calls == 2 {
            fs::write(&p, b"other").unwrap();
        }
        false
    });
    assert_eq!(actual.unwrap_err(), E::Changed);
    symlink(&src, t.path().join("aliased")).unwrap();
    assert!(open_dir(&t.path().join("aliased")).is_err());
}
fn checkpoint(
    parent: &Path,
    r: &TrainingJobRequest,
    step: u32,
    name: &str,
) -> (PathBuf, String, CheckpointReceipt) {
    let path = dir(parent, name);
    let state = b"fixture safe tensor bytes";
    fs::write(path.join("state.safetensors"), state).unwrap();
    let receipt = CheckpointReceipt {
        schema: CHECKPOINT_SCHEMA.into(),
        job_id: r.job_id.clone(),
        producer_attempt_id: r.attempt_id.clone(),
        identity: r.identity.clone(),
        step,
        next_row: step,
        base_sha256: BASE_SHA256.into(),
        state_sha256: digest(state),
        state_bytes: state.len() as u64,
    };
    let bytes = serde_json::to_vec(&receipt).unwrap();
    fs::write(path.join("receipt.json"), &bytes).unwrap();
    (path, digest(&bytes), receipt)
}
#[test]
fn checkpoint_resume_requires_fresh_same_bytes_and_exact_identity() {
    let t = tempfile::tempdir().unwrap();
    let data = dataset(
        t.path(),
        "rows",
        b"{\"text\":\"one\"}\n{\"text\":\"two\"}\n",
    );
    let input = verified();
    let r = request(&input, &data);
    let (path, sha, _) = checkpoint(t.path(), &r, 1, "checkpoint");
    let saved = verify_checkpoint(&path, &r, 1, &sha, || false).unwrap();
    let m = fs::metadata(&path).unwrap();
    assert_eq!(saved.directory_identity().unwrap(), (m.dev(), m.ino()));
    let parked = t.path().join("checkpoint-parked");
    fs::rename(&path, &parked).unwrap();
    fs::create_dir(&path).unwrap();
    let substitute = fs::metadata(&path).unwrap();
    assert_ne!(
        saved.directory_identity().unwrap(),
        (substitute.dev(), substitute.ino())
    );
    fs::remove_dir(&path).unwrap();
    fs::rename(parked, &path).unwrap();
    // Explicit reselection of exactly identical content is allowed, independent of pathname.
    let same = dataset(
        t.path(),
        "reselected",
        b"{\"text\":\"one\"}\n{\"text\":\"two\"}\n",
    );
    let next = TrainingJobRequest::new(&input, &same, 2, r.job_id(), &"3".repeat(32), Some(&saved))
        .unwrap();
    assert_eq!(next.resumed_step(), 1);
    assert_eq!(
        next.resume.as_ref().unwrap().producer_attempt_id,
        r.attempt_id()
    );
    assert!(
        TrainingJobRequest::new(&input, &same, 2, r.job_id(), r.attempt_id(), Some(&saved))
            .is_err()
    );
    assert!(verify_checkpoint(&path, &next, 1, &sha, || false).is_err());
    let attempt = dir(t.path(), "new-attempt");
    saved.stage_resume(&attempt, &next, || false).unwrap();
    assert_eq!(
        fs::read(attempt.join("resume/receipt.json")).unwrap(),
        fs::read(path.join("receipt.json")).unwrap()
    );
    assert!(saved.stage_resume(&attempt, &next, || false).is_err());
    // Different content with identical byte count and row count is refused.
    let different = dataset(
        t.path(),
        "different",
        b"{\"text\":\"new\"}\n{\"text\":\"two\"}\n",
    );
    assert!(TrainingJobRequest::new(
        &input,
        &different,
        2,
        r.job_id(),
        &"3".repeat(32),
        Some(&saved)
    )
    .is_err());
    assert!(TrainingJobRequest::new(
        &input,
        &same,
        2,
        &"4".repeat(32),
        &"3".repeat(32),
        Some(&saved)
    )
    .is_err());
    let mut modified = verified();
    modified.python_sha256 = "b".repeat(64);
    assert!(TrainingJobRequest::new(
        &modified,
        &same,
        2,
        r.job_id(),
        &"3".repeat(32),
        Some(&saved)
    )
    .is_err());
    assert!(verify_checkpoint(&path, &r, 2, &sha, || false).is_err());
    assert!(verify_checkpoint(&path, &r, 1, &"0".repeat(64), || false).is_err());
    assert!(verify_checkpoint(&path, &r, 1, &sha, || true).is_err());
    fs::write(path.join("state.safetensors"), b"changed fixture bytes").unwrap();
    assert!(saved
        .stage_resume(&dir(t.path(), "tampered-attempt"), &next, || false)
        .is_err());
}
#[test]
fn result_requires_exact_receipts_and_files() {
    let t = tempfile::tempdir().unwrap();
    let data = dataset(
        t.path(),
        "rows",
        b"{\"text\":\"one\"}\n{\"text\":\"two\"}\n",
    );
    let r = request(&verified(), &data);
    let (path, sha, cp) = checkpoint(t.path(), &r, 2, "result");
    let adapter = dir(&path, "adapter");
    let mut files = Vec::new();
    for (name, body) in [
        ("adapter_config.json", b"test config".as_slice()),
        ("adapter_model.safetensors", b"test tensor".as_slice()),
    ] {
        fs::write(adapter.join(name), body).unwrap();
        files.push(ResultFile {
            name: format!("adapter/{name}"),
            bytes: body.len() as u64,
            sha256: digest(body),
        });
    }
    let result = ResultReceipt {
        schema: "rusty-training-result/v1".into(),
        job_id: r.job_id.clone(),
        producer_attempt_id: r.attempt_id.clone(),
        identity: r.identity.clone(),
        step: 2,
        base_sha256: BASE_SHA256.into(),
        state_sha256: cp.state_sha256,
        adapter_sha256: "b".repeat(64),
        files,
    };
    let bytes = serde_json::to_vec(&result).unwrap();
    fs::write(path.join("result.json"), &bytes).unwrap();
    let result_sha = digest(&bytes);
    let bound = verify_result_bound(&path, &r, &sha, &result_sha, &result.adapter_sha256, || {
        false
    })
    .unwrap();
    let m = fs::metadata(&path).unwrap();
    assert_eq!(bound.1, (m.dev(), m.ino()));
    assert_eq!(bound.0, result);
    assert!(
        verify_result(&path, &r, &sha, &result_sha, &result.adapter_sha256, || {
            false
        })
        .is_ok()
    );
    let fresh =
        TrainingJobRequest::new(&verified(), &data, 2, r.job_id(), &"3".repeat(32), None).unwrap();
    assert!(verify_result(
        &path,
        &fresh,
        &sha,
        &result_sha,
        &result.adapter_sha256,
        || false
    )
    .is_err());
    assert!(verify_result(&path, &r, &sha, &result_sha, &"c".repeat(64), || false).is_err());
    fs::write(adapter.join("unexpected"), b"no").unwrap();
    assert!(
        verify_result(&path, &r, &sha, &result_sha, &result.adapter_sha256, || {
            false
        })
        .is_err()
    );
    fs::remove_file(adapter.join("unexpected")).unwrap();
    fs::write(adapter.join("adapter_model.safetensors"), b"bad tensor!").unwrap();
    assert!(
        verify_result(&path, &r, &sha, &result_sha, &result.adapter_sha256, || {
            false
        })
        .is_err()
    );
}
