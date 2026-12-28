use super::*;
use crate::training_dataset::Selection;
use std::os::unix::fs::PermissionsExt;

#[test]
fn pinned_training_disk_estimate_counts_cache_and_private_attempt_separately() {
    let budget = training_disk_budget().unwrap();
    assert_eq!(budget.transfer_bytes, 535_881_881);
    assert_eq!(budget.expanded_wheel_bytes, 943_864_533);
    assert_eq!(budget.attempt_estimate_bytes, 1_718_821_742);
    assert_eq!(budget.minimum_available_bytes(true), Some(1_718_821_742));
    assert_eq!(budget.minimum_available_bytes(false), Some(2_254_703_623));
}

#[test]
fn missing_or_untrusted_system_runtime_refuses_preflight() {
    if unsafe { libc::geteuid() } == 0
        || !trusted_system(Path::new(PYTHON))
        || !trusted_system(Path::new(UNSHARE))
    {
        assert_eq!(
            training_preflight(&TrainingControl::new()),
            Err(E::Unavailable)
        );
    }
}

#[test]
#[ignore = "requires the supported native host and current process isolation"]
fn supported_native_preflight_proves_exact_child_without_runtime_or_dataset() {
    assert_eq!(training_preflight(&TrainingControl::new()), Ok(()));
}

#[test]
fn canonical_actual_python_identity_golden() {
    // Actual product-worker R2 started-event identitySha256 on synthetic A.
    // Deliberately reordered fields exercise serde's canonical identity path.
    let value = serde_json::json!({
       "recipe":"smollm2-cpu-lora/v1",
       "settings":{"steps":4,"rank":8,"seed":9012,"maxTokens":128,"alpha":16,"device":"cpu","lr":0.0001},
       "runtimeLockSha256":"215ccf412273cbf6559e783eb6271b5fd8542b7866a761f231ab25d7a11282fc",
       "pythonSha256":"ffa91f4fb142089dcfe1b2b874ce8641ef1a6f55c2505b8a81ca687ed7b8e796",
       "dataset":{"sha256":"8bdd7381790c125999eb02e002cfe3ca12e4cf9a3ac4e66a4b0015fa778999ae","schema":"rusty-training-text-jsonl/v1","records":4,"longestLineBytes":51,"bytes":198},
       "base":"HuggingFaceTB/SmolLM2-135M@28e66ca6931668447a3bac213f23d990ad3b0e2b"
    });
    let identity: identity::TrainingIdentity = serde_json::from_value(value).unwrap();
    assert_eq!(
        identity.sha256().unwrap(),
        "f14a9fe99877615a147fec05506c9bd3e6a2fc9851ab59493c4b386e3da64fc3"
    );
}

#[test]
fn engine_cancellation_or_unavailable_probe_creates_no_job_directory() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("synthetic.jsonl");
    fs::write(&path, b"{\"text\":\"no data leaves this fixture\"}\n").unwrap();
    let stage = || {
        Selection::from_native_selection(&path)
            .unwrap()
            .validate(|| false)
            .unwrap()
            .stage_for_training(|| false)
            .unwrap()
    };
    let spec = || TrainingRunSpec {
        cache_root: temp.path().join("missing-cache"),
        jobs_root: temp.path().join("missing-jobs"),
        python: PathBuf::from(PYTHON),
        steps: 1,
        job_id: "a".repeat(32),
        attempt_id: "b".repeat(32),
        resume: None,
    };
    let control = Arc::new(TrainingControl::new());
    control.request_stop();
    let result = run_training(spec(), stage(), control, |_| {});
    if unsafe { libc::geteuid() } == 0 {
        assert!(matches!(result, Err(E::InvalidReview)));
        assert!(!temp.path().join("missing-jobs").exists());
        return;
    }
    assert!(matches!(result, Ok(TrainingOutcome::Stopped { .. })));
    assert!(!temp.path().join("missing-jobs").exists());
    if !trusted_system(Path::new(PYTHON)) || !trusted_system(Path::new(UNSHARE)) {
        assert!(matches!(
            run_training(spec(), stage(), Arc::new(TrainingControl::new()), |_| {}),
            Err(E::Unavailable)
        ));
        assert!(!temp.path().join("missing-jobs").exists());
    }
}

#[test]
fn receipt_attempt_fields_not_reinterpreted() {
    let event = r#"{"event":"paused","jobId":"11111111111111111111111111111111","attemptId":"22222222222222222222222222222222","step":2,"stateSha256":"0000000000000000000000000000000000000000000000000000000000000000","receiptSha256":"1111111111111111111111111111111111111111111111111111111111111111"}"#;
    assert!(
        matches!(serde_json::from_str::<Event>(event).unwrap(),Event::Paused{attempt_id,..}
        if attempt_id=="22222222222222222222222222222222")
    );
    assert!(
        serde_json::from_str::<Event>(&event.replace("attemptId", "producerAttemptId")).is_err()
    );
}

#[test]
fn publish_is_noreplace_and_moves_exact_inode() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let root = Directory::open(temp.path()).unwrap();
    let stage = root.mkdir("stage").unwrap();
    let published = root.mkdir("published").unwrap();
    let item = stage.mkdir("result").unwrap();
    item.write_new("receipt.json", b"synthetic").unwrap();
    stage
        .publish("result", &published, "result", &item)
        .unwrap();
    assert_eq!(
        fs::read(published.path.join("result/receipt.json")).unwrap(),
        b"synthetic"
    );
    let second = stage.mkdir("result").unwrap();
    second.write_new("receipt.json", b"not accepted").unwrap();
    assert_eq!(
        stage.publish("result", &published, "result", &second),
        Err(E::UnsafeDestination)
    );
    assert_eq!(
        fs::read(published.path.join("result/receipt.json")).unwrap(),
        b"synthetic"
    );
}

#[test]
fn owned_real_process_receives_sealed_stdin_and_separate_fd3() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let root = Directory::open(temp.path()).unwrap();
    let path = temp.path().join("synthetic.jsonl");
    fs::write(&path, b"{\"text\":\"original\"}\n").unwrap();
    let staged = Selection::from_native_selection(&path)
        .unwrap()
        .validate(|| false)
        .unwrap()
        .stage_for_training(|| false)
        .unwrap();
    fs::write(&path, b"{\"text\":\"replacement\"}\n").unwrap();
    let mut cmd = Command::new("/bin/sh");
    cmd.args(["-c",r#"IFS= read -r data; printf '%s\n' "$data"; IFS= read -r action <&3; [ "$action" = continue ]"#])
        .env_clear();
    let control = TrainingControl::new();
    let mut rows = Vec::new();
    let result = process::supervise(
        &mut cmd,
        &root.file,
        Some(staged.open_reader().unwrap()),
        Some(process::pipe().unwrap()),
        &control,
        Duration::from_secs(5),
        |line, writer| {
            rows.push(line.to_vec());
            process::send(writer, b"continue\n")
        },
    )
    .unwrap();
    assert!(result);
    assert_eq!(rows, vec![b"{\"text\":\"original\"}".to_vec()]);
}

#[test]
fn exact_owned_process_stops_without_success() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let root = Directory::open(temp.path()).unwrap();
    let mut cmd = Command::new("/bin/sh");
    cmd.args(["-c", "printf 'started\\n'; sleep 30"])
        .env_clear();
    let control = TrainingControl::new();
    let mut saw = false;
    let result = process::supervise(
        &mut cmd,
        &root.file,
        None,
        Some(process::pipe().unwrap()),
        &control,
        Duration::from_secs(5),
        |line, _| {
            assert_eq!(line, b"started");
            saw = true;
            control.request_stop();
            Ok(())
        },
    )
    .unwrap();
    assert!(saw && !result);
}

#[test]
fn controls_never_downgrade_stop() {
    let c = TrainingControl::new();
    assert!(c.request_pause());
    assert!(!c.request_pause());
    assert!(c.request_stop());
    assert!(!c.request_stop());
    assert!(!c.request_pause());
    assert!(c.is_stopped());
}

/// Explicit local-only integration, not part of ordinary CI. The external
/// reviewed witness owns network/seccomp and a real previously qualified
/// local venv; production always creates its own managed venv instead.
#[test]
#[ignore = "requires separately reviewed local CPU runtime and isolated execution"]
fn actual_rust_owner_worker_checkpoint_resume_stop() {
    use sha2::{Digest, Sha256};
    let root_path = PathBuf::from(std::env::var_os("RUSTY_LOCAL_TEST_ROOT").unwrap());
    let cache = PathBuf::from(std::env::var_os("RUSTY_LOCAL_TEST_CACHE").unwrap());
    let python = PathBuf::from(std::env::var_os("RUSTY_LOCAL_TEST_RUNTIME").unwrap());
    let guard = PathBuf::from(std::env::var_os("RUSTY_LOCAL_TEST_GUARD").unwrap());
    let parent_net = std::env::var("RUSTY_LOCAL_TEST_PARENT_NET").unwrap();
    let root = Directory::open(&root_path).unwrap();
    let checkpoints = root.mkdir("published-checkpoints").unwrap();
    let control_result = root.mkdir("published-control").unwrap();
    let resume_result = root.mkdir("published-resume").unwrap();
    let raw=b"{\"text\":\"A maple leaf changes colour in autumn.\"}\n{\"text\":\"Rain falls onto the quiet garden.\"}\n{\"text\":\"The blue notebook contains a short poem.\"}\n{\"text\":\"A small train carries passengers north.\"}\n";
    let ids = [
        "11111111111111111111111111111111",
        "22222222222222222222222222222222",
        "33333333333333333333333333333333",
        "44444444444444444444444444444444",
        "55555555555555555555555555555555",
    ];
    let stage = |name: &str| {
        let work = root.mkdir(name).unwrap();
        work.mkdir("home").unwrap();
        work.mkdir("inductor-cache").unwrap();
        let source = work.path.join("synthetic-source.jsonl");
        fs::write(&source, raw).unwrap();
        let staged = Selection::from_native_selection(&source)
            .unwrap()
            .validate(|| false)
            .unwrap()
            .stage_for_training(|| false)
            .unwrap();
        fs::write(&source, b"{\"text\":\"unapproved source replacement\"}\n").unwrap();
        let verified = identity::stage_inputs(&cache, &work.path, &python, || false).unwrap();
        work.write_new("worker.py", WORKER).unwrap();
        work.write_new("isolate.py", ISOLATE).unwrap();
        (work, staged, verified)
    };
    let run = |work: &Directory,
               staged: StagedDataset,
               request: &TrainingJobRequest,
               pause: Option<u32>,
               stop: Option<u32>| {
        request.write(&work.path).unwrap();
        let mut command = Command::new(python.canonicalize().unwrap());
        let guard_sha = Sha256::digest(ISOLATE)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        command
            .arg("-I")
            .arg("-S")
            .arg(&guard)
            .arg(&parent_net)
            .arg(&python)
            .arg(guard_sha)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("LC_ALL", "C.UTF-8")
            .env("HOME", work.path.join("home"))
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("TOKENIZERS_PARALLELISM", "false")
            .env("OMP_NUM_THREADS", "2")
            .env("MKL_NUM_THREADS", "2")
            .env("TORCHINDUCTOR_CACHE_DIR", work.path.join("inductor-cache"));
        let control = TrainingControl::new();
        let mut protocol = Protocol::new(request).unwrap();
        let mut trace = Vec::new();
        let finished = process::supervise(
            &mut command,
            &work.file,
            Some(staged.open_reader().unwrap()),
            Some(process::pipe().unwrap()),
            &control,
            Duration::from_secs(240),
            |line, writer| {
                protocol.line(line, writer, &control, &mut |p: TrainingProgress| {
                    if let Some(loss) = p.loss {
                        trace.push((p.step, loss.to_bits(), p.tokens.unwrap()));
                        if pause == Some(p.step) {
                            control.request_pause();
                        }
                        if stop == Some(p.step) {
                            control.request_stop();
                        }
                    }
                })
            },
        )
        .unwrap();
        (finished, protocol.terminal, trace)
    };
    // Separate stable job and producer attempt IDs, same admitted corpus.
    let (work, staged, verified) = stage("control");
    let request = TrainingJobRequest::new(&verified, &staged, 4, ids[0], ids[1], None).unwrap();
    let (finished, terminal, trace) = run(&work, staged, &request, None, None);
    assert!(finished);
    let Some(Terminal::Completed {
        state,
        receipt,
        result,
        adapter,
    }) = terminal
    else {
        panic!("missing control completion");
    };
    let candidate = work.open_child("result").unwrap();
    let (checked, bound) = identity::verify_result_bound(
        &candidate.path,
        &request,
        &receipt,
        &result,
        &adapter,
        || false,
    )
    .unwrap();
    assert_eq!(checked.state_sha256(), state);
    assert_eq!(bound, (candidate.dev, candidate.ino));
    work.publish_rechecked("result", &control_result, "result", &candidate, |dir| {
        let (r, bound) = identity::verify_result_bound(
            &dir.path,
            &request,
            &receipt,
            &result,
            &adapter,
            || false,
        )?;
        assert_eq!(r.state_sha256(), state);
        assert_eq!(bound, (dir.dev, dir.ino));
        Ok(())
    })
    .unwrap();
    cleanup::remove_attempt(&root, "control", &work).unwrap();
    assert!(!work.path.exists());
    let (work, staged, verified) = stage("pause");
    let request = TrainingJobRequest::new(&verified, &staged, 4, ids[0], ids[2], None).unwrap();
    let (finished, terminal, paused_trace) = run(&work, staged, &request, Some(2), None);
    assert!(finished);
    let Some(Terminal::Paused {
        step,
        receipt,
        state: pause_state,
    }) = terminal
    else {
        panic!("missing pause");
    };
    assert_eq!(step, 2);
    let candidate = work.open_child("checkpoint").unwrap();
    let checked =
        identity::verify_checkpoint(&candidate.path, &request, step, &receipt, || false).unwrap();
    assert_eq!(checked.state_sha256(), pause_state);
    assert_eq!(
        checked.directory_identity().unwrap(),
        (candidate.dev, candidate.ino)
    );
    work.publish_rechecked("checkpoint", &checkpoints, "step-2", &candidate, |dir| {
        let r = identity::verify_checkpoint(&dir.path, &request, step, &receipt, || false)?;
        assert_eq!(r.state_sha256(), pause_state);
        assert_eq!(r.directory_identity()?, (dir.dev, dir.ino));
        Ok(())
    })
    .unwrap();
    cleanup::remove_attempt(&root, "pause", &work).unwrap();
    assert!(!work.path.exists());
    // A new native selection/seal deliberately replaces the old pathname.
    let (work, staged, verified) = stage("resume");
    let old_path = checkpoints.open_child("step-2").unwrap();
    let stale = TrainingJobRequest::new(&verified, &staged, 4, ids[0], ids[3], None).unwrap();
    assert!(identity::verify_checkpoint(&old_path.path, &stale, 2, &receipt, || false).is_err());
    let old_request = TrainingJobRequest::new(&verified, &staged, 4, ids[0], ids[2], None).unwrap();
    let old =
        identity::verify_checkpoint(&old_path.path, &old_request, 2, &receipt, || false).unwrap();
    let request =
        TrainingJobRequest::new(&verified, &staged, 4, ids[0], ids[3], Some(&old)).unwrap();
    old.stage_resume(&work.path, &request, || false).unwrap();
    let (finished, terminal, resumed_trace) = run(&work, staged, &request, None, None);
    assert!(finished);
    let Some(Terminal::Completed {
        state: resumed_state,
        receipt,
        result,
        adapter: resumed_adapter,
    }) = terminal
    else {
        panic!("missing resume completion");
    };
    assert_eq!(state, resumed_state);
    assert_eq!(adapter, resumed_adapter);
    let candidate = work.open_child("result").unwrap();
    let (_, bound) = identity::verify_result_bound(
        &candidate.path,
        &request,
        &receipt,
        &result,
        &resumed_adapter,
        || false,
    )
    .unwrap();
    assert_eq!(bound, (candidate.dev, candidate.ino));
    work.publish_rechecked("result", &resume_result, "result", &candidate, |dir| {
        let (r, bound) = identity::verify_result_bound(
            &dir.path,
            &request,
            &receipt,
            &result,
            &resumed_adapter,
            || false,
        )?;
        assert_eq!(r.state_sha256(), resumed_state);
        assert_eq!(bound, (dir.dev, dir.ino));
        Ok(())
    })
    .unwrap();
    cleanup::remove_attempt(&root, "resume", &work).unwrap();
    assert!(!work.path.exists());
    assert_eq!(trace, [paused_trace, resumed_trace].concat());
    let digest = |p: PathBuf| {
        Sha256::digest(fs::read(p).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    for relative in ["state.safetensors", "adapter/adapter_model.safetensors"] {
        assert_eq!(
            digest(control_result.path.join("result").join(relative)),
            digest(resume_result.path.join("result").join(relative))
        );
    }
    let (work, staged, verified) = stage("stop");
    let request = TrainingJobRequest::new(&verified, &staged, 4, ids[0], ids[4], None).unwrap();
    let (finished, _, stopped_trace) = run(&work, staged, &request, None, Some(1));
    assert!(!finished);
    assert_eq!(stopped_trace.len(), 1);
    assert!(!work.path.join("result").exists() && !work.path.join("checkpoint").exists());
    cleanup::remove_attempt(&root, "stop", &work).unwrap();
    assert!(!work.path.exists());
    println!(
        "local Rust-owner actual-worker synthetic trace={trace:?} state={state} adapterSemantic={adapter}"
    );
}

#[test]
fn cleanup_only_exact_finished_attempt_and_preserves_published_outputs() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let root = Directory::open(temp.path()).unwrap();
    let attempts = root.mkdir("attempts").unwrap();
    let published = root.mkdir("published").unwrap();
    for name in ["completed", "paused", "stopped", "failed"] {
        let attempt = attempts.mkdir(name).unwrap();
        let venv = attempt.mkdir("venv").unwrap();
        let lib = venv.mkdir("lib").unwrap();
        lib.write_new("large", &vec![33; 1024 * 1024]).unwrap();
        symlink(&published.path, venv.path.join("outside")).unwrap();
        if matches!(name, "completed" | "paused") {
            let result = attempt.mkdir("candidate").unwrap();
            result.write_new("receipt.json", name.as_bytes()).unwrap();
            attempt
                .publish("candidate", &published, name, &result)
                .unwrap();
        }
        cleanup::remove_attempt(&attempts, name, &attempt).unwrap();
        assert!(!attempt.path.exists());
        assert!(!attempts.path.join(format!(".cleanup-{name}")).exists());
    }
    for name in ["completed", "paused"] {
        assert_eq!(
            fs::read(published.path.join(name).join("receipt.json")).unwrap(),
            name.as_bytes()
        );
    }
    let held = attempts.mkdir("replacement").unwrap();
    held.write_new("original", b"original").unwrap();
    fs::rename(&held.path, attempts.path.join("moved")).unwrap();
    let replacement = attempts.mkdir("replacement").unwrap();
    replacement
        .write_new("sentinel", b"never delete unrelated")
        .unwrap();
    assert_eq!(
        cleanup::remove_attempt(&attempts, "replacement", &held),
        Err(E::CleanupUncertain)
    );
    assert_eq!(
        fs::read(replacement.path.join("sentinel")).unwrap(),
        b"never delete unrelated"
    );
    assert_eq!(
        fs::read(attempts.path.join("moved/original")).unwrap(),
        b"original"
    );
    let blocked = attempts.mkdir("blocked").unwrap();
    blocked.write_new("keep", b"keep").unwrap();
    let quarantine = attempts.mkdir(".cleanup-blocked").unwrap();
    quarantine.write_new("sentinel", b"existing").unwrap();
    assert_eq!(
        cleanup::remove_attempt(&attempts, "blocked", &blocked),
        Err(E::CleanupUncertain)
    );
    assert_eq!(fs::read(blocked.path.join("keep")).unwrap(), b"keep");
    assert_eq!(
        fs::read(quarantine.path.join("sentinel")).unwrap(),
        b"existing"
    );
}

#[test]
fn publication_and_stop_have_one_linearization_winner() {
    for _ in 0..100 {
        let control = Arc::new(TrainingControl::new());
        let gate = Arc::new(std::sync::Barrier::new(2));
        let peer = control.clone();
        let other = gate.clone();
        let th = std::thread::spawn(move || {
            other.wait();
            peer.request_stop()
        });
        gate.wait();
        let published = control.admit_publication().is_ok();
        let stopped = th.join().unwrap();
        assert_ne!(published, stopped);
        assert_eq!(control.is_stopped(), stopped);
        assert!(!control.request_pause());
        assert!(!control.request_stop());
    }
    let paused = TrainingControl::new();
    assert!(paused.request_pause());
    assert_eq!(paused.admit_publication(), Ok(()));
    assert!(!paused.request_stop());
    let stopped = TrainingControl::new();
    assert!(stopped.request_stop());
    assert_eq!(stopped.admit_publication(), Err(E::Canceled));
}

#[test]
fn uncertain_group_or_publication_never_reclaims_and_published_receipt_survives_cleanup_error() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let root = Directory::open(temp.path()).unwrap();
    let attempts = root.mkdir("attempts").unwrap();
    let held = attempts.mkdir("pending").unwrap();
    held.write_new("pending", b"potential live descendant")
        .unwrap();
    for reason in [E::CleanupUncertain, E::PublicationUncertain] {
        assert!(
            matches!(finalize_attempt(Err(reason),&attempts,"pending",&held),Err(e) if e==reason)
        );
        assert_eq!(
            fs::read(held.path.join("pending")).unwrap(),
            b"potential live descendant"
        );
    }
    let paused = attempts.mkdir("paused").unwrap();
    paused
        .write_new("private", b"preserve until reconciliation")
        .unwrap();
    attempts.mkdir(".cleanup-paused").unwrap();
    let outcome = TrainingOutcome::Paused {
        job_id: "job".into(),
        producer_attempt_id: "producer".into(),
        step: 2,
        checkpoint_receipt_sha256: "receipt".into(),
        state_sha256: "state".into(),
        cleanup_uncertain: false,
    };
    let result = finalize_attempt(Ok(outcome), &attempts, "paused", &paused).unwrap();
    assert!(
        matches!(result,TrainingOutcome::Paused {cleanup_uncertain:true,checkpoint_receipt_sha256,..} if checkpoint_receipt_sha256=="receipt")
    );
    assert_eq!(
        fs::read(paused.path.join("private")).unwrap(),
        b"preserve until reconciliation"
    );
}

#[test]
fn publication_rechecks_same_inode_same_length_before_and_after_rename() {
    let temp = tempfile::tempdir().unwrap();
    fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let root = Directory::open(temp.path()).unwrap();
    let attempt = root.mkdir("attempt").unwrap();
    let output = root.mkdir("output").unwrap();
    let candidate = attempt.mkdir("result").unwrap();
    candidate.write_new("state", b"AAAA").unwrap();
    let control = TrainingControl::new();
    let verify = |dir: &Directory| {
        if fs::read(dir.path.join("state")).map_err(|_| E::WorkerRefused)? == b"AAAA" {
            Ok(())
        } else {
            Err(E::WorkerRefused)
        }
    };
    verify(&candidate).unwrap();
    control.admit_publication().unwrap();
    // The last progress callback mutates same-length bytes in same inode.
    fs::write(candidate.path.join("state"), b"BBBB").unwrap();
    assert_eq!(
        attempt.publish_rechecked("result", &output, "result", &candidate, verify),
        Err(E::WorkerRefused)
    );
    assert!(!output.path.join("result").exists());
    fs::write(candidate.path.join("state"), b"AAAA").unwrap();
    let mut readbacks = 0;
    let result = attempt.publish_rechecked("result", &output, "result", &candidate, |dir| {
        readbacks += 1;
        if readbacks == 2 {
            // Simulate a same-inode change at published readback.
            fs::write(dir.path.join("state"), b"CCCC").unwrap();
        }
        verify(dir)
    });
    assert_eq!(readbacks, 2);
    assert_eq!(result, Err(E::PublicationUncertain));
    assert_eq!(fs::read(output.path.join("result/state")).unwrap(), b"CCCC");
    assert!(!control.request_stop());
    assert!(!attempt.path.join("result").exists());
}
