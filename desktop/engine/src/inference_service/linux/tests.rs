//! Real launch, scope, process-group and bounded diagnostic contracts.
fn template_fixture() -> super::super::PromptFormatProof {
    super::super::PromptFormatProof::explicit_fixture(super::super::BuiltInPromptFormat::ChatMl)
}

use super::*;

#[tokio::test]
async fn group_cleanup_kills_only_owned_tree_and_never_reuses_a_reaped_id() {
    let root = tempfile::tempdir().unwrap();
    let spawned = root.path().join("descendant-ready");
    let leaked = root.path().join("descendant-leaked");
    let mut fixture = Command::new("/bin/sh");
    fixture
        .args([
            "-c",
            r#"
        (/bin/sleep .8; printf leaked >"$2") &
        printf ready >"$1"
        wait
    "#,
            "owned-fixture",
        ])
        .arg(&spawned)
        .arg(&leaked);
    let mut group = Group::spawn(&mut fixture, None).await.unwrap();
    let mut unrelated = Command::new("/bin/sleep")
        .arg("5")
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    time::timeout(Duration::from_secs(1), async {
        while !spawned.is_file() {
            time::sleep(Duration::from_millis(8)).await;
        }
    })
    .await
    .unwrap();
    assert!(group.clean().await.is_ok());
    assert_eq!(group.pgid, 0);
    assert!(group.child.id().is_none());
    assert!(unrelated.try_wait().unwrap().is_none());
    unrelated.kill().await.unwrap();
    time::sleep(Duration::from_millis(950)).await;
    assert!(!leaked.exists());
}

#[tokio::test]
async fn stopped_reviewed_identity_is_exact_and_fresh_scope_mismatch_never_launches() {
    let dir = tempfile::tempdir().unwrap();
    let service =
        super::super::InferenceServices::new(crate::Host::Linux, dir.path().to_path_buf());
    let model = || {
        ServiceModel::from_verified_store(crate::model_store::verified_fd_fixture(dir.path(), 1))
    };
    let id = model().id().to_owned();
    let backend = super::super::Backend::RustyLlama;
    let first = service
        .admit(
            backend,
            id.clone(),
            super::super::Purpose::Interactive,
            None,
            template_fixture(),
        )
        .unwrap();
    let mut log = LogTail::default();
    let runner = Runner {
        lease: RunLease {
            memory: None,
            id: first.started.initial.id.clone(),
            shared: service.shared.clone(),
            stop: first.stop,
            expected_scope: None,
            prompt_format: template_fixture(),
        },
        logs: &mut log,
    };
    let generation_scope = artifact::scope_digest(&[("HIP_VISIBLE_DEVICES", "0,1".into())]);
    let fingerprint = ServiceFingerprint {
        source_revision: RUSTY_LLAMA_SOURCE_REVISION,
        artifact_sha256: RUSTY_LLAMA_ARCHIVE_SHA256,
        model_id: id.clone(),
        model_training_context_tokens: None,
        model_training_context_unverified: false,
        settings: ServiceSettings::default(),
        gpu_scope_sha256: generation_scope.clone(),
        prompt_format: template_fixture(),
    };
    let grant = ReadyConnection {
        backend,
        fingerprint: Arc::new(fingerprint.clone()),
        grant: OwnedHttpGrant::new(
            12345,
            "rusty-private-alias".into(),
            "rusty-private-key".into(),
            runner.lease.stop.clone(),
        )
        .unwrap(),
        invalidation: runner.lease.stop.clone(),
        observed_slot_context_tokens: None,
    };
    assert!(runner.publish_ready(grant.clone(), Some(2048)));
    assert!(service.latest_ready_stopped().is_none());
    service.stop(&first.started.initial.id).unwrap();
    runner.finish(
        Phase::Stopped,
        "Owned process cleaned up (fixture).".into(),
        false,
    );
    let receipt = service.latest_ready_stopped().unwrap();
    assert_eq!(receipt.service_id, first.started.initial.id);
    assert_eq!(receipt.fingerprint, fingerprint);
    assert_eq!(receipt.observed_slot_context_tokens, Some(2048));
    assert!(grant.owned_http_grant().is_err());

    let request = super::super::StartRequest {
        backend,
        model_id: id.clone(),
        settings: ServiceSettings::default(),
        prompt_format: template_fixture().request(),
    };
    assert!(matches!(
        service.reserve_tuning_worker_matching_scope(
            request.clone(),
            model(),
            "same-settings-but-wrong-generation",
            &generation_scope
        ),
        Err(ServiceError::Stale(_))
    ));
    assert!(matches!(
        service.reserve_tuning_worker_matching_scope(
            request,
            model(),
            &receipt.service_id,
            "other-gpu-scope"
        ),
        Err(ServiceError::Stale(_))
    ));

    assert!(matches!(
        service.start_interactive_matching_scope(
            super::super::StartRequest {
                backend,
                model_id: id.clone(),
                settings: ServiceSettings::default(),
                prompt_format: template_fixture().request(),
            },
            model(),
            "prior-foreign-service",
            &generation_scope,
        ),
        Err(ServiceError::Stale(_)),
    ));
    assert!(matches!(
        service.start_interactive_matching_scope(
            super::super::StartRequest {
                backend,
                model_id: id.clone(),
                settings: ServiceSettings::default(),
                prompt_format: super::super::PromptFormatRequest::ExplicitBuiltIn {
                    format: super::super::BuiltInPromptFormat::Llama3,
                    acknowledged: true,
                },
            },
            model(),
            &receipt.service_id,
            &generation_scope,
        ),
        Err(ServiceError::Stale(_))
    ));
    assert_eq!(service.latest_ready_stopped().unwrap(), receipt);

    let (model_id, model_view) = model().into_launch_view().unwrap();
    let prepared = Prepared {
        artifact: Artifact::fixture(
            dir.path().to_path_buf(),
            vec![("HIP_VISIBLE_DEVICES", "1,0".into())],
        ),
        model_id,
        model: model_view,
    };
    let (_keep, stop) = watch::channel(false);
    let lease = RunLease {
        memory: None,
        id: "private-tuning-worker".into(),
        shared: service.shared.clone(),
        stop,
        expected_scope: Some(generation_scope),
        prompt_format: template_fixture(),
    };
    assert!(matches!(
        prepared
            .launch(&lease, ServiceSettings::default(), Instant::now() + STARTUP)
            .await,
        Err(group::SpawnError {
            error: ServiceError::Stale(_),
            cleanup_uncertain: false
        })
    ));
    // A subsequent Interactive generation discards the old stop receipt.
    // A Ready observation on a generation whose reap is unconfirmed is
    // not transferable to a future benchmark (even with identical options).
    let second = service
        .admit(
            backend,
            id,
            super::super::Purpose::Interactive,
            None,
            template_fixture(),
        )
        .unwrap();
    assert!(service.latest_ready_stopped().is_none());
    let mut unread_logs = LogTail::default();
    let uncertain = Runner {
        lease: RunLease {
            memory: None,
            id: second.started.initial.id.clone(),
            shared: service.shared.clone(),
            stop: second.stop.clone(),
            expected_scope: None,
            prompt_format: template_fixture(),
        },
        logs: &mut unread_logs,
    };
    let candidate = ReadyConnection {
        grant: OwnedHttpGrant::new(
            12345,
            "new-inert-alias".into(),
            "new-inert-key".into(),
            second.stop.clone(),
        )
        .unwrap(),
        invalidation: second.stop,
        ..grant
    };
    assert!(uncertain.publish_ready(candidate, Some(3072)));
    service.stop(&second.started.initial.id).unwrap();
    uncertain.finish(
        Phase::Stopped,
        "Unconfirmed cleanup (fixture).".into(),
        true,
    );
    assert!(service.latest_ready_stopped().is_none());
}

#[tokio::test]
async fn owned_child_cannot_exec_with_a_disconnected_second_model_shard() {
    let home = tempfile::tempdir().unwrap();
    let artifact = Artifact::fixture(home.path().to_path_buf(), Vec::new());
    let model = crate::model_store::verified_fd_fixture(home.path(), 2);
    let view = model.into_launch_view().unwrap();
    let marker = home.path().join("child-reached-body");
    let fixture = || {
        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", r#"printf reached > "$1""#, "fixture"])
            .arg(&marker);
        command
    };
    let (_loader, mut checks) = artifact.loader().unwrap();
    add_model_checks(&mut checks, &view).unwrap();
    let mut valid = Group::spawn(&mut fixture(), Some(checks)).await.unwrap();
    let _ = time::timeout(Duration::from_secs(3), valid.exited.readable())
        .await
        .unwrap()
        .unwrap();
    assert!(valid.clean().await.unwrap().success());
    assert_eq!(fs::read(&marker).unwrap(), b"reached");
    fs::remove_file(&marker).unwrap();

    let (_loader, mut checks) = artifact.loader().unwrap();
    add_model_checks(&mut checks, &view).unwrap();
    let (second, _) = view.files().nth(1).unwrap();
    fs::remove_file(second).unwrap();
    // Held verified bytes remain valid; the child must separately prove
    // every private alias is accessible through its own process policy.
    view.check_open_files().unwrap();
    assert!(Group::spawn(&mut fixture(), Some(checks)).await.is_err());
    assert!(!marker.exists());
}

#[test]
fn command_uses_literal_private_socket_and_no_tools_or_metadata_template() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = Artifact::fixture(
        dir.path().to_path_buf(),
        vec![("HIP_VISIBLE_DEVICES", "3,1".into())],
    );
    let (loader, checks) = artifact.loader().unwrap();
    checks.verify_in_child().unwrap();
    let model = dir.path().join("model name --port.gguf");
    let key = dir.path().join("never-an-argv-secret");
    let socket = dir.path().join("api.sock");
    let command = command(
        &artifact,
        &loader,
        &model,
        &key,
        &socket,
        "rusty-fixture",
        (
            ServiceSettings {
                context_size: Some(2048),
                gpu_layers: Some(0),
                cpu_threads: None,
            },
            template_fixture().format(),
        ),
    );
    let llama3 = super::command(
        &artifact,
        &loader,
        &model,
        &key,
        &socket,
        "rusty-fixture-other",
        (
            ServiceSettings::default(),
            super::super::BuiltInPromptFormat::Llama3,
        ),
    );
    let other_args: Vec<_> = llama3
        .as_std()
        .get_args()
        .map(|arg| arg.to_string_lossy())
        .collect();
    assert!(other_args
        .windows(3)
        .any(|span| span == ["--no-jinja", "--chat-template", "llama3"]));
    assert!(!other_args.iter().any(|arg| matches!(
        arg.as_ref(),
        "chatml" | "--port" | "--device" | "--gpu-layers" | "--threads"
    )));
    assert_eq!(other_args[1], socket.to_string_lossy());
    let offloaded = super::command(
        &artifact,
        &loader,
        &model,
        &key,
        &socket,
        "rusty-fixture-other",
        (
            ServiceSettings {
                gpu_layers: Some(8),
                cpu_threads: Some(2),
                ..ServiceSettings::default()
            },
            super::super::BuiltInPromptFormat::Llama3,
        ),
    );
    let offload_args: Vec<_> = offloaded
        .as_std()
        .get_args()
        .map(|arg| arg.to_string_lossy())
        .collect();
    assert_eq!(&offload_args[..other_args.len()], &other_args);
    assert_eq!(
        &offload_args[other_args.len()..],
        ["--gpu-layers", "8", "--threads", "2"]
    );
    assert_eq!(
        offloaded.as_std().get_envs().collect::<Vec<_>>(),
        llama3.as_std().get_envs().collect::<Vec<_>>()
    );
    assert_eq!(command.as_std().get_program(), loader.executable());
    assert_eq!(command.as_std().get_current_dir(), Some(loader.directory()));
    let args: Vec<_> = command
        .as_std()
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    assert_eq!(args[0], "--host");
    assert_eq!(args[1], socket.to_string_lossy());
    assert!(!args.contains(&"--port".into()));
    assert_eq!(args[2], "--model");
    assert_eq!(args[3], model.to_string_lossy());
    assert_eq!(args[6], "--api-key-file");
    assert_eq!(args[7], key.to_string_lossy());
    assert!(args
        .windows(3)
        .any(|span| span == ["--no-jinja", "--chat-template", "chatml"]));
    assert!(args.ends_with(&[
        "--device".into(),
        "none".into(),
        "--ctx-size".into(),
        "2048".into(),
        "--gpu-layers".into(),
        "0".into()
    ]));
    assert_eq!(args.iter().filter(|arg| *arg == "--device").count(), 1);
    assert!(!args.contains(&"--threads".into()));
    let env: std::collections::BTreeMap<_, _> = command.as_std().get_envs().collect();
    assert_eq!(
        env.get(std::ffi::OsStr::new("HIP_VISIBLE_DEVICES"))
            .unwrap()
            .unwrap(),
        "3,1"
    );
    assert_eq!(
        env.get(std::ffi::OsStr::new("LD_LIBRARY_PATH"))
            .unwrap()
            .unwrap(),
        loader.libraries()
    );
    assert_eq!(env.len(), 3);
}

#[test]
fn rotation_and_secret_scrubbing_bound_each_snapshot() {
    let mut tail = LogTail::default();
    let cleaned = sanitize(
        b"\tkey: secret-key listen 127.0.0.1:81\x1b",
        &["secret-key".into(), "127.0.0.1:81".into()],
    );
    assert_eq!(cleaned, "key: [private] listen [private]");
    for iteration in 0..40 {
        tail.push(LogEntry {
            stream: LogStream::Stderr,
            text: format!("{iteration} {}", "x".repeat(LINE_BYTES)),
        });
    }
    assert!(tail.truncated);
    assert!(tail.bytes <= LOG_BYTES);
    assert!(tail.lines.len() <= LOG_COUNT);
    assert!(tail.lines.back().unwrap().text.starts_with("39 "));
}

#[tokio::test]
async fn runtime_verification_deadline_joins_an_inflight_reader_before_failure() {
    interrupted_runtime_reader(verification::Interruption::Deadline).await;
}

#[tokio::test]
async fn runtime_verification_stop_joins_an_inflight_reader_before_stopped() {
    interrupted_runtime_reader(verification::Interruption::Cancelled).await;
}

async fn interrupted_runtime_reader(interruption: verification::Interruption) {
    use std::{
        io::{self, Read},
        sync::{atomic::AtomicUsize, mpsc as thread_channel},
    };
    use tokio::sync::oneshot;

    struct GatedRead {
        file: fs::File,
        entered: Option<oneshot::Sender<()>>,
        release: thread_channel::Receiver<()>,
        reads: Arc<AtomicUsize>,
    }
    impl Read for GatedRead {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            if let Some(entered) = self.entered.take() {
                let _ = entered.send(());
                self.release.recv().map_err(io::Error::other)?;
            }
            self.file.read(buf)
        }
    }

    let home = tempfile::tempdir().unwrap();
    let service = super::super::InferenceServices::new(crate::Host::Linux, home.path().into());
    let permit = service.verification.clone().try_acquire_owned().unwrap();
    let super::super::Initial { started, stop } = service
        .admit(
            super::super::Backend::RustyLlama,
            "fixture".into(),
            super::super::Purpose::Interactive,
            None,
            template_fixture(),
        )
        .unwrap();
    let id = started.initial.id;
    let mut updates = started.updates;
    let lease = RunLease {
        id: id.clone(),
        shared: service.shared.clone(),
        stop,
        expected_scope: None,
        prompt_format: template_fixture(),
        memory: None,
    };
    let size = 128 * 1024;
    let path = home.path().join("runtime-bytes");
    fs::write(&path, vec![0x21; size]).unwrap();
    let (entered, reading) = oneshot::channel();
    let (unblock, release) = thread_channel::channel();
    let reads = Arc::new(AtomicUsize::new(0));
    let reader = GatedRead {
        file: fs::File::open(path).unwrap(),
        entered: Some(entered),
        release,
        reads: reads.clone(),
    };

    let worker = tokio::spawn(async move {
        let mut logs = LogTail::default();
        let runner = Runner {
            lease,
            logs: &mut logs,
        };
        let deadline = Instant::now()
            + match interruption {
                verification::Interruption::Cancelled => Duration::from_secs(30),
                verification::Interruption::Deadline => Duration::from_secs(2),
            };
        let result = verification::run(
            runner.lease.stop.clone(),
            deadline,
            permit,
            |reason| runner.verification_interrupted(reason),
            move |check| artifact::verify_bytes(reader, size as u64, &|| check.checkpoint()),
        )
        .await;
        let (phase, detail) = match &result {
            Err(ServiceError::Canceled(_)) => {
                (Phase::Stopped, "Stopped after worker cleanup.".into())
            }
            Err(error) => (Phase::Failed, error.to_string()),
            _ => panic!("interrupted runtime read was certified"),
        };
        runner.finish(phase, detail, false);
        result
    });

    time::timeout(Duration::from_secs(5), reading)
        .await
        .unwrap()
        .unwrap();
    if interruption == verification::Interruption::Cancelled {
        assert_eq!(service.stop(&id).unwrap().phase, Phase::Stopping);
    }
    {
        let snapshot = time::timeout(
            Duration::from_secs(5),
            updates.wait_for(|s| s.detail == interruption.pending()),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(snapshot.phase, Phase::Stopping);
    }
    assert_eq!(reads.load(Ordering::Relaxed), 1);
    assert!(service.has_active_worker());
    assert!(service.verification.try_acquire().is_err());
    assert!(!worker.is_finished());
    unblock.send(()).unwrap();
    let error = time::timeout(Duration::from_secs(5), worker)
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert_eq!(error.to_string(), interruption.error().to_string());
    assert_eq!(
        reads.load(Ordering::Relaxed),
        1,
        "did not start a second 64-KiB read"
    );
    assert_eq!(
        service.status().unwrap().phase,
        match interruption {
            verification::Interruption::Cancelled => Phase::Stopped,
            verification::Interruption::Deadline => Phase::Failed,
        }
    );
    assert!(!service.has_active_worker());
    assert!(service.verification.try_acquire().is_ok());
}

#[tokio::test]
async fn normal_runtime_verification_returns_the_full_digest_and_releases_its_permit() {
    use sha2::{Digest, Sha256};
    let semaphore = Arc::new(tokio::sync::Semaphore::new(1));
    let permit = semaphore.clone().try_acquire_owned().unwrap();
    let (_keep, stop) = watch::channel(false);
    let file = tempfile::NamedTempFile::new().unwrap();
    let bytes = vec![0xa7; 128 * 1024];
    fs::write(file.path(), &bytes).unwrap();
    let file = file.reopen().unwrap();
    let actual = verification::run(
        stop,
        Instant::now() + Duration::from_secs(5),
        permit,
        |_| panic!("ordinary local verification was interrupted"),
        move |check| artifact::verify_bytes(&file, 128 * 1024, &|| check.checkpoint()),
    )
    .await
    .unwrap();
    assert_eq!(actual, <[u8; 32]>::from(Sha256::digest(bytes)));
    assert!(semaphore.try_acquire().is_ok());
}

#[tokio::test]
async fn capture_deadline_joins_abort_even_with_one_already_completed_stream() {
    use tokio::{io::AsyncReadExt, sync::oneshot};
    let (mut reader, _writer_open) = async_io::duplex(32);
    let (entered, started) = oneshot::channel();
    let (exited, mut released) = oneshot::channel::<()>();
    let completed = tokio::spawn(async {});
    let reading = tokio::spawn(async move {
        let _drop_to_witness = exited;
        let _ = entered.send(());
        let _ = reader.read_u8().await;
    });
    time::timeout(Duration::from_secs(3), started)
        .await
        .unwrap()
        .unwrap();
    join_captures([completed, reading]).await;
    assert!(matches!(
        released.try_recv(),
        Err(oneshot::error::TryRecvError::Closed)
    ));
}
