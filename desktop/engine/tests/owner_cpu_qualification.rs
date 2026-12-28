#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

//! Explicit backend qualification. No mocks, alternate transport or product hooks.
use rusty_stack_desktop_engine::{
    inference_chat::{ChatRequest, Chats, Finish, Kind, Message, Role, Settings},
    inference_service::{
        Backend, BuiltInPromptFormat, InferenceServices, Phase, PromptFormatProvenance,
        PromptFormatRequest, ServiceModel, ServiceSettings, Snapshot, StartRequest,
    },
    model_store::{
        Access, DownloadRequest, DownloadReviewRequest, Format, InspectRequest, Integrity,
        ModelStore, ModelVariant, OwnedModel, OwnedModelsRequest,
    },
    Host,
};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{sync::watch, time::timeout};

#[derive(serde::Deserialize)]
struct Pins {
    model: ModelPin,
}

#[derive(serde::Deserialize)]
struct ModelPin {
    repo: String,
    revision: String,
    name: String,
    bytes: u64,
    sha256: String,
    license: String,
}

fn pin() -> ModelPin {
    serde_json::from_str::<Pins>(include_str!("../../packaging/qa/owner-cpu-manifest.json"))
        .expect("compiled reviewed manifest")
        .model
}

fn qualification_home(stage: &str) -> PathBuf {
    assert_eq!(
        env::var("RUSTY_OWNER_CPU_STAGE").as_deref(),
        Ok(stage),
        "only the approved harness"
    );
    assert!(unsafe { libc::geteuid() } != 0, "ordinary user required");
    let home = PathBuf::from(env::var_os("HOME").expect("private harness home"));
    assert!(home.is_absolute() && home.canonicalize().ok().as_ref() == Some(&home));
    assert_eq!(
        fs::read(home.join(".owner-cpu-qa")).ok().as_deref(),
        Some(b"owner-cpu-v1\n".as_slice())
    );
    home
}

fn variant_matches(v: &ModelVariant, pin: &ModelPin) -> bool {
    v.downloadable
        && v.format == Format::Gguf
        && v.architecture.as_deref() == Some("llama")
        && v.bytes == pin.bytes
        && matches!(v.files.as_slice(), [f] if f.name == pin.name && f.bytes == pin.bytes && f.sha256 == pin.sha256)
}

fn model_matches(m: &OwnedModel, pin: &ModelPin) -> bool {
    m.repo == pin.repo
        && m.revision == pin.revision
        && m.license == pin.license
        && variant_matches(&m.variant, pin)
}

#[tokio::test]
#[ignore = "one-shot external download; owner-cpu-run.py only"]
async fn owner_cpu_prepare() {
    let home = qualification_home("prepare");
    let pin = pin();
    let store = ModelStore::new(&home.join("models")).expect("private managed store");
    let details = store
        .inspect(InspectRequest {
            repo: pin.repo.clone(),
        })
        .await
        .unwrap_or_else(|_| panic!("inspect failed"));
    assert!(
        details.repo == pin.repo
            && details.revision == pin.revision
            && details.license.as_ref() == Some(&pin.license)
            && details.access == Access::Public
            && !details.truncated,
        "upstream identity no longer matches reviewed fixture"
    );
    let mut matching = details
        .variants
        .into_iter()
        .filter(|v| variant_matches(v, &pin));
    let exact = matching.next().expect("exact fixture metadata");
    assert!(matching.next().is_none(), "ambiguous fixture");
    let reviewed = store
        .review_download(DownloadReviewRequest {
            repo: pin.repo.clone(),
            revision: pin.revision.clone(),
            variant_id: exact.id.clone(),
        })
        .await
        .unwrap_or_else(|_| panic!("consent review failed"));
    assert!(
        !reviewed.owned
            && reviewed.resumable_bytes == 0
            && reviewed.variant == exact
            && reviewed.license == pin.license
            && reviewed.repo == pin.repo
            && reviewed.revision == pin.revision,
        "unexpected initial plan or digest"
    );
    let downloaded = store
        .download(
            DownloadRequest {
                review_id: reviewed.review_id,
                confirmed: true,
            },
            |_| true,
        )
        .await
        .unwrap_or_else(|_| panic!("download failed"));
    assert!(model_matches(&downloaded, &pin) && downloaded.integrity == Integrity::Verified);
    let verified = store
        .verify(downloaded.handle)
        .await
        .unwrap_or_else(|_| panic!("rehash failed"));
    assert!(model_matches(&verified, &pin) && verified.integrity == Integrity::Verified);
    println!("OWNER_CPU_MODEL_VERIFIED");
}

async fn wait_phase(watch: &mut watch::Receiver<Snapshot>, want: Phase, seconds: u64) -> bool {
    timeout(Duration::from_secs(seconds), async {
        loop {
            let phase = watch.borrow_and_update().phase;
            if phase == want {
                return true;
            }
            if matches!(phase, Phase::Failed | Phase::Stopped) || watch.changed().await.is_err() {
                return false;
            }
        }
    })
    .await
    .unwrap_or(false)
}

fn temp_lease_count() -> io::Result<usize> {
    fs::read_dir("/tmp")?.try_fold(0, |count, entry| {
        Ok(count
            + usize::from(
                entry?
                    .file_name()
                    .as_encoded_bytes()
                    .starts_with(b"rusty-llama-"),
            ))
    })
}

// The harness provides a new PID namespace (this test process is PID 1).
// Only this service may own a child; never scan an external host PID namespace.
fn prove_child_hip_maps() -> bool {
    let Ok(entries) = fs::read_dir("/proc") else {
        return false;
    };
    let mut seen = 0;
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if pid == 1 {
            continue;
        }
        seen += 1;
        let Ok(maps) = fs::read_to_string(entry.path().join("maps")) else {
            return false;
        };
        for name in [
            "libamdhip64.so.",
            "libhipblas.so.",
            "librocblas.so.",
            "librocsolver.so.",
        ] {
            let matched = maps
                .lines()
                .filter_map(|row| row.split_ascii_whitespace().nth(5))
                .any(|path| {
                    path.strip_prefix("/opt/rocm-7.2.1/lib/")
                        .is_some_and(|base| base.starts_with(name))
                });
            if !matched {
                return false;
            }
        }
    }
    seen == 1
}

async fn stream(services: &InferenceServices, id: &str) -> Result<usize, &'static str> {
    let grant = services
        .owned_http_grant(id)
        .map_err(|_| "ready grant unavailable")?;
    let chats = Chats::default();
    let reserved = chats
        .begin(
            ChatRequest {
                service_id: id.to_owned(),
                messages: vec![Message {
                    role: Role::User,
                    content: "Continue: Once upon a time".into(),
                }],
                settings: Settings {
                    max_tokens: Some(8),
                    temperature: Some(0.0),
                },
            },
            grant,
        )
        .map_err(|_| "chat reservation failed")?;
    let mut deltas = 0usize;
    let mut done = false;
    let output = timeout(
        Duration::from_secs(45),
        chats.stream(&reserved.request_id, |evt| {
            match evt.kind {
                Kind::Delta if evt.text.as_ref().is_some_and(|s| !s.trim().is_empty()) => {
                    deltas += 1
                }
                Kind::Done => {
                    done = matches!(evt.finish_reason, Some(Finish::Length | Finish::Stop))
                }
                _ => {}
            }
            deltas <= 128
        }),
    )
    .await;
    match output {
        Ok(Ok(())) if done && (1..=128).contains(&deltas) => Ok(deltas),
        _ => Err("bounded stream did not deliver generated text and a terminal finish"),
    }
}

#[test]
#[ignore = "container and Unix policy preflight; owner-cpu-run.py only"]
fn owner_cpu_oci_preflight() {
    let _home = qualification_home("stream");
    assert_eq!(std::process::id(), 1);
    assert!(!Path::new("/dev/kfd").exists() && !Path::new("/dev/dri").exists());
    let status = fs::read_to_string("/proc/self/status").expect("namespace status");
    for field in [
        "NoNewPrivs:\t1",
        "Seccomp:\t2",
        "CapEff:\t0000000000000000",
        "CapBnd:\t0000000000000000",
    ] {
        assert!(
            status.lines().any(|line| line == field),
            "ordinary restricted OCI policy unavailable"
        );
    }
    let net = fs::read_to_string("/proc/net/dev").expect("private network namespace");
    assert_eq!(
        net.lines()
            .skip(2)
            .map(|line| line.split(':').next().unwrap().trim())
            .collect::<Vec<_>>(),
        ["lo"]
    );
    let tmp = tempfile::Builder::new()
        .prefix("rusty-llama-qa-")
        .tempdir_in("/tmp")
        .expect("private temp");
    let socket = tmp.path().join("probe.sock");
    let listener =
        std::os::unix::net::UnixListener::bind(&socket).expect("ordinary Unix pathname socket");
    let connection =
        std::os::unix::net::UnixStream::connect(&socket).expect("private socket connect");
    let (_accepted, _) = listener.accept().expect("private socket accept");
    drop(connection);
    drop(listener);
    tmp.close().expect("owned probe cleanup");
    assert!(!socket.exists());
    println!("OWNER_CPU_OCI_PREFLIGHT");
}

#[tokio::test]
#[ignore = "native offline OCI qualification; owner-cpu-run.py only"]
async fn owner_cpu_stream() {
    let home = qualification_home("stream");
    assert_eq!(
        std::process::id(),
        1,
        "requires fresh isolated PID namespace"
    );
    assert_eq!(temp_lease_count().ok(), Some(0));
    assert!(
        !Path::new("/dev/kfd").exists() && !Path::new("/dev/dri").exists(),
        "unexpected GPU devices"
    );
    let store = ModelStore::new(&home.join("models")).expect("private managed store");
    let page = store
        .list_owned(OwnedModelsRequest::default())
        .await
        .unwrap_or_else(|_| panic!("could not inventory prepared model"));
    let [model] = page.items.as_slice() else {
        panic!("exactly one prepared model required")
    };
    assert!(page.next_cursor.is_none() && model_matches(model, &pin()));
    let exact = store
        .resolve_for_runtime(&model.handle)
        .unwrap_or_else(|_| panic!("model rehash failed"));
    assert!(model_matches(exact.receipt(), &pin()));
    let services = InferenceServices::new(Host::current(), home);
    let mut started = services
        .start(
            StartRequest {
                backend: Backend::RustyLlama,
                model_id: model.handle.as_str().into(),
                settings: ServiceSettings {
                    context_size: Some(256),
                    gpu_layers: Some(0),
                    cpu_threads: Some(2),
                },
                prompt_format: PromptFormatRequest::ModelMetadata {},
            },
            ServiceModel::from_verified_store(exact),
        )
        .unwrap_or_else(|_| panic!("engine refused accepted model or scope"));
    let ready = wait_phase(&mut started.updates, Phase::Ready, 185).await;
    let id = started.initial.id;
    let outcome = if !ready {
        Err("native readiness or Unix peer verification failed")
    } else if !started.updates.borrow().prompt_format.is_some_and(|proof| {
        let value = serde_json::to_value(proof).expect("format receipt");
        value["format"] == serde_json::to_value(BuiltInPromptFormat::ChatMl).unwrap()
            && value["provenance"]
                == serde_json::to_value(PromptFormatProvenance::MatchedModelMetadata).unwrap()
    }) {
        Err("expected automatic ChatML proof")
    } else if !prove_child_hip_maps() {
        Err("child did not load the approved ROCm ABI tree")
    } else {
        stream(&services, &id).await
    };
    let clean = services.stop(&id).is_ok()
        && wait_phase(&mut started.updates, Phase::Stopped, 8).await
        && !services.has_active_worker()
        && services.latest_ready_stopped().is_some()
        && services.owned_http_grant(&id).is_err()
        && temp_lease_count().ok() == Some(0);
    let deltas = outcome.expect("CPU inference did not qualify");
    assert!(
        clean,
        "clean stop, grant revocation and socket removal were not established"
    );
    println!("OWNER_CPU_STREAM_VERIFIED:{deltas}");
}
