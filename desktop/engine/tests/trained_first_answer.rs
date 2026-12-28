#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

//! A distinct trained-model acceptance witness. Never run the opt-in stages
//! against a user's home, an alternate runtime, or an unqualified host.
use rusty_stack_desktop_engine::{
    inference_chat::{ChatEvent, ChatRequest, Chats, Finish, Kind, Message, Role, Settings},
    inference_service::{
        owner_install, Availability, Backend, BuiltInPromptFormat, InferenceServices, Phase,
        PromptFormatProvenance, PromptFormatRequest, RuntimeDependencyState, ServiceFingerprint,
        ServiceModel, ServiceSettings, Snapshot, StartRequest, Verification,
        RUSTY_LLAMA_ARCHIVE_SHA256, RUSTY_LLAMA_SOURCE_REVISION,
    },
    model_store::{
        Access, DownloadRequest, DownloadReviewRequest, Format, InspectRequest, Integrity,
        ModelStore, ModelVariant, OwnedModel, OwnedModelsRequest,
    },
    Host,
};
use std::{
    env, fs,
    io::{self, Read},
    os::unix::{
        fs::{MetadataExt, OpenOptionsExt},
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{sync::watch, time::timeout};

const PIN_JSON: &str = include_str!("../../packaging/qa/trained-first-answer-model.json");
const MARKER: &str = ".trained-first-answer-qa";
const MARKER_BYTES: &[u8] = b"trained-first-answer-v1\n";
const SETTINGS: ServiceSettings = ServiceSettings {
    context_size: Some(512),
    gpu_layers: Some(0),
    cpu_threads: Some(2),
};
const MAX_REPLY_BYTES: usize = 4096;
const MAX_DELTAS: usize = 128;

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ModelPin {
    schema: u32,
    repo: String,
    revision: String,
    base_model: String,
    license: String,
    name: String,
    bytes: u64,
    sha256: String,
    training_context: u32,
    template_sha256: String,
    card_sha256: String,
}
fn hex_of_len(s: &str, n: usize) -> bool {
    s.len() == n
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn pin() -> ModelPin {
    let p: ModelPin = serde_json::from_str(PIN_JSON).expect("compiled trained fixture pin");
    assert_eq!(p.schema, 1);
    assert_eq!(p.repo, "bartowski/SmolLM2-135M-Instruct-GGUF");
    assert_eq!(p.base_model, "HuggingFaceTB/SmolLM2-135M-Instruct");
    assert_eq!(p.license, "apache-2.0");
    assert_eq!(p.name, "SmolLM2-135M-Instruct-Q4_K_M.gguf");
    assert_eq!(p.bytes, 105_454_432);
    assert_eq!(p.training_context, 8192);
    assert!(
        hex_of_len(&p.revision, 40)
            && hex_of_len(&p.sha256, 64)
            && hex_of_len(&p.template_sha256, 64)
            && hex_of_len(&p.card_sha256, 64)
    );
    p
}

fn variant_matches(v: &ModelVariant, p: &ModelPin) -> bool {
    v.downloadable
        && v.format == Format::Gguf
        && v.architecture.as_deref() == Some("llama")
        && v.bytes == p.bytes
        && matches!(v.files.as_slice(), [f] if f.name == p.name && f.bytes == p.bytes && f.sha256 == p.sha256)
}
fn model_matches(m: &OwnedModel, p: &ModelPin) -> bool {
    m.repo == p.repo
        && m.revision == p.revision
        && m.license == p.license
        && variant_matches(&m.variant, p)
}

fn qualification_home(stage: &str) -> PathBuf {
    assert_eq!(
        env::var("RUSTY_TRAINED_FIRST_ANSWER_STAGE").as_deref(),
        Ok(stage)
    );
    let uid = unsafe { libc::getuid() };
    assert!(
        uid != 0 && unsafe { libc::geteuid() } == uid,
        "ordinary user"
    );
    let home = PathBuf::from(env::var_os("HOME").expect("private QA home"));
    assert!(home.is_absolute() && home.canonicalize().ok().as_ref() == Some(&home));
    let metadata = home.metadata().expect("private QA home exists");
    assert!(metadata.is_dir() && metadata.uid() == uid && metadata.mode() & 0o777 == 0o700);
    let marker = home.join(MARKER);
    let m = fs::symlink_metadata(&marker).expect("one explicit QA marker");
    assert!(
        m.is_file()
            && m.uid() == uid
            && m.nlink() == 1
            && m.mode() & 0o777 == 0o600
            && m.len() == MARKER_BYTES.len() as u64
    );
    assert_eq!(fs::read(marker).unwrap(), MARKER_BYTES);
    home
}

#[tokio::test]
#[ignore = "explicit trained-model prepare; one reviewed public model and held owner archive only"]
async fn trained_first_answer_prepare() {
    let home = qualification_home("prepare");
    let release = fs::read_to_string("/etc/os-release").expect("stock host release");
    assert!(release.lines().any(|line| line == "ID=ubuntu"));
    assert!(release
        .lines()
        .any(|line| matches!(line, "VERSION_ID=24.04" | "VERSION_ID=\"24.04\"")));
    assert!(!Path::new("/dev/kfd").exists() && !Path::new("/dev/dri").exists());
    assert_eq!(
        fs::read_dir(&home).unwrap().count(),
        1,
        "fresh QA directory only"
    );
    let p = pin();

    // The exact release installer, with its existing pinned hash and checked
    // publication, receives one already-held archive. No fallback executable,
    // environment substitution, downloaded ROCm tree or system installation.
    let source = PathBuf::from(
        env::var_os("RUSTY_TRAINED_FIRST_ANSWER_OWNER_ARCHIVE").expect("held exact owner archive"),
    );
    assert!(source.is_absolute() && source.canonicalize().ok().as_ref() == Some(&source));
    let archive = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(source)
        .expect("ordinary held archive");
    let m = archive.metadata().unwrap();
    assert!(m.is_file() && m.len() == owner_install::ARCHIVE_BYTES);
    let install_home = home.clone();
    let installed = tokio::task::spawn_blocking(move || {
        let review = owner_install::review_target(&install_home)?;
        owner_install::install_reviewed(&install_home, review, || Ok(archive), || false, |_| {})
    })
    .await
    .expect("joined release install")
    .expect("exact release install");
    assert_eq!(installed, owner_install::Published::Complete);

    // Production Hub inspection intentionally fails if the current public
    // revision or license has drifted. No raw URL or local synthetic store.
    let store = ModelStore::new(&home.join("models")).expect("private managed store");
    let details = store
        .inspect(InspectRequest {
            repo: p.repo.clone(),
        })
        .await
        .expect("public exact trained model inspection");
    assert!(
        details.repo == p.repo
            && details.revision == p.revision
            && details.license.as_deref() == Some(&p.license)
            && details.base_model.as_deref() == Some(&p.base_model)
            && details.access == Access::Public
            && !details.truncated
    );
    let mut matching = details
        .variants
        .into_iter()
        .filter(|v| variant_matches(v, &p));
    let exact = matching.next().expect("one exact trained artifact");
    assert!(matching.next().is_none());
    let review = store
        .review_download(DownloadReviewRequest {
            repo: p.repo.clone(),
            revision: p.revision.clone(),
            variant_id: exact.id.clone(),
        })
        .await
        .expect("fresh exact download review");
    assert!(
        !review.owned
            && review.resumable_bytes == 0
            && review.variant == exact
            && review.repo == p.repo
            && review.revision == p.revision
            && review.license == p.license
    );
    let downloaded = store
        .download(
            DownloadRequest {
                review_id: review.review_id,
                confirmed: true,
            },
            |_| true,
        )
        .await
        .expect("reviewed actual model download");
    assert!(model_matches(&downloaded, &p) && downloaded.integrity == Integrity::Verified);
    let checked = store
        .verify(downloaded.handle)
        .await
        .expect("independent model rehash");
    assert!(model_matches(&checked, &p) && checked.integrity == Integrity::Verified);
    println!("TRAINED_FIRST_ANSWER_PREPARED");
}

// Only inspect this test's own isolated PID namespace, not a live user's
// process tree. The prepared-host runner supplies the ordinary restricted OCI.
fn process_ids() -> io::Result<Vec<u32>> {
    let mut ids = Vec::new();
    for entry in fs::read_dir("/proc")? {
        if let Ok(id) = entry?.file_name().to_string_lossy().parse::<u32>() {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    Ok(ids)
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
fn confined_preflight(home: &Path) {
    assert_eq!(home, Path::new("/qa/home"));
    assert_eq!(std::process::id(), 1, "fresh private PID namespace only");
    assert_eq!(process_ids().ok(), Some(vec![1]));
    assert!(
        !Path::new("/dev/kfd").exists() && !Path::new("/dev/dri").exists(),
        "no GPU devices"
    );
    let status = fs::read_to_string("/proc/self/status").expect("owned process policy");
    for field in [
        "NoNewPrivs:\t1",
        "Seccomp:\t2",
        "CapEff:\t0000000000000000",
        "CapBnd:\t0000000000000000",
    ] {
        assert!(status.lines().any(|line| line == field));
    }
    let net = fs::read_to_string("/proc/net/dev").expect("private network namespace");
    assert_eq!(
        net.lines()
            .skip(2)
            .map(|line| line.split(':').next().unwrap().trim())
            .collect::<Vec<_>>(),
        ["lo"]
    );
    let mounts = fs::read_to_string("/proc/self/mountinfo").expect("owned mount policy");
    let ro_mount = |target: &str| {
        mounts
            .lines()
            .filter_map(|line| {
                let fields = line.split_ascii_whitespace().collect::<Vec<_>>();
                (fields.len() >= 6 && fields[4] == target).then_some(fields)
            })
            .any(|fields| fields[5].split(',').any(|f| f == "ro"))
    };
    assert!(
        ro_mount("/") && ro_mount("/opt/rocm-7.2.1"),
        "readonly exact runtime tree"
    );
    assert!(
        mounts.lines().all(|line| {
            let fields = line.split_ascii_whitespace().collect::<Vec<_>>();
            fields.len() >= 6
                && (!fields[4].starts_with("/opt/rocm-7.2.1/")
                    || fields[5].split(',').any(|flag| flag == "ro"))
        }),
        "no writable nested runtime mounts"
    );
    assert_eq!(temp_lease_count().ok(), Some(0));
    // Establish the ordinary pathname socket capability before any model launch.
    let dir = tempfile::Builder::new()
        .prefix("trained-first-answer-preflight-")
        .tempdir_in("/tmp")
        .expect("private temporary directory");
    let socket = dir.path().join("probe.sock");
    let listener = UnixListener::bind(&socket).expect("ordinary private Unix listener");
    let connection = UnixStream::connect(&socket).expect("ordinary private Unix connect");
    let (accepted, _) = listener.accept().expect("owned socket accepted");
    drop((accepted, connection, listener));
    dir.close().expect("owned socket cleanup");
    assert!(!socket.exists());
}

fn arg_pair(args: &[&[u8]], flag: &[u8], value: &[u8]) -> bool {
    args.iter().filter(|arg| **arg == flag).count() == 1
        && args.windows(2).any(|pair| pair == [flag, value])
}
fn bounded_file(path: &Path, max: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err(io::Error::other("bounded process observation exceeded"));
    }
    Ok(bytes)
}
fn process_generation(dir: &Path, pid: u32) -> Option<u64> {
    let stat = bounded_file(&dir.join("stat"), 8192).ok()?;
    let row = std::str::from_utf8(&stat).ok()?;
    if !row.starts_with(&format!("{pid} (")) {
        return None;
    }
    // The command can contain spaces or ')'; use its final delimiter.
    row.get(row.rfind(')')? + 1..)?
        .split_ascii_whitespace()
        .nth(19)?
        .parse()
        .ok()
}
fn mapped_library(row: &str, name: &str, root: &Path) -> bool {
    let fields = row.split_ascii_whitespace().collect::<Vec<_>>();
    let [_, "r-xp", _, dev, inode, raw] = fields.as_slice() else {
        return false;
    };
    let path = Path::new(raw);
    if !path
        .strip_prefix(root)
        .ok()
        .and_then(|p| p.to_str())
        .is_some_and(|base| base.starts_with(name) && !base.contains('/'))
    {
        return false;
    }
    let Ok(canonical) = path.canonicalize() else {
        return false;
    };
    if canonical.parent() != Some(root) {
        return false;
    }
    let Ok(metadata) = canonical.metadata() else {
        return false;
    };
    let Some((major, minor)) = dev.split_once(':') else {
        return false;
    };
    metadata.is_file()
        && metadata.ino() != 0
        && inode.parse::<u64>().ok() == Some(metadata.ino())
        && u32::from_str_radix(major, 16).ok() == Some(libc::major(metadata.dev()))
        && u32::from_str_radix(minor, 16).ok() == Some(libc::minor(metadata.dev()))
}
fn cpu_child_pinned() -> Option<(u32, u64)> {
    let ids = process_ids().ok()?;
    let [1, child] = ids.as_slice() else {
        return None;
    };
    let dir = PathBuf::from(format!("/proc/{child}"));
    let generation = process_generation(&dir, *child)?;
    let cmdline = bounded_file(&dir.join("cmdline"), 32 * 1024).ok()?;
    let args = cmdline
        .split(|b| *b == 0)
        .filter(|a| !a.is_empty())
        .collect::<Vec<_>>();
    if !arg_pair(&args, b"--device", b"none")
        || !arg_pair(&args, b"--gpu-layers", b"0")
        || !arg_pair(&args, b"--ctx-size", b"512")
        || !arg_pair(&args, b"--threads", b"2")
        || !arg_pair(&args, b"--chat-template", b"chatml")
        || args.iter().filter(|arg| **arg == b"--no-jinja").count() != 1
    {
        return None;
    }
    let maps = bounded_file(&dir.join("maps"), 4 * 1024 * 1024).ok()?;
    let maps = std::str::from_utf8(&maps).ok()?;
    let root = Path::new("/opt/rocm-7.2.1/lib");
    let matched = [
        "libamdhip64.so.",
        "libhipblas.so.",
        "librocblas.so.",
        "librocsolver.so.",
    ]
    .into_iter()
    .all(|name| maps.lines().any(|row| mapped_library(row, name, root)));
    if !matched || process_generation(&dir, *child) != Some(generation) {
        return None;
    }
    Some((*child, generation))
}

#[derive(Clone, Copy)]
enum Question {
    Sky,
    Banana,
}
impl Question {
    fn prompt(self) -> &'static str {
        match self {
            Self::Sky => "What color is a clear daytime sky? Answer in one word only.",
            Self::Banana => "What color is a ripe banana? Answer in one word only.",
        }
    }
    fn correct(self, text: &str) -> bool {
        // Small conservative semantic smoke, not general model quality.
        // Reject arbitrary substrings, negation, echoed questions and empty output.
        let answer = text
            .trim()
            .trim_matches(|c: char| matches!(c, '.' | '!' | '"' | '\''))
            .trim()
            .to_ascii_lowercase();
        match self {
            Self::Sky => matches!(
                answer.as_str(),
                "blue" | "the sky is blue" | "a clear daytime sky is blue"
            ),
            Self::Banana => matches!(
                answer.as_str(),
                "yellow" | "a ripe banana is yellow" | "the banana is yellow"
            ),
        }
    }
}

#[derive(Default)]
struct Reply {
    started: bool,
    finished: bool,
    bad: bool,
    visible_deltas: usize,
    deltas: usize,
    text: String,
}
impl Reply {
    fn accept(&mut self, id: &str, e: ChatEvent) -> bool {
        if self.bad || self.finished || e.request_id != id {
            self.bad = true;
            return false;
        }
        let valid = match e.kind {
            Kind::Start
                if e.text.is_none() && e.finish_reason.is_none() && e.measurement.is_none() =>
            {
                if self.started {
                    false
                } else {
                    self.started = true;
                    true
                }
            }
            Kind::Delta if self.started && e.finish_reason.is_none() && e.measurement.is_none() => {
                if let Some(s) = e.text {
                    if self.deltas == MAX_DELTAS
                        || self.text.len().saturating_add(s.len()) > MAX_REPLY_BYTES
                    {
                        false
                    } else {
                        self.deltas += 1;
                        self.visible_deltas += usize::from(!s.trim().is_empty());
                        self.text.push_str(&s);
                        true
                    }
                } else {
                    false
                }
            }
            Kind::Done
                if self.started
                    && e.finish_reason == Some(Finish::Stop)
                    && e.text.is_none()
                    && e.measurement.is_none() =>
            {
                self.finished = true;
                true
            }
            _ => false,
        };
        self.bad |= !valid;
        valid
    }
    fn qualifies(&self, question: Question) -> bool {
        self.started
            && self.finished
            && !self.bad
            && self.visible_deltas > 0
            && question.correct(&self.text)
    }
}

async fn answer(
    services: &InferenceServices,
    service_id: &str,
    question: Question,
) -> Result<usize, &'static str> {
    let grant = services
        .owned_http_grant(service_id)
        .map_err(|_| "owned grant unavailable")?;
    let chats = Chats::default();
    let reservation = chats
        .begin(
            ChatRequest {
                service_id: service_id.to_owned(),
                messages: vec![Message {
                    role: Role::User,
                    content: question.prompt().into(),
                }],
                settings: Settings {
                    max_tokens: Some(16),
                    temperature: Some(0.0),
                },
            },
            grant,
        )
        .map_err(|_| "chat reservation refused")?;
    let mut reply = Reply::default();
    let result = timeout(
        Duration::from_secs(50),
        chats.stream(&reservation.request_id, |event| {
            reply.accept(&reservation.request_id, event)
        }),
    )
    .await;
    if !matches!(result, Ok(Ok(()))) {
        let _ = chats.cancel(&reservation.request_id);
        return Err("owned stream failed or timed out");
    }
    if !reply.qualifies(question) {
        return Err("trained output did not meet semantic smoke");
    }
    Ok(reply.visible_deltas)
}

async fn wait_phase(rx: &mut watch::Receiver<Snapshot>, phase: Phase, seconds: u64) -> bool {
    timeout(Duration::from_secs(seconds), async {
        loop {
            let current = rx.borrow_and_update().phase;
            if current == phase {
                return true;
            }
            if matches!(current, Phase::Failed | Phase::Stopped) || rx.changed().await.is_err() {
                return false;
            }
        }
    })
    .await
    .unwrap_or(false)
}
fn valid_fingerprint(f: &ServiceFingerprint, id: &str) -> bool {
    f.source_revision == RUSTY_LLAMA_SOURCE_REVISION
        && f.artifact_sha256 == RUSTY_LLAMA_ARCHIVE_SHA256
        && f.model_id == id
        && f.settings == SETTINGS
        && serde_json::to_value(f.prompt_format).ok().is_some_and(|v| {
            v["format"] == serde_json::to_value(BuiltInPromptFormat::ChatMl).unwrap()
                && v["provenance"]
                    == serde_json::to_value(PromptFormatProvenance::MatchedModelMetadata).unwrap()
        })
}

#[tokio::test]
#[ignore = "explicit trained First Answer; restricted prepared OCI with exact ROCm and private socket"]
async fn trained_first_answer_stream() {
    let home = qualification_home("stream");
    confined_preflight(&home);
    let p = pin();
    let store = ModelStore::new(&home.join("models")).expect("private prepared model store");
    let page = store
        .list_owned(OwnedModelsRequest::default())
        .await
        .expect("prepared model inventory");
    let [model] = page.items.as_slice() else {
        panic!("exactly one trained model required")
    };
    assert!(page.next_cursor.is_none() && model_matches(model, &p));
    let exact = store
        .resolve_for_runtime(&model.handle)
        .expect("exact model rehash");
    assert!(model_matches(exact.receipt(), &p));
    let model_id = model.handle.as_str().to_owned();
    let services = InferenceServices::new(Host::current(), home);
    let (_hold, stop) = watch::channel(false);
    let runtime = services
        .verify_runtime(stop.clone())
        .await
        .expect("pinned runtime rehash");
    let provenance = runtime.provenance.expect("pinned runtime provenance");
    assert_eq!(runtime.state, Availability::Available);
    assert_eq!(provenance.verification, Verification::PinnedArtifact);
    assert_eq!(provenance.revision, RUSTY_LLAMA_SOURCE_REVISION);
    assert_eq!(provenance.artifact_sha256, RUSTY_LLAMA_ARCHIVE_SHA256);
    assert_eq!(
        services
            .check_runtime_dependencies(stop)
            .await
            .expect("native loader probe")
            .state,
        RuntimeDependencyState::ResolvedAtCheck
    );
    let mut started = services
        .start(
            StartRequest {
                backend: Backend::RustyLlama,
                model_id: model_id.clone(),
                settings: SETTINGS,
                prompt_format: PromptFormatRequest::ModelMetadata {},
            },
            ServiceModel::from_verified_store(exact),
        )
        .expect("reviewed CPU-only start admitted");
    let id = started.initial.id;
    // No early assertion/panic after admission: stop and confirm cleanup even
    // on readiness, identity or semantic failures.
    let outcome = async {
        if !wait_phase(&mut started.updates, Phase::Ready, 185).await {
            return Err("native worker did not reach authenticated Ready");
        }
        let ready = services
            .ready_connection(&id)
            .map_err(|_| "owned ready identity")?;
        let fingerprint = ready.fingerprint().clone();
        let child = cpu_child_pinned().ok_or("owned CPU child mapping or flags unavailable")?;
        if ready.backend() != Backend::RustyLlama || !valid_fingerprint(&fingerprint, &model_id) {
            return Err("runtime, model, CPU launch or mapped ROCm witness failed");
        }
        let sky = answer(&services, &id, Question::Sky).await?;
        let banana = answer(&services, &id, Question::Banana).await?;
        if cpu_child_pinned() != Some(child) {
            return Err("owned CPU child changed");
        }
        Ok((fingerprint, sky, banana))
    }
    .await;
    let requested = services.stop(&id).is_ok();
    let stopped = wait_phase(&mut started.updates, Phase::Stopped, 8).await;
    let cleanup = requested
        && stopped
        && !services.has_active_worker()
        && services.owned_http_grant(&id).is_err()
        && temp_lease_count().ok() == Some(0)
        && process_ids().ok() == Some(vec![1]);
    assert!(
        cleanup,
        "owned worker stop, reap, grant or socket cleanup unconfirmed"
    );
    let (fingerprint, sky, banana) = outcome.expect("trained model did not qualify");
    let receipt = services
        .latest_ready_stopped()
        .expect("exact stopped receipt");
    assert_eq!(receipt.service_id, id);
    assert_eq!(receipt.fingerprint, fingerprint);
    println!("TRAINED_FIRST_ANSWER_VERIFIED:2:{sky}:{banana}");
}

#[test]
fn trained_pin_is_distinct_from_random_owner_fixture() {
    let trained = pin();
    let owner: serde_json::Value =
        serde_json::from_str(include_str!("../../packaging/qa/owner-cpu-manifest.json")).unwrap();
    assert_ne!(owner["model"]["repo"].as_str(), Some(trained.repo.as_str()));
    assert_ne!(
        owner["model"]["sha256"].as_str(),
        Some(trained.sha256.as_str())
    );
    assert_eq!(
        owner["fork"]["revision"].as_str(),
        Some(RUSTY_LLAMA_SOURCE_REVISION)
    );
    assert_eq!(
        owner["fork"]["sha256"].as_str(),
        Some(RUSTY_LLAMA_ARCHIVE_SHA256)
    );
}
#[test]
fn semantic_smoke_is_not_a_substring_or_empty_check() {
    assert!(Question::Sky.correct("Blue."));
    assert!(Question::Banana.correct("The banana is yellow."));
    for bad in [
        "",
        "not blue",
        "the sky is blue and yellow",
        "blue?",
        Question::Sky.prompt(),
    ] {
        assert!(!Question::Sky.correct(bad));
    }
    assert!(!Question::Banana.correct("blue"));
}
#[test]
fn exact_cpu_flag_pairs_reject_duplicates_and_wrong_values() {
    assert!(arg_pair(&[b"--device", b"none"], b"--device", b"none"));
    assert!(!arg_pair(
        &[b"--device", b"none", b"--device", b"0"],
        b"--device",
        b"none"
    ));
    assert!(!arg_pair(&[b"--gpu-layers", b"8"], b"--gpu-layers", b"0"));
}
#[test]
fn reply_rejects_missing_terminal_wrong_request_or_truncation() {
    let event = |id: &str, kind, text: Option<&str>, finish_reason| ChatEvent {
        request_id: id.into(),
        kind,
        text: text.map(str::to_owned),
        detail: None,
        finish_reason,
        measurement: None,
    };
    let mut r = Reply::default();
    assert!(r.accept("one", event("one", Kind::Start, None, None)));
    assert!(r.accept("one", event("one", Kind::Delta, Some("Blue"), None)));
    assert!(!r.qualifies(Question::Sky));
    assert!(r.accept("one", event("one", Kind::Done, None, Some(Finish::Stop))));
    assert!(r.qualifies(Question::Sky));
    assert!(!r.accept("one", event("one", Kind::Done, None, Some(Finish::Stop))));
    assert!(!r.qualifies(Question::Sky));
    let mut r = Reply::default();
    assert!(!r.accept("one", event("two", Kind::Start, None, None)));
    let mut r = Reply::default();
    assert!(r.accept("one", event("one", Kind::Start, None, None)));
    assert!(r.accept("one", event("one", Kind::Delta, Some("Blue"), None)));
    assert!(!r.accept("one", event("one", Kind::Done, None, Some(Finish::Length))));
    assert!(!r.qualifies(Question::Sky));
    let mut r = Reply::default();
    assert!(r.accept("one", event("one", Kind::Start, None, None)));
    assert!(!r.accept(
        "one",
        event(
            "one",
            Kind::Delta,
            Some(&"x".repeat(MAX_REPLY_BYTES + 1)),
            None
        )
    ));
    assert!(!r.qualifies(Question::Sky));
}

#[test]
fn loaded_library_mapping_binds_executable_segment_to_exact_inode() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    let path = root.join("libamdhip64.so.7");
    fs::write(&path, b"inert identity control").unwrap();
    let m = path.metadata().unwrap();
    let dev = format!("{:x}:{:x}", libc::major(m.dev()), libc::minor(m.dev()));
    let row = format!("01-02 r-xp 0 {dev} {} {}", m.ino(), path.display());
    assert!(mapped_library(&row, "libamdhip64.so.", &root));
    assert!(!mapped_library(
        &format!("{row} (deleted)"),
        "libamdhip64.so.",
        &root
    ));
    assert!(!mapped_library(
        &row.replace("r-xp", "r--p"),
        "libamdhip64.so.",
        &root
    ));
    assert!(!mapped_library(
        &format!("01-02 r-xp 0 {dev} 1 {}", path.display()),
        "libamdhip64.so.",
        &root
    ));
    assert!(!mapped_library(&row, "librocblas.so.", &root));
}
