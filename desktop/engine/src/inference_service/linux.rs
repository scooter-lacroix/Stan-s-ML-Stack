pub(super) mod dependency_check;
mod group;
mod verification;

use super::{
    artifact::{self, Artifact, Loader},
    random_hex, readiness, LogEntry, LogStream, MemoryApproval, Phase, ReadyConnection,
    ServiceError, ServiceFingerprint, ServiceModel, ServiceSettings, Shared, SweepSeed,
};
use super::{RUSTY_LLAMA_ARCHIVE_SHA256, RUSTY_LLAMA_SOURCE_REVISION};
use crate::{
    inference_http::{OwnedHttpGrant, Peer},
    model_store::launch_view::ModelLaunchView,
};
use group::Group;
use std::{
    collections::VecDeque,
    fs,
    io::Write,
    os::{fd::OwnedFd, unix::fs::OpenOptionsExt},
    path::{Path, PathBuf},
    process::ExitStatus,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{
    io::{self as async_io, unix::AsyncFd, AsyncBufReadExt, AsyncRead, BufReader},
    process::Command,
    sync::{mpsc, watch, OwnedSemaphorePermit},
    task::JoinHandle,
    time::{self, Instant},
};

const STARTUP: Duration = Duration::from_secs(180);
const LOG_COALESCE: Duration = Duration::from_millis(180);
const LOG_BYTES: usize = 12 * 1024;
const LINE_BYTES: usize = 2048;
const LOG_COUNT: usize = 24;

pub(super) struct RunLease {
    pub(super) prompt_format: super::PromptFormatProof,
    pub(super) memory: Option<MemoryApproval>,
    pub id: String,
    pub shared: Arc<Shared>,
    pub stop: watch::Receiver<bool>,
    pub expected_scope: Option<String>,
}

pub(super) async fn run(
    lease: RunLease,
    home: PathBuf,
    model: ServiceModel,
    settings: ServiceSettings,
    verification: OwnedSemaphorePermit,
    sweep: Option<SweepSeed>,
) {
    let mut evidence = LogTail::default();
    let mut runner = Runner {
        lease,
        logs: &mut evidence,
    };
    let (result, cleanup_uncertain) = runner.run(home, model, settings, verification, sweep).await;
    let (phase, detail) = match result {
        Ok(()) | Err(ServiceError::Canceled(_)) => (
            Phase::Stopped,
            "The owned inference service has stopped.".into(),
        ),
        Err(e) => (Phase::Failed, e.to_string()),
    };
    runner.finish(phase, detail, cleanup_uncertain);
}

struct Runner<'a> {
    lease: RunLease,
    logs: &'a mut LogTail,
}

impl Runner<'_> {
    async fn run(
        &mut self,
        home: PathBuf,
        model: ServiceModel,
        settings: ServiceSettings,
        verification: OwnedSemaphorePermit,
        sweep: Option<SweepSeed>,
    ) -> (Result<(), ServiceError>, bool) {
        let deadline = Instant::now() + STARTUP;
        let memory = self.lease.memory;
        let prepared = verification::run(
            self.lease.stop.clone(),
            deadline,
            verification,
            |reason| self.verification_interrupted(reason),
            move |check| prepare(&home, model, check, memory, sweep),
        )
        .await;
        let prepared = match prepared {
            Ok(prepared) => prepared,
            Err(error) => return (Err(error), false),
        };
        let launch = match prepared.launch(&self.lease, settings, deadline).await {
            Ok(launch) => launch,
            Err(failure) => return (Err(failure.error), failure.cleanup_uncertain),
        };
        self.update(Some(
            "Waiting for the owned local socket, model loading, and API verification…",
        ));
        let Launch {
            mut group,
            grant,
            mut messages,
            capture,
            drains,
            redactions: _auth_guard,
            artifact: _artifact_guard,
            loader: _loader_guard,
            model: _model_guard,
        } = launch;
        let outcome = self
            .monitor(&group.exited, &grant, &mut messages, &capture, deadline)
            .await;
        self.invalidate();
        let cleaned = group.clean().await;
        join_captures(drains).await;
        // Retain pending launch diagnostics on a cold crash. No chat-period
        // stdout or stderr can enter this channel after readiness publication.
        while let Ok(line) = messages.try_recv() {
            self.logs.push(line);
        }
        self.logs.truncated |= capture.dropped.load(Ordering::Relaxed);
        match cleaned {
            Ok(status) => (
                match outcome {
                    Ok(Exit::Requested) => Ok(()),
                    Ok(Exit::Child) => Err(ServiceError::Failed(exit_detail(status, self.logs))),
                    Err(e) => Err(e),
                },
                false,
            ),
            Err(e) => (Err(e), true),
        }
    }

    async fn monitor(
        &mut self,
        exited: &AsyncFd<OwnedFd>,
        grant: &ReadyConnection,
        messages: &mut mpsc::Receiver<LogEntry>,
        capture: &Capture,
        deadline: Instant,
    ) -> Result<Exit, ServiceError> {
        let readiness = readiness::wait(grant.clone(), deadline);
        tokio::pin!(readiness);
        let mut stop = self.lease.stop.clone();
        let mut starting = true;
        let mut flush = None;
        loop {
            tokio::select! {
                biased;
                // A process already exited is not a proven explicit stop,
                // even if a late Stop request and pidfd become ready together.
                result = exited.readable() => {
                    let _observed_exit = result.map_err(|_| ServiceError::Failed("The app could not observe its inference process.".into()))?;
                    return Ok(Exit::Child);
                }
                _ = stop.wait_for(|stop| *stop) => return Ok(Exit::Requested),
                result = &mut readiness, if starting => {
                    let observed_slot_context_tokens = result?;
                    capture.eligible.store(false, Ordering::Release);
                    while let Ok(line) = messages.try_recv() {
                        self.logs.push(line);
                    }
                    self.logs.truncated |= capture.dropped.load(Ordering::Relaxed);
                    if !self.publish_ready(grant.clone(), observed_slot_context_tokens) {
                        return Ok(Exit::Requested);
                    }
                    starting = false;
                    flush = None;
                }
                () = flush_logs(flush), if starting => {
                    self.logs.truncated |= capture.dropped.load(Ordering::Relaxed);
                    self.update(None);
                    flush = None;
                }
                Some(line) = messages.recv(), if starting => {
                    self.logs.push(line);
                    flush.get_or_insert_with(|| Instant::now() + LOG_COALESCE);
                }
            }
        }
    }

    fn publish_ready(
        &self,
        mut grant: ReadyConnection,
        observed_slot_context_tokens: Option<u32>,
    ) -> bool {
        let mut current = self.lease.shared.lock();
        let Some(slot) = current
            .as_mut()
            .filter(|slot| slot.snapshots.borrow().id == self.lease.id)
        else {
            return false;
        };
        if slot.snapshots.borrow().phase != Phase::Starting || *slot.stop.borrow() {
            return false;
        }
        if slot.snapshots.borrow().purpose == super::Purpose::Interactive {
            grant.observed_slot_context_tokens = observed_slot_context_tokens;
            slot.ready_baseline = Some(grant.baseline_evidence(&self.lease.id));
        }
        slot.connection = Some(grant);
        slot.snapshots.send_modify(|s| {
            s.revision += 1;
            s.phase = Phase::Ready;
            s.detail = "Model loaded and private local API verified.".into();
            self.logs.copy_to(s);
        });
        true
    }

    fn verification_interrupted(&self, reason: verification::Interruption) {
        let slot = self.lease.shared.lock();
        if let Some(slot) = slot
            .as_ref()
            .filter(|slot| slot.snapshots.borrow().id == self.lease.id)
        {
            slot.snapshots.send_if_modified(|s| {
                if !matches!(s.phase, Phase::Starting | Phase::Stopping) {
                    return false;
                }
                s.revision += 1;
                s.phase = Phase::Stopping;
                s.detail = reason.pending().into();
                true
            });
        }
    }

    fn update(&self, detail: Option<&str>) {
        let slot = self.lease.shared.lock();
        if let Some(slot) = slot
            .as_ref()
            .filter(|slot| slot.snapshots.borrow().id == self.lease.id)
        {
            slot.snapshots.send_if_modified(|s| {
                if s.phase != Phase::Starting {
                    return false;
                }
                s.revision += 1;
                if let Some(detail) = detail {
                    s.detail = detail.into();
                }
                self.logs.copy_to(s);
                true
            });
        }
    }

    fn invalidate(&self) {
        let mut slot = self.lease.shared.lock();
        if let Some(slot) = slot
            .as_mut()
            .filter(|slot| slot.snapshots.borrow().id == self.lease.id)
        {
            slot.connection = None;
            slot.stop.send_replace(true);
            slot.snapshots.send_if_modified(|s| {
                if s.phase != Phase::Ready {
                    return false;
                }
                s.revision += 1;
                s.phase = Phase::Stopping;
                s.detail = "The server stopped answering on its owned process. Reaping it…".into();
                true
            });
        }
    }

    fn finish(&self, phase: Phase, detail: String, cleanup_uncertain: bool) {
        let mut slot = self.lease.shared.lock();
        if let Some(slot) = slot
            .as_mut()
            .filter(|slot| slot.snapshots.borrow().id == self.lease.id)
        {
            slot.connection = None;
            slot.stop.send_replace(true);
            slot.cleanup_uncertain = cleanup_uncertain;
            if let (Phase::Stopped, false, Some(baseline)) =
                (phase, cleanup_uncertain, slot.ready_baseline.take())
            {
                *self.lease.shared.last_ready_stop() = Some(baseline);
            }
            slot.snapshots.send_modify(|s| {
                s.revision += 1;
                s.phase = phase;
                s.detail = detail;
                self.logs.copy_to(s);
            });
        }
    }
}

async fn flush_logs(when: Option<Instant>) {
    if let Some(when) = when {
        time::sleep_until(when).await;
    } else {
        std::future::pending::<()>().await;
    }
}

enum Exit {
    Requested,
    Child,
}

pub(super) async fn verify_runtime(
    home: PathBuf,
    stop: watch::Receiver<bool>,
    verification: OwnedSemaphorePermit,
) -> Result<(), ServiceError> {
    verification::run(
        stop,
        Instant::now() + Duration::from_secs(90),
        verification,
        |_| {},
        move |check| artifact::verify_pinned_files(&home, &|| check.checkpoint()),
    )
    .await
}

struct Prepared {
    artifact: Artifact,
    model_id: String,
    model: ModelLaunchView,
}

fn prepare(
    home: &Path,
    model: ServiceModel,
    check: &verification::Check,
    memory: Option<MemoryApproval>,
    sweep: Option<SweepSeed>,
) -> Result<Prepared, ServiceError> {
    let strict = sweep.is_some();
    let artifact = if let Some(seed) = sweep {
        model.check_sweep_case(&seed.store)?;
        check.checkpoint()?;
        seed.artifact.sweep_case(home)?
    } else {
        artifact::discover_checked(home, &|| check.checkpoint())?
    };
    check.checkpoint()?;
    if let Some(approval) = memory {
        approval.recheck(model.verified_file_bytes())?;
    }
    check.checkpoint()?;
    let model = model.launch_view(strict, || check.checkpoint().is_err());
    check.checkpoint()?;
    let (model_id, model) = model?;
    Ok(Prepared {
        artifact,
        model_id,
        model,
    })
}

struct Launch {
    group: Group,
    grant: ReadyConnection,
    messages: mpsc::Receiver<LogEntry>,
    capture: Arc<Capture>,
    drains: [JoinHandle<()>; 2],
    // Key file and stream redaction terms stay owned until process cleanup.
    redactions: Arc<Redactions>,
    artifact: Artifact,
    loader: Loader,
    model: ModelLaunchView,
}

impl Prepared {
    async fn launch(
        self,
        lease: &RunLease,
        settings: ServiceSettings,
        deadline: Instant,
    ) -> Result<Launch, group::SpawnError> {
        let check = || {
            artifact::canceled(&lease.stop)?;
            if Instant::now() >= deadline {
                return Err(verification::Interruption::Deadline.error());
            }
            Ok(())
        };
        check()?;
        let gpu_scope_sha256 = artifact::scope_digest(&self.artifact.gpu_environment);
        if lease
            .expected_scope
            .as_ref()
            .is_some_and(|required| *required != gpu_scope_sha256)
        {
            return Err(ServiceError::Stale("Effective GPU visibility changed since the reviewed baseline. No process was started.".into()).into());
        }
        let bearer: Arc<str> = random_hex::<32>()?.into();
        let directory =
            artifact::private_launch_dir("rusty-llama-key-").map_err(|_| auth_file_error())?;
        let socket = directory.path().join("api.sock");
        let key = directory.path().join("key");
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&key)
            .and_then(|mut file| writeln!(file, "{bearer}"))
            .map_err(|_| auth_file_error())?;
        let alias: Arc<str> = format!("rusty-{}", random_hex::<16>()?).into();
        let (loader, mut checks) = self.artifact.loader()?;
        add_model_checks(&mut checks, &self.model)?;
        let mut command = command(
            &self.artifact,
            &loader,
            self.model.entrypoint(),
            &key,
            &socket,
            &alias,
            (settings, lease.prompt_format.format()),
        );
        check()?;
        let mut group = Group::spawn(&mut command, Some(checks)).await?;
        let auth = Arc::new(Redactions {
            terms: [
                bearer.to_string(),
                alias.to_string(),
                directory.path().to_string_lossy().into_owned(),
                self.model.root().to_string_lossy().into_owned(),
                self.artifact.generation.to_string_lossy().into_owned(),
                loader.directory().to_string_lossy().into_owned(),
            ],
            _directory: directory,
        });
        let socket_grant = OwnedHttpGrant::new_unix(
            Peer::new(socket, group.pgid, group.exited.clone()),
            alias,
            bearer,
            lease.stop.clone(),
        )
        .map_err(|error| ServiceError::Failed(error.detail().into()))?;
        let (model_training_context_tokens, model_training_context_unverified) =
            self.model.model_training_context();
        let grant = ReadyConnection {
            backend: super::Backend::RustyLlama,
            fingerprint: Arc::new(ServiceFingerprint {
                source_revision: RUSTY_LLAMA_SOURCE_REVISION,
                artifact_sha256: RUSTY_LLAMA_ARCHIVE_SHA256,
                model_id: self.model_id,
                model_training_context_tokens,
                model_training_context_unverified,
                settings,
                prompt_format: lease.prompt_format,
                gpu_scope_sha256,
            }),
            grant: socket_grant,
            invalidation: lease.stop.clone(),
            observed_slot_context_tokens: None,
        };
        let capture = Arc::new(Capture {
            eligible: AtomicBool::new(true),
            dropped: AtomicBool::new(false),
        });
        let (feed, messages) = mpsc::channel(LOG_COUNT);
        let out = group.child.stdout.take().ok_or_else(stream_error)?;
        let err = group.child.stderr.take().ok_or_else(stream_error)?;
        let stdout = tokio::spawn(drain(
            out,
            LogStream::Stdout,
            feed.clone(),
            Arc::clone(&capture),
            Arc::clone(&auth),
        ));
        let stderr = tokio::spawn(drain(
            err,
            LogStream::Stderr,
            feed,
            Arc::clone(&capture),
            Arc::clone(&auth),
        ));
        Ok(Launch {
            group,
            grant,
            messages,
            capture,
            drains: [stdout, stderr],
            redactions: auth,
            artifact: self.artifact,
            loader,
            model: self.model,
        })
    }
}

fn add_model_checks(
    checks: &mut artifact::Checks,
    model: &ModelLaunchView,
) -> Result<(), ServiceError> {
    for (alias, metadata) in model.stamps() {
        checks.add_verified_metadata(alias, metadata).map_err(|_| {
            ServiceError::Unavailable("Could not bind every verified model descriptor for the native child. No service was started.".into())
        })?;
    }
    // A late change can only fail. Neither the parent nor the pre-exec
    // check captures a fresh stamp or rereads model bytes.
    model
        .check_open_files()
        .map_err(|error| ServiceError::Unavailable(error.message.into()))?;
    Ok(())
}

fn command(
    artifact: &Artifact,
    loader: &Loader,
    model: &Path,
    key: &Path,
    socket: &Path,
    alias: &str,
    (settings, format): (ServiceSettings, super::BuiltInPromptFormat),
) -> Command {
    // Both executable and non-system dependencies resolve only through
    // the owned aliases; the system loader still selects the host ROCm DSOs.
    let mut command = Command::new(loader.executable());
    command
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("LD_LIBRARY_PATH", loader.libraries())
        .current_dir(loader.directory())
        .arg("--host")
        .arg(socket)
        .arg("--model")
        .arg(model)
        .args(["--alias", alias, "--api-key-file"])
        .arg(key)
        .args([
            "--no-webui",
            "--no-slots",
            "--no-agent",
            "--no-ui-mcp-proxy",
            "--no-jinja",
            "--chat-template",
            format.cli_name(),
        ]);
    for (name, value) in &artifact.gpu_environment {
        command.env(name, value);
    }
    // Explicit zero is the reviewed CPU choice. Layer placement alone
    // does not exclude devices in the pinned owner runtime. Do not alter
    // the runtime's default device set or any reviewed positive offload.
    if settings.gpu_layers == Some(0) {
        command.args(["--device", "none"]);
    }
    for (flag, value) in [
        ("--ctx-size", settings.context_size),
        ("--gpu-layers", settings.gpu_layers),
        ("--threads", settings.cpu_threads),
    ] {
        if let Some(value) = value {
            command.arg(flag).arg(value.to_string());
        }
    }
    command
}

fn auth_file_error() -> ServiceError {
    ServiceError::Failed("Could not create the private local service key file.".into())
}

fn stream_error() -> ServiceError {
    ServiceError::Failed("Could not capture output from the owned process.".into())
}

struct Redactions {
    terms: [String; 6],
    _directory: tempfile::TempDir,
}

struct Capture {
    eligible: AtomicBool,
    dropped: AtomicBool,
}

async fn drain(
    input: impl AsyncRead + Unpin,
    stream: LogStream,
    out: mpsc::Sender<LogEntry>,
    capture: Arc<Capture>,
    redactions: Arc<Redactions>,
) {
    let mut reader = BufReader::new(input);
    let mut pending = Vec::with_capacity(LINE_BYTES);
    let mut overlong = false;
    while let Ok(data) = reader.fill_buf().await {
        if !capture.eligible.load(Ordering::Acquire) {
            // Do not surface request traffic or other runtime application
            // data after launch. Still drain without allocating a log line.
            let _ = async_io::copy(&mut reader, &mut async_io::sink()).await;
            return;
        }
        let line_end = data.iter().position(|&byte| byte == b'\n');
        let n = line_end.unwrap_or(data.len());
        let kept = (LINE_BYTES - pending.len()).min(n);
        pending.extend_from_slice(&data[..kept]);
        overlong |= kept < n;
        if line_end.is_some() || data.is_empty() {
            if overlong {
                capture.dropped.store(true, Ordering::Relaxed);
            } else {
                let text = sanitize(&pending, &redactions.terms);
                if !text.is_empty() && out.try_send(LogEntry { stream, text }).is_err() {
                    capture.dropped.store(true, Ordering::Relaxed);
                }
            }
            pending.clear();
            overlong = false;
        }
        let used = n + usize::from(line_end.is_some());
        if used == 0 {
            return;
        }
        reader.consume(used);
    }
}

async fn join_captures([stdout, stderr]: [JoinHandle<()>; 2]) {
    async fn finish(mut capture: JoinHandle<()>) {
        if time::timeout(Duration::from_millis(350), &mut capture)
            .await
            .is_err()
        {
            capture.abort();
            // Abort is a request, not proof the capture or its private
            // directory/pipe has dropped. Don't publish a terminal state yet.
            let _ = capture.await;
        }
    }
    tokio::join!(finish(stdout), finish(stderr));
}

fn sanitize(bytes: &[u8], redactions: &[String]) -> String {
    let mut text = String::from_utf8_lossy(bytes).into_owned();
    for hidden in redactions {
        if !hidden.is_empty() && text.contains(hidden) {
            text = text.replace(hidden, "[private]");
        }
    }
    text.retain(|ch| !ch.is_control() || ch == '\t');
    text.trim().to_owned()
}

#[derive(Default)]
struct LogTail {
    lines: VecDeque<LogEntry>,
    bytes: usize,
    truncated: bool,
}

impl LogTail {
    fn push(&mut self, line: LogEntry) {
        // Invalid UTF-8 may expand during lossy decoding.
        if line.text.len() > LOG_BYTES {
            self.truncated = true;
            return;
        }
        while self.bytes + line.text.len() > LOG_BYTES || self.lines.len() >= LOG_COUNT {
            if let Some(old) = self.lines.pop_front() {
                self.bytes -= old.text.len();
                self.truncated = true;
            }
        }
        self.bytes += line.text.len();
        self.lines.push_back(line);
    }

    fn copy_to(&self, snapshot: &mut super::Snapshot) {
        snapshot.logs = self.lines.iter().cloned().collect();
        snapshot.logs_truncated = self.truncated;
    }
}

fn exit_detail(status: ExitStatus, logs: &LogTail) -> String {
    if let Some(soname) = ["libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5"]
        .into_iter()
        .find(|soname| {
            logs.lines.iter().any(|line| {
                line.text.contains("error while loading shared libraries")
                    && line.text.contains(soname)
            })
        })
    {
        return format!("The pinned Rusty Llama binary needs {soname}, which the system loader could not find. Install the matching Rusty Stack ROCm runtime, then retry.");
    }
    format!("The owned inference process exited ({status}). Review the startup log or choose another installed model.")
}

#[cfg(test)]
mod tests;
