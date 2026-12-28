//! Explicit localhost text APIs for one reviewed Rusty Llama worker.
mod routes;
use routes::Endpoint;
pub use routes::LocalServeProtocols;
mod wire;
#[cfg(test)]
pub(crate) use wire::authorized_roundtrip_fixture;

use crate::{
    inference_chat::{Chats, MessagesError, ServeAdmission},
    inference_service::{
        Backend, InferenceServices, ReadyConnection, ServiceFingerprint,
        RUSTY_LLAMA_ARCHIVE_SHA256, RUSTY_LLAMA_SOURCE_REVISION,
    },
};
use serde::Serialize;
use std::{
    fmt,
    future::Future,
    io,
    net::{Ipv4Addr, SocketAddrV4},
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncWrite},
    net::TcpListener,
    sync::watch,
    time::timeout,
};

pub const DEFAULT_PORT: u16 = 8080;
const SETTLEMENT: Duration = Duration::from_secs(20);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum LocalServePhase {
    Serving,
    Stopping,
    Settling,
    Stopped,
    CleanupUnconfirmed,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalServeStatus {
    pub protocols: LocalServeProtocols,
    pub session_id: String,
    pub service_id: String,
    pub port: u16,
    pub phase: LocalServePhase,
    pub can_reveal_key: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum LocalServeError {
    Unsupported,
    InvalidPort,
    Busy,
    NotReady,
    BindFailed,
    PortInUse,
    StaleSession,
    KeyUnavailable,
    Unavailable,
}

impl LocalServeError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported",
            Self::InvalidPort => "invalidPort",
            Self::Busy => "busy",
            Self::NotReady => "notReady",
            Self::BindFailed => "bindFailed",
            Self::PortInUse => "portInUse",
            Self::StaleSession => "staleSession",
            Self::KeyUnavailable => "keyUnavailable",
            Self::Unavailable => "unavailable",
        }
    }
}

impl fmt::Display for LocalServeError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::Unsupported => "Local Serve is unavailable on this system.",
            Self::InvalidPort => "Choose a local port between 1024 and 65535.",
            Self::Busy => "Finish Playground work or stop the current Serve session first.",
            Self::NotReady => "Review the exact ready Rusty Llama worker again. An unconfirmed earlier reply requires stopping it first.",
            Self::BindFailed => "Could not open the requested localhost port.",
            Self::PortInUse => "That localhost port is already in use.",
            Self::StaleSession => "This Serve session is no longer the current one.",
            Self::KeyUnavailable => "This key is no longer available to reveal.",
            Self::Unavailable => "Local Serve could not reserve a private session.",
        })
    }
}

impl std::error::Error for LocalServeError {}

/// Consumed native proof of the exact Ready selection. Never serialized.
pub struct LocalServeReview {
    protocols: LocalServeProtocols,
    service_id: String,
    port: u16,
    fingerprint: ServiceFingerprint,
}

impl LocalServeReview {
    pub fn service_id(&self) -> &str {
        &self.service_id
    }
    pub fn port(&self) -> u16 {
        self.port
    }
    pub fn fingerprint(&self) -> &ServiceFingerprint {
        &self.fingerprint
    }
}

pub struct LocalServe {
    chats: Arc<Chats>,
    core: Arc<Core>,
}

struct Core {
    services: Arc<InferenceServices>,
    state: Mutex<Option<Session>>,
}

struct Session {
    status: LocalServeStatus,
    key: Option<wire::Secret>,
    stop: watch::Sender<bool>,
    worker_invalidated: watch::Receiver<bool>,
    revoked: watch::Receiver<bool>,
    admission: Option<Arc<ServeAdmission>>,
    runtime: tokio::runtime::Handle,
}

impl Session {
    fn live(&self) -> bool {
        self.status.phase == LocalServePhase::Serving
            && !raised_or_closed(&self.worker_invalidated)
            && !raised_or_closed(&self.revoked)
    }

    fn snapshot(&self) -> LocalServeStatus {
        let mut status = self.status.clone();
        if !self.live() {
            status.can_reveal_key = false;
            if status.phase == LocalServePhase::Serving {
                status.phase = LocalServePhase::Stopping;
            }
        }
        status
    }

    fn close_key(&mut self) {
        self.status.can_reveal_key = false;
        self.key.take();
    }

    fn request_stop(&mut self) {
        self.close_key();
        self.status.phase = LocalServePhase::Stopping;
        self.stop.send_replace(true);
    }
}

fn raised_or_closed(signal: &watch::Receiver<bool>) -> bool {
    *signal.borrow() || signal.has_changed().is_err()
}

async fn ending(signal: &mut watch::Receiver<bool>) {
    let _ = signal.wait_for(|stop| *stop).await;
}

fn checked_port(port: u16) -> Result<(), LocalServeError> {
    if port < 1024 {
        Err(LocalServeError::InvalidPort)
    } else {
        Ok(())
    }
}

fn valid_session_id(id: &str) -> bool {
    id.len() == 32
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn bind_failure(error: io::Error) -> LocalServeError {
    if error.kind() == io::ErrorKind::AddrInUse {
        LocalServeError::PortInUse
    } else {
        LocalServeError::BindFailed
    }
}

impl Core {
    fn lock(&self) -> MutexGuard<'_, Option<Session>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn ready(&self, service_id: &str) -> Result<ReadyConnection, LocalServeError> {
        let ready = self
            .services
            .ready_connection(service_id)
            .map_err(|_| LocalServeError::NotReady)?;
        let trusted = ready.fingerprint();
        if ready.backend() != Backend::RustyLlama
            || trusted.source_revision != RUSTY_LLAMA_SOURCE_REVISION
            || trusted.artifact_sha256 != RUSTY_LLAMA_ARCHIVE_SHA256
            || ready.owned_http_grant().is_err()
        {
            return Err(LocalServeError::NotReady);
        }
        Ok(ready)
    }

    fn is_authorized(&self, exact_id: &str, candidate: &[u8]) -> bool {
        self.lock().as_ref().is_some_and(|session| {
            session.status.session_id == exact_id
                && session.live()
                && session
                    .key
                    .as_ref()
                    .is_some_and(|key| key.matches(candidate))
        })
    }
}

fn current_session<'a>(
    state: &'a mut Option<Session>,
    id: &str,
) -> Result<&'a mut Session, LocalServeError> {
    state
        .as_mut()
        .filter(|s| s.status.session_id == id)
        .ok_or(LocalServeError::StaleSession)
}

impl LocalServe {
    pub fn new(chats: Arc<Chats>, services: Arc<InferenceServices>) -> Self {
        Self {
            chats,
            core: Arc::new(Core {
                services,
                state: Mutex::new(None),
            }),
        }
    }

    pub fn review(&self, service_id: &str, port: u16) -> Result<LocalServeReview, LocalServeError> {
        self.review_with_protocols(service_id, port, LocalServeProtocols::default())
    }

    pub fn review_with_protocols(
        &self,
        service_id: &str,
        port: u16,
        protocols: LocalServeProtocols,
    ) -> Result<LocalServeReview, LocalServeError> {
        if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            return Err(LocalServeError::Unsupported);
        }
        checked_port(port)?;
        let ready = self.core.ready(service_id)?;
        Ok(LocalServeReview {
            protocols,
            service_id: service_id.to_owned(),
            port,
            fingerprint: ready.fingerprint().clone(),
        })
    }

    /// The ID is the Tauri one-use native review ID, not client input.
    pub async fn start(
        &self,
        session_id: &str,
        review: LocalServeReview,
        revoked: watch::Receiver<bool>,
    ) -> Result<LocalServeStatus, LocalServeError> {
        self.start_with(session_id, review, revoked, |address| async move {
            TcpListener::bind(address).await
        })
        .await
    }

    async fn start_with<L, Open>(
        &self,
        session_id: &str,
        review: LocalServeReview,
        revoked: watch::Receiver<bool>,
        bind: impl FnOnce(SocketAddrV4) -> Open,
    ) -> Result<LocalServeStatus, LocalServeError>
    where
        L: Listener,
        Open: Future<Output = io::Result<L>>,
    {
        if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            return Err(LocalServeError::Unsupported);
        }
        checked_port(review.port)?;
        if !valid_session_id(session_id) || raised_or_closed(&revoked) {
            return Err(LocalServeError::StaleSession);
        }
        {
            let state = self.core.lock();
            if let Some(old) = state.as_ref() {
                if old.status.session_id == session_id {
                    return Err(LocalServeError::StaleSession);
                }
                if old.status.phase != LocalServePhase::Stopped {
                    return Err(LocalServeError::Busy);
                }
            }
        }
        let before = self.core.ready(&review.service_id)?;
        if before.fingerprint() != &review.fingerprint {
            return Err(LocalServeError::NotReady);
        }
        let mut admission = self
            .chats
            .reserve_for_local_serve(&before.invalidated())
            .map_err(|error| match error {
                MessagesError::Busy => LocalServeError::Busy,
                MessagesError::Runtime(crate::inference_http::HttpError::Stopped) => {
                    LocalServeError::NotReady
                }
                _ => LocalServeError::Unavailable,
            })?;
        let listener = bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, review.port))
            .await
            .map_err(bind_failure)?;
        let ready = self.core.ready(&review.service_id)?;
        let invalidated = ready.invalidated();
        if ready.fingerprint() != &review.fingerprint
            || !invalidated.same_channel(&before.invalidated())
        {
            return Err(LocalServeError::NotReady);
        }
        let key = wire::Secret::new()?;
        let runtime =
            tokio::runtime::Handle::try_current().map_err(|_| LocalServeError::Unavailable)?;
        let (stop, stopped) = watch::channel(false);
        let status = LocalServeStatus {
            protocols: review.protocols,
            session_id: session_id.to_owned(),
            service_id: review.service_id,
            port: review.port,
            phase: LocalServePhase::Serving,
            can_reveal_key: true,
        };
        {
            let mut state = self.core.lock();
            if raised_or_closed(&revoked) || raised_or_closed(&invalidated) {
                return Err(LocalServeError::StaleSession);
            }
            admission.arm();
            *state = Some(Session {
                status: status.clone(),
                key: Some(key),
                stop,
                worker_invalidated: invalidated.clone(),
                revoked: revoked.clone(),
                admission: Some(Arc::new(admission)),
                runtime: runtime.clone(),
            });
            let supervisor = Supervisor::new(self.core.clone(), status.clone());
            runtime.spawn(supervisor.run(listener, ready, stopped, invalidated, revoked));
        }
        Ok(status)
    }

    pub fn status(&self) -> Option<LocalServeStatus> {
        self.core.lock().as_ref().map(Session::snapshot)
    }

    pub fn reveal_key(&self, session_id: &str) -> Result<String, LocalServeError> {
        let mut state = self.core.lock();
        let session = current_session(&mut state, session_id)?;
        if !session.live() || !session.status.can_reveal_key {
            return Err(LocalServeError::KeyUnavailable);
        }
        let key = session
            .key
            .as_ref()
            .ok_or(LocalServeError::KeyUnavailable)?
            .reveal();
        session.status.can_reveal_key = false;
        Ok(key)
    }

    /// Acknowledges the exact requested stop; polls may still see settlement.
    pub fn stop(&self, session_id: &str) -> Result<LocalServeStatus, LocalServeError> {
        let mut state = self.core.lock();
        let session = current_session(&mut state, session_id)?;
        match session.status.phase {
            LocalServePhase::Serving => session.request_stop(),
            LocalServePhase::CleanupUnconfirmed => {
                session.status.phase = LocalServePhase::Settling;
                let supervisor = Supervisor::new(self.core.clone(), session.status.clone());
                // A synchronous main-thread Stop need not enter Tokio.
                session.runtime.spawn(supervisor.settle());
            }
            LocalServePhase::Stopping | LocalServePhase::Settling | LocalServePhase::Stopped => {}
        }
        Ok(session.snapshot())
    }
}

impl Drop for LocalServe {
    fn drop(&mut self) {
        if let Some(session) = self.core.lock().as_mut() {
            if session.status.phase == LocalServePhase::Serving {
                session.request_stop();
            }
        }
    }
}

trait Listener: Send + Sync + 'static {
    type Stream: AsyncRead + AsyncWrite + Unpin + Send;
    fn next(&self) -> impl Future<Output = io::Result<Self::Stream>> + Send;
}

impl Listener for TcpListener {
    type Stream = tokio::net::TcpStream;
    async fn next(&self) -> io::Result<Self::Stream> {
        loop {
            let (stream, from) = self.accept().await?;
            if from.ip() == Ipv4Addr::LOCALHOST {
                return Ok(stream);
            }
        }
    }
}

struct Supervisor {
    core: Arc<Core>,
    exact: LocalServeStatus,
    finished: bool,
}

impl Supervisor {
    fn new(core: Arc<Core>, exact: LocalServeStatus) -> Self {
        Self {
            core,
            exact,
            finished: false,
        }
    }

    async fn run<L: Listener>(
        self,
        listener: L,
        ready: ReadyConnection,
        stopped: watch::Receiver<bool>,
        mut invalidated: watch::Receiver<bool>,
        mut revoked: watch::Receiver<bool>,
    ) {
        let admission = current_session(&mut self.core.lock(), &self.exact.session_id)
            .ok()
            .and_then(|s| s.admission.clone());
        if let Some(admission) = admission {
            let mut stop = stopped.clone();
            tokio::select! {
                biased;
                _ = ending(&mut stop) => {}
                _ = ending(&mut invalidated) => {}
                _ = ending(&mut revoked) => {}
                _ = self.serve(&listener, &admission, &ready, stopped) => {}
            }
        }
        // A closed listener and dropped request are not native terminal proof.
        drop(listener);
        if let Ok(session) = current_session(&mut self.core.lock(), &self.exact.session_id) {
            session.close_key();
            session.status.phase = LocalServePhase::Settling;
        }
        self.settle().await;
    }

    async fn serve<L: Listener>(
        &self,
        listener: &L,
        admission: &ServeAdmission,
        ready: &ReadyConnection,
        canceled: watch::Receiver<bool>,
    ) {
        // One socket/one generation, no unbounded queue or per-client tasks.
        while let Ok(stream) = listener.next().await {
            let mut request_cancel = canceled.clone();
            let end = wire::serve_one(
                stream,
                self.exact.port,
                self.exact.protocols,
                |key| self.core.is_authorized(&self.exact.session_id, key),
                move |api, raw| async move {
                    match api {
                        Endpoint::Messages => admission
                            .complete(ready, &raw, &mut request_cancel)
                            .await
                            .map(wire::Answer::Messages)
                            .map_err(wire::Error::Messages),
                        Endpoint::ChatCompletions => admission
                            .complete_chat_completions(ready, &raw, &mut request_cancel)
                            .await
                            .map(wire::Answer::Chat)
                            .map_err(wire::Error::Chat),
                        Endpoint::Responses => admission
                            .complete_responses(ready, &raw, &mut request_cancel)
                            .await
                            .map(wire::Answer::Responses)
                            .map_err(wire::Error::Responses),
                    }
                },
            )
            .await;
            if end == wire::Disposition::Retire {
                break;
            }
        }
    }

    async fn settle(mut self) {
        // A stale ID cannot stop a replacement. The service manager admits
        // replacements only after confirmed old cleanup.
        let _ = self.core.services.stop(&self.exact.service_id);
        let confirmed = matches!(
            timeout(
                SETTLEMENT,
                self.core
                    .services
                    .wait_after_stopping_messages(&self.exact.service_id)
            )
            .await,
            Ok(Ok(()))
        );
        self.record(confirmed);
        self.finished = true;
    }

    fn record(&self, confirmed: bool) {
        if let Ok(session) = current_session(&mut self.core.lock(), &self.exact.session_id) {
            session.close_key();
            if confirmed {
                if let Some(admission) = session.admission.take() {
                    admission.release_after_settlement();
                }
                session.status.phase = LocalServePhase::Stopped;
            } else {
                session.status.phase = LocalServePhase::CleanupUnconfirmed;
            }
        }
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.core.services.stop(&self.exact.service_id);
            self.record(false);
        }
    }
}

#[cfg(test)]
mod tests;
