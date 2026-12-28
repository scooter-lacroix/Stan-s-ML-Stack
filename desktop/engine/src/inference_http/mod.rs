//! Native transport for programs started by the service manager. The renderer
//! cannot construct a grant or choose a path, port, host, header or credential.
//! Reconnect is intentionally absent: model identity and subsequent prompts
//! share one HTTP/1 connection, not a separately resolved loopback listener.
mod accounting;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod peer;
mod sse;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{body::Incoming, client::conn::http1, header, Method, Request, Response};
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
use hyper_util::rt::TokioIo;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use peer::Peer;
use serde_json::Value;
use std::{future::Future, sync::Arc};
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::{
    sync::watch,
    task::JoinHandle,
    time::{timeout_at, Instant},
};

const MAX_INFO: usize = 128 * 1024;
const MAX_JSON: usize = 4 * 1024 * 1024;
const MAX_REQUEST: usize = 2 * 1024 * 1024;
// Bound wire work independently of the decoded transcript. A long sequence of
// keepalives or empty data need not allocate much, but must not run indefinitely.
const MAX_STREAM_WIRE: usize = 48 * 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HttpError {
    Canceled,
    Stopped,
    Timeout,
    Unavailable,
    Unauthorized,
    Unprotected,
    Refused,
    ContextTooLarge,
    WrongService,
    Protocol,
    Incomplete,
    Limit,
}
impl HttpError {
    pub fn detail(self) -> &'static str {
        match self {
    Self::Canceled=>"Request canceled.",Self::Stopped=>"The selected service stopped or changed.",
    Self::Timeout=>"The local service did not respond before the request deadline.",
    Self::Unavailable=>"Could not connect to the selected local service.",
    Self::Unauthorized=>"The service did not accept the private session credential.",
    Self::Unprotected=>"The owned runtime did not protect the private API. No prompt was sent.",
    Self::Refused=>"The local runtime declined this request. Check the model’s chat template, context and settings.",
    Self::ContextTooLarge=>"The complete prompt and requested reply do not fit this runtime. No response was generated.",
    Self::WrongService=>"The local endpoint did not prove the expected owned service and model. No prompt was sent.",
    Self::Protocol=>"The local runtime returned an unrecognized response.",
    Self::Incomplete=>"The local stream ended without a complete result.",
    Self::Limit=>"The response exceeded the selected request’s local memory budget."
}
    }
}
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
#[derive(Clone)]
enum Target {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Unix(Peer),
    // Real TCP protocol fixtures are compiled only into unit tests.
    #[cfg(test)]
    TcpFixture(u16),
}

// Unsupported compiled platforms have no native grant constructor and
// keep only the shared typed protocol/availability API.
#[cfg(not(any(test, all(target_os = "linux", target_arch = "x86_64"))))]
#[derive(Clone)]
struct Target;

impl Target {
    async fn open(&self) -> Result<Wired, HttpError> {
        #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
        match self {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::Unix(peer) => peer.open().await,
            #[cfg(test)]
            Self::TcpFixture(port) => {
                let io = tokio::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, *port))
                    .await
                    .map_err(|_| HttpError::Unavailable)?;
                let host = header::HeaderValue::from_str(&format!("127.0.0.1:{port}"))
                    .map_err(|_| HttpError::Protocol)?;
                handshake(io, host).await
            }
        }
        #[cfg(not(any(test, all(target_os = "linux", target_arch = "x86_64"))))]
        Err(HttpError::Unavailable)
    }

    async fn exited(&self) {
        #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
        match self {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::Unix(peer) => peer.exited().await,
            #[cfg(test)]
            Self::TcpFixture(_) => std::future::pending::<()>().await,
        }
        #[cfg(not(any(test, all(target_os = "linux", target_arch = "x86_64"))))]
        std::future::pending::<()>().await;
    }
}

#[derive(Clone)]
pub struct OwnedHttpGrant {
    target: Target,
    alias: Arc<str>,
    bearer: Arc<str>,
    ended: watch::Receiver<bool>,
    prompt_format: Option<crate::inference_service::PromptFormatProof>,
}
impl OwnedHttpGrant {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn new_unix(
        peer: Peer,
        alias: Arc<str>,
        bearer: Arc<str>,
        ended: watch::Receiver<bool>,
    ) -> Result<Self, HttpError> {
        Self::new_target(Target::Unix(peer), alias, bearer, ended)
    }

    #[cfg(test)]
    pub fn new(
        port: u16,
        alias: Arc<str>,
        bearer: Arc<str>,
        ended: watch::Receiver<bool>,
    ) -> Result<Self, HttpError> {
        if port == 0 {
            return Err(HttpError::Protocol);
        }
        Self::new_target(Target::TcpFixture(port), alias, bearer, ended)
    }

    // The Rust-owned endpoint, alias and credential cannot be deserialized or debug-printed.
    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    fn new_target(
        target: Target,
        alias: Arc<str>,
        bearer: Arc<str>,
        ended: watch::Receiver<bool>,
    ) -> Result<Self, HttpError> {
        if alias.is_empty()
            || alias.len() > 512
            || alias.chars().any(char::is_control)
            || bearer.is_empty()
            || bearer.len() > 512
            || !bearer.bytes().all(|b| b.is_ascii_graphic() && b != b',')
        {
            return Err(HttpError::Protocol);
        }
        Ok(Self {
            target,
            alias,
            bearer,
            ended,
            prompt_format: None,
        })
    }
    pub(crate) fn with_prompt_format(
        mut self,
        proof: crate::inference_service::PromptFormatProof,
    ) -> Self {
        self.prompt_format = Some(proof);
        self
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn prompt_format_proof(
        &self,
    ) -> Option<crate::inference_service::PromptFormatProof> {
        self.prompt_format
    }

    pub(crate) fn fixed_system_preamble(&self) -> Option<&'static str> {
        self.prompt_format
            .and_then(crate::inference_service::PromptFormatProof::fixed_system_preamble)
    }

    pub(crate) fn worker_identity(&self) -> watch::Receiver<bool> {
        self.ended.clone()
    }

    pub fn model_alias(&self) -> &str {
        &self.alias
    }
}
#[derive(Clone, Copy)]
pub enum JsonEndpoint {
    Tokenize,
}
#[derive(Clone, Copy)]
pub enum SseEndpoint {
    ChatCompletion,
    Completion,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SseEnd {
    Done,
    Eof,
}
type Outgoing = Full<Bytes>;
struct Wired {
    host: header::HeaderValue,
    sender: http1::SendRequest<Outgoing>,
    driver: JoinHandle<()>,
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
async fn handshake(
    io: impl AsyncRead + AsyncWrite + Unpin + Send + 'static,
    host: header::HeaderValue,
) -> Result<Wired, HttpError> {
    let (sender, connection) = http1::Builder::new()
        .max_buf_size(32768)
        .handshake(TokioIo::new(io))
        .await
        .map_err(|_| HttpError::Unavailable)?;
    let driver = tokio::spawn(async move {
        let _ = connection.await;
    });
    Ok(Wired {
        host,
        sender,
        driver,
    })
}

#[derive(Clone, Copy)]
enum Route {
    Model,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Health,
    Props {
        authenticated: bool,
    },
    ChatInputTokens,
    MessagesInputTokens,
    Messages,
    ChatCompletionJson,
    Tokenize,
    ChatCompletion,
    Completion,
}

impl Route {
    fn spec(self) -> (Method, &'static str, &'static str, bool) {
        match self {
            Self::Model => (Method::GET, "/v1/models", "application/json", true),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::Health => (Method::GET, "/v1/health", "application/json", false),
            Self::Props { authenticated } => {
                (Method::GET, "/props", "application/json", authenticated)
            }
            Self::ChatInputTokens => (
                Method::POST,
                "/v1/chat/completions/input_tokens",
                "application/json",
                true,
            ),
            Self::MessagesInputTokens => (
                Method::POST,
                "/v1/messages/count_tokens",
                "application/json",
                true,
            ),
            Self::Messages => (Method::POST, "/v1/messages", "application/json", true),
            Self::ChatCompletionJson => (
                Method::POST,
                "/v1/chat/completions",
                "application/json",
                true,
            ),
            Self::Tokenize => (Method::POST, "/tokenize", "application/json", true),
            Self::ChatCompletion => (
                Method::POST,
                "/v1/chat/completions",
                "text/event-stream",
                true,
            ),
            Self::Completion => (Method::POST, "/completion", "text/event-stream", true),
        }
    }
}

/// The optional per-slot number came from the same authenticated
/// /models body already read for exact alias verification.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ReadyProbe {
    Pending,
    Ready(Option<u32>),
}

fn slot_capacity(number: Option<&Value>) -> Option<u32> {
    number
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 1)
}

fn verified_alias_context(
    info: &Value,
    alias: &str,
    capture_slot: bool,
) -> Result<Option<u32>, HttpError> {
    let Some([model]) = info
        .get("data")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
    else {
        return Err(HttpError::WrongService);
    };
    if model.get("id").and_then(Value::as_str) != Some(alias) {
        return Err(HttpError::WrongService);
    }
    // Pinned owner /models and /props both serialize the same meta.slot_n_ctx.
    Ok(capture_slot
        .then(|| slot_capacity(model.pointer("/meta/n_ctx")))
        .flatten())
}

pub struct OwnedTransport {
    host: header::HeaderValue,
    target: Target,
    bearer: header::HeaderValue,
    ended: watch::Receiver<bool>,
    sender: http1::SendRequest<Outgoing>,
    connection: JoinHandle<()>,
}
impl Drop for OwnedTransport {
    fn drop(&mut self) {
        self.connection.abort();
    }
}

async fn guarded<T>(
    target: &Target,
    ended: &mut watch::Receiver<bool>,
    cancel: &mut watch::Receiver<bool>,
    deadline: Instant,
    fut: impl Future<Output = Result<T, HttpError>>,
) -> Result<T, HttpError> {
    tokio::select! {biased;
        _=cancel.wait_for(|v|*v)=>Err(HttpError::Canceled),
        _=ended.wait_for(|v|*v)=>Err(HttpError::Stopped),
        _=target.exited()=>Err(HttpError::Stopped),
        value=timeout_at(deadline,fut)=>value.map_err(|_|HttpError::Timeout)?,
    }
}
impl OwnedTransport {
    pub async fn connect(
        grant: &OwnedHttpGrant,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Self, HttpError> {
        let mut transport = Self::open(grant, cancel, deadline).await?;
        let _ = transport
            .verify_alias(grant.model_alias(), cancel, deadline, false)
            .await?;
        Ok(transport)
    }

    #[cfg(test)]
    pub(crate) async fn verified_in_memory(
        io: tokio::io::DuplexStream,
        alias: &str,
        ended: watch::Receiver<bool>,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Self, HttpError> {
        let Wired {
            host,
            sender,
            driver,
        } = handshake(io, header::HeaderValue::from_static("fixture.invalid")).await?;
        let mut transport = Self {
            host,
            target: Target::TcpFixture(1), // no connect, target is never opened
            bearer: header::HeaderValue::from_static("Bearer fixture-local"),
            ended,
            sender,
            connection: driver,
        };
        let _ = transport
            .verify_alias(alias, cancel, deadline, false)
            .await?;
        Ok(transport)
    }

    async fn open(
        grant: &OwnedHttpGrant,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Self, HttpError> {
        let mut ended = grant.ended.clone();
        // Validate the application-created credential before constructing the
        // driver so an error cannot detach a newly opened connection.
        let mut bearer = header::HeaderValue::from_str(&format!("Bearer {}", grant.bearer))
            .map_err(|_| HttpError::Protocol)?;
        bearer.set_sensitive(true);
        let Wired {
            host,
            sender,
            driver,
        } = guarded(
            &grant.target,
            &mut ended,
            cancel,
            deadline,
            grant.target.open(),
        )
        .await?;
        Ok(Self {
            host,
            target: grant.target.clone(),
            bearer,
            ended,
            sender,
            connection: driver,
        })
    }

    async fn verify_alias(
        &mut self,
        alias: &str,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
        capture_slot: bool,
    ) -> Result<Option<u32>, HttpError> {
        let response = self
            .send(Route::Model, Vec::new(), cancel, deadline)
            .await?;
        let info = self.read_json(response, MAX_INFO, cancel, deadline).await?;
        verified_alias_context(&info, alias, capture_slot)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) async fn check_ready(
        grant: &OwnedHttpGrant,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<ReadyProbe, HttpError> {
        let mut transport = Self::open(grant, cancel, deadline).await?;
        let health = transport
            .submit(Route::Health, Vec::new(), cancel, deadline)
            .await?;
        if health.status() != hyper::StatusCode::OK {
            return Ok(ReadyProbe::Pending);
        }
        transport.check_media(Route::Health, &health)?;
        let status = transport.read_json(health, 32768, cancel, deadline).await?;
        if status.get("status").and_then(Value::as_str) != Some("ok") {
            return Ok(ReadyProbe::Pending);
        }
        let observed = transport
            .verify_alias(grant.model_alias(), cancel, deadline, true)
            .await?;
        let anonymous = transport
            .submit(
                Route::Props {
                    authenticated: false,
                },
                Vec::new(),
                cancel,
                deadline,
            )
            .await?;
        if !matches!(anonymous.status().as_u16(), 401 | 403) {
            return Err(HttpError::Unprotected);
        }
        // Keep the attested connection while draining the small refusal.
        transport
            .read_bytes(anonymous, 32768, cancel, deadline)
            .await?;
        let authenticated = transport
            .submit(
                Route::Props {
                    authenticated: true,
                },
                Vec::new(),
                cancel,
                deadline,
            )
            .await?;
        if authenticated.status() != hyper::StatusCode::OK {
            return Err(HttpError::Unauthorized);
        }
        Ok(ReadyProbe::Ready(observed))
    }

    async fn submit(
        &mut self,
        route: Route,
        body: impl Into<Bytes>,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Response<Incoming>, HttpError> {
        let body = body.into();
        if body.len() > MAX_REQUEST {
            return Err(HttpError::Limit);
        }
        let (method, path, accept, authenticated) = route.spec();
        let mut builder = Request::builder()
            .method(method)
            .uri(path)
            .header(header::HOST, self.host.clone())
            .header(header::ACCEPT, accept);
        if authenticated {
            builder = builder.header(header::AUTHORIZATION, self.bearer.clone());
        }
        if !body.is_empty() {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
        }
        let request = builder
            .body(Full::new(body))
            .map_err(|_| HttpError::Protocol)?;
        guarded(&self.target, &mut self.ended, cancel, deadline, async {
            self.sender
                .send_request(request)
                .await
                .map_err(|_| HttpError::Unavailable)
        })
        .await
    }

    async fn send(
        &mut self,
        route: Route,
        body: impl Into<Bytes>,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Response<Incoming>, HttpError> {
        let response = self.submit(route, body, cancel, deadline).await?;
        match response.status().as_u16() {
            200 => {}
            401 | 403 => return Err(HttpError::Unauthorized),
            _ => return Err(HttpError::Refused),
        }
        self.check_media(route, &response)?;
        Ok(response)
    }

    fn check_media(&self, route: Route, response: &Response<Incoming>) -> Result<(), HttpError> {
        let media = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|h| h.to_str().ok())
            .and_then(|s| s.split(';').next())
            .unwrap_or("")
            .trim();
        if !media.eq_ignore_ascii_case(route.spec().2) {
            return Err(HttpError::Protocol);
        }
        Ok(())
    }

    async fn read_json(
        &mut self,
        response: Response<Incoming>,
        limit: usize,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Value, HttpError> {
        let bytes = self.read_bytes(response, limit, cancel, deadline).await?;
        serde_json::from_slice(&bytes).map_err(|_| HttpError::Protocol)
    }

    async fn read_bytes(
        &mut self,
        response: Response<Incoming>,
        limit: usize,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Vec<u8>, HttpError> {
        if limit == 0 || limit > MAX_JSON {
            return Err(HttpError::Limit);
        }
        let declared = response
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|h| h.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok());
        if declared.is_some_and(|n| n > limit as u64) {
            return Err(HttpError::Limit);
        }
        let mut bytes = Vec::with_capacity(declared.unwrap_or(0) as usize);
        let mut body = response.into_body();
        guarded(&self.target, &mut self.ended, cancel, deadline, async {
            while let Some(frame) = body.frame().await {
                if let Ok(part) = frame.map_err(|_| HttpError::Incomplete)?.into_data() {
                    if part.len() > limit - bytes.len() {
                        return Err(HttpError::Limit);
                    }
                    bytes.extend_from_slice(&part);
                }
            }
            Ok(bytes)
        })
        .await
    }
    pub async fn post_json(
        &mut self,
        endpoint: JsonEndpoint,
        body: Vec<u8>,
        limit: usize,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Value, HttpError> {
        let path = match endpoint {
            JsonEndpoint::Tokenize => Route::Tokenize,
        };
        let response = self.send(path, body, cancel, deadline).await?;
        self.read_json(response, limit, cancel, deadline).await
    }
    // Return only the effective slot capacity. /props may also contain private
    // paths, the model template and other metadata; none crosses the IPC.
    pub(crate) async fn chat_context_tokens(
        &mut self,
        alias: &str,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<u32, HttpError> {
        let response = self
            .send(
                Route::Props {
                    authenticated: true,
                },
                Bytes::new(),
                cancel,
                deadline,
            )
            .await?;
        let info = self.read_json(response, MAX_INFO, cancel, deadline).await?;
        if info.get("model_alias").and_then(Value::as_str) != Some(alias) {
            return Err(HttpError::WrongService);
        }
        slot_capacity(info.pointer("/default_generation_settings/n_ctx")).ok_or(HttpError::Protocol)
    }

    pub(crate) async fn chat_input_tokens(
        &mut self,
        body: Bytes,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<u32, HttpError> {
        let response = self
            .send(Route::ChatInputTokens, body, cancel, deadline)
            .await?;
        let info = self.read_json(response, 4096, cancel, deadline).await?;
        if info.get("object").and_then(Value::as_str) != Some("response.input_tokens") {
            return Err(HttpError::Protocol);
        }
        info.get("input_tokens")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .filter(|&value| value > 0)
            .ok_or(HttpError::Protocol)
    }

    pub(crate) fn ensure_current(&self) -> Result<(), HttpError> {
        if *self.ended.borrow() || self.ended.has_changed().is_err() {
            Err(HttpError::Stopped)
        } else {
            Ok(())
        }
    }

    /// Pinned-worker Anthropic count uses the same conversion and model
    /// template as its completion endpoint, with a distinct wire shape.
    pub(crate) async fn messages_input_tokens(
        &mut self,
        body: Bytes,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<u32, HttpError> {
        let response = self
            .send(Route::MessagesInputTokens, body, cancel, deadline)
            .await?;
        let info = self.read_json(response, 4096, cancel, deadline).await?;
        if !info.as_object().is_some_and(|fields| fields.len() == 1) {
            return Err(HttpError::Protocol);
        }
        info.get("input_tokens")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or(HttpError::Protocol)
    }

    pub(crate) async fn complete_messages(
        &mut self,
        body: Bytes,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Value, HttpError> {
        let response = self.send(Route::Messages, body, cancel, deadline).await?;
        self.read_json(response, MAX_JSON, cancel, deadline).await
    }

    /// Plain JSON uses the pinned Chat route, never the Playground SSE
    /// parser or the Anthropic route. Preserve reply bytes for typed proof.
    pub(crate) async fn complete_chat_json(
        &mut self,
        body: Bytes,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
    ) -> Result<Vec<u8>, HttpError> {
        let response = self
            .send(Route::ChatCompletionJson, body, cancel, deadline)
            .await?;
        self.read_bytes(response, MAX_JSON, cancel, deadline).await
    }

    pub async fn post_sse(
        &mut self,
        endpoint: SseEndpoint,
        body: impl Into<Bytes>,
        cancel: &mut watch::Receiver<bool>,
        deadline: Instant,
        mut on_data: impl FnMut(&[u8], Instant) -> Result<(), HttpError>,
    ) -> Result<SseEnd, HttpError> {
        let path = match endpoint {
            SseEndpoint::ChatCompletion => Route::ChatCompletion,
            SseEndpoint::Completion => Route::Completion,
        };
        let response = self.send(path, body, cancel, deadline).await?;
        if response
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .is_some_and(|n| n > MAX_STREAM_WIRE as u64)
        {
            return Err(HttpError::Limit);
        }
        let mut body = response.into_body();
        let mut remaining = MAX_STREAM_WIRE;
        let mut decoder = sse::Decoder::new();
        guarded(&self.target, &mut self.ended, cancel, deadline, async {
            while let Some(frame) = body.frame().await {
                if let Ok(part) = frame.map_err(|_| HttpError::Incomplete)?.into_data() {
                    remaining = remaining.checked_sub(part.len()).ok_or(HttpError::Limit)?;
                    if let Some(end) = decoder.push(&part, Instant::now(), &mut on_data)? {
                        return Ok(end);
                    }
                }
            }
            decoder.eof()
        })
        .await
    }
}

#[cfg(test)]
mod context_evidence_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn readiness_projects_only_the_named_workers_per_slot_context() {
        let item = |id: &str, n: Value| {
            json!({
                "data":[{"id":id,"meta":{"n_ctx":n,"n_ctx_train":8192}}]
            })
        };
        assert_eq!(
            verified_alias_context(&item("exact", json!(2048)), "exact", true),
            Ok(Some(2048))
        );
        assert_eq!(
            verified_alias_context(&item("exact", json!(2048)), "exact", false),
            Ok(None)
        );
        for missing in [
            Value::Null,
            json!(1),
            json!(2048.25),
            json!("2048"),
            json!(u64::from(u32::MAX) + 1),
        ] {
            assert_eq!(
                verified_alias_context(&item("exact", missing), "exact", true),
                Ok(None)
            );
        }
        assert_eq!(
            verified_alias_context(&json!({"data":[{"id":"exact"}]}), "exact", true),
            Ok(None)
        );
        assert_eq!(
            verified_alias_context(&item("other", json!(2048)), "exact", true),
            Err(HttpError::WrongService)
        );
        assert_eq!(
            verified_alias_context(
                &json!({"data":[{"id":"exact"},{"id":"other"}]}),
                "exact",
                true
            ),
            Err(HttpError::WrongService)
        );
    }
}
