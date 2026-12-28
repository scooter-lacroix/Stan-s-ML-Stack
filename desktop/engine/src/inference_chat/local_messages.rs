//! Intentional Anthropic Messages subset for a future authenticated local
//! listener. Not a renderer command, listener, key store, or remote provider.
//! The same Chat/Playground slot and the exact Ready worker are mandatory.
use super::{Active, Chats, Role, Slot, MAX_MESSAGES};
use crate::{
    inference_http::{HttpError, OwnedHttpGrant, OwnedTransport},
    inference_service::{Backend, InferenceServices},
};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{sync::Arc, time::Duration};
use tokio::{
    sync::{oneshot, watch},
    time::Instant,
};

pub const MESSAGES_MODEL: &str = "rusty-stack";
pub const MESSAGES_VERSION: &str = "2023-06-01";
pub(crate) const MAX_BODY: usize = 1024 * 1024;
const MAX_TEXT_BLOCKS: usize = 128;
const MAX_OUTPUT_BYTES: usize = 1024 * 1024;
const ADMISSION: Duration = Duration::from_secs(20);
const REPLY: Duration = Duration::from_secs(120);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessagesError {
    UnsupportedVersion,
    UnsupportedRequest,
    InvalidRequest,
    WrongModel,
    Busy,
    Runtime(HttpError),
    /// The owned worker's request no longer has an acknowledged terminal.
    /// This is not a stop acknowledgement or permission to reuse the worker.
    CompletionUnconfirmed(HttpError),
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    max_tokens: u32,
    messages: Vec<Turn>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Turn {
    role: Role,
    content: InputContent,
}

#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum InputContent {
    Plain(String),
    Blocks(Vec<TextBlock>),
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum TextBlock {
    Text { text: String },
}

impl InputContent {
    fn valid(&self) -> bool {
        match self {
            Self::Plain(s) => !s.trim().is_empty(),
            Self::Blocks(blocks) => {
                !blocks.is_empty()
                    && blocks.len() <= MAX_TEXT_BLOCKS
                    && blocks
                        .iter()
                        .all(|TextBlock::Text { text }| !text.trim().is_empty())
            }
        }
    }
}

fn parse(version: &str, raw: &[u8]) -> Result<Request, MessagesError> {
    if version != MESSAGES_VERSION {
        return Err(MessagesError::UnsupportedVersion);
    }
    if raw.len() > MAX_BODY {
        return Err(MessagesError::InvalidRequest);
    }
    let request: Request = serde_json::from_slice(raw).map_err(|e| {
        if e.is_data() {
            MessagesError::UnsupportedRequest
        } else {
            MessagesError::InvalidRequest
        }
    })?;
    if request.model != MESSAGES_MODEL {
        return Err(MessagesError::WrongModel);
    }
    if request.stream {
        return Err(MessagesError::UnsupportedRequest);
    }
    if !(1..=32_768).contains(&request.max_tokens)
        || request.messages.len() > MAX_MESSAGES
        || request.messages.len() % 2 != 1
        || request.messages.iter().enumerate().any(|(i, turn)| {
            turn.role
                != if i % 2 == 0 {
                    Role::User
                } else {
                    Role::Assistant
                }
                || !turn.content.valid()
        })
        || request
            .system
            .as_ref()
            .is_some_and(|s| s.trim().is_empty() || s.starts_with("x-anthropic-billing-header:"))
    {
        return Err(MessagesError::InvalidRequest);
    }
    Ok(request)
}

struct Bound {
    body: Bytes,
    reply_limit: u32,
}

impl Bound {
    fn new(mut request: Request, grant: &OwnedHttpGrant) -> Result<Self, MessagesError> {
        if let Some(fixed) = grant.fixed_system_preamble() {
            // Keep the already-reviewed owner template exactly as launched.
            if request.system.is_some() {
                return Err(MessagesError::UnsupportedRequest);
            }
            request.system = Some(fixed.into());
        }
        request.model = grant.model_alias().into();
        let body = serde_json::to_vec(&request).map_err(|_| MessagesError::InvalidRequest)?;
        if body.len() > MAX_BODY {
            return Err(MessagesError::InvalidRequest);
        }
        Ok(Self {
            body: body.into(),
            reply_limit: request.max_tokens,
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum StopReason {
    EndTurn,
    MaxTokens,
}

#[derive(Serialize)]
struct Usage {
    input_tokens: u32,
    cache_read_input_tokens: u32,
    output_tokens: u32,
}

#[derive(Serialize)]
pub struct MessagesReply {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: &'static str,
    content: Vec<TextBlock>,
    stop_reason: StopReason,
    stop_sequence: Option<&'static str>,
    usage: Usage,
}

#[derive(Deserialize)]
struct WorkerReply {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    role: String,
    model: String,
    content: Vec<TextBlock>,
    stop_reason: StopReason,
    stop_sequence: Option<String>,
    usage: WorkerUsage,
}

#[derive(Deserialize)]
struct WorkerUsage {
    input_tokens: u32,
    cache_read_input_tokens: u32,
    output_tokens: u32,
}

/// Only a bounded, recognized same-worker terminal format can release
/// the admission guard. A complete HTTP frame alone cannot do so.
struct ProvenTerminal(WorkerReply);

fn prove_terminal(
    value: Value,
    alias: &str,
    counted: u32,
    max_output: u32,
) -> Result<ProvenTerminal, HttpError> {
    let reply: WorkerReply = serde_json::from_value(value).map_err(|_| HttpError::Protocol)?;
    if reply.model != alias {
        return Err(HttpError::WrongService);
    }
    let usage = &reply.usage;
    if reply.kind != "message"
        || reply.role != "assistant"
        || reply.id.is_empty()
        || reply.id.len() > 128
        || !reply.id.bytes().all(|b| b.is_ascii_graphic())
        || reply.stop_sequence.as_ref().is_some_and(|s| s.len() > 1024)
        || reply.content.len() > MAX_TEXT_BLOCKS
        || usage
            .input_tokens
            .checked_add(usage.cache_read_input_tokens)
            != Some(counted)
        || usage.output_tokens > max_output
    {
        return Err(HttpError::Protocol);
    }
    if reply
        .content
        .iter()
        .try_fold(0usize, |n, TextBlock::Text { text }| {
            n.checked_add(text.len())
        })
        .is_none_or(|n| n > MAX_OUTPUT_BYTES)
    {
        return Err(HttpError::Limit);
    }
    Ok(ProvenTerminal(reply))
}

impl ProvenTerminal {
    /// Projection may fail independently of runtime completion. In this
    /// case no private identifier, template stop marker or raw body leaves
    /// the worker exchange, and no second request is armed here.
    fn project(self) -> Result<MessagesReply, HttpError> {
        let ProvenTerminal(reply) = self;
        let usage = reply.usage;
        Ok(MessagesReply {
            id: fresh_id("msg_")?,
            kind: "message",
            role: "assistant",
            model: MESSAGES_MODEL,
            content: reply.content,
            stop_reason: reply.stop_reason,
            // No caller stop sequences are admitted. The native runtime's
            // private template stop marker is never surfaced.
            stop_sequence: None,
            usage: Usage {
                input_tokens: usage.input_tokens,
                cache_read_input_tokens: usage.cache_read_input_tokens,
                output_tokens: usage.output_tokens,
            },
        })
    }
}

pub(super) fn fresh_id(prefix: &str) -> Result<String, HttpError> {
    use std::fmt::Write;
    let mut random = [0u8; 16];
    getrandom::fill(&mut random).map_err(|_| HttpError::Unavailable)?;
    let mut id = String::with_capacity(prefix.len() + 32);
    id.push_str(prefix);
    for b in random {
        write!(id, "{b:02x}").expect("format into string");
    }
    Ok(id)
}

struct Lease {
    slot: Active,
    id: String,
    retained: bool,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut slot = self
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.retained && slot.as_ref().is_some_and(|entry| entry.id == self.id) {
            slot.take();
        }
    }
}

/// Long-lived exclusive mode; unlike an ordinary request, it reserves
/// Playground and compaction across quiet intervals between external requests.
pub(crate) struct ServeAdmission {
    lease: Lease,
    worker: watch::Receiver<bool>,
}

impl ServeAdmission {
    pub(super) fn owns(&self, ready: &crate::inference_service::ReadyConnection) -> bool {
        self.worker.same_channel(&ready.invalidated())
            && !*self.worker.borrow()
            && self.worker.has_changed().is_ok()
    }

    /// A failed bind may drop a tentative permit. Once published, only exact
    /// service settlement can release it, even after a dropped driver future.
    pub(crate) fn arm(&mut self) {
        self.lease.retained = true;
    }

    pub(crate) fn release_after_settlement(&self) {
        let mut slot = self
            .lease
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.as_ref().is_some_and(|entry| entry.id == self.lease.id) {
            slot.take();
        }
    }

    pub(crate) async fn complete(
        &self,
        ready: &crate::inference_service::ReadyConnection,
        raw: &[u8],
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<MessagesReply, MessagesError> {
        if !self.owns(ready) {
            return Err(MessagesError::Runtime(HttpError::Stopped));
        }
        let request = parse(MESSAGES_VERSION, raw)?;
        let grant = ready
            .owned_http_grant()
            .map_err(|_| MessagesError::Runtime(HttpError::Stopped))?;
        let body = Bound::new(request, &grant)?;
        let deadline = Instant::now() + ADMISSION;
        let mut transport = OwnedTransport::connect(&grant, cancel, deadline)
            .await
            .map_err(MessagesError::Runtime)?;
        // The single controller owns this exchange; its discard always closes
        // the listener and reaps the exact worker before releasing the mode.
        let mut uncertain = false;
        exchange(
            &mut transport,
            grant.model_alias(),
            body,
            cancel,
            deadline,
            &mut uncertain,
        )
        .await
    }
}

impl Chats {
    pub(crate) fn reserve_for_local_serve(
        &self,
        exact: &watch::Receiver<bool>,
    ) -> Result<ServeAdmission, MessagesError> {
        // Reserve first so a newly admitted interactive task cannot change
        // terminal evidence between the check and opening the listener.
        let lease = self.local_messages_lease()?;
        if self
            .unresolved_interactive
            .lock()
            .map_err(|_| MessagesError::Busy)?
            .as_ref()
            .is_some_and(|old| old.same_channel(exact))
        {
            return Err(MessagesError::Runtime(HttpError::Stopped));
        }
        Ok(ServeAdmission {
            lease,
            worker: exact.clone(),
        })
    }
}

impl Chats {
    fn local_messages_lease(&self) -> Result<Lease, MessagesError> {
        let _admitting = self.preparing.try_lock().map_err(|_| MessagesError::Busy)?;
        let mut current = self.slot.lock().map_err(|_| MessagesError::Busy)?;
        if current.is_some() {
            return Err(MessagesError::Busy);
        }
        let id = fresh_id("local-messages-").map_err(MessagesError::Runtime)?;
        let (cancel, _) = watch::channel(false);
        *current = Some(Slot {
            id: id.clone(),
            cancel,
            pending: None,
        });
        Ok(Lease {
            slot: self.slot.clone(),
            id,
            retained: false,
        })
    }

    /// Native-only, authenticated-listener integration point. The caller must
    /// already own explicit local Serve authorization; this method never
    /// binds a listener or accepts public auth headers/keys. Caller drop
    /// does not abort or release an admitted request's guard.
    pub async fn complete_local_messages(
        &self,
        services: Arc<InferenceServices>,
        service_id: &str,
        version: &str,
        payload: &[u8],
        mut canceled: watch::Receiver<bool>,
    ) -> Result<MessagesReply, MessagesError> {
        if *canceled.borrow() || canceled.has_changed().is_err() {
            return Err(MessagesError::Runtime(HttpError::Canceled));
        }
        // The shared admission also bounds decoding and serialization;
        // authenticated local clients cannot prepare in parallel.
        let mut lease = self.local_messages_lease()?;
        let request = parse(version, payload)?;
        let ready = services
            .ready_connection(service_id)
            .map_err(|_| MessagesError::Runtime(HttpError::Stopped))?;
        if ready.backend() != Backend::RustyLlama {
            return Err(MessagesError::UnsupportedRequest);
        }
        let grant = ready
            .owned_http_grant()
            .map_err(|_| MessagesError::Runtime(HttpError::Stopped))?;
        let body = Bound::new(request, &grant)?;
        let exact_service = service_id.to_owned();
        let (delivery, result) = oneshot::channel();
        tokio::spawn(async move {
            let deadline = Instant::now() + ADMISSION;
            let terminal = match OwnedTransport::connect(&grant, &mut canceled, deadline).await {
                Ok(mut transport) => {
                    exchange(
                        &mut transport,
                        grant.model_alias(),
                        body,
                        &mut canceled,
                        deadline,
                        &mut lease.retained,
                    )
                    .await
                }
                Err(error) => Err(MessagesError::Runtime(error)),
            };
            if matches!(terminal, Err(MessagesError::CompletionUnconfirmed(_))) {
                // Only the exact old scope may be stopped. Listener closure
                // alone is not evidence that its native worker is idle.
                let _ = services.stop(&exact_service);
                let _ = delivery.send(terminal);
                lease.retained = services
                    .wait_after_stopping_messages(&exact_service)
                    .await
                    .is_err();
                drop(lease);
                return;
            }
            // A caller can issue the next scoped request immediately upon
            // reading its result. Release the exact slot before notifying it.
            drop(lease);
            let _ = delivery.send(terminal);
        });
        result
            .await
            .map_err(|_| MessagesError::Runtime(HttpError::Unavailable))?
    }
}

async fn exchange(
    transport: &mut OwnedTransport,
    alias: &str,
    job: Bound,
    canceled: &mut watch::Receiver<bool>,
    deadline: Instant,
    retain_until_terminal: &mut bool,
) -> Result<MessagesReply, MessagesError> {
    let capacity = transport
        .chat_context_tokens(alias, canceled, deadline)
        .await
        .map_err(MessagesError::Runtime)?;
    let counted = transport
        .messages_input_tokens(job.body.clone(), canceled, deadline)
        .await
        .map_err(MessagesError::Runtime)?;
    if !counted
        .checked_add(job.reply_limit)
        .is_some_and(|n| n < capacity)
    {
        return Err(MessagesError::Runtime(HttpError::ContextTooLarge));
    }
    if *canceled.borrow() || canceled.has_changed().is_err() {
        return Err(MessagesError::Runtime(HttpError::Canceled));
    }
    // After giving the worker the request, dropping our future must
    // not make the shared slot appear available.
    *retain_until_terminal = true;
    let answer = transport
        .complete_messages(job.body, canceled, Instant::now() + REPLY)
        .await
        .map_err(MessagesError::CompletionUnconfirmed)?;
    let terminal = prove_terminal(answer, alias, counted, job.reply_limit)
        .map_err(MessagesError::CompletionUnconfirmed)?;
    transport
        .ensure_current()
        .map_err(MessagesError::CompletionUnconfirmed)?;
    *retain_until_terminal = false;
    // At this point there is independent same-worker terminal evidence.
    // A late caller cancellation or a projection failure is no longer
    // an ambiguous generation and need not retire the worker.
    if *canceled.borrow() || canceled.has_changed().is_err() {
        return Err(MessagesError::Runtime(HttpError::Canceled));
    }
    terminal.project().map_err(MessagesError::Runtime)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
impl MessagesReply {
    pub(crate) fn fixture_local_serve() -> Self {
        let terminal = prove_terminal(
            serde_json::json!({
                "id":"private-id", "type":"message", "role":"assistant", "model":"private",
                "content":[{"type":"text","text":"4"}], "stop_reason":"end_turn",
                "stop_sequence":"private-marker", "usage":{"input_tokens":9,"cache_read_input_tokens":0,"output_tokens":1}
            }),
            "private",
            9,
            8,
        ).unwrap();
        terminal.project().unwrap()
    }
}
