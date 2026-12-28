//! One local chat at a time. All input/history is session-only. Requests
//! reserve one native-owned service; the renderer supplies neither a URL nor
//! an API key. Retain partial text at the caller if a stream is interrupted.
mod context;
mod delivery;
mod local_messages;
mod local_openai_chat;
mod local_responses;
mod wire;
use crate::inference_http::{HttpError, OwnedHttpGrant, OwnedTransport, SseEndpoint};
use context::Work;
pub use context::{ContextAction, Measurement};
pub(crate) use local_messages::ServeAdmission;
pub(crate) use local_messages::MAX_BODY as MAX_MESSAGES_BODY;
pub use local_messages::{MessagesError, MessagesReply, MESSAGES_MODEL, MESSAGES_VERSION};
#[cfg(test)]
pub(crate) use local_openai_chat::tests::openai_chat_owner_roundtrip_fixture;
pub use local_openai_chat::{ChatCompletionsError, ChatCompletionsReply, OPENAI_CHAT_MODEL};
#[cfg(test)]
pub(crate) use local_responses::tests::responses_owner_roundtrip_fixture;
pub use local_responses::{
    ResponsesError, ResponsesReply, MIN_RESPONSES_OUTPUT_TOKENS, RESPONSES_MODEL,
};
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    io::{self, Write},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    sync::{oneshot, watch},
    time::Instant,
};
pub use wire::Finish;
use wire::Reader;

const RESERVATION_TTL: Duration = Duration::from_secs(30);
const REQUEST_DEADLINE: Duration = Duration::from_secs(45 * 60);
const MAX_INPUT_BYTES: usize = 1024 * 1024;
const MAX_MESSAGES: usize = 128;
const MAX_PAYLOAD_BYTES: usize = 2 * 1024 * 1024;
// Preserve the existing blank-field default in both the HTTP request and
// its context reservation; this is not the model's context capacity.
const DEFAULT_RESPONSE_TOKENS: u32 = 512;
const NOTE_TITLE: &str = "Earlier conversation note (user reviewed):\n";
const NOTE_END: &str = "\n\nNext original turn:\n";
#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: Role,
    pub content: String,
}
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Settings {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
}
impl Settings {
    fn response_tokens(&self) -> u32 {
        self.max_tokens.unwrap_or(DEFAULT_RESPONSE_TOKENS)
    }
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ChatRequest {
    pub service_id: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub settings: Settings,
}
struct Payload {
    bytes: Vec<u8>,
    input_bytes: usize,
}

enum PrepareError {
    Invalid(&'static str),
    InputLimit(usize),
    EnvelopeLimit(usize),
}
impl std::fmt::Display for PrepareError {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str(match self {
            Self::Invalid(text) => text,
            Self::InputLimit(_) => "This chat exceeds 1 MiB of UTF-8 input. Shorten it or start a new chat; no response was generated.",
            Self::EnvelopeLimit(_) => "The encoded local chat exceeds the 2 MiB request envelope. Shorten the history; no response was generated.",
        })
    }
}

// UTF-8 is checked separately from serialized JSON because escapes can
// expand a valid string. Do not allocate beyond the transport's budget.
#[derive(Default)]
struct RequestWriter {
    bytes: Vec<u8>,
    limit: bool,
}
impl Write for RequestWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > MAX_PAYLOAD_BYTES - self.bytes.len() {
            self.limit = true;
            return Err(io::Error::other("local chat envelope limit"));
        }
        let needed = self.bytes.len() + buf.len();
        if needed > self.bytes.capacity() {
            let next = needed
                .max(self.bytes.capacity().max(64) * 2)
                .min(MAX_PAYLOAD_BYTES);
            self.bytes.reserve_exact(next - self.bytes.len());
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl ChatRequest {
    fn prepare(self, alias: &str, fixed_system: Option<&str>) -> Result<Vec<u8>, String> {
        self.payload(&self.messages, MAX_MESSAGES, alias, fixed_system, None)
            .map(|payload| payload.bytes)
            .map_err(|error| error.to_string())
    }

    fn payload(
        &self,
        turns: &[Message],
        max_messages: usize,
        alias: &str,
        fixed_system: Option<&str>,
        note: Option<&str>,
    ) -> Result<Payload, PrepareError> {
        let n = turns.len();
        if n == 0
            || n > max_messages
            || n % 2 != 1
            || turns.iter().enumerate().any(|(i, m)| {
                m.role
                    != if i % 2 == 0 {
                        Role::User
                    } else {
                        Role::Assistant
                    }
                    || m.content.trim().is_empty()
            })
        {
            return Err(PrepareError::Invalid(
                "Send a nonempty user turn after alternating user and assistant turns (up to 128 messages).",
            ));
        }
        let note_size = match note {
            None => 0,
            Some(note) if !note.trim().is_empty() && note.len() <= MAX_INPUT_BYTES => {
                NOTE_TITLE.len() + note.len() + NOTE_END.len()
            }
            Some(_) => {
                return Err(PrepareError::Invalid(
                    "Write a nonempty, shorter conversation note.",
                ))
            }
        };
        if self
            .settings
            .max_tokens
            .is_some_and(|v| !(1..=32768).contains(&v))
            || self
                .settings
                .temperature
                .is_some_and(|v| !(0.0..=2.0).contains(&v))
        {
            return Err(PrepareError::Invalid("Choose 1–32,768 maximum generated tokens and a temperature from 0 to 2, or leave the settings at their defaults."));
        }
        let input_bytes = turns
            .iter()
            .try_fold(note_size, |n, m| n.checked_add(m.content.len()))
            .ok_or(PrepareError::Invalid(
                "The local chat size could not be determined.",
            ))?;
        if input_bytes > MAX_INPUT_BYTES {
            return Err(PrepareError::InputLimit(input_bytes));
        }
        #[derive(Serialize)]
        struct WireMessage<'a> {
            role: &'static str,
            content: Cow<'a, str>,
        }
        let mut messages = Vec::with_capacity(n + usize::from(fixed_system.is_some()));
        if let Some(content) = fixed_system {
            messages.push(WireMessage {
                role: "system",
                content: Cow::Borrowed(content),
            });
        }
        messages.extend(turns.iter().enumerate().map(|(i, turn)| WireMessage {
            role: match turn.role {
                Role::User => "user",
                Role::Assistant => "assistant",
            },
            // The note is explicitly authored content, not an elevated
            // system instruction or a fabricated assistant turn.
            content: match (i, note) {
                (0, Some(note)) => {
                    Cow::Owned(format!("{NOTE_TITLE}{note}{NOTE_END}{}", turn.content))
                }
                _ => Cow::Borrowed(&turn.content),
            },
        }));
        #[derive(Serialize)]
        struct WirePayload<'a> {
            model: &'a str,
            messages: Vec<WireMessage<'a>>,
            stream: bool,
            n: u8,
            max_tokens: u32,
            #[serde(skip_serializing_if = "Option::is_none")]
            temperature: Option<f32>,
        }
        let mut out = RequestWriter::default();
        serde_json::to_writer(
            &mut out,
            &WirePayload {
                model: alias,
                messages,
                stream: true,
                n: 1,
                max_tokens: self.settings.response_tokens(),
                temperature: self.settings.temperature,
            },
        )
        .map_err(|_| {
            if out.limit {
                PrepareError::EnvelopeLimit(input_bytes)
            } else {
                PrepareError::Invalid("Could not prepare the local chat request.")
            }
        })?;
        Ok(Payload {
            bytes: out.bytes,
            input_bytes,
        })
    }
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Reservation {
    pub request_id: String,
}
#[derive(Clone, Copy, Serialize, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Kind {
    Start,
    Delta,
    Done,
    Measured,
    ContextRefused,
    Failed,
    Cancelled,
}
#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatEvent {
    pub request_id: String,
    pub kind: Kind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<Finish>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measurement: Option<Measurement>,
}
impl ChatEvent {
    fn new(id: &str, kind: Kind) -> Self {
        Self {
            request_id: id.into(),
            kind,
            text: None,
            detail: None,
            finish_reason: None,
            measurement: None,
        }
    }

    fn failure(id: &str, error: HttpError) -> Self {
        let kind = match error {
            HttpError::Canceled => Kind::Cancelled,
            HttpError::ContextTooLarge => Kind::ContextRefused,
            _ => Kind::Failed,
        };
        let mut event = Self::new(id, kind);
        event.detail = Some(error.detail());
        event
    }
}
/// An acknowledgement about the exact reservation, not a stream terminal event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum CancelOutcome {
    NotActive,
    ReleasedBeforeStream,
    StopRequested,
}

struct Pending {
    grant: OwnedHttpGrant,
    work: Work,
    _disarm: oneshot::Sender<()>,
}
struct Slot {
    id: String,
    cancel: watch::Sender<bool>,
    pending: Option<Pending>,
}
type Active = Arc<Mutex<Option<Slot>>>;
#[derive(Default, Clone)]
pub struct Chats {
    slot: Active,
    preparing: Arc<Mutex<()>>,
    unresolved_interactive: Arc<Mutex<Option<watch::Receiver<bool>>>>,
}
struct Cleanup<'a> {
    slot: &'a Active,
    id: &'a str,
}
impl Drop for Cleanup<'_> {
    fn drop(&mut self) {
        let mut s = self
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.as_ref().is_some_and(|x| x.id == self.id) {
            s.take();
        }
    }
}

// A failed/canceled stream can free the interactive reservation before the
// worker has proven terminal. Promotion may not interpret an empty slot as
// evidence that this exact generation is safe for external use.
struct InteractiveTerminal<'a> {
    unresolved: &'a Mutex<Option<watch::Receiver<bool>>>,
    worker: watch::Receiver<bool>,
    confirmed: bool,
}

impl Drop for InteractiveTerminal<'_> {
    fn drop(&mut self) {
        if !self.confirmed && !*self.worker.borrow() {
            *self
                .unresolved
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(self.worker.clone());
        }
    }
}

impl Chats {
    /// Use the same verified runtime slot admission for ordinary and
    /// compacted Desktop replies. Neither caller can request unchecked IO.
    pub fn begin(
        &self,
        request: ChatRequest,
        grant: OwnedHttpGrant,
    ) -> Result<Reservation, String> {
        self.reserve(grant, |grant| {
            let response_tokens = request.settings.response_tokens();
            Ok(Work::Reply {
                body: request
                    .prepare(grant.model_alias(), grant.fixed_system_preamble())?
                    .into(),
                response_tokens,
            })
        })
    }

    // Transport unit tests can isolate the later wire behavior. This
    // entry and Work variant are absent in all product builds.
    #[cfg(test)]
    fn begin_wire_fixture(
        &self,
        request: ChatRequest,
        grant: OwnedHttpGrant,
    ) -> Result<Reservation, String> {
        self.reserve(grant, |grant| {
            Ok(Work::WireFixture(
                request
                    .prepare(grant.model_alias(), grant.fixed_system_preamble())?
                    .into(),
            ))
        })
    }

    pub fn begin_context(
        &self,
        request: ChatRequest,
        grant: OwnedHttpGrant,
        action: ContextAction,
    ) -> Result<Reservation, String> {
        self.reserve(grant, |grant| {
            Work::prepare(
                action,
                &request,
                grant.model_alias(),
                grant.fixed_system_preamble(),
            )
        })
    }

    fn reserve(
        &self,
        grant: OwnedHttpGrant,
        prepare: impl FnOnce(&OwnedHttpGrant) -> Result<Work, String>,
    ) -> Result<Reservation, String> {
        // Admit one preparer without holding the active slot mutex across
        // UTF-8 validation and potentially two large serializations.
        let _preparing = self
            .preparing
            .try_lock()
            .map_err(|_| "A local chat is already being prepared.")?;
        if self
            .slot
            .lock()
            .map_err(|_| "Chat state is not available.")?
            .is_some()
        {
            return Err("Finish or cancel the current chat request first.".into());
        }
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|_| "The local chat runtime is not available.")?;
        let work = prepare(&grant)?;
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).map_err(|_| "Could not reserve a private local chat.")?;
        use std::fmt::Write;
        let mut id = String::with_capacity(37);
        id.push_str("chat-");
        for b in bytes {
            write!(id, "{b:02x}").expect("string formatting");
        }
        let (cancel, _) = watch::channel(false);
        let (disarm, timer) = oneshot::channel();
        let mut slot = self
            .slot
            .lock()
            .map_err(|_| "Chat state is not available.")?;
        *slot = Some(Slot {
            id: id.clone(),
            cancel,
            pending: Some(Pending {
                grant,
                work,
                _disarm: disarm,
            }),
        });
        let weak = Arc::downgrade(&self.slot);
        let expiry_id = id.clone();
        // One sleeping lease only while a renderer has reserved but not
        // started; taking/dropping Pending cancels it without idle polling.
        runtime.spawn(async move {
            if tokio::time::timeout(RESERVATION_TTL, timer).await.is_ok() {
                return;
            }
            if let Some(active) = weak.upgrade() {
                let mut s = active
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if s.as_ref()
                    .is_some_and(|v| v.id == expiry_id && v.pending.is_some())
                {
                    s.take();
                }
            }
        });
        Ok(Reservation { request_id: id })
    }
    pub fn cancel(&self, id: &str) -> CancelOutcome {
        let Ok(mut slot) = self.slot.lock() else {
            return CancelOutcome::NotActive;
        };
        let Some(active) = slot.as_ref().filter(|v| v.id == id) else {
            return CancelOutcome::NotActive;
        };
        if active.pending.is_some() {
            slot.take();
            CancelOutcome::ReleasedBeforeStream
        } else {
            active.cancel.send_if_modified(|pending| {
                let changed = !*pending;
                *pending = true;
                changed
            });
            CancelOutcome::StopRequested
        }
    }
    pub async fn stream<F: FnMut(ChatEvent) -> bool>(
        &self,
        id: &str,
        mut emit: F,
    ) -> Result<(), String> {
        // A final event lets the renderer send its next prompt. Publish it
        // only after the owned work has ended and its exact slot is free.
        let terminal = self.run_to_terminal(id, &mut emit).await?;
        if emit(terminal) {
            Ok(())
        } else {
            Err("The local chat view closed before the final receipt.".into())
        }
    }

    async fn run_to_terminal(
        &self,
        id: &str,
        emit: &mut impl FnMut(ChatEvent) -> bool,
    ) -> Result<ChatEvent, String> {
        let (pending, cancel) = {
            let mut slot = self
                .slot
                .lock()
                .map_err(|_| "Chat state is not available.")?;
            let active = slot.as_mut().filter(|v| v.id == id).ok_or(
                "This local chat reservation expired, was canceled, or is not owned here.",
            )?;
            (
                active
                    .pending
                    .take()
                    .ok_or("This local chat is already streaming.")?,
                active.cancel.clone(),
            )
        };
        let Pending {
            grant,
            work,
            _disarm,
        } = pending;
        drop(_disarm);
        let _cleanup = Cleanup {
            slot: &self.slot,
            id,
        };
        if !emit(ChatEvent::new(id, Kind::Start)) {
            return Err("The local chat view closed before sending.".into());
        }
        let mut canceled = cancel.subscribe();
        let (body, fit_response_tokens) = match work {
            Work::Reply {
                body,
                response_tokens,
            } => (body, Some(response_tokens)),
            #[cfg(test)]
            Work::WireFixture(body) => (body, None),
            Work::Measure(prepared) => {
                let deadline = Instant::now() + context::DEADLINE;
                let result = async {
                    let mut http = OwnedTransport::connect(&grant, &mut canceled, deadline).await?;
                    context::measure(
                        &mut http,
                        grant.model_alias(),
                        &mut canceled,
                        deadline,
                        prepared,
                    )
                    .await
                }
                .await;
                return Ok(match result {
                    Ok(measurement) => {
                        let mut terminal = ChatEvent::new(id, Kind::Measured);
                        terminal.measurement = Some(measurement);
                        terminal
                    }
                    Err(error) => ChatEvent::failure(id, error),
                });
            }
        };
        let batch = delivery::Batch::default();
        let source = async {
            let transcript = async {
                let deadline = Instant::now()
                    + if fit_response_tokens.is_some() {
                        context::DEADLINE
                    } else {
                        REQUEST_DEADLINE
                    };
                let mut http = OwnedTransport::connect(&grant, &mut canceled, deadline).await?;
                let deadline = if let Some(tokens) = fit_response_tokens {
                    context::check_send(
                        &mut http,
                        grant.model_alias(),
                        &mut canceled,
                        deadline,
                        body.clone(),
                        tokens,
                    )
                    .await?;
                    Instant::now() + REQUEST_DEADLINE
                } else {
                    deadline
                };
                let mut terminal = InteractiveTerminal {
                    unresolved: &self.unresolved_interactive,
                    worker: grant.worker_identity(),
                    confirmed: false,
                };
                let mut reader = Reader::default();
                let end = http
                    .post_sse(
                        SseEndpoint::ChatCompletion,
                        body,
                        &mut canceled,
                        deadline,
                        |data, _| reader.accept(data, |s| batch.append(s)),
                    )
                    .await?;
                let finish = reader.finish(end)?;
                terminal.confirmed = http.ensure_current().is_ok();
                Ok(finish)
            }
            .await;
            batch.finish();
            transcript
        };
        let deliver = async {
            batch
                .drain(|text| {
                    let mut event = ChatEvent::new(id, Kind::Delta);
                    event.text = Some(text);
                    let open = emit(event);
                    if !open {
                        cancel.send_replace(true);
                    }
                    open
                })
                .await
        };
        let (result, alive) = tokio::join!(source, deliver);
        if !alive {
            return Err("The local chat view closed; the request was canceled.".into());
        }
        Ok(match result {
            Ok(reason) => {
                let mut terminal = ChatEvent::new(id, Kind::Done);
                terminal.finish_reason = Some(reason);
                terminal
            }
            Err(error) => ChatEvent::failure(id, error),
        })
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[test]
fn unresolved_interactive_turn_blocks_only_its_exact_worker_from_serve() {
    let chats = Chats::default();
    let (_old_keep, old) = watch::channel(false);
    let (_other_keep, different_worker) = watch::channel(false);
    drop(InteractiveTerminal {
        unresolved: &chats.unresolved_interactive,
        worker: old.clone(),
        confirmed: false,
    });
    assert!(matches!(
        chats.reserve_for_local_serve(&old),
        Err(MessagesError::Runtime(HttpError::Stopped))
    ));
    assert!(chats.reserve_for_local_serve(&different_worker).is_ok());
    drop(InteractiveTerminal {
        unresolved: &chats.unresolved_interactive,
        worker: different_worker.clone(),
        confirmed: true,
    });
    assert!(chats.reserve_for_local_serve(&different_worker).is_ok());
}
