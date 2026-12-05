//! One local chat at a time. All input/history is session-only. Requests
//! reserve one native-owned service; the renderer supplies neither a URL nor
//! an API key. Retain partial text at the caller if a stream is interrupted.
mod delivery;
mod wire;
use crate::inference_http::{HttpError, OwnedHttpGrant, OwnedTransport, SseEndpoint};
use serde::{Deserialize, Serialize};
use std::{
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
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ChatRequest {
    pub service_id: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub settings: Settings,
}
impl ChatRequest {
    fn prepare(self, alias: &str, fixed_system: Option<&'static str>) -> Result<Vec<u8>, String> {
        let n = self.messages.len();
        if n == 0
            || n > MAX_MESSAGES
            || n % 2 != 1
            || self.messages.iter().enumerate().any(|(i, m)| {
                m.role
                    != if i % 2 == 0 {
                        Role::User
                    } else {
                        Role::Assistant
                    }
                    || m.content.trim().is_empty()
            })
        {
            return Err("Send a nonempty user turn after alternating user and assistant turns (up to 128 messages). Start a new chat if the history is full.".into());
        }
        if self
            .messages
            .iter()
            .try_fold(0usize, |n, m| n.checked_add(m.content.len()))
            .is_none_or(|v| v > MAX_INPUT_BYTES)
        {
            return Err("This chat exceeds 1 MiB of UTF-8 input. Shorten it or start a new chat; nothing was sent.".into());
        }
        if self
            .settings
            .max_tokens
            .is_some_and(|v| !(1..=32768).contains(&v))
            || self
                .settings
                .temperature
                .is_some_and(|v| !(0.0..=2.0).contains(&v))
        {
            return Err("Choose 1–32,768 maximum generated tokens and a temperature from 0 to 2, or leave the settings at their defaults.".into());
        }
        #[derive(Serialize)]
        struct WireMessage<'a> {
            role: &'static str,
            content: &'a str,
        }
        let mut messages = Vec::with_capacity(n + usize::from(fixed_system.is_some()));
        if let Some(content) = fixed_system {
            messages.push(WireMessage {
                role: "system",
                content,
            });
        }
        messages.extend(self.messages.iter().map(|turn| WireMessage {
            role: match turn.role {
                Role::User => "user",
                Role::Assistant => "assistant",
            },
            content: &turn.content,
        }));
        #[derive(Serialize)]
        struct Payload<'a> {
            model: &'a str,
            messages: Vec<WireMessage<'a>>,
            stream: bool,
            n: u8,
            max_tokens: u32,
            #[serde(skip_serializing_if = "Option::is_none")]
            temperature: Option<f32>,
        }
        let bytes = serde_json::to_vec(&Payload {
            model: alias,
            messages,
            stream: true,
            n: 1,
            max_tokens: self.settings.max_tokens.unwrap_or(512),
            temperature: self.settings.temperature,
        })
        .map_err(|_| "Could not prepare the local chat request.")?;
        if bytes.len() > 2 * 1024 * 1024 {
            return Err("The encoded local chat exceeds the 2 MiB request envelope. Shorten the history; nothing was sent.".into());
        }
        Ok(bytes)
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
}
impl ChatEvent {
    fn new(id: &str, kind: Kind) -> Self {
        Self {
            request_id: id.into(),
            kind,
            text: None,
            detail: None,
            finish_reason: None,
        }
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
    payload: Vec<u8>,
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
impl Chats {
    pub fn begin(
        &self,
        request: ChatRequest,
        grant: OwnedHttpGrant,
    ) -> Result<Reservation, String> {
        let mut slot = self
            .slot
            .lock()
            .map_err(|_| "Chat state is not available.")?;
        if slot.is_some() {
            return Err("Finish or cancel the current chat request first.".into());
        }
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|_| "The local chat runtime is not available.")?;
        let payload = request.prepare(grant.model_alias(), grant.fixed_system_preamble())?;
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
        *slot = Some(Slot {
            id: id.clone(),
            cancel,
            pending: Some(Pending {
                grant,
                payload,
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
            active.cancel.send_replace(true);
            CancelOutcome::StopRequested
        }
    }
    pub async fn stream<F: FnMut(ChatEvent) -> bool>(
        &self,
        id: &str,
        mut emit: F,
    ) -> Result<(), String> {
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
            payload,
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
        let deadline = Instant::now() + REQUEST_DEADLINE;
        let mut canceled = cancel.subscribe();
        let batch = delivery::Batch::default();
        let source = async {
            let transcript = async {
                let mut http = OwnedTransport::connect(&grant, &mut canceled, deadline).await?;
                let mut reader = Reader::default();
                let end = http
                    .post_sse(
                        SseEndpoint::ChatCompletion,
                        payload,
                        &mut canceled,
                        deadline,
                        |data, _| reader.accept(data, |s| batch.append(s)),
                    )
                    .await?;
                reader.finish(end)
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
        let mut terminal = ChatEvent::new(id, Kind::Done);
        match result {
            Ok(reason) => terminal.finish_reason = Some(reason),
            Err(e) => {
                terminal.kind = if e == HttpError::Canceled {
                    Kind::Cancelled
                } else {
                    Kind::Failed
                };
                terminal.detail = Some(e.detail());
            }
        }
        if !emit(terminal) {
            return Err("The local chat view closed before the final receipt.".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
