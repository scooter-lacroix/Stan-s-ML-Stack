//! Native plain-text, nonstreaming Chat Completions for an explicitly
//! admitted Serve session. No OpenAI service or Anthropic translation.
use super::{
    context::fits, local_messages::fresh_id, ServeAdmission, MAX_INPUT_BYTES, MAX_MESSAGES,
};
use crate::{
    inference_http::{HttpError, OwnedHttpGrant, OwnedTransport},
    inference_service::ReadyConnection,
};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::{sync::watch, time::Instant};

pub const OPENAI_CHAT_MODEL: &str = "rusty-stack";
const ADMISSION: Duration = Duration::from_secs(20);
const REPLY: Duration = Duration::from_secs(120);
pub(super) const MAX_OUTPUT_TOKENS: u32 = 32_768;
const MAX_OUTPUT_BYTES: usize = 1024 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatCompletionsError {
    UnsupportedRequest,
    InvalidRequest,
    WrongModel,
    Runtime(HttpError),
    /// Stop and confirm reaping the exact leased worker before reuse.
    CompletionUnconfirmed(HttpError),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    messages: Vec<Turn>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    n: Option<u8>,
    #[serde(default, alias = "max_completion_tokens")]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Role {
    User,
    Assistant,
    System,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Turn {
    role: Role,
    content: String,
}

fn parse(raw: &[u8]) -> Result<Request, ChatCompletionsError> {
    if raw.len() > MAX_INPUT_BYTES {
        return Err(ChatCompletionsError::InvalidRequest);
    }
    let request: Request = serde_json::from_slice(raw).map_err(|error| {
        if error.is_data() {
            ChatCompletionsError::UnsupportedRequest
        } else {
            ChatCompletionsError::InvalidRequest
        }
    })?;
    if request.model != OPENAI_CHAT_MODEL {
        return Err(ChatCompletionsError::WrongModel);
    }
    if request.stream || request.n.is_some_and(|n| n != 1) {
        return Err(ChatCompletionsError::UnsupportedRequest);
    }
    let turns = match request.messages.as_slice() {
        [first, turns @ ..] if first.role == Role::System => turns,
        turns => turns,
    };
    if request.messages.len() > MAX_MESSAGES
        || turns.len() % 2 != 1
        || turns.iter().enumerate().any(|(index, turn)| {
            turn.role
                != if index % 2 == 0 {
                    Role::User
                } else {
                    Role::Assistant
                }
        })
        || request
            .messages
            .iter()
            .any(|turn| turn.content.trim().is_empty())
        || request
            .max_tokens
            .is_some_and(|n| !(1..=MAX_OUTPUT_TOKENS).contains(&n))
        || request
            .temperature
            .is_some_and(|v| !(0.0..=2.0).contains(&v))
    {
        return Err(ChatCompletionsError::InvalidRequest);
    }
    Ok(request)
}

/// An already constrained single plain-text workload. External envelope
/// shapes are parsed separately; neither route gets arbitrary native fields.
pub(super) struct TextRequest {
    messages: Vec<Turn>,
    max_output: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
}

impl From<Request> for TextRequest {
    fn from(request: Request) -> Self {
        Self {
            messages: request.messages,
            max_output: request.max_tokens.unwrap_or(super::DEFAULT_RESPONSE_TOKENS),
            temperature: request.temperature,
            top_p: None,
        }
    }
}

impl TextRequest {
    pub(super) fn one_user_turn(
        input: String,
        max_output: u32,
        temperature: f32,
        top_p: f32,
    ) -> Self {
        Self {
            messages: vec![Turn {
                role: Role::User,
                content: input,
            }],
            max_output,
            temperature: Some(temperature),
            top_p: Some(top_p),
        }
    }
}

struct Bound {
    bytes: Bytes,
    max_output: u32,
}

impl Bound {
    fn new(
        request: impl Into<TextRequest>,
        grant: &OwnedHttpGrant,
    ) -> Result<Self, ChatCompletionsError> {
        Self::for_owner(request, grant.model_alias(), grant.fixed_system_preamble())
    }

    fn for_owner(
        request: impl Into<TextRequest>,
        alias: &str,
        fixed_preamble: Option<&str>,
    ) -> Result<Self, ChatCompletionsError> {
        #[derive(Serialize)]
        struct OwnerInput<'a> {
            model: &'a str,
            messages: Vec<Turn>,
            stream: bool,
            n: u8,
            max_tokens: u32,
            #[serde(skip_serializing_if = "Option::is_none")]
            temperature: Option<f32>,
            #[serde(skip_serializing_if = "Option::is_none")]
            top_p: Option<f32>,
        }
        let request = request.into();
        let mut messages = request.messages;
        if let Some(preamble) = fixed_preamble {
            if preamble.contains('\0') {
                return Err(ChatCompletionsError::Runtime(HttpError::Protocol));
            }
            if messages[0].role == Role::System {
                return Err(ChatCompletionsError::UnsupportedRequest);
            }
            messages.insert(
                0,
                Turn {
                    role: Role::System,
                    content: preamble.to_owned(),
                },
            );
        }
        let max_output = request.max_output;
        let serialized = serde_json::to_vec(&OwnerInput {
            model: alias,
            messages,
            stream: false,
            n: 1,
            max_tokens: max_output,
            temperature: request.temperature,
            top_p: request.top_p,
        })
        .map_err(|_| ChatCompletionsError::InvalidRequest)?;
        if serialized.len() > MAX_INPUT_BYTES {
            return Err(ChatCompletionsError::InvalidRequest);
        }
        Ok(Self {
            bytes: serialized.into(),
            max_output,
        })
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Finish {
    Stop,
    Length,
}

#[derive(Deserialize, Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
    prompt_tokens_details: PromptTokensDetails,
}

#[derive(Deserialize, Serialize)]
struct PromptTokensDetails {
    cached_tokens: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerMessage {
    role: Role,
    content: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerChoice {
    index: usize,
    finish_reason: Finish,
    message: WorkerMessage,
    // Absent or null is allowed by the native serializer for plain text.
    logprobs: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct WorkerTerminal {
    id: String,
    object: String,
    created: u64,
    model: String,
    choices: [WorkerChoice; 1],
    usage: Usage,
}

struct ProvenTerminal(WorkerTerminal);

impl ProvenTerminal {
    fn prove(raw: &[u8], alias: &str, counted: u32, max_output: u32) -> Result<Self, HttpError> {
        // Check the original byte envelope. Parsed Value would silently
        // coalesce duplicate fields that matter to terminal identity.
        let reply: WorkerTerminal = serde_json::from_slice(raw).map_err(|_| HttpError::Protocol)?;
        if reply.model != alias {
            return Err(HttpError::WrongService);
        }
        let [choice] = &reply.choices;
        let usage = &reply.usage;
        if reply.object != "chat.completion"
            || reply.created == 0
            || reply.id.is_empty()
            || reply.id.len() > 128
            || !reply.id.bytes().all(|byte| byte.is_ascii_graphic())
            || choice.index != 0
            || choice.message.role != Role::Assistant
            || choice.logprobs.is_some()
            || usage.prompt_tokens != counted
            || usage.prompt_tokens_details.cached_tokens > usage.prompt_tokens
            || usage.prompt_tokens.checked_add(usage.completion_tokens) != Some(usage.total_tokens)
            || usage.completion_tokens > max_output
            || (choice.finish_reason == Finish::Length && usage.completion_tokens != max_output)
        {
            return Err(HttpError::Protocol);
        }
        if choice.message.content.len() > MAX_OUTPUT_BYTES {
            return Err(HttpError::Limit);
        }
        Ok(Self(reply))
    }

    fn into_text(self) -> CheckedText {
        let [choice] = self.0.choices;
        CheckedText {
            created: self.0.created,
            content: choice.message.content,
            finish: choice.finish_reason,
            usage: self.0.usage,
        }
    }
}

/// Exact terminal evidence without worker identifiers or output of any
/// public API protocol. Each frontend projects only what it can attest.
pub(super) struct CheckedText {
    created: u64,
    pub(super) content: String,
    pub(super) finish: Finish,
    usage: Usage,
}

impl CheckedText {
    fn project_chat(self) -> Result<ChatCompletionsReply, HttpError> {
        Ok(ChatCompletionsReply {
            id: fresh_id("chatcmpl-")?,
            object: "chat.completion",
            created: self.created,
            model: OPENAI_CHAT_MODEL,
            choices: [ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant",
                    content: self.content,
                },
                finish_reason: self.finish,
                logprobs: (),
            }],
            usage: self.usage,
        })
    }
}

#[derive(Serialize)]
pub struct ChatCompletionsReply {
    id: String,
    object: &'static str,
    created: u64,
    model: &'static str,
    choices: [ChatChoice; 1],
    usage: Usage,
}

#[derive(Serialize)]
struct ChatChoice {
    index: u8,
    message: ChatMessage,
    finish_reason: Finish,
    logprobs: (),
}

#[derive(Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

impl ServeAdmission {
    /// Only the authenticated native Serve controller can obtain this
    /// opaque admission. Its supervisor owns worker retirement and must
    /// finish reaping the exact worker if an exchange is dropped or returns
    /// CompletionUnconfirmed. No alternate worker, key or origin is admitted.
    pub(crate) async fn complete_chat_completions(
        &self,
        ready: &ReadyConnection,
        raw: &[u8],
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<ChatCompletionsReply, ChatCompletionsError> {
        self.generate_owned_text(ready, parse(raw)?.into(), cancel)
            .await?
            .project_chat()
            .map_err(ChatCompletionsError::Runtime)
    }

    pub(super) async fn generate_owned_text(
        &self,
        ready: &ReadyConnection,
        request: TextRequest,
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<CheckedText, ChatCompletionsError> {
        if !self.owns(ready) {
            return Err(ChatCompletionsError::Runtime(HttpError::Stopped));
        }
        let grant = ready
            .owned_http_grant()
            .map_err(|_| ChatCompletionsError::Runtime(HttpError::Stopped))?;
        let job = Bound::new(request, &grant)?;
        let deadline = Instant::now() + ADMISSION;
        let mut transport = OwnedTransport::connect(&grant, cancel, deadline)
            .await
            .map_err(ChatCompletionsError::Runtime)?;
        exchange(&mut transport, grant.model_alias(), job, cancel, deadline).await
    }
}

async fn exchange(
    transport: &mut OwnedTransport,
    alias: &str,
    job: Bound,
    cancel: &mut watch::Receiver<bool>,
    deadline: Instant,
) -> Result<CheckedText, ChatCompletionsError> {
    use ChatCompletionsError::{CompletionUnconfirmed, Runtime};
    let context = transport
        .chat_context_tokens(alias, cancel, deadline)
        .await
        .map_err(Runtime)?;
    let counted = transport
        .chat_input_tokens(job.bytes.clone(), cancel, deadline)
        .await
        .map_err(Runtime)?;
    if !fits(counted, job.max_output, context) {
        return Err(Runtime(HttpError::ContextTooLarge));
    }
    transport.ensure_current().map_err(Runtime)?;
    if *cancel.borrow() || cancel.has_changed().is_err() {
        return Err(Runtime(HttpError::Canceled));
    }
    // No proof of a terminal after dispatch: the exact session is poisoned,
    // including malformed full bodies, exhausted wire budgets and disconnect.
    let raw = transport
        .complete_chat_json(job.bytes, cancel, Instant::now() + REPLY)
        .await
        .map_err(CompletionUnconfirmed)?;
    let terminal = ProvenTerminal::prove(&raw, alias, counted, job.max_output)
        .map_err(CompletionUnconfirmed)?;
    transport.ensure_current().map_err(CompletionUnconfirmed)?;
    // Projection and a late cancel cannot unprove the recorded terminal.
    if *cancel.borrow() || cancel.has_changed().is_err() {
        return Err(Runtime(HttpError::Canceled));
    }
    Ok(terminal.into_text())
}

#[cfg(test)]
pub(super) mod tests;
