//! Bounded stateless, nonstreaming Responses compatibility. The native
//! transport remains the attested Chat JSON route. There is no native
//! Responses request, hidden retry, persistence, or conversation lookup.
use super::{
    local_messages::fresh_id,
    local_openai_chat::{
        ChatCompletionsError, CheckedText, Finish, TextRequest, MAX_OUTPUT_TOKENS,
        OPENAI_CHAT_MODEL,
    },
    ServeAdmission, DEFAULT_RESPONSE_TOKENS, MAX_INPUT_BYTES,
};
use crate::{inference_http::HttpError, inference_service::ReadyConnection};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::watch;

pub const RESPONSES_MODEL: &str = OPENAI_CHAT_MODEL;
pub const MIN_RESPONSES_OUTPUT_TOKENS: u32 = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResponsesError {
    UnsupportedRequest,
    InvalidRequest,
    WrongModel,
    Runtime(HttpError),
    /// Retire and confirm cleanup of the exact worker; this is not an
    /// incomplete response record or authorization to admit a new turn.
    CompletionUnconfirmed(HttpError),
}

impl From<ChatCompletionsError> for ResponsesError {
    fn from(error: ChatCompletionsError) -> Self {
        match error {
            ChatCompletionsError::UnsupportedRequest => Self::UnsupportedRequest,
            ChatCompletionsError::InvalidRequest => Self::InvalidRequest,
            ChatCompletionsError::WrongModel => Self::WrongModel,
            ChatCompletionsError::Runtime(error) => Self::Runtime(error),
            ChatCompletionsError::CompletionUnconfirmed(error) => {
                Self::CompletionUnconfirmed(error)
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    input: String,
    store: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_output_tokens: Option<u32>,
}

impl Request {
    fn parse(raw: &[u8]) -> Result<Self, ResponsesError> {
        if raw.len() > MAX_INPUT_BYTES {
            return Err(ResponsesError::InvalidRequest);
        }
        let request: Self = serde_json::from_slice(raw).map_err(|e| {
            if e.is_data() {
                ResponsesError::UnsupportedRequest
            } else {
                ResponsesError::InvalidRequest
            }
        })?;
        if request.model != RESPONSES_MODEL {
            return Err(ResponsesError::WrongModel);
        }
        if request.store || request.stream {
            return Err(ResponsesError::UnsupportedRequest);
        }
        if request.input.trim().is_empty()
            || request.input.contains('\0')
            || request
                .max_output_tokens
                .is_some_and(|n| !(MIN_RESPONSES_OUTPUT_TOKENS..=MAX_OUTPUT_TOKENS).contains(&n))
        {
            return Err(ResponsesError::InvalidRequest);
        }
        Ok(request)
    }

    fn bind(self, created_at: u64) -> (TextRequest, ResponseFacts) {
        let max_output_tokens = self.max_output_tokens.unwrap_or(DEFAULT_RESPONSE_TOKENS);
        (
            TextRequest::one_user_turn(
                self.input,
                max_output_tokens,
                DEFAULT_TEMPERATURE,
                DEFAULT_TOP_P,
            ),
            ResponseFacts {
                created_at,
                max_output_tokens,
            },
        )
    }
}

#[derive(Clone, Copy)]
struct ResponseFacts {
    created_at: u64,
    max_output_tokens: u32,
}

impl ServeAdmission {
    /// The listener owns the authenticated exact Serve session. Unproven
    /// native completion still requires that session's exact worker reap.
    pub(crate) async fn complete_responses(
        &self,
        ready: &ReadyConnection,
        raw: &[u8],
        cancel: &mut watch::Receiver<bool>,
    ) -> Result<ResponsesReply, ResponsesError> {
        let request = Request::parse(raw)?;
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| ResponsesError::Runtime(HttpError::Unavailable))?
            .as_secs();
        let (request, facts) = request.bind(created_at);
        let terminal = self.generate_owned_text(ready, request, cancel).await?;
        ResponsesReply::project(terminal, facts).map_err(ResponsesError::Runtime)
    }
}

const DEFAULT_TEMPERATURE: f32 = 1.0;
const DEFAULT_TOP_P: f32 = 1.0;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
enum Status {
    Completed,
    Incomplete,
}

#[derive(Serialize)]
struct IncompleteDetails {
    reason: LimitReason,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum LimitReason {
    MaxOutputTokens,
}

#[derive(Serialize)]
pub struct ResponsesReply {
    id: String,
    object: &'static str,
    access_programs: (),
    created_at: u64,
    model: &'static str,
    status: Status,
    incomplete_details: Option<IncompleteDetails>,
    output: Vec<OutputMessage>,
    store: bool,
    background: bool,
    max_output_tokens: u32,
    previous_response_id: (),
    error: (),
    instructions: (),
    metadata: EmptyMetadata,
    parallel_tool_calls: bool,
    tool_choice: &'static str,
    tools: [(); 0],
    temperature: f32,
    top_p: f32,
    // The known aggregate is checked during native proof. The owner does
    // not prove the required cache-write and reasoning-token counters, so
    // the optional SDK usage object is unavailable in its entirety.
    usage: (),
}

#[derive(Serialize)]
struct EmptyMetadata {}

#[derive(Serialize)]
struct OutputMessage {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    status: Status,
    role: &'static str,
    content: [OutputText; 1],
}

#[derive(Serialize)]
struct OutputText {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
    annotations: [(); 0],
    logprobs: [(); 0],
}

impl ResponsesReply {
    fn project(answer: CheckedText, facts: ResponseFacts) -> Result<Self, HttpError> {
        let (status, incomplete_details) = match answer.finish {
            Finish::Stop => (Status::Completed, None),
            // The native proof admitted this length only with exact cap
            // equality and the counted context budget already checked.
            Finish::Length => (
                Status::Incomplete,
                Some(IncompleteDetails {
                    reason: LimitReason::MaxOutputTokens,
                }),
            ),
        };
        let id = fresh_id("resp_")?;
        let output = if answer.content.is_empty() {
            Vec::new()
        } else {
            vec![OutputMessage {
                id: fresh_id("msg_")?,
                kind: "message",
                status,
                role: "assistant",
                content: [OutputText {
                    kind: "output_text",
                    text: answer.content,
                    annotations: [],
                    logprobs: [],
                }],
            }]
        };
        Ok(Self {
            id,
            object: "response",
            access_programs: (),
            created_at: facts.created_at,
            model: RESPONSES_MODEL,
            status,
            incomplete_details,
            output,
            store: false,
            background: false,
            max_output_tokens: facts.max_output_tokens,
            previous_response_id: (),
            error: (),
            instructions: (),
            metadata: EmptyMetadata {},
            parallel_tool_calls: false,
            tool_choice: "none",
            tools: [],
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            usage: (),
        })
    }
}

#[cfg(test)]
pub(super) mod tests;
