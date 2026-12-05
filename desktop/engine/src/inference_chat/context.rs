//! A review compares exact text-chat payloads through the original owned
//! runtime. It tokenizes, never generates or rewrites the user's note.
use super::{ChatRequest, PrepareError, MAX_MESSAGES, NOTE_END, NOTE_TITLE};
use crate::inference_http::{HttpError, OwnedTransport};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::{sync::watch, time::Instant};

pub(super) const DEADLINE: Duration = Duration::from_secs(20);

#[derive(Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
pub enum ContextAction {
    Measure {
        prior_note: Option<String>,
        replacement_note: String,
        keep_exchanges: u16,
    },
    SendReviewed {
        note: String,
    },
}

pub(super) enum Work {
    Reply {
        body: Bytes,
        review_response_tokens: Option<u32>,
    },
    Measure(Comparison),
}

pub(super) struct Comparison {
    before: Option<Bytes>,
    after: Bytes,
    before_bytes: usize,
    after_bytes: usize,
    framed_note_bytes: usize,
    response_tokens: u32,
}

impl Work {
    pub(super) fn prepare(
        action: ContextAction,
        request: &ChatRequest,
        alias: &str,
        preamble: Option<&str>,
    ) -> Result<Self, String> {
        let response_tokens = request.settings.max_tokens.unwrap_or(512);
        match action {
            ContextAction::SendReviewed { note } => Ok(Self::Reply {
                body: request
                    .payload(
                        &request.messages,
                        MAX_MESSAGES,
                        alias,
                        preamble,
                        Some(&note),
                    )
                    .map_err(|error| error.to_string())?
                    .bytes
                    .into(),
                review_response_tokens: Some(response_tokens),
            }),
            ContextAction::Measure {
                prior_note,
                replacement_note,
                keep_exchanges,
            } => {
                // The last message is the prospective user's prompt. A review
                // can measure one additional turn at the ordinary message limit,
                // but can never send the oversized pre-compaction chat.
                let kept = usize::from(keep_exchanges) * 2 + 1;
                if kept >= request.messages.len() {
                    return Err("Choose how many recent exchanges to keep and replace at least one older exchange.".into());
                }
                let after = request
                    .payload(
                        &request.messages[request.messages.len() - kept..],
                        MAX_MESSAGES,
                        alias,
                        preamble,
                        Some(&replacement_note),
                    )
                    .map_err(|error| error.to_string())?;
                let (before, before_bytes) = match request.payload(
                    &request.messages,
                    MAX_MESSAGES + 1,
                    alias,
                    preamble,
                    prior_note.as_deref(),
                ) {
                    Ok(payload) => (Some(payload.bytes.into()), payload.input_bytes),
                    Err(PrepareError::InputLimit(bytes) | PrepareError::EnvelopeLimit(bytes)) => {
                        (None, bytes)
                    }
                    Err(error) => return Err(error.to_string()),
                };
                Ok(Self::Measure(Comparison {
                    before,
                    after: after.bytes.into(),
                    before_bytes,
                    after_bytes: after.input_bytes,
                    framed_note_bytes: NOTE_TITLE.len() + replacement_note.len() + NOTE_END.len(),
                    response_tokens,
                }))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Measurement {
    input_before: Option<u32>,
    input_after: u32,
    bytes_before: usize,
    bytes_after: usize,
    framed_note_bytes: usize,
    context_tokens: u32,
    response_tokens: u32,
    fits: bool,
}

// This pinned text-only server stops decode at the final slot token; leave
// that one unscheduled, independently of the user's requested reply limit.
fn fits(input: u32, response: u32, limit: u32) -> bool {
    input.checked_add(response).is_some_and(|v| v < limit)
}

pub(super) async fn measure(
    http: &mut OwnedTransport,
    alias: &str,
    canceled: &mut watch::Receiver<bool>,
    deadline: Instant,
    prepared: Comparison,
) -> Result<Measurement, HttpError> {
    let context_tokens = http.chat_context_tokens(alias, canceled, deadline).await?;
    let input_before = match prepared.before {
        Some(before) => Some(http.chat_input_tokens(before, canceled, deadline).await?),
        None => None,
    };
    let input_after = http
        .chat_input_tokens(prepared.after, canceled, deadline)
        .await?;
    Ok(Measurement {
        input_before,
        input_after,
        bytes_before: prepared.before_bytes,
        bytes_after: prepared.after_bytes,
        framed_note_bytes: prepared.framed_note_bytes,
        context_tokens,
        response_tokens: prepared.response_tokens,
        fits: fits(input_after, prepared.response_tokens, context_tokens),
    })
}

pub(super) async fn check_send(
    http: &mut OwnedTransport,
    alias: &str,
    canceled: &mut watch::Receiver<bool>,
    deadline: Instant,
    body: Bytes,
    response_tokens: u32,
) -> Result<(), HttpError> {
    let limit = http.chat_context_tokens(alias, canceled, deadline).await?;
    let input = http.chat_input_tokens(body, canceled, deadline).await?;
    if fits(input, response_tokens, limit) {
        Ok(())
    } else {
        Err(HttpError::ContextTooLarge)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_reserves_the_runtime_last_slot_token_without_overflow_or_clipping() {
        assert!(fits(30, 33, 64));
        assert!(!fits(31, 33, 64));
        assert!(!fits(1, 512, 512));
        assert!(!fits(u32::MAX, 3, u32::MAX));
    }
}
