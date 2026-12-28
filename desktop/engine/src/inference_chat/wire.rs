use crate::inference_http::{HttpError, SseEnd};
use serde::{Deserialize, Serialize};
const MAX_OUTPUT_BYTES: usize = 2 * 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Finish {
    Stop,
    Length,
    ContentFilter,
}
#[derive(Deserialize)]
struct Chunk {
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<serde_json::Value>,
}
#[derive(Deserialize)]
struct Choice {
    index: u32,
    delta: Delta,
    finish_reason: Option<Finish>,
}
#[derive(Deserialize)]
struct Delta {
    content: Option<String>,
    role: Option<String>,
    tool_calls: Option<serde_json::Value>,
    function_call: Option<serde_json::Value>,
}
#[derive(Default)]
pub(super) struct Reader {
    finished: Option<Finish>,
    bytes: usize,
}
impl Reader {
    pub(super) fn accept(
        &mut self,
        raw: &[u8],
        mut record: impl FnMut(&str),
    ) -> Result<(), HttpError> {
        let chunk: Chunk = serde_json::from_slice(raw).map_err(|_| HttpError::Protocol)?;
        if chunk.choices.is_empty() && chunk.usage.is_some() && self.finished.is_some() {
            return Ok(());
        }
        let [choice]: [Choice; 1] = chunk.choices.try_into().map_err(|_| HttpError::Protocol)?;
        if choice.index != 0
            || self.finished.is_some()
            || choice.delta.role.as_ref().is_some_and(|s| s != "assistant")
            || choice.delta.tool_calls.is_some()
            || choice.delta.function_call.is_some()
        {
            return Err(HttpError::Protocol);
        }
        if let Some(s) = choice.delta.content.filter(|s| !s.is_empty()) {
            self.bytes = self
                .bytes
                .checked_add(s.len())
                .filter(|n| *n <= MAX_OUTPUT_BYTES)
                .ok_or(HttpError::Limit)?;
            record(&s);
        }
        self.finished = choice.finish_reason;
        Ok(())
    }
    pub(super) fn finish(self, end: SseEnd) -> Result<Finish, HttpError> {
        if end != SseEnd::Done {
            return Err(HttpError::Incomplete);
        }
        self.finished.ok_or(HttpError::Incomplete)
    }
}
