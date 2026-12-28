//! Interpretation of the documented native llama.cpp completions protocol.
//! Do not use unless the approved executable attests to that exact contract.
use super::{BackendPhase, Sample, Unavailable, Workload, MAX_PROMPT, REQUEST_SECONDS};
use crate::inference_http::SseEnd;
use serde_json::{json, Value};
use tokio::time::Instant;

pub fn tokenize_request(workload: Workload) -> Vec<u8> {
    json!({"content":workload.pattern.text(),"add_special":false,"parse_special":false,
        "with_pieces":false})
    .to_string()
    .into_bytes()
}

pub fn prompt(value: &Value, requested: u32) -> Result<Vec<u32>, Unavailable> {
    if !(16..=MAX_PROMPT).contains(&requested) {
        return Err(Unavailable::InvalidEvidence);
    }
    let ids = value
        .get("tokens")
        .and_then(Value::as_array)
        .filter(|ids| (1..=MAX_PROMPT as usize).contains(&ids.len()))
        .ok_or(Unavailable::InvalidEvidence)?;
    let ids: Vec<u32> = ids
        .iter()
        .map(|id| id.as_u64().and_then(|n| u32::try_from(n).ok()))
        .collect::<Option<Vec<_>>>()
        .ok_or(Unavailable::InvalidEvidence)?;
    Ok(ids
        .iter()
        .copied()
        .cycle()
        .take(requested as usize)
        .collect())
}

pub fn completion_request(prompt: &[u32], workload: Workload) -> Vec<u8> {
    json!({"prompt":prompt,"stream":true,"return_tokens":true,"cache_prompt":false,
        "ignore_eos":true,"n_predict":workload.generate_tokens,"temperature":0,"seed":1})
    .to_string()
    .into_bytes()
}

pub struct Completion {
    started: Instant,
    first_output: Option<u64>,
    first_token: Option<u64>,
    result: Option<Sample>,
    events: u16,
}

impl Completion {
    pub fn start(started: Instant) -> Self {
        Self {
            started,
            first_output: None,
            first_token: None,
            result: None,
            events: 0,
        }
    }

    /// Supply transport delivery timestamps, not the time the UI decodes/paints.
    pub fn observe(&mut self, bytes: &[u8], at: Instant) -> Result<(), Unavailable> {
        if self.result.is_some() || self.events >= 2048 || bytes.len() > 64 * 1024 {
            return Err(Unavailable::InvalidEvidence);
        }
        self.events += 1;
        let elapsed = at
            .checked_duration_since(self.started)
            .and_then(|elapsed| u64::try_from(elapsed.as_micros()).ok())
            .filter(|&us| us > 0 && us <= REQUEST_SECONDS * 1_000_000)
            .ok_or(Unavailable::InvalidEvidence)?;
        let event: Value =
            serde_json::from_slice(bytes).map_err(|_| Unavailable::InvalidEvidence)?;
        let stop = event
            .get("stop")
            .and_then(Value::as_bool)
            .ok_or(Unavailable::InvalidEvidence)?;
        if event.get("error").is_some() {
            return Err(Unavailable::InvalidEvidence);
        }
        if !stop {
            if self.first_output.is_none()
                && event
                    .get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty())
            {
                self.first_output = Some(elapsed);
            }
            if self.first_token.is_none()
                && event
                    .get("tokens")
                    .and_then(Value::as_array)
                    .is_some_and(|tokens| {
                        !tokens.is_empty()
                            && tokens.iter().all(|token| {
                                token
                                    .as_u64()
                                    .is_some_and(|token| u32::try_from(token).is_ok())
                            })
                    })
            {
                self.first_token = Some(elapsed);
            }
            return Ok(());
        }
        // The pinned native server always reports this flag on its final
        // frame. Counts can still match a fixed workload after truncation.
        if event.get("truncated").and_then(Value::as_bool) != Some(false) {
            return Err(Unavailable::InvalidEvidence);
        }
        let count = |key: &str| {
            event
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or(Unavailable::InvalidEvidence)
        };
        let timings = event.get("timings");
        let phase = |tokens: &str, ms: &str| {
            let timings = timings?;
            let tokens = timings
                .get(tokens)?
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())?;
            let ms = timings.get(ms)?.as_f64()?;
            if !(0.0..=REQUEST_SECONDS as f64 * 1000.0).contains(&ms) {
                return None;
            }
            Some(BackendPhase {
                tokens,
                elapsed_us: (ms * 1000.0).round() as u64,
            })
        };
        self.result = Some(Sample {
            prompt_tokens: count("tokens_evaluated")?,
            generated_tokens: count("tokens_predicted")?,
            elapsed_us: elapsed,
            first_output_us: self.first_output,
            first_token_us: self.first_token,
            prefill: phase("prompt_n", "prompt_ms"),
            decode: phase("predicted_n", "predicted_ms"),
        });
        Ok(())
    }

    /// Native /completion requires both a successful final frame and clean
    /// EOF; an OpenAI [DONE] marker can stop decoding before the actual end.
    pub fn finish(self, end: SseEnd) -> Result<Sample, Unavailable> {
        if end != SseEnd::Eof {
            return Err(Unavailable::InvalidEvidence);
        }
        self.result.ok_or(Unavailable::InvalidEvidence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn records_distinct_first_token_and_text_only_from_owned_delivery() {
        let start = Instant::now();
        let mut completion = Completion::start(start);
        completion
            .observe(
                br#"{"stop":false,"tokens":[36],"content":""}"#,
                start + Duration::from_millis(11),
            )
            .unwrap();
        completion
            .observe(
                br#"{"stop":false,"tokens":[37,38],"content":"Text"}"#,
                start + Duration::from_millis(18),
            )
            .unwrap();
        completion.observe(br#"{"stop":true,"tokens_evaluated":128,"tokens_predicted":64,"truncated":false,"stop_type":"limit","timings":{"prompt_n":128,"prompt_ms":6,"predicted_n":63,"predicted_ms":154}}"#,
            start+Duration::from_millis(190)).unwrap();
        let measured = completion
            .finish(SseEnd::Eof)
            .unwrap()
            .checked(Workload::default())
            .unwrap();
        assert_eq!(measured.first_token_ms, Some(11.0));
        assert_eq!(measured.first_output_ms, Some(18.0));
        assert!(measured.decode_tokens_per_second.is_some());
    }

    #[test]
    fn matching_counts_require_non_truncated_native_terminal_and_clean_eof() {
        let start = Instant::now();
        let workload = Workload::default();
        let final_frame = json!({
            "stop": true,
            "tokens_evaluated": workload.prompt_tokens,
            "tokens_predicted": workload.generate_tokens,
            "stop_type": "limit",
            "truncated": false,
        });
        let observed = |terminal: &Value, valid, end| {
            let mut completion = Completion::start(start);
            completion
                .observe(
                    br#"{"stop":false,"tokens":[36],"content":"text"}"#,
                    start + Duration::from_millis(11),
                )
                .unwrap();
            assert_eq!(
                completion.observe(
                    terminal.to_string().as_bytes(),
                    start + Duration::from_millis(18),
                ),
                if valid {
                    Ok(())
                } else {
                    Err(Unavailable::InvalidEvidence)
                }
            );
            completion.finish(end)
        };
        let reading = observed(&final_frame, true, SseEnd::Eof)
            .unwrap()
            .checked(workload)
            .unwrap();
        assert_eq!(reading.prompt_tokens, workload.prompt_tokens);
        assert_eq!(reading.generated_tokens, workload.generate_tokens);
        assert!(matches!(
            observed(&final_frame, true, SseEnd::Done),
            Err(Unavailable::InvalidEvidence)
        ));

        let mut invalid = final_frame;
        for flag in [json!(true), json!(null), json!("false"), json!(0)] {
            invalid["truncated"] = flag;
            assert!(matches!(
                observed(&invalid, false, SseEnd::Eof),
                Err(Unavailable::InvalidEvidence)
            ));
        }
        invalid.as_object_mut().unwrap().remove("truncated");
        assert!(matches!(
            observed(&invalid, false, SseEnd::Eof),
            Err(Unavailable::InvalidEvidence)
        ));
    }

    #[test]
    fn strict_timing_count_bounds_and_final_stop() {
        let start = Instant::now();
        let mut truncated = Completion::start(start);
        truncated
            .observe(
                br#"{"stop":false,"content":"text"}"#,
                start + Duration::from_millis(5),
            )
            .unwrap();
        assert!(truncated.finish(SseEnd::Eof).is_err());
        assert!(prompt(&json!({"tokens":[1,-2]}), 16).is_err());
        assert_eq!(
            prompt(&json!({"tokens":[11,12]}), 16).unwrap(),
            [11, 12].repeat(8)
        );
        assert!(prompt(&json!({"tokens":[1]}), MAX_PROMPT + 1).is_err());
    }
}
