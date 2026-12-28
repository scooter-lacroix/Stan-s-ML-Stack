use super::tasks::{Score, Task};
use crate::inference_http::{
    HttpError, JsonEndpoint, OwnedHttpGrant, OwnedTransport, SseEnd, SseEndpoint,
};
use serde::Deserialize;
use serde_json::json;
use tokio::{sync::watch, time::Instant};

pub(super) const OUTPUT_TOKENS: u32 = 512;
pub(super) const REQUEST_SECONDS: u64 = 45;
pub(super) const RESPONSE_BYTES: usize = 32 * 1024;
const TOKEN_RESPONSE_BYTES: usize = 128 * 1024;
const INPUT_TOKEN_LIMIT: usize = 8192;

pub(super) const POLICY: &str =
    "fixed-framed-local-completion-v1; sampling=temp0,seed1; unspecified sampler defaults pinned to runtime; output=512; cache=false; eos=true; tools=0; timeout=45s";

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum CaseFailure {
    Context,
    ContextChanged,
    Deadline,
    Transport,
    Protocol,
    Truncated,
    Canceled,
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Reading {
    pub score: Score,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<super::ArtifactEvidence>,
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub first_text_us: u64,
    pub elapsed_us: u64,
}

#[derive(Deserialize)]
struct Tokens {
    tokens: Vec<u32>,
}

#[derive(Deserialize)]
struct CompletionFrame {
    stop: bool,
    #[serde(default)]
    content: String,
    tokens_evaluated: Option<u32>,
    tokens_predicted: Option<u32>,
    stop_type: Option<String>,
    truncated: Option<bool>,
    error: Option<serde::de::IgnoredAny>,
}

struct Completion {
    response: String,
    start: Instant,
    first_text_us: Option<u64>,
    end: Option<Result<(u32, u32, u64), CaseFailure>>,
    frames: usize,
}

impl Completion {
    fn new(start: Instant) -> Self {
        Self {
            response: String::new(),
            start,
            first_text_us: None,
            end: None,
            frames: 0,
        }
    }

    fn feed(&mut self, data: &[u8], at: Instant) -> Result<(), HttpError> {
        self.frames += 1;
        if self.end.is_some() || self.frames > 2048 || data.len() > 64 * 1024 {
            return Err(HttpError::Protocol);
        }
        let frame: CompletionFrame =
            serde_json::from_slice(data).map_err(|_| HttpError::Protocol)?;
        if frame.error.is_some() {
            return Err(HttpError::Protocol);
        }
        let elapsed = at
            .checked_duration_since(self.start)
            .and_then(|duration| u64::try_from(duration.as_micros()).ok())
            .filter(|&duration| duration > 0 && duration <= REQUEST_SECONDS * 1_000_000)
            .ok_or(HttpError::Protocol)?;
        if frame.stop {
            if !frame.content.is_empty() && frame.content != self.response {
                return Err(HttpError::Protocol);
            }
            let (Some(input), Some(output)) = (frame.tokens_evaluated, frame.tokens_predicted)
            else {
                return Err(HttpError::Protocol);
            };
            if input == 0 || output == 0 || output > OUTPUT_TOKENS {
                return Err(HttpError::Protocol);
            }
            self.end = Some(match (frame.truncated, frame.stop_type.as_deref()) {
                (Some(true), _) | (Some(false), Some("limit" | "length" | "content_filter")) => {
                    Err(CaseFailure::Truncated)
                }
                (Some(false), Some("eos" | "word" | "stop")) if output < OUTPUT_TOKENS => {
                    Ok((input, output, elapsed))
                }
                (Some(false), Some("eos" | "word" | "stop")) => Err(CaseFailure::Truncated),
                _ => Err(CaseFailure::Protocol),
            });
        } else if !frame.content.is_empty() {
            if frame.content.len() > RESPONSE_BYTES - self.response.len() {
                return Err(HttpError::Limit);
            }
            self.first_text_us.get_or_insert(elapsed);
            self.response.push_str(&frame.content);
        }
        Ok(())
    }

    fn finish(
        self,
        generation: SseEnd,
        task: &Task,
        prompt_tokens: u32,
    ) -> Result<Reading, CaseFailure> {
        // The native completion endpoint terminates by clean EOF after its
        // audited stop frame. A generic chat DONE marker would stop the
        // transport before we could verify no duplicate terminal followed it.
        if generation != SseEnd::Eof {
            return Err(CaseFailure::Protocol);
        }
        let (input, output, elapsed) = self.end.ok_or(CaseFailure::Protocol)??;
        let first = self.first_text_us.ok_or(CaseFailure::Protocol)?;
        if input != prompt_tokens || self.response.trim().is_empty() || first > elapsed {
            return Err(CaseFailure::Protocol);
        }
        Ok(Reading {
            score: task.score(&self.response),
            artifact: task.artifact(&self.response),
            input_tokens: input,
            output_tokens: output,
            first_text_us: first,
            elapsed_us: elapsed,
        })
    }
}

fn transport_failure(error: HttpError) -> CaseFailure {
    match error {
        HttpError::Canceled => CaseFailure::Canceled,
        HttpError::Timeout => CaseFailure::Deadline,
        HttpError::Protocol | HttpError::Incomplete | HttpError::Limit => CaseFailure::Protocol,
        _ => CaseFailure::Transport,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Framing {
    RecognizedChatMl,
    ReviewedChatMl,
    ReviewedLlama3,
}

impl Framing {
    pub(super) fn from_proof(proof: crate::inference_service::PromptFormatProof) -> Option<Self> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            use crate::inference_service::BuiltInPromptFormat;
            Some(
                match (proof.format(), proof.fixed_system_preamble().is_some()) {
                    (BuiltInPromptFormat::ChatMl, true) => Self::RecognizedChatMl,
                    (BuiltInPromptFormat::ChatMl, false) => Self::ReviewedChatMl,
                    (BuiltInPromptFormat::Llama3, false) => Self::ReviewedLlama3,
                    (BuiltInPromptFormat::Llama3, true) => return None,
                },
            )
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = proof;
            None
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn frame(grant: &OwnedHttpGrant, reviewed: Framing, input: &str) -> Result<String, CaseFailure> {
    let proof = grant.prompt_format_proof().ok_or(CaseFailure::Protocol)?;
    if Framing::from_proof(proof) != Some(reviewed) {
        return Err(CaseFailure::Protocol);
    }
    // Fixed suite text only. Deliberately separate from Playground/chat:
    // explicitly frame the trusted user task for the proved built-in, do
    // not parse or execute a model/user template or a submitted transcript.
    Ok(match reviewed {
        Framing::RecognizedChatMl => {
            let system=proof.fixed_system_preamble().ok_or(CaseFailure::Protocol)?;
            format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n")
        }
        Framing::ReviewedChatMl => format!("<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n"),
        Framing::ReviewedLlama3 => format!(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{input}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        ),
    })
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn frame(_grant: &OwnedHttpGrant, _reviewed: Framing, _input: &str) -> Result<String, CaseFailure> {
    Err(CaseFailure::Transport)
}
/// The fixed suite needs the reviewed context exactly. An optional verified
/// file declaration independently bounds what the pinned owner can report.
#[derive(Clone, Copy)]
pub(super) struct ExpectedSlot {
    pub requested: u32,
    pub trained: Option<u32>,
}
impl ExpectedSlot {
    pub fn possible(self, slot: u32) -> bool {
        self.trained.is_none_or(|trained| slot <= trained)
    }
}

pub(super) struct Attempt {
    pub effective_context: Option<u32>,
    pub result: Result<Reading, CaseFailure>,
}

impl Attempt {
    fn unavailable(error: CaseFailure) -> Self {
        Self {
            effective_context: None,
            result: Err(error),
        }
    }
}

/// No external URL, user prompt, template, tokenizer or model-provided
/// query is used. The transport proves the same app-owned model per request.
pub(super) async fn measure(
    grant: &OwnedHttpGrant,
    task: &Task,
    reviewed: Framing,
    expected: ExpectedSlot,
    mut cancel: watch::Receiver<bool>,
    deadline: Instant,
) -> Attempt {
    let prompt = match frame(grant, reviewed, &task.input()) {
        Ok(prompt) => prompt,
        Err(error) => return Attempt::unavailable(error),
    };
    let mut owned = match OwnedTransport::connect(grant, &mut cancel, deadline).await {
        Ok(owned) => owned,
        Err(error) => return Attempt::unavailable(transport_failure(error)),
    };
    measure_on_connection(
        &mut owned,
        grant.model_alias(),
        task,
        prompt,
        expected,
        &mut cancel,
        deadline,
    )
    .await
}

pub(super) async fn measure_on_connection(
    owned: &mut OwnedTransport,
    alias: &str,
    task: &Task,
    prompt: String,
    expected: ExpectedSlot,
    cancel: &mut watch::Receiver<bool>,
    deadline: Instant,
) -> Attempt {
    // The startup path already proves /props is credential-protected. Ask
    // this same owned connection before submitting any task input/count or
    // generation; do not use flags or an observation from another client.
    let effective = match owned.chat_context_tokens(alias, cancel, deadline).await {
        Ok(effective) => effective,
        Err(error) => return Attempt::unavailable(transport_failure(error)),
    };
    if !expected.possible(effective) {
        // Do not turn an impossible same-value response into verified
        // capacity. The request did not reach tokenization or generation.
        return Attempt::unavailable(CaseFailure::ContextChanged);
    }
    let result = if effective != expected.requested {
        Err(CaseFailure::ContextChanged)
    } else {
        generate_checked(owned, task, prompt, effective, cancel, deadline).await
    };
    Attempt {
        effective_context: Some(effective),
        result,
    }
}

async fn generate_checked(
    owned: &mut OwnedTransport,
    task: &Task,
    prompt: String,
    effective: u32,
    cancel: &mut watch::Receiver<bool>,
    deadline: Instant,
) -> Result<Reading, CaseFailure> {
    let result = owned
        .post_json(
            JsonEndpoint::Tokenize,
            json!({"content":prompt,"add_special":false,"parse_special":true,"with_pieces":false})
                .to_string()
                .into_bytes(),
            TOKEN_RESPONSE_BYTES,
            cancel,
            deadline,
        )
        .await
        .map_err(transport_failure)?;
    let tokens: Tokens = serde_json::from_value(result).map_err(|_| CaseFailure::Protocol)?;
    let count = u32::try_from(tokens.tokens.len()).map_err(|_| CaseFailure::Protocol)?;
    if count == 0 || tokens.tokens.len() > INPUT_TOKEN_LIMIT {
        return Err(CaseFailure::Protocol);
    }
    // The owner runtime reserves the last live slot position.
    if count
        .checked_add(OUTPUT_TOKENS)
        .is_none_or(|total| total >= effective)
    {
        return Err(CaseFailure::Context);
    }
    let request = json!({
        "prompt":tokens.tokens,"stream":true,"return_tokens":true,"cache_prompt":false,
        "ignore_eos":false,"n_predict":OUTPUT_TOKENS,"temperature":0,"seed":1
    })
    .to_string()
    .into_bytes();
    let mut response = Completion::new(Instant::now());
    let ended = owned
        .post_sse(
            SseEndpoint::Completion,
            request,
            cancel,
            deadline,
            |bytes, at| response.feed(bytes, at),
        )
        .await
        .map_err(transport_failure)?;
    response.finish(ended, task, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference_eval::tasks::TASKS;
    use std::time::Duration;

    #[tokio::test]
    async fn in_memory_owned_http_checks_effective_capacity_before_tokenizer_and_sse() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        struct Scenario {
            props: serde_json::Value,
            status: &'static str,
            tokenize: bool,
            complete: bool,
            observed: Option<u32>,
            error: Option<CaseFailure>,
        }
        fn props(n: u64) -> serde_json::Value {
            json!({"model_alias":"fixture-model","default_generation_settings":{"n_ctx":n}})
        }
        // 32 tokenized input + 512 output leaves exactly one slot at 545.
        let scenarios = [
            Scenario {
                props: props(545),
                status: "200 OK",
                tokenize: true,
                complete: true,
                observed: Some(545),
                error: None,
            },
            Scenario {
                props: props(544),
                status: "200 OK",
                tokenize: false,
                complete: false,
                observed: Some(544),
                error: Some(CaseFailure::ContextChanged),
            },
            Scenario {
                props: props(546),
                status: "200 OK",
                tokenize: false,
                complete: false,
                observed: Some(546),
                error: Some(CaseFailure::ContextChanged),
            },
            Scenario {
                props: json!({"model_alias":"wrong-alias","default_generation_settings":{"n_ctx":545}}),
                status: "200 OK",
                tokenize: false,
                complete: false,
                observed: None,
                error: Some(CaseFailure::Transport),
            },
            Scenario {
                props: props(0),
                status: "200 OK",
                tokenize: false,
                complete: false,
                observed: None,
                error: Some(CaseFailure::Protocol),
            },
            Scenario {
                props: props(1),
                status: "200 OK",
                tokenize: false,
                complete: false,
                observed: None,
                error: Some(CaseFailure::Protocol),
            },
            Scenario {
                props: props(u64::from(u32::MAX) + 1),
                status: "200 OK",
                tokenize: false,
                complete: false,
                observed: None,
                error: Some(CaseFailure::Protocol),
            },
            Scenario {
                props: json!({"model_alias":"fixture-model","default_generation_settings":{"n_ctx":"545"}}),
                status: "200 OK",
                tokenize: false,
                complete: false,
                observed: None,
                error: Some(CaseFailure::Protocol),
            },
            // Even a matching request + fresh authenticated response cannot
            // outrank the exact model's lower trained ceiling.
            Scenario {
                props: props(4096),
                status: "200 OK",
                tokenize: false,
                complete: false,
                observed: None,
                error: Some(CaseFailure::ContextChanged),
            },
            Scenario {
                props: props(545),
                status: "401 Unauthorized",
                tokenize: false,
                complete: false,
                observed: None,
                error: Some(CaseFailure::Transport),
            },
            Scenario {
                props: props(544),
                status: "200 OK",
                tokenize: true,
                complete: false,
                observed: Some(544),
                error: Some(CaseFailure::Context),
            },
        ];
        for scenario in scenarios {
            let (client, server) = tokio::io::duplex(8192);
            let mut requests = vec![
                (
                    "GET /v1/models",
                    "application/json",
                    "200 OK",
                    json!({"data":[{"id":"fixture-model"}]}).to_string(),
                ),
                (
                    "GET /props",
                    "application/json",
                    scenario.status,
                    scenario.props.to_string(),
                ),
            ];
            if scenario.tokenize {
                requests.push((
                    "POST /tokenize",
                    "application/json",
                    "200 OK",
                    json!({"tokens":vec![4;32]}).to_string(),
                ));
            }
            if scenario.complete {
                let response=concat!(
                    "data: {\"stop\":false,\"content\":\"{\\\"reducer\\\":\\\"sum\\\",\\\"filter\\\":\\\"positive\\\",\\\"map\\\":\\\"identity\\\"}\"}\n\n",
                    "data: {\"stop\":true,\"tokens_evaluated\":32,\"tokens_predicted\":12,\"truncated\":false,\"stop_type\":\"eos\"}\n\n",
                );
                requests.push((
                    "POST /completion",
                    "text/event-stream",
                    "200 OK",
                    response.to_owned(),
                ));
            }
            let expected = if scenario.props["default_generation_settings"]["n_ctx"] == 4096 {
                ExpectedSlot {
                    requested: 4096,
                    trained: Some(2048),
                }
            } else {
                ExpectedSlot {
                    requested: if scenario.error == Some(CaseFailure::Context) {
                        544
                    } else {
                        545
                    },
                    trained: Some(8192),
                }
            };
            let server = tokio::spawn(async move {
                let mut owned = BufReader::new(server);
                let mut line = String::new();
                for (route, content_type, status, body) in requests {
                    owned.read_line(&mut line).await.unwrap();
                    assert_eq!(line.trim_end(), format!("{route} HTTP/1.1"));
                    let mut auth = false;
                    let mut length = 0;
                    loop {
                        line.clear();
                        assert_ne!(owned.read_line(&mut line).await.unwrap(), 0);
                        if line == "\r\n" {
                            break;
                        }
                        let lower = line.to_ascii_lowercase();
                        auth |= line.trim_end() == "authorization: Bearer fixture-local";
                        if let Some(n) = lower.strip_prefix("content-length:") {
                            length = n.trim().parse::<usize>().unwrap();
                        }
                    }
                    assert!(auth && length < 8192);
                    if length > 0 {
                        let mut body = vec![0u8; length];
                        owned.read_exact(&mut body).await.unwrap();
                        let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
                        if route == "POST /tokenize" {
                            assert_eq!(request["parse_special"], true);
                        }
                        if route == "POST /completion" {
                            assert_eq!(request["prompt"].as_array().unwrap().len(), 32);
                            assert_eq!(request["n_predict"], 512);
                            assert_eq!(request["cache_prompt"], false);
                        }
                    }
                    if route == "POST /completion" {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                    let reply=format!("HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\n\r\n{body}",body.len());
                    owned.get_mut().write_all(reply.as_bytes()).await.unwrap();
                    line.clear();
                }
                // Drop is the only permitted next event; an unapproved
                // tokenizer or SSE request would arrive in this same stream.
                assert_eq!(
                    owned.read_line(&mut line).await.unwrap(),
                    0,
                    "unexpected route {line:?}"
                );
            });
            let (_present, ended) = watch::channel(false);
            let (_stop, mut cancel) = watch::channel(false);
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut owned = OwnedTransport::verified_in_memory(
                client,
                "fixture-model",
                ended,
                &mut cancel,
                deadline,
            )
            .await
            .unwrap();
            let attempt = measure_on_connection(
                &mut owned,
                "fixture-model",
                &TASKS[0],
                "known test".into(),
                expected,
                &mut cancel,
                deadline,
            )
            .await;
            assert_eq!(attempt.effective_context, scenario.observed);
            assert_eq!(attempt.result.as_ref().err().copied(), scenario.error);
            if scenario.complete {
                let exact = attempt.result.unwrap();
                assert_eq!(
                    (exact.input_tokens, exact.output_tokens, exact.score.passed),
                    (32, 12, 8)
                );
            }
            drop(owned);
            tokio::time::timeout(Duration::from_secs(1), server)
                .await
                .unwrap()
                .unwrap();
        }
    }

    #[test]
    fn eos_requires_explicit_non_truncated_owner_terminal() {
        let start = Instant::now();
        for (flag, expected) in [
            ("true", CaseFailure::Truncated),
            ("null", CaseFailure::Protocol),
        ] {
            let mut completion = Completion::new(start);
            completion
                .feed(
                    br#"{"stop":false,"content":"answer"}"#,
                    start + Duration::from_millis(1),
                )
                .unwrap();
            let terminal = format!(
                r#"{{"stop":true,"tokens_evaluated":32,"tokens_predicted":12,"stop_type":"eos","truncated":{flag}}}"#
            );
            completion
                .feed(terminal.as_bytes(), start + Duration::from_millis(2))
                .unwrap();
            assert_eq!(completion.finish(SseEnd::Eof, &TASKS[0], 32), Err(expected));
        }
    }

    #[test]
    fn finished_stop_followed_by_chat_done_is_not_native_eof_evidence() {
        let start = Instant::now();
        let mut completion = Completion::new(start);
        completion
            .feed(
                br#"{"stop":false,"content":"answer"}"#,
                start + Duration::from_millis(1),
            )
            .unwrap();
        completion
            .feed(
                br#"{"stop":true,"tokens_evaluated":123,"tokens_predicted":8,"stop_type":"eos","truncated":false}"#,
                start + Duration::from_millis(2),
            )
            .unwrap();
        assert_eq!(
            completion.finish(SseEnd::Done, &TASKS[0], 123),
            Err(CaseFailure::Protocol)
        );
    }

    #[test]
    fn valid_answer_has_exact_counts_and_does_not_score_truncation_or_stale_terminal() {
        let start = Instant::now();
        let tick = |ms| start + Duration::from_millis(ms);
        let mut completion = Completion::new(start);
        completion
            .feed(
                br#"{"stop":false,"content":"{\"reducer\":\"sum\","}"#,
                tick(1),
            )
            .unwrap();
        completion
            .feed(
                br#"{"stop":false,"content":"\"filter\":\"positive\",\"map\":\"identity\"}"}"#,
                tick(3),
            )
            .unwrap();
        completion
            .feed(
                br#"{"stop":true,"tokens_evaluated":123,"tokens_predicted":27,"stop_type":"eos","truncated":false}"#,
                tick(5),
            )
            .unwrap();
        assert!(completion
            .feed(br#"{"stop":false,"content":"late"}"#, tick(6))
            .is_err());
        let result = completion.finish(SseEnd::Eof, &TASKS[0], 123).unwrap();
        assert_eq!(
            (
                result.score.passed,
                result.score.checks,
                result.first_text_us,
                result.elapsed_us
            ),
            (8, 8, 1000, 5000)
        );
        for bad in [
            None,
            Some(br#"{"stop":true,"tokens_evaluated":123,"tokens_predicted":512,"stop_type":"limit","truncated":true}"#.as_slice()),

            Some(br#"{"stop":true,"tokens_evaluated":122,"tokens_predicted":2,"stop_type":"eos","truncated":false}"#.as_slice()),
            Some(br#"{"stop":true,"tokens_evaluated":123,"tokens_predicted":2}"#.as_slice()),
            Some(br#"{"stop":true,"tokens_evaluated":123,"tokens_predicted":2,"stop_type":"unknown","truncated":false}"#.as_slice()),
        ] {
            let mut unfinished = Completion::new(start);
            unfinished.feed(br#"{"stop":false,"content":"answer"}"#,tick(1)).unwrap();
            if let Some(bad) = bad {unfinished.feed(bad,tick(2)).unwrap();}
            assert!(unfinished.finish(SseEnd::Eof,&TASKS[0],123).is_err());
        }
    }
}
