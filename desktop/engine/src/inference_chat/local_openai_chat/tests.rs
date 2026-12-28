use super::*;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream};

const OWNER_ALIAS: &str = "verified-private-model";
const GOOD: &[u8] = br#"{"model":"rusty-stack","max_completion_tokens":8,"messages":[{"role":"user","content":"What is 2+2?"}],"temperature":0.5}"#;

#[test]
fn plain_single_choice_input_is_real_and_unsupported_features_are_not_silently_dropped() {
    let base = serde_json::from_slice::<Value>(GOOD).unwrap();
    let parsed = parse(GOOD).unwrap();
    assert_eq!(parsed.max_tokens, Some(8));
    let bound = Bound::for_owner(parsed, OWNER_ALIAS, Some("reviewed system template")).unwrap();
    let native: Value = serde_json::from_slice(&bound.bytes).unwrap();
    assert_eq!(native["model"], OWNER_ALIAS);
    assert_eq!(native["stream"], false);
    assert_eq!(native["n"], 1);
    assert_eq!(native["temperature"], 0.5);
    assert!(native.get("top_p").is_none());
    assert!(matches!(
        Bound::for_owner(parse(GOOD).unwrap(), OWNER_ALIAS, Some("unsafe\0preamble")),
        Err(ChatCompletionsError::Runtime(HttpError::Protocol))
    ));
    assert_eq!(native["max_tokens"], 8);
    assert!(native.get("max_completion_tokens").is_none());
    assert_eq!(
        native["messages"][0],
        json!({"role":"system","content":"reviewed system template"})
    );
    assert_eq!(native["messages"][1], base["messages"][0]);
    for (field, value) in [
        ("stream", json!(true)),
        ("n", json!(2)),
        ("tools", json!([])),
        ("tool_choice", json!("none")),
        ("functions", json!([])),
        ("response_format", json!({"type":"json_object"})),
        ("stop", json!(["word"])),
        ("logprobs", json!(true)),
        (
            "messages",
            json!([{"role":"user","content":[{"type":"text","text":"x"}]}]),
        ),
        ("messages", json!([{"role":"developer","content":"x"}])),
        ("reasoning_effort", json!("high")),
        ("max_tokens", json!(8)), // canonical field plus its alias
    ] {
        let mut request = base.clone();
        request[field] = value;
        assert!(
            matches!(
                parse(&serde_json::to_vec(&request).unwrap()),
                Err(ChatCompletionsError::UnsupportedRequest)
            ),
            "unexpectedly accepted {field}"
        );
    }
    let single = TextRequest::one_user_turn("exact caller text".into(), 16, 1.0, 1.0);
    let with_pinned_template =
        Bound::for_owner(single, OWNER_ALIAS, Some("from reviewed launcher")).unwrap();
    let body: Value = serde_json::from_slice(&with_pinned_template.bytes).unwrap();
    assert_eq!(
        body,
        json!({
            "model":OWNER_ALIAS, "messages":[
                {"role":"system","content":"from reviewed launcher"},
                {"role":"user","content":"exact caller text"}
            ], "stream":false, "n":1, "max_tokens":16, "temperature":1.0, "top_p":1.0
        })
    );
    let mut with_system = base.clone();
    with_system["messages"] =
        json!([{"role":"system","content":"my system"},{"role":"user","content":"hi"}]);
    let raw = serde_json::to_vec(&with_system).unwrap();
    assert!(matches!(
        Bound::for_owner(parse(&raw).unwrap(), OWNER_ALIAS, Some("reviewed system")),
        Err(ChatCompletionsError::UnsupportedRequest)
    ));
    let accepted = Bound::for_owner(parse(&raw).unwrap(), OWNER_ALIAS, None).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&accepted.bytes).unwrap()["messages"],
        with_system["messages"]
    );
    let mut invalid = base.clone();
    invalid["max_completion_tokens"] = json!(32769);
    assert!(matches!(
        parse(&serde_json::to_vec(&invalid).unwrap()),
        Err(ChatCompletionsError::InvalidRequest)
    ));
    invalid["max_completion_tokens"] = json!(8);
    invalid["model"] = json!("different");
    assert!(matches!(
        parse(&serde_json::to_vec(&invalid).unwrap()),
        Err(ChatCompletionsError::WrongModel)
    ));
}

#[derive(Clone, Copy)]
pub(in crate::inference_chat) enum Case {
    Normal,
    Length,
    Context,
    WrongProps,
    LateInvalidation,
    Canceled,
    WrongModel,
    BadRole,
    ToolOutput,
    WrongFinish,
    BadUsage,
    ShortLength,
    Malformed,
    DuplicateModel,
    SseMedia,
    Responses { capped: bool, blank: bool },
}

async fn native_request(stream: &mut DuplexStream, route: &str) -> Bytes {
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(stream.read_u8().await.unwrap());
        assert!(head.len() <= 8192);
    }
    let head = std::str::from_utf8(&head).unwrap();
    assert_eq!(head.lines().next(), Some(route));
    for expected in [
        "authorization: Bearer fixture-local",
        "host: fixture.invalid",
        "accept: application/json",
    ] {
        assert!(
            head.lines().any(|h| h.eq_ignore_ascii_case(expected)),
            "missing {expected}"
        );
    }
    let len = head
        .lines()
        .find_map(|h| {
            let (n, val) = h.split_once(':')?;
            n.eq_ignore_ascii_case("content-length")
                .then(|| val.trim().parse().unwrap())
        })
        .unwrap_or(0);
    let mut body = vec![0; len];
    stream.read_exact(&mut body).await.unwrap();
    body.into()
}

async fn send(stream: &mut DuplexStream, raw: &[u8], media: &str) {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {media}\r\nContent-Length: {}\r\n\r\n",
        raw.len()
    );
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(raw).await.unwrap();
}

async fn send_json(stream: &mut DuplexStream, value: Value) {
    send(
        stream,
        &serde_json::to_vec(&value).unwrap(),
        "application/json",
    )
    .await;
}

async fn simulated_owner(
    case: Case,
    raw: &[u8],
) -> Result<ChatCompletionsReply, ChatCompletionsError> {
    simulated_text_terminal(case, parse(raw)?.into())
        .await?
        .project_chat()
        .map_err(ChatCompletionsError::Runtime)
}

pub(in crate::inference_chat) async fn simulated_text_terminal(
    case: Case,
    request: TextRequest,
) -> Result<CheckedText, ChatCompletionsError> {
    let (client, mut worker) = tokio::io::duplex(16_384);
    let (invalidate, ended) = watch::channel(false);
    let (cancel, mut canceled) = watch::channel(false);
    let (_held_invalidation, _held_cancel) = (invalidate.clone(), cancel.clone());
    let trusted =
        OwnedHttpGrant::new(1, OWNER_ALIAS.into(), "fixture-local".into(), ended.clone()).unwrap();
    let bound = Bound::new(request, &trusted)?;
    let max_output = bound.max_output;
    let expected = bound.bytes.clone();
    let writer = tokio::spawn(async move {
        native_request(&mut worker, "GET /v1/models HTTP/1.1").await;
        send_json(&mut worker, json!({"data":[{"id":OWNER_ALIAS}]})).await;
        native_request(&mut worker, "GET /props HTTP/1.1").await;
        let expected_alias = if matches!(case, Case::WrongProps) {
            "wrong-preflight"
        } else {
            OWNER_ALIAS
        };
        send_json(
            &mut worker,
            json!({"model_alias":expected_alias,"default_generation_settings":{"n_ctx":24}}),
        )
        .await;
        if matches!(case, Case::WrongProps) {
            assert_eq!(worker.read(&mut [0]).await.unwrap(), 0);
            return;
        }
        let counted = native_request(
            &mut worker,
            "POST /v1/chat/completions/input_tokens HTTP/1.1",
        )
        .await;
        assert_eq!(counted, expected);
        if matches!(case, Case::Responses { .. }) {
            let body: Value = serde_json::from_slice(&counted).unwrap();
            assert_eq!(body["max_tokens"], 16);
            assert_eq!(body["temperature"], 1.0);
            assert_eq!(body["top_p"], 1.0);
            assert_eq!(body["messages"].as_array().unwrap().len(), 1);
            assert_eq!(body["messages"][0]["role"], "user");
            assert_eq!(body["messages"][0]["content"], "What is 2+2?");
            assert_eq!(body["stream"], false);
            assert_eq!(body["n"], 1);
        }
        send_json(&mut worker, json!({
            "object":"response.input_tokens","input_tokens":if matches!(case, Case::Context) {16} else {7}
        })).await;
        if matches!(case, Case::Context) {
            assert_eq!(worker.read(&mut [0]).await.unwrap(), 0);
            return;
        }
        let admitted = native_request(&mut worker, "POST /v1/chat/completions HTTP/1.1").await;
        assert_eq!(admitted, counted);
        if matches!(case, Case::Canceled) {
            cancel.send_replace(true);
            return;
        }
        if matches!(case, Case::LateInvalidation) {
            invalidate.send_replace(true);
            return;
        }
        if matches!(case, Case::Malformed) {
            send(&mut worker, b"{", "application/json").await;
            return;
        }
        let mut reply = json!({
            "id":"chatcmpl-private-owner", "created":1700000000, "model":OWNER_ALIAS,
            "object":"chat.completion", "system_fingerprint":"private-build",
            "timings":{"example_private_metadata":true},
            "choices":[{"index":0,"message":{"role":"assistant","content":"4"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9,"prompt_tokens_details":{"cached_tokens":1}}
        });
        match case {
            Case::WrongModel => reply["model"] = json!("wrong-terminal"),
            Case::BadRole => reply["choices"][0]["message"]["role"] = json!("user"),
            Case::ToolOutput => {
                reply["choices"][0]["message"]["tool_calls"] = json!([{"id":"should-not-escape"}])
            }
            Case::WrongFinish => reply["choices"][0]["finish_reason"] = json!("tool_calls"),
            Case::BadUsage => reply["usage"]["prompt_tokens_details"]["cached_tokens"] = json!(8),
            Case::Length | Case::ShortLength => {
                reply["choices"][0]["finish_reason"] = json!("length");
                if matches!(case, Case::Length) {
                    reply["usage"]["completion_tokens"] = json!(max_output);
                    reply["usage"]["total_tokens"] = json!(7 + max_output);
                }
            }
            Case::Responses { capped, blank } => {
                // Equal native usage, different terminal reason: EOS may
                // occur on the same decode as the last requested token.
                reply["usage"]["completion_tokens"] = json!(max_output);
                reply["usage"]["total_tokens"] = json!(7 + max_output);
                if capped {
                    reply["choices"][0]["finish_reason"] = json!("length");
                }
                if blank {
                    reply["choices"][0]["message"]["content"] = json!("");
                }
            }
            Case::DuplicateModel => {
                let valid = reply.to_string();
                let duplicate = format!("{{\"model\":\"wrong-first\",{}", &valid[1..]);
                send(&mut worker, duplicate.as_bytes(), "application/json").await;
                return;
            }
            Case::SseMedia => {
                send(
                    &mut worker,
                    reply.to_string().as_bytes(),
                    "text/event-stream",
                )
                .await;
                return;
            }
            _ => {}
        }
        send_json(&mut worker, reply).await;
        if matches!(case, Case::Responses { .. }) {
            // Exactly one generation; closure, not an alternate native route.
            assert_eq!(worker.read(&mut [0]).await.unwrap(), 0);
        }
    });
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut peer =
        OwnedTransport::verified_in_memory(client, OWNER_ALIAS, ended, &mut canceled, deadline)
            .await
            .unwrap();
    let result = exchange(&mut peer, OWNER_ALIAS, bound, &mut canceled, deadline).await;
    drop(peer);
    writer.await.unwrap();
    result
}

pub(crate) async fn openai_chat_owner_roundtrip_fixture(
    raw: &[u8],
) -> Result<ChatCompletionsReply, ChatCompletionsError> {
    simulated_owner(Case::Normal, raw).await
}

#[tokio::test]
async fn native_count_and_completion_share_the_exact_request_and_only_project_reviewed_json() {
    let reply = crate::inference_chat::openai_chat_owner_roundtrip_fixture(GOOD)
        .await
        .unwrap();
    let actual = serde_json::to_value(reply).unwrap();
    assert_eq!(actual["object"], "chat.completion");
    assert_eq!(actual["model"], OPENAI_CHAT_MODEL);
    assert_eq!(actual["created"], 1700000000);
    assert!(actual["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(
        actual["choices"],
        json!([{"index":0,"message":{"role":"assistant","content":"4"},"finish_reason":"stop","logprobs":null}])
    );
    assert_eq!(
        actual["usage"],
        json!({
            "prompt_tokens":7,"completion_tokens":2,"total_tokens":9,"prompt_tokens_details":{"cached_tokens":1}
        })
    );
    let json = actual.to_string();
    assert!(!json.contains(OWNER_ALIAS) && !json.contains("private-") && !json.contains("timings"));
    let at_limit =
        serde_json::to_value(simulated_owner(Case::Length, GOOD).await.unwrap()).unwrap();
    assert_eq!(at_limit["choices"][0]["finish_reason"], "length");
    assert_eq!(at_limit["usage"]["completion_tokens"], 8);
}

#[tokio::test]
async fn stale_model_or_full_context_fails_before_generation_and_keeps_worker_available() {
    use ChatCompletionsError::Runtime;
    assert!(matches!(
        simulated_owner(Case::Context, GOOD).await,
        Err(Runtime(HttpError::ContextTooLarge))
    ));
    assert!(matches!(
        simulated_owner(Case::WrongProps, GOOD).await,
        Err(Runtime(HttpError::WrongService))
    ));
}

#[tokio::test]
async fn every_unproven_postdispatch_result_retires_the_exact_session() {
    use ChatCompletionsError::CompletionUnconfirmed;
    for (case, fail) in [
        (Case::WrongModel, HttpError::WrongService),
        (Case::BadRole, HttpError::Protocol),
        (Case::ToolOutput, HttpError::Protocol),
        (Case::WrongFinish, HttpError::Protocol),
        (Case::BadUsage, HttpError::Protocol),
        (Case::ShortLength, HttpError::Protocol),
        (Case::Malformed, HttpError::Protocol),
        (Case::DuplicateModel, HttpError::Protocol),
        (Case::SseMedia, HttpError::Protocol),
        (Case::LateInvalidation, HttpError::Stopped),
        (Case::Canceled, HttpError::Canceled),
    ] {
        assert_eq!(
            simulated_owner(case, GOOD).await.err(),
            Some(CompletionUnconfirmed(fail))
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn admission_accepts_only_the_current_exact_native_ready_worker() {
    use crate::{inference_chat::Chats, inference_service::InferenceServices, Host};
    let a = InferenceServices::new(Host::Linux, "/unused-inert-home-a".into());
    let b = InferenceServices::new(Host::Linux, "/unused-inert-home-b".into());
    let (worker_a, epoch) = a.fixture_serve_ready();
    let (worker_b, _) = b.fixture_serve_ready();
    let own = a.ready_connection(&worker_a).unwrap();
    let unrelated = b.ready_connection(&worker_b).unwrap();
    let chats = Chats::default();
    let admission = chats.reserve_for_local_serve(&epoch).unwrap();
    assert!(admission.owns(&own));
    assert!(!admission.owns(&unrelated));
    a.stop(&worker_a).unwrap();
    assert!(!admission.owns(&own));
}
