//! Genuine local HTTP and translated Chat transaction on memory IO. Only the
//! pinned model peer and kernel connection are substituted here; no listening port.
use super::openai_compatibility::{request_bytes, roundtrip, Frame, TEST_KEY};
use super::*;
use crate::inference_chat::{responses_owner_roundtrip_fixture, ResponsesError};
use serde_json::{json, Value};
use std::io::{IsTerminal, Read};

const BODY: &str =
    r#"{"model":"rusty-stack","input":"What is 2+2?","max_output_tokens":16,"store":false}"#;

async fn canonical(
    endpoint: Endpoint,
    body: Vec<u8>,
    capped: bool,
) -> Result<wire::Answer, wire::Error> {
    assert_eq!(endpoint, Endpoint::Responses);
    let expected: Value = serde_json::from_str(BODY).unwrap();
    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), expected);
    responses_owner_roundtrip_fixture(&body, capped)
        .await
        .map(wire::Answer::Responses)
        .map_err(wire::Error::Responses)
}

fn check_public_response(frame: &Frame, capped: bool) -> Value {
    assert_eq!(frame.status, 200);
    let reply = frame.json();
    assert_eq!(reply["object"], "response");
    assert_eq!(reply["model"], "rusty-stack");
    assert_eq!(reply["store"], false);
    assert!(reply["id"].as_str().unwrap().starts_with("resp_"));
    assert!(!reply.to_string().contains("private-model"));
    assert_eq!(reply["max_output_tokens"], 16);
    assert_eq!(reply["parallel_tool_calls"], false);
    assert_eq!(reply["tool_choice"], "none");
    assert_eq!(reply["tools"], json!([]));
    assert!(reply["previous_response_id"].is_null());
    assert!(reply["usage"].is_null());
    let state = if capped { "incomplete" } else { "completed" };
    assert_eq!(reply["status"], state);
    let item = &reply["output"][0];
    assert_eq!(item["role"], "assistant");
    assert_eq!(item["type"], "message");
    assert_eq!(item["status"], state);
    assert!(item["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(item["content"][0]["type"], "output_text");
    assert_eq!(item["content"][0]["text"], "4");
    assert_eq!(item["content"][0]["annotations"], json!([]));
    if capped {
        assert_eq!(reply["incomplete_details"]["reason"], "max_output_tokens");
    } else {
        assert!(reply["incomplete_details"].is_null());
    }
    reply
}

#[tokio::test]
async fn same_prompt_same_cap_and_same_counts_do_not_manufacture_a_finish_reason() {
    // The two private fixture owners give the same 7 input and 16 generated
    // tokens, and the same visible text. Only the exact Chat finish changes.
    let key = wire::Secret::new().unwrap();
    let packet = request_bytes(
        "/v1/responses",
        &format!("Authorization: Bearer {}", key.reveal()),
        BODY,
    );
    let mut prior_id = None;
    for (capped, scope) in [
        (false, LocalServeProtocols::Responses),
        (
            true,
            LocalServeProtocols::MessagesChatCompletionsAndResponses,
        ),
    ] {
        let (end, frame) = roundtrip(
            &packet,
            scope,
            |v| key.matches(v),
            async |api, body| canonical(api, body, capped).await,
        )
        .await;
        assert_eq!(end, wire::Disposition::Continue);
        let reply = check_public_response(&frame, capped);
        let id = reply["id"].as_str().unwrap().to_owned();
        assert_ne!(prior_id.as_ref(), Some(&id));
        prior_id = Some(id);
    }
}

#[tokio::test]
async fn no_prior_consent_foreign_header_or_stored_lookup_reaches_the_model() {
    let bearer = format!("Authorization: Bearer {TEST_KEY}");
    for (scope, path, headers, status) in [
        (
            LocalServeProtocols::Messages,
            "/v1/responses",
            bearer.clone(),
            404,
        ),
        (
            LocalServeProtocols::ChatCompletions,
            "/v1/responses",
            bearer.clone(),
            404,
        ),
        (
            LocalServeProtocols::MessagesAndChatCompletions,
            "/v1/responses",
            bearer.clone(),
            404,
        ),
        (
            LocalServeProtocols::Responses,
            "/v1/chat/completions",
            bearer.clone(),
            404,
        ),
        (
            LocalServeProtocols::Responses,
            "/v1/responses/resp_unknown",
            bearer.clone(),
            404,
        ),
        (
            LocalServeProtocols::Responses,
            "/v1/responses",
            format!("x-api-key: {TEST_KEY}"),
            401,
        ),
        (
            LocalServeProtocols::Responses,
            "/v1/responses",
            format!("{bearer}\r\nx-api-key: {TEST_KEY}"),
            401,
        ),
        (
            LocalServeProtocols::Responses,
            "/v1/responses",
            format!("{bearer}\r\nOpenAI-Beta: example"),
            400,
        ),
        (
            LocalServeProtocols::Responses,
            "/v1/responses",
            "Authorization: Bearer retired".into(),
            401,
        ),
    ] {
        let packet = request_bytes(path, &headers, BODY);
        let (end, frame) = roundtrip(
            &packet,
            scope,
            |v| v == TEST_KEY.as_bytes(),
            async |_, _| panic!("only explicitly reviewed stateless workload may be dispatched"),
        )
        .await;
        assert_eq!(end, wire::Disposition::Continue);
        assert_eq!(frame.status, status);
        if path == "/v1/responses" {
            let error = frame.json();
            assert!(error["error"]["code"].is_string());
            assert!(error.get("type").is_none());
        }
    }
}

#[tokio::test]
async fn unknown_post_dispatch_responses_result_retires_the_exact_worker() {
    let packet = request_bytes(
        "/v1/responses",
        &format!("Authorization: Bearer {TEST_KEY}"),
        BODY,
    );
    let (end, frame) = roundtrip(
        &packet,
        LocalServeProtocols::Responses,
        |v| v == TEST_KEY.as_bytes(),
        async |_, _| {
            Err(wire::Error::Responses(
                ResponsesError::CompletionUnconfirmed(HttpError::Incomplete),
            ))
        },
    )
    .await;
    assert_eq!(end, wire::Disposition::Retire);
    assert_eq!(frame.status, 503);
    assert_eq!(frame.json()["error"]["code"], "service_unavailable");
}

// Same bounded HTTPX bytes in both tests: the out-of-band test name selects
// the simulated worker's *actual* finish, never a public request flag or text.
async fn pipe_from_synthetic_httpx(capped: bool) {
    assert!(!std::io::stdin().is_terminal());
    let mut input = Vec::new();
    std::io::stdin().take(4097).read_to_end(&mut input).unwrap();
    assert!(!input.is_empty() && input.len() <= 4096);
    let (end, frame) = roundtrip(
        &input,
        LocalServeProtocols::Responses,
        |v| v == TEST_KEY.as_bytes(),
        async |api, body| canonical(api, body, capped).await,
    )
    .await;
    assert_eq!(end, wire::Disposition::Continue);
    check_public_response(&frame, capped);
    println!(
        "HTTPX_RESPONSES_RESPONSE={}",
        json!({"status":frame.status,"headers":frame.headers,"body":frame.body})
    );
}

#[tokio::test]
#[ignore = "requires bounded synthetic HTTPX input from a private pipe, not a live endpoint"]
async fn httpx_responses_stop_bridge() {
    pipe_from_synthetic_httpx(false).await;
}

#[tokio::test]
#[ignore = "requires bounded synthetic HTTPX input from a private pipe, not a live endpoint"]
async fn httpx_responses_length_bridge() {
    pipe_from_synthetic_httpx(true).await;
}
