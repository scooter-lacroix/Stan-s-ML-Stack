//! No sockets or real auth: exercise the reviewed TLS-free loopback request
//! parser over memory, with a native same-worker inference transport fixture.
use super::*;
use crate::inference_chat::{openai_chat_owner_roundtrip_fixture, ChatCompletionsError};
use serde_json::{json, Value};
use std::io::{IsTerminal, Read};

const BODY_CHAT: &str = r#"{"model":"rusty-stack","max_completion_tokens":8,"messages":[{"role":"user","content":"What is 2+2?"}],"temperature":0.5}"#;
pub(super) const TEST_KEY: &str = "fixture-local-openai-client-key-not-an-issued-credential";

pub(super) fn request_bytes(path: &str, credentials: &str, body: &str) -> Vec<u8> {
    format!("POST {path} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n{credentials}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()).into_bytes()
}

pub(super) struct Frame {
    pub(super) status: u16,
    pub(super) headers: std::collections::BTreeMap<String, String>,
    pub(super) body: String,
}
impl Frame {
    pub(super) fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap()
    }
}

pub(super) async fn roundtrip(
    request: &[u8],
    protocols: LocalServeProtocols,
    authorize: impl Fn(&[u8]) -> bool,
    complete: impl AsyncFnOnce(Endpoint, Vec<u8>) -> Result<wire::Answer, wire::Error>,
) -> (wire::Disposition, Frame) {
    let (peer, mut client) = tokio::io::duplex(16_384);
    let server = wire::serve_one(peer, DEFAULT_PORT, protocols, authorize, |api, raw| {
        complete(api, raw)
    });
    let client_run = async {
        client.write_all(request).await.unwrap();
        client.shutdown().await.unwrap();
        let mut response = Vec::new();
        client.read_to_end(&mut response).await.unwrap();
        let line = std::str::from_utf8(&response).unwrap();
        let (headers, body) = line.split_once("\r\n\r\n").unwrap();
        assert!(!line.contains(TEST_KEY));
        let mut exact_headers = std::collections::BTreeMap::<String, String>::new();
        for line in headers.lines().skip(1) {
            let (name, value) = line.split_once(": ").unwrap();
            let name = name.to_ascii_lowercase();
            assert!(matches!(
                name.as_str(),
                "content-type" | "content-length" | "connection" | "cache-control" | "allow"
            ));
            assert!(exact_headers.insert(name, value.into()).is_none());
        }
        assert_eq!(exact_headers["content-type"], "application/json");
        assert_eq!(exact_headers["cache-control"], "no-store");
        assert_eq!(exact_headers["connection"], "close");
        assert_eq!(
            exact_headers["content-length"].parse::<usize>().unwrap(),
            body.len()
        );
        let status = headers
            .split_ascii_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u16>()
            .unwrap();
        Frame {
            status,
            headers: exact_headers,
            body: body.to_owned(),
        }
    };
    tokio::join!(server, client_run)
}

async fn canonical_chat(api: Endpoint, body: Vec<u8>) -> Result<wire::Answer, wire::Error> {
    assert_eq!(api, Endpoint::ChatCompletions);
    // Only the canonical public, nonsensitive question enters this fixture.
    let expected: Value = serde_json::from_str(BODY_CHAT).unwrap();
    assert!(serde_json::from_slice::<Value>(&body).is_ok_and(|value| value == expected));
    openai_chat_owner_roundtrip_fixture(&body)
        .await
        .map(wire::Answer::Chat)
        .map_err(wire::Error::Chat)
}

#[tokio::test]
async fn reviewed_chat_with_public_bearer_reaches_native_count_and_terminal() {
    let key = wire::Secret::new().unwrap();
    let received = request_bytes(
        "/v1/chat/completions",
        &format!("Authorization: Bearer {}", key.reveal()),
        BODY_CHAT,
    );
    let (end, frame) = roundtrip(
        &received,
        LocalServeProtocols::MessagesAndChatCompletions,
        |candidate| key.matches(candidate),
        canonical_chat,
    )
    .await;
    assert_eq!(end, wire::Disposition::Continue);
    assert_eq!(frame.status, 200);
    let reply = frame.json();
    assert_eq!(reply["object"], "chat.completion");
    assert_eq!(reply["model"], "rusty-stack");
    assert_eq!(reply["choices"][0]["message"]["role"], "assistant");
    assert_eq!(reply["choices"][0]["message"]["content"], "4");
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    assert_eq!(reply["usage"]["total_tokens"], 9);
    assert!(!reply.to_string().contains(&key.reveal()));
}

#[tokio::test]
async fn foreign_protocol_credential_or_unreviewed_route_never_reaches_worker() {
    let bearer = format!("Authorization: Bearer {TEST_KEY}");
    let messages = format!("x-api-key: {TEST_KEY}\r\nanthropic-version: 2023-06-01");
    for (scope, path, headers, status) in [
        (
            LocalServeProtocols::ChatCompletions,
            "/v1/chat/completions",
            messages.clone(),
            401,
        ),
        (
            LocalServeProtocols::ChatCompletions,
            "/v1/chat/completions",
            format!("{bearer}\r\nx-api-key: {TEST_KEY}"),
            401,
        ),
        (
            LocalServeProtocols::ChatCompletions,
            "/v1/chat/completions",
            "Authorization: Bearer retired-fixture".into(),
            401,
        ),
        (
            LocalServeProtocols::Messages,
            "/v1/chat/completions",
            bearer.clone(),
            404,
        ),
        (
            LocalServeProtocols::ChatCompletions,
            "/v1/messages",
            messages,
            404,
        ),
        (
            LocalServeProtocols::MessagesAndChatCompletions,
            "/v1/responses",
            bearer,
            404,
        ),
    ] {
        let request = request_bytes(path, &headers, BODY_CHAT);
        let (end, frame) = roundtrip(
            &request,
            scope,
            |v| v == TEST_KEY.as_bytes(),
            async |_, _| panic!("unapproved protocol must never reach the model"),
        )
        .await;
        assert_eq!(end, wire::Disposition::Continue);
        assert_eq!(frame.status, status);
        let err = frame.json();
        if path == "/v1/chat/completions" {
            assert!(err["error"]["code"].is_string());
            assert!(err.get("type").is_none());
        }
    }
}

#[tokio::test]
async fn openai_worker_uncertainty_retires_instead_of_freeing_same_session() {
    let request = request_bytes(
        "/v1/chat/completions",
        &format!("Authorization: Bearer {TEST_KEY}"),
        BODY_CHAT,
    );
    let (end, frame) = roundtrip(
        &request,
        LocalServeProtocols::ChatCompletions,
        |v| v == TEST_KEY.as_bytes(),
        async |_, _| {
            Err(wire::Error::Chat(
                ChatCompletionsError::CompletionUnconfirmed(HttpError::Incomplete),
            ))
        },
    )
    .await;
    assert_eq!(frame.status, 503);
    assert_eq!(frame.json()["error"]["code"], "service_unavailable");
    assert_eq!(end, wire::Disposition::Retire);
}

// This entry receives only a canned nonsensitive HTTPX request in a private
// pipe and returns the actual typed response from the memory worker. It is
// never called in the app and cannot open a port or select an external URL.
#[tokio::test]
#[ignore = "requires an explicit bounded synthetic client stdin fixture; not an installed transport"]
async fn httpx_chat_protocol_bridge() {
    assert!(
        !std::io::stdin().is_terminal(),
        "provide the synthetic HTTPX fixture, not a terminal"
    );
    let mut input = Vec::new();
    std::io::stdin().take(4097).read_to_end(&mut input).unwrap();
    assert!(
        !input.is_empty() && input.len() <= 4096,
        "expected a short synthetic request"
    );
    let (end, frame) = roundtrip(
        &input,
        LocalServeProtocols::ChatCompletions,
        |v| v == TEST_KEY.as_bytes(),
        canonical_chat,
    )
    .await;
    assert_eq!(end, wire::Disposition::Continue);
    assert_eq!(frame.status, 200);
    println!(
        "HTTPX_CHAT_RESPONSE={}",
        json!({"status":frame.status,"headers":frame.headers,"body":frame.body})
    );
}
