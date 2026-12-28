use super::*;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt, DuplexStream};

const GOOD: &[u8] = br#"{"model":"rusty-stack","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"What is 2+2?"}]}]}"#;

#[test]
fn unsupported_wire_fields_never_reach_admission() {
    assert!(parse(MESSAGES_VERSION, GOOD).is_ok());
    assert!(matches!(
        parse("2026-10-21", GOOD),
        Err(MessagesError::UnsupportedVersion)
    ));
    let base = serde_json::from_slice::<Value>(GOOD).unwrap();
    for (key, value) in [
        ("stream", json!(true)),
        ("tools", json!([])),
        ("thinking", json!({})),
        ("stop_sequences", json!(["STOP"])),
        ("extra_params", json!({"id_slot":1})),
        ("system", json!([{"type":"text","text":"not supported"}])),
    ] {
        let mut request = base.clone();
        request[key] = value;
        assert!(matches!(
            parse(MESSAGES_VERSION, &serde_json::to_vec(&request).unwrap()),
            Err(MessagesError::UnsupportedRequest)
        ));
    }
    let mut request = base.clone();
    request["messages"][0]["content"] =
        json!([{"type":"image","source":{"type":"url","url":"https://example.invalid/test"}}]);
    assert!(matches!(
        parse(MESSAGES_VERSION, &serde_json::to_vec(&request).unwrap()),
        Err(MessagesError::UnsupportedRequest)
    ));
    request = base;
    request["model"] = "not-selected".into();
    assert!(matches!(
        parse(MESSAGES_VERSION, &serde_json::to_vec(&request).unwrap()),
        Err(MessagesError::WrongModel)
    ));
}

#[test]
fn messages_reuses_playground_slot_and_unknown_completion_stays_held() {
    let chat = Chats::default();
    let lease = chat.local_messages_lease().unwrap();
    assert!(matches!(
        chat.local_messages_lease(),
        Err(MessagesError::Busy)
    ));
    // An earlier Playground cancel ID must not affect this native slot.
    assert_eq!(
        chat.cancel("chat-stale"),
        super::super::CancelOutcome::NotActive
    );
    drop(lease);
    let mut second = chat.local_messages_lease().unwrap();
    second.retained = true;
    drop(second);
    assert!(matches!(
        chat.local_messages_lease(),
        Err(MessagesError::Busy)
    ));
}

#[derive(Clone, Copy)]
enum Case {
    Normal,
    TooLarge,
    CancelAfterDispatch,
    EndedBeforeDispatch,
    WrongModel,
    ToolOutput,
    CorruptJson,
    MissingEnvelope,
    WrongRole,
    WrongStopReason,
    WrongModelMalformed,
    NoPrivateId,
    InvalidUsage,
}

async fn read_request(peer: &mut DuplexStream, route: &str) -> Bytes {
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        head.push(peer.read_u8().await.unwrap());
        assert!(head.len() <= 8192);
    }
    let header = str::from_utf8(&head).unwrap();
    assert_eq!(header.lines().next().unwrap(), route);
    assert!(header
        .lines()
        .any(|line| line.eq_ignore_ascii_case("authorization: Bearer fixture-local")));
    assert!(header
        .lines()
        .any(|line| line.eq_ignore_ascii_case("host: fixture.invalid")));
    let len = header
        .lines()
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    let mut body = vec![0; len];
    peer.read_exact(&mut body).await.unwrap();
    body.into()
}

async fn send(peer: &mut DuplexStream, value: Value) {
    let wire = serde_json::to_vec(&value).unwrap();
    send_bytes(peer, &wire).await;
}

async fn send_bytes(peer: &mut DuplexStream, wire: &[u8]) {
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        wire.len()
    );
    peer.write_all(head.as_bytes()).await.unwrap();
    peer.write_all(wire).await.unwrap();
}

async fn fixture(case: Case) -> (Result<MessagesReply, MessagesError>, bool) {
    fixture_for(case, GOOD).await
}

async fn fixture_for(case: Case, raw: &[u8]) -> (Result<MessagesReply, MessagesError>, bool) {
    const ALIAS: &str = "rusty-private-fixture";
    let (client, mut server) = tokio::io::duplex(16 * 1024);
    let (ended_writer, ended) = watch::channel(false);
    let (cancel_writer, mut canceled) = watch::channel(false);
    let keep_ended = ended_writer.clone();
    let keep_cancel = cancel_writer.clone();
    let writer = tokio::spawn(async move {
        read_request(&mut server, "GET /v1/models HTTP/1.1").await;
        send(&mut server, json!({"data":[{"id":ALIAS}]})).await;
        read_request(&mut server, "GET /props HTTP/1.1").await;
        send(
            &mut server,
            json!({"model_alias":ALIAS,"default_generation_settings":{"n_ctx":64}}),
        )
        .await;
        let measured = read_request(&mut server, "POST /v1/messages/count_tokens HTTP/1.1").await;
        assert_eq!(
            serde_json::from_slice::<Value>(&measured).unwrap()["model"],
            ALIAS
        );
        send(
            &mut server,
            json!({"input_tokens":if matches!(case, Case::TooLarge) {48} else {17}}),
        )
        .await;
        match case {
            Case::EndedBeforeDispatch => {
                ended_writer.send_replace(true);
                let mut byte = [0];
                assert_eq!(server.read(&mut byte).await.unwrap(), 0);
                return;
            }
            Case::TooLarge => {
                let mut byte = [0];
                assert_eq!(server.read(&mut byte).await.unwrap(), 0);
                return;
            }
            _ => {}
        }
        let admitted = read_request(&mut server, "POST /v1/messages HTTP/1.1").await;
        assert_eq!(measured, admitted);
        if matches!(case, Case::CancelAfterDispatch) {
            cancel_writer.send_replace(true);
            return;
        }
        let model = if matches!(case, Case::WrongModel) {
            "unexpected"
        } else {
            ALIAS
        };
        let content = if matches!(case, Case::ToolOutput) {
            json!([{"type":"tool_use","id":"not-sent","input":{}}])
        } else {
            json!([{"type":"text","text":"4"}])
        };
        let mut reply = json!({
            "id":"private-owner-id","type":"message","role":"assistant","model":model,
            "content":content,"stop_reason":"end_turn","stop_sequence":"private",
            "usage":{"input_tokens":16,"cache_read_input_tokens":1,"output_tokens":2}
        });
        match case {
            Case::CorruptJson => {
                send_bytes(&mut server, b"{").await;
                return;
            }
            Case::MissingEnvelope => reply = json!({ "status": "still running" }),
            Case::WrongRole => reply["role"] = json!("user"),
            Case::WrongStopReason => reply["stop_reason"] = json!("still_running"),
            Case::WrongModelMalformed => {
                reply["model"] = json!("unexpected");
                reply["content"] = json!({"not": "a message array"});
            }
            Case::NoPrivateId => reply["id"] = json!(""),
            Case::InvalidUsage => reply["usage"]["input_tokens"] = json!(8),
            _ => {}
        }
        send(&mut server, reply).await;
    });
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut transport =
        OwnedTransport::verified_in_memory(client, ALIAS, ended, &mut canceled, deadline)
            .await
            .unwrap();
    let req = parse(MESSAGES_VERSION, raw).unwrap();
    let grant = OwnedHttpGrant::new(
        1,
        ALIAS.into(),
        "fixture-local".into(),
        keep_ended.subscribe(),
    )
    .unwrap();
    let job = Bound::new(req, &grant).unwrap();
    let mut retained = false;
    let result = exchange(
        &mut transport,
        ALIAS,
        job,
        &mut canceled,
        deadline,
        &mut retained,
    )
    .await;
    drop(transport);
    writer.await.unwrap();
    drop((keep_ended, keep_cancel));
    (result, retained)
}

#[tokio::test]
async fn authenticated_serve_wire_reaches_exact_messages_count_and_terminal_projection() {
    let reply = crate::local_serve::authorized_roundtrip_fixture(GOOD, |raw| async move {
        assert_eq!(raw, GOOD);
        let (result, retained) = fixture_for(Case::Normal, &raw).await;
        assert!(!retained);
        result
    })
    .await;
    assert_eq!(reply["model"], MESSAGES_MODEL);
    assert_eq!(reply["role"], "assistant");
    assert_eq!(reply["content"][0]["text"], "4");
    assert_eq!(
        reply["usage"],
        json!({
            "input_tokens":16, "cache_read_input_tokens":1, "output_tokens":2
        })
    );
    assert_eq!(reply["stop_reason"], "end_turn");
    assert!(reply["stop_sequence"].is_null());
    assert!(reply["id"].as_str().unwrap().starts_with("msg_"));
}

#[tokio::test]
async fn same_peered_wire_counts_and_completes_native_messages() {
    let (result, retained) = fixture(Case::Normal).await;
    assert!(!retained);
    let reply = serde_json::to_value(result.unwrap()).unwrap();
    assert_eq!(reply["model"], MESSAGES_MODEL);
    assert_eq!(reply["content"][0]["text"], "4");
    assert_eq!(reply["usage"]["cache_read_input_tokens"], 1);
    assert_eq!(reply["stop_reason"], "end_turn");
    assert!(reply["stop_sequence"].is_null());
    assert_ne!(reply["id"], "private-owner-id");
}

#[tokio::test]
async fn oversized_or_lost_owned_worker_stops_before_dispatch() {
    let (result, retained) = fixture(Case::TooLarge).await;
    assert!(matches!(
        result,
        Err(MessagesError::Runtime(HttpError::ContextTooLarge))
    ));
    assert!(!retained);
    let (result, retained) = fixture(Case::EndedBeforeDispatch).await;
    assert!(matches!(
        result,
        Err(MessagesError::Runtime(HttpError::Stopped))
    ));
    assert!(!retained);
}

#[tokio::test]
async fn cancel_after_admission_and_wrong_model_never_clear_the_guard() {
    for (case, expected) in [
        (Case::CancelAfterDispatch, HttpError::Canceled),
        (Case::WrongModel, HttpError::WrongService),
    ] {
        let (result, retained) = fixture(case).await;
        assert!(matches!(result, Err(MessagesError::CompletionUnconfirmed(e)) if e == expected));
        assert!(retained);
    }
}

#[tokio::test]
async fn full_http_response_without_native_terminal_proof_never_releases_the_gate() {
    for case in [
        Case::ToolOutput,
        Case::CorruptJson,
        Case::MissingEnvelope,
        Case::WrongRole,
        Case::WrongStopReason,
        Case::WrongModelMalformed,
        Case::NoPrivateId,
        Case::InvalidUsage,
    ] {
        let (result, retained) = fixture(case).await;
        assert!(matches!(
            result,
            Err(MessagesError::CompletionUnconfirmed(HttpError::Protocol))
        ));
        assert!(retained);
    }
}
