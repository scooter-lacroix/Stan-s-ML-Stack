use super::*;
use crate::inference_tuning::Workload;
use serde_json::{json, Value};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, DuplexStream};

const ALIAS: &str = "fixture-model";
const MODELS: &str = r#"{"data":[{"id":"fixture-model"}]}"#;
const JSON: &str = "application/json";
const STREAM: &str = concat!(
    "data: {\"stop\":false,\"content\":\"one\",\"tokens\":[42]}\n\n",
    "data: {\"stop\":true,\"tokens_evaluated\":128,\"tokens_predicted\":64,",
    "\"truncated\":false,\"stop_type\":\"limit\"}\n\n",
);

async fn request(peer: &mut BufReader<DuplexStream>, route: &str) -> Vec<u8> {
    let mut line = String::new();
    assert_ne!(peer.read_line(&mut line).await.unwrap(), 0);
    assert_eq!(line.trim_end(), format!("{route} HTTP/1.1"));
    let (mut authorized, mut length) = (false, 0);
    loop {
        line.clear();
        assert_ne!(peer.read_line(&mut line).await.unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        let (name, value) = line.split_once(':').unwrap();
        if name.eq_ignore_ascii_case("authorization") {
            assert!(!authorized);
            assert_eq!(value.trim(), "Bearer fixture-local");
            authorized = true;
        } else if name.eq_ignore_ascii_case("content-length") {
            length = value.trim().parse::<usize>().unwrap();
        }
    }
    assert!(authorized && length <= 8192);
    let mut body = vec![0; length];
    peer.read_exact(&mut body).await.unwrap();
    body
}

async fn headers(peer: &mut BufReader<DuplexStream>, status: &str, content: &str, length: usize) {
    let response =
        format!("HTTP/1.1 {status}\r\ncontent-type: {content}\r\ncontent-length: {length}\r\n\r\n");
    peer.get_mut().write_all(response.as_bytes()).await.unwrap();
}

async fn respond(peer: &mut BufReader<DuplexStream>, status: &str, content: &str, body: &str) {
    headers(peer, status, content, body.len()).await;
    peer.get_mut().write_all(body.as_bytes()).await.unwrap();
}

async fn connect_peer(server: DuplexStream) -> BufReader<DuplexStream> {
    let mut peer = BufReader::new(server);
    assert!(request(&mut peer, "GET /v1/models").await.is_empty());
    respond(&mut peer, "200 OK", JSON, MODELS).await;
    peer
}

async fn require_closed(mut peer: BufReader<DuplexStream>) {
    let mut more = String::new();
    assert_eq!(
        peer.read_line(&mut more).await.unwrap(),
        0,
        "unexpected request after permitted routes: {more:?}"
    );
}

fn props(tokens: u32) -> Value {
    json!({"model_alias":ALIAS,"default_generation_settings":{"n_ctx":tokens}})
}

#[derive(Clone, Copy)]
enum Access {
    Refuse,
    Measure { tokenize: bool },
}

async fn exchange(
    status: &'static str,
    payload: Value,
    access: Access,
    cached: &mut CachedPrompt,
    capacity: &mut RequestCapacity,
) -> Result<Sample, Unavailable> {
    let (client, server) = tokio::io::duplex(8192);
    let peer = tokio::spawn(async move {
        let mut peer = connect_peer(server).await;
        assert!(request(&mut peer, "GET /props").await.is_empty());
        respond(&mut peer, status, JSON, &payload.to_string()).await;
        if let Access::Measure { tokenize } = access {
            if tokenize {
                let tokens: Value =
                    serde_json::from_slice(&request(&mut peer, "POST /tokenize").await).unwrap();
                assert_eq!(tokens["add_special"], false);
                assert_eq!(tokens["parse_special"], false);
                respond(&mut peer, "200 OK", JSON, r#"{"tokens":[4,5]}"#).await;
            }
            let completion: Value =
                serde_json::from_slice(&request(&mut peer, "POST /completion").await).unwrap();
            assert_eq!(completion["prompt"], json!([4, 5].repeat(64)));
            assert_eq!(completion["stream"], true);
            assert_eq!(completion["return_tokens"], true);
            assert_eq!(completion["cache_prompt"], false);
            assert_eq!(completion["ignore_eos"], true);
            assert_eq!(completion["n_predict"], 64);
            // The measurement rejects a zero elapsed time; make monotonic
            // time advance independently of scheduling on a fast test host.
            tokio::time::sleep(Duration::from_millis(1)).await;
            respond(&mut peer, "200 OK", "text/event-stream", STREAM).await;
        }
        require_closed(peer).await;
    });
    let (_worker_live, ended) = watch::channel(false);
    let (_cancel, mut cancel) = watch::channel(false);
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut owned = OwnedTransport::verified_in_memory(client, ALIAS, ended, &mut cancel, deadline)
        .await
        .unwrap();
    let result =
        measure_on_connection(&mut owned, ALIAS, cached, capacity, &mut cancel, deadline).await;
    drop(owned);
    tokio::time::timeout_at(deadline, peer)
        .await
        .unwrap()
        .unwrap();
    result
}

#[tokio::test]
async fn same_connection_proves_capacity_each_request_even_with_cached_prompt() {
    let workload = Workload::default();
    let mut cached = None;
    let mut first = RequestCapacity::new(workload, 4096, None);
    let reading = exchange(
        "200 OK",
        props(2048),
        Access::Measure { tokenize: true },
        &mut cached,
        &mut first,
    )
    .await
    .unwrap()
    .checked(workload)
    .unwrap();
    assert_eq!((reading.prompt_tokens, reading.generated_tokens), (128, 64));
    assert_eq!(first.verified_effective(), Ok(2048));

    for (live, result) in [
        (2048, Ok(2048)),
        (2049, Err(Unavailable::EffectiveContextChanged)),
    ] {
        let mut next = RequestCapacity::new(workload, 4096, Some(2048));
        let updated = exchange(
            "200 OK",
            props(live),
            if result.is_ok() {
                Access::Measure { tokenize: false }
            } else {
                Access::Refuse
            },
            &mut cached,
            &mut next,
        )
        .await;
        match result {
            Ok(effective) => {
                let reading = updated.unwrap().checked(workload).unwrap();
                assert_eq!((reading.prompt_tokens, reading.generated_tokens), (128, 64));
                assert_eq!(next.verified_effective(), Ok(effective));
            }
            Err(cause) => assert_eq!(updated.err(), Some(cause)),
        }
    }
    assert_eq!(cached.unwrap().2, [4, 5].repeat(64));
}

#[tokio::test]
async fn refuses_unproved_or_too_small_slot_before_any_prompt_work() {
    let mut wrong_alias = props(193);
    wrong_alias["model_alias"] = json!("another-model");
    for (status, payload, outcome) in [
        ("200 OK", props(192), Unavailable::EffectiveContextTooSmall),
        ("200 OK", wrong_alias, Unavailable::IdentityChanged),
        (
            "200 OK",
            json!({"model_alias":ALIAS}),
            Unavailable::EffectiveContextUnverified,
        ),
        (
            "200 OK",
            json!({"model_alias":ALIAS,"default_generation_settings":{"n_ctx":"193"}}),
            Unavailable::EffectiveContextUnverified,
        ),
        (
            "200 OK",
            json!({"model_alias":ALIAS,"default_generation_settings":{"n_ctx":1}}),
            Unavailable::EffectiveContextUnverified,
        ),
        (
            "200 OK",
            json!({"model_alias":ALIAS,"default_generation_settings":{"n_ctx":u64::from(u32::MAX)+1}}),
            Unavailable::EffectiveContextUnverified,
        ),
        (
            "401 Unauthorized",
            props(193),
            Unavailable::EffectiveContextUnverified,
        ),
    ] {
        let mut cached = None;
        let mut capacity = RequestCapacity::new(Workload::default(), 193, None);
        let result = exchange(status, payload, Access::Refuse, &mut cached, &mut capacity).await;
        assert_eq!(result.err(), Some(outcome));
        assert!(cached.is_none());
    }
    let workload = Workload::default();
    let mut capacity = RequestCapacity::new(workload, 193, None);
    let sample = exchange(
        "200 OK",
        props(193),
        Access::Measure { tokenize: true },
        &mut None,
        &mut capacity,
    )
    .await
    .unwrap()
    .checked(workload)
    .unwrap();
    assert_eq!((sample.prompt_tokens, sample.generated_tokens), (128, 64));
    assert_eq!(capacity.verified_effective(), Ok(193));
}

#[tokio::test]
async fn cancel_held_props_does_not_dispatch_prompt_even_when_reply_can_resume() {
    use tokio::sync::oneshot;

    let (client, server) = tokio::io::duplex(8192);
    let (pending, held) = oneshot::channel();
    let (release_reply, can_reply) = oneshot::channel();
    let (attempted, late) = oneshot::channel();
    let peer = tokio::spawn(async move {
        let mut peer = connect_peer(server).await;
        assert!(request(&mut peer, "GET /props").await.is_empty());
        let body = props(193).to_string();
        headers(&mut peer, "200 OK", JSON, body.len()).await;
        peer.get_mut()
            .write_all(&body.as_bytes()[..1])
            .await
            .unwrap();
        pending.send(()).unwrap();
        can_reply.await.unwrap();
        let write = peer.get_mut().write_all(&body.as_bytes()[1..]).await;
        // An aborted body may already have closed the transport. In either
        // case the old connection must receive no further request.
        assert!(write.is_ok() || write.unwrap_err().kind() == std::io::ErrorKind::BrokenPipe);
        attempted.send(()).unwrap();
        require_closed(peer).await;
    });
    let (_worker_live, ended) = watch::channel(false);
    let (stop, mut cancel) = watch::channel(false);
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut owned = OwnedTransport::verified_in_memory(client, ALIAS, ended, &mut cancel, deadline)
        .await
        .unwrap();
    let mut cache = None;
    let mut capacity = RequestCapacity::new(Workload::default(), 193, None);
    let (result, ()) = tokio::join!(
        measure_on_connection(
            &mut owned,
            ALIAS,
            &mut cache,
            &mut capacity,
            &mut cancel,
            deadline
        ),
        async {
            held.await.unwrap();
            stop.send_replace(true);
        }
    );
    assert_eq!(result.err(), Some(Unavailable::Cancelled));
    assert!(cache.is_none());
    release_reply.send(()).unwrap();
    tokio::time::timeout_at(deadline, late)
        .await
        .unwrap()
        .unwrap();
    drop(owned);
    tokio::time::timeout_at(deadline, peer)
        .await
        .unwrap()
        .unwrap();
}
