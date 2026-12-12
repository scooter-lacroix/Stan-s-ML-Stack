use super::*;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::{inference_service::Phase, Host};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use tokio::io::DuplexStream;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const FIRST: &str = "00112233445566778899aabbccddeeff";
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SECOND: &str = "ab112233445566778899aabbccddeeff";

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct Idle(Arc<AtomicBool>);
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for Idle {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Listener for Idle {
    type Stream = DuplexStream;
    async fn next(&self) -> io::Result<Self::Stream> {
        std::future::pending().await
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn controller() -> (Arc<Chats>, Arc<InferenceServices>, LocalServe) {
    let chats = Arc::new(Chats::default());
    let services = Arc::new(InferenceServices::new(
        Host::Linux,
        "/unused-inert-home".into(),
    ));
    let serve = LocalServe::new(chats.clone(), services.clone());
    (chats, services, serve)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
async fn reached(serve: &LocalServe, phase: LocalServePhase) {
    timeout(Duration::from_secs(1), async {
        while serve.status().unwrap().phase != phase {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn idle_stop_closes_listener_before_reaping_and_keeps_playground_closed() {
    let (chats, services, serve) = controller();
    let (exact, invalidation) = services.fixture_serve_ready();
    let (_keep, alive) = watch::channel(false);
    let closed = Arc::new(AtomicBool::new(false));
    let review = serve.review(&exact, DEFAULT_PORT).unwrap();
    let close_witness = &closed;
    let started = serve
        .start_with(FIRST, review, alive, |address| async move {
            assert_eq!(
                address,
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, DEFAULT_PORT)
            );
            Ok(Idle(close_witness.clone()))
        })
        .await
        .unwrap();
    assert_eq!(started.phase, LocalServePhase::Serving);
    assert_eq!(
        serde_json::to_value(&started)
            .unwrap()
            .as_object()
            .unwrap()
            .len(),
        6
    );
    assert_eq!(serve.reveal_key(SECOND), Err(LocalServeError::StaleSession));
    let key = serve.reveal_key(FIRST).unwrap();
    assert!(key.starts_with("rs-local-"));
    assert!(!serde_json::to_string(&serve.status())
        .unwrap()
        .contains(&key));
    assert_eq!(
        serve.reveal_key(FIRST),
        Err(LocalServeError::KeyUnavailable)
    );
    assert!(!serve.status().unwrap().can_reveal_key);
    assert_eq!(started.protocols, LocalServeProtocols::Messages);
    assert!(serve.core.is_authorized(FIRST, key.as_bytes()));
    assert!(matches!(
        chats.reserve_for_local_serve(&invalidation),
        Err(MessagesError::Busy)
    ));
    assert_eq!(serve.stop(FIRST).unwrap().phase, LocalServePhase::Stopping);
    assert!(!serve.core.is_authorized(FIRST, key.as_bytes()));
    reached(&serve, LocalServePhase::Settling).await;
    assert!(closed.load(Ordering::SeqCst));
    assert_eq!(services.status().unwrap().phase, Phase::Stopping);
    assert!(matches!(
        chats.reserve_for_local_serve(&invalidation),
        Err(MessagesError::Busy)
    ));
    services.fixture_serve_cleanup(&exact, true);
    reached(&serve, LocalServePhase::CleanupUnconfirmed).await;
    assert!(matches!(
        chats.reserve_for_local_serve(&invalidation),
        Err(MessagesError::Busy)
    ));
    services.fixture_serve_cleanup(&exact, false);
    let (next, next_invalidation) = services.fixture_serve_ready();
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                assert!(tokio::runtime::Handle::try_current().is_err());
                assert_eq!(serve.stop(FIRST).unwrap().phase, LocalServePhase::Settling);
            })
            .join()
            .unwrap();
    });
    reached(&serve, LocalServePhase::Stopped).await;
    assert_eq!(services.status().unwrap().id, next);
    assert!(!*next_invalidation.borrow());
    assert!(chats.reserve_for_local_serve(&next_invalidation).is_ok());
    let (_keep2, alive2) = watch::channel(false);
    let review = serve.review(&next, 12345).unwrap();
    serve
        .start_with(SECOND, review, alive2, |_address| async {
            Ok(Idle(Arc::new(AtomicBool::new(false))))
        })
        .await
        .unwrap();
    assert_eq!(serve.stop(FIRST), Err(LocalServeError::StaleSession));
    serve.stop(SECOND).unwrap();
    services.fixture_serve_cleanup(&next, false);
    reached(&serve, LocalServePhase::Stopped).await;
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn bind_failure_and_revocation_before_publish_preserve_the_ready_worker() {
    let (chats, services, serve) = controller();
    let (exact, invalidation) = services.fixture_serve_ready();
    assert!(matches!(
        serve.review(&exact, 1023),
        Err(LocalServeError::InvalidPort)
    ));
    let (revoke, alive) = watch::channel(false);
    let review = serve.review(&exact, 22501).unwrap();
    let result = serve
        .start_with(FIRST, review, alive.clone(), |address| async move {
            assert_eq!(address, SocketAddrV4::new(Ipv4Addr::LOCALHOST, 22501));
            Err::<Idle, _>(io::Error::from(io::ErrorKind::AddrInUse))
        })
        .await;
    assert_eq!(result, Err(LocalServeError::PortInUse));
    assert!(serve.status().is_none());
    assert_eq!(services.status().unwrap().phase, Phase::Ready);
    assert!(chats.reserve_for_local_serve(&invalidation).is_ok());
    let closed = Arc::new(AtomicBool::new(false));
    let review = serve.review(&exact, 22501).unwrap();
    let result = serve
        .start_with(FIRST, review, alive, |_address| async {
            revoke.send_replace(true);
            Ok(Idle(closed.clone()))
        })
        .await;
    assert_eq!(result, Err(LocalServeError::StaleSession));
    assert!(closed.load(Ordering::SeqCst));
    assert!(serve.status().is_none());
    assert_eq!(services.status().unwrap().phase, Phase::Ready);
    assert!(!*invalidation.borrow());
    assert!(chats.reserve_for_local_serve(&invalidation).is_ok());
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn view_revocation_invalidates_key_and_closes_unattended_listener() {
    let (_chats, services, serve) = controller();
    let (exact, invalidation) = services.fixture_serve_ready();
    let (revoker, alive) = watch::channel(false);
    let closed = Arc::new(AtomicBool::new(false));
    let review = serve.review(&exact, DEFAULT_PORT).unwrap();
    serve
        .start_with(FIRST, review, alive, |_address| async {
            Ok(Idle(closed.clone()))
        })
        .await
        .unwrap();
    drop(revoker);
    assert_eq!(serve.status().unwrap().phase, LocalServePhase::Stopping);
    assert_eq!(
        serve.reveal_key(FIRST),
        Err(LocalServeError::KeyUnavailable)
    );
    assert!(!serve.status().unwrap().can_reveal_key);
    reached(&serve, LocalServePhase::Settling).await;
    assert!(closed.load(Ordering::SeqCst));
    assert!(*invalidation.borrow());
    services.fixture_serve_cleanup(&exact, false);
    reached(&serve, LocalServePhase::Stopped).await;
}

use crate::{inference_chat::MessagesReply, inference_http::HttpError};
use std::cell::Cell;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const BODY: &str = "{\"model\":\"rusty-stack\",\"messages\":[{\"role\":\"user\",\"content\":\"4?\"}],\"max_tokens\":8}";
fn request() -> String {
    format!(
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nx-api-key: inertfixture\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{BODY}",
        BODY.len()
    )
}

async fn send_wire(
    request: &str,
    outcome: Result<MessagesReply, MessagesError>,
) -> (String, wire::Disposition, bool) {
    let (peer, mut client) = tokio::io::duplex(16_384);
    let entered = Cell::new(false);
    let admitted = &entered;
    let server = wire::serve_one(
        peer,
        DEFAULT_PORT,
        LocalServeProtocols::Messages,
        |key| key == b"inertfixture",
        |route, received| async move {
            assert_eq!(route, Endpoint::Messages);
            admitted.set(true);
            assert_eq!(received, BODY.as_bytes());
            outcome
                .map(wire::Answer::Messages)
                .map_err(wire::Error::Messages)
        },
    );
    let exchange = async {
        client.write_all(request.as_bytes()).await.unwrap();
        client.shutdown().await.unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).await.unwrap();
        response
    };
    let (disposition, body) = tokio::join!(server, exchange);
    (body, disposition, entered.get())
}

#[tokio::test]
async fn only_exact_messages_request_reaches_the_simulated_worker() {
    let original = request();
    for (code, mutated) in [
        (
            "403",
            original.replace("127.0.0.1:8080", "example.invalid:8080"),
        ),
        (
            "403",
            original.replace("Host:", "Origin: https://example.invalid\r\nHost:"),
        ),
        (
            "403",
            original.replace("Host:", "X-Forwarded-Host: localhost\r\nHost:"),
        ),
        ("401", original.replace("inertfixture", "bad")),
        (
            "400",
            original.replace("x-api-key:", "X-API-KEY: second\r\nx-api-key:"),
        ),
        (
            "404",
            original.replace("/v1/messages ", "http://127.0.0.1:8080/v1/messages "),
        ),
        (
            "404",
            original.replace("/v1/messages ", "/v1/messages?other=true "),
        ),
        ("405", original.replace("POST ", "GET ")),
        (
            "400",
            original.replace(
                "Content-Length:",
                "Transfer-Encoding: chunked\r\nContent-Length:",
            ),
        ),
        (
            "400",
            original.replace("Content-Length:", "Content-Length: 1\r\nContent-Length:"),
        ),
        ("400", original.replace("2023-06-01", "different")),
        (
            "400",
            original.replace("Content-Type:", "Anthropic-Beta: feature\r\nContent-Type:"),
        ),
        ("415", original.replace("application/json", "text/plain")),
        (
            "413",
            original.replace(&format!("Length: {}", BODY.len()), "Length: 1048577"),
        ),
        (
            "400",
            format!("{original}this-extra-pipeline-never-dispatches"),
        ),
        ("400", original.replace("\r\n", "\n")),
    ] {
        let (reply, disposition, entered) =
            send_wire(&mutated, Err(MessagesError::WrongModel)).await;
        assert!(reply.starts_with(&format!("HTTP/1.1 {code} ")), "{reply}");
        assert!(!reply.contains("inertfixture"));
        assert!(!reply
            .to_ascii_lowercase()
            .contains("access-control-allow-origin"));
        assert_eq!(disposition, wire::Disposition::Continue);
        assert!(!entered);
    }
    let (reply, disposition, entered) =
        send_wire(&original, Ok(MessagesReply::fixture_local_serve())).await;
    assert!(reply.starts_with("HTTP/1.1 200 "));
    assert!(reply.contains("\"stop_reason\":\"end_turn\""));
    assert!(reply.contains("\"model\":\"rusty-stack\""));
    assert!(!reply.contains("private") && !reply.contains("inertfixture"));
    assert_eq!(disposition, wire::Disposition::Continue);
    assert!(entered);
    let (reply, disposition, entered) = send_wire(
        &original,
        Err(MessagesError::CompletionUnconfirmed(
            HttpError::WrongService,
        )),
    )
    .await;
    assert!(reply.starts_with("HTTP/1.1 503 "));
    assert!(entered && disposition == wire::Disposition::Retire);
}

#[tokio::test]
async fn disconnect_does_not_turn_an_admitted_response_into_a_stop_proof() {
    let (peer, mut client) = tokio::io::duplex(16_384);
    let (entered, request_started) = tokio::sync::oneshot::channel();
    let (complete, allowed_to_finish) = tokio::sync::oneshot::channel();
    let driver = tokio::spawn(wire::serve_one(
        peer,
        DEFAULT_PORT,
        LocalServeProtocols::Messages,
        |_| true,
        |route, raw| async move {
            assert_eq!(route, Endpoint::Messages);
            assert_eq!(raw, BODY.as_bytes());
            entered.send(()).unwrap();
            allowed_to_finish.await.unwrap();
            Err(wire::Error::Messages(MessagesError::CompletionUnconfirmed(
                HttpError::Incomplete,
            )))
        },
    ));
    client.write_all(request().as_bytes()).await.unwrap();
    request_started.await.unwrap();
    drop(client);
    tokio::task::yield_now().await;
    assert!(!driver.is_finished());
    complete.send(()).unwrap();
    assert_eq!(driver.await.unwrap(), wire::Disposition::Retire);
}

#[cfg(test)]
mod openai_compatibility;
#[cfg(test)]
mod responses_compatibility;
