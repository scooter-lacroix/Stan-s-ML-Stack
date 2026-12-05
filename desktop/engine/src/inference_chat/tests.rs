//! Native loopback contract: the fixture accepts exactly one TCP stream and
//! parses its actual HTTP bytes. It has no HTTP client, DNS or remote endpoint.
use super::{
    wire::Finish, CancelOutcome, ChatEvent, ChatRequest, Chats, HttpError, Kind, Message,
    OwnedHttpGrant, Role, Settings, MAX_INPUT_BYTES,
};
use serde_json::{json, Value};
use std::{
    io::ErrorKind,
    net::{Ipv4Addr, TcpListener as StdListener},
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
    sync::{oneshot, watch},
    time::timeout,
};

const TEST_DEADLINE: Duration = Duration::from_secs(8);
const PROMPT: &str = "fixture private question";
const UNTRUSTED: &str = "fixture runtime-only diagnostic";
const START: &[u8] =
    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\n\r\n";
const FINISH: &[u8] =
    b"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\r\n\r\n";
const DONE: &[u8] = b"data: [DONE]\r\n\r\n";

fn message(role: Role, content: &str) -> Message {
    Message {
        role,
        content: content.into(),
    }
}

fn request(messages: Vec<Message>) -> ChatRequest {
    ChatRequest {
        service_id: "fixture-service".into(),
        messages,
        settings: Settings::default(),
    }
}

fn prompt() -> ChatRequest {
    request(vec![message(Role::User, PROMPT)])
}

struct Server {
    listener: TcpListener,
    alias: Arc<str>,
    bearer: Arc<str>,
}

impl Server {
    async fn bind() -> (Self, OwnedHttpGrant, watch::Sender<bool>) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut random = [0; 32];
        getrandom::fill(&mut random).unwrap();
        let hex = |bytes: &[u8]| -> Arc<str> {
            use std::fmt::Write;
            let mut value = String::with_capacity(2 * bytes.len());
            for byte in bytes {
                write!(&mut value, "{byte:02x}").unwrap();
            }
            value.into()
        };
        let alias = hex(&random[..16]);
        let bearer = hex(&random[16..]);
        let (ended, watch) = watch::channel(false);
        let grant = OwnedHttpGrant::new(port, alias.clone(), bearer.clone(), watch).unwrap();
        (
            Self {
                listener,
                alias,
                bearer,
            },
            grant,
            ended,
        )
    }

    async fn accept(&self) -> BufReader<TcpStream> {
        let (socket, peer) = self.listener.accept().await.unwrap();
        assert_eq!(peer.ip(), Ipv4Addr::LOCALHOST);
        let mut socket = BufReader::new(socket);
        assert!(self
            .read_request(&mut socket, "GET /v1/models HTTP/1.1", "application/json")
            .await
            .is_empty());
        socket
    }

    async fn read_request(
        &self,
        socket: &mut BufReader<TcpStream>,
        expected: &str,
        accept: &str,
    ) -> Vec<u8> {
        let host = self.listener.local_addr().unwrap().to_string();
        read_wire_request(socket, expected, accept, &host, &self.bearer).await
    }

    async fn verified_post(&self, socket: &mut BufReader<TcpStream>) -> Value {
        reply_json(
            socket,
            "200 OK",
            "",
            &json!({"data": [{"id": self.alias.as_ref()}]}),
        )
        .await;
        let bytes = self
            .read_request(
                socket,
                "POST /v1/chat/completions HTTP/1.1",
                "text/event-stream",
            )
            .await;
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            body["model"] == self.alias.as_ref(),
            "POST did not retain the authenticated alias"
        );
        assert_eq!(body["stream"], true);
        assert_eq!(body["n"], 1);
        body
    }
}

async fn read_wire_request(
    socket: &mut BufReader<impl AsyncRead + Unpin>,
    expected: &str,
    accept: &str,
    host: &str,
    bearer: &str,
) -> Vec<u8> {
    let mut line = String::new();
    socket.read_line(&mut line).await.unwrap();
    assert_eq!(line.trim_end(), expected);
    let mut auth = false;
    let mut valid_host = false;
    let mut valid_accept = false;
    let mut len = None;
    for _ in 0..12 {
        line.clear();
        assert_ne!(
            socket.read_line(&mut line).await.unwrap(),
            0,
            "request ended before header boundary"
        );
        if line == "\r\n" {
            assert!(
                auth && valid_host && valid_accept,
                "request omitted a required private transport header"
            );
            let mut body = vec![0; len.unwrap_or(0)];
            socket.read_exact(&mut body).await.unwrap();
            return body;
        }
        let (name, value) = line.trim_end().split_once(':').unwrap();
        let value = value.trim();
        match name.to_ascii_lowercase().as_str() {
            "authorization" => {
                assert!(!auth && value.strip_prefix("Bearer ") == Some(bearer));
                auth = true;
            }
            "host" => {
                assert!(!valid_host && value == host);
                valid_host = true;
            }
            "accept" => {
                assert!(!valid_accept && value == accept);
                valid_accept = true;
            }
            "content-length" => {
                let n: usize = value.parse().unwrap();
                assert!(len.is_none() && n <= 2 * 1024 * 1024);
                len = Some(n);
            }
            "content-type" => assert_eq!(value, "application/json"),
            _ => panic!("unexpected fixture transport header: {name}"),
        }
    }
    panic!("request did not finish its headers");
}

fn no_connection(listener: &StdListener) {
    // Called after full client unwind, not by using a short sleep as proof.
    assert!(matches!(listener.accept(), Err(e) if e.kind() == ErrorKind::WouldBlock));
}

async fn reply_json(
    socket: &mut BufReader<impl AsyncRead + AsyncWrite + Unpin>,
    status: &str,
    extra: &str,
    value: &Value,
) {
    let body = serde_json::to_vec(value).unwrap();
    let meta = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}\r\n",
        body.len()
    );
    // Emit headers/body together so an immediate refusal cannot race a second write.
    let mut frame = meta.into_bytes();
    frame.extend_from_slice(&body);
    socket.get_mut().write_all(&frame).await.unwrap();
}

async fn chunk(socket: &mut BufReader<impl AsyncRead + AsyncWrite + Unpin>, bytes: &[u8]) {
    assert!(!bytes.is_empty());
    let mut frame = format!("{:x}\r\n", bytes.len()).into_bytes();
    frame.extend_from_slice(bytes);
    frame.extend_from_slice(b"\r\n");
    socket.get_mut().write_all(&frame).await.unwrap();
}

async fn closed(socket: &mut BufReader<TcpStream>) {
    match socket.read(&mut [0; 1]).await {
        Ok(0) => {}
        Err(err) if err.kind() == ErrorKind::ConnectionReset => {}
        result => panic!("expected only a closed native chat TCP session, got {result:?}"),
    }
}

fn no_public_diagnostics(events: &[ChatEvent], s: &Server) {
    let encoded = serde_json::to_string(events).unwrap();
    for value in [PROMPT, UNTRUSTED, s.alias.as_ref(), s.bearer.as_ref()] {
        assert!(
            !encoded.contains(value),
            "chat events exposed a private diagnostic"
        );
    }
}

fn require_terminal(events: &[ChatEvent], id: &str, kind: Kind) -> Option<&'static str> {
    assert!(events.len() >= 2, "expected a Start and a terminal receipt");
    assert!(events.iter().all(|x| x.request_id == id));
    assert_eq!(events.first().unwrap().kind, Kind::Start);
    assert_eq!(events.last().unwrap().kind, kind);
    assert!(events[1..events.len() - 1]
        .iter()
        .all(|x| x.kind == Kind::Delta));
    assert!(events
        .iter()
        .all(|x| (x.kind == Kind::Delta) == x.text.is_some()));
    assert!(events[..events.len() - 1]
        .iter()
        .all(|x| x.detail.is_none() && x.finish_reason.is_none()));
    events.last().unwrap().detail
}

async fn collect(chats: &Chats, id: &str) -> Vec<ChatEvent> {
    let mut events = Vec::new();
    chats
        .stream(id, |event| {
            events.push(event);
            true
        })
        .await
        .unwrap();
    events
}

async fn bounded<T>(f: impl std::future::Future<Output = T>) -> T {
    timeout(TEST_DEADLINE, f)
        .await
        .expect("native chat fixture stalled")
}

#[tokio::test]
async fn authenticated_same_socket_yields_fragmented_utf8_before_the_server_can_finish() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        let requested = ChatRequest {
            settings: Settings { max_tokens: Some(73), temperature: Some(0.) },
            ..request(vec![
                message(Role::User, "first turn"),
                message(Role::Assistant, "previous answer"),
                message(Role::User, PROMPT),
            ])
        };
        let id = chats.begin_wire_fixture(requested, grant).unwrap().request_id;
        let (reached, await_first_delta) = oneshot::channel();
        let server_flow = async {
            let mut socket = server.accept().await;
            let posted = server.verified_post(&mut socket).await;
            assert_eq!(posted["messages"], json!([
                {"role":"user","content":"first turn"},
                {"role":"assistant","content":"previous answer"},
                {"role":"user","content":PROMPT},
            ]));
            assert_eq!(posted["max_tokens"], 73);
            assert_eq!(posted["temperature"], 0.);
            socket.get_mut().write_all(START).await.unwrap();
            // Split HTTP entity chunks inside the BOM, CRLF and a UTF-8 scalar.
            // Two data lines concatenate to valid JSON with an inserted newline.
            chunk(&mut socket, b"\xef").await;
            chunk(&mut socket, b"\xbb\xbf: heartbeat\r").await;
            chunk(&mut socket, b"\ndata: {\"choices\":[\r\ndata: {\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"").await;
            chunk(&mut socket, &[0xf0, 0x9f]).await;
            chunk(&mut socket, &[0xa7, 0xaa]).await;
            chunk(&mut socket, b" caf\xc3").await;
            chunk(&mut socket, b"\xa9\"},\"finish_reason\":null}]}\r\n\r").await;
            chunk(&mut socket, b"\n").await;
            // This wait, not elapsed wall time, proves the first delta escaped
            // the HTTP/client batching layer before any terminal bytes existed.
            assert_eq!(await_first_delta.await.unwrap(), "🧪 café");
            chunk(&mut socket, FINISH).await;
            chunk(&mut socket, b"data: {\"choices\":[],\"usage\":{\"total_tokens\":7}}\n\n").await;
            chunk(&mut socket, DONE).await;
            closed(&mut socket).await;
        };
        let client_flow = async {
            let mut first = Some(reached);
            let mut events = Vec::new();
            chats.stream(&id, |event| {
                if let Some(text) = event.text.as_ref() {
                    first.take().expect("only one text delta").send(text.clone()).unwrap();
                }
                events.push(event);
                true
            }).await.unwrap();
            events
        };
        let ((), events) = tokio::join!(server_flow, client_flow);
        assert_eq!(events.len(), 3);
        assert_eq!(require_terminal(&events, &id, Kind::Done), None);
        assert_eq!(events.last().unwrap().finish_reason, Some(Finish::Stop));
        assert_eq!(serde_json::to_value(&events[2]).unwrap()["finishReason"], "stop");
        assert_eq!(chats.cancel(&id), CancelOutcome::NotActive);
        no_public_diagnostics(&events, &server);
        no_connection(&server.listener.into_std().unwrap());
    }).await;
}

#[tokio::test]
async fn done_and_finish_reason_are_both_required_and_invalid_utf8_is_not_replaced() {
    bounded(async {
        for (parts, expected) in [
            (&[DONE][..], HttpError::Incomplete),
            (&[FINISH][..], HttpError::Incomplete),
            (
                &[b"data: \xff\r\n\r\n".as_slice(), DONE][..],
                HttpError::Protocol,
            ),
        ] {
            let chats = Chats::default();
            let (server, grant, _ended) = Server::bind().await;
            let id = chats
                .begin_wire_fixture(prompt(), grant)
                .unwrap()
                .request_id;
            let server_flow = async {
                let mut socket = server.accept().await;
                server.verified_post(&mut socket).await;
                socket.get_mut().write_all(START).await.unwrap();
                // One chunk here avoids the fixture racing a second write
                // against the required disconnect on invalid UTF-8.
                chunk(&mut socket, &parts.concat()).await;
                if !parts.contains(&DONE) {
                    socket.get_mut().write_all(b"0\r\n\r\n").await.unwrap();
                }
                closed(&mut socket).await;
            };
            let ((), events) = tokio::join!(server_flow, collect(&chats, &id));
            assert_eq!(events.len(), 2);
            assert_eq!(
                require_terminal(&events, &id, Kind::Failed),
                Some(expected.detail())
            );
            assert!(events[1].finish_reason.is_none());
            no_public_diagnostics(&events, &server);
        }
    })
    .await;
}

#[tokio::test]
async fn identity_refusals_and_redirects_never_send_unverified_prompts_or_echo_diagnostics() {
    bounded(async {
        for (during_post, status, expected) in [
            (false, "302 Found", HttpError::Refused),
            (true, "307 Temporary Redirect", HttpError::Refused),
            (false, "401 Unauthorized", HttpError::Unauthorized),
            (true, "401 Unauthorized", HttpError::Unauthorized),
            (false, "200 OK", HttpError::WrongService),
        ] {
            let redirect = StdListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            redirect.set_nonblocking(true).unwrap();
            let chats = Chats::default();
            let (server, grant, _ended) = Server::bind().await;
            let id = chats
                .begin_wire_fixture(prompt(), grant)
                .unwrap()
                .request_id;
            let server_flow = async {
                let mut socket = server.accept().await;
                if during_post {
                    assert_eq!(
                        server.verified_post(&mut socket).await["messages"][0]["content"],
                        PROMPT
                    );
                }
                let payload = json!({"data":[{"id":format!("{}x",server.alias)}],"error":{
                    "message":format!("{UNTRUSTED} {PROMPT} {}",server.bearer),
                }});
                let location = format!(
                    "Location: http://{}/unexpected\r\n",
                    redirect.local_addr().unwrap()
                );
                reply_json(&mut socket, status, &location, &payload).await;
                closed(&mut socket).await; // Any POST or redirect on this socket violates the contract.
            };
            let ((), events) = tokio::join!(server_flow, collect(&chats, &id));
            assert_eq!(events.len(), 2);
            assert_eq!(
                require_terminal(&events, &id, Kind::Failed),
                Some(expected.detail())
            );
            no_public_diagnostics(&events, &server);
            no_connection(&redirect);
            no_connection(&server.listener.into_std().unwrap());
        }
    })
    .await;
}

#[tokio::test]
async fn verified_model_connection_closure_is_not_an_invitation_to_reconnect() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        let id = chats
            .begin_wire_fixture(prompt(), grant)
            .unwrap()
            .request_id;
        let server_flow = async {
            let mut socket = server.accept().await;
            reply_json(
                &mut socket,
                "200 OK",
                "Connection: close\r\n",
                &json!({"data":[{"id":server.alias.as_ref()}]}),
            )
            .await;
            // Close only the response side first; detect any POST erroneously
            // sent on this closing connection as distinct from a reconnect.
            socket.get_mut().shutdown().await.unwrap();
            closed(&mut socket).await;
        };
        let ((), events) = tokio::join!(server_flow, collect(&chats, &id));
        assert_eq!(
            require_terminal(&events, &id, Kind::Failed),
            Some(HttpError::Unavailable.detail())
        );
        assert_eq!(events.len(), 2);
        no_public_diagnostics(&events, &server);
        no_connection(&server.listener.into_std().unwrap());
    })
    .await;
}

#[test]
fn chat_cancel_outcome_serializes_as_exact_string() {
    for (outcome, wire) in [
        (CancelOutcome::NotActive, "notActive"),
        (CancelOutcome::ReleasedBeforeStream, "releasedBeforeStream"),
        (CancelOutcome::StopRequested, "stopRequested"),
    ] {
        assert_eq!(serde_json::to_value(outcome).unwrap(), json!(wire));
    }
}

#[tokio::test]
async fn chat_cancel_outcome_distinguishes_release_from_claimed_stream() {
    bounded(async {
        let chats = Chats::default();
        let (_service_live, ended) = watch::channel(false);
        // No socket fixture is started. Both cancellations precede HTTP I/O.
        let grant =
            OwnedHttpGrant::new(1, "fixture-model".into(), "fixture-key".into(), ended).unwrap();
        let released = chats
            .begin_wire_fixture(prompt(), grant.clone())
            .unwrap()
            .request_id;
        assert_eq!(chats.cancel(&released), CancelOutcome::ReleasedBeforeStream);
        let active = chats
            .begin_wire_fixture(prompt(), grant.clone())
            .unwrap()
            .request_id;
        assert_ne!(active, released);
        assert_eq!(chats.cancel(&released), CancelOutcome::NotActive);
        assert!(chats
            .stream(&released, |_| panic!(
                "released reservation emitted an event"
            ))
            .await
            .is_err());

        let mut events = Vec::new();
        chats
            .stream(&active, |event| {
                if event.kind == Kind::Start {
                    // Start means the slot was claimed, but the native client
                    // has not yet opened a connection.
                    let mut stop = {
                        let slot = chats
                            .slot
                            .try_lock()
                            .expect("kept the slot locked at Start");
                        slot.as_ref().unwrap().cancel.subscribe()
                    };
                    assert_eq!(chats.cancel(&active), CancelOutcome::StopRequested);
                    assert!(stop.has_changed().unwrap());
                    assert!(*stop.borrow_and_update());
                    assert_eq!(chats.cancel(&active), CancelOutcome::StopRequested);
                    assert!(!stop.has_changed().unwrap());
                    assert!(chats.begin_wire_fixture(prompt(), grant.clone()).is_err());
                }
                events.push(event);
                true
            })
            .await
            .unwrap();
        assert_eq!(
            events.iter().map(|event| event.kind).collect::<Vec<_>>(),
            [Kind::Start, Kind::Cancelled],
        );
        assert_eq!(
            require_terminal(&events, &active, Kind::Cancelled),
            Some(HttpError::Canceled.detail()),
        );
        assert_eq!(chats.cancel(&active), CancelOutcome::NotActive);
        let successor = chats
            .begin_wire_fixture(prompt(), grant)
            .unwrap()
            .request_id;
        assert_eq!(
            chats.cancel(&successor),
            CancelOutcome::ReleasedBeforeStream
        );
    })
    .await;
}

#[tokio::test]
async fn one_reservation_and_stream_at_a_time_stale_id_cannot_cancel_successor() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        let stale = chats
            .begin_wire_fixture(prompt(), grant.clone())
            .unwrap()
            .request_id;
        assert!(chats.begin_wire_fixture(prompt(), grant.clone()).is_err());
        assert_eq!(chats.cancel(&stale), CancelOutcome::ReleasedBeforeStream);
        let id = chats
            .begin_wire_fixture(prompt(), grant.clone())
            .unwrap()
            .request_id;
        assert_ne!(stale, id);
        assert_eq!(chats.cancel(&stale), CancelOutcome::NotActive);
        assert!(chats
            .stream(&stale, |_| panic!("stale reservation emitted a receipt"))
            .await
            .is_err());
        let (opened, active) = oneshot::channel();
        let (release, allowed) = oneshot::channel();
        let server_flow = async {
            let mut socket = server.accept().await;
            server.verified_post(&mut socket).await;
            socket.get_mut().write_all(START).await.unwrap();
            opened.send(()).unwrap();
            allowed.await.unwrap();
            chunk(&mut socket, &[FINISH, DONE].concat()).await;
            closed(&mut socket).await;
        };
        let control = async {
            active.await.unwrap();
            assert!(chats.begin_wire_fixture(prompt(), grant.clone()).is_err());
            assert!(chats
                .stream(&id, |_| panic!("second stream emitted a receipt"))
                .await
                .is_err());
            assert_eq!(chats.cancel(&stale), CancelOutcome::NotActive);
            release.send(()).unwrap();
        };
        let ((), (), events) = tokio::join!(server_flow, control, collect(&chats, &id));
        assert_eq!(require_terminal(&events, &id, Kind::Done), None);
        let successor = chats
            .begin_wire_fixture(prompt(), grant)
            .unwrap()
            .request_id;
        assert_eq!(
            chats.cancel(&successor),
            CancelOutcome::ReleasedBeforeStream
        );
        no_connection(&server.listener.into_std().unwrap());
    })
    .await;
}

#[tokio::test]
async fn closing_view_at_start_never_opens_a_socket_and_releases_the_reservation() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        let id = chats
            .begin_wire_fixture(prompt(), grant.clone())
            .unwrap()
            .request_id;
        let mut seen = 0;
        let error = chats
            .stream(&id, |event| {
                assert_eq!(event.kind, Kind::Start);
                assert_eq!(event.request_id, id);
                seen += 1;
                false
            })
            .await
            .unwrap_err();
        assert_eq!(seen, 1);
        assert_eq!(error, "The local chat view closed before sending.");
        assert_eq!(chats.cancel(&id), CancelOutcome::NotActive);
        let successor = chats
            .begin_wire_fixture(prompt(), grant)
            .unwrap()
            .request_id;
        assert_eq!(
            chats.cancel(&successor),
            CancelOutcome::ReleasedBeforeStream
        );
        no_connection(&server.listener.into_std().unwrap());
    })
    .await;
}

#[tokio::test]
async fn cancellation_closed_view_and_service_lifecycle_stop_active_io() {
    bounded(async {
        #[derive(Clone, Copy)]
        enum Stop {
            Cancel,
            ClosedView,
            ServiceStopped,
            ServiceDropped,
        }
        for stop in [Stop::Cancel, Stop::ClosedView, Stop::ServiceStopped, Stop::ServiceDropped] {
            let chats = Chats::default();
            let (server, grant, ended) = Server::bind().await;
            let ended = Mutex::new(Some(ended));
            let id = chats.begin_wire_fixture(prompt(), grant.clone()).unwrap().request_id;
            let (reached, await_first_delta) = oneshot::channel();
            let server_flow = async {
                let mut socket = server.accept().await;
                server.verified_post(&mut socket).await;
                socket.get_mut().write_all(START).await.unwrap();
                chunk(&mut socket, b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n").await;
                // The socket stays alive, with no final response, until the
                // client has processed the signal and has closed its own I/O.
                closed(&mut socket).await;
            };
            let client_flow = async {
                let mut reached = Some(reached);
                let mut events = Vec::new();
                let result = chats.stream(&id, |event| {
                    let is_delta = event.kind == Kind::Delta;
                    if is_delta {
                        assert_eq!(event.text.as_deref(), Some("partial"));
                        reached.take().unwrap().send(()).unwrap();
                    }
                    events.push(event);
                    !(is_delta && matches!(stop, Stop::ClosedView))
                }).await;
                (result, events)
            };
            let control = async {
                await_first_delta.await.unwrap();
                match stop {
                    Stop::Cancel => {
                        assert_eq!(chats.cancel(&id), CancelOutcome::StopRequested);
                    }
                    Stop::ServiceStopped => { ended.lock().unwrap().as_ref().unwrap().send_replace(true); }
                    Stop::ServiceDropped => drop(ended.lock().unwrap().take()),
                    Stop::ClosedView => {}
                }
            };
            let ((), (), (result, events)) = tokio::join!(server_flow, control, client_flow);
            match stop {
                Stop::ClosedView => {
                    assert_eq!(result.unwrap_err(), "The local chat view closed; the request was canceled.");
                    assert_eq!(events.iter().map(|x| x.kind).collect::<Vec<_>>(), [Kind::Start, Kind::Delta]);
                }
                _ => {
                    result.unwrap();
                    let (kind, detail) = if matches!(stop, Stop::Cancel) {
                        (Kind::Cancelled, HttpError::Canceled)
                    } else {
                        (Kind::Failed, HttpError::Stopped)
                    };
                    assert_eq!(require_terminal(&events, &id, kind), Some(detail.detail()));
                }
            }
            assert_eq!(chats.cancel(&id), CancelOutcome::NotActive);
            let successor = chats.begin_wire_fixture(prompt(), grant).unwrap().request_id;
            assert_eq!(chats.cancel(&successor), CancelOutcome::ReleasedBeforeStream);
            no_public_diagnostics(&events, &server);
            no_connection(&server.listener.into_std().unwrap());
        }
    }).await;
}

#[test]
fn request_history_role_settings_and_utf8_limits_are_enforced_before_network_io() {
    for wire in [
        json!({"serviceId":"fixture","messages":[{"role":"system","content":"role"}]}),
        json!({"serviceId":"fixture","messages":[{"role":"tool","content":"role"}]}),
        json!({"serviceId":"fixture","messages":[{"role":"user","content":"ok","name":"injected"}]}),
        json!({"serviceId":"fixture","messages":[{"role":"user","content":"ok"}],"url":"not-a-service-id"}),
        json!({"serviceId":"fixture","messages":[{"role":"user","content":"ok"}],"settings":{"model":"unknown"}}),
    ] {
        assert!(serde_json::from_value::<ChatRequest>(wire).is_err());
    }
    for history in [
        vec![],
        vec![message(Role::User, "\u{3000} \t")],
        vec![message(Role::Assistant, "not a user opening")],
        vec![
            message(Role::User, "first"),
            message(Role::Assistant, "not a user ending"),
        ],
        vec![
            message(Role::User, "first"),
            message(Role::User, "second"),
            message(Role::User, "third"),
        ],
        (0..129)
            .map(|i| {
                message(
                    if i % 2 == 0 {
                        Role::User
                    } else {
                        Role::Assistant
                    },
                    "one",
                )
            })
            .collect(),
    ] {
        assert!(request(history)
            .prepare("opaque", None)
            .unwrap_err()
            .contains("alternating"));
    }
    for settings in [
        Settings {
            max_tokens: Some(0),
            ..Settings::default()
        },
        Settings {
            max_tokens: Some(32_769),
            ..Settings::default()
        },
        Settings {
            temperature: Some(f32::NAN),
            ..Settings::default()
        },
        Settings {
            temperature: Some(2.01),
            ..Settings::default()
        },
    ] {
        assert!(ChatRequest {
            settings,
            ..prompt()
        }
        .prepare("opaque", None)
        .is_err());
    }
    let exact = "é".repeat(MAX_INPUT_BYTES / "é".len());
    let receipt = request(vec![message(Role::User, &exact)])
        .prepare("opaque", None)
        .unwrap();
    let body: Value = serde_json::from_slice(&receipt).unwrap();
    assert_eq!(
        body["messages"][0]["content"].as_str().unwrap().len(),
        MAX_INPUT_BYTES
    );
    assert_eq!(body["max_tokens"], 512);
    assert!(body.get("temperature").is_none());
    let overflow = request(vec![
        message(Role::User, &exact),
        message(Role::Assistant, "x"),
        message(Role::User, "y"),
    ]);
    assert!(overflow
        .prepare("opaque", None)
        .unwrap_err()
        .contains("UTF-8"));
    let needs_escaping = "\0".repeat(MAX_INPUT_BYTES / 2);
    assert!(request(vec![message(Role::User, &needs_escaping)])
        .prepare("opaque", None)
        .unwrap_err()
        .contains("encoded"));
}

#[test]
fn reviewed_static_system_preamble_is_not_a_renderer_supplied_role() {
    let fixture = || ChatRequest {
        service_id: "local-fixture".into(),
        messages: vec![Message {
            role: Role::User,
            content: "fixture text".into(),
        }],
        settings: Settings::default(),
    };
    let proof = recognized_prompt_fixture();
    let known: serde_json::Value = serde_json::from_slice(
        &fixture()
            .prepare("opaque", proof.fixed_system_preamble())
            .unwrap(),
    )
    .unwrap();
    assert_eq!(known["messages"][0]["role"], "system");
    assert_eq!(
        known["messages"][0]["content"],
        proof.fixed_system_preamble().unwrap()
    );
    assert_eq!(known["messages"][1]["content"], "fixture text");
    let manual: serde_json::Value =
        serde_json::from_slice(&fixture().prepare("opaque", None).unwrap()).unwrap();
    assert_eq!(manual["messages"].as_array().unwrap().len(), 1);
    assert!(serde_json::from_str::<ChatRequest>(r#"{"serviceId":"local-fixture","messages":[{"role":"system","content":"renderer cannot provide this"}]}"#).is_err());
}

fn recognized_prompt_fixture() -> crate::inference_service::PromptFormatProof {
    // Public pinned tokenizer digest, not arbitrary supplied prompt text.
    let sha = [
        0x87, 0x2b, 0xe4, 0x9d, 0xbb, 0x63, 0x80, 0x44, 0xad, 0x01, 0xb6, 0x03, 0x88, 0xf4, 0x8d,
        0x46, 0x9f, 0xf2, 0x98, 0x0e, 0x5f, 0x0d, 0xcc, 0xdc, 0x22, 0xec, 0x90, 0x7d, 0xb5, 0x4d,
        0x07, 0x88,
    ];
    crate::inference_service::prompt_format::qualify(
        crate::model_store::chat_metadata::ChatMetadata::Declared {
            sha256: sha,
            smol_framing: true,
        },
        crate::inference_service::PromptFormatRequest::ModelMetadata {},
    )
    .unwrap()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn admitted_unix_peer_gets_only_the_generation_bound_chat_format() {
    use crate::inference_http::Peer;
    use crate::inference_service::{BuiltInPromptFormat, PromptFormatProof};
    use std::os::fd::{FromRawFd, OwnedFd};
    use tokio::{io::unix::AsyncFd, net::UnixListener};
    let home = tempfile::tempdir_in("/tmp").unwrap();
    let path = home.path().join("api.sock");
    let server = UnixListener::bind(&path).unwrap();
    // This benign in-process fixture owns the listener and therefore the
    // kernel's peer PID. The independent child/foreign-peer fixtures test
    // actual child separation and denied credentials before any HTTP.
    let pid = libc::pid_t::try_from(std::process::id()).unwrap();
    // SAFETY: opens a PID descriptor for this known live test process, no
    // pointer arguments, signals, or changes to any process.
    let raw = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    assert!(
        raw >= 0,
        "private fixture pidfd unavailable: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: success returned a newly owned real descriptor.
    let fd = unsafe { OwnedFd::from_raw_fd(i32::try_from(raw).unwrap()) };
    // SAFETY: only readable readiness is observed by the owned Tokio runtime;
    // no other registration or direct I/O consumes readiness from this pidfd.
    let exited = Arc::new(
        unsafe { AsyncFd::register_with_interest(fd, tokio::io::Interest::READABLE) }.unwrap(),
    );
    let alias: Arc<str> = "format-proof-fixture".into();
    let bearer: Arc<str> = "format-fixture-credential".into();
    let recognized = recognized_prompt_fixture();
    for proof in [
        recognized,
        PromptFormatProof::explicit_fixture(BuiltInPromptFormat::Llama3),
    ] {
        let (_end, live) = watch::channel(false);
        let grant = OwnedHttpGrant::new_unix(
            Peer::new(path.clone(), pid, exited.clone()),
            alias.clone(),
            bearer.clone(),
            live,
        )
        .unwrap()
        .with_prompt_format(proof);
        let chats = Chats::default();
        let id = chats
            .begin_wire_fixture(prompt(), grant)
            .unwrap()
            .request_id;
        let serve = async {
            let (wire, _) = server.accept().await.unwrap();
            let mut wire = BufReader::new(wire);
            assert!(read_wire_request(
                &mut wire,
                "GET /v1/models HTTP/1.1",
                "application/json",
                "localhost",
                &bearer
            )
            .await
            .is_empty());
            reply_json(
                &mut wire,
                "200 OK",
                "",
                &json!({"data":[{"id":alias.as_ref()}]}),
            )
            .await;
            let body: Value = serde_json::from_slice(
                &read_wire_request(
                    &mut wire,
                    "POST /v1/chat/completions HTTP/1.1",
                    "text/event-stream",
                    "localhost",
                    &bearer,
                )
                .await,
            )
            .unwrap();
            assert_eq!(body["model"], alias.as_ref());
            let turns = body["messages"].as_array().unwrap();
            if let Some(preamble) = proof.fixed_system_preamble() {
                assert_eq!(turns.len(), 2);
                assert_eq!(turns[0], json!({"role":"system","content":preamble}));
            } else {
                assert_eq!(turns.len(), 1);
            }
            assert_eq!(
                turns.last().unwrap(),
                &json!({"role":"user","content":PROMPT})
            );
            wire.get_mut().write_all(START).await.unwrap();
            chunk(&mut wire, FINISH).await;
            chunk(&mut wire, DONE).await;
            wire.get_mut().write_all(b"0\r\n\r\n").await.unwrap();
        };
        let (_, events) = timeout(TEST_DEADLINE, async {
            tokio::join!(serve, collect(&chats, &id))
        })
        .await
        .unwrap();
        require_terminal(&events, &id, Kind::Done);
        let encoded = serde_json::to_string(&events).unwrap();
        assert!(
            !encoded.contains(PROMPT)
                && !encoded.contains(recognized.fixed_system_preamble().unwrap())
        );
    }
}

mod context;
#[tokio::test]
async fn response_cancel_terminal_releases_slot_before_delivery() {
    check_canceled_terminal_release(None).await;
}

#[tokio::test]
async fn measurement_cancel_terminal_releases_slot_before_delivery() {
    check_canceled_terminal_release(Some(super::ContextAction::Measure {
        prior_note: None,
        replacement_note: "preserve the prior decision".into(),
        keep_exchanges: 0,
    }))
    .await;
}

async fn check_canceled_terminal_release(context: Option<super::ContextAction>) {
    bounded(async {
        let chats = Chats::default();
        let (_service_live, ended) = watch::channel(false);
        // At Start the actual native slot is claimed. Stop before the
        // biased transport guard can poll a socket; no listener is needed.
        let grant =
            OwnedHttpGrant::new(1, "fixture-model".into(), "fixture-key".into(), ended).unwrap();
        let id = if let Some(action) = context {
            chats.begin_context(
                request(vec![
                    message(Role::User, "original decision"),
                    message(Role::Assistant, "acknowledged"),
                    message(Role::User, PROMPT),
                ]),
                grant.clone(),
                action,
            )
        } else {
            chats.begin(prompt(), grant.clone())
        }
        .unwrap()
        .request_id;
        let mut successor = None;
        let mut observed = Vec::new();
        chats
            .stream(&id, |receipt| {
                assert_eq!(receipt.request_id, id);
                match receipt.kind {
                    Kind::Start => {
                        assert_eq!(chats.cancel(&id), CancelOutcome::StopRequested);
                        assert!(chats.begin(prompt(), grant.clone()).is_err());
                    }
                    Kind::Cancelled => {
                        assert_eq!(receipt.detail, Some(HttpError::Canceled.detail()));
                        assert_eq!(chats.cancel(&id), CancelOutcome::NotActive);
                        successor = Some(chats.begin(prompt(), grant.clone()).unwrap().request_id);
                    }
                    _ => panic!("unexpected pre-I/O terminal witness envelope"),
                }
                observed.push(receipt.kind);
                true
            })
            .await
            .unwrap();
        assert_eq!(observed, [Kind::Start, Kind::Cancelled]);
        let successor = successor.unwrap();
        assert_ne!(id, successor);
        assert_eq!(chats.cancel(&id), CancelOutcome::NotActive);
        assert_eq!(
            chats.cancel(&successor),
            CancelOutcome::ReleasedBeforeStream
        );
    })
    .await;
}
