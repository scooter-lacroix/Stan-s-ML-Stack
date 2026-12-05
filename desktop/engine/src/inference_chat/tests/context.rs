use super::*;
use crate::inference_chat::{ContextAction, NOTE_END, NOTE_TITLE};

const EARLY: &str = "earlier supplied instructions";
const LATEST: &str = "most recent user turn";
const PRIOR: &str = "a prior user-reviewed note";
const NOTE: &str = "keep plain wording and the first decision";
const REVIEWED_TOKENS: u32 = 32;

fn context_request(earliest: &str) -> ChatRequest {
    let mut request = request(vec![
        message(Role::User, earliest),
        message(Role::Assistant, "earlier assistant text"),
        message(Role::User, LATEST),
        message(Role::Assistant, "recent assistant text remains exact"),
        message(Role::User, PROMPT),
    ]);
    request.settings.max_tokens = Some(REVIEWED_TOKENS);
    request.settings.temperature = Some(0.75);
    request
}

fn reviewed_request() -> ChatRequest {
    let mut request = context_request(EARLY);
    request.messages.drain(0..2);
    request
}

fn compaction() -> ContextAction {
    ContextAction::Measure {
        prior_note: Some(PRIOR.into()),
        replacement_note: NOTE.into(),
        keep_exchanges: 1,
    }
}

impl Server {
    async fn context_props(&self, socket: &mut BufReader<TcpStream>, with_alias: bool) {
        reply_json(
            socket,
            "200 OK",
            "",
            &json!({"data": [{"id": self.alias.as_ref()}]}),
        )
        .await;
        assert!(self
            .read_request(socket, "GET /props HTTP/1.1", "application/json")
            .await
            .is_empty());
        let alias = if with_alias {
            self.alias.as_ref()
        } else {
            "other-generation"
        };
        reply_json(
            socket,
            "200 OK",
            "",
            &json!({
                "model_alias": alias,
                "default_generation_settings": {"n_ctx": 96, "params":{"n_predict": 32}},
                "model_path": UNTRUSTED,
            }),
        )
        .await;
    }
    async fn context_count(&self, socket: &mut BufReader<TcpStream>) -> Vec<u8> {
        self.read_request(
            socket,
            "POST /v1/chat/completions/input_tokens HTTP/1.1",
            "application/json",
        )
        .await
    }
}

fn assert_reviewed_payload(body: &Value, alias: &str) {
    assert_eq!(body["model"], alias);
    assert_eq!(body["n"], 1);
    assert_eq!(body["stream"], true);
    assert_eq!(body["max_tokens"], REVIEWED_TOKENS);
    assert_eq!(body["temperature"], 0.75);
    let encoded = body.to_string();
    assert!(!encoded.contains(EARLY) && !encoded.contains(PRIOR));
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(
        body["messages"][0]["content"],
        format!("{}{}{}{}", NOTE_TITLE, NOTE, NOTE_END, LATEST)
    );
    assert_eq!(
        body["messages"][1],
        json!({"role":"assistant","content":"recent assistant text remains exact"})
    );
    assert_eq!(body["messages"][2], json!({"role":"user","content":PROMPT}));
    assert_eq!(body["messages"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn context_compares_exact_payloads_without_generation_and_old_context_stays_private() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        let id = chats
            .begin_context(context_request(EARLY), grant.clone(), compaction())
            .unwrap()
            .request_id;
        assert!(chats.begin(prompt(), grant).is_err());
        let service = async {
            let mut socket = server.accept().await;
            server.context_props(&mut socket, true).await;
            let before: Value =
                serde_json::from_slice(&server.context_count(&mut socket).await).unwrap();
            assert_eq!(before["model"], server.alias.as_ref());
            assert_eq!(before["messages"][0]["role"], "user");
            assert_eq!(
                before["messages"][0]["content"],
                format!("{}{}{}{}", NOTE_TITLE, PRIOR, NOTE_END, EARLY)
            );
            assert_eq!(before["messages"].as_array().unwrap().len(), 5);
            reply_json(
                &mut socket,
                "200 OK",
                "",
                &json!({"object":"response.input_tokens","input_tokens":176}),
            )
            .await;
            let after = serde_json::from_slice(&server.context_count(&mut socket).await).unwrap();
            assert_reviewed_payload(&after, &server.alias);
            reply_json(
                &mut socket,
                "200 OK",
                "",
                &json!({"object":"response.input_tokens","input_tokens":59}),
            )
            .await;
            closed(&mut socket).await;
        };
        let ((), events) = tokio::join!(service, collect(&chats, &id));
        require_terminal(&events, &id, Kind::Measured);
        let terminal = serde_json::to_value(events.last().unwrap()).unwrap();
        let receipt = &terminal["measurement"];
        assert_eq!(receipt["inputBefore"], 176);
        assert_eq!(receipt["inputAfter"], 59);
        assert_eq!(receipt["contextTokens"], 96);
        assert_eq!(receipt["responseTokens"], REVIEWED_TOKENS);
        assert_eq!(receipt["fits"], true);
        assert_eq!(
            receipt["framedNoteBytes"],
            NOTE_TITLE.len() + NOTE_END.len() + NOTE.len()
        );
        assert!(receipt["bytesAfter"].as_u64() < receipt["bytesBefore"].as_u64());
        no_public_diagnostics(&events, &server);
        assert!(!terminal.to_string().contains(NOTE));
        no_connection(&server.listener.into_std().unwrap());
    })
    .await;
}

#[tokio::test]
async fn context_oversize_original_is_never_sent_or_mislabeled_as_token_savings() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        for earliest in [
            "a".repeat(MAX_INPUT_BYTES),
            "\0".repeat(MAX_INPUT_BYTES / 2),
        ] {
            let id = chats
                .begin_context(context_request(&earliest), grant.clone(), compaction())
                .unwrap()
                .request_id;
            let service = async {
                let mut socket = server.accept().await;
                server.context_props(&mut socket, true).await;
                let after =
                    serde_json::from_slice(&server.context_count(&mut socket).await).unwrap();
                assert_reviewed_payload(&after, &server.alias);
                reply_json(
                    &mut socket,
                    "200 OK",
                    "",
                    &json!({"object":"response.input_tokens","input_tokens":39}),
                )
                .await;
                closed(&mut socket).await;
            };
            let ((), events) = tokio::join!(service, collect(&chats, &id));
            require_terminal(&events, &id, Kind::Measured);
            let receipt =
                serde_json::to_value(events.last().unwrap()).unwrap()["measurement"].clone();
            assert_eq!(receipt["inputBefore"], Value::Null);
            assert_eq!(receipt["inputAfter"], 39);
            assert!(receipt["bytesAfter"].as_u64() < receipt["bytesBefore"].as_u64());
            assert_eq!(receipt["fits"], true);
        }
        no_connection(&server.listener.into_std().unwrap());
    })
    .await;
}

#[tokio::test]
async fn context_recounts_exact_bytes_at_send_and_refuses_unqualified_or_nonfitting_context() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        for fixture in ["wrongAlias", "malformedTokens", "full", "fit"] {
            let id = chats
                .begin_context(
                    reviewed_request(),
                    grant.clone(),
                    ContextAction::SendReviewed { note: NOTE.into() },
                )
                .unwrap()
                .request_id;
            let service = async {
                let mut socket = server.accept().await;
                server
                    .context_props(&mut socket, fixture != "wrongAlias")
                    .await;
                if fixture == "wrongAlias" {
                    closed(&mut socket).await;
                    return;
                }
                let exact = server.context_count(&mut socket).await;
                assert_reviewed_payload(&serde_json::from_slice(&exact).unwrap(), &server.alias);
                let response = match fixture {
                    "malformedTokens" => json!({"object":"completion","input_tokens":1}),
                    "full" => json!({"object":"response.input_tokens","input_tokens":64}),
                    "fit" => json!({"object":"response.input_tokens","input_tokens":63}),
                    _ => unreachable!(),
                };
                reply_json(&mut socket, "200 OK", "", &response).await;
                if fixture == "fit" {
                    let generation = server
                        .read_request(
                            &mut socket,
                            "POST /v1/chat/completions HTTP/1.1",
                            "text/event-stream",
                        )
                        .await;
                    assert_eq!(generation, exact);
                    socket.get_mut().write_all(START).await.unwrap();
                    chunk(&mut socket, FINISH).await;
                    chunk(&mut socket, DONE).await;
                }
                closed(&mut socket).await;
            };
            let ((), events) = tokio::join!(service, collect(&chats, &id));
            match fixture {
                "wrongAlias" => assert_eq!(
                    require_terminal(&events, &id, Kind::Failed),
                    Some(HttpError::WrongService.detail())
                ),
                "malformedTokens" => assert_eq!(
                    require_terminal(&events, &id, Kind::Failed),
                    Some(HttpError::Protocol.detail())
                ),
                "full" => assert_eq!(
                    require_terminal(&events, &id, Kind::ContextRefused),
                    Some(HttpError::ContextTooLarge.detail())
                ),
                "fit" => {
                    require_terminal(&events, &id, Kind::Done);
                }
                _ => unreachable!(),
            }
            assert!(events.iter().all(|event| event.measurement.is_none()));
            no_public_diagnostics(&events, &server);
        }
        no_connection(&server.listener.into_std().unwrap());
    })
    .await;
}

#[tokio::test]
async fn context_cancellation_during_count_closes_owned_session_and_never_emits_a_proposal() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        let id = chats
            .begin_context(context_request(EARLY), grant.clone(), compaction())
            .unwrap()
            .request_id;
        let service = async {
            let mut socket = server.accept().await;
            server.context_props(&mut socket, true).await;
            assert!(!server.context_count(&mut socket).await.is_empty());
            // Deliberately no count response. Cancellation closes this socket.
            assert_eq!(chats.cancel(&id), CancelOutcome::StopRequested);
            closed(&mut socket).await;
        };
        let ((), events) = tokio::join!(service, collect(&chats, &id));
        require_terminal(&events, &id, Kind::Cancelled);
        assert!(events.iter().all(|event| event.measurement.is_none()));
        let next = chats
            .begin_context(context_request(EARLY), grant, compaction())
            .unwrap()
            .request_id;
        assert_eq!(chats.cancel(&id), CancelOutcome::NotActive);
        assert_eq!(chats.cancel(&next), CancelOutcome::ReleasedBeforeStream);
        no_connection(&server.listener.into_std().unwrap());
    })
    .await;
}

#[tokio::test]
async fn context_can_replace_the_only_complete_exchange_without_inventing_a_turn() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        let original = request(vec![
            message(Role::User, EARLY),
            message(Role::Assistant, "explanation"),
            message(Role::User, PROMPT),
        ]);
        let action = ContextAction::Measure {
            prior_note: None,
            replacement_note: NOTE.into(),
            keep_exchanges: 0,
        };
        let id = chats
            .begin_context(original, grant, action)
            .unwrap()
            .request_id;
        let service = async {
            let mut socket = server.accept().await;
            server.context_props(&mut socket, true).await;
            let before: Value =
                serde_json::from_slice(&server.context_count(&mut socket).await).unwrap();
            assert_eq!(before["messages"].as_array().unwrap().len(), 3);
            reply_json(
                &mut socket,
                "200 OK",
                "",
                &json!({"object":"response.input_tokens","input_tokens":349}),
            )
            .await;
            let after: Value =
                serde_json::from_slice(&server.context_count(&mut socket).await).unwrap();
            assert_eq!(
                after["messages"],
                json!([{"role":"user","content":format!("{NOTE_TITLE}{NOTE}{NOTE_END}{PROMPT}")}])
            );
            reply_json(
                &mut socket,
                "200 OK",
                "",
                &json!({"object":"response.input_tokens","input_tokens":12}),
            )
            .await;
            closed(&mut socket).await;
        };
        let ((), events) = tokio::join!(service, collect(&chats, &id));
        require_terminal(&events, &id, Kind::Measured);
        assert_eq!(
            serde_json::to_value(events.last().unwrap()).unwrap()["measurement"]["fits"],
            false
        );
        no_connection(&server.listener.into_std().unwrap());
    })
    .await;
}

#[tokio::test]
async fn context_ordinary_desktop_send_counts_exact_bytes_and_never_generates_on_refusal() {
    bounded(async {
        let chats = Chats::default();
        let (server, grant, _ended) = Server::bind().await;
        for (requested, count, kind, why) in [
            (
                None,
                63,
                Kind::ContextRefused,
                Some(HttpError::ContextTooLarge),
            ),
            (
                Some(32),
                64,
                Kind::ContextRefused,
                Some(HttpError::ContextTooLarge),
            ),
            (Some(32), 0, Kind::Failed, Some(HttpError::Protocol)),
            (Some(32), 63, Kind::Done, None),
        ] {
            let mut request = prompt();
            request.settings.max_tokens = requested;
            let id = chats.begin(request, grant.clone()).unwrap().request_id;
            let service = async {
                let mut socket = server.accept().await;
                server.context_props(&mut socket, true).await;
                let count_input = server.context_count(&mut socket).await;
                let payload: Value = serde_json::from_slice(&count_input).unwrap();
                assert_eq!(payload["model"], server.alias.as_ref());
                assert_eq!(
                    payload["messages"],
                    json!([{"role":"user","content":PROMPT}])
                );
                assert_eq!(payload["max_tokens"], requested.unwrap_or(512));
                reply_json(
                    &mut socket,
                    "200 OK",
                    "",
                    &json!({"object":"response.input_tokens","input_tokens":count}),
                )
                .await;
                if kind == Kind::Done {
                    let sent = server
                        .read_request(
                            &mut socket,
                            "POST /v1/chat/completions HTTP/1.1",
                            "text/event-stream",
                        )
                        .await;
                    assert_eq!(sent, count_input);
                    socket.get_mut().write_all(START).await.unwrap();
                    chunk(&mut socket, FINISH).await;
                    chunk(&mut socket, DONE).await;
                }
                closed(&mut socket).await;
            };
            let ((), events) = tokio::join!(service, collect(&chats, &id));
            assert_eq!(
                require_terminal(&events, &id, kind),
                why.map(HttpError::detail)
            );
            no_public_diagnostics(&events, &server);
            assert!(events.iter().all(|value| value.measurement.is_none()));
        }
        no_connection(&server.listener.into_std().unwrap());
    })
    .await;
}

#[tokio::test]
async fn context_ordinary_desktop_stop_or_cancel_during_count_does_not_admit_sse() {
    bounded(async {
        for stop_service in [false, true] {
            let chats = Chats::default();
            let (server, grant, ended) = Server::bind().await;
            let mut request = prompt();
            request.settings.max_tokens = Some(32);
            let id = chats.begin(request, grant).unwrap().request_id;
            let service = async {
                let mut socket = server.accept().await;
                server.context_props(&mut socket, true).await;
                assert!(!server.context_count(&mut socket).await.is_empty());
                if stop_service {
                    ended.send_replace(true);
                } else {
                    assert_eq!(chats.cancel(&id), CancelOutcome::StopRequested);
                }
                // No successor POST may arrive on this connection, even
                // while the local server itself has not closed it.
                closed(&mut socket).await;
            };
            let ((), events) = tokio::join!(service, collect(&chats, &id));
            let (kind, why) = if stop_service {
                (Kind::Failed, HttpError::Stopped)
            } else {
                (Kind::Cancelled, HttpError::Canceled)
            };
            assert_eq!(require_terminal(&events, &id, kind), Some(why.detail()));
            assert!(events.iter().all(|event| event.measurement.is_none()));
            no_connection(&server.listener.into_std().unwrap());
        }
    })
    .await;
}
