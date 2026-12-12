use super::*;
use crate::inference_http::{JsonEndpoint, OwnedHttpGrant, OwnedTransport, SseEnd, SseEndpoint};
use std::{
    fs::Permissions,
    io::{BufRead, BufReader, Read, Write},
    os::{
        fd::FromRawFd,
        unix::{fs::PermissionsExt, net::UnixListener},
    },
    path::Path,
    time::Duration,
};
use tokio::{
    process::{Child, Command},
    sync::watch,
    time::{sleep, timeout, Instant},
};

const KEY: &str = "fixture-private-session";
const ALIAS: &str = "verified-fixture";
const PROMPT: &str = "owned synthetic tensor fixture";
const NAME: &str = "inference_http::peer::tests::private_socket_child";

fn request(
    socket: &mut BufReader<std::os::unix::net::UnixStream>,
    method: &str,
    authenticated: bool,
) {
    let mut line = String::new();
    socket.read_line(&mut line).unwrap();
    assert_eq!(line.trim_end(), method);
    let mut key = false;
    let mut host = false;
    let mut body = 0;
    for _ in 0..16 {
        line.clear();
        assert_ne!(socket.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        let (field, value) = line.trim_end().split_once(':').unwrap();
        match field {
            "authorization" => {
                assert!(!key && value.trim() == format!("Bearer {KEY}"));
                key = true;
            }
            "host" => {
                assert!(!host && value.trim() == "localhost");
                host = true;
            }
            "content-length" => {
                body = value.trim().parse().unwrap();
                assert!(body <= 1024);
            }
            _ => {}
        }
    }
    assert!(host && authenticated == key);
    if body > 0 {
        let mut bytes = vec![0; body];
        socket.read_exact(&mut bytes).unwrap();
        let posted: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(posted["prompt"], PROMPT);
    }
}

fn response(
    socket: &mut BufReader<std::os::unix::net::UnixStream>,
    status: &str,
    media: &str,
    body: &str,
) {
    let output = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {media}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    socket.get_mut().write_all(output.as_bytes()).unwrap();
}

#[test]
#[ignore = "run only as the managed fixture child in these tests"]
fn private_socket_child() {
    let mode = std::env::var("QA_PRIVATE_UNIX_MODE").unwrap();
    let socket = std::env::var_os("QA_PRIVATE_UNIX_PATH").unwrap();
    let listener = UnixListener::bind(socket).unwrap();
    let (client, _) = listener.accept().unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(4)))
        .unwrap();
    client
        .set_write_timeout(Some(Duration::from_secs(4)))
        .unwrap();
    let mut client = BufReader::new(client);
    if mode == "unrelated" {
        // This fixture is our disposable unrelated peer. A privilege or
        // credential error must be handled before *any* request bytes.
        assert_eq!(client.read(&mut [0; 1]).unwrap(), 0);
        return;
    }
    let readiness = ["ready", "wrong-model", "unprotected"].contains(&mode.as_str());
    if readiness {
        request(&mut client, "GET /v1/health HTTP/1.1", false);
        response(
            &mut client,
            "200 OK",
            "application/json",
            r#"{"status":"ok"}"#,
        );
    }
    request(&mut client, "GET /v1/models HTTP/1.1", true);
    let alias = if mode == "wrong-model" {
        "other-fixture"
    } else {
        ALIAS
    };
    response(
        &mut client,
        "200 OK",
        "application/json",
        &format!(r#"{{"data":[{{"id":"{alias}"}}]}}"#),
    );
    if mode == "wrong-model" {
        assert_eq!(client.read(&mut [0; 1]).unwrap(), 0);
        return;
    }
    if readiness {
        request(&mut client, "GET /props HTTP/1.1", false);
        let status = if mode == "unprotected" {
            "200 OK"
        } else {
            "401 Unauthorized"
        };
        response(&mut client, status, "application/json", "{}");
        if mode == "unprotected" {
            assert_eq!(client.read(&mut [0; 1]).unwrap(), 0);
            return;
        }
        request(&mut client, "GET /props HTTP/1.1", true);
        response(&mut client, "200 OK", "application/json", "{}");
    } else if mode == "tune" {
        request(&mut client, "POST /tokenize HTTP/1.1", true);
        response(
            &mut client,
            "200 OK",
            "application/json",
            r#"{"tokens":[1]}"#,
        );
        request(&mut client, "POST /completion HTTP/1.1", true);
        response(
            &mut client,
            "200 OK",
            "text/event-stream",
            "data: fixture\r\n\r\ndata: [DONE]\r\n\r\n",
        );
    } else {
        assert_eq!(mode, "chat");
        request(&mut client, "POST /v1/chat/completions HTTP/1.1", true);
        response(
            &mut client,
            "200 OK",
            "text/event-stream",
            "data: fixture\r\n\r\ndata: [DONE]\r\n\r\n",
        );
    }
    // The process must remain a live owned PID until the caller has consumed
    // the response. EOF is the transport's explicit teardown witness.
    assert_eq!(client.read(&mut [0; 1]).unwrap(), 0);
}

fn spawn(path: &Path, mode: &str) -> Child {
    Command::new(std::env::current_exe().unwrap())
        .env_clear()
        .env("QA_PRIVATE_UNIX_PATH", path)
        .env("QA_PRIVATE_UNIX_MODE", mode)
        .args(["--ignored", "--exact", NAME])
        .kill_on_drop(true)
        .spawn()
        .unwrap()
}

fn root() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("rusty-owned-peer-fixture-")
        .permissions(Permissions::from_mode(0o700))
        .tempdir_in("/tmp")
        .unwrap()
}

fn peer(child: &Child, path: PathBuf) -> Peer {
    for_pid(child.id().unwrap() as i32, path)
}

fn for_pid(pid: i32, path: PathBuf) -> Peer {
    // SAFETY: obtain a pidfd only for this process or the owned fixture child.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    assert!(fd >= 0);
    // SAFETY: successful pidfd_open returned one unique owned descriptor.
    let fd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
    let exit = unsafe { AsyncFd::register_with_interest(fd, tokio::io::Interest::READABLE) };
    Peer::new(path, pid, Arc::new(exit.unwrap()))
}

async fn listening(path: &Path, child: &mut Child) {
    while !path.exists() {
        assert!(
            child.try_wait().unwrap().is_none(),
            "owned fixture exited before binding its ordinary AF_UNIX path; check native socket support"
        );
        sleep(Duration::from_millis(5)).await;
    }
}

async fn bounded<T>(f: impl std::future::Future<Output = T>) -> T {
    timeout(Duration::from_secs(8), f)
        .await
        .expect("owned Unix peer fixture stalled")
}

#[tokio::test]
async fn readiness_requires_private_api_and_exact_model_in_one_owned_connection() {
    bounded(async {
        for (mode, expected) in [
            ("ready", Ok(crate::inference_http::ReadyProbe::Ready(None))),
            ("wrong-model", Err(HttpError::WrongService)),
            ("unprotected", Err(HttpError::Unprotected)),
        ] {
            let root = root();
            let socket = root.path().join("api.sock");
            let mut child = spawn(&socket, mode);
            let peer = peer(&child, socket.clone());
            listening(&socket, &mut child).await;
            let (_end, ended) = watch::channel(false);
            let (_cancel, mut stop) = watch::channel(false);
            let grant = OwnedHttpGrant::new_unix(peer, ALIAS.into(), KEY.into(), ended).unwrap();
            assert_eq!(
                OwnedTransport::check_ready(
                    &grant,
                    &mut stop,
                    Instant::now() + Duration::from_secs(3)
                )
                .await,
                expected,
            );
            assert!(child.wait().await.unwrap().success());
            assert!(matches!(
                OwnedTransport::connect(&grant, &mut stop, Instant::now() + Duration::from_secs(1))
                    .await,
                Err(HttpError::Stopped)
            ));
        }
    })
    .await;
}

#[tokio::test]
async fn unrelated_private_listener_receives_zero_bytes_for_both_entrypoints() {
    bounded(async {
        for readiness in [false, true] {
            let root = root();
            let expected_socket = root.path().join("expected.sock");
            let wrong_socket = root.path().join("other.sock");
            let mut expected = spawn(&expected_socket, "ready");
            let mut other = spawn(&wrong_socket, "unrelated");
            listening(&wrong_socket, &mut other).await;
            let (_end, ended) = watch::channel(false);
            let (_cancel, mut stop) = watch::channel(false);
            let grant = OwnedHttpGrant::new_unix(
                peer(&expected, wrong_socket),
                ALIAS.into(),
                KEY.into(),
                ended,
            )
            .unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            if readiness {
                assert_eq!(
                    OwnedTransport::check_ready(&grant, &mut stop, deadline).await,
                    Err(HttpError::WrongService)
                );
            } else {
                assert!(matches!(
                    OwnedTransport::connect(&grant, &mut stop, deadline).await,
                    Err(HttpError::WrongService)
                ));
            }
            assert!(
                other.wait().await.unwrap().success(),
                "unrelated peer saw no HTTP"
            );
            expected.kill().await.unwrap();
        }
    })
    .await;
}

#[tokio::test]
async fn chat_and_tuning_keep_the_exact_owned_peer_after_authentication() {
    bounded(async {
        for (mode, endpoint) in [
            ("chat", SseEndpoint::ChatCompletion),
            ("tune", SseEndpoint::Completion),
        ] {
            let root = root();
            let socket = root.path().join("api.sock");
            let mut child = spawn(&socket, mode);
            let peer = peer(&child, socket.clone());
            listening(&socket, &mut child).await;
            let (_end, ended) = watch::channel(false);
            let (_cancel, mut stop) = watch::channel(false);
            let grant = OwnedHttpGrant::new_unix(peer, ALIAS.into(), KEY.into(), ended).unwrap();
            let deadline = Instant::now() + Duration::from_secs(3);
            let mut transport = OwnedTransport::connect(&grant, &mut stop, deadline)
                .await
                .unwrap();
            let posted = serde_json::to_vec(&serde_json::json!({"prompt":PROMPT})).unwrap();
            if mode == "tune" {
                assert_eq!(
                    transport
                        .post_json(
                            JsonEndpoint::Tokenize,
                            posted.clone(),
                            1024,
                            &mut stop,
                            deadline
                        )
                        .await
                        .unwrap(),
                    serde_json::json!({"tokens":[1]})
                );
            }
            let mut observed = false;
            assert_eq!(
                transport
                    .post_sse(endpoint, posted, &mut stop, deadline, |data, _| {
                        assert_eq!(data, b"fixture");
                        observed = true;
                        Ok(())
                    })
                    .await
                    .unwrap(),
                SseEnd::Done
            );
            assert!(observed);
            drop(transport);
            assert!(child.wait().await.unwrap().success());
        }
    })
    .await;
}

// An unnamed local socketpair can exercise the same kernel credential check
// even on hosts that do not permit binding a named UNIX socket. It cannot
// qualify named listeners, the launcher, or real server readiness.
#[tokio::test]
async fn kernel_socketpair_proves_credentials_and_rejects_wrong_owner_before_http() {
    use hyper::{header, Method, Request};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    bounded(async {
        let (client, mut server) = UnixStream::pair().unwrap();
        let mut other = Command::new("/bin/sleep")
            .arg("8")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let false_owner = peer(&other, PathBuf::new());
        assert!(matches!(
            false_owner.wire(client).await,
            Err(HttpError::WrongService)
        ));
        assert_eq!(server.read(&mut [0; 1]).await.unwrap(), 0);
        other.kill().await.unwrap();

        let (client, mut server) = UnixStream::pair().unwrap();
        let true_owner = for_pid(std::process::id() as i32, PathBuf::new());
        let mut wire = true_owner.wire(client).await.unwrap();
        let local = async {
            let mut buffer = [0u8; 2048];
            let n = server.read(&mut buffer).await.unwrap();
            let observed = std::str::from_utf8(&buffer[..n]).unwrap();
            assert!(observed.starts_with("GET /v1/models HTTP/1.1\r\n"));
            assert!(observed.contains("authorization: Bearer fixture-private-session"));
            server
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                .await
                .unwrap();
        };
        let client = async {
            let http = Request::builder()
                .method(Method::GET)
                .uri("/v1/models")
                .header(header::HOST, wire.host.clone())
                .header(header::AUTHORIZATION, format!("Bearer {KEY}"))
                .body(http_body_util::Full::new(bytes::Bytes::new()))
                .unwrap();
            assert_eq!(wire.sender.send_request(http).await.unwrap().status(), 200);
            wire.driver.abort();
        };
        tokio::join!(local, client);
    })
    .await;
}

#[tokio::test]
async fn kernel_peak_rss_only_from_the_live_owned_child() {
    use std::process::Stdio;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
    bounded(async {
        let mut child = Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut input = child.stdin.take().unwrap();
        input.write_all(b"ready\n").await.unwrap();
        let mut ready = String::new();
        tokio::io::BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut ready)
            .await
            .unwrap();
        assert_eq!(ready, "ready\n");
        let (end, ended) = watch::channel(false);
        let grant = OwnedHttpGrant::new_unix(
            peer(&child, PathBuf::new()),
            ALIAS.into(),
            KEY.into(),
            ended,
        )
        .unwrap();
        let bytes = grant
            .process_peak_rss()
            .await
            .expect("live owned process has Linux VmHWM");
        assert!(bytes > 0 && bytes % 1024 == 0);
        end.send_replace(true);
        assert_eq!(grant.process_peak_rss().await, None);
        end.send_replace(false);
        drop(input);
        assert!(child.wait().await.unwrap().success());
        assert_eq!(
            grant.process_peak_rss().await,
            None,
            "never follow a retired PID"
        );
    })
    .await;
}
