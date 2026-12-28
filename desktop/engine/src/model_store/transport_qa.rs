//! End-to-end ModelStore on real TCP/TLS and disposable native storage.
//! The only substituted boundary is the fixed public hostname's per-test
//! resolution and trust root; the production Hub and ModelStore run unchanged.
use super::{storage, *};
use rustls::{
    pki_types::{CertificateDer, PrivatePkcs8KeyDer},
    ServerConfig, ServerConnection, StreamOwned,
};
use serde_json::json;
use std::{
    fs,
    io::{Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    os::unix::fs::PermissionsExt,
    sync::mpsc::{self, Receiver, SyncSender},
    thread,
};
use ureq::{
    config::Config,
    http::Uri,
    tls::Certificate,
    unversioned::{
        resolver::{ResolvedSocketAddrs, Resolver},
        transport::NextTimeout,
    },
};

const REPO: &str = "rusty-qa/mit-tiny-model";
const REVISION: &str = "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef";
const TAG: &str = "\"pinned-fixture-revision-1\"";
const GOOD: &str = "Tiny-F32.gguf";
const BAD: &str = "Tampered-F32.gguf";
const PREFIX: usize = 32 * 1024;
const DEADLINE: Duration = Duration::from_secs(8);

// Never put a private key in a repository or artifact, even a test key. Each
// process mints a disposable one-day CA and peer in a mode-0700 TempDir.
// Nothing is installed in system trust. Only public certificates and the
// configured loopback server remain in memory after the directory drops.
struct EphemeralTls {
    ca: Vec<u8>,
    peer: ServerConfig,
}

fn ephemeral_tls() -> &'static EphemeralTls {
    static TLS: std::sync::OnceLock<EphemeralTls> = std::sync::OnceLock::new();
    TLS.get_or_init(|| {
        let dir = tempfile::Builder::new().prefix("rusty-model-tls-").tempdir().unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let path = |name: &str| dir.path().join(name);
        let openssl = |args: &[&str]| {
            let result = std::process::Command::new("/usr/bin/openssl")
                .args(args).current_dir(dir.path()).env_clear()
                .env("OPENSSL_CONF", "/dev/null")
                .stdin(std::process::Stdio::null()).output()
                .expect("the Linux transport test requires OpenSSL 3");
            assert!(result.status.success(), "OpenSSL test fixture command {} failed", args[0]);
        };
        openssl(&["req", "-new", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
            "-noenc", "-subj", "/CN=Rusty disposable test CA", "-days", "1",
            "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign",
            "-keyout", "ca.key", "-out", "ca.pem"]);
        openssl(&["req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
            "-noenc", "-subj", "/CN=loopback transport test", "-keyout", "peer.key", "-out", "peer.csr"]);
        fs::write(path("peer.ext"), "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:huggingface.co\n").unwrap();
        openssl(&["x509", "-req", "-in", "peer.csr", "-CA", "ca.pem", "-CAkey", "ca.key",
            "-set_serial", "2", "-days", "1", "-extfile", "peer.ext", "-outform", "DER", "-out", "peer.der"]);
        openssl(&["x509", "-in", "ca.pem", "-outform", "DER", "-out", "ca.der"]);
        openssl(&["pkcs8", "-topk8", "-nocrypt", "-in", "peer.key", "-outform", "DER", "-out", "peer-key.der"]);
        let peer = ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .with_safe_default_protocol_versions().unwrap().with_no_client_auth()
            .with_single_cert(vec![CertificateDer::from(fs::read(path("peer.der")).unwrap())],
                PrivatePkcs8KeyDer::from(fs::read(path("peer-key.der")).unwrap()).into())
            .unwrap();
        EphemeralTls { ca: fs::read(path("ca.der")).unwrap(), peer }
    })
}

#[derive(Clone, Debug)]
struct LoopbackOnly(SocketAddr);

impl Resolver for LoopbackOnly {
    fn resolve(
        &self,
        uri: &Uri,
        _: &Config,
        _: NextTimeout,
    ) -> std::result::Result<ResolvedSocketAddrs, ureq::Error> {
        if uri.scheme_str() != Some("https")
            || uri.authority().map(|a| a.as_str()) != Some("huggingface.co")
            || !self.0.ip().is_loopback()
        {
            return Err(ureq::Error::HostNotFound);
        }
        let mut addrs = self.empty();
        addrs.push(self.0);
        Ok(addrs)
    }
}

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend((value.len() as u64).to_le_bytes());
    out.extend(value.as_bytes());
}

// A structurally valid version-3 GGUF with one generated F32 vector and
// canonical alignment. MIT fixture data, not a runnable model or real weights.
fn gguf() -> Vec<u8> {
    const ELEMENTS: u64 = 36 * 1024;
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend(1u64.to_le_bytes()); // one tensor
    data.extend(2u64.to_le_bytes()); // two metadata fields
    string(&mut data, "general.architecture");
    data.extend(8u32.to_le_bytes()); // STRING
    string(&mut data, "llama");
    string(&mut data, "general.alignment");
    data.extend(4u32.to_le_bytes()); // UINT32
    data.extend(32u32.to_le_bytes());
    string(&mut data, "synthetic.weight");
    data.extend(1u32.to_le_bytes()); // rank
    data.extend(ELEMENTS.to_le_bytes());
    data.extend(0u32.to_le_bytes()); // GGML_TYPE_F32
    data.extend(0u64.to_le_bytes()); // offset in aligned data area
    data.resize(data.len().next_multiple_of(32) + ELEMENTS as usize * 4, 0);
    data
}

type PeerStream = StreamOwned<ServerConnection, TcpStream>;

#[derive(Debug, PartialEq, Eq)]
struct Request {
    route: String,
    range: Option<String>,
    validator: Option<String>,
}

fn request(stream: &mut PeerStream) -> Request {
    let mut data = Vec::new();
    while !data.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        stream.read_exact(&mut byte).unwrap();
        data.push(byte[0]);
        assert!(data.len() <= 4096);
    }
    let text = std::str::from_utf8(&data).unwrap();
    let mut lines = text.lines();
    let start = lines.next().unwrap();
    let route = start
        .strip_prefix("GET ")
        .and_then(|s| s.strip_suffix(" HTTP/1.1"))
        .unwrap();
    let mut found = Request {
        route: route.into(),
        range: None,
        validator: None,
    };
    let mut host = false;
    for header in lines.filter(|line| !line.is_empty()) {
        let (key, value) = header.split_once(':').unwrap();
        let value = value.trim();
        match key.to_ascii_lowercase().as_str() {
            "host" => {
                assert_eq!(value, "huggingface.co");
                host = true;
            }
            "range" => assert!(found.range.replace(value.into()).is_none()),
            "if-range" => assert!(found.validator.replace(value.into()).is_none()),
            "authorization" | "proxy-authorization" | "cookie" => {
                panic!("The public transport must not send credentials.")
            }
            _ => {}
        }
    }
    assert!(host);
    assert_eq!(stream.conn.server_name(), Some("huggingface.co"));
    found
}

fn payload(stream: &mut PeerStream, value: serde_json::Value) {
    let bytes = value.to_string();
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n", bytes.len()).unwrap();
    stream.write_all(bytes.as_bytes()).unwrap();
}

fn index(file: &str, data: &[u8]) -> serde_json::Value {
    json!({"type":"file","path":file,"size":data.len(),
           "lfs":{"oid":hub::digest(data),"size":data.len()}})
}

fn file_range(
    stream: &mut PeerStream,
    observed: &Request,
    data: &[u8],
    etag: &str,
    cancel_gate: Option<&Receiver<()>>,
) {
    let end = data.len() - 1;
    let first: usize = observed
        .range
        .as_ref()
        .unwrap()
        .strip_prefix("bytes=")
        .and_then(|value| value.split_once('-'))
        .filter(|(_, last)| last.parse::<usize>().ok() == Some(end))
        .and_then(|(first, _)| first.parse().ok())
        .unwrap();
    assert!(first <= end);
    assert_eq!(observed.validator.as_deref(), (first != 0).then_some(TAG));
    write!(stream, "HTTP/1.1 206 Partial Content\r\nConnection: close\r\nContent-Length: {}\r\nContent-Range: bytes {first}-{end}/{}\r\nETag: {etag}\r\n\r\n", data.len() - first, data.len()).unwrap();
    if let Some(cancel_gate) = cancel_gate {
        assert_eq!(first, 0);
        stream.write_all(&data[..PREFIX]).unwrap();
        stream.flush().unwrap();
        // Wait for the test to observe real partial bytes on disk, then send
        // just enough more to wake a blocked body read after explicit Cancel.
        cancel_gate.recv_timeout(DEADLINE).unwrap();
        let _ = stream.write_all(&data[PREFIX..PREFIX + 1]);
    } else if etag == TAG {
        stream.write_all(&data[first..]).unwrap();
    }
}

#[derive(Copy, Clone)]
enum Reply {
    Describe,
    Tree,
    Part,
    WrongValidator,
    Complete,
    WrongDigest,
}

fn accept_loopback(listener: &TcpListener) -> TcpStream {
    use std::io::ErrorKind;
    let until = Instant::now() + DEADLINE;
    let socket = loop {
        match listener.accept() {
            Ok((socket, address)) => {
                assert!(address.ip().is_loopback());
                break socket;
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock && Instant::now() < until => {
                thread::sleep(Duration::from_millis(2))
            }
            Err(error) => panic!("Expected loopback HTTPS request did not arrive: {error}"),
        }
    };
    socket.set_nonblocking(false).unwrap();
    socket.set_read_timeout(Some(DEADLINE)).unwrap();
    socket.set_write_timeout(Some(DEADLINE)).unwrap();
    socket
}

fn fixture_server(
    listener: TcpListener,
    replies: &[Reply],
    cancel_gate: &Receiver<()>,
) -> Vec<Request> {
    let cfg = Arc::new(ephemeral_tls().peer.clone());
    let original = gguf();
    let mut tampered = original.clone();
    *tampered.last_mut().unwrap() ^= 1;
    let mut seen = Vec::new();
    for reply in replies {
        let socket = accept_loopback(&listener);
        let mut stream = StreamOwned::new(ServerConnection::new(cfg.clone()).unwrap(), socket);
        let observed = request(&mut stream);
        match reply {
            Reply::Describe => {
                assert_eq!(observed.route, format!("/api/models/{REPO}"));
                assert!(observed.range.is_none() && observed.validator.is_none());
                payload(
                    &mut stream,
                    json!({
                        "id":REPO, "sha":REVISION, "private":false, "gated":false, "disabled":false,
                        "tags":["gguf","text-generation"], "cardData":{"license":"mit"},
                        "gguf":{"architecture":"llama","context_length":256,"total":36864}
                    }),
                );
            }
            Reply::Tree => {
                assert_eq!(
                    observed.route,
                    format!("/api/models/{REPO}/tree/{REVISION}?recursive=true")
                );
                payload(
                    &mut stream,
                    json!([index(GOOD, &original), index(BAD, &original)]),
                );
            }
            Reply::Part | Reply::WrongValidator | Reply::Complete | Reply::WrongDigest => {
                let path = if matches!(reply, Reply::WrongDigest) {
                    BAD
                } else {
                    GOOD
                };
                assert_eq!(observed.route, format!("/{REPO}/resolve/{REVISION}/{path}"));
                let validator = if matches!(reply, Reply::WrongValidator) {
                    "\"changed-object\""
                } else {
                    TAG
                };
                let data = if matches!(reply, Reply::WrongDigest) {
                    &tampered
                } else {
                    &original
                };
                file_range(
                    &mut stream,
                    &observed,
                    data,
                    validator,
                    matches!(reply, Reply::Part).then_some(cancel_gate),
                );
            }
        }
        // The intentionally cancelled/mismatched requests need not read
        // beyond their verified pause/failing response header.
        if !matches!(reply, Reply::Part | Reply::WrongValidator) {
            stream.conn.send_close_notify();
            stream.flush().unwrap();
        }
        seen.push(observed);
    }
    seen
}

fn start_server() -> (SocketAddr, SyncSender<()>, thread::JoinHandle<Vec<Request>>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    let (cancelled, cancel_gate) = mpsc::sync_channel(1);
    let worker = thread::spawn(move || {
        fixture_server(
            listener,
            &[
                Reply::Describe,
                Reply::Tree,
                Reply::Part,
                Reply::WrongValidator,
                Reply::Complete,
                Reply::WrongDigest,
            ],
            &cancel_gate,
        )
    });
    (addr, cancelled, worker)
}

fn request_for(details: &ModelDetails, filename: &str) -> DownloadReviewRequest {
    let variant = details
        .variants
        .iter()
        .find(|v| v.files[0].name == filename)
        .unwrap();
    DownloadReviewRequest {
        repo: details.repo.clone(),
        revision: details.revision.clone(),
        variant_id: variant.id.clone(),
    }
}

fn confirmed(plan: &DownloadPlan) -> DownloadRequest {
    DownloadRequest {
        review_id: plan.review_id.clone(),
        confirmed: true,
    }
}

async fn listed(store: &ModelStore) -> OwnedModelsPage {
    store
        .list_owned(OwnedModelsRequest::default())
        .await
        .unwrap()
}

#[tokio::test]
async fn real_tls_cancel_resume_publish_and_rehash_never_accepts_a_changed_artifact() {
    let owned_home = tempfile::tempdir().unwrap();
    let store = ModelStore::new(owned_home.path()).unwrap();
    let (addr, release, server) = start_server();
    assert!(store
        .inner
        .hub
        .set(hub::Hub::fixture(
            LoopbackOnly(addr),
            Some(Certificate::from_der(&ephemeral_tls().ca))
        ))
        .is_ok());
    let details = store
        .inspect(InspectRequest { repo: REPO.into() })
        .await
        .unwrap();
    assert_eq!(details.revision, REVISION);
    assert_eq!(details.license.as_deref(), Some("mit"));
    assert_eq!(details.variants.len(), 2);
    assert!(details.variants.iter().all(|v| v.downloadable));
    assert!(listed(&store).await.items.is_empty());
    let review = store
        .review_download(request_for(&details, GOOD))
        .await
        .unwrap();
    let handle = review.variant.id.handle();
    let request = confirmed(&review);
    let unauthorised = DownloadRequest {
        confirmed: false,
        review_id: review.review_id.clone(),
    };
    assert_eq!(
        store
            .download(unauthorised, |_| true)
            .await
            .unwrap_err()
            .code,
        "consent"
    );
    let part = store
        .inner
        .storage
        .stage(&handle)
        .join(storage::part_name(0));
    let worker = {
        let store = store.clone();
        tokio::spawn(async move { store.download(request, |_| true).await })
    };
    tokio::time::timeout(DEADLINE, async {
        while fs::metadata(&part).map(|file| file.len()).unwrap_or(0) < PREFIX as u64 {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("the real HTTPS partial reached disk");
    assert!(listed(&store).await.items.is_empty());
    assert!(store.cancel_download(&review.review_id).unwrap());
    release.send(()).unwrap();
    assert_eq!(
        tokio::time::timeout(DEADLINE, worker)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err()
            .code,
        "cancelled"
    );
    let retained = fs::metadata(&part).unwrap().len();
    assert!((PREFIX as u64..review.variant.bytes).contains(&retained));
    assert!(listed(&store).await.items.is_empty());
    assert!(!store.cancel_download(&review.review_id).unwrap());
    assert_eq!(
        store
            .download(confirmed(&review), |_| true)
            .await
            .unwrap_err()
            .code,
        "reviewRequired"
    );

    let review2 = store
        .review_download(request_for(&details, GOOD))
        .await
        .unwrap();
    assert_eq!(review2.resumable_bytes, retained);
    assert_ne!(review2.review_id, review.review_id);
    assert_eq!(
        store
            .download(confirmed(&review2), |_| true)
            .await
            .unwrap_err()
            .code,
        "rangeNotVerified"
    );
    assert_eq!(fs::metadata(&part).unwrap().len(), retained);
    assert!(listed(&store).await.items.is_empty());

    let review3 = store
        .review_download(request_for(&details, GOOD))
        .await
        .unwrap();
    let events = Arc::new(Mutex::new(Vec::new()));
    let capture = events.clone();
    let downloaded = store
        .download(confirmed(&review3), move |event| {
            capture.lock().unwrap().push(event);
            true
        })
        .await
        .unwrap();
    assert_eq!(downloaded.handle, handle);
    assert_eq!(downloaded.integrity, Integrity::Verified);
    {
        let results = events.lock().unwrap();
        assert!(results.iter().all(|e| e.resumed_bytes == retained));
        let done = results.last().unwrap();
        assert!(matches!(done.stage, DownloadStage::Complete));
        assert_eq!(done.bytes, review.variant.bytes);
    }
    let page = listed(&store).await;
    assert_eq!(page.items.len(), 1);
    assert!(page.next_cursor.is_none());
    assert_eq!(page.items[0].handle, handle);
    assert_eq!(page.items[0].integrity, Integrity::NotChecked);
    let verified = store.verify(handle.clone()).await.unwrap();
    assert_eq!(verified.integrity, Integrity::Verified);
    let file = store.resolve_for_runtime(&handle).unwrap();
    assert_eq!(file.entrypoint().file_name().unwrap(), GOOD);
    assert_eq!(fs::read(file.entrypoint()).unwrap(), gguf());
    assert!(file
        .entrypoint()
        .starts_with(owned_home.path().join("models-v1/owned")));
    assert_eq!(
        fs::metadata(file.entrypoint().parent().unwrap())
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    assert_eq!(
        fs::metadata(file.entrypoint())
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    drop(file);

    let bad = store
        .review_download(request_for(&details, BAD))
        .await
        .unwrap();
    let bad_handle = bad.variant.id.handle();
    assert_eq!(
        store
            .download(confirmed(&bad), |_| true)
            .await
            .unwrap_err()
            .code,
        "integrity"
    );
    assert!(store.verify(bad_handle.clone()).await.is_err());
    assert!(!store
        .inner
        .storage
        .stage(&bad_handle)
        .join(storage::part_name(0))
        .exists());
    let page = listed(&store).await;
    assert_eq!(page.items.len(), 1);
    assert_eq!(page.items[0].handle, handle);

    let observed = server.join().unwrap();
    let expected_range = format!("bytes={retained}-{}", review.variant.bytes - 1);
    for index in [3, 4] {
        assert_eq!(
            observed[index].range.as_deref(),
            Some(expected_range.as_str())
        );
        assert_eq!(observed[index].validator.as_deref(), Some(TAG));
    }
    assert_ne!(observed[2].range, observed[3].range);
    assert_eq!(observed[2].range, observed[5].range);
    assert!(observed[2].validator.is_none() && observed[5].validator.is_none());
    eprintln!("Verified over loopback TLS: {} requests, {retained} retained of {} bytes, exact resumed Range {expected_range}, only one managed publication.", observed.len(), review.variant.bytes);
}

#[tokio::test]
async fn normal_trust_rejects_the_synthetic_peer_before_http() {
    use std::io::ErrorKind;
    let home = tempfile::tempdir().unwrap();
    let model_store = ModelStore::new(home.path()).unwrap();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let local = listener.local_addr().unwrap();
    assert!(model_store
        .inner
        .hub
        .set(hub::Hub::fixture(LoopbackOnly(local), None))
        .is_ok());
    let peer = thread::spawn(move || {
        let mut socket = accept_loopback(&listener);
        let mut connection = ServerConnection::new(Arc::new(ephemeral_tls().peer.clone())).unwrap();
        while connection.is_handshaking() {
            match connection.complete_io(&mut socket) {
                Ok(_) => {}
                Err(e) => {
                    // Ureq can close the socket without forwarding the rustls
                    // alert; both represent refusal if the expected SNI already
                    // reached this same valid fixture peer and TLS never opened.
                    assert!(matches!(
                        e.kind(),
                        ErrorKind::InvalidData | ErrorKind::UnexpectedEof
                    ));
                    assert_eq!(connection.server_name(), Some("huggingface.co"));
                    assert!(connection.is_handshaking());
                    return;
                }
            }
        }
        panic!("Production trust unexpectedly accepted the synthetic loopback authority.");
    });
    assert_eq!(
        model_store
            .inspect(InspectRequest { repo: REPO.into() })
            .await
            .unwrap_err()
            .code,
        "network"
    );
    peer.join().unwrap();
    assert!(listed(&model_store).await.items.is_empty());
}
