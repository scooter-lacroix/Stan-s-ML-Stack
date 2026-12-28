//! Finite HTTP/1.1 subset: no proxy, keepalive, upgrades or transfer coding.
use super::{Endpoint, LocalServeError, LocalServeProtocols};
use crate::{
    inference_chat::{
        ChatCompletionsError, ChatCompletionsReply, MessagesError, MessagesReply, ResponsesError,
        ResponsesReply, MAX_MESSAGES_BODY, MESSAGES_VERSION,
    },
    inference_http::HttpError,
};
use serde::Serialize;
use serde_json::json;
use std::{future::Future, time::Duration};
use subtle::ConstantTimeEq;
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    time::timeout,
};
use zeroize::Zeroizing;

#[derive(Serialize)]
#[serde(untagged)]
pub(super) enum Answer {
    Messages(MessagesReply),
    Chat(ChatCompletionsReply),
    Responses(ResponsesReply),
}
pub(super) enum Error {
    Messages(MessagesError),
    Chat(ChatCompletionsError),
    Responses(ResponsesError),
}

const MAX_HEADER: usize = 8 * 1024;
const KEY_PREFIX: &[u8] = b"rs-local-";
const KEY_SIZE: usize = KEY_PREFIX.len() + 64;

pub(super) struct Secret(Zeroizing<[u8; KEY_SIZE]>);

impl Secret {
    pub(super) fn new() -> Result<Self, LocalServeError> {
        let mut entropy = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut entropy[..]).map_err(|_| LocalServeError::Unavailable)?;
        let mut key = Zeroizing::new([0u8; KEY_SIZE]);
        key[..KEY_PREFIX.len()].copy_from_slice(KEY_PREFIX);
        let hex = b"0123456789abcdef";
        let (pairs, _) = key[KEY_PREFIX.len()..].as_chunks_mut::<2>();
        for (byte, pair) in entropy.iter().copied().zip(pairs) {
            pair[0] = hex[usize::from(byte >> 4)];
            pair[1] = hex[usize::from(byte & 15)];
        }
        Ok(Self(key))
    }

    pub(super) fn matches(&self, candidate: &[u8]) -> bool {
        let Ok(candidate) = <&[u8; KEY_SIZE]>::try_from(candidate) else {
            return false;
        };
        bool::from(self.0.as_slice().ct_eq(candidate))
    }

    pub(super) fn reveal(&self) -> String {
        String::from_utf8(self.0.to_vec()).expect("native key contains only fixed ASCII")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Disposition {
    Continue,
    Retire,
}

#[derive(Debug, Eq, PartialEq)]
enum Refusal {
    Malformed,
    Forbidden,
    Unauthorized,
    NotFound,
    Method,
    TooLarge,
    MediaType,
    UnsupportedVersion,
    BadInput,
    WrongModel,
    Busy,
    Refused,
    TooSlow,
    Unavailable,
}

impl Refusal {
    fn envelope(&self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Malformed => (
                "400 Bad Request",
                "invalid_request_error",
                "Invalid local HTTP request.",
            ),
            Self::Forbidden => (
                "403 Forbidden",
                "permission_error",
                "Local Serve does not accept browser origins or proxy routing.",
            ),
            Self::Unauthorized => (
                "401 Unauthorized",
                "authentication_error",
                "A valid key for the active local session is required.",
            ),
            Self::NotFound => (
                "404 Not Found",
                "not_found_error",
                "This local route is not available.",
            ),
            Self::Method => (
                "405 Method Not Allowed",
                "invalid_request_error",
                "Use POST /v1/messages.",
            ),
            Self::TooLarge => (
                "413 Content Too Large",
                "request_too_large",
                "The local request exceeded its size limit.",
            ),
            Self::MediaType => (
                "415 Unsupported Media Type",
                "invalid_request_error",
                "Use a JSON request body.",
            ),
            Self::UnsupportedVersion => (
                "400 Bad Request",
                "invalid_request_error",
                "This local endpoint supports Anthropic version 2023-06-01 without beta features.",
            ),
            Self::BadInput => (
                "400 Bad Request",
                "invalid_request_error",
                "Use the supported nonstreaming text Messages fields.",
            ),
            Self::WrongModel => (
                "404 Not Found",
                "not_found_error",
                "Use model rusty-stack for the reviewed local service.",
            ),
            Self::Busy => (
                "429 Too Many Requests",
                "rate_limit_error",
                "The exact local worker is already in use.",
            ),
            Self::Refused => (
                "400 Bad Request",
                "invalid_request_error",
                "The local worker refused this text request or its requested context.",
            ),
            Self::TooSlow => (
                "408 Request Timeout",
                "invalid_request_error",
                "The local request did not arrive before its deadline.",
            ),
            Self::Unavailable => (
                "503 Service Unavailable",
                "api_error",
                "The reviewed local worker is not available for this request.",
            ),
        }
    }
}

impl Refusal {
    fn json(&self, api: Option<Endpoint>) -> (&'static str, Vec<u8>) {
        let (status, kind, text) = self.envelope();
        if !matches!(api, Some(Endpoint::ChatCompletions | Endpoint::Responses)) {
            return (
                status,
                json!({"type":"error","error":{"type":kind,"message":text}})
                    .to_string()
                    .into_bytes(),
            );
        }
        let (kind, code, param, message): (&str, &str, Option<&str>, &str) = match self {
            Self::WrongModel => (
                "invalid_request_error",
                "model_not_found",
                Some("model"),
                text,
            ),
            Self::Unauthorized => ("invalid_request_error", "invalid_api_key", None, text),
            Self::Forbidden => ("permission_error", "forbidden", None, text),
            Self::NotFound => (
                "invalid_request_error",
                "route_not_found",
                None,
                "This route was not selected for this local session.",
            ),
            Self::Method => (
                "invalid_request_error",
                "method_not_allowed",
                None,
                if api == Some(Endpoint::Responses) {
                    "Use POST /v1/responses."
                } else {
                    "Use POST /v1/chat/completions."
                },
            ),
            Self::BadInput | Self::UnsupportedVersion => (
                "invalid_request_error",
                "unsupported_request",
                None,
                if api == Some(Endpoint::Responses) {
                    "Use a single text input with store:false for this stateless Responses endpoint."
                } else {
                    "Use the supported nonstreaming text Chat Completions request."
                },
            ),
            Self::Busy => ("rate_limit_error", "rate_limit_exceeded", None, text),
            Self::Unavailable => ("server_error", "service_unavailable", None, text),
            Self::Refused => ("invalid_request_error", "request_refused", None, text),
            Self::Malformed | Self::TooLarge | Self::MediaType | Self::TooSlow => {
                ("invalid_request_error", "invalid_request", None, text)
            }
        };
        (
            status,
            json!({"error":{"message":message,"type":kind,"param":param,"code":code}})
                .to_string()
                .into_bytes(),
        )
    }
}

fn translated(error: Error) -> (Refusal, Disposition) {
    match error {
        Error::Messages(error) => translated_messages(error),
        Error::Chat(chat) => translated_chat(chat),
        Error::Responses(error) => translated_responses(error),
    }
}

fn translated_chat(chat: ChatCompletionsError) -> (Refusal, Disposition) {
    use ChatCompletionsError::*;
    let refusal = match chat {
        CompletionUnconfirmed(_) => return (Refusal::Unavailable, Disposition::Retire),
        UnsupportedRequest | InvalidRequest => Refusal::BadInput,
        WrongModel => Refusal::WrongModel,
        Runtime(HttpError::ContextTooLarge | HttpError::Refused) => Refusal::Refused,
        Runtime(_) => Refusal::Unavailable,
    };
    (refusal, Disposition::Continue)
}

fn translated_responses(error: ResponsesError) -> (Refusal, Disposition) {
    use ResponsesError::*;
    let refusal = match error {
        CompletionUnconfirmed(_) => return (Refusal::Unavailable, Disposition::Retire),
        UnsupportedRequest | InvalidRequest => Refusal::BadInput,
        WrongModel => Refusal::WrongModel,
        Runtime(HttpError::ContextTooLarge | HttpError::Refused) => Refusal::Refused,
        Runtime(_) => Refusal::Unavailable,
    };
    (refusal, Disposition::Continue)
}

fn translated_messages(error: MessagesError) -> (Refusal, Disposition) {
    use MessagesError::*;
    let refusal = match error {
        CompletionUnconfirmed(_) => return (Refusal::Unavailable, Disposition::Retire),
        UnsupportedVersion => Refusal::UnsupportedVersion,
        UnsupportedRequest | InvalidRequest => Refusal::BadInput,
        WrongModel => Refusal::WrongModel,
        Busy => Refusal::Busy,
        Runtime(HttpError::ContextTooLarge | HttpError::Refused) => Refusal::Refused,
        Runtime(_) => Refusal::Unavailable,
    };
    (refusal, Disposition::Continue)
}

fn once<'a>(headers: &[httparse::Header<'a>], name: &str) -> Result<Option<&'a [u8]>, Refusal> {
    let mut values = headers.iter().filter(|h| h.name.eq_ignore_ascii_case(name));
    let result = values.next().map(|h| h.value);
    if values.next().is_some() {
        return Err(Refusal::Malformed);
    }
    Ok(result)
}

fn content_length(value: Option<&[u8]>) -> Result<usize, Refusal> {
    let value = value.ok_or(Refusal::Malformed)?;
    if value.is_empty() || !value.iter().all(u8::is_ascii_digit) {
        return Err(Refusal::Malformed);
    }
    let count = value.iter().try_fold(0usize, |n, &digit| {
        n.checked_mul(10)?.checked_add(usize::from(digit - b'0'))
    });
    match count {
        Some(0) => Err(Refusal::Malformed),
        Some(n) if n <= MAX_MESSAGES_BODY => Ok(n),
        _ => Err(Refusal::TooLarge),
    }
}

fn checked_head(
    bytes: &[u8],
    host: &[u8],
    authorize: &impl Fn(&[u8]) -> bool,
    reviewed: LocalServeProtocols,
    observed: &mut Option<Endpoint>,
) -> Result<Option<(usize, usize)>, Refusal> {
    let mut headers = [httparse::EMPTY_HEADER; 32];
    let mut req = httparse::Request::new(&mut headers);
    let head = match req.parse(bytes).map_err(|_| Refusal::Malformed)? {
        httparse::Status::Partial => return Ok(None),
        httparse::Status::Complete(n) => n,
    };
    *observed = Endpoint::from_path(req.path);
    if req.version != Some(1)
        || !bytes[..head].ends_with(b"\r\n\r\n")
        || bytes[..head]
            .iter()
            .enumerate()
            .any(|(at, &byte)| byte == b'\n' && (at == 0 || bytes[at - 1] != b'\r'))
    {
        return Err(Refusal::Malformed);
    }
    if once(req.headers, "host")? != Some(host)
        || req.headers.iter().any(|header| {
            [
                "origin",
                "forwarded",
                "x-forwarded-for",
                "x-forwarded-host",
                "x-forwarded-proto",
            ]
            .iter()
            .any(|name| header.name.eq_ignore_ascii_case(name))
        })
    {
        return Err(Refusal::Forbidden);
    }
    // Choose the authentication scheme by exact requested route. Never forward
    // client credentials, combine schemes, or use a query parameter for a key.
    let api_key = once(req.headers, "x-api-key")?;
    let auth = once(req.headers, "authorization")?;
    let api = (*observed).ok_or(Refusal::NotFound)?;
    let credential = match api {
        Endpoint::Messages if auth.is_none() => api_key,
        Endpoint::ChatCompletions | Endpoint::Responses if api_key.is_none() => {
            auth.and_then(|v| {
                let (scheme, key) = v.split_at_checked(7)?;
                (scheme.eq_ignore_ascii_case(b"Bearer ") && !key.is_empty()).then_some(key)
            })
        }
        _ => None,
    };
    if !credential.is_some_and(authorize) {
        return Err(Refusal::Unauthorized);
    }
    if !api.allowed(reviewed) {
        return Err(Refusal::NotFound);
    }
    if req.method != Some("POST") {
        return Err(Refusal::Method);
    }
    if req.headers.iter().any(|header| {
        ["transfer-encoding", "expect", "upgrade", "content-encoding"]
            .iter()
            .any(|name| header.name.eq_ignore_ascii_case(name))
    }) {
        return Err(Refusal::Malformed);
    }
    let version = once(req.headers, "anthropic-version")?;
    let beta = once(req.headers, "anthropic-beta")?;
    match api {
        Endpoint::Messages if version != Some(MESSAGES_VERSION.as_bytes()) || beta.is_some() => {
            return Err(Refusal::UnsupportedVersion)
        }
        Endpoint::ChatCompletions | Endpoint::Responses
            if version.is_some()
                || beta.is_some()
                || once(req.headers, "openai-beta")?.is_some()
                || once(req.headers, "openai-project")?.is_some()
                || once(req.headers, "openai-organization")?.is_some() =>
        {
            return Err(Refusal::BadInput)
        }
        _ => {}
    }
    if !once(req.headers, "content-type")?.is_some_and(|s| {
        s.eq_ignore_ascii_case(b"application/json")
            || s.eq_ignore_ascii_case(b"application/json; charset=utf-8")
    }) {
        return Err(Refusal::MediaType);
    }
    Ok(Some((
        head,
        content_length(once(req.headers, "content-length")?)?,
    )))
}

async fn read_request(
    stream: &mut (impl AsyncRead + Unpin),
    port: u16,
    authorize: impl Fn(&[u8]) -> bool,
    reviewed: LocalServeProtocols,
    observed: &mut Option<Endpoint>,
) -> Result<(Endpoint, Vec<u8>), Refusal> {
    let host = format!("127.0.0.1:{port}");
    let mut header_and_prefix = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let (head, count) = loop {
        let allowance = (MAX_HEADER - header_and_prefix.len()).min(chunk.len());
        if allowance == 0 {
            return Err(Refusal::TooLarge);
        }
        let n = stream
            .read(&mut chunk[..allowance])
            .await
            .map_err(|_| Refusal::Malformed)?;
        if n == 0 {
            return Err(Refusal::Malformed);
        }
        header_and_prefix.extend_from_slice(&chunk[..n]);
        if let Some(framing) = checked_head(
            &header_and_prefix,
            host.as_bytes(),
            &authorize,
            reviewed,
            observed,
        )? {
            break framing;
        }
    };
    let prefix = &header_and_prefix[head..];
    if prefix.len() > count {
        return Err(Refusal::Malformed);
    }
    let mut body = vec![0u8; count];
    body[..prefix.len()].copy_from_slice(prefix);
    stream
        .read_exact(&mut body[prefix.len()..])
        .await
        .map_err(|_| Refusal::Malformed)?;
    Ok((observed.ok_or(Refusal::NotFound)?, body))
}

async fn write_response(
    stream: &mut (impl AsyncWrite + Unpin),
    status: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let allow = if status.starts_with("405 ") {
        "Allow: POST\r\n"
    } else {
        ""
    };
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nConnection: close\r\n{allow}Content-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body).await?;
    stream.shutdown().await
}

pub(super) async fn serve_one<IO, Run, Pending>(
    mut stream: IO,
    port: u16,
    reviewed: LocalServeProtocols,
    authorize: impl Fn(&[u8]) -> bool,
    complete: Run,
) -> Disposition
where
    IO: AsyncRead + AsyncWrite + Unpin,
    Run: FnOnce(Endpoint, Vec<u8>) -> Pending,
    Pending: Future<Output = Result<Answer, Error>>,
{
    let mut observed = None;
    let input = timeout(
        Duration::from_secs(4),
        read_request(&mut stream, port, authorize, reviewed, &mut observed),
    )
    .await;
    let (response, disposition) = match input {
        Ok(Ok((api, raw))) => match complete(api, raw).await {
            Ok(answer) => (
                serde_json::to_vec(&answer)
                    .map(|json| ("200 OK", json))
                    .map_err(|_| Refusal::Unavailable),
                Disposition::Continue,
            ),
            Err(error) => {
                let (kind, end) = translated(error);
                (Err(kind), end)
            }
        },
        Ok(Err(error)) => (Err(error), Disposition::Continue),
        Err(_) => (Err(Refusal::TooSlow), Disposition::Continue),
    };
    let (status, body) = response.unwrap_or_else(|error| error.json(observed));
    // A disconnected client's request has already ended or must retire.
    let _ = timeout(
        Duration::from_secs(3),
        write_response(&mut stream, status, &body),
    )
    .await;
    disposition
}

/// Test-only loopback substitute. Both connections are memory streams.
#[cfg(test)]
pub(crate) async fn authorized_roundtrip_fixture<F, Pending>(
    request_body: &[u8],
    complete: F,
) -> serde_json::Value
where
    F: FnOnce(Vec<u8>) -> Pending,
    Pending: Future<Output = Result<MessagesReply, MessagesError>>,
{
    let port = super::DEFAULT_PORT;
    let key = Secret::new().unwrap();
    let external_key = key.reveal();
    let header = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nx-api-key: {external_key}\r\nanthropic-version: {MESSAGES_VERSION}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        request_body.len(),
    );
    let (peer, mut client) = tokio::io::duplex(16_384);
    let entry = serve_one(
        peer,
        port,
        LocalServeProtocols::Messages,
        |candidate| key.matches(candidate),
        |api, raw| async move {
            assert_eq!(api, Endpoint::Messages);
            complete(raw)
                .await
                .map(Answer::Messages)
                .map_err(Error::Messages)
        },
    );
    let exchange = async {
        client.write_all(header.as_bytes()).await.unwrap();
        client.write_all(request_body).await.unwrap();
        client.shutdown().await.unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).await.unwrap();
        response
    };
    let (disposition, response) = tokio::join!(entry, exchange);
    assert_eq!(disposition, Disposition::Continue);
    assert!(!response.contains(&external_key));
    assert!(!response.contains("fixture-local"));
    assert!(!response.contains("rusty-private-fixture"));
    let (head, body) = response.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(head.contains("\r\nConnection: close\r\n"));
    let size = head
        .lines()
        .find_map(|line| line.strip_prefix("Content-Length: "))
        .unwrap();
    assert_eq!(size.parse::<usize>().unwrap(), body.len());
    serde_json::from_str(body).unwrap()
}
