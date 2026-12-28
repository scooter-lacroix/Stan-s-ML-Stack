//! Fixed public owner-release transport; the publisher checks exact digest and size.
use super::{check, ARCHIVE_BYTES, ARCHIVE_URL};
use std::{
    io::{self, ErrorKind, Read},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use ureq::{
    http::{header, uri::Scheme, HeaderMap, HeaderName, Response, StatusCode, Uri},
    unversioned::{
        resolver::DefaultResolver,
        transport::{
            Buffers, ConnectionDetails, Connector, DefaultConnector, NextTimeout, Transport,
        },
    },
    Agent, Body, Error,
};

const ASSET_HOST: &str = "release-assets.githubusercontent.com";
const TOTAL_TRANSFER: Duration = Duration::from_secs(10 * 60);
const CANCEL_POLL: Duration = Duration::from_millis(400);

/// One GET against the pinned official URL (and at most one fixed-host handoff).
/// Call only from the publisher's lazy source factory after native admission.
/// No credentials, redirects supplied by the renderer, proxy, or fallback.
pub fn open_pinned_archive(cancel: Arc<AtomicBool>) -> io::Result<impl Read> {
    let config = Agent::config_builder()
        .https_only(true)
        .proxy(None)
        .max_redirects(0)
        .max_redirects_will_error(false)
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_secs(5)))
        .timeout_connect(Some(Duration::from_secs(6)))
        .timeout_send_request(Some(Duration::from_secs(6)))
        .timeout_recv_response(Some(Duration::from_secs(12)))
        .timeout_global(Some(TOTAL_TRANSFER))
        .build();
    let agent = Agent::with_parts(
        config,
        CancelConnector(cancel.clone()),
        DefaultResolver::default(),
    );
    fetch(
        |uri| {
            agent
                .get(uri)
                .header(header::ACCEPT_ENCODING, "identity")
                .call()
                // A signed response URL must never reach logs or the renderer via errors.
                .map_err(|error| match error {
                    Error::Timeout(_) => {
                        io::Error::new(ErrorKind::TimedOut, "The pinned release request timed out.")
                    }
                    _ => io::Error::other(
                        "Could not reach the pinned Rusty Llama release on GitHub.",
                    ),
                })
        },
        || cancel.load(Ordering::Acquire),
    )
    .map(|reply| reply.into_body().into_reader())
}

fn fetch(
    mut get: impl FnMut(Uri) -> io::Result<Response<Body>>,
    canceled: impl Fn() -> bool,
) -> io::Result<Response<Body>> {
    check(&canceled)?;
    let first = ARCHIVE_URL.parse().map_err(|_| invalid())?;
    let reply = get(first);
    check(&canceled)?;
    let mut reply = reply?;
    if matches!(
        reply.status(),
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    ) {
        let asset = asset_uri(reply.headers())?;
        drop(reply);
        check(&canceled)?;
        let redirected = get(asset);
        check(&canceled)?;
        reply = redirected?;
    }
    if reply.status() != StatusCode::OK || reply.headers().contains_key(header::CONTENT_RANGE) {
        return Err(invalid());
    }
    if unique_header(reply.headers(), header::CONTENT_ENCODING)?
        .is_some_and(|encoding| !encoding.eq_ignore_ascii_case("identity"))
        || unique_header(reply.headers(), header::CONTENT_LENGTH)?
            .is_some_and(|count| count.parse::<u64>() != Ok(ARCHIVE_BYTES))
    {
        return Err(invalid());
    }
    Ok(reply)
}

fn asset_uri(headers: &HeaderMap) -> io::Result<Uri> {
    let raw = unique_header(headers, header::LOCATION)?.ok_or_else(invalid)?;
    let uri: Uri = raw.parse().map_err(|_| invalid())?;
    // Compare complete authority, not a suffix or a ParsedUrl's host alone.
    // This excludes userinfo, non-default ports, raw addresses and lookalikes.
    if uri.scheme() != Some(&Scheme::HTTPS)
        || uri.authority().map(|part| part.as_str()) != Some(ASSET_HOST)
        || uri.path() == "/"
    {
        return Err(invalid());
    }
    Ok(uri)
}

fn unique_header(headers: &HeaderMap, name: HeaderName) -> io::Result<Option<&str>> {
    let all = headers.get_all(name);
    let mut values = all.iter();
    let first = values.next();
    if values.next().is_some() {
        return Err(invalid());
    }
    first
        .map(|value| value.to_str().map_err(|_| invalid()))
        .transpose()
}

fn invalid() -> io::Error {
    io::Error::new(
        ErrorKind::InvalidData,
        "GitHub did not return the pinned Rusty Llama release.",
    )
}

#[derive(Debug)]
struct CancelConnector(Arc<AtomicBool>);
impl Connector for CancelConnector {
    type Out = CancelTransport;

    fn connect(
        &self,
        details: &ConnectionDetails,
        _: Option<()>,
    ) -> Result<Option<Self::Out>, Error> {
        if self.0.load(Ordering::Acquire) {
            return Err(io::Error::from(ErrorKind::Interrupted).into());
        }
        Ok(DefaultConnector::default()
            .connect(details, None)?
            .map(|inner| CancelTransport {
                inner,
                cancel: self.0.clone(),
            }))
    }
}

#[derive(Debug)]
struct CancelTransport {
    inner: Box<dyn Transport>,
    cancel: Arc<AtomicBool>,
}
impl Transport for CancelTransport {
    fn buffers(&mut self) -> &mut dyn Buffers {
        self.inner.buffers()
    }
    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), Error> {
        self.check()?;
        // Never retry a send: a timed-out write may have partly succeeded.
        self.inner.transmit_output(amount, timeout)
    }
    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, Error> {
        let origin = Instant::now();
        let budget = if timeout.after.is_not_happening() {
            TOTAL_TRANSFER
        } else {
            *timeout.after
        };
        loop {
            self.check()?;
            let remaining = budget.saturating_sub(origin.elapsed());
            if remaining.is_zero() {
                return Err(Error::Timeout(timeout.reason));
            }
            // Each short native read wakes for Stop without imposing an
            // inactivity throughput threshold or resending the request.
            let tick = NextTimeout {
                after: remaining.min(CANCEL_POLL).into(),
                ..timeout
            };
            match self.inner.await_input(tick) {
                Err(Error::Timeout(_)) if remaining > CANCEL_POLL => {}
                Err(Error::Io(error))
                    if remaining > CANCEL_POLL && error.kind() == ErrorKind::TimedOut => {}
                result => return result,
            }
        }
    }
    fn is_open(&mut self) -> bool {
        !self.cancel.load(Ordering::Acquire) && self.inner.is_open()
    }
    fn is_tls(&self) -> bool {
        self.inner.is_tls()
    }
}
impl CancelTransport {
    fn check(&self) -> Result<(), Error> {
        if self.cancel.load(Ordering::Acquire) {
            Err(io::Error::from(ErrorKind::Interrupted).into())
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    fn reply(status: StatusCode) -> Response<Body> {
        Response::builder()
            .status(status)
            .body(Body::builder().data(&b""[..]))
            .unwrap()
    }

    #[test]
    fn fixed_origin_and_one_github_asset_handoff() {
        let requests = RefCell::new(Vec::new());
        let result = fetch(
            |uri| {
                requests.borrow_mut().push(uri.to_string());
                if requests.borrow().len() == 1 {
                    let mut response = reply(StatusCode::FOUND);
                    response.headers_mut().insert(
                        header::LOCATION,
                        "https://release-assets.githubusercontent.com/pinned-object?opaque=fixture"
                            .parse()
                            .unwrap(),
                    );
                    Ok(response)
                } else {
                    Ok(reply(StatusCode::OK))
                }
            },
            || false,
        );
        assert!(result.is_ok());
        assert_eq!(
            requests.into_inner(),
            [
                ARCHIVE_URL,
                "https://release-assets.githubusercontent.com/pinned-object?opaque=fixture"
            ]
        );
    }

    #[test]
    fn unexpected_handoffs_never_open_a_second_request() {
        for target in [
            "http://release-assets.githubusercontent.com/asset",
            "https://release-assets.githubusercontent.com:444/asset",
            "https://not-github.example/asset",
            "https://release-assets.githubusercontent.com.not-github.example/asset",
            "/asset",
        ] {
            let requests = Cell::new(0);
            let result = fetch(
                |_| {
                    requests.set(requests.get() + 1);
                    let mut response = reply(StatusCode::FOUND);
                    response
                        .headers_mut()
                        .insert(header::LOCATION, target.parse().unwrap());
                    Ok(response)
                },
                || false,
            );
            assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidData);
            assert_eq!(requests.get(), 1);
        }
    }

    #[test]
    fn rejects_second_redirect_and_bad_body_metadata() {
        let calls = Cell::new(0);
        let result = fetch(
            |_| {
                calls.set(calls.get() + 1);
                let mut response = reply(StatusCode::FOUND);
                response.headers_mut().insert(
                    header::LOCATION,
                    "https://release-assets.githubusercontent.com/other"
                        .parse()
                        .unwrap(),
                );
                Ok(response)
            },
            || false,
        );
        assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidData);
        assert_eq!(calls.get(), 2);
        for (header, value) in [
            (header::CONTENT_ENCODING, "gzip"),
            (header::CONTENT_RANGE, "bytes 0-1/44403219"),
            (header::CONTENT_LENGTH, "1"),
        ] {
            let result = fetch(
                |_| {
                    let mut response = reply(StatusCode::OK);
                    response
                        .headers_mut()
                        .insert(header.clone(), value.parse().unwrap());
                    Ok(response)
                },
                || false,
            );
            assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidData);
        }
    }

    #[test]
    fn stop_after_first_headers_does_not_open_the_handoff() {
        let stopped = Cell::new(false);
        let result = fetch(
            |uri| {
                assert_eq!(uri, ARCHIVE_URL);
                stopped.set(true);
                Ok(reply(StatusCode::FOUND))
            },
            || stopped.get(),
        );
        assert_eq!(result.unwrap_err().kind(), ErrorKind::Interrupted);
    }
    #[test]
    fn receive_polls_for_stop_after_a_native_timeout_without_resubmitting() {
        use ureq::unversioned::transport::{time::Duration as WireDuration, LazyBuffers};
        #[derive(Debug)]
        struct Paused {
            canceled: Arc<AtomicBool>,
            reads: Arc<std::sync::atomic::AtomicUsize>,
            buffer: LazyBuffers,
        }
        impl Transport for Paused {
            fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, Error> {
                assert_eq!(*timeout.after, CANCEL_POLL);
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.canceled.store(true, Ordering::Release);
                Err(Error::Timeout(timeout.reason))
            }
            fn buffers(&mut self) -> &mut dyn Buffers {
                &mut self.buffer
            }
            fn transmit_output(&mut self, _: usize, _: NextTimeout) -> Result<(), Error> {
                panic!("a timed-out read must not resend")
            }
            fn is_open(&mut self) -> bool {
                true
            }
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let reads = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut socket = CancelTransport {
            inner: Box::new(Paused {
                canceled: cancel.clone(),
                reads: reads.clone(),
                buffer: LazyBuffers::new(32, 32),
            }),
            cancel,
        };
        let timeout = NextTimeout {
            after: WireDuration::from_secs(10),
            reason: ureq::Timeout::RecvBody,
        };
        assert!(
            matches!(socket.await_input(timeout), Err(Error::Io(error)) if error.kind() == ErrorKind::Interrupted)
        );
        assert_eq!(reads.load(Ordering::Relaxed), 1);
        assert!(!socket.is_open());
    }
}
