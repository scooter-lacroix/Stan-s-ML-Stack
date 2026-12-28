//! Staged downloads can acknowledge cancellation only after the owned
//! downloader and destination are closed. Publishing the stage is separate.
use super::InstallProgress;
use sha2::{Digest, Sha256};
use std::{
    future::Future,
    io,
    time::{Duration, Instant},
};
use tokio::{
    fs::File,
    io::{copy, sink, AsyncRead, AsyncReadExt, AsyncWriteExt, BufWriter},
    process::{Child, ChildStdout},
    sync::watch,
    time::{timeout, timeout_at, Instant as Deadline},
};

const SETTLE_LIMIT: Duration = Duration::from_secs(5);
// This is a cleanup bound, not a limit on the download. After observed exit
// there should only be a finite pipe tail, never a live producer to drain.
const MAX_STDOUT_TAIL: u64 = 256 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PreparationError {
    Canceled,
    Failed(String),
}

impl From<String> for PreparationError {
    fn from(error: String) -> Self {
        Self::Failed(error)
    }
}

impl From<&str> for PreparationError {
    fn from(error: &str) -> Self {
        error.to_owned().into()
    }
}

impl PreparationError {
    pub(super) fn cleanup_failed(self, cleanup: String) -> Self {
        let original = match self {
            Self::Canceled => "Cancellation cleanup could not be confirmed.".to_owned(),
            Self::Failed(error) => error,
        };
        Self::Failed(format!("{original} {cleanup}"))
    }
}

const OWNER_LOST: &str = "The installation request closed before it could be completed.";

pub(crate) fn check_install_request(
    cancel: &watch::Receiver<bool>,
) -> Result<(), PreparationError> {
    let connected = cancel.has_changed().is_ok();
    if *cancel.borrow() {
        Err(PreparationError::Canceled)
    } else if !connected {
        Err(OWNER_LOST.into())
    } else {
        Ok(())
    }
}

pub(super) async fn run_blocking<T, E>(
    worker: impl FnOnce() -> Result<T, E> + Send + 'static,
) -> Result<T, E>
where
    T: Send + 'static,
    E: From<&'static str> + Send + 'static,
{
    tokio::task::spawn_blocking(worker)
        .await
        .map_err(|_| E::from("The component worker stopped unexpectedly."))?
}

pub(super) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        write!(&mut out, "{b:02x}").expect("writing String");
    }
    out
}

async fn transfer_or_interrupt(
    transfer: impl Future<Output = Result<(), String>>,
    cancel: &watch::Receiver<bool>,
) -> Result<(), PreparationError> {
    let mut request = cancel.clone();
    tokio::select! {
        biased;
        // Preserve a result already observable at this boundary. A successful
        // download still has a separate pre-publication cancellation check.
        result = transfer => result.map_err(PreparationError::Failed),
        result = request.wait_for(|requested| *requested) => {
            Err(if result.is_ok() { PreparationError::Canceled } else { OWNER_LOST.into() })
        }
    }
}

async fn confirm_exit(
    terminate: io::Result<()>,
    wait: impl Future<Output = io::Result<()>>,
    limit: Duration,
) -> Result<(), String> {
    let error = match timeout(limit, wait).await {
        // Termination can race with natural exit; an observed exit is definitive.
        Ok(Ok(())) => return Ok(()),
        Ok(Err(error)) => format!("Could not observe the owned downloader exit: {error}."),
        Err(_) => "Timed out waiting for the owned downloader to exit.".into(),
    };
    match terminate {
        Ok(()) => Err(error),
        Err(terminate) => Err(format!(
            "{error} Windows also rejected the stop request: {terminate}."
        )),
    }
}

async fn finish_stdout(stream: impl AsyncRead + Unpin, deadline: Deadline) -> Result<(), String> {
    let mut tail = stream.take(MAX_STDOUT_TAIL + 1);
    match timeout_at(deadline, copy(&mut tail, &mut sink())).await {
        Ok(Ok(count)) if count <= MAX_STDOUT_TAIL => Ok(()),
        Ok(Ok(_)) => {
            Err("The stopped downloader still had an unexpectedly large stdout tail.".into())
        }
        Ok(Err(error)) => Err(format!(
            "Could not close the owned downloader stdout: {error}."
        )),
        Err(_) => Err("Timed out closing the owned downloader stdout.".into()),
    }
}

async fn stop_owned_download(child: &mut Child, stream: Option<ChildStdout>) -> Result<(), String> {
    let deadline = Deadline::now() + SETTLE_LIMIT;
    if !matches!(child.try_wait(), Ok(Some(_))) {
        let terminate = child.start_kill();
        confirm_exit(
            terminate,
            async { child.wait().await.map(|_| ()) },
            deadline.saturating_duration_since(Deadline::now()),
        )
        .await?;
    }
    // On Windows Tokio may still own a blocking pipe read after the transfer
    // future was dropped. With the process exited, observe EOF within the
    // same deadline and discard the finite tail without writing it to disk.
    if let Some(stream) = stream {
        finish_stdout(stream, deadline).await?;
    }
    Ok(())
}

async fn settle_failure(
    mut error: PreparationError,
    exit: impl Future<Output = Result<(), String>>,
    close: impl Future<Output = Result<(), String>>,
    limit: Duration,
) -> PreparationError {
    let (exit, close) = tokio::join!(exit, timeout(limit, close));
    if let Err(exit) = exit {
        error = error.cleanup_failed(exit);
    }
    match close {
        Ok(Ok(())) => error,
        Ok(Err(close)) => error.cleanup_failed(close),
        Err(_) => error.cleanup_failed("Timed out closing the temporary download file.".into()),
    }
}

/// The caller alone opens the staged file and launches stock System32 curl.
/// No process identity is recovered from a PID, renderer or exit-code string.
pub(super) async fn run_download(
    mut child: Child,
    output: File,
    bytes: u64,
    sha256: &str,
    cancel: &watch::Receiver<bool>,
    observer: &(dyn Fn(InstallProgress) + Send + Sync),
) -> Result<(), PreparationError> {
    let mut destination = BufWriter::with_capacity(128 * 1024, output);
    let pulse = |stage, done| {
        observer(InstallProgress {
            stage,
            done,
            total: Some(bytes),
        })
    };
    let mut stream = child.stdout.take();
    let result = match stream.as_mut() {
        Some(stream) => {
            pulse("Downloading verified release", 0);
            transfer_or_interrupt(async {
                let mut data = vec![0; 128 * 1024];
                let mut done = 0;
                let mut sha = Sha256::new();
                let mut last = Instant::now();
                loop {
                    let n = stream.read(&mut data).await.map_err(|e| e.to_string())?;
                    if n == 0 {
                        break;
                    }
                    if n as u64 > bytes - done {
                        return Err("The download exceeds the pinned release size.".into());
                    }
                    sha.update(&data[..n]);
                    destination
                        .write_all(&data[..n])
                        .await
                        .map_err(|e| e.to_string())?;
                    done += n as u64;
                    if last.elapsed() >= Duration::from_millis(250) {
                        pulse("Downloading verified release", done);
                        last = Instant::now();
                    }
                }
                destination.flush().await.map_err(|e| e.to_string())?;
                let status = child.wait().await.map_err(|e| e.to_string())?;
                if !status.success() {
                    let code = status.code().map_or_else(|| "unknown".into(), |n| n.to_string());
                    return Err(format!("The publisher download failed (Windows curl exit {code}). Check the connection and organization policy, then retry."));
                }
                if done != bytes || hex(&sha.finalize()) != sha256 {
                    return Err("The download does not match the pinned size and SHA-256. Nothing was installed.".into());
                }
                pulse("Download integrity verified", done);
                Ok(())
            }, cancel).await
        }
        None => Err("Could not read the component download.".into()),
    };
    match result {
        Ok(()) => Ok(()),
        Err(error) => {
            // Drop unsent BufWriter bytes; File::flush only settles writes
            // already issued to Tokio and reports their errors before close.
            let close = async {
                let mut file = destination.into_inner();
                file.flush().await.map_err(|error| {
                    format!("Could not settle temporary download file writes: {error}.")
                })
            };
            Err(settle_failure(
                error,
                stop_owned_download(&mut child, stream),
                close,
                SETTLE_LIMIT,
            )
            .await)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::{pending, ready};

    #[tokio::test]
    async fn explicit_request_is_distinct_from_disconnect_and_ready_results() {
        let (request, cancel) = watch::channel(false);
        assert_eq!(check_install_request(&cancel), Ok(()));
        let transfer = transfer_or_interrupt(pending(), &cancel);
        let send = async {
            request.send(true).unwrap();
        };
        let (result, ()) = tokio::join!(transfer, send);
        assert_eq!(result, Err(PreparationError::Canceled));
        assert_eq!(
            check_install_request(&cancel),
            Err(PreparationError::Canceled)
        );
        assert_eq!(
            transfer_or_interrupt(ready(Err("ordinary integrity failure".into())), &cancel).await,
            Err("ordinary integrity failure".into())
        );
        assert_eq!(transfer_or_interrupt(ready(Ok(())), &cancel).await, Ok(()));

        let (request, cancel) = watch::channel(false);
        drop(request);
        assert_eq!(check_install_request(&cancel), Err(OWNER_LOST.into()));
        assert_eq!(
            transfer_or_interrupt(pending(), &cancel).await,
            Err(OWNER_LOST.into())
        );
    }

    #[tokio::test]
    async fn a_stop_request_is_not_proof_of_exit() {
        let denied = || io::Error::from(io::ErrorKind::PermissionDenied);
        let limit = Duration::ZERO;
        assert_eq!(
            confirm_exit(Err(denied()), ready(Ok(())), limit).await,
            Ok(())
        );
        assert!(confirm_exit(Ok(()), ready(Err(denied())), limit)
            .await
            .unwrap_err()
            .contains("Could not observe the owned downloader exit"));
        let uncertain = confirm_exit(Err(denied()), pending(), limit)
            .await
            .unwrap_err();
        assert!(uncertain.contains("Timed out"));
        assert!(uncertain.contains("rejected the stop request"));
    }

    #[tokio::test]
    async fn failed_child_or_file_settlement_cannot_emit_cancellation() {
        let limit = Duration::ZERO;
        let canceled = || PreparationError::Canceled;
        assert_eq!(
            settle_failure(canceled(), ready(Ok(())), ready(Ok(())), limit).await,
            canceled()
        );
        let unknown = settle_failure(
            canceled(),
            ready(Err("cannot observe child exit".into())),
            pending(),
            limit,
        )
        .await;
        let PreparationError::Failed(detail) = unknown else {
            panic!("cleanup was not proved")
        };
        assert!(detail.contains("cannot observe child exit"));
        assert!(detail.contains("Timed out closing"));
        let write_error = settle_failure(
            canceled(),
            ready(Ok(())),
            ready(Err("pending disk write failed".into())),
            limit,
        )
        .await;
        let PreparationError::Failed(detail) = write_error else {
            panic!("a file write failed")
        };
        assert!(detail.contains("pending disk write failed"));
        let failure = PreparationError::Failed("ordinary integrity failure".into());
        assert_eq!(
            settle_failure(failure, ready(Ok(())), ready(Ok(())), limit).await,
            PreparationError::Failed("ordinary integrity failure".into())
        );
    }

    #[tokio::test]
    async fn final_stdout_requires_bounded_eof() {
        let deadline = || Deadline::now() + Duration::from_secs(1);
        assert_eq!(finish_stdout(&b"discard"[..], deadline()).await, Ok(()));
        assert!(finish_stdout(tokio::io::repeat(b'x'), deadline())
            .await
            .unwrap_err()
            .contains("unexpectedly large"));
        let (reader, _held_writer) = tokio::io::duplex(1);
        assert!(finish_stdout(reader, Deadline::now())
            .await
            .unwrap_err()
            .contains("Timed out"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn owned_pipe_transfer_still_requires_exact_size_and_hash() {
        use std::process::Stdio;

        let tmp = tempfile::tempdir().unwrap();
        let payload = b"known fixture bytes";
        let correct = hex(&Sha256::digest(payload));
        let wrong = "0".repeat(64);
        let (_request, cancel) = watch::channel(false);
        for (n, length, digest, expected) in [
            (0, payload.len(), correct.as_str(), ""),
            (1, payload.len(), wrong.as_str(), "pinned size and SHA-256"),
            (
                2,
                payload.len() - 1,
                correct.as_str(),
                "exceeds the pinned release size",
            ),
        ] {
            let path = tmp.path().join(n.to_string());
            let file = File::create_new(&path).await.unwrap();
            let mut child = tokio::process::Command::new("/bin/cat")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let mut input = child.stdin.take().unwrap();
            input.write_all(payload).await.unwrap();
            drop(input);
            let pulses = std::sync::Mutex::new(Vec::new());
            let progress = |update: InstallProgress| pulses.lock().unwrap().push(update.stage);
            let result = timeout(
                Duration::from_secs(10),
                run_download(child, file, length as u64, digest, &cancel, &progress),
            )
            .await
            .unwrap();
            let pulses = pulses.into_inner().unwrap();
            if expected.is_empty() {
                assert_eq!(result, Ok(()));
                assert_eq!(std::fs::read(path).unwrap(), payload);
                assert_eq!(pulses.last(), Some(&"Download integrity verified"));
            } else {
                let Err(PreparationError::Failed(detail)) = result else {
                    panic!("wrong size or digest should fail");
                };
                assert!(detail.contains(expected));
                assert!(!pulses.contains(&"Download integrity verified"));
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn real_owned_pipe_child_stops_and_releases_the_staged_file_without_network() {
        use std::process::Stdio;
        use tokio::sync::oneshot;
        let tmp = tempfile::tempdir().unwrap();
        let root = super::super::store::directory(tmp.path(), "rocm", "10.2.0", true)
            .unwrap()
            .unwrap();
        let lease = super::super::store::lease(&root, true).unwrap();
        let stage = super::super::store::Stage::new(&root).unwrap();
        let scratch = stage.work.clone();
        let destination = scratch.join("owned");
        let file = File::create_new(&destination).await.unwrap();
        let mut child = tokio::process::Command::new("/bin/cat")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let mut input = child.stdin.take().unwrap();
        let (request, cancel) = watch::channel(false);
        let (started, transfer) = oneshot::channel();
        let started = std::sync::Mutex::new(Some(started));
        let notify = move |_| {
            if let Some(started) = started.lock().unwrap().take() {
                started.send(()).unwrap();
            }
        };
        let full = 512 * 1024;
        let prefix = vec![b'x'; full / 2];
        let (result, partial) = timeout(Duration::from_secs(10), async {
            tokio::join!(
                run_download(child, file, full as u64, "unused", &cancel, &notify),
                async {
                    transfer.await.unwrap();
                    input.write_all(&prefix).await.unwrap();
                    // File metadata, not a progress pulse or a fixed sleep,
                    // proves bytes reached this exact private staging file.
                    let partial = loop {
                        let written = tokio::fs::metadata(&destination).await.unwrap().len();
                        if written > 0 {
                            break written;
                        }
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    };
                    request.send(true).unwrap();
                    partial
                }
            )
        })
        .await
        .unwrap();
        assert!(partial > 0 && partial < full as u64);
        assert_eq!(result, Err(PreparationError::Canceled));
        // The transferred child and its reader are no longer alive.
        assert_eq!(
            input.write_all(b"x").await.unwrap_err().kind(),
            io::ErrorKind::BrokenPipe
        );
        assert_eq!(
            stage.finish(&root, "rocm", "10.2.0", result, || panic!(
                "canceled stage reached commit"
            )),
            Ok(None)
        );
        assert!(!scratch.exists());
        assert!(!root.join("current.json").exists());
        assert!(super::super::store::lease(&root, false).is_err());
        drop(lease);
    }
}
