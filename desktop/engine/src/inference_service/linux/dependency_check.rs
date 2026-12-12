//! Check the exact managed Linux release through the system linker's list mode.
//! No owner program main, model, credentials, local socket or service is used.
mod provider;
mod trace;

use super::{verification, Artifact};
use crate::inference_service::{
    artifact, RocmDependency, RuntimeDependencyCheck, RuntimeDependencyState as State, ServiceError,
};
use std::{
    io::{self, Read},
    os::{
        fd::{AsRawFd, RawFd},
        unix::process::{CommandExt, ExitStatusExt},
    },
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::{watch, OwnedSemaphorePermit};
use trace::Health;

const TOTAL_BOUND: Duration = Duration::from_secs(90);
const TRACE_BOUND: Duration = Duration::from_secs(5);
const TICK: u64 = 25;

pub(in crate::inference_service) async fn check(
    home: PathBuf,
    stop: watch::Receiver<bool>,
    verification: OwnedSemaphorePermit,
) -> Result<RuntimeDependencyCheck, ServiceError> {
    verification::run(
        stop,
        tokio::time::Instant::now() + TOTAL_BOUND,
        verification,
        |_| {},
        move |check| {
            let checkpoint = || check.checkpoint();
            let artifact = match artifact::for_dependency_check(&home, &checkpoint) {
                Ok(artifact) => artifact,
                Err(ServiceError::Missing(_)) => return Ok(State::MissingPinnedRuntime.into()),
                Err(ServiceError::Unavailable(_)) => return Ok(State::PinnedFilesUnverified.into()),
                Err(ServiceError::Canceled(detail)) => return Err(ServiceError::Canceled(detail)),
                Err(_) => return Ok(State::Unverified.into()),
            };
            let result = inspect(&home, &artifact, &checkpoint);
            checkpoint()?;
            Ok(result.unwrap_or_else(|_| State::Unverified.into()))
        },
    )
    .await
}

fn inspect(
    home: &Path,
    artifact: &Artifact,
    checkpoint: &impl Fn() -> Result<(), ServiceError>,
) -> io::Result<RuntimeDependencyCheck> {
    let probe_check = || checkpoint().map_err(|_| io::Error::from(io::ErrorKind::Interrupted));
    probe_check()?;
    let provider = provider::Context::admit()?;
    let (loader, checks) = artifact.loader().map_err(io::Error::other)?;
    let executable = loader
        .executable()
        .to_str()
        .ok_or(io::ErrorKind::InvalidData)?;
    artifact
        .check_dependency_generation(home)
        .map_err(io::Error::other)?;
    provider.check_all()?;
    let checks = Arc::new(checks);
    let check_aliases = || -> io::Result<()> {
        checks.verify_in_child()?;
        for &(alias, expected) in crate::inference_service::fork_payload::LIBRARY_LINKS {
            if std::fs::read_link(loader.libraries().join(alias))? != Path::new(expected) {
                return Err(io::Error::from(io::ErrorKind::InvalidData));
            }
        }
        let count = std::fs::read_dir(loader.libraries())?
            .try_fold(0, |count, found| found.map(|_| count + 1))?;
        let expected = crate::inference_service::fork_payload::LIBRARIES.len()
            + crate::inference_service::fork_payload::LIBRARY_LINKS.len();
        if count == expected {
            Ok(())
        } else {
            Err(io::ErrorKind::InvalidData.into())
        }
    };
    check_aliases()?;
    let mut command = Command::new(trace::INTERPRETER);
    command
        .args(["--list", executable])
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("LC_ALL", "C")
        .env("LD_LIBRARY_PATH", loader.libraries())
        .current_dir(loader.directory());
    let preexec = checks.clone();
    // SAFETY: owned immutable checks do only the existing open/fstat/close
    // no-allocation pre-exec verification. Parent holds artifact and aliases.
    unsafe {
        command.pre_exec(move || preexec.verify_in_child());
    }
    let (status, stdout, stderr) = capture(&mut command, TRACE_BOUND, &probe_check)?;
    probe_check()?;
    let parsed = trace::interpret(
        status.code(),
        &stdout,
        &stderr,
        executable,
        |source, name, path| provider.authorize(source, name, path, loader.libraries()),
    );
    check_aliases()?;
    provider.check_all()?;
    artifact
        .check_dependency_generation(home)
        .map_err(io::Error::other)?;
    probe_check()?;
    Ok(match parsed {
        Health::ResolvedAtCheck => State::ResolvedAtCheck.into(),
        Health::KnownRocmDependencyMissing(dependency) => RuntimeDependencyCheck {
            state: State::MissingRocmDependency,
            missing_dependency: Some(dependency),
        },
        Health::AbiVersionRejected => State::AbiVersionRejected.into(),
        Health::Unverified => State::Unverified.into(),
    })
}

/// The verification permit remains held until the exact child has been
/// waited after an error, timeout or IPC abandonment.
struct OwnedChild(Child);

impl Drop for OwnedChild {
    fn drop(&mut self) {
        match self.0.try_wait() {
            Ok(Some(_)) => return,
            Err(error) if error.raw_os_error() == Some(libc::ECHILD) => return,
            Ok(None) => {
                let _ = self.0.kill();
            }
            // Do not signal a PID if ownership could not be established.
            Err(_) => {}
        }
        loop {
            // ECHILD means this parent no longer has a waitable child; never
            // publish a successful trace through this error cleanup path.
            match self.0.wait() {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                _ => break,
            }
        }
    }
}

fn nonblocking(fd: RawFd) -> io::Result<()> {
    // SAFETY: fd is an open pipe owned by this supervisor throughout the call.
    let result = unsafe { libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK) };
    if result < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn collect(input: &mut impl Read, output: &mut Vec<u8>) -> io::Result<bool> {
    let mut scratch = [0u8; 4096];
    match input.read(&mut scratch) {
        Ok(0) => Ok(true),
        Ok(used) if output.len() + used <= trace::MAX_TRACE => {
            output.extend_from_slice(&scratch[..used]);
            Ok(false)
        }
        Ok(_) => Err(io::ErrorKind::InvalidData.into()),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

fn capture(
    command: &mut Command,
    bound: Duration,
    checkpoint: &impl Fn() -> io::Result<()>,
) -> io::Result<(ExitStatus, Vec<u8>, Vec<u8>)> {
    checkpoint()?;
    let deadline = Instant::now() + bound;
    let mut child = OwnedChild(
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?,
    );
    let mut stdout = child.0.stdout.take().ok_or(io::ErrorKind::Other)?;
    let mut stderr = child.0.stderr.take().ok_or(io::ErrorKind::Other)?;
    nonblocking(stdout.as_raw_fd())?;
    nonblocking(stderr.as_raw_fd())?;
    let mut output = Vec::new();
    let mut errors = Vec::new();
    let (mut out_eof, mut err_eof) = (false, false);
    loop {
        checkpoint()?;
        let left = deadline
            .checked_duration_since(Instant::now())
            .ok_or(io::ErrorKind::TimedOut)?;
        if out_eof && err_eof {
            if let Some(status) = child.0.try_wait()? {
                // A signal/stale loader is never equivalent to an ABI result.
                if status.signal().is_some() {
                    return Err(io::ErrorKind::Other.into());
                }
                checkpoint()?;
                return Ok((status, output, errors));
            }
        }
        let mut slots = [
            libc::pollfd {
                fd: if out_eof { -1 } else { stdout.as_raw_fd() },
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: if err_eof { -1 } else { stderr.as_raw_fd() },
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let timeout = left.min(Duration::from_millis(TICK)).as_millis().max(1) as i32;
        // SAFETY: slots and both owned pipe handles outlive this bounded poll.
        let ready = unsafe { libc::poll(slots.as_mut_ptr(), slots.len() as libc::nfds_t, timeout) };
        if ready < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }
        if slots[0].revents != 0 {
            out_eof = collect(&mut stdout, &mut output)?;
        }
        if slots[1].revents != 0 {
            err_eof = collect(&mut stderr, &mut errors)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn child_bounded_capture_natural_exit() {
        let mut command = Command::new("/usr/bin/printf");
        command.args(["%s", "ordinary exit"]);
        let (status, out, err) = capture(&mut command, Duration::from_secs(2), &|| Ok(())).unwrap();
        assert!(status.success());
        assert_eq!(out, b"ordinary exit");
        assert!(err.is_empty());
    }

    #[test]
    fn capture_large_output_cannot_publish() {
        let mut command = Command::new("/usr/bin/printf");
        command.args(["%s", &"a".repeat(trace::MAX_TRACE + 1)]);
        assert_eq!(
            capture(&mut command, Duration::from_secs(2), &|| Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn cancel_before_or_while_child_is_waited_never_publishes() {
        for checkpoints in [0, 3] {
            let mut command = Command::new("/usr/bin/sleep");
            command.arg("10");
            let observed = Cell::new(0);
            let result = capture(&mut command, Duration::from_secs(2), &|| {
                let prior = observed.replace(observed.get() + 1);
                if prior == checkpoints {
                    Err(io::ErrorKind::Interrupted.into())
                } else {
                    Ok(())
                }
            });
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted);
        }
    }

    #[test]
    fn own_child_is_actually_reaped_after_a_failed_capture() {
        let child = Command::new("/usr/bin/sleep").arg("10").spawn().unwrap();
        let pid = child.id() as libc::pid_t;
        // Before giving the Child to the guard, this exact child is waitable.
        let mut status = 0;
        // SAFETY: output is a live i32, and pid is this test's own child.
        assert_eq!(unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) }, 0);
        drop(OwnedChild(child));
        // SAFETY: same live output and known former child. A successful reap
        // leaves ECHILD, not an unreaped zombie or a still-live child.
        assert_eq!(
            unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) },
            -1
        );
        assert_eq!(
            io::Error::last_os_error().raw_os_error(),
            Some(libc::ECHILD)
        );
    }

    #[tokio::test]
    async fn native_method_wire_missing_paths_and_cancellation() {
        use crate::{inference_service::InferenceServices, Host};
        let home = tempfile::tempdir().unwrap();
        let service = InferenceServices::new(Host::Linux, home.path().into());
        let (sender, stop) = watch::channel(false);
        let absent = service
            .check_runtime_dependencies(stop.clone())
            .await
            .unwrap();
        assert_eq!(
            serde_json::to_value(absent).unwrap(),
            serde_json::json!({"state": "missingPinnedRuntime", "missingDependency": null})
        );
        sender.send(true).unwrap();
        assert!(matches!(
            service.check_runtime_dependencies(stop).await,
            Err(ServiceError::Canceled(_))
        ));
    }

    #[test]
    fn closed_amd_diagnostic_only_in_wire() {
        for &(soname, dependency) in trace::ROCM {
            let dto = RuntimeDependencyCheck {
                state: State::MissingRocmDependency,
                missing_dependency: Some(dependency),
            };
            assert_eq!(
                serde_json::to_value(dto).unwrap(),
                serde_json::json!({"state": "missingRocmDependency", "missingDependency": soname})
            );
        }
    }

    #[test]
    fn expired_bound_cannot_publish() {
        let mut command = Command::new("/usr/bin/sleep");
        command.arg("10");
        assert_eq!(
            capture(&mut command, Duration::from_millis(10), &|| Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::TimedOut
        );
    }
}
