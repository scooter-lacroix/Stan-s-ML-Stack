//! One owned child group; hold its unreaped leader through signaling.
use super::{artifact::Checks, ServiceError};
use std::{
    io,
    os::{
        fd::{FromRawFd, OwnedFd},
        unix::process::CommandExt,
    },
    process::{ExitStatus, Stdio},
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{unix::AsyncFd, Interest},
    process::{Child, Command},
    time,
};

pub(super) struct Group {
    pub(super) child: Child,
    pub(super) pgid: i32,
    pub(super) exited: Arc<AsyncFd<OwnedFd>>,
}

impl Group {
    pub(super) fn spawn(
        command: &mut Command,
        checks: Option<Checks>,
    ) -> Result<Self, ServiceError> {
        let ppid = unsafe { libc::getpid() };
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .process_group(0);
        // SAFETY: this closure uses only process-local syscalls, in the
        // forked child before exec, with no data borrowed from the parent.
        unsafe {
            command.as_std_mut().pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != ppid {
                    return Err(io::Error::from_raw_os_error(libc::EPIPE));
                }
                if let Some(checks) = &checks {
                    checks.verify_in_child()?;
                }
                Ok(())
            });
        }
        let child = command.spawn().map_err(|error| {
            let detail = match error.raw_os_error() {
                Some(libc::ESTALE) => "A verified runtime or model file changed shortly before launch. Nothing was started; review it again.".into(),
                Some(libc::EACCES) => "Linux did not permit the worker to open its verified executable or private file handles. Nothing was started and no fallback was used.".into(),
                _ => format!("Could not start the verified native server: {error}"),
            };
            ServiceError::Failed(detail)
        })?;
        let pgid = child
            .id()
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| {
                ServiceError::Failed("No process identity was available for the new server.".into())
            })?;
        let exited = observe_exit(pgid).map_err(|e| {
            // This direct child has not been reaped; the negative PGID still
            // belongs to its owned group, even if exec finished quickly.
            let _ = signal_group(pgid, libc::SIGKILL);
            ServiceError::Failed(format!("Could not watch the owned Linux process: {e}"))
        })?;
        Ok(Self {
            child,
            pgid,
            exited: Arc::new(exited),
        })
    }

    pub(super) async fn clean(&mut self) -> Result<ExitStatus, ServiceError> {
        let clean_error = || {
            ServiceError::Failed("Could not confirm cleanup of the owned inference process. Close and restart the desktop before retrying.".into())
        };
        signal_group(self.pgid, libc::SIGTERM).map_err(|_| clean_error())?;
        let _ = time::timeout(Duration::from_millis(750), self.exited.readable()).await;
        // Retain the unreaped leader until AFTER signaling even on normal
        // exit, so we can never signal a recycled unrelated process group.
        signal_group(self.pgid, libc::SIGKILL).map_err(|_| clean_error())?;
        let status = time::timeout(Duration::from_secs(2), self.child.wait())
            .await
            .map_err(|_| clean_error())?
            .map_err(|_| clean_error())?;
        self.pgid = 0;
        Ok(status)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        if self.pgid != 0 {
            let _ = signal_group(self.pgid, libc::SIGKILL);
        }
    }
}

fn signal_group(pgid: i32, signal: i32) -> io::Result<()> {
    // SAFETY: callers hold the not-yet-reaped direct child and use its
    // private group. A successful signal targets only this managed group.
    if unsafe { libc::kill(-pgid, signal) } == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    if error.raw_os_error() == Some(libc::ESRCH) {
        Ok(())
    } else {
        Err(error)
    }
}

fn observe_exit(pid: i32) -> io::Result<AsyncFd<OwnedFd>> {
    // SAFETY: kernel allocates a new owned descriptor for this known child.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let fd = unsafe { OwnedFd::from_raw_fd(fd as i32) };
    // SAFETY: a unique, owned pidfd; no other thread registers or replaces it.
    unsafe { AsyncFd::register_with_interest(fd, Interest::READABLE) }.map_err(Into::into)
}
