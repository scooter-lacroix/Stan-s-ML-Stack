//! One owned child group; hold its unreaped leader through signaling.
use super::{artifact::Checks, ServiceError};
use std::{
    io,
    mem::MaybeUninit,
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

const REAP_WINDOW: Duration = Duration::from_secs(2);

#[derive(Debug)]
pub(super) struct SpawnError {
    pub(super) error: ServiceError,
    pub(super) cleanup_uncertain: bool,
}

impl From<ServiceError> for SpawnError {
    fn from(error: ServiceError) -> Self {
        Self {
            error,
            cleanup_uncertain: false,
        }
    }
}

pub(super) struct Group {
    pub(super) child: Child,
    pub(super) pgid: i32,
    pub(super) exited: Arc<AsyncFd<OwnedFd>>,
}

impl Group {
    pub(super) async fn spawn(
        command: &mut Command,
        checks: Option<Checks>,
    ) -> Result<Self, SpawnError> {
        Self::spawn_with_observer(command, checks, observe_exit).await
    }

    async fn spawn_with_observer(
        command: &mut Command,
        checks: Option<Checks>,
        observe: impl FnOnce(i32) -> io::Result<AsyncFd<OwnedFd>>,
    ) -> Result<Self, SpawnError> {
        let ppid = unsafe { libc::getpid() };
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            // Never let a library drop path signal a numeric PID after
            // failed identity/reap. Group::drop is the sole kill fallback.
            .kill_on_drop(false)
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
        // No suspension, blocking-pool move or detached owner before the
        // actual spawn. PDEATHSIG remains tied to the calling runtime thread.
        let mut child = command.spawn().map_err(|error| {
            let detail = match error.raw_os_error() {
                Some(libc::ESTALE) => "A verified runtime or model file changed shortly before launch. Nothing was started; review it again.".into(),
                Some(libc::EACCES) => "Linux did not permit the worker to open its verified executable or private file handles. Nothing was started and no fallback was used.".into(),
                _ => format!("Could not start the verified native server: {error}"),
            };
            ServiceError::Failed(detail)
        })?;
        let Some(pgid) = child.id().and_then(|id| i32::try_from(id).ok()) else {
            // No trusted group identity: never signal a numeric group.
            return Err(reap_unobserved(
                &mut child,
                None,
                "No process identity was available for the new server.".into(),
            )
            .await);
        };
        let exited = match observe(pgid) {
            Ok(exited) => exited,
            Err(error) => {
                return Err(reap_unobserved(
                    &mut child,
                    Some(pgid),
                    format!("Could not watch the owned Linux process: {error}."),
                )
                .await)
            }
        };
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
        // From the first attempt to reap, Drop must never signal this
        // numeric PGID again, including a failed or canceled wait.
        self.pgid = 0;
        time::timeout(REAP_WINDOW, self.child.wait())
            .await
            .map_err(|_| clean_error())?
            .map_err(|_| clean_error())
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        if self.pgid != 0 {
            let _ = signal_group(self.pgid, libc::SIGKILL);
        }
    }
}

async fn reap_unobserved(child: &mut Child, pgid: Option<i32>, mut detail: String) -> SpawnError {
    let signaled = pgid.is_some_and(|pgid| signal_group(pgid, libc::SIGKILL).is_ok());
    let reaped = matches!(time::timeout(REAP_WINDOW, child.wait()).await, Ok(Ok(_)));
    let cleanup_uncertain = !signaled || !reaped;
    detail.push_str(if cleanup_uncertain {
        " The process cleanup could not be confirmed. Close and restart the desktop before retrying."
    } else {
        " The owned process was stopped and reaped before it could be admitted."
    });
    SpawnError {
        error: ServiceError::Failed(detail),
        cleanup_uncertain,
    }
}

fn retainable_child(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    let mut disposition = MaybeUninit::<libc::sigaction>::zeroed();
    // SAFETY: read-only query of our own signal disposition and a writable
    // output buffer. Auto-reaping would make the numeric identity unsafe.
    if unsafe { libc::sigaction(libc::SIGCHLD, std::ptr::null(), disposition.as_mut_ptr()) } != 0 {
        return false;
    }
    let disposition = unsafe { disposition.assume_init() };
    if disposition.sa_sigaction == libc::SIG_IGN || disposition.sa_flags & libc::SA_NOCLDWAIT != 0 {
        return false;
    }
    let mut info = MaybeUninit::<libc::siginfo_t>::zeroed();
    // SAFETY: our kernel reports success only for our own direct child.
    // WNOWAIT never releases the identity; the Child remains the sole reaper.
    unsafe {
        libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            info.as_mut_ptr(),
            libc::WEXITED | libc::WNOWAIT | libc::WNOHANG,
        ) == 0
    }
}

fn signal_group(pgid: i32, signal: i32) -> io::Result<()> {
    if pgid <= 0 {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    }
    // The observer can fail after ownership is lost. Do not signal on a
    // number alone, including on the fallback Drop path.
    if !retainable_child(pgid) {
        return Err(io::Error::from_raw_os_error(libc::ECHILD));
    }
    // SAFETY: the preceding check proved our direct child, and the sole
    // unreaped Child reserves its private group identity through this call.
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
    let fd = pidfd(pid)?;
    // SAFETY: a unique, owned pidfd; no other thread registers or replaces it.
    unsafe { AsyncFd::register_with_interest(fd, Interest::READABLE) }.map_err(Into::into)
}

fn pidfd(pid: i32) -> io::Result<OwnedFd> {
    // SAFETY: kernel allocates a new owned descriptor for this known child.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: pidfd_open returned a new owned descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(fd as i32) })
}

#[cfg(test)]
mod tests;
