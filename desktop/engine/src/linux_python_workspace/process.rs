use super::Error;
use std::{
    fs::File,
    io::{self, Read},
    mem::MaybeUninit,
    os::{fd::AsRawFd, unix::process::CommandExt},
    path::Path,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

struct Running {
    child: Child,
    can_signal: bool,
}

impl Running {
    fn id(&self) -> i32 {
        self.child.id() as i32
    }

    /// Probe our direct child without reaping its group leader.
    fn exited(&self) -> io::Result<bool> {
        let mut data = MaybeUninit::<libc::siginfo_t>::zeroed();
        let result = loop {
            // SAFETY: P_PID restricts lookup to this direct child. The
            // buffer remains live; WNOWAIT retains the kernel identity.
            let result = unsafe {
                libc::waitid(
                    libc::P_PID,
                    self.id() as u32,
                    data.as_mut_ptr(),
                    libc::WEXITED | libc::WNOWAIT | libc::WNOHANG,
                )
            };
            if result == 0 {
                break Ok(());
            }
            let error = io::Error::last_os_error();
            if error.kind() != io::ErrorKind::Interrupted {
                break Err(error);
            }
        };
        result?;
        // SAFETY: waitid filled the structure; zero pid means still running.
        Ok(unsafe { data.assume_init().si_pid() } == self.id())
    }

    fn stop_group(&mut self) -> Result<(), Error> {
        if !self.can_signal {
            return Err(Error::CleanupUncertain);
        }
        let mut disposition = MaybeUninit::<libc::sigaction>::zeroed();
        // SAFETY: read our own disposition without modifying it.
        if unsafe { libc::sigaction(libc::SIGCHLD, std::ptr::null(), disposition.as_mut_ptr()) }
            != 0
        {
            return Err(Error::CleanupUncertain);
        }
        // SAFETY: sigaction succeeded and initialized the buffer.
        let disposition = unsafe { disposition.assume_init() };
        if disposition.sa_sigaction == libc::SIG_IGN
            || disposition.sa_flags & libc::SA_NOCLDWAIT != 0
            || self.id() <= 0
            || self.exited().is_err()
        {
            return Err(Error::CleanupUncertain);
        }
        // SAFETY: process_group(0) and still-unreaped direct child identify
        // this exact group's reserved PID, never an unrelated process.
        if unsafe { libc::kill(-self.id(), libc::SIGKILL) } == 0
            || io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
        {
            Ok(())
        } else {
            Err(Error::CleanupUncertain)
        }
    }

    fn wait(&mut self) -> Result<std::process::ExitStatus, Error> {
        self.can_signal = false;
        loop {
            match self.child.wait() {
                Ok(status) => return Ok(status),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(Error::CleanupUncertain),
            }
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        if self.can_signal {
            let _ = self.stop_group();
            let _ = self.wait();
        }
    }
}

fn drain(input: &mut (impl Read + AsRawFd), total: &mut Vec<u8>) -> Result<bool, Error> {
    let mut buffer = [0; 2048];
    match input.read(&mut buffer) {
        Ok(0) => Ok(true),
        Ok(n) if total.len() + n <= 16_384 => {
            total.extend_from_slice(&buffer[..n]);
            Ok(false)
        }
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
            ) =>
        {
            Ok(false)
        }
        _ => Err(Error::PythonFailed),
    }
}

/// Opaque, bounded output even on error; never returned to the renderer.
pub(super) fn run(
    exe: &Path,
    args: &[&str],
    work: &File,
    scratch_home: &Path,
    timeout: Duration,
    canceled: &impl Fn() -> bool,
) -> Result<Vec<u8>, Error> {
    run_as(
        Program {
            exe,
            logical_name: None,
        },
        args,
        work,
        scratch_home,
        timeout,
        canceled,
    )
}

pub(super) struct Program<'a> {
    pub exe: &'a Path,
    pub logical_name: Option<&'a Path>,
}

pub(super) fn run_as(
    program: Program<'_>,
    args: &[&str],
    work: &File,
    scratch_home: &Path,
    timeout: Duration,
    canceled: &impl Fn() -> bool,
) -> Result<Vec<u8>, Error> {
    if canceled() {
        return Err(Error::Stopped);
    }
    let fd = work.as_raw_fd();
    // SAFETY: this File remains live until wait/reap and fchdir is
    // async-signal-safe. No resolution or allocation in the fork callback.
    let mut command = Command::new(program.exe);
    if let Some(logical_name) = program.logical_name {
        command.arg0(logical_name);
    }
    unsafe {
        command.pre_exec(move || {
            if libc::fchdir(fd) == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        });
    }
    command
        .args(args)
        .process_group(0)
        .env_clear()
        .env("LC_ALL", "C.UTF-8")
        .env("HOME", scratch_home)
        .env("PIP_NO_INDEX", "1")
        .env("PIP_CONFIG_FILE", "/dev/null")
        .env("PIP_DISABLE_PIP_VERSION_CHECK", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let until = Instant::now() + timeout;
    let mut child = Running {
        child: command.spawn().map_err(|_| Error::PythonFailed)?,
        can_signal: true,
    };
    let mut out = child.child.stdout.take().ok_or(Error::CleanupUncertain)?;
    let mut err = child.child.stderr.take().ok_or(Error::CleanupUncertain)?;
    for fd in [out.as_raw_fd(), err.as_raw_fd()] {
        // SAFETY: each fd is an owned pipe kept alive through this call.
        if unsafe { libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK) } == -1 {
            return Err(Error::CleanupUncertain);
        }
    }
    let mut output = Vec::new();
    let mut discarded = Vec::new();
    let (mut out_eof, mut err_eof) = (false, false);
    let admitted = (|| -> Result<(), Error> {
        loop {
            if canceled() {
                return Err(Error::Stopped);
            }
            let remaining = until
                .checked_duration_since(Instant::now())
                .ok_or(Error::TimedOut)?;
            if out_eof && err_eof && child.exited().map_err(|_| Error::CleanupUncertain)? {
                return Ok(());
            }
            let (stdout, stderr) = ready(&out, &err, remaining, (out_eof, err_eof))?;
            if stdout {
                out_eof = drain(&mut out, &mut output)?;
            }
            if stderr {
                err_eof = drain(&mut err, &mut discarded)?;
            }
        }
    })();
    // Confirm exact group cleanup before returning cancel, failure, or success.
    // In particular ensurepip owns a pip subprocess, not just its leader.
    let signaled = child.stop_group();
    let status = child.wait()?;
    signaled?;
    if !out_eof || !err_eof {
        let wait = Instant::now() + Duration::from_secs(2);
        loop {
            if out_eof && err_eof {
                break;
            }
            let left = wait
                .checked_duration_since(Instant::now())
                .ok_or(Error::CleanupUncertain)?;
            let (stdout, stderr) =
                ready(&out, &err, left, (out_eof, err_eof)).map_err(|_| Error::CleanupUncertain)?;
            let mut scratch = [0u8; 4096];
            if stdout {
                out_eof = out.read(&mut scratch).is_ok_and(|n| n == 0);
            }
            if stderr {
                err_eof = err.read(&mut scratch).is_ok_and(|n| n == 0);
            }
        }
    }
    admitted?;
    if canceled() {
        return Err(Error::Stopped);
    }
    if status.success() {
        Ok(output)
    } else {
        Err(Error::PythonFailed)
    }
}

fn ready(
    out: &impl AsRawFd,
    err: &impl AsRawFd,
    remaining: Duration,
    (out_eof, err_eof): (bool, bool),
) -> Result<(bool, bool), Error> {
    let mut poll = [
        libc::pollfd {
            fd: if out_eof { -1 } else { out.as_raw_fd() },
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: if err_eof { -1 } else { err.as_raw_fd() },
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    // SAFETY: the two initialized slots and owned pipe handles are live.
    let count = unsafe {
        libc::poll(
            poll.as_mut_ptr(),
            2,
            remaining.as_millis().clamp(1, 25) as i32,
        )
    };
    if count < 0 && io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
        return Err(Error::PythonFailed);
    }
    Ok((poll[0].revents != 0, poll[1].revents != 0))
}
