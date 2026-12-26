//! Owned synchronous worker group and bounded pipes. Never reap the leader
//! before signaling its exact group, even on ordinary completion.
use super::{TrainingControl, TrainingRunError as E};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    mem::MaybeUninit,
    os::{
        fd::{AsRawFd, FromRawFd, RawFd},
        unix::process::CommandExt,
    },
    process::{Child, Command, ExitStatus, Stdio},
    time::{Duration, Instant},
};

const CLEANUP_BOUND: Duration = Duration::from_secs(3);
const OUTPUT_BOUND: usize = 256 * 1024;

struct Group {
    child: Child,
    active: bool,
}
impl Group {
    fn pid(&self) -> i32 {
        self.child.id() as i32
    }
    fn observe(&self) -> Result<bool, E> {
        if !self.active || self.pid() <= 0 {
            return Err(E::CleanupUncertain);
        }
        let mut sig = MaybeUninit::<libc::sigaction>::zeroed();
        // SAFETY: our own disposition, initialized on success.
        if unsafe { libc::sigaction(libc::SIGCHLD, std::ptr::null(), sig.as_mut_ptr()) } != 0 {
            return Err(E::CleanupUncertain);
        }
        let sig = unsafe { sig.assume_init() };
        if sig.sa_sigaction == libc::SIG_IGN || sig.sa_flags & libc::SA_NOCLDWAIT != 0 {
            return Err(E::CleanupUncertain);
        }
        let mut out = MaybeUninit::<libc::siginfo_t>::zeroed();
        loop {
            // SAFETY: direct child only, WNOWAIT preserves the numeric group
            // identity until this sole owner attempts a reap.
            if unsafe {
                libc::waitid(
                    libc::P_PID,
                    self.pid() as libc::id_t,
                    out.as_mut_ptr(),
                    libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
                )
            } == 0
            {
                let pid = unsafe { out.assume_init().si_pid() };
                return Ok(pid == self.pid());
            }
            if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                return Err(E::CleanupUncertain);
            }
        }
    }
    fn signal(&self) -> Result<(), E> {
        self.observe()?;
        if unsafe { libc::getpgid(self.pid()) } != self.pid() {
            return Err(E::CleanupUncertain);
        }
        // SAFETY: the direct unreaped child reserves its private group.
        if unsafe { libc::kill(-self.pid(), libc::SIGKILL) } == 0
            || io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
        {
            Ok(())
        } else {
            Err(E::CleanupUncertain)
        }
    }
    fn live_descendants(&self) -> Result<bool, E> {
        let mut active = false;
        for (i, entry) in fs::read_dir("/proc")
            .map_err(|_| E::CleanupUncertain)?
            .enumerate()
        {
            if i >= 100_000 {
                return Err(E::CleanupUncertain);
            }
            let entry = entry.map_err(|_| E::CleanupUncertain)?;
            let name = entry.file_name();
            let Some(pid) = name.to_str().and_then(|s| s.parse::<i32>().ok()) else {
                continue;
            };
            if pid == self.pid() {
                continue;
            }
            let file = match File::open(entry.path().join("stat")) {
                Ok(file) => file,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
                    ) =>
                {
                    continue;
                }
                Err(_) => return Err(E::CleanupUncertain),
            };
            let mut raw = Vec::new();
            file.take(4097)
                .read_to_end(&mut raw)
                .map_err(|_| E::CleanupUncertain)?;
            if raw.len() > 4096 {
                return Err(E::CleanupUncertain);
            }
            let Some(end) = raw.iter().rposition(|b| *b == b')') else {
                continue; // unrelated process raced its exit
            };
            let fields: Vec<_> = raw[end + 1..]
                .split(|b| b.is_ascii_whitespace())
                .filter(|v| !v.is_empty())
                .take(3)
                .collect();
            if fields.len() != 3 {
                continue;
            }
            let pgrp = std::str::from_utf8(fields[2])
                .ok()
                .and_then(|s| s.parse::<i32>().ok());
            if pgrp == Some(self.pid()) && fields[0] != b"Z" && fields[0] != b"X" {
                active = true;
            }
        }
        Ok(active)
    }
    fn clean(&mut self) -> Result<(ExitStatus, bool), E> {
        // Even if the first census fails, attempt the exact group stop;
        // never qualify a partially observed cleanup.
        let census = self.live_descendants();
        self.signal()?;
        let deadline = Instant::now() + CLEANUP_BOUND;
        let mut saw_descendant = census.as_ref().copied().unwrap_or(false);
        let mut uncertain = census.is_err();
        loop {
            let exited = self.observe()?;
            let live = match self.live_descendants() {
                Ok(live) => live,
                Err(_) => {
                    uncertain = true;
                    false
                }
            };
            saw_descendant |= live;
            if exited && !live {
                break;
            }
            if Instant::now() >= deadline {
                return Err(E::CleanupUncertain);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        // From the first reap attempt, Drop is never allowed to signal again.
        self.active = false;
        let status = self.child.wait().map_err(|_| E::CleanupUncertain)?;
        if uncertain {
            return Err(E::CleanupUncertain);
        }
        Ok((status, saw_descendant))
    }
}
impl Drop for Group {
    fn drop(&mut self) {
        if self.active {
            let _ = self.clean();
        }
    }
}

fn nonblock(fd: RawFd) -> Result<(), E> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags == -1 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } == -1 {
        return Err(E::CleanupUncertain);
    }
    Ok(())
}

pub(super) fn pipe() -> Result<(File, File), E> {
    let mut pair = [-1; 2];
    // SAFETY: two initialized fd slots; successful call yields owned fds.
    if unsafe { libc::pipe2(pair.as_mut_ptr(), libc::O_CLOEXEC) } < 0 {
        return Err(E::Unavailable);
    }
    Ok(unsafe { (File::from_raw_fd(pair[0]), File::from_raw_fd(pair[1])) })
}

fn launch(
    command: &mut Command,
    work: &File,
    data: Option<File>,
    control: Option<&File>,
) -> Result<Group, E> {
    let cwd = work.as_raw_fd();
    let control_fd = control.map(AsRawFd::as_raw_fd);
    let parent = unsafe { libc::getpid() };
    command
        .stdin(data.map_or_else(Stdio::null, Stdio::from))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    // SAFETY: only async-signal-safe syscalls using inherited descriptors.
    // fchdir precedes replacing fd3; stdin is a separate owned descriptor.
    unsafe {
        command.pre_exec(move || {
            if libc::fchdir(cwd) != 0
                || libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) != 0
                || libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0
                || libc::getppid() != parent
            {
                return Err(io::Error::last_os_error());
            }
            libc::umask(0o077);
            if let Some(fd) = control_fd {
                if fd != 3 {
                    if libc::dup2(fd, 3) == -1 {
                        return Err(io::Error::last_os_error());
                    }
                } else if libc::fcntl(3, libc::F_SETFD, 0) == -1 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let child = command.spawn().map_err(|_| E::RuntimeFailed)?;
    Ok(Group {
        child,
        active: true,
    })
}

/// Bounded synchronous supervision; no detached reader threads and no
/// opaque child output exported to the renderer. A typed line handler may
/// send the next command on its exact owned pipe only.
pub(super) fn supervise(
    command: &mut Command,
    work: &File,
    data: Option<File>,
    control_pipe: Option<(File, File)>,
    control: &TrainingControl,
    timeout: Duration,
    mut on_line: impl FnMut(&[u8], Option<&mut File>) -> Result<(), E>,
) -> Result<bool, E> {
    if control.is_stopped() {
        return Ok(false);
    }
    let (read, mut write) = match control_pipe {
        Some((r, w)) => (Some(r), Some(w)),
        None => (None, None),
    };
    let typed = read.is_some();
    let mut group = launch(command, work, data, read.as_ref())?;
    drop(read);
    let mut stdout = group.child.stdout.take().ok_or(E::CleanupUncertain)?;
    let mut stderr = group.child.stderr.take().ok_or(E::CleanupUncertain)?;
    nonblock(stdout.as_raw_fd())?;
    nonblock(stderr.as_raw_fd())?;
    if let Some(writer) = &write {
        nonblock(writer.as_raw_fd())?;
    }
    let deadline = Instant::now() + timeout;
    let mut pending = Vec::new();
    let mut last_line = Instant::now();
    let mut total = [0usize; 2];
    let mut eof = [false; 2];
    let run = (|| -> Result<bool, E> {
        loop {
            if control.is_stopped() {
                return Ok(false);
            }
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .ok_or(E::TimedOut)?;
            if typed && last_line.elapsed() > Duration::from_secs(240) {
                return Err(E::TimedOut);
            }
            if eof[0] && eof[1] && group.observe()? {
                if typed && !pending.is_empty() {
                    return Err(E::WorkerRefused);
                }
                return Ok(true);
            }
            let mut poll = [
                libc::pollfd {
                    fd: if eof[0] { -1 } else { stdout.as_raw_fd() },
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: if eof[1] { -1 } else { stderr.as_raw_fd() },
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            let ready = unsafe {
                libc::poll(
                    poll.as_mut_ptr(),
                    2,
                    remaining.as_millis().clamp(1, 25) as i32,
                )
            };
            if ready < 0 && io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                return Err(E::RuntimeFailed);
            }
            for (i, reader) in [&mut stdout as &mut dyn Read, &mut stderr as &mut dyn Read]
                .into_iter()
                .enumerate()
            {
                if eof[i] || poll[i].revents == 0 {
                    continue;
                }
                let mut buffer = [0; 4096];
                match reader.read(&mut buffer) {
                    Ok(0) => eof[i] = true,
                    Ok(n) => {
                        total[i] = total[i].checked_add(n).ok_or(E::WorkerRefused)?;
                        if total[i] > OUTPUT_BOUND || (typed && i == 1 && total[i] > 8192) {
                            return Err(E::WorkerRefused);
                        }
                        if typed && i == 0 {
                            pending.extend_from_slice(&buffer[..n]);
                            while let Some(end) = pending.iter().position(|b| *b == b'\n') {
                                if end > 4095 {
                                    return Err(E::WorkerRefused);
                                }
                                let line: Vec<_> = pending.drain(..=end).collect();
                                on_line(&line[..end], write.as_mut())?;
                                last_line = Instant::now();
                            }
                            if pending.len() > 4095 {
                                return Err(E::WorkerRefused);
                            }
                        }
                    }
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) => {}
                    Err(_) => return Err(E::RuntimeFailed),
                }
            }
        }
    })();
    drop(write.take());
    let (status, descendants) = group.clean()?;
    let completed = run?;
    if !completed || control.is_stopped() {
        return Ok(false);
    }
    if descendants || !status.success() {
        return Err(if typed {
            E::WorkerRefused
        } else {
            E::RuntimeFailed
        });
    }
    Ok(true)
}

pub(super) fn send(writer: Option<&mut File>, action: &[u8]) -> Result<(), E> {
    writer
        .ok_or(E::WorkerRefused)?
        .write_all(action)
        .map_err(|_| E::WorkerRefused)
}
