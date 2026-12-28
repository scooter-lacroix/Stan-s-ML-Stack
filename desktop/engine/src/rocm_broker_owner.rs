//! One private rootless-testable native-child owner for the distro broker.
//! The installed (normal Polkit-authorized) supervisor stays single-threaded;
//! the fresh-session child owns libapt/locks and cannot execute DoInstall.
use std::{
    io,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

pub struct SharedCancel {
    flag: std::ptr::NonNull<AtomicBool>,
}
impl SharedCancel {
    pub fn new() -> io::Result<Self> {
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                std::mem::size_of::<AtomicBool>(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let flag = std::ptr::NonNull::new(raw.cast::<AtomicBool>())
            .ok_or_else(|| io::Error::other("shared cancel unavailable"))?;
        unsafe { flag.as_ptr().write(AtomicBool::new(false)) };
        Ok(Self { flag })
    }
    pub fn flag(&self) -> &AtomicBool {
        // Cross-process, lock-free one-bit cancellation on x86_64 Linux.
        unsafe { self.flag.as_ref() }
    }
    pub fn stop(&self) {
        self.flag().store(true, Ordering::Release);
    }
}
impl Drop for SharedCancel {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.flag.as_ptr().cast(), std::mem::size_of::<AtomicBool>());
        }
    }
}
fn subreaper() -> io::Result<()> {
    let mut enabled = 0i32;
    if unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) } != 0
        || unsafe { libc::prctl(libc::PR_GET_CHILD_SUBREAPER, &mut enabled, 0, 0, 0) } != 0
        || enabled != 1
    {
        return Err(io::Error::other("child subreaper unavailable"));
    }
    Ok(())
}
const WAIT: libc::c_int = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
fn status(pid: libc::pid_t) -> io::Result<Option<i32>> {
    let mut info = std::mem::MaybeUninit::<libc::siginfo_t>::zeroed();
    if unsafe { libc::waitid(libc::P_PID, pid as libc::id_t, info.as_mut_ptr(), WAIT) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let info = unsafe { info.assume_init() };
    if unsafe { info.si_pid() } == 0 {
        return Ok(None);
    }
    let result = unsafe { info.si_status() };
    Ok(Some(if info.si_code == libc::CLD_EXITED {
        result
    } else {
        -result
    }))
}
fn no_children() -> bool {
    let mut info = std::mem::MaybeUninit::<libc::siginfo_t>::zeroed();
    (unsafe { libc::waitid(libc::P_ALL, 0, info.as_mut_ptr(), WAIT) }) != 0
        && io::Error::last_os_error().raw_os_error() == Some(libc::ECHILD)
}
fn direct_children(end: Instant) -> io::Result<Vec<libc::pid_t>> {
    let path = format!("/proc/self/task/{}/children", unsafe { libc::getpid() });
    match std::fs::read_to_string(path) {
        Ok(data) => {
            return data
                .split_ascii_whitespace()
                .map(|s| {
                    s.parse::<libc::pid_t>()
                        .ok()
                        .filter(|p| *p > 0)
                        .ok_or_else(|| io::Error::other("invalid child identity"))
                })
                .collect()
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    // Some kernels omit the optional children file. Enumerate only numeric
    // proc directory names; waitid proves direct-child ownership before any
    // signal. We do not read ambient process info, arguments or environment.
    let mut result = Vec::new();
    for (i, entry) in std::fs::read_dir("/proc")?.enumerate() {
        if i >= 131_072 || Instant::now() >= end {
            return Err(io::Error::other("owned child enumeration bound"));
        }
        let entry = entry?;
        let name = entry.file_name();
        let Some(pid) = name
            .to_str()
            .and_then(|s| s.parse::<libc::pid_t>().ok())
            .filter(|p| *p > 0)
        else {
            continue;
        };
        match status(pid) {
            Ok(_) => result.push(pid),
            Err(e) if matches!(e.raw_os_error(), Some(libc::ECHILD | libc::ESRCH)) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(result)
}
fn kill_child(pid: libc::pid_t) -> io::Result<()> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    if status(pid)?.is_some() {
        return Ok(());
    }
    // PID is an unreaped direct child of this single-threaded supervisor.
    // A pidfd makes the actual signal independent of numeric PID reuse.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd < 0 {
        let e = io::Error::last_os_error();
        if e.raw_os_error() == Some(libc::ESRCH) {
            return Ok(());
        }
        return Err(e);
    }
    let fd = unsafe { OwnedFd::from_raw_fd(fd as libc::c_int) };
    if unsafe {
        libc::syscall(
            libc::SYS_pidfd_send_signal,
            fd.as_raw_fd(),
            libc::SIGKILL,
            std::ptr::null::<libc::siginfo_t>(),
            0,
        )
    } != 0
    {
        let e = io::Error::last_os_error();
        if e.raw_os_error() != Some(libc::ESRCH) {
            return Err(e);
        }
    }
    Ok(())
}
fn kill_primary_group(pid: libc::pid_t) -> io::Result<()> {
    // Never reap the original leader before handling its session/group.
    if status(pid)?.is_some() {
        return Ok(());
    }
    if unsafe { libc::getsid(pid) == pid && libc::getpgid(pid) == pid } {
        if unsafe { libc::kill(-pid, libc::SIGKILL) } != 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() != Some(libc::ESRCH) {
                return Err(e);
            }
        }
        Ok(())
    } else {
        // The child may not yet have called setsid. Never signal our or any
        // other group; only that exact still-unreaped direct child.
        kill_child(pid)
    }
}
fn reap(pid: libc::pid_t) -> io::Result<()> {
    let mut raw = 0;
    loop {
        let got = unsafe { libc::waitpid(pid, &mut raw, 0) };
        if got == pid {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}
#[derive(Debug, PartialEq, Eq)]
pub struct OwnedResult {
    pub exit: Option<i32>,
    pub clean: bool,
    pub unexpected_live_child: bool,
    pub forced: bool,
}
fn cleanup(pid: libc::pid_t, forced: bool, initial: Option<i32>) -> OwnedResult {
    let mut result = OwnedResult {
        exit: initial,
        clean: false,
        unexpected_live_child: false,
        forced,
    };
    if initial.is_none() && kill_primary_group(pid).is_err() {
        let _ = kill_child(pid);
    }
    let end = Instant::now() + Duration::from_secs(5);
    let mut leader = Some(pid);
    while Instant::now() < end {
        let Ok(children) = direct_children(end) else {
            return result;
        };
        for child in children {
            if Some(child) == leader {
                continue;
            }
            match status(child) {
                Ok(Some(_)) => {
                    if reap(child).is_err() {
                        return result;
                    }
                }
                Ok(None) => {
                    if !forced {
                        result.unexpected_live_child = true;
                    }
                    if kill_child(child).is_err() {
                        return result;
                    }
                }
                Err(e) if e.raw_os_error() == Some(libc::ECHILD) => {}
                Err(_) => return result,
            }
        }
        if let Some(p) = leader {
            match status(p) {
                Ok(Some(code)) => {
                    result.exit = Some(code);
                    if reap(p).is_err() {
                        return result;
                    }
                    leader = None; // no later signals to this numeric group
                }
                Ok(None) => {}
                Err(_) => return result,
            }
        }
        if leader.is_none() && no_children() {
            result.clean = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    result
}

/// The supervisor retains normal control-pipe ownership; only the native
/// child runs libapt. The shared flag is readable by every bounded metadata,
/// acquisition and custody stage. No parent-thread/fork races in libapt.
pub fn run_owned(
    cancel: &SharedCancel,
    deadline: Duration,
    stop_grace: Duration,
    mut poll_control: impl FnMut() -> bool,
    worker: impl FnOnce(&AtomicBool) -> i32,
) -> io::Result<OwnedResult> {
    subreaper()?;
    if !no_children() {
        return Err(io::Error::other("native supervisor not a fresh owner"));
    }
    if poll_control() || cancel.flag().load(Ordering::Acquire) {
        cancel.stop();
        return Ok(OwnedResult {
            exit: None,
            clean: true,
            unexpected_live_child: false,
            forced: false,
        });
    }
    let parent = unsafe { libc::getpid() };
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(io::Error::last_os_error());
    }
    if pid == 0 {
        // If *this supervisor itself* is abruptly killed, the primary dies;
        // no cleanup success can then be claimed. Normal client/app death
        // instead closes the control pipe and leaves the supervisor alive.
        if unsafe { libc::setsid() } != unsafe { libc::getpid() }
            || unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) } != 0
            || unsafe { libc::getppid() } != parent
            || subreaper().is_err()
        {
            unsafe { libc::_exit(97) };
        }
        let code = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| worker(cancel.flag())))
            .unwrap_or(98);
        unsafe { libc::_exit(code.clamp(0, 255)) };
    }
    let until = Instant::now() + deadline;
    let mut grace = None;
    loop {
        match status(pid) {
            Ok(Some(code)) => return Ok(cleanup(pid, false, Some(code))),
            Ok(None) => {}
            Err(_) => {
                cancel.stop();
                return Ok(cleanup(pid, true, None));
            }
        }
        if poll_control() || cancel.flag().load(Ordering::Acquire) {
            cancel.stop();
            grace.get_or_insert_with(|| Instant::now() + stop_grace);
        }
        let now = Instant::now();
        if now >= until || grace.is_some_and(|g| now >= g) {
            cancel.stop();
            return Ok(cleanup(pid, true, None));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // These actual fork/subreaper controls are one opt-in serialized test
    // process; they must not run parallel with the ordinary Cargo test harness.
    #[test]
    #[ignore = "actual owned native process lifecycle, run exact single test"]
    fn actual_owned_native_child_and_escaped_descendant() {
        // Run the whole supervisor in a separate process rather than setting
        // the test harness itself as a subreaper with other active tests.
        let parent = unsafe { libc::fork() };
        assert!(parent >= 0);
        if parent == 0 {
            let mut result = 0;
            let cancel = SharedCancel::new().unwrap();
            let normal = run_owned(
                &cancel,
                Duration::from_secs(2),
                Duration::from_millis(100),
                || false,
                |_| 17,
            )
            .unwrap();
            if normal
                != (OwnedResult {
                    exit: Some(17),
                    clean: true,
                    unexpected_live_child: false,
                    forced: false,
                })
            {
                result = 1;
            }
            let cancel = SharedCancel::new().unwrap();
            let escaped = run_owned(
                &cancel,
                Duration::from_secs(2),
                Duration::from_millis(100),
                || false,
                |_| {
                    let child = unsafe { libc::fork() };
                    if child == 0 {
                        unsafe {
                            libc::setsid();
                            libc::sleep(10);
                            libc::_exit(0)
                        }
                    }
                    if child < 0 {
                        9
                    } else {
                        std::thread::sleep(Duration::from_millis(50));
                        0
                    }
                },
            )
            .unwrap();
            if escaped.exit != Some(0) || !escaped.clean || !escaped.unexpected_live_child {
                result = 2;
            }
            let cancel = SharedCancel::new().unwrap();
            let start = Instant::now();
            let stopped = run_owned(
                &cancel,
                Duration::from_secs(2),
                Duration::from_millis(100),
                || start.elapsed() > Duration::from_millis(40),
                |flag| {
                    while !flag.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    19
                },
            )
            .unwrap();
            if stopped.exit != Some(19) || !stopped.clean || stopped.forced {
                result = 3;
            }
            let cancel = SharedCancel::new().unwrap();
            let forced = run_owned(
                &cancel,
                Duration::from_millis(80),
                Duration::from_millis(50),
                || false,
                |_| {
                    unsafe { libc::sleep(10) };
                    0
                },
            )
            .unwrap();
            if forced.exit != Some(-libc::SIGKILL) || !forced.clean || !forced.forced {
                result = 4;
            }
            unsafe { libc::_exit(result) };
        }
        let mut raw = 0;
        assert_eq!(unsafe { libc::waitpid(parent, &mut raw, 0) }, parent);
        assert!(libc::WIFEXITED(raw));
        assert_eq!(libc::WEXITSTATUS(raw), 0);
    }
}
