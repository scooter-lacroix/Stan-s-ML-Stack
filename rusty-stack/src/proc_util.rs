//! Bounded subprocess execution for hardware/component detection.
//!
//! Detection probes used to call `.output()` directly: no timeout, inheriting
//! the TUI's stdio, serially queued behind whichever process currently holds
//! `/dev/kfd`. Under load that turned a 1–2 s hardware phase into ~60 s.
//! Every detection-path subprocess goes through [`run_with_detection_timeout`]
//! instead: piped stdio, hard cap, killed-and-reaped children, and optional
//! `[hw-timing]` traces when `MLSTACK_HW_TIMING=1`.

#[cfg(all(unix, feature = "unix-deps"))]
use std::io::ErrorKind;
use std::io::Read;
use std::process::{Command, Output};
#[cfg(not(all(unix, feature = "unix-deps")))]
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Upper bound for any single detection-phase subprocess. Chosen above the
/// worst observed idle time (~1 s for a full `rocminfo`) but far below the
/// multi-second stalls seen when GPUs are contended.
pub const DETECTION_EXEC_TIMEOUT: Duration = Duration::from_secs(3);

/// Upper bound for heavyweight runtime health probes (FastVideo / vLLM
/// detection): they legitimately import torch + native extensions, which can
/// take tens of seconds cold — but must never hang indefinitely behind a busy
/// `/dev/kfd`.
pub const HEAVY_PROBE_EXEC_TIMEOUT: Duration = Duration::from_secs(45);

/// Maximum captured bytes per stream. Pipes are drained to avoid deadlock, but
/// exceeding this cap invalidates the result so callers cannot consume a
/// truncated hardware inventory as if it were complete.
const CAPTURE_LIMIT: usize = 1024 * 1024;

#[cfg(not(all(unix, feature = "unix-deps")))]
struct CapturedStream {
    bytes: Vec<u8>,
    truncated: bool,
}

fn hw_timing_enabled() -> bool {
    std::env::var("MLSTACK_HW_TIMING").ok().as_deref() == Some("1")
}

/// Cheap-path wrapper: [`DETECTION_EXEC_TIMEOUT`] cap.
pub fn run_with_detection_timeout(cmd: &mut Command, label: &str) -> Option<Output> {
    run_command_timeout(cmd, label, DETECTION_EXEC_TIMEOUT)
}

/// Drain one piped stream to EOF on its own thread.
///
/// One `std::thread` per stream is the minimal std-only way to read both pipes
/// while waiting for the child. Without it a probe that writes more than the
/// kernel's pipe buffer (~64 KiB) blocks in `write(2)` waiting for a reader, so
/// it never exits and the helper reports a timeout with its output discarded.
/// `None` means the stream was never piped, which yields an empty reader.
#[cfg(not(all(unix, feature = "unix-deps")))]
fn spawn_reader<R: Read + Send + 'static>(
    pipe: Option<R>,
) -> JoinHandle<std::io::Result<CapturedStream>> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut truncated = false;
        match pipe {
            Some(mut pipe) => {
                let mut chunk = [0u8; 8192];
                loop {
                    let n = pipe.read(&mut chunk)?;
                    if n == 0 {
                        break;
                    }
                    let take = CAPTURE_LIMIT.saturating_sub(buf.len()).min(n);
                    buf.extend_from_slice(&chunk[..take]);
                    truncated |= take < n;
                    // Continue reading after reaching the cap to prevent pipe deadlock.
                }
                Ok(CapturedStream {
                    bytes: buf,
                    truncated,
                })
            }
            None => Ok(CapturedStream {
                bytes: buf,
                truncated,
            }),
        }
    })
}

/// How long the timeout path waits for the readers to hit EOF after the
/// deadline before giving up on them.
///
/// Signal-first: the whole group is SIGKILLed and our own child is reaped in
/// `run_command_timeout`, so the one writer this helper cannot reach is a
/// descendant that inherited the pipes and whose pid it never saw.
///
/// It is deliberately small and independent of `limit`: the entire point of
/// this module is that a wedged probe returns *at* its deadline, and an
/// unbounded reader `join()` is what let a 100 ms deadline return after ~2 s
/// (the [REGRESSION] this constant exists to prevent).
const READER_EOF_GRACE: Duration = Duration::from_millis(200);

/// The `sh -c` script that SIGKILLs a whole process group, given the leader pid
/// as `$1`.
///
/// One definition, used by both the kill path and its test: the test must
/// exercise the SHIPPED string, not a copy that can drift away from it.
///
/// NO `--` END-OF-OPTIONS MARKER. dash's builtin rejects it: `kill -KILL --
/// -1234` prints `kill: Illegal number: -` and signals nothing. dash is /bin/sh
/// on Debian/Ubuntu, which is most of where this stack installs, so the marker
/// made the no-`unix-deps` path a no-op. The leader then survived, the
/// following `child.wait()` blocked on the original command, and the deadline
/// was bypassed entirely (a 100 ms probe of `sleep 1` took ~1 s). The pid is
/// numeric by construction (it came from `Child::id`), so it can never be
/// mistaken for an option and needs no marker.
#[cfg(unix)]
const GROUP_KILL_SH: &str = "kill -KILL -\"$1\"";

/// SIGKILL the probe's whole process group.
///
/// The leader is spawned with `process_group(0)`, so its pid doubles as its
/// group id — and that id stays valid *as a group id* after the leader itself
/// exits (a group only disappears with its last member), which is exactly the
/// case a FastVideo per-GPU child creates by outliving its parent.
///
/// The signal is available in every configuration, because "a descendant is
/// holding the pipe open" is not a unix-with-optional-feature problem: if the
/// descendant survives, the leader dies while something still writes into a
/// pipe nobody can close, and the reader side is what has to be bounded (see
/// `join_bounded`). With `unix-deps` this is an in-process `kill(2)`; without
/// it `sh` makes the same syscall from its own process — still no fork of a
/// text-mode `kill` client, and a missing `PATH` entry cannot turn the signal
/// into a silent no-op the way `Command::new("kill")` did.
fn kill_probe_group(leader_pid: u32) -> bool {
    #[cfg(all(unix, feature = "unix-deps"))]
    // SIGKILL, not SIGTERM: the probe is already past its budget, and a python
    // descendant that catches or ignores TERM would keep holding /dev/kfd.
    unsafe {
        libc::kill(-(leader_pid as libc::pid_t), libc::SIGKILL) == 0
    }
    #[cfg(all(unix, not(feature = "unix-deps")))]
    {
        // `sh` parses `-"$1"` and calls kill(-pid, SIGKILL) in its own process,
        // so this std-only path reaches the whole group without depending on a
        // specific `kill` binary being on `PATH`.
        Command::new("/bin/sh")
            .arg("-c")
            .arg(GROUP_KILL_SH)
            .arg("sh")
            .arg(leader_pid.to_string())
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        // `process_group` is unix-only (see `run_command_timeout`), so on this
        // target a probe has no group of its own to signal and nothing here can
        // reach a descendant. The bound is `join_bounded`, not cleanup, and
        // claiming a kill that never happens would be a lie.
        let _ = leader_pid;
        false
    }
}

/// `join()` `handle` only if it finished before `deadline`; otherwise leave it
/// detached.
///
/// A thread blocked in `read(2)` cannot be cancelled from outside and has no
/// read timeout, so "wait for the reader" is unbounded waiting by construction.
/// The thread ends when the last writer closes the pipe; its handle is dropped
/// here rather than joined, so it is never leaked into an unbounded `join` and
/// the OS reclaims it at process exit if the writer outlives us.
#[cfg(not(all(unix, feature = "unix-deps")))]
fn join_bounded<T>(
    handle: JoinHandle<std::io::Result<T>>,
    deadline: Instant,
) -> Option<std::io::Result<T>> {
    loop {
        if handle.is_finished() {
            return handle.join().ok();
        }
        let now = Instant::now();
        if now >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(10).min(deadline - now));
    }
}

/// Accept probe output only when the leader's status and both pipes' EOFs
/// were observed within the budget. Failure closes the pipes before bounded,
/// best-effort process group and leader cleanup.
#[cfg(all(unix, feature = "unix-deps"))]
pub fn run_command_timeout(cmd: &mut Command, label: &str, limit: Duration) -> Option<Output> {
    use std::os::unix::io::AsRawFd;
    use std::os::unix::process::CommandExt;
    use std::process::Child;

    enum Failure {
        Timeout,
        OutputLimit,
        Read,
        Wait,
    }

    fn set_nonblocking<P: AsRawFd>(pipe: &P) -> std::io::Result<()> {
        let fd = pipe.as_raw_fd();
        // SAFETY: fcntl only reads/updates flags for this live child pipe fd.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: setting O_NONBLOCK on our owned pipe fd is safe; the child
        // owns the opposite end and gets its own open-file description.
        if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    // Return true if we consumed the whole read batch. In that case, check
    // the other pipe and the deadline before resuming, without an idle sleep.
    fn drain<P: Read>(pipe: &mut Option<P>, capture: &mut Vec<u8>) -> Result<bool, Failure> {
        let Some(reader) = pipe.as_mut() else {
            return Ok(false);
        };
        let mut chunk = [0u8; 8192];
        for _ in 0..16 {
            match reader.read(&mut chunk) {
                Ok(0) => {
                    pipe.take();
                    return Ok(false);
                }
                Ok(n) => {
                    if n > CAPTURE_LIMIT - capture.len() {
                        return Err(Failure::OutputLimit);
                    }
                    capture.extend_from_slice(&chunk[..n]);
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(false),
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(_) => return Err(Failure::Read),
            }
        }
        Ok(true)
    }

    fn terminate_and_reap(child: &mut Child) {
        if !kill_probe_group(child.id()) {
            let _ = child.kill();
        }
        let reap_deadline = Instant::now() + READER_EOF_GRACE;
        loop {
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) => {}
            }
            let now = Instant::now();
            if now >= reap_deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(5).min(reap_deadline - now));
        }
    }

    let timing = hw_timing_enabled();
    let start = Instant::now();
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    cmd.process_group(0);
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(_) => {
            if timing {
                eprintln!("[hw-timing] {label} spawn failed");
            }
            return None;
        }
    };
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    if stdout.as_ref().is_some_and(|p| set_nonblocking(p).is_err())
        || stderr.as_ref().is_some_and(|p| set_nonblocking(p).is_err())
    {
        drop(stdout);
        drop(stderr);
        terminate_and_reap(&mut child);
        return None;
    }
    let mut out = Vec::new();
    let mut err = Vec::new();
    let mut status = None;
    let result = (|| loop {
        if start.elapsed() >= limit {
            return Err(Failure::Timeout);
        }
        let stdout_busy = drain(&mut stdout, &mut out)?;
        if start.elapsed() >= limit {
            return Err(Failure::Timeout);
        }
        let stderr_busy = drain(&mut stderr, &mut err)?;
        if status.is_none() {
            status = child.try_wait().map_err(|_| Failure::Wait)?;
        }
        let elapsed = start.elapsed();
        if elapsed >= limit {
            return Err(Failure::Timeout);
        }
        if let (Some(status), None, None) = (status, &stdout, &stderr) {
            return Ok(status);
        }
        if !stdout_busy && !stderr_busy {
            std::thread::sleep(Duration::from_millis(5).min(limit - elapsed));
        }
    })();
    let status = match result {
        Ok(status) => status,
        Err(failure) => {
            // Cancel both reads immediately, including when surviving
            // descendants are still holding the opposite ends open.
            drop(stdout);
            drop(stderr);
            terminate_and_reap(&mut child);
            if let Failure::OutputLimit = failure {
                eprintln!(
                    "[hw-probe] {label} output exceeded {CAPTURE_LIMIT} bytes; rejecting truncated result"
                );
            } else if timing {
                let reason = match failure {
                    Failure::Timeout => "TIMEOUT",
                    Failure::Read => "read error",
                    Failure::Wait => "wait error",
                    Failure::OutputLimit => unreachable!(),
                };
                eprintln!("[hw-timing] {label} {reason} after {:?}", start.elapsed());
            }
            return None;
        }
    };
    let output = Output {
        status,
        stdout: out,
        stderr: err,
    };
    if timing {
        eprintln!(
            "[hw-timing] {label} ok={} {:?}",
            output.status.success(),
            start.elapsed()
        );
    }
    Some(output)
}

/// Targets without the Unix libc feature fallback: readers are polled with a bounded join,
/// but a blocking OS pipe read cannot be cancelled on these targets. Therefore
/// this fallback makes no guarantee that descendants holding inherited pipe
/// descriptors do not leave detached reader threads until those writers exit.
#[cfg(not(all(unix, feature = "unix-deps")))]
pub fn run_command_timeout(cmd: &mut Command, label: &str, limit: Duration) -> Option<Output> {
    let timing = hw_timing_enabled();
    let start = Instant::now();
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());

    // Own process group, configured BEFORE `spawn`: `process_group` only
    // applies to the next spawn, so setting it on an already-running child (as
    // this used to) is a silent no-op — and the timeout's group kill then has
    // no group to signal, so descendants survive holding /dev/kfd.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(_) => {
            if timing {
                eprintln!("[hw-timing] {label} spawn failed");
            }
            return None;
        }
    };

    // Both pipes are drained on their own threads while we wait: a probe that
    // writes more than the ~64 KiB pipe buffer blocks in `write(2)` until
    // someone reads, so it never exits, so `try_wait` never reports an exit.
    // The old loop called that a timeout and threw the output away.
    let stdout_reader = spawn_reader(child.stdout.take());
    let stderr_reader = spawn_reader(child.stderr.take());

    let deadline = start + limit;
    // Success means BOTH the leader has exited and both readers have hit EOF,
    // all before `limit`. Leader exit alone is not enough: a descendant can
    // still hold the write ends open, which is what let the old trailing
    // `wait_with_output()` block indefinitely past the deadline.
    let mut status = None;
    let mut finished = false;
    let mut wait_error = false;
    while !finished {
        if status.is_none() {
            match child.try_wait() {
                Ok(Some(exited)) => status = Some(exited),
                Ok(None) => {}
                Err(_) => {
                    wait_error = true;
                    break;
                }
            }
        }
        // Completion is only accepted *before* the deadline. The poll interval
        // below can overshoot `limit` by up to one tick, so a probe finishing
        // in that window (last poll 2 990 ms, next 3 015 ms against a 3 s cap)
        // used to be reported as a success even though it overran its budget.
        if status.is_some() && stdout_reader.is_finished() && stderr_reader.is_finished() {
            if Instant::now() < deadline {
                finished = true;
            }
            break;
        }
        // Sleep only until the deadline, never a whole tick past it: the old
        // fixed 25 ms sleep was what carried the wake-up beyond `limit`.
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(25).min(deadline - now));
    }

    if !finished {
        // Timeout, wait error, or a descendant still holding the pipes open.
        // Kill the whole group (FastVideo spawns per-GPU children) so every
        // write end we can reach closes, then reap the leader. Never a
        // partially-read success.
        let group_killed = kill_probe_group(child.id());
        if !group_killed {
            // The group signal can fail (e.g. process already exited or OS
            // permission error). Still attempt the direct leader kill.
            let _ = child.kill();
        }
        // Never call wait() without a bound. try_wait both reaps an exited
        // leader and gives the OS a short opportunity to deliver SIGKILL.
        let reap_deadline = Instant::now() + READER_EOF_GRACE;
        loop {
            match child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) if Instant::now() < reap_deadline => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Ok(None) => break,
            }
        }
        // Bounded, because the readers can outlive every signal: an unreaped
        // descendant that inherited the pipes, or a target where nothing here
        // can signal a group at all (no `process_group`), keeps a reader in
        // `read(2)` until it decides to exit. Joining those unboundedly returned
        // ~2 s for a 100 ms deadline and never returned at all for a probe that
        // wedged one of its children — so past `READER_EOF_GRACE` the handles are
        // dropped, the threads detach, and the timeout is reported on time.
        let _ = join_bounded(stdout_reader, deadline + READER_EOF_GRACE);
        let _ = join_bounded(stderr_reader, deadline + READER_EOF_GRACE);
        if timing {
            if wait_error {
                eprintln!("[hw-timing] {label} wait error");
            } else {
                eprintln!("[hw-timing] {label} TIMEOUT after {:?}", start.elapsed());
            }
        }
        return None;
    }

    let (stdout, stderr) = match (stdout_reader.join(), stderr_reader.join()) {
        (Ok(Ok(stdout)), Ok(Ok(stderr))) if !stdout.truncated && !stderr.truncated => {
            (stdout.bytes, stderr.bytes)
        }
        (Ok(Ok(_)), Ok(Ok(_))) => {
            eprintln!("[hw-probe] {label} output exceeded {CAPTURE_LIMIT} bytes; rejecting truncated result");
            return None;
        }
        // A reader panicked or the pipe read failed: what we have is not what
        // the probe produced, so this is not a success.
        _ => return None,
    };
    let output = Output {
        status: status?,
        stdout,
        stderr,
    };
    if timing {
        eprintln!(
            "[hw-timing] {label} ok={} {:?}",
            output.status.success(),
            start.elapsed()
        );
    }
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn returns_output_within_limit() {
        let mut cmd = Command::new("echo");
        cmd.arg("hello");
        let out = run_with_detection_timeout(&mut cmd, "test-echo").expect("echo must run");
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hello");
    }

    #[cfg(unix)]
    #[test]
    fn times_out_and_kills_runaway() {
        let mut cmd = Command::new("sleep");
        cmd.arg("30");
        let started = Instant::now();
        let out = run_with_detection_timeout(&mut cmd, "test-sleep");
        assert!(out.is_none(), "long sleep must be killed");
        assert!(started.elapsed() < DETECTION_EXEC_TIMEOUT + Duration::from_secs(2));
    }

    #[cfg(unix)]
    #[test]
    fn repeated_timeouts_drop_pipe_owners_and_later_capture_still_works() {
        for index in 0..3 {
            let mut cmd = Command::new("sleep");
            cmd.arg("30");
            let started = Instant::now();
            assert!(run_command_timeout(
                &mut cmd,
                "test-repeated-timeout",
                Duration::from_millis(50)
            )
            .is_none());
            assert!(
                started.elapsed() < Duration::from_secs(1),
                "timeout {index} exceeded its bounded cleanup window"
            );
        }
        let mut cmd = Command::new("printf");
        cmd.arg("capture-after-timeouts");
        let output = run_command_timeout(
            &mut cmd,
            "test-capture-after-timeouts",
            Duration::from_secs(1),
        )
        .expect("later capture should still work after repeated timeouts");
        assert_eq!(output.stdout, b"capture-after-timeouts");
    }

    #[test]
    fn missing_binary_is_none_not_panic() {
        let mut cmd = Command::new("definitely-not-a-binary-rusty-stack");
        assert!(run_with_detection_timeout(&mut cmd, "test-missing").is_none());
    }

    /// A probe that writes more than the kernel's ~64 KiB pipe buffer, but
    /// remains under our capture cap, must still return its complete output.
    #[cfg(unix)]
    #[test]
    fn drains_complete_stdout_above_pipe_buffer() {
        const LINES: usize = 1 << 15; // 32_768 lines x 5 bytes = 160 KiB
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(format!("yes abcd | head -n {LINES}"));
        let started = Instant::now();
        let out = run_with_detection_timeout(&mut cmd, "test-verbose-stdout")
            .expect("a verbose probe that finishes in time must not be dropped");
        assert!(out.status.success());
        assert_eq!(
            out.stdout.len(),
            LINES * 5,
            "entire under-cap output must be captured"
        );
        assert!(started.elapsed() < DETECTION_EXEC_TIMEOUT);
    }

    /// Same complete-drain guarantee on stderr; stdout-only fixes must not pass.
    #[cfg(unix)]
    #[test]
    fn drains_complete_stderr_above_pipe_buffer() {
        const LINES: usize = 1 << 15;
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(format!("yes abcd | head -n {LINES} >&2"));
        let out = run_with_detection_timeout(&mut cmd, "test-verbose-stderr")
            .expect("a verbose stderr probe that finishes in time must not be dropped");
        assert!(out.status.success());
        assert_eq!(
            out.stderr.len(),
            LINES * 5,
            "entire under-cap output must be captured"
        );
    }

    /// A truncated inventory is not an output result, on either stream.
    #[cfg(unix)]
    #[test]
    fn rejects_truncated_stdout_and_stderr() {
        const LINES: usize = 1 << 18; // > 1 MiB on either pipe
        for (label, redirection) in [
            ("test-truncated-stdout", ""),
            ("test-truncated-stderr", " >&2"),
        ] {
            let mut cmd = Command::new("sh");
            cmd.arg("-c")
                .arg(format!("yes abcd | head -n {LINES}{redirection}"));
            let out = run_with_detection_timeout(&mut cmd, label);
            assert!(out.is_none(), "over-cap {label} must fail closed");
        }
    }

    #[cfg(all(unix, feature = "unix-deps"))]
    #[test]
    fn output_cap_rejects_without_waiting_for_the_probe_deadline() {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("yes abcd | head -n 262144; sleep 30");
        let limit = Duration::from_secs(10);
        let started = Instant::now();
        assert!(run_command_timeout(&mut cmd, "test-output-cap-immediate", limit).is_none());
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "reject at the output cap even when the probe has not exited"
        );
    }

    #[cfg(all(unix, feature = "unix-deps"))]
    #[test]
    fn fast_probe_cannot_return_output_with_an_expired_budget() {
        for _ in 0..3 {
            let mut cmd = Command::new("printf");
            cmd.arg("too late");
            assert!(run_command_timeout(&mut cmd, "test-expired-budget", Duration::ZERO).is_none());
        }
    }

    /// The leader is only half the probe: FastVideo spawns per-GPU children that
    /// keep `/dev/kfd` busy. This proves the timeout reaps the *group*.
    #[cfg(all(unix, feature = "unix-deps"))]
    #[test]
    fn timeout_kills_descendants_not_just_the_leader() {
        // `sh` backgrounds a long sleep and then waits, so the descendant is
        // what holds the probe open. Killing the leader alone would leave it
        // running — the exact orphan the module doc claims to prevent.
        let pid_file = std::env::temp_dir().join(format!(
            "rusty-stack-proc-util-group-{}.pid",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&pid_file);

        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(format!(
            "sleep 60 & echo $! > '{}'; wait",
            pid_file.display()
        ));
        assert!(
            run_with_detection_timeout(&mut cmd, "test-group-kill").is_none(),
            "a probe past the limit must report failure"
        );

        let descendant: libc::pid_t = std::fs::read_to_string(&pid_file)
            .expect("the descendant pid must be recorded")
            .trim()
            .parse()
            .expect("the descendant pid must parse");
        let _ = std::fs::remove_file(&pid_file);

        // Liveness, not exit status: nothing reaps on our behalf, so this asks
        // the kernel whether a task still exists at that pid (kill(pid, 0)).
        for _ in 0..80 {
            if unsafe { libc::kill(descendant, 0) } != 0 {
                return;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        panic!(
            "descendant {descendant} survived the timeout — the process group was never signalled"
        );
    }

    /// The std-only group-kill form must actually signal, and must not use the
    /// `--` end-of-options marker.
    ///
    /// `kill -KILL -- -PID` is accepted by bash's builtin but REJECTED by dash's
    /// (`kill: Illegal number: -`), so a matrix run on a bash host hid the bug
    /// entirely. dash is /bin/sh on Debian/Ubuntu — most of the install base —
    /// and there the marker made the no-`unix-deps` path a silent no-op: the
    /// leader survived, the following `child.wait()` blocked on the original
    /// command, and the deadline was bypassed (a 100 ms probe of `sleep 1` took
    /// ~1 s).
    ///
    /// Two arms, because they cover different hosts:
    /// 1. PORTABLE — the shipped string must contain no `--` marker. Runs
    ///    everywhere and is what fails on a bash-only machine.
    /// 2. dash — when dash exists, run the shipped string and prove the target
    ///    actually died. Skipped (with a note) where dash is not installed,
    ///    because bash cannot disprove the dash behaviour.
    #[cfg(unix)]
    #[test]
    fn group_kill_form_is_accepted_by_dash_builtin() {
        use std::os::unix::process::CommandExt;

        // Arm 1: the property itself, checkable on any host.
        assert!(
            !GROUP_KILL_SH.contains("--"),
            "GROUP_KILL_SH must not pass an end-of-options marker, or dash's \
             builtin rejects it and the group is never signalled: {GROUP_KILL_SH:?}"
        );

        // Arm 2: behavioural proof where dash actually exists.
        let dash = ["/bin/dash", "/usr/bin/dash"]
            .iter()
            .find(|p| std::path::Path::new(p).exists());
        let Some(dash) = dash else {
            eprintln!(
                "note: dash is not installed here (/bin/sh is not dash), so the \
                 behavioural arm is skipped; arm 1 still guards the form"
            );
            return;
        };

        // Own process group, exactly like `run_command_timeout` sets up: the
        // child's pgid is its pid, so `-pid` names it.
        let mut cmd = Command::new("sleep");
        cmd.arg("60").process_group(0);
        let mut leader = cmd.spawn().expect("sleep must spawn");
        let pid = leader.id();

        let out = Command::new(dash)
            .arg("-c")
            .arg(GROUP_KILL_SH)
            .arg("sh")
            .arg(pid.to_string())
            .output()
            .expect("dash must run");
        assert!(
            out.status.success(),
            "dash rejected {GROUP_KILL_SH:?} ({}) — the probe would never die: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );

        // Syntax acceptance is not the property we care about: the signal is.
        let exited = leader.wait().expect("the leader must be reapable");
        assert!(
            !exited.success(),
            "the leader survived a successful dash kill, so nothing was signalled"
        );
    }
}
