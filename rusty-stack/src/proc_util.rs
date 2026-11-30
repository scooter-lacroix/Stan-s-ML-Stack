//! Bounded subprocess execution for hardware/component detection.
//!
//! Detection probes used to call `.output()` directly: no timeout, inheriting
//! the TUI's stdio, serially queued behind whichever process currently holds
//! `/dev/kfd`. Under load that turned a 1–2 s hardware phase into ~60 s.
//! Every detection-path subprocess goes through [`run_with_detection_timeout`]
//! instead: piped stdio, hard cap, killed-and-reaped children, and optional
//! `[hw-timing]` traces when `MLSTACK_HW_TIMING=1`.

use std::io::Read;
use std::process::{Command, Output};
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
fn spawn_reader<R: Read + Send + 'static>(pipe: Option<R>) -> JoinHandle<std::io::Result<Vec<u8>>> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        match pipe {
            Some(mut pipe) => pipe.read_to_end(&mut buf).map(|_| buf),
            None => Ok(buf),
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
fn kill_probe_group(leader_pid: u32) {
    #[cfg(all(unix, feature = "unix-deps"))]
    // SIGKILL, not SIGTERM: the probe is already past its budget, and a python
    // descendant that catches or ignores TERM would keep holding /dev/kfd.
    unsafe {
        libc::kill(-(leader_pid as libc::pid_t), libc::SIGKILL);
    }
    #[cfg(all(unix, not(feature = "unix-deps")))]
    {
        // `sh` parses `-"$1"` and calls kill(-pid, SIGKILL) in its own process,
        // so this std-only path reaches the whole group without depending on a
        // specific `kill` binary being on `PATH`.
        let _ = Command::new("sh")
            .arg("-c")
            .arg(GROUP_KILL_SH)
            .arg("sh")
            .arg(leader_pid.to_string())
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    #[cfg(not(unix))]
    {
        // `process_group` is unix-only (see `run_command_timeout`), so on this
        // target a probe has no group of its own to signal and nothing here can
        // reach a descendant. The bound is `join_bounded`, not cleanup, and
        // claiming a kill that never happens would be a lie.
        let _ = leader_pid;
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

/// Run `cmd`, hard-capped at `limit`; children run in their own process group
/// so a timeout kills the whole probe tree (e.g. FastVideo's per-GPU children).
///
/// Returns `None` on timeout, spawn failure, or wait error — callers treat it
/// exactly like the previous non-success `.output()` paths (skip enrichment).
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
        kill_probe_group(child.id());
        // Unconditional, and no `child.kill()` first. Reaping always closes our
        // own copies of the pipe fds — skipping it on the already-exited path is
        // what left the readers waiting on a writer that would never close.
        // `kill()` after the group SIGKILL is dead weight: it only reaches the
        // leader, which the group signal has already hit, so its ignored error
        // was measuring nothing.
        let _ = child.wait();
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
        (Ok(Ok(stdout)), Ok(Ok(stderr))) => (stdout, stderr),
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

    #[test]
    fn returns_output_within_limit() {
        let mut cmd = Command::new("echo");
        cmd.arg("hello");
        let out = run_with_detection_timeout(&mut cmd, "test-echo").expect("echo must run");
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "hello");
    }

    #[test]
    fn times_out_and_kills_runaway() {
        let mut cmd = Command::new("sleep");
        cmd.arg("30");
        let started = Instant::now();
        let out = run_with_detection_timeout(&mut cmd, "test-sleep");
        assert!(out.is_none(), "long sleep must be killed");
        assert!(started.elapsed() < DETECTION_EXEC_TIMEOUT + Duration::from_secs(2));
    }

    #[test]
    fn missing_binary_is_none_not_panic() {
        let mut cmd = Command::new("definitely-not-a-binary-rusty-stack");
        assert!(run_with_detection_timeout(&mut cmd, "test-missing").is_none());
    }

    /// A probe that writes more than the kernel's ~64 KiB pipe buffer must not
    /// be mistaken for a hung one. Without a concurrent reader `yes` blocks in
    /// `write(2)` forever, the deadline fires, and a healthy probe's output is
    /// thrown away — silently losing GPU metadata and runtime ordinals.
    #[test]
    fn drains_stdout_beyond_the_pipe_buffer() {
        const LINES: usize = 1 << 18; // 262_144 lines x 5 bytes = 1.25 MiB
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(format!("yes abcd | head -n {LINES}"));
        let started = Instant::now();
        let out = run_with_detection_timeout(&mut cmd, "test-verbose-stdout")
            .expect("a verbose probe that finishes in time must not be dropped");
        assert!(out.status.success());
        assert_eq!(
            out.stdout.len(),
            LINES * 5,
            "every byte must be drained, not just a pipe buffer's worth"
        );
        assert!(started.elapsed() < DETECTION_EXEC_TIMEOUT);
    }

    /// Same deadlock on the other pipe. stderr is drained by a second thread;
    /// covering it separately is what keeps a stdout-only "fix" from passing.
    #[test]
    fn drains_stderr_beyond_the_pipe_buffer() {
        const LINES: usize = 1 << 18;
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(format!("yes abcd | head -n {LINES} >&2"));
        let out = run_with_detection_timeout(&mut cmd, "test-verbose-stderr")
            .expect("a verbose stderr probe that finishes in time must not be dropped");
        assert!(out.status.success());
        assert_eq!(out.stderr.len(), LINES * 5, "every stderr byte must be drained");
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
        cmd.arg("-c")
            .arg(format!("sleep 60 & echo $! > '{}'; wait", pid_file.display()));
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
        panic!("descendant {descendant} survived the timeout — the process group was never signalled");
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
