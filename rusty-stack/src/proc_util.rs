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

/// SIGKILL the probe's whole process group.
///
/// The leader is spawned with `process_group(0)`, so its pid doubles as its
/// group id — and that id stays valid after the leader itself exits, which is
/// exactly the case a FastVideo per-GPU child creates by outliving its parent.
/// An in-process `kill(2)` replaces `Command::new("kill")`, which paid a fork
/// on the timeout path and silently did nothing when `kill` was not on `PATH`.
#[cfg(all(unix, feature = "unix-deps"))]
fn kill_probe_group(leader_pid: u32) {
    // SIGKILL, not SIGTERM: the probe is already past its budget, and a python
    // descendant that catches or ignores TERM would keep holding /dev/kfd.
    unsafe { libc::kill(-(leader_pid as libc::pid_t), libc::SIGKILL) };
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
        if status.is_some() && stdout_reader.is_finished() && stderr_reader.is_finished() {
            finished = true;
        } else if Instant::now() >= deadline {
            break;
        } else {
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    if !finished {
        // Timeout, wait error, or a descendant still holding the pipes open.
        // Kill the whole group (FastVideo spawns per-GPU children) so every
        // write end closes, then join the readers — which can now only return
        // — and report failure. Never a partially-read success.
        #[cfg(all(unix, feature = "unix-deps"))]
        kill_probe_group(child.id());
        if status.is_none() {
            // The leader is still running, so its pid is still ours to signal.
            // This is also the only cleanup available without libc.
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = stdout_reader.join();
        let _ = stderr_reader.join();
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
}
