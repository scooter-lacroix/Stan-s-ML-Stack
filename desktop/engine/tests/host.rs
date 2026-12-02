//! Execute the shipped immutable host script on Linux. Fixtures only substitute
//! the installed companion, never the command/dispatch under test.
#![cfg(target_os = "linux")]
use std::{
    fs,
    io::Write,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use tempfile::TempDir;
const HOST: &str = include_str!("../src/host.sh");

fn tool(root: &Path, name: &str, body: &str) {
    let bin = root.join("bin");
    fs::create_dir_all(&bin).unwrap();
    let path = bin.join(name);
    fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
}
fn host(root: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new("/bin/sh");
    cmd.args(["-c", HOST, "rusty-stack-desktop"])
        .args(args)
        .env("HOME", root)
        .env("CARGO_HOME", root)
        .env("PATH", "/usr/bin:/bin");
    cmd
}
#[test]
fn genuine_probe_detects_cli_and_cargo_by_files_not_claims() {
    let root = TempDir::new().unwrap();
    for name in ["cargo", "rusty-stack"] {
        tool(root.path(), name, "exit 55");
    }
    let r = host(root.path(), &["probe", "linux"]).output().unwrap();
    assert!(r.status.success());
    assert!(String::from_utf8(r.stdout)
        .unwrap()
        .starts_with("RUSTY_DESKTOP/1 yes yes "));
}
#[test]
fn read_only_verbs_use_real_argv_no_shell_and_preserve_exit_stderr() {
    let root = TempDir::new().unwrap();
    tool(
        root.path(),
        "rusty-stack",
        "printf '<%s>\\n' \"$@\"; echo 'test diagnostic' >&2; exit 7",
    );
    for (verb, expected) in [
        ("scan", "<update>\n<--scan-only>\n<--json>\n"),
        ("verify", "<verify>\n<--full>\n<--json>\n"),
        ("benchmarks", "<bench>\n<--list>\n"),
    ] {
        let mut c = host(root.path(), &[verb])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let _lease = c.stdin.take().unwrap();
        let out = c.wait_with_output().unwrap();
        assert_eq!(out.status.code(), Some(7));
        assert_eq!(String::from_utf8(out.stdout).unwrap(), expected);
        assert!(String::from_utf8(out.stderr)
            .unwrap()
            .contains("test diagnostic"));
    }
}
#[test]
fn host_terminal_confirmation_does_not_silently_approve_the_cli() {
    let root = TempDir::new().unwrap();
    for name in ["cargo", "rusty-stack"] {
        tool(root.path(), name, "printf '<%s>\\n' \"$@\"; exit 0");
    }
    for (args, expected) in [
        (vec!["setup"], "<install>\n<rusty-stack>\n<--locked>"),
        (vec!["install"], "<install>\n<--global>"),
        (
            vec!["update", "pytorch", "llama-cpp"],
            "<update>\n<pytorch>\n<llama-cpp>",
        ),
    ] {
        let mut verbs = vec!["launch", "windows"];
        verbs.extend(args);
        let mut child = host(root.path(), &verbs)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"\n").unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        let text = String::from_utf8(output.stdout).unwrap();
        assert!(text.contains(expected));
        assert!(!text.contains("--yes"));
    }
}
#[test]
fn dropping_the_desktop_pipe_stops_the_checks_process_group() {
    let root = TempDir::new().unwrap();
    let marker = root.path().join("child-pid");
    tool(
        root.path(),
        "rusty-stack",
        "sleep 45 & child=$!; printf '%s\\n' \"$child\" > \"$HOME/child-pid\"; wait \"$child\"",
    );
    let mut c = host(root.path(), &["verify"])
        .stdin(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let await_until = |predicate: &mut dyn FnMut() -> bool| {
        let start = Instant::now();
        while !predicate() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "operation never settled"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    await_until(&mut || marker.is_file() && fs::metadata(&marker).unwrap().len() > 0);
    let pid = fs::read_to_string(marker)
        .unwrap()
        .trim()
        .parse::<u32>()
        .unwrap();
    drop(c.stdin.take());
    await_until(&mut || c.try_wait().unwrap().is_some());
    // Orphan reaping belongs to PID 1; a zombie is stopped, not running.
    await_until(&mut || {
        fs::read_to_string(format!("/proc/{pid}/stat")).map_or(true, |s| {
            s.split_once(") ")
                .is_some_and(|(_, rest)| rest.starts_with('Z'))
        })
    });
}
