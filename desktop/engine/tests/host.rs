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
    for (args, expected) in [
        (&["scan"][..], "<update>\n<--scan-only>\n<--json>\n"),
        (
            &["scan", "pytorch", "onnx"],
            "<update>\n<--scan-only>\n<--json>\n<pytorch>\n<onnx>\n",
        ),
        (
            &["scan-experimental", "onnx"],
            "<update>\n<--scan-only>\n<--json>\n<--include-experimental>\n<onnx>\n",
        ),
        (&["verify"], "<verify>\n<--full>\n<--json>\n"),
        (&["verify-enhanced"], "<verify>\n<--enhanced>\n<--json>\n"),
        (&["verify-build"], "<verify>\n<--build>\n<--json>\n"),
        (&["benchmarks"], "<bench>\n<--list>\n"),
        (
            &["run-benchmark", "gpu-capability"],
            "<bench>\n<gpu-capability>\n<--json>\n",
        ),
        (
            &["run-benchmark", "memory-bandwidth"],
            "<bench>\n<memory-bandwidth>\n<--json>\n",
        ),
        (
            &["run-benchmark", "tensor-core"],
            "<bench>\n<tensor-core>\n<--json>\n",
        ),
        (&["run-benchmark", "gemm"], "<bench>\n<gemm>\n<--json>\n"),
        (&["upgrade-check"], "<upgrade>\n<--dry-run>\n"),
    ] {
        let mut c = host(root.path(), args)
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
    let script = root.path().join("host.sh");
    fs::write(&script, HOST).unwrap();
    // A CLI failure is reported inside the terminal, independently of the
    // desktop launcher receipt. A pipe without a TTY launches no CLI at all.
    for name in ["cargo", "rusty-stack"] {
        tool(root.path(), name, "printf '<%s>\\n' \"$@\"; exit 28");
    }
    let missing_tty = host(root.path(), &["launch", "windows", "install"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(missing_tty.status.code(), Some(126));
    assert!(missing_tty.stdout.is_empty());
    assert!(String::from_utf8(missing_tty.stderr)
        .unwrap()
        .contains("No interactive terminal"));

    for (action, expected) in [
        ("setup", "<install>\n<rusty-stack>\n<--locked>"),
        ("install", "<install>\n<--global>"),
        ("install-env Lab_1-test", "<install>\n<--env>\n<Lab_1-test>"),
        (
            "update pytorch llama-cpp",
            "<update>\n<pytorch>\n<llama-cpp>",
        ),
    ] {
        let terminal_command = format!("/bin/sh \"$RUSTY_TEST_SCRIPT\" launch windows {action}");
        let mut child = Command::new("/usr/bin/script")
            .args(["-q", "-e", "-c", &terminal_command, "/dev/null"])
            .env("RUSTY_TEST_SCRIPT", &script)
            .env("SHELL", "/bin/sh")
            .env("HOME", root.path())
            .env("CARGO_HOME", root.path())
            .env("PATH", "/usr/bin:/bin")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(b"\n").unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        let text = String::from_utf8(output.stdout)
            .unwrap()
            .replace("\r\n", "\n");
        assert!(text.contains(expected), "{text:?}");
        assert!(text.contains("Rusty Stack command exited with status 28."));
        assert!(!text.contains("--yes"));
    }
}
#[test]
fn hostile_shell_selectors_and_redirected_install_roots_never_launch() {
    use std::os::unix::fs::symlink;
    let root = TempDir::new().unwrap();
    tool(
        root.path(),
        "rusty-stack",
        "touch \"$HOME/cli-started\"; exit 55",
    );
    for args in [
        &["scan", "--yes"][..],
        &["scan", "quoted;touch"],
        &["verify", "--build"],
        &["verify-enhanced", "--yes"],
        &["run-benchmark", "llama-cpp"],
        &["run-benchmark", "gpu-capability", "--all"],
        &["upgrade-check", "--binary-path", "/tmp/elsewhere"],
        &["launch", "windows", "install-env", "../other"],
        &["launch", "windows", "install-env", "--global"],
        &["launch", "windows", "install-env", "GLOBAL"],
        &["launch", "windows", "update", "--yes"],
        &["launch", "windows", "uninstall"],
        &["launch", "windows", "reinstall"],
    ] {
        assert_eq!(
            host(root.path(), args).output().unwrap().status.code(),
            Some(64),
            "{args:?}"
        );
        assert!(!root.path().join("cli-started").exists());
    }
    let managed = root.path().join(".mlstack/envs");
    fs::create_dir_all(&managed).unwrap();
    let unrelated = TempDir::new().unwrap();
    symlink(unrelated.path(), managed.join("outside")).unwrap();
    let out = host(
        root.path(),
        &["launch", "windows", "install-env", "outside"],
    )
    .output()
    .unwrap();
    assert_eq!(out.status.code(), Some(64));
    assert!(String::from_utf8_lossy(&out.stderr).contains("redirected"));
    assert_eq!(fs::read_dir(unrelated.path()).unwrap().count(), 0);

    let incomplete = managed.join("incomplete/bin");
    fs::create_dir_all(&incomplete).unwrap();
    symlink("/usr/bin/python3", incomplete.join("python")).unwrap();
    let out = host(
        root.path(),
        &["launch", "windows", "install-env", "incomplete"],
    )
    .output()
    .unwrap();
    assert_eq!(out.status.code(), Some(64));
    assert!(String::from_utf8_lossy(&out.stderr).contains("environment configuration"));
    assert!(!root.path().join("cli-started").exists());
}

#[test]
fn selected_install_clears_stale_target_and_pins_the_checked_host_home() {
    let root = TempDir::new().unwrap();
    let script = root.path().join("host.sh");
    fs::write(&script, HOST).unwrap();
    tool(
        root.path(),
        "rusty-stack",
        r#"test -z "${MLSTACK_ENV_NAME+x}" && test -z "${MLSTACK_SUDO_PASSWORD+x}" && test -z "${SUDO_ASKPASS+x}" || exit 4
test "$MLSTACK_USER_HOME" = "$HOME" && test "$PWD" = "$HOME" || exit 3
printf 'exact <%s> <%s> <%s>
' "$1" "$2" "$3"
exit 29"#,
    );
    let mut child = Command::new("/usr/bin/script")
        .args([
            "-q",
            "-e",
            "-c",
            "/bin/sh \"$RUSTY_TEST_SCRIPT\" launch windows install-env isolated",
            "/dev/null",
        ])
        .env("RUSTY_TEST_SCRIPT", &script)
        .env("SHELL", "/bin/sh")
        .env("HOME", root.path())
        .env("CARGO_HOME", root.path())
        .env("PATH", "/usr/bin:/bin")
        .env("MLSTACK_ENV_NAME", "stale")
        .env("MLSTACK_USER_HOME", "/different-test-home")
        .env("MLSTACK_SUDO_PASSWORD", "discard-this-fixture")
        .env("SUDO_ASKPASS", "discard-this-fixture")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"\n").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("exact <install> <--env> <isolated>"));
    assert!(text.contains("Rusty Stack command exited with status 29."));
    assert!(!text.contains("discard-this"));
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

#[test]
fn immediate_eof_before_setsid_and_orphans_after_exit_do_not_escape() {
    let root = TempDir::new().unwrap();
    // Widen a normally sub-millisecond scheduler race: the former supervisor
    // tried to kill a process group before this setsid invocation created it.
    tool(
        root.path(),
        "setsid",
        "sleep 0.08; exec /usr/bin/setsid \"$@\"",
    );
    tool(root.path(), "rusty-stack", "sleep 25; exit 0");
    let mut c = host(root.path(), &["scan"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    drop(c.stdin.take());
    let until = Instant::now() + Duration::from_secs(3);
    while c.try_wait().unwrap().is_none() {
        assert!(
            Instant::now() < until,
            "immediate cancellation leaked the launched check"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    // The CLI itself can exit after starting a child that retains output pipes.
    tool(
        root.path(),
        "rusty-stack",
        "sleep 25 & printf '%s\\n' \"$!\" > \"$HOME/orphan-pid\"; exit 6",
    );
    let mut c = host(root.path(), &["verify"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _keep = c.stdin.take().unwrap();
    let until = Instant::now() + Duration::from_secs(3);
    let status = loop {
        if let Some(s) = c.try_wait().unwrap() {
            break s;
        };
        assert!(Instant::now() < until);
        std::thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(status.code(), Some(6));
    let pid = fs::read_to_string(root.path().join("orphan-pid"))
        .unwrap()
        .trim()
        .parse::<u32>()
        .unwrap();
    loop {
        if fs::read_to_string(format!("/proc/{pid}/stat")).map_or(true, |s| {
            s.split_once(") ")
                .is_some_and(|(_, tail)| tail.starts_with('Z'))
        }) {
            break;
        }
        assert!(
            Instant::now() < until,
            "descendant left running after real CLI exit"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[tokio::test]
async fn typed_action_previews_attest_the_host_and_launch_rejects_a_stale_target() {
    use rusty_stack_desktop_engine::{
        open_host_terminal, preview_host_action, Host, HostActionRequest, HostActionTarget,
        InstallTarget,
    };

    let action = || HostActionRequest::Install {
        target: InstallTarget::ManagedGlobal {},
        options: Default::default(),
    };
    for (host, target) in [
        (Host::Linux, HostActionTarget::Linux {}),
        (Host::Flatpak, HostActionTarget::FlatpakHost {}),
    ] {
        let plan = preview_host_action(host, &action()).await.unwrap();
        assert_eq!(plan.target, Some(target));
        assert_eq!(plan.commands, ["rusty-stack install --global"]);
        let setup = preview_host_action(host, &HostActionRequest::Setup {})
            .await
            .unwrap();
        assert_eq!(setup.target, plan.target);
        assert_eq!(setup.commands, ["cargo install rusty-stack --locked"]);
    }
    let seen = HostActionTarget::FlatpakHost {};
    let error = open_host_terminal(Host::Linux, action(), true, seen)
        .await
        .err()
        .expect("a mismatched reviewed host must not spawn anything");
    assert!(error.contains("execution target changed"), "{error}");
    let manual = preview_host_action(Host::Windows, &HostActionRequest::Uninstall {})
        .await
        .unwrap();
    assert_eq!(
        manual.target, None,
        "manual guidance never probes or launches"
    );
    assert!(open_host_terminal(
        Host::Linux,
        HostActionRequest::Uninstall {},
        true,
        HostActionTarget::Linux {}
    )
    .await
    .is_err());
}
