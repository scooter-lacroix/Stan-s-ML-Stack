//! Exercise the real host dispatcher; the test replaces only absolute terminal
//! paths with controlled feeders so the shell's quoting and argv stay real.
#![cfg(target_os = "linux")]
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Command, Stdio},
};

const HOST: &str = include_str!("../src/host.sh");

fn executable(path: &Path, script: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, format!("#!/bin/sh\n{script}\n")).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn shell(home: &Path, script: &str, args: &[&str]) -> std::process::Output {
    Command::new("/bin/sh")
        .args(["-c", script, "rusty-stack-desktop"])
        .args(args)
        .env("HOME", home)
        .env_remove("CARGO_HOME")
        .current_dir("/")
        .stdin(Stdio::null())
        .output()
        .unwrap()
}

fn terminal_paths() -> impl Iterator<Item = &'static str> {
    HOST.lines()
        .find_map(|line| line.trim().strip_prefix("for term in "))
        .unwrap()
        .split_once(';')
        .unwrap()
        .0
        .split_whitespace()
}

fn terminal_wrapper(home: &Path, name: &str) -> String {
    let launcher = home.join(name);
    executable(&launcher, "printf '%s\\0' \"$@\"");
    // Replace the terminal's one fixed path, disable earlier system defaults,
    // and leave later candidates alone. Tests do not need an installed desktop.
    let paths: Vec<&str> = terminal_paths().collect();
    let path = *paths
        .iter()
        .find(|p| p.ends_with(&format!("/{name}")))
        .unwrap();
    // Escape whitespace and quotes in the shell 'for … in' list while
    // retaining the genuine terminal basename for the dispatcher.
    let launcher = launcher.to_str().unwrap().replace('\'', "'\\''");
    let configured = HOST.replace(path, &format!("'{launcher}'"));
    paths
        .into_iter()
        .take_while(|p| *p != path)
        .fold(configured, |script, p| {
            script.replace(p, "/nonexistent/rusty-desktop-terminal")
        })
}

#[test]
fn console_uses_literal_argv_and_ptyxis_preserves_apostrophes_in_home_paths() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home with ' quote");
    fs::create_dir(&home).unwrap();
    let cli = home.join(".cargo/bin/rusty-stack");
    executable(&cli, "exit 0");

    for terminal in ["kgx", "ptyxis"] {
        let script = terminal_wrapper(&home, terminal);
        for (args, guard, argv) in [
            (
                &["launch", "linux", "update", "llama-cpp"][..],
                "no",
                &["update", "llama-cpp"][..],
            ),
            (
                &[
                    "launch",
                    "linux",
                    "install-env",
                    "Lab_1-test",
                    "--reviewed-target",
                ][..],
                "yes",
                &["install", "--env", "Lab_1-test", "--reviewed-target"][..],
            ),
        ] {
            let result = shell(&home, &script, args);
            assert!(
                result.status.success(),
                "{terminal}: {}",
                String::from_utf8_lossy(&result.stderr)
            );
            let stdout = String::from_utf8(result.stdout).unwrap();
            let received: Vec<&str> = stdout.trim_end_matches('\0').split('\0').collect();
            let mut expected = vec!["rusty-stack-terminal", guard, cli.to_str().unwrap()];
            expected.extend_from_slice(argv);
            if terminal == "kgx" {
                assert_eq!(&received[..3], &["--", "/bin/sh", "-c"]);
                assert_eq!(&received[4..], &expected);
            } else {
                assert_eq!(received.len(), 2);
                assert_eq!(received[0], "--execute");
                assert!(received[1].starts_with("'/bin/sh' '-c' '"));
                let literal = expected
                    .iter()
                    .map(|arg| format!("'{}'", arg.replace('\'', "'\\''")))
                    .collect::<Vec<_>>()
                    .join(" ");
                assert!(received[1].ends_with(&literal));
            }
        }
    }
}

#[test]
fn all_jobs_see_the_host_home_not_the_gui_working_directory() {
    let home = tempfile::tempdir().unwrap();
    let cli = home.path().join(".cargo/bin/rusty-stack");
    executable(&cli, "exit 0");
    let script = terminal_wrapper(home.path(), "kgx");
    // Read the working directory received by the real dispatcher, not the
    // wrapper shell's PWD from Command::current_dir or a simulated API reply.
    executable(&home.path().join("kgx"), "printf '%s\\n' \"$PWD\"");
    let args = &["launch", "linux", "install", "--reviewed-target"];
    let result = shell(home.path(), &script, args);
    assert!(result.status.success());
    let output = String::from_utf8(result.stdout).unwrap();
    assert_eq!(
        output.lines().next().unwrap(),
        home.path().to_str().unwrap()
    );
    let missing = shell(&home.path().join("missing"), HOST, args);
    assert_eq!(missing.status.code(), Some(126));
    assert!(String::from_utf8_lossy(&missing.stderr).contains("host home directory"));
}

#[test]
fn probe_emits_exact_boolean_flags_even_when_no_terminal_exists() {
    let home = tempfile::tempdir().unwrap();
    let script = terminal_paths().fold(
        "PATH=/nonexistent; export PATH\n".to_owned() + HOST,
        |script, p| script.replace(p, "/nonexistent/rusty-desktop-terminal"),
    );
    let missing = shell(home.path(), &script, &["probe", "linux"]);
    assert!(missing.status.success());
    assert_eq!(
        std::str::from_utf8(&missing.stdout).unwrap(),
        "RUSTY_DESKTOP/1 no no no\n"
    );
    assert!(missing.stderr.is_empty());

    // Detect files without executing them. The bogus stdout would break the
    // private protocol if probing ran either installed tool.
    for tool in ["cargo", "rusty-stack"] {
        executable(
            &home.path().join(".cargo/bin").join(tool),
            "echo should-not-run",
        );
    }
    let provisioned = shell(home.path(), &script, &["probe", "linux"]);
    assert!(provisioned.status.success());
    assert_eq!(
        std::str::from_utf8(&provisioned.stdout).unwrap(),
        "RUSTY_DESKTOP/1 yes yes no\n"
    );
    assert!(provisioned.stderr.is_empty());
}
