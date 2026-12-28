#![cfg(all(feature = "tui", feature = "unix-deps"))]

use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn install(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rusty-stack"))
        .env_clear()
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join("xdg"))
        .arg("install")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn capability_is_exact_and_never_bootstraps_or_touches_the_home() {
    let root = tempfile::tempdir().unwrap();
    let output = install(root.path(), &["--options-schema"]);
    assert!(output.status.success());
    assert_eq!(output.stdout, b"RUSTY_INSTALL_OPTIONS/1\n");
    assert!(output.stderr.is_empty());
    assert!(fs::read_dir(root.path()).unwrap().next().is_none());
}

#[test]
fn invalid_options_and_advanced_noninteractive_specs_never_start_installation() {
    let root = tempfile::tempdir().unwrap();
    for args in [
        &["--options-schema", "--global"][..],
        &["--onnx-version", "default"],
        &["--onnx-method", "source", "--onnx-version", "1.25.0"],
        &["--onnx-method", "migraphx", "--onnx-version", "1.26.0"],
        &["--vllm-version-lag", "6"],
        &["--vllm-min-age-days", "1"],
        &["--force"],
    ] {
        let output = install(root.path(), args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(
            fs::read_dir(root.path()).unwrap().next().is_none(),
            "{args:?}"
        );
    }
    let non_interactive = install(
        root.path(),
        &[
            "--global",
            "--onnx-method",
            "migraphx",
            "--onnx-version",
            "1.27.1",
            "--vllm-version-lag",
            "0",
            "--vllm-min-age-days",
            "90",
        ],
    );
    assert_eq!(non_interactive.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&non_interactive.stderr)
        .contains("require an interactive terminal"));
    assert!(fs::read_dir(root.path()).unwrap().next().is_none());
}

#[cfg(target_os = "linux")]
#[test]
fn explicit_advanced_targets_ignore_an_inherited_named_bootstrap() {
    use std::os::unix::fs::PermissionsExt;

    fn fixture(path: &Path, sink: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            path,
            format!(
                r#"#!/bin/sh
printf '%s\n' "${{MLSTACK_ENV_NAME-unset}}" "$@" > "$HOME/{sink}"
exit 77
"#
            ),
        )
        .unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
    }

    for (invocation, target) in [
        (
            r#"exec "$REVIEW_TEST_CLI" install --global --vllm-version-lag 0"#,
            ".mlstack/global",
        ),
        (
            r#"exec "$REVIEW_TEST_CLI" install --env reviewed --vllm-version-lag 0"#,
            ".mlstack/envs/reviewed",
        ),
    ] {
        let home = tempfile::tempdir().unwrap();
        let bootstrap = home.path().join("fixture/bin/python");
        let stale = home.path().join(".mlstack/envs/previous/bin/python");
        fixture(&bootstrap, "reviewed-bootstrap");
        fixture(&stale, "stale-bootstrap");
        let output = Command::new("/usr/bin/script")
            .args(["-q", "-e", "-c", invocation, "/dev/null"])
            .env_clear()
            .env("HOME", home.path())
            .env("PATH", home.path().join("empty-path"))
            .env("XDG_CONFIG_HOME", home.path().join("xdg"))
            .env("REVIEW_TEST_CLI", env!("CARGO_BIN_EXE_rusty-stack"))
            .env("MLSTACK_ENV_NAME", "previous")
            .env("MLSTACK_PYTHON_BIN", &bootstrap)
            .output()
            .unwrap();
        // The real CLI chose our deliberately failing, non-installing bootstrap.
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(!home.path().join("stale-bootstrap").exists(), "{output:?}");
        let receipt = fs::read_to_string(home.path().join("reviewed-bootstrap")).unwrap();
        assert_eq!(
            receipt,
            format!("unset\n-m\nvenv\n{}\n", home.path().join(target).display())
        );
        assert!(!home.path().join(target).join("bin/python").exists());
    }
}
