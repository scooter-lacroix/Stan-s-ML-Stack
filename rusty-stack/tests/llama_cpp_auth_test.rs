//! Hermetic tests for llama.cpp private-source authentication handling.
//!
//! These tests use a fake `git` executable so they never contact GitHub or
//! depend on the runner's network, stored credentials, or repository status.
// The fake executable is a POSIX shell script; on Windows it cannot intercept
// Git, and running these tests could accidentally use the real networked git.
#![cfg(unix)]

use rusty_stack::installers::components::llama_cpp::{LlamaCppConfig, LlamaCppInstaller};
use std::fs;
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct TestEnvironment {
    path: Option<std::ffi::OsString>,
    token: Option<std::ffi::OsString>,
}

impl TestEnvironment {
    fn fake_git(stderr: &str) -> (Self, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let git = dir.path().join("git");
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' '{}' >&2\nexit 128\n",
            stderr.replace('\'', "'\\''")
        );
        fs::write(&git, script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&git, fs::Permissions::from_mode(0o755)).unwrap();
        }

        let old_path = std::env::var_os("PATH");
        let old_token = std::env::var_os("GITHUB_INSTALLER_TOKEN");
        let mut paths = vec![dir.path().to_path_buf()];
        if let Some(old) = &old_path {
            paths.extend(std::env::split_paths(old));
        }
        std::env::set_var("PATH", std::env::join_paths(paths).unwrap());
        // A deliberately fake value exercises the token-authenticated branch;
        // it is only passed to the local fake process and is never logged.
        std::env::set_var("GITHUB_INSTALLER_TOKEN", "test-only-invalid-token");
        (
            Self {
                path: old_path,
                token: old_token,
            },
            dir,
        )
    }
}

impl Drop for TestEnvironment {
    fn drop(&mut self) {
        match self.path.take() {
            Some(value) => std::env::set_var("PATH", value),
            None => std::env::remove_var("PATH"),
        }
        match self.token.take() {
            Some(value) => std::env::set_var("GITHUB_INSTALLER_TOKEN", value),
            None => std::env::remove_var("GITHUB_INSTALLER_TOKEN"),
        }
    }
}

fn installer() -> LlamaCppInstaller {
    LlamaCppInstaller::new(LlamaCppConfig::default())
}

#[test]
fn test_validate_repo_access_reports_auth_rejection() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let (_environment, _dir) = TestEnvironment::fake_git("fatal: authentication failed");
    let result = installer().validate_repo_access();
    let err = result.expect_err("the fake git executable rejects authentication");
    assert!(err.contains("authentication failed"), "{err}");
    assert!(err.contains("private repo"), "{err}");
}

#[test]
fn test_validate_repo_access_does_not_mislabel_transport_failure_as_auth() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let (_environment, _dir) =
        TestEnvironment::fake_git("fatal: Could not resolve host: github.com");
    let result = installer().validate_repo_access();
    let err = result.expect_err("the fake git executable simulates a transport failure");
    assert_eq!(err, "Failed to clone repository");
    assert!(!err.contains("authentication"));
}
