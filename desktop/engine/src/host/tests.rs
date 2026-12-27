use super::*;
use serde_json::json;

#[test]
fn result_and_error_wire_keep_existing_fields_and_explicit_target() {
    let report = HostCheckReport {
        target: HostActionTarget::FlatpakHost {},
        benchmark_observation: None,
        report: Report {
            ok: false,
            exit_code: Some(127),
            output: String::new(),
            diagnostics: "CLI not found".into(),
            output_truncated: false,
            diagnostics_truncated: false,
        },
    };
    assert_eq!(
        serde_json::to_value(report).unwrap(),
        json!({
            "target":{"kind":"flatpakHost"},
            "ok":false, "exitCode":127, "output":"", "diagnostics":"CLI not found",
            "outputTruncated":false, "diagnosticsTruncated":false
        })
    );
    let no_target: HostCheckError = process::RunError::Host("No default".into()).into();
    assert_eq!(
        serde_json::to_value(no_target).unwrap(),
        json!({"target":null,"kind":"host","message":"No default"})
    );
}

#[cfg(windows)]
#[test]
fn system_wsl_command_carries_the_exact_distro_in_one_argument() {
    let distro = "研究室  Work #2";
    let command = Host::bound_command(
        &HostActionTarget::Wsl2 {
            distribution: distro.into(),
        },
        false,
    )
    .unwrap();
    let arguments: Vec<_> = command.as_std().get_args().collect();
    assert_eq!(
        &arguments[..6],
        &["--distribution", distro, "--cd", "/", "--exec", "/bin/sh"]
    );
    assert_eq!(&arguments[6..], &["-c", HOST, "rusty-stack-desktop"]);
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::{cell::Cell, fs, future::ready, os::unix::fs::PermissionsExt};

    const A: &str = "研究室  Work #2";
    const B: &str = "Fedora";
    const SHORT: Duration = Duration::from_secs(5);

    fn wsl(distribution: &str) -> HostActionTarget {
        HostActionTarget::Wsl2 {
            distribution: distribution.into(),
        }
    }

    // Model only WSL's Windows-side transport. The exact production Rust argv
    // selects the fixture HOME, then execs the immutable real guest script.
    fn guest(root: &Path, target: &HostActionTarget) -> Result<Command, String> {
        let HostActionTarget::Wsl2 { distribution } = target else {
            panic!("the Windows fixture received a non-WSL target");
        };
        let mut command = Command::new("/bin/sh");
        command
            .args([
                "-c",
                r#"
                    [ "$1" = --distribution ] && [ "$3" = --cd ] &&
                    [ "$4" = / ] && [ "$5" = --exec ] && [ "$6" = /bin/sh ] ||
                        exit 93
                    case "$2" in
                        '研究室  Work #2'|Fedora) HOME="$FIXTURE/$2"; export HOME ;;
                        *) exit 94 ;;
                    esac
                    shift 5
                    exec "$@"
                "#,
                "fixture-wsl",
            ])
            .args(wsl_guest_arguments(distribution))
            .args(["-c", HOST, "rusty-stack-desktop"])
            .env("FIXTURE", root)
            .env_remove("CARGO_HOME")
            .env("PATH", root.join("tools"));
        Ok(command)
    }

    fn fixture(root: &Path) {
        fs::create_dir_all(root.join(A).join(".cargo/bin")).unwrap();
        fs::create_dir_all(root.join(B)).unwrap();
        fs::create_dir(root.join("tools")).unwrap();
        std::os::unix::fs::symlink("/usr/bin/setsid", root.join("tools/setsid")).unwrap();
        let cli = root.join(A).join(".cargo/bin/rusty-stack");
        fs::write(
            &cli,
            "#!/bin/sh\nprintf '<%s>\\n' \"$@\"; printf 'fixture CLI failure\\n' >&2; exit 7\n",
        )
        .unwrap();
        fs::set_permissions(cli, fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn changing_default(resolutions: &Cell<usize>) -> Result<HostActionTarget, String> {
        let step = resolutions.get();
        resolutions.set(step + 1);
        let listing = match step {
            0 | 1 => format!("* {A}    Running         2\r\n  {B}    Stopped         2\r\n"),
            2 | 3 => format!("  {A}    Running         2\r\n* {B}    Stopped         2\r\n"),
            _ => panic!("the backend consulted the default more than once per operation"),
        };
        super::super::super::wsl::default_wsl2(listing.as_bytes()).map(|name| wsl(&name))
    }

    #[tokio::test]
    async fn real_guest_bridge_keeps_nonzero_and_missing_cli_evidence_on_a_then_b() {
        let root = tempfile::tempdir().unwrap();
        fixture(root.path());
        let resolutions = Cell::new(0);
        let select = || async { changing_default(&resolutions) };
        let bind = |target: &HostActionTarget| guest(root.path(), target);
        let (_lease, cancel) = watch::channel(false);

        let probe_a = probe_using(Host::Windows, select(), bind, SHORT, None).await;
        assert_eq!(resolutions.get(), 1);
        assert_eq!(probe_a.target, Some(wsl(A)));
        assert_eq!(probe_a.runtime.available, Some(true));

        let cli_fail = check_using(select(), bind, &["verify"], cancel.clone(), SHORT, None)
            .await
            .unwrap();
        assert_eq!(resolutions.get(), 2);
        assert_eq!(cli_fail.target, wsl(A));
        assert!(!cli_fail.report.ok);
        assert_eq!(cli_fail.report.exit_code, Some(7));
        assert_eq!(cli_fail.report.output, "<verify>\n<--full>\n<--json>\n");
        assert_eq!(cli_fail.report.diagnostics, "fixture CLI failure\n");

        // Windows changes its default while A is the last probe the UI has.
        let cli_missing = check_using(select(), bind, &["verify"], cancel, SHORT, None)
            .await
            .unwrap();
        assert_eq!(resolutions.get(), 3);
        assert_eq!(cli_missing.target, wsl(B));
        assert_eq!(cli_missing.report.exit_code, Some(127));
        assert!(cli_missing.report.diagnostics.contains("CLI was not found"));

        let probe_b = probe_using(Host::Windows, select(), bind, SHORT, None).await;
        assert_eq!(resolutions.get(), 4);
        assert_eq!(probe_b.target, Some(wsl(B)));
        assert_eq!(probe_b.runtime.available, Some(false));
    }

    fn bind_failure(_: &HostActionTarget) -> Result<Command, String> {
        Err("The selected transport is unavailable.".into())
    }

    #[tokio::test]
    async fn binding_spawn_timeout_and_pre_resolution_errors_keep_distinct_evidence() {
        let (_lease, cancel) = watch::channel(false);
        let selected = || ready(Ok(wsl(B)));

        let bound = check_using(
            selected(),
            bind_failure,
            &["verify"],
            cancel.clone(),
            SHORT,
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(bound.target, Some(wsl(B)));
        assert_eq!(
            serde_json::to_value(bound).unwrap(),
            json!({
                "target":{"kind":"wsl2","distribution":B},"kind":"host",
                "message":"The selected transport is unavailable."
            })
        );

        let root = tempfile::tempdir().unwrap();
        let spawn = check_using(
            selected(),
            |_| Ok(Command::new(root.path().join("missing-executable"))),
            &["verify"],
            cancel.clone(),
            SHORT,
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(spawn.target, Some(wsl(B)));
        assert!(matches!(spawn.error, process::RunError::Host(_)));
        assert!(spawn.error.to_string().contains("Could not start"));

        let timeout = check_using(
            selected(),
            |_| {
                let mut command = Command::new("/bin/sh");
                command.args(["-c", "exec /bin/sleep 20"]);
                Ok(command)
            },
            &["verify"],
            cancel.clone(),
            Duration::from_millis(20),
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(timeout.target, Some(wsl(B)));
        assert!(matches!(timeout.error, process::RunError::Timeout(_)));

        let unresolved = || ready(Err("No valid default distribution".into()));
        let not_bound =
            |_: &HostActionTarget| panic!("a pre-resolution failure cannot bind a command");
        let missing = check_using(unresolved(), not_bound, &["verify"], cancel, SHORT, None)
            .await
            .unwrap_err();
        assert!(missing.target.is_none());
        assert_eq!(missing.error.to_string(), "No valid default distribution");
        let probe = probe_using(Host::Windows, unresolved(), not_bound, SHORT, None).await;
        assert!(probe.target.is_none());
        assert_eq!(probe.runtime.detail, "No valid default distribution");

        let probe = probe_using(Host::Windows, selected(), bind_failure, SHORT, None).await;
        assert_eq!(probe.target, Some(wsl(B)));
        assert_eq!(probe.runtime.available, Some(false));
        assert!(!probe.capabilities.cargo && !probe.capabilities.terminal);
        assert!(probe.runtime.detail.contains("transport is unavailable"));
    }

    #[tokio::test]
    async fn malformed_probe_and_lost_transport_do_not_erase_the_selected_identity() {
        for (script, expected) in [
            ("printf 'unrecognized protocol\\n'", "unexpected response"),
            ("printf 'guest refused' >&2; exit 126", "guest refused"),
            (
                "printf 'RUSTY_DESKTOP/1 yes yes yes\\n'; \
                 /usr/bin/head -c 132000 /dev/zero | /usr/bin/tr '\\000' ' '",
                "output was too large",
            ),
        ] {
            let result = probe_using(
                Host::Windows,
                ready(Ok(wsl(B))),
                |_| {
                    let mut command = Command::new("/bin/sh");
                    command.args(["-c", script]);
                    Ok(command)
                },
                SHORT,
                None,
            )
            .await;

            assert_eq!(result.target, Some(wsl(B)));
            assert_eq!(result.runtime.available, Some(false));
            assert!(!result.capabilities.cargo && !result.capabilities.terminal);
            assert!(result.runtime.detail.contains(expected), "{result:?}");
        }
    }

    #[tokio::test]
    async fn cancellation_before_and_after_resolution_only_attributes_a_known_target() {
        let (_lease, cancel) = watch::channel(true);
        let error = check_using(
            async { panic!("already canceled must not resolve WSL") },
            |_| panic!("already canceled must not build a command"),
            &["verify"],
            cancel,
            SHORT,
            None,
        )
        .await
        .unwrap_err();
        assert!(error.target.is_none());
        assert!(matches!(error.error, process::RunError::Canceled(_)));

        let (lease, cancel) = watch::channel(false);
        let error = check_using(
            ready(Ok(wsl(A))),
            |_| {
                lease.send(true).unwrap();
                Ok(Command::new("/do-not-spawn"))
            },
            &["verify"],
            cancel,
            SHORT,
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(error.target, Some(wsl(A)));
        assert!(matches!(error.error, process::RunError::Canceled(_)));
    }
}

#[tokio::test]
async fn reviewed_wsl_scope_cannot_dispatch_after_default_drift() {
    let a = HostActionTarget::Wsl2 {
        distribution: "Approved distro A".into(),
    };
    let b = HostActionTarget::Wsl2 {
        distribution: "Different distro B".into(),
    };
    assert!(require_wsl_approval(None).is_err());
    let old = WslApproval::new("Approved distro A".into());
    let selected = require_wsl_approval(Some(&old)).unwrap();
    assert_eq!(selected.check_target(a.clone()).unwrap(), a);
    let result = probe_using(
        Host::Windows,
        async { selected.check_target(b.clone()) },
        |_| panic!("no guest command may bind to a different WSL distribution"),
        Duration::from_secs(3),
        Some(selected),
    )
    .await;
    assert!(result.target.is_none());
    assert!(!result.capabilities.terminal);
    assert!(result.runtime.detail.contains("changed"));
    // A -> B observed -> A is not valid with the old consent. A freshly
    // approved lease for the same label is unaffected by stale old work.
    let newer = WslApproval::new("Approved distro A".into());
    assert!(selected.check_target(a.clone()).is_err());
    assert!(newer.check_target(a).is_ok());

    let (_permit, cancel) = watch::channel(false);
    let failure = check_using(
        async { selected.check_target(b) },
        |_| panic!("no guest check may bind to a changed WSL distribution"),
        &["verify"],
        cancel,
        Duration::from_secs(3),
        Some(selected),
    )
    .await
    .unwrap_err();
    assert!(failure.target.is_none());
    assert!(failure.to_string().contains("changed"));
}

#[tokio::test]
async fn revocation_prevents_delayed_launch_and_notifies_admitted_checks() {
    let approval = WslApproval::new("Approved distro".into());
    let (_, mut running) = wsl_approval::with_launch(Some(&approval), || Ok(())).unwrap();
    approval.revoke();
    assert!(
        wsl_approval::with_launch(Some(&approval), || -> Result<(), String> {
            panic!("a revoked permission must not call the process launcher")
        })
        .is_err()
    );
    assert!(running.take().unwrap().changed().await.is_err());
}

#[tokio::test]
async fn no_windows_approval_prevents_host_entrypoints_from_resolving_a_guest() {
    assert_eq!(
        probe(Host::Windows, None).await.runtime.detail,
        WSL_REVIEW_REQUIRED
    );
    let (_permit, cancel) = watch::channel(false);
    let error = check(Host::Windows, None, Check::Verify, cancel)
        .await
        .unwrap_err();
    assert_eq!(error.to_string(), WSL_REVIEW_REQUIRED);
    let error = preview_host_action(Host::Windows, None, &HostActionRequest::Setup {})
        .await
        .unwrap_err();
    assert_eq!(error, WSL_REVIEW_REQUIRED);
    let error = open_host_terminal(
        Host::Windows,
        None,
        HostActionRequest::Setup {},
        true,
        HostActionTarget::Wsl2 {
            distribution: "Unapproved".into(),
        },
    )
    .await
    .err()
    .expect("must fail before creating a guest terminal");
    assert_eq!(error, WSL_REVIEW_REQUIRED);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn native_owner_update_refuses_preview_and_launch_before_resolving_a_terminal() {
    let mixed = || HostActionRequest::Update {
        components: vec!["llama-cpp".into(), "pytorch".into()],
    };
    let msg = preview_host_action(Host::Linux, None, &mixed())
        .await
        .unwrap_err();
    assert!(msg.contains("component inspector"));
    assert_eq!(
        open_host_terminal(Host::Linux, None, mixed(), true, HostActionTarget::Linux {})
            .await
            .err()
            .expect("bulk update must not open a terminal"),
        msg
    );
    assert!(preserve_owner_runtime(Host::Flatpak, &mixed()).is_ok());
    assert!(preserve_owner_runtime(Host::Windows, &mixed()).is_ok());
    assert!(preserve_owner_runtime(
        Host::Linux,
        &HostActionRequest::Update {
            components: vec!["pytorch".into()]
        }
    )
    .is_ok());
}
