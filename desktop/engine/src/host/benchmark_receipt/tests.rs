use super::*;
use serde_json::json;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FixtureReport {
    ok: bool,
    exit_code: Option<i32>,
    output: String,
    diagnostics: String,
    output_truncated: bool,
    diagnostics_truncated: bool,
}
impl From<FixtureReport> for Report {
    fn from(f: FixtureReport) -> Self {
        Self {
            ok: f.ok,
            exit_code: f.exit_code,
            output: f.output,
            diagnostics: f.diagnostics,
            output_truncated: f.output_truncated,
            diagnostics_truncated: f.diagnostics_truncated,
        }
    }
}
#[derive(Deserialize)]
struct Fixture {
    id: String,
    name: Benchmark,
    report: FixtureReport,
    expected: Value,
}
fn fixtures() -> Vec<Fixture> {
    serde_json::from_str(include_str!("fixtures.json")).unwrap()
}

#[test]
fn shared_canonical_and_refusal_receipts_have_closed_native_projection() {
    for row in fixtures() {
        let Fixture {
            id,
            name,
            report,
            expected,
        } = row;
        let report = Report::from(report);
        let actual = serde_json::to_value(HostBenchmarkObservation::project(
            name,
            &HostActionTarget::Wsl2 {
                distribution: "synthetic private /fixture/distro".into(),
            },
            &report,
        ))
        .unwrap();
        assert_eq!(
            actual,
            json!({
                "schema":1,"benchmark":name,"sourceScope":"wsl2","transport":"bridgeCompleted",
                "workerCleanup":"unconfirmed","cliIdentity":"unverified","exitCode":report.exit_code,
                "outputTruncated":report.output_truncated,"diagnosticsTruncated":report.diagnostics_truncated,
                "outcome":expected
            }),
            "{id}"
        );
        let serialized = serde_json::to_string(&actual).unwrap();
        assert!(
            !serialized.contains("/fixture/")
                && !serialized.contains("synthetic private")
                && !serialized.contains("gpu_model")
                && !serialized.contains("architecture"),
            "{id}"
        );
        // Test output is synthetic only; this lets the separate Node reader
        // compare native serialized observations to its production parser.
        println!(
            "NATIVE_BENCHMARK_OBSERVATION={}",
            json!({"id":id,"receipt":actual})
        );
    }
}

#[test]
fn bounded_decode_refuses_oversized_and_duplicate_keys() {
    let mut report = Report::from(
        fixtures()
            .into_iter()
            .find(|r| r.id == "gemm")
            .unwrap()
            .report,
    );
    report.output = " ".repeat(MAX_OUTPUT + 1);
    let projected =
        HostBenchmarkObservation::project(Benchmark::Gemm, &HostActionTarget::Linux {}, &report);
    assert_eq!(
        serde_json::to_value(projected).unwrap()["outcome"],
        json!({"state":"unusable","reason":"outputTruncated"})
    );
    assert!(serde_json::from_str::<UniqueJson>(r#"{"x":{"y":[{"z":1,"z":2}]}}"#).is_err());
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn actual_terminal_bridge_projects_only_typed_benchmark_and_preserves_raw_report() {
    use super::super::{check_using, HostCheckRequest};
    use crate::workstation_plan::VerifyMode;
    use std::{future::ready, time::Duration};
    use tokio::{process::Command, sync::watch};

    let cases = fixtures();
    for (name, code, target) in [
        ("gemm", 0, HostActionTarget::Linux {}),
        ("no-gpu", 1, HostActionTarget::FlatpakHost {}),
    ] {
        let fixture = cases.iter().find(|row| row.id == name).unwrap();
        let output = fixture.report.output.clone();
        let (_send, rx) = watch::channel(false);
        // Fixed benign child and synthetic JSON only. No actual CLI, GPU,
        // installed/runtime discovery, namespace or user environment.
        let bound = |_: &HostActionTarget| {
            let mut command = Command::new("/bin/sh");
            command
                .args([
                    "-c",
                    "printf '%s' \"$1\"; exit \"$2\"",
                    "fixture",
                    &output,
                    &code.to_string(),
                ])
                .env_clear()
                .current_dir("/");
            Ok(command)
        };
        let direct = check_using(
            ready(Ok(target.clone())),
            bound,
            &[],
            rx.clone(),
            Duration::from_secs(5),
            None,
        )
        .await
        .unwrap();
        assert!(direct.benchmark_observation.is_none());
        let raw = direct.report.output.clone();
        let typed = HostCheckRequest::Benchmark { name: fixture.name };
        let projected = direct.with_benchmark_observation(&typed);
        assert_eq!(projected.target, target);
        assert_eq!(projected.report.output, raw);
        let encoded = serde_json::to_value(projected).unwrap();
        assert_eq!(encoded["output"], output);
        assert_eq!(encoded["benchmarkObservation"]["outcome"], fixture.expected);
        assert_eq!(
            encoded["benchmarkObservation"]["workerCleanup"],
            "unconfirmed"
        );
        // The same direct report on another typed check receives no field.
        let ordinary = check_using(
            ready(Ok(target.clone())),
            bound,
            &[],
            rx,
            Duration::from_secs(5),
            None,
        )
        .await
        .unwrap()
        .with_benchmark_observation(&HostCheckRequest::Verify {
            mode: VerifyMode::Core,
        });
        assert!(serde_json::to_value(ordinary)
            .unwrap()
            .get("benchmarkObservation")
            .is_none());
    }

    let (_send, rx) = watch::channel(false);
    let direct = check_using(
        ready(Ok(HostActionTarget::Linux {})),
        |_| {
            let mut command = Command::new("/usr/bin/head");
            command
                .args(["-c", "131073", "/dev/zero"])
                .env_clear()
                .current_dir("/");
            Ok(command)
        },
        &[],
        rx.clone(),
        Duration::from_secs(5),
        None,
    )
    .await
    .unwrap();
    assert!(direct.report.output_truncated);
    let observed = direct.with_benchmark_observation(&HostCheckRequest::Benchmark {
        name: Benchmark::Gemm,
    });
    assert_eq!(
        serde_json::to_value(observed).unwrap()["benchmarkObservation"]["outcome"],
        json!({"state":"unusable","reason":"outputTruncated"})
    );

    let deadline = check_using(
        ready(Ok(HostActionTarget::Linux {})),
        |_| {
            let command = Command::new("/bin/cat");
            Ok(command)
        },
        &[],
        rx,
        Duration::from_millis(30),
        None,
    )
    .await;
    assert!(matches!(
        deadline.unwrap_err().error,
        crate::process::RunError::Timeout(_)
    ));
    let (_send, rx) = watch::channel(true);
    let cancelled = check_using(
        ready(Ok(HostActionTarget::Linux {})),
        |_| -> Result<Command, String> { panic!("cancelled before dispatch") },
        &[],
        rx,
        Duration::from_secs(5),
        None,
    )
    .await;
    assert!(matches!(
        cancelled.unwrap_err().error,
        crate::process::RunError::Canceled(_)
    ));
}
