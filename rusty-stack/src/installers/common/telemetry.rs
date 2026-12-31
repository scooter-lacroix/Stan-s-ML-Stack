use super::{log_warn, SealedToken};
use crate::core::telemetry_types::scan_json_for_personal_data;
use crate::state::GPUInfo;
use crate::telemetry::OptInGate;
use serde::{Deserialize, Serialize};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum BuildReportStatus {
    Success,
    Failure,
}

/// Bundled build-output artifacts for [`BuildReport::from_hardware`].
///
/// Groups the fields that describe the produced build (commit, paths, flags,
/// binary metadata) so `from_hardware` stays under clippy's argument threshold.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BuildReportArtifacts {
    pub git_commit: String,
    pub install_path: String,
    pub cmake_flags: Vec<String>,
    pub verification_path: String,
    pub binary_version: String,
    pub was_prebuilt: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BuildReport {
    pub gpu_arch: String,
    pub gpu_count: usize,
    pub gpu_name: String,
    pub rocm_version: String,
    pub os: String,
    pub os_distro: String,
    pub build_duration_seconds: u64,
    pub git_commit: String,
    pub build_status: BuildReportStatus,
    pub install_path: String,
    pub cmake_flags: Vec<String>,
    pub verification_path: String,
    pub rdna3_validation_passed: bool,
    pub wmma_available: bool,
    pub shared_memory_ok: bool,
    pub tokens_per_second_wmma: Option<f32>,
    pub tokens_per_second_fallback: Option<f32>,
    pub binary_version: String,
    pub was_prebuilt: bool,
}

impl BuildReport {
    pub fn from_hardware(
        gpu: &GPUInfo,
        os: impl Into<String>,
        os_distro: impl Into<String>,
        build_duration: Duration,
        artifacts: BuildReportArtifacts,
    ) -> Self {
        Self {
            gpu_arch: gpu.architecture.clone(),
            gpu_count: gpu.gpu_count,
            gpu_name: gpu.model.clone(),
            rocm_version: gpu.rocm_version.clone(),
            os: os.into(),
            os_distro: os_distro.into(),
            build_duration_seconds: build_duration.as_secs(),
            git_commit: artifacts.git_commit,
            build_status: BuildReportStatus::Success,
            install_path: artifacts.install_path,
            cmake_flags: artifacts.cmake_flags,
            verification_path: artifacts.verification_path,
            rdna3_validation_passed: false,
            wmma_available: false,
            shared_memory_ok: false,
            tokens_per_second_wmma: None,
            tokens_per_second_fallback: None,
            binary_version: artifacts.binary_version,
            was_prebuilt: artifacts.was_prebuilt,
        }
    }
}

pub fn submit_build_report(report: BuildReport) {
    if !OptInGate::new().is_ok_and(|gate| gate.build_reports_enabled()) {
        return;
    }
    let payload = build_report_payload(&report);
    let wire = payload.to_string();
    if !scan_json_for_personal_data(&wire).is_empty()
        || [&report.gpu_arch, &report.gpu_name, &report.rocm_version]
            .iter()
            .any(|field| {
                field.len() > 128
                    || !field.chars().all(|ch| {
                        ch.is_ascii_alphanumeric() || " ._-()+".contains(ch)
                    })
            })
    {
        log_warn("Skipping build telemetry because a field failed privacy validation");
        return;
    }

    let mut token = SealedToken::from_env();
    if token.as_str().is_empty() {
        return;
    }
    let response = ureq::post(submission_endpoint())
        .header("Authorization", format!("Bearer {}", token.as_str()))
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .header("User-Agent", "rusty-stack")
        .header("Content-Type", "application/json")
        .send(wire.as_bytes());

    token.purge();
    if let Err(err) = response {
        log_warn(&format!("telemetry dispatch failed: {}", err));
    }

}

pub fn build_report_payload(report: &BuildReport) -> serde_json::Value {
    serde_json::json!({
        "event_type": "build-validation-report",
        "client_payload": {
            "gpu_arch": report.gpu_arch,
            "gpu_count": report.gpu_count,
            "gpu_name": report.gpu_name,
            "rocm_version": report.rocm_version,
            "os": std::env::consts::OS,
            "build_duration_seconds": report.build_duration_seconds,
            "build_status": report.build_status,
            "was_prebuilt": report.was_prebuilt,
        },
    })
}

pub fn submission_endpoint() -> &'static str {
    "https://api.github.com/repos/scooter-lacroix/llama.cpp-turboquant-hip/dispatches"
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn build_report_serializes_all_fields() {
        let gpu = GPUInfo {
            architecture: "gfx1100".into(),
            gpu_count: 2,
            model: "AMD Radeon RX 7900 XTX".into(),
            rocm_version: "7.2.1".into(),
            ..Default::default()
        };
        let report = BuildReport::from_hardware(
            &gpu,
            "linux",
            "ubuntu",
            Duration::from_secs(42),
            BuildReportArtifacts {
                git_commit: "abc123".into(),
                install_path: "/tmp/install".into(),
                cmake_flags: vec!["-DGGML_HIP=ON".into()],
                verification_path: "/tmp/verify".into(),
                binary_version: "v0.4.0".into(),
                was_prebuilt: true,
            },
        );

        let json = serde_json::to_value(report).unwrap();
        for key in [
            "gpu_arch",
            "gpu_count",
            "gpu_name",
            "rocm_version",
            "os",
            "os_distro",
            "build_duration_seconds",
            "git_commit",
            "build_status",
            "install_path",
            "cmake_flags",
            "verification_path",
            "rdna3_validation_passed",
            "wmma_available",
            "shared_memory_ok",
            "tokens_per_second_wmma",
            "tokens_per_second_fallback",
            "binary_version",
            "was_prebuilt",
        ] {
            assert!(json.get(key).is_some(), "missing key {key}");
        }
    }

    #[test]
    fn submission_payload_matches_repository_dispatch_format() {
        let gpu = GPUInfo {
            architecture: "gfx1100".into(),
            gpu_count: 1,
            model: "AMD Radeon RX 7900 XTX".into(),
            rocm_version: "7.2.1".into(),
            ..Default::default()
        };
        let report = BuildReport::from_hardware(
            &gpu,
            "linux",
            "ubuntu",
            Duration::from_secs(12),
            BuildReportArtifacts {
                git_commit: "commit123".into(),
                install_path: "/opt/mlstack".into(),
                cmake_flags: vec!["-DGGML_HIP=ON".into(), "-DGPU_TARGETS=gfx1100".into()],
                verification_path: "/tmp/verify".into(),
                binary_version: "v0.4.0".into(),
                was_prebuilt: false,
            },
        );

        let payload = build_report_payload(&report);
        assert_eq!(
            payload["event_type"],
            serde_json::Value::String("build-validation-report".into())
        );
        assert_eq!(payload["client_payload"]["gpu_arch"], "gfx1100");
        assert_eq!(payload["client_payload"]["build_duration_seconds"], 12);
        let fields = payload["client_payload"].as_object().unwrap();
        assert_eq!(fields.len(), 8);
        for key in ["install_path", "verification_path", "cmake_flags", "git_commit", "binary_version", "os_distro"] {
            assert!(!fields.contains_key(key), "unexpected field {key}");
        }
        assert!(!payload.to_string().contains("/opt/mlstack"));
    }
}
