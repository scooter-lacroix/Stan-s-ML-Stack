//! Keep eligible quality cohorts from crossing changes to their shared
//! transport and authority. This digest is computed once at build time.
use sha2::{Digest, Sha256};
use std::{fmt::Write as _, fs, io};

// Conservative invalidation by exact shared source: not a hash of the UI,
// unrelated packages or private model files. Change this domain/list before
// treating newer semantics outside these files as comparable historical runs.
const SOURCES: &[&str] = &[
    "src/inference_eval/history.rs",
    "src/inference_eval/mod.rs",
    "src/inference_eval/preview_recovery.rs",
    "src/inference_eval/protocol.rs",
    "src/inference_eval/tasks.rs",
    "src/inference_eval/workload.rs",
    "src/inference_http/accounting.rs",
    "src/inference_http/mod.rs",
    "src/inference_http/peer.rs",
    "src/inference_http/sse.rs",
    "src/inference_service/linux.rs",
    "src/inference_service/mod.rs",
    "src/inference_service/prompt_format.rs",
    "src/inference_service/readiness.rs",
    "src/inference_tuning/host_scope.rs",
    "src/inference_tuning/manager.rs",
    "src/inference_tuning/manager/native.rs",
    "src/inference_tuning/manager/native/target.rs",
];

pub fn generate() -> io::Result<()> {
    let mut digest = Sha256::new();
    digest.update(b"rusty-stack-local-eval-cohort/v2\0");
    for &path in SOURCES {
        println!("cargo:rerun-if-changed={path}");
        let source = fs::read(path)?;
        digest.update((path.len() as u64).to_be_bytes());
        digest.update(path.as_bytes());
        digest.update((source.len() as u64).to_be_bytes());
        digest.update(&source);
    }
    let mut hex = String::with_capacity(64);
    for byte in digest.finalize() {
        write!(hex, "{byte:02x}").expect("format into a String");
    }
    println!("cargo:rustc-env=RUSTY_EVAL_COHORT_SHA256={hex}");
    Ok(())
}
