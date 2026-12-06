//! Reproducible diagnostics for the actual UI-independent paths, without WebView
//! timing noise. Run the optimized build on a named host, not in debug CI.
use rusty_stack_desktop_engine::{catalog, checked_selection, Check, Host};
use std::{hint::black_box, time::Instant};

fn sample(name: &str, mut work: impl FnMut()) {
    const SAMPLES: usize = 2000;
    const BATCH: u32 = 64;
    let mut times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let t = Instant::now();
        for _ in 0..BATCH {
            work();
        }
        times.push(t.elapsed());
    }
    times.sort_unstable();
    let mean_ns = |idx: usize| times[idx].as_secs_f64() * 1e9 / f64::from(BATCH);
    println!("{name}: batch-mean ns/op p50 {:.2}, p95 {:.2}, p99 {:.2}, worst {:.2} ({SAMPLES} batches × {BATCH}; includes loop and timer overhead)",
         mean_ns(SAMPLES/2),mean_ns(SAMPLES*95/100),mean_ns(SAMPLES*99/100),mean_ns(SAMPLES-1));
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let entries = catalog()?;
    println!(
        "Cold embedded manifest: {} entries in {:?}",
        entries.len(),
        started.elapsed()
    );
    let ids = ["rocm", "pytorch", "llama-cpp"].map(String::from);
    sample("Empty instrumentation loop", || {
        black_box(());
    });
    sample("Cached manifest access", || {
        black_box(catalog().unwrap());
    });
    sample("Validate three component selections", || {
        checked_selection(black_box(&ids)).unwrap();
    });
    if std::env::args().any(|arg| arg == "--cli") {
        let t = Instant::now();
        let host = Host::current();
        let p = rusty_stack_desktop_engine::probe(host, None).await;
        println!(
            "Host runtime probe: {:?}; {}",
            t.elapsed(),
            p.runtime.detail
        );
        if p.runtime.available != Some(true) {
            return Err("No actual host CLI detected".into());
        }
        let (_keep, cancel) = tokio::sync::watch::channel(false);
        let t = Instant::now();
        let checked =
            rusty_stack_desktop_engine::check(host, None, Check::Benchmarks, cancel).await?;
        if p.target.as_ref() != Some(&checked.target) {
            return Err(
                "The CLI target changed between probe and check. Retry the measurement.".into(),
            );
        }
        let report = checked.report;
        println!(
            "Real CLI bench --list: {:?}, status {:?}, {} stdout bytes, {} stderr bytes",
            t.elapsed(),
            report.exit_code,
            report.output.len(),
            report.diagnostics.len()
        );
        if !report.ok || report.output_truncated || !report.output.contains("gpu-capability") {
            return Err(format!(
                "Actual CLI benchmark listing was not confirmed: {}",
                report.diagnostics
            )
            .into());
        }
    }
    // Never convert host-dependent timings into a pass/fail threshold.
    Ok(())
}
