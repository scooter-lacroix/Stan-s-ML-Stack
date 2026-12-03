use super::{
    CaseKind, CaseReport, CaseStatus, Plan, Progress, RunReport, Stage, Summary, TuningBackend,
    TuningSweep, Unavailable, REQUEST_SECONDS, RUN_SECONDS, START_SECONDS,
};
use std::{future::Future, time::Duration};
use tokio::{sync::watch, time::Instant};

async fn bounded<T>(
    deadline: Instant,
    cancel: &watch::Receiver<bool>,
    work: impl Future<Output = Result<T, Unavailable>>,
) -> Result<T, Unavailable> {
    let mut signal = cancel.clone();
    tokio::select! {
        biased;
        Ok(_) = signal.wait_for(|flag| *flag) => Err(Unavailable::Cancelled),
        result = tokio::time::timeout_at(deadline,work) => result.unwrap_or(Err(Unavailable::Deadline)),
    }
}

#[derive(Clone, Copy)]
struct RunWindow<'a> {
    deadline: Instant,
    cancel: &'a watch::Receiver<bool>,
    progress: &'a (dyn Fn(Progress) + Send + Sync),
}

impl RunWindow<'_> {
    fn limit(self, seconds: u64) -> Instant {
        self.deadline
            .min(Instant::now() + Duration::from_secs(seconds))
    }

    fn emit(self, id: &str, index: usize, plan: &Plan, stage: Stage, recorded_samples: usize) {
        (self.progress)(Progress {
            run_id: id.to_owned(),
            case_index: index,
            case_count: plan.cases.len(),
            stage,
            recorded_samples,
            samples_per_case: plan.workload.repeats,
        });
    }
}

async fn case(
    sweep: &dyn TuningSweep,
    plan: &Plan,
    index: usize,
    window: RunWindow<'_>,
) -> CaseReport {
    let profile = &plan.cases[index].profile;
    let mut readings = Vec::with_capacity(usize::from(plan.workload.repeats));
    if index != 0 {
        window.emit(&plan.id, index, plan, Stage::Starting, 0);
    }
    let deadline = window.limit(START_SECONDS);
    let mut worker_peak_rss_bytes = None;
    let result = match bounded(
        deadline,
        window.cancel,
        sweep.start(profile, window.cancel.clone(), deadline),
    )
    .await
    {
        Err(cause) => Err(cause),
        Ok(mut worker) => {
            let outcome = async {
                for trial in 0..=plan.workload.repeats {
                    let stage = if trial == 0 {
                        Stage::WarmingUp
                    } else {
                        Stage::Measuring
                    };
                    window.emit(&plan.id, index, plan, stage, readings.len());
                    let deadline = window.limit(REQUEST_SECONDS);
                    let raw = bounded(
                        deadline,
                        window.cancel,
                        worker.measure(plan.workload, window.cancel.clone(), deadline),
                    )
                    .await?;
                    let measured = raw.checked(plan.workload)?;
                    if trial != 0 {
                        readings.push(measured);
                        window.emit(&plan.id, index, plan, Stage::Measuring, readings.len());
                    }
                }
                Ok(())
            }
            .await;
            if outcome.is_ok() && !*window.cancel.borrow() {
                // Optional off the measured path; a slow or unavailable proc
                // reading must not delay cancel or block worker cleanup.
                worker_peak_rss_bytes = bounded(
                    window
                        .deadline
                        .min(Instant::now() + Duration::from_millis(250)),
                    window.cancel,
                    worker.process_peak_rss(),
                )
                .await
                .ok()
                .flatten();
            }
            window.emit(&plan.id, index, plan, Stage::Stopping, readings.len());
            // Cleanup is not canceled with a measurement. Drop is required
            // to reap the owned child even if wait-for-stop exceeds its bound.
            let stopped = tokio::time::timeout(Duration::from_secs(8), worker.stop())
                .await
                .unwrap_or(Err(Unavailable::WorkerUnavailable));
            stopped.and(outcome)
        }
    };
    let status = match result {
        Ok(()) => CaseStatus::Completed,
        Err(Unavailable::Cancelled) => CaseStatus::Cancelled,
        Err(_) => CaseStatus::Failed,
    };
    CaseReport {
        kind: plan.cases[index].kind,
        profile: profile.clone(),
        status,
        reason: result.err(),
        summary: Summary::from_readings(&readings),
        worker_peak_rss_bytes,
        samples: readings,
        comparable: false,
    }
}

fn blocked(planned: &super::CasePlan, reason: Unavailable) -> CaseReport {
    CaseReport {
        kind: planned.kind,
        profile: planned.profile.clone(),
        status: CaseStatus::Skipped,
        reason: Some(reason),
        samples: Vec::new(),
        summary: Summary::from_readings(&[]),
        worker_peak_rss_bytes: None,
        comparable: false,
    }
}

pub(crate) async fn run(
    backend: &dyn TuningBackend,
    plan: Plan,
    memory: crate::inference_service::MemoryApproval,
    cancel: &watch::Receiver<bool>,
    progress: &(dyn Fn(Progress) + Send + Sync),
) -> RunReport {
    let window = RunWindow {
        deadline: Instant::now() + Duration::from_secs(RUN_SECONDS),
        cancel,
        progress,
    };
    let mut cases = Vec::with_capacity(plan.cases.len());
    window.emit(&plan.id, 0, &plan, Stage::Starting, 0);
    let deadline = window.limit(START_SECONDS);
    // Never drop an in-progress hash preparation on cancellation or
    // deadline. These stop the measurement, not an owned kernel read. The
    // backend must join its verifier before this run can release admission.
    let prepared = {
        let mut preparation = backend.prepare(&plan.target, memory, cancel.clone(), deadline);
        let mut signal = cancel.clone();
        let outcome = tokio::select! {
            biased;
            _ = signal.wait_for(|flag| *flag) => Err(Unavailable::Cancelled),
            _ = tokio::time::sleep_until(deadline) => Err(Unavailable::Deadline),
            result = &mut preparation => Ok(result),
        };
        match outcome {
            Ok(result) => result,
            Err(reason) => {
                window.emit(&plan.id, 0, &plan, Stage::Stopping, 0);
                drop(preparation.await);
                Err(reason)
            }
        }
    };
    let mut skip = prepared.as_ref().err().copied();
    for (index, planned) in plan.cases.iter().enumerate() {
        if *cancel.borrow() {
            skip = Some(Unavailable::Cancelled);
        } else if Instant::now() >= window.deadline {
            skip = Some(Unavailable::Deadline);
        }
        if let Some(reason) = skip {
            let mut report = blocked(planned, reason);
            if index == 0 {
                report.status = if reason == Unavailable::Cancelled {
                    CaseStatus::Cancelled
                } else {
                    CaseStatus::Failed
                };
            }
            cases.push(report);
            continue;
        }
        let Ok(sweep) = &prepared else {
            unreachable!("a failed preparation always skips")
        };
        let entry = case(&**sweep, &plan, index, window).await;
        if matches!(
            entry.reason,
            Some(
                Unavailable::ActiveService
                    | Unavailable::MemoryReviewChanged
                    | Unavailable::IdentityChanged
                    | Unavailable::WorkerUnavailable
                    | Unavailable::Deadline
                    | Unavailable::Cancelled
            )
        ) || (index == 0 && entry.status != CaseStatus::Completed)
        {
            skip = entry.reason;
        }
        cases.push(entry);
    }
    drop(prepared);
    let comparable_baseline = cases
        .first()
        .is_some_and(|baseline| baseline.matching(plan.workload))
        && cases
            .last()
            .is_some_and(|last| last.matching(plan.workload));
    for entry in &mut cases {
        entry.comparable = comparable_baseline && entry.matching(plan.workload);
    }
    RunReport {
        id: plan.id,
        target: plan.target,
        workload: plan.workload,
        cancelled: *cancel.borrow(),
        cases,
    }
}

pub(crate) fn lay_out(
    request: &super::RunRequest,
    target: &super::Target,
) -> Result<Vec<super::CasePlan>, String> {
    let profiles = request.profiles(target)?;
    let sweep = profiles.len() > 1;
    let mut cases: Vec<_> = profiles
        .into_iter()
        .enumerate()
        .map(|(i, profile)| super::CasePlan {
            kind: if i == 0 {
                CaseKind::Baseline
            } else {
                CaseKind::Candidate
            },
            profile,
        })
        .collect();
    if sweep {
        cases.push(super::CasePlan {
            kind: CaseKind::BaselineRepeat,
            profile: target.baseline.clone(),
        });
    }
    Ok(cases)
}
