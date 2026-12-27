use super::{
    Backend, CaseKind, CaseReport, CaseStatus, Plan, Progress, RequestCapacity, RunReport, Stage,
    Summary, TuningBackend, TuningSweep, Unavailable, REQUEST_SECONDS, RUN_SECONDS, START_SECONDS,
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

async fn interrupt_at(deadline: Instant, mut cancel: watch::Receiver<bool>) -> Unavailable {
    tokio::select! {
        biased;
        _ = cancel.wait_for(|flag| *flag) => Unavailable::Cancelled,
        _ = tokio::time::sleep_until(deadline) => Unavailable::Deadline,
    }
}

async fn owned_phase<T, F>(
    work: impl Future<Output = Result<T, Unavailable>>,
    interruption: impl Future<Output = Unavailable>,
    stopping: impl FnOnce(),
    settle_late: impl FnOnce(Result<T, Unavailable>) -> F,
) -> Result<T, Unavailable>
where
    F: Future<Output = Result<(), Unavailable>>,
{
    tokio::pin!(work);
    let reason = tokio::select! {
        biased;
        reason = interruption => reason,
        result = &mut work => return result,
    };
    stopping();
    // A deadline/cancel stops admitting measurements, not kernel reads or
    // an already-born process. No successful late authority escapes here.
    settle_late(work.await).await?;
    Err(reason)
}

async fn settle_late_worker(
    result: Result<Box<dyn super::TuningWorker>, Unavailable>,
) -> Result<(), Unavailable> {
    match result {
        Ok(worker) => worker
            .drain_after_interrupt()
            .await
            .map_err(|_| Unavailable::WorkerUnavailable),
        Err(Unavailable::WorkerUnavailable) => Err(Unavailable::WorkerUnavailable),
        Err(_) => Ok(()),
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

/// A previously applied profile supplies an exact same-target cohort even if
/// the Interactive Ready endpoint did not expose a slot. Retain positive
/// contradictory evidence through cleanup without changing the public reason.
struct Cohort {
    expected: Option<u32>,
    applied_context: Option<u32>,
    disputed_applied: bool,
}

async fn case(
    sweep: &dyn TuningSweep,
    plan: &Plan,
    index: usize,
    window: RunWindow<'_>,
    cohort: &mut Cohort,
) -> CaseReport {
    let profile = &plan.cases[index].profile;
    let mut readings = Vec::with_capacity(usize::from(plan.workload.repeats));
    if index != 0 {
        window.emit(&plan.id, index, plan, Stage::Starting, 0);
    }
    let deadline = window.limit(START_SECONDS);
    let mut worker_peak_rss_bytes = None;
    let mut effective_context_tokens = None;
    let result = match owned_phase(
        sweep.start(profile, window.cancel.clone(), deadline),
        interrupt_at(deadline, window.cancel.clone()),
        || window.emit(&plan.id, index, plan, Stage::Stopping, 0),
        settle_late_worker,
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
                    let mut capacity = RequestCapacity::new(
                        plan.workload,
                        plan.target.max_context_tokens,
                        cohort.expected,
                    );
                    if plan.target.backend == Backend::LlamaCpp {
                        capacity = capacity
                            .with_model_training_context(plan.target.model_training_context_tokens);
                    }
                    let result = bounded(
                        deadline,
                        window.cancel,
                        worker.measure(&mut capacity, window.cancel.clone(), deadline),
                    )
                    .await;
                    cohort.disputed_applied |= cohort
                        .applied_context
                        .is_some_and(|prior| capacity.disputes_applied_context(prior));
                    let raw = result?;
                    let verified = capacity.verified_effective()?;
                    let measured = raw.checked(plan.workload)?;
                    // With neither a Ready slot nor a same-target applied
                    // result, the admitted baseline warmup supplies the cohort.
                    cohort.expected.get_or_insert(verified);
                    effective_context_tokens = Some(verified);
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
        effective_context_tokens,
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
        effective_context_tokens: None,
        worker_peak_rss_bytes: None,
        comparable: false,
    }
}

/// The runner and durable history use the same exact stop boundary.
pub(super) fn stops_cohort(index: usize, entry: &CaseReport) -> bool {
    matches!(
        entry.reason,
        Some(
            Unavailable::ActiveService
                | Unavailable::MemoryReviewChanged
                | Unavailable::IdentityChanged
                | Unavailable::EffectiveContextUnverified
                | Unavailable::EffectiveContextTooSmall
                | Unavailable::EffectiveContextChanged
                | Unavailable::SlotContextInconsistent
                | Unavailable::WorkerUnavailable
                | Unavailable::Deadline
                | Unavailable::Cancelled
        )
    ) || (index == 0 && entry.status != CaseStatus::Completed)
}

pub(crate) async fn run(
    backend: &dyn TuningBackend,
    plan: Plan,
    memory: crate::inference_service::MemoryApproval,
    applied_context: Option<u32>,
    cancel: &watch::Receiver<bool>,
    progress: &(dyn Fn(Progress) + Send + Sync),
) -> (RunReport, bool) {
    let window = RunWindow {
        deadline: Instant::now() + Duration::from_secs(RUN_SECONDS),
        cancel,
        progress,
    };
    let mut cases = Vec::with_capacity(plan.cases.len());
    window.emit(&plan.id, 0, &plan, Stage::Starting, 0);
    let deadline = window.limit(START_SECONDS);
    let prepared = owned_phase(
        backend.prepare(&plan.target, memory, cancel.clone(), deadline),
        interrupt_at(deadline, cancel.clone()),
        || window.emit(&plan.id, 0, &plan, Stage::Stopping, 0),
        |late| async {
            drop(late);
            Ok(())
        },
    )
    .await;
    let mut skip = prepared.as_ref().err().copied();
    let mut cohort = Cohort {
        expected: plan.target.observed_slot_context_tokens.or(applied_context),
        applied_context,
        disputed_applied: false,
    };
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
        let entry = case(&**sweep, &plan, index, window, &mut cohort).await;
        if stops_cohort(index, &entry) {
            skip = entry.reason;
        }
        cases.push(entry);
    }
    drop(prepared);
    let cancelled = *cancel.borrow();
    let matching = |entry: &CaseReport| {
        cohort.expected.is_some()
            && entry.effective_context_tokens == cohort.expected
            && entry.matching(plan.workload)
    };
    let comparable_baseline =
        !cancelled && cases.first().is_some_and(matching) && cases.last().is_some_and(matching);
    for entry in &mut cases {
        entry.comparable = comparable_baseline && matching(entry);
    }
    (
        RunReport {
            id: plan.id,
            target: plan.target,
            workload: plan.workload,
            cancelled,
            // Only the owner can say it actually retired profile state.
            invalidated_profile: false,
            cases,
        },
        cohort.disputed_applied,
    )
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

#[cfg(test)]
mod ownership_tests {
    use super::*;
    use crate::inference_tuning::{AdapterFuture, Sample, TuningWorker};
    use std::{
        pin::Pin,
        sync::atomic::{AtomicBool, Ordering},
    };
    use tokio::sync::oneshot;

    struct LateWorker {
        stopping: oneshot::Sender<()>,
        cleaned: oneshot::Receiver<Result<(), Unavailable>>,
    }

    impl TuningWorker for LateWorker {
        fn measure<'a>(
            &'a mut self,
            _: &'a mut RequestCapacity,
            _: watch::Receiver<bool>,
            _: Instant,
        ) -> AdapterFuture<'a, Sample> {
            panic!("An interrupted start returned a measurable worker")
        }

        fn process_peak_rss(&mut self) -> AdapterFuture<'_, Option<u64>> {
            panic!("An interrupted start returned retained metrics")
        }

        fn stop(self: Box<Self>) -> AdapterFuture<'static, ()> {
            panic!("Late cleanup must use the explicit interruption drain")
        }

        fn drain_after_interrupt(self: Box<Self>) -> AdapterFuture<'static, ()> {
            Box::pin(async move {
                self.stopping.send(()).unwrap();
                self.cleaned.await.unwrap()
            })
        }
    }

    async fn must_be_pending<T>(mut work: Pin<&mut impl Future<Output = T>>) {
        std::future::poll_fn(|cx| {
            assert!(work.as_mut().poll(cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
    }

    #[tokio::test]
    async fn canceled_and_deadline_trial_starts_drain_metadata_and_any_late_child() {
        for reason in [Unavailable::Cancelled, Unavailable::Deadline] {
            for cleaned in [Ok(()), Err(Unavailable::WorkerUnavailable)] {
                let stopping = AtomicBool::new(false);
                let (interrupt, interrupted) = oneshot::channel();
                let (admitted, ready) = oneshot::channel();
                let (child_stopping, observe_stop) = oneshot::channel();
                let (finish_stop, child_cleaned) = oneshot::channel();
                let phase = owned_phase(
                    async { ready.await.unwrap() },
                    async { interrupted.await.unwrap() },
                    || {
                        assert!(!stopping.swap(true, Ordering::AcqRel));
                    },
                    settle_late_worker,
                );
                tokio::pin!(phase);
                must_be_pending(phase.as_mut()).await;
                interrupt.send(reason).unwrap();
                must_be_pending(phase.as_mut()).await;
                assert!(stopping.load(Ordering::Acquire));
                // Only release the fake startup's metadata gate after proving
                // the outer owning future is still pending after interruption.
                assert!(admitted
                    .send(Ok(Box::new(LateWorker {
                        stopping: child_stopping,
                        cleaned: child_cleaned,
                    })))
                    .is_ok());
                must_be_pending(phase.as_mut()).await;
                observe_stop.await.unwrap();
                // No deadline or elapsed wait stands in for exact cleanup.
                finish_stop.send(cleaned).unwrap();
                let error = phase.await.err().expect("late worker cannot be measured");
                assert_eq!(error, cleaned.err().unwrap_or(reason));
            }
        }
    }

    #[tokio::test]
    async fn interrupted_trial_that_never_became_ready_is_not_re_admitted() {
        let (finished, startup) = oneshot::channel();
        let phase = owned_phase(
            async { startup.await.unwrap() },
            async { Unavailable::Cancelled },
            || {},
            settle_late_worker,
        );
        tokio::pin!(phase);
        must_be_pending(phase.as_mut()).await;
        assert!(finished.send(Err(Unavailable::Cancelled)).is_ok());
        assert_eq!(phase.await.err(), Some(Unavailable::Cancelled));
    }
}
