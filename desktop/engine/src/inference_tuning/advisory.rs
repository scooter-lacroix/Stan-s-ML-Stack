//! Read-only recommendation for a *live* completed native comparison.
//! It cannot create an apply plan, change profile authority, or qualify hardware.
use super::RunReport;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "camelCase")]
pub enum MeasuredAdvisory {
    ObservedFaster {
        #[serde(rename = "caseIndex")]
        case_index: usize,
    },
    Inconclusive {
        reason: AdvisoryReason,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum AdvisoryReason {
    CleanupUnconfirmed,
    Cancelled,
    ProfileInvalidated,
    InvalidEvidence,
    NoComparison,
    UnsupportedComparison,
    IncompleteComparison,
    BaselineDrift,
    NoSeparatedCandidate,
}

impl MeasuredAdvisory {
    pub(super) fn for_live_report(report: &RunReport, cleanup_confirmed: bool) -> Self {
        if !cleanup_confirmed {
            return Self::inconclusive(AdvisoryReason::CleanupUnconfirmed);
        }
        if report.cancelled {
            return Self::inconclusive(AdvisoryReason::Cancelled);
        }
        if report.invalidated_profile {
            return Self::inconclusive(AdvisoryReason::ProfileInvalidated);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            native::observed(report)
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            Self::inconclusive(AdvisoryReason::UnsupportedComparison)
        }
    }

    fn inconclusive(reason: AdvisoryReason) -> Self {
        Self::Inconclusive { reason }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod native {
    use super::*;
    use crate::{
        inference_service::RUSTY_LLAMA_ARCHIVE_SHA256,
        inference_tuning::{history, CaseReport, CaseStatus, Parameter},
    };

    #[derive(Clone, Copy)]
    struct Range {
        min: f64,
        max: f64,
    }

    // Rank the actual request samples, not a worker's claimed summary or
    // an external estimate. The shared validator has corroborated each
    // rate and summary against these exact counts and durations.
    fn range(entry: &CaseReport) -> Option<Range> {
        let mut result = Range {
            min: f64::INFINITY,
            max: 0.0,
        };
        for sample in &entry.samples {
            let rate = f64::from(sample.generated_tokens) * 1000.0 / sample.elapsed_ms;
            if !rate.is_finite() || rate <= 0.0 {
                return None;
            }
            result.min = result.min.min(rate);
            result.max = result.max.max(rate);
        }
        (result.min <= result.max).then_some(result)
    }

    pub(super) fn observed(report: &RunReport) -> MeasuredAdvisory {
        use AdvisoryReason::*;
        use MeasuredAdvisory as Advice;
        if !history::valid_native_report(report) {
            return Advice::inconclusive(InvalidEvidence);
        }
        if report.cases.len() == 1 {
            return Advice::inconclusive(NoComparison);
        }
        // Only the current pinned native owner's reviewed lower CPU-thread
        // alternatives qualify. A general valid report, for example a
        // different backend or historical runtime, does not grant advice.
        let target = &report.target;
        let [option] = target.parameters.as_slice() else {
            return Advice::inconclusive(UnsupportedComparison);
        };
        let Some(baseline) = target
            .baseline
            .value(Parameter::CpuThreads)
            .filter(|n| *n > 1)
        else {
            return Advice::inconclusive(UnsupportedComparison);
        };
        if target.fingerprint.runtime_sha256 != RUSTY_LLAMA_ARCHIVE_SHA256
            || option.parameter != Parameter::CpuThreads
            || option.values.iter().any(|&n| n > baseline)
        {
            return Advice::inconclusive(UnsupportedComparison);
        }
        let last = report.cases.len() - 1;
        if !report.cases[1..last].iter().all(|case| {
            case.profile.value(Parameter::CpuThreads).is_some_and(|n| {
                n < baseline
                    && option.values.contains(&n)
                    && case.profile == target.baseline.switched(Parameter::CpuThreads, n)
            })
        }) {
            return Advice::inconclusive(UnsupportedComparison);
        }
        // The shared report validator reconstructs the distinct reviewed
        // case roster and verifies samples/summary and context. Advice
        // needs every scheduled case, not only its apparently fast candidate.
        let slot = report.cases[0].effective_context_tokens;
        if slot.is_none()
            || !report.cases.iter().all(|case| {
                case.status == CaseStatus::Completed
                    && case.reason.is_none()
                    && case.comparable
                    && case.effective_context_tokens == slot
                    && case.matching(report.workload)
            })
        {
            return Advice::inconclusive(IncompleteComparison);
        }
        let Some(ranges) = report.cases.iter().map(range).collect::<Option<Vec<_>>>() else {
            return Advice::inconclusive(InvalidEvidence);
        };
        let baseline = ranges[0];
        let repeat = ranges[last];
        if baseline.min > repeat.max || repeat.min > baseline.max {
            return Advice::inconclusive(BaselineDrift);
        }
        // Strict separation from *both* baseline ranges and every other
        // tested candidate. Touching/overlapping ranges and ties do not
        // prove an observed winner. No statistical confidence is inferred.
        let mut winners = (1..last).filter(|&index| {
            ranges
                .iter()
                .enumerate()
                .all(|(other, bounds)| other == index || ranges[index].min > bounds.max)
        });
        match (winners.next(), winners.next()) {
            (Some(case_index), None) => Advice::ObservedFaster { case_index },
            _ => Advice::inconclusive(NoSeparatedCandidate),
        }
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::{
        inference_service::RUSTY_LLAMA_ARCHIVE_SHA256,
        inference_tuning::{
            runner, Backend, CaseReport, CaseStatus, Fingerprint, Parameter, Profile, RunRequest,
            Sample, Search, Setting, Summary, SupportedParameter, Target, Unavailable, Workload,
        },
    };

    const WINNER: MeasuredAdvisory = MeasuredAdvisory::ObservedFaster { case_index: 1 };

    fn fixture() -> RunReport {
        let workload = Workload::default();
        let target = Target {
            id: format!("native-{}", "a".repeat(64)),
            model: "Synthetic fixture".into(),
            backend: Backend::LlamaCpp,
            runtime: "Pinned fixture, not hardware".into(),
            device: "Synthetic device".into(),
            fingerprint: Fingerprint {
                model_receipt_sha256: "a".repeat(64),
                runtime_sha256: RUSTY_LLAMA_ARCHIVE_SHA256.into(),
                hardware_sha256: "b".repeat(64),
                environment_sha256: "c".repeat(64),
            },
            max_context_tokens: 4096,
            observed_slot_context_tokens: Some(1024),
            model_training_context_tokens: Some(4096),
            model_file_bytes: 1024,
            baseline: Profile {
                settings: vec![Setting {
                    parameter: Parameter::CpuThreads,
                    value: 4,
                }],
            },
            parameters: vec![SupportedParameter {
                parameter: Parameter::CpuThreads,
                values: vec![1, 2, 4],
            }],
        };
        let request = RunRequest {
            target_id: target.id.clone(),
            workload,
            search: Search::Sweep {
                parameter: Parameter::CpuThreads,
                alternatives: vec![1, 2],
            },
        };
        let plans = runner::lay_out(&request, &target).unwrap();
        let mut report = RunReport {
            id: "tuning-1".into(),
            target,
            workload,
            cancelled: false,
            invalidated_profile: false,
            cases: plans
                .into_iter()
                .map(|plan| CaseReport {
                    kind: plan.kind,
                    profile: plan.profile,
                    status: CaseStatus::Completed,
                    reason: None,
                    samples: vec![],
                    effective_context_tokens: Some(1024),
                    summary: Summary::from_readings(&[]),
                    worker_peak_rss_bytes: None,
                    comparable: true,
                })
                .collect(),
        };
        timings(&mut report, 0, [150_000, 140_000, 160_000]);
        timings(&mut report, 1, [90_000, 85_000, 100_000]);
        timings(&mut report, 2, [120_000, 125_000, 130_000]);
        timings(&mut report, 3, [145_000, 155_000, 165_000]);
        report
    }

    fn timings(report: &mut RunReport, index: usize, elapsed: [u64; 3]) {
        let workload = report.workload;
        let samples = elapsed
            .into_iter()
            .map(|elapsed_us| {
                Sample {
                    prompt_tokens: workload.prompt_tokens,
                    generated_tokens: workload.generate_tokens,
                    elapsed_us,
                    first_output_us: None,
                    first_token_us: None,
                    prefill: None,
                    decode: None,
                }
                .checked(workload)
                .unwrap()
            })
            .collect::<Vec<_>>();
        report.cases[index].summary = Summary::from_readings(&samples);
        report.cases[index].samples = samples;
    }

    fn advice(report: &RunReport) -> MeasuredAdvisory {
        MeasuredAdvisory::for_live_report(report, true)
    }

    #[test]
    fn unique_recomputed_observed_range_wins_but_touch_overlap_tie_and_drift_do_not() {
        let report = fixture();
        assert_eq!(advice(&report), WINNER);
        // No proof when a different candidate's maximum meets the apparent
        // winner's minimum, or either baseline can do so.
        for (index, durations) in [
            (2, [100_000, 120_000, 130_000]),
            (2, [95_000, 120_000, 130_000]),
            (2, [90_000, 85_000, 100_000]),
            (0, [100_000, 140_000, 160_000]),
            (3, [100_000, 155_000, 165_000]),
        ] {
            let mut test = report.clone();
            timings(&mut test, index, durations);
            assert_eq!(
                advice(&test),
                MeasuredAdvisory::inconclusive(AdvisoryReason::NoSeparatedCandidate)
            );
        }
        let mut slower = report.clone();
        timings(&mut slower, 1, [200_000, 210_000, 220_000]);
        assert_eq!(
            advice(&slower),
            MeasuredAdvisory::ObservedFaster { case_index: 2 }
        );
        timings(&mut slower, 2, [190_000, 200_000, 210_000]);
        assert_eq!(
            advice(&slower),
            MeasuredAdvisory::inconclusive(AdvisoryReason::NoSeparatedCandidate)
        );
        let mut drifted = report.clone();
        timings(&mut drifted, 3, [170_000, 180_000, 190_000]);
        assert_eq!(
            advice(&drifted),
            MeasuredAdvisory::inconclusive(AdvisoryReason::BaselineDrift)
        );
        let mut baseline_only = report;
        baseline_only.cases.truncate(1);
        assert_eq!(
            advice(&baseline_only),
            MeasuredAdvisory::inconclusive(AdvisoryReason::NoComparison)
        );
    }

    #[test]
    fn running_or_incomplete_unverified_malformed_or_other_axis_evidence_never_recommends() {
        let report = fixture();
        assert_eq!(
            MeasuredAdvisory::for_live_report(&report, false),
            MeasuredAdvisory::inconclusive(AdvisoryReason::CleanupUnconfirmed)
        );
        let mutations: &[fn(&mut RunReport)] = &[
            |r| r.cancelled = true,
            |r| r.invalidated_profile = true,
            |r| {
                r.cases.pop();
            },
            |r| r.cases[2].profile = r.cases[1].profile.clone(),
            |r| {
                r.cases[1].profile.settings.push(Setting {
                    parameter: Parameter::GpuLayers,
                    value: 1,
                })
            },
            |r| r.cases[1].profile.settings[0].value = 3,
            |r| {
                r.target.parameters[0].values.push(8);
                r.cases[1].profile.settings[0].value = 8;
            },
            |r| r.target.fingerprint.runtime_sha256 = "d".repeat(64),
            |r| r.target.fingerprint.environment_sha256 = "wrong".into(),
            |r| r.target.fingerprint.hardware_sha256 = "wrong".into(),
            |r| r.target.fingerprint.model_receipt_sha256 = "wrong".into(),
            |r| r.target.id = "unbound".into(),
            |r| r.target.observed_slot_context_tokens = Some(1025),
            |r| r.cases[1].effective_context_tokens = Some(1025),
            |r| r.cases[1].effective_context_tokens = None,
            |r| r.workload.repeats = 2,
            |r| r.cases[1].samples[0].generated_tokens -= 1,
            |r| r.cases[1].samples[0].elapsed_ms = f64::NAN,
            |r| r.cases[1].samples[0].request_tokens_per_second += 1.0,
            |r| {
                r.cases[1]
                    .summary
                    .request_tokens_per_second
                    .as_mut()
                    .unwrap()
                    .max += 1.0
            },
            |r| {
                let _ = r.cases[1].samples.pop();
            },
            |r| r.cases[1].comparable = false,
            |r| {
                r.cases[1].status = CaseStatus::Failed;
                r.cases[1].reason = Some(Unavailable::InvalidEvidence);
                r.cases[1].comparable = false;
            },
            |r| {
                r.cases[1].status = CaseStatus::Failed;
                r.cases[1].reason = Some(Unavailable::WorkerUnavailable);
                for case in &mut r.cases {
                    case.comparable = false;
                }
                for case in &mut r.cases[2..] {
                    case.status = CaseStatus::Skipped;
                    case.reason = Some(Unavailable::WorkerUnavailable);
                    case.samples.clear();
                    case.summary = Summary::from_readings(&[]);
                    case.effective_context_tokens = None;
                }
            },
        ];
        for mutate in mutations {
            let mut forged = report.clone();
            mutate(&mut forged);
            assert!(matches!(
                advice(&forged),
                MeasuredAdvisory::Inconclusive { .. }
            ));
        }
    }

    #[test]
    fn one_token_is_a_real_short_request_rate_not_sustained_throughput() {
        let mut report = fixture();
        report.workload.generate_tokens = 1;
        for (index, elapsed) in [
            [150_000, 140_000, 160_000],
            [90_000, 85_000, 100_000],
            [120_000, 125_000, 130_000],
            [145_000, 155_000, 165_000],
        ]
        .into_iter()
        .enumerate()
        {
            timings(&mut report, index, elapsed);
        }
        assert_eq!(advice(&report), WINNER);
    }
}
