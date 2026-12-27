use super::{Profile, Target, Unavailable, Workload};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug)]
pub struct BackendPhase {
    /// Backend actual observed count, not requested count or stream chunks.
    pub tokens: u32,
    pub elapsed_us: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    pub elapsed_us: u64,
    pub first_output_us: Option<u64>,
    pub first_token_us: Option<u64>,
    pub prefill: Option<BackendPhase>,
    pub decode: Option<BackendPhase>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Reading {
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    pub elapsed_ms: f64,
    pub first_output_ms: Option<f64>,
    pub first_token_ms: Option<f64>,
    pub request_tokens_per_second: f64,
    pub prefill_tokens_per_second: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
}

impl Sample {
    pub(crate) fn checked(self, workload: Workload) -> Result<Reading, Unavailable> {
        if self.prompt_tokens == 0
            || self.prompt_tokens > workload.prompt_tokens
            || self.generated_tokens == 0
            || self.generated_tokens > workload.generate_tokens
            || self.elapsed_us == 0
            || self.elapsed_us > super::REQUEST_SECONDS * 1_000_000
        {
            return Err(Unavailable::InvalidEvidence);
        }
        let ms = |us| us as f64 / 1000.0;
        let rate = |tokens, us| f64::from(tokens) * 1_000_000.0 / us as f64;
        let phase_rate = |phase: Option<BackendPhase>, cap| {
            phase
                .filter(|phase| {
                    phase.tokens > 0
                        && phase.tokens <= cap
                        && phase.elapsed_us > 0
                        && phase.elapsed_us <= self.elapsed_us
                })
                .map(|phase| rate(phase.tokens, phase.elapsed_us))
        };
        Ok(Reading {
            prompt_tokens: self.prompt_tokens,
            generated_tokens: self.generated_tokens,
            elapsed_ms: ms(self.elapsed_us),
            first_output_ms: self
                .first_output_us
                .filter(|&at| at > 0 && at <= self.elapsed_us)
                .map(ms),
            first_token_ms: self
                .first_token_us
                .filter(|&at| at > 0 && at <= self.elapsed_us)
                .map(ms),
            request_tokens_per_second: rate(self.generated_tokens, self.elapsed_us),
            prefill_tokens_per_second: phase_rate(self.prefill, self.prompt_tokens),
            decode_tokens_per_second: phase_rate(self.decode, self.generated_tokens),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Distribution {
    pub count: usize,
    pub median: f64,
    pub min: f64,
    pub max: f64,
}

fn summarize(readings: &[Reading], get: impl Fn(&Reading) -> Option<f64>) -> Option<Distribution> {
    let mut values: Vec<_> = readings.iter().filter_map(get).collect();
    values.sort_unstable_by(f64::total_cmp);
    let count = values.len();
    let min = *values.first()?;
    let max = values[count - 1];
    let median = if count % 2 == 0 {
        (values[count / 2 - 1] + values[count / 2]) / 2.0
    } else {
        values[count / 2]
    };
    Some(Distribution {
        count,
        median,
        min,
        max,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Summary {
    pub elapsed_ms: Option<Distribution>,
    pub first_output_ms: Option<Distribution>,
    pub first_token_ms: Option<Distribution>,
    pub request_tokens_per_second: Option<Distribution>,
    pub prefill_tokens_per_second: Option<Distribution>,
    pub decode_tokens_per_second: Option<Distribution>,
}

impl Summary {
    pub(crate) fn from_readings(samples: &[Reading]) -> Self {
        Self {
            elapsed_ms: summarize(samples, |x| Some(x.elapsed_ms)),
            first_output_ms: summarize(samples, |x| x.first_output_ms),
            first_token_ms: summarize(samples, |x| x.first_token_ms),
            request_tokens_per_second: summarize(samples, |x| Some(x.request_tokens_per_second)),
            prefill_tokens_per_second: summarize(samples, |x| x.prefill_tokens_per_second),
            decode_tokens_per_second: summarize(samples, |x| x.decode_tokens_per_second),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub enum CaseKind {
    Baseline,
    Candidate,
    BaselineRepeat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub enum CaseStatus {
    Completed,
    Failed,
    Cancelled,
    Skipped,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CaseReport {
    pub kind: CaseKind,
    pub profile: Profile,
    pub status: CaseStatus,
    pub reason: Option<Unavailable>,
    pub samples: Vec<Reading>,
    /// Effective context reported by every admitted request in this case.
    /// None means no warmup or measured request returned verified evidence.
    pub effective_context_tokens: Option<u32>,
    pub summary: Summary,
    /// Process RSS high-water mark through the last request; not an allocation
    /// counter, total system use, physical VRAM or breakdown per response.
    pub worker_peak_rss_bytes: Option<u64>,
    pub comparable: bool,
}

impl CaseReport {
    pub(crate) fn matching(&self, workload: Workload) -> bool {
        self.status == CaseStatus::Completed
            && self
                .effective_context_tokens
                .is_some_and(|tokens| workload.fits_context(tokens))
            && self.samples.len() == usize::from(workload.repeats)
            && self.samples.iter().all(|sample| {
                sample.prompt_tokens == workload.prompt_tokens
                    && sample.generated_tokens == workload.generate_tokens
            })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RunReport {
    pub id: String,
    pub target: Target,
    pub workload: Workload,
    pub cancelled: bool,
    /// This exact target lost its previously applied override and all rollback
    /// authority. False means no applied profile was removed by this run.
    pub invalidated_profile: bool,
    pub cases: Vec<CaseReport>,
}
