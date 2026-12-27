use serde::{Deserialize, Serialize};

pub const RUN_SECONDS: u64 = 420;
pub const START_SECONDS: u64 = 90;
pub const REQUEST_SECONDS: u64 = 45;
pub const MAX_PROMPT: u32 = 8192;
pub const MAX_GENERATION: u32 = 512;
pub const MAX_TARGETS: usize = 32;
const MIN_PROMPT: u32 = 16;
const MIN_GENERATION: u32 = 1;
const RESERVED_CONTEXT_TOKENS: u32 = 1;
const MIN_CONTEXT_TOKENS: u32 = MIN_PROMPT + MIN_GENERATION + RESERVED_CONTEXT_TOKENS;

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) fn explicit_benchmark_context(context: Option<u32>) -> Result<u32, Unavailable> {
    context
        .filter(|size| *size >= MIN_CONTEXT_TOKENS)
        .ok_or(Unavailable::ExplicitContextRequired)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Backend {
    LlamaCpp,
    Vllm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Parameter {
    CpuThreads,
    GpuLayers,
    BatchTokens,
    MicroBatchTokens,
    SchedulerTokens,
    SchedulerSequences,
}

impl Parameter {
    fn permitted(self, backend: Backend, value: u32) -> bool {
        match (backend, self) {
            (Backend::LlamaCpp, Self::CpuThreads) => value > 0,
            (Backend::LlamaCpp, Self::GpuLayers) => value <= 512,
            (Backend::LlamaCpp, Self::BatchTokens | Self::MicroBatchTokens)
            | (Backend::Vllm, Self::SchedulerTokens) => {
                (1..=MAX_PROMPT + MAX_GENERATION).contains(&value)
            }
            (Backend::Vllm, Self::SchedulerSequences) => (1..=64).contains(&value),
            _ => false,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::CpuThreads => "CPU threads",
            Self::GpuLayers => "GPU layers",
            Self::BatchTokens => "Batch tokens",
            Self::MicroBatchTokens => "Micro-batch tokens",
            Self::SchedulerTokens => "Scheduler batch tokens",
            Self::SchedulerSequences => "Scheduler sequences",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Pattern {
    Prose,
    Code,
    Table,
}

impl Pattern {
    /// Version 1. All inputs originate in Rust, never in a user conversation.
    pub fn text(self) -> &'static str {
        match self {
            Self::Prose => "The field notebook describes a morning in the park. A robin landed near the path. The gardener recorded the temperature and sketched six leaves.\n",
            Self::Code => "fn sum(values: &[u32]) -> u32 { values.iter().copied().sum() }\nfn main() { let inputs = [2, 3, 5, 7]; println!(\"{}\", sum(&inputs)); }\n",
            Self::Table => "item,category,weight,quantity\nnotebook,paper,0.20,3\npencil,wood,0.01,12\nbottle,glass,0.50,2\n",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Workload {
    pub pattern: Pattern,
    pub prompt_tokens: u32,
    pub generate_tokens: u32,
    pub repeats: u8,
}

impl Default for Workload {
    fn default() -> Self {
        Self {
            pattern: Pattern::Prose,
            prompt_tokens: 128,
            generate_tokens: 64,
            repeats: 3,
        }
    }
}

impl Workload {
    pub(crate) fn valid(self, target: &Target) -> bool {
        (MIN_PROMPT..=MAX_PROMPT).contains(&self.prompt_tokens)
            && (MIN_GENERATION..=MAX_GENERATION).contains(&self.generate_tokens)
            && (2..=5).contains(&self.repeats)
            && (target.backend != Backend::LlamaCpp
                || check_slot_context(
                    target.observed_slot_context_tokens,
                    target.model_training_context_tokens,
                )
                .is_ok())
            && self
                .prompt_tokens
                .checked_add(self.generate_tokens)
                .is_some_and(|sum| sum <= target.benchmark_total_tokens())
    }

    pub(super) fn fits_context(self, context: u32) -> bool {
        self.prompt_tokens
            .checked_add(self.generate_tokens)
            .is_some_and(|sum| sum < context)
    }
}

/// One reviewed request and the effective context from its own authenticated
/// worker connection. A flag or an earlier request is not admission evidence.
pub struct RequestCapacity {
    workload: Workload,
    configured: u32,
    expected: Option<u32>,
    model_training_context_tokens: Option<u32>,
    proof: Option<Result<u32, Unavailable>>,
}

impl RequestCapacity {
    pub(super) fn new(workload: Workload, configured: u32, expected: Option<u32>) -> Self {
        Self {
            workload,
            configured,
            expected,
            model_training_context_tokens: None,
            proof: None,
        }
    }

    pub(super) fn with_model_training_context(
        mut self,
        model_training_context_tokens: Option<u32>,
    ) -> Self {
        self.model_training_context_tokens = model_training_context_tokens;
        self
    }

    pub fn workload(&self) -> Workload {
        self.workload
    }

    pub fn attest_effective(&mut self, reported: u32) -> Result<(), Unavailable> {
        let result = if self.proof.is_some() || reported <= 1 {
            Err(Unavailable::EffectiveContextUnverified)
        } else if let Err(reason) =
            check_slot_context(Some(reported), self.model_training_context_tokens)
        {
            Err(reason)
        } else if !self.workload.fits_context(self.configured) {
            Err(Unavailable::InvalidEvidence)
        } else if !self.workload.fits_context(reported) {
            Err(Unavailable::EffectiveContextTooSmall)
        } else if self.expected.is_some_and(|baseline| baseline != reported) {
            Err(Unavailable::EffectiveContextChanged)
        } else {
            Ok(reported)
        };
        self.proof = Some(result);
        result.map(drop)
    }

    /// Only a result witnessed by this request's capacity guard may revoke
    /// previously measured authority. A startup/cleanup error, cancellation,
    /// or missing evidence is not proof that a known capacity changed.
    pub(super) fn disputes_applied_context(&self, applied_context: u32) -> bool {
        match self.proof {
            Some(Err(
                Unavailable::EffectiveContextChanged | Unavailable::SlotContextInconsistent,
            )) => true,
            Some(Err(Unavailable::EffectiveContextTooSmall)) => {
                self.workload.fits_context(applied_context)
            }
            _ => false,
        }
    }

    pub(super) fn verified_effective(&self) -> Result<u32, Unavailable> {
        self.proof
            .unwrap_or(Err(Unavailable::EffectiveContextUnverified))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Fingerprint {
    /// Canonical model receipt identity, not a hash of the GGUF bytes.
    pub model_receipt_sha256: String,
    pub runtime_sha256: String,
    pub hardware_sha256: String,
    pub environment_sha256: String,
}

impl Fingerprint {
    fn verified(&self) -> bool {
        [
            &self.model_receipt_sha256,
            &self.runtime_sha256,
            &self.hardware_sha256,
            &self.environment_sha256,
        ]
        .into_iter()
        .all(|digest| {
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Setting {
    pub parameter: Parameter,
    pub value: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Profile {
    pub settings: Vec<Setting>,
}

impl Profile {
    pub fn value(&self, parameter: Parameter) -> Option<u32> {
        self.settings
            .iter()
            .find(|setting| setting.parameter == parameter)
            .map(|setting| setting.value)
    }

    pub(crate) fn coherent(&self) -> bool {
        match (
            self.value(Parameter::BatchTokens),
            self.value(Parameter::MicroBatchTokens),
        ) {
            (Some(batch), Some(micro)) => micro <= batch,
            _ => true,
        }
    }

    pub(crate) fn switched(&self, parameter: Parameter, value: u32) -> Self {
        let mut next = self.clone();
        if let Some(setting) = next.settings.iter_mut().find(|s| s.parameter == parameter) {
            setting.value = value;
        }
        next
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SupportedParameter {
    pub parameter: Parameter,
    pub values: Vec<u32>,
}

pub(crate) fn check_slot_context(
    observed: Option<u32>,
    trained: Option<u32>,
) -> Result<(), Unavailable> {
    if observed
        .zip(trained)
        .is_some_and(|(slot, trained)| slot > trained)
    {
        // The pinned owner reports n_ctx_slot(), which is capped by the
        // model's actual training context. An inconsistent pair is no proof.
        Err(Unavailable::SlotContextInconsistent)
    } else {
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Target {
    pub id: String,
    pub model: String,
    pub backend: Backend,
    pub runtime: String,
    pub device: String,
    pub fingerprint: Fingerprint,
    /// Reviewed launch setting, not the live context of any one slot.
    pub max_context_tokens: u32,
    /// App-owned per-slot observation from the exact prior Ready → clean Stop.
    pub observed_slot_context_tokens: Option<u32>,
    /// Verified training sequence length from the exact local GGUF model.
    pub model_training_context_tokens: Option<u32>,
    pub model_file_bytes: u64,
    pub baseline: Profile,
    pub parameters: Vec<SupportedParameter>,
}

impl Target {
    pub(crate) fn benchmark_total_tokens(&self) -> u32 {
        let requested = self
            .max_context_tokens
            .saturating_sub(RESERVED_CONTEXT_TOKENS);
        let observed = self
            .observed_slot_context_tokens
            .map(|n| n.saturating_sub(RESERVED_CONTEXT_TOKENS))
            .unwrap_or(requested);
        let model_limit = self
            .model_training_context_tokens
            .map_or(u32::MAX, |trained| {
                match self.backend {
                    // The pinned owner caps each effective slot at the GGUF
                    // declaration. Even when the prior Ready slot is unknown, no
                    // runtime slot can admit a workload that consumes this cap.
                    Backend::LlamaCpp => trained.saturating_sub(RESERVED_CONTEXT_TOKENS),
                    // For other backends the declaration remains an inclusive
                    // sequence limit; do not assume the owner's slot behavior.
                    Backend::Vllm => trained,
                }
            });
        requested.min(observed).min(model_limit)
    }

    pub(crate) fn verified(&self) -> bool {
        fn label(s: &str) -> bool {
            !s.is_empty() && s.len() <= 160 && s.trim() == s && !s.chars().any(char::is_control)
        }
        if !valid_id(&self.id)
            || !self.fingerprint.verified()
            || self.model_file_bytes == 0
            || ![&self.model, &self.runtime, &self.device]
                .into_iter()
                .all(|s| label(s))
            || self.max_context_tokens < MIN_CONTEXT_TOKENS
            || self.parameters.len() > 6
            || self.baseline.settings.len() > 6
            || !self.baseline.coherent()
        {
            return false;
        }
        self.baseline.settings.iter().enumerate().all(|(i, s)| {
            s.parameter.permitted(self.backend, s.value)
                && !self.baseline.settings[..i]
                    .iter()
                    .any(|seen| seen.parameter == s.parameter)
        }) && self.parameters.iter().enumerate().all(|(i, supported)| {
            let p = supported.parameter;
            !self.parameters[..i].iter().any(|seen| seen.parameter == p)
                && (2..=8).contains(&supported.values.len())
                && self
                    .baseline
                    .value(p)
                    .is_some_and(|value| supported.values.contains(&value))
                && supported.values.iter().enumerate().all(|(i, &value)| {
                    p.permitted(self.backend, value) && !supported.values[..i].contains(&value)
                })
        })
    }
}

pub(crate) fn valid_id(id: &str) -> bool {
    (1..=80).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub enum Unavailable {
    NoVerifiedTarget,
    ReadyBaselineRequired,
    ExplicitContextRequired,
    EffectiveContextUnverified,
    EffectiveContextTooSmall,
    EffectiveContextChanged,
    ModelTrainingContextUnverified,
    SlotContextInconsistent,
    ActiveService,
    MemoryReviewChanged,
    UnsupportedBackend,
    IdentityChanged,
    WorkerUnavailable,
    Deadline,
    InvalidEvidence,
    Cancelled,
}

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoVerifiedTarget => "No verified backend and model are eligible for an isolated benchmark.",
            Self::ReadyBaselineRequired => "Start a managed Rusty Llama service with an installed model, wait for it to be ready, then stop it cleanly to establish a baseline.",
            Self::ExplicitContextRequired => return write!(
                f,
                "Start and stop the managed service with an explicit reviewed context size of at least {MIN_CONTEXT_TOKENS} tokens before benchmarking.",
            ),
            Self::EffectiveContextUnverified => "The owned worker did not verify its effective context capacity.",
            Self::EffectiveContextTooSmall => "The reviewed workload does not fit the worker's effective context while leaving one slot unused.",
            Self::EffectiveContextChanged => "The worker's effective context does not match the benchmark's witnessed slot. Its cases cannot be compared.",
            Self::ModelTrainingContextUnverified => "The local model files have an invalid or conflicting training context declaration. Verify or replace the model before tuning.",
            Self::SlotContextInconsistent => "The owned runtime reported a slot larger than the verified model's training context. Re-check the runtime and model before tuning.",
            Self::ActiveService => "An app-owned service is active. Stop it yourself before starting an isolated benchmark.",
            Self::MemoryReviewChanged => "Memory conditions changed since this benchmark was reviewed. Review current readings before another run.",
            Self::UnsupportedBackend => "This runtime could not prove the supported benchmark protocol and parameters.",
            Self::IdentityChanged => "The model, runtime, device or execution identity changed. Make a new plan.",
            Self::WorkerUnavailable => "The isolated worker could not start or complete its owned operation.",
            Self::Deadline => "The isolated operation reached its safety time limit.",
            Self::InvalidEvidence => "The worker did not return complete, consistent measurement evidence.",
            Self::Cancelled => "The benchmark was canceled.",
        })
    }
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Inventory {
    pub targets: Vec<Target>,
    /// Only when speed tuning cannot qualify its context evidence. The fixed
    /// evaluation has its own review and live context check, never a speed profile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evaluation_only_target: Option<Target>,
    // The backend decides whether it can reserve a fresh process without disturbing other work.
    pub unavailable: Option<Unavailable>,
}

impl Inventory {
    pub fn unavailable(reason: Unavailable) -> Self {
        Self {
            targets: Vec::new(),
            evaluation_only_target: None,
            unavailable: Some(reason),
        }
    }
    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn for_stopped_target(target: Target, tuning: Result<(), Unavailable>) -> Self {
        match tuning {
            Ok(()) => Self {
                targets: vec![target],
                ..Self::default()
            },
            Err(
                reason @ (Unavailable::ModelTrainingContextUnverified
                | Unavailable::SlotContextInconsistent),
            ) => Self {
                evaluation_only_target: Some(target),
                ..Self::unavailable(reason)
            },
            Err(reason) => Self::unavailable(reason),
        }
    }
    pub(crate) fn validated(self) -> Self {
        if self.evaluation_only_target.as_ref().is_some_and(|t|
            !self.targets.is_empty() || !t.verified() || t.backend != Backend::LlamaCpp ||
            match self.unavailable {
                Some(Unavailable::ModelTrainingContextUnverified) => t.model_training_context_tokens.is_some(),
                Some(Unavailable::SlotContextInconsistent) => !matches!((t.observed_slot_context_tokens,t.model_training_context_tokens),(Some(slot),Some(train)) if slot>train),
                _ => true,
            }
        ) || self.targets.len() > MAX_TARGETS
            || self
                .targets
                .iter()
                .enumerate()
                .any(|(i, t)| !t.verified() || self.targets[..i].iter().any(|seen| seen.id == t.id))
        {
            Self::unavailable(Unavailable::InvalidEvidence)
        } else if self.targets.is_empty() && self.unavailable.is_none() {
            Self::unavailable(Unavailable::NoVerifiedTarget)
        } else {
            self
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum Search {
    Baseline,
    Sweep {
        parameter: Parameter,
        alternatives: Vec<u32>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RunRequest {
    pub target_id: String,
    pub workload: Workload,
    pub search: Search,
}

impl RunRequest {
    pub(crate) fn profiles(&self, target: &Target) -> Result<Vec<Profile>, String> {
        if !self.workload.valid(target) {
            return Err(
                "Workload is outside the visible token, repeat or model-context limits.".into(),
            );
        }
        let Search::Sweep {
            parameter,
            alternatives,
        } = &self.search
        else {
            return Ok(vec![target.baseline.clone()]);
        };
        let declared = target
            .parameters
            .iter()
            .find(|s| s.parameter == *parameter)
            .ok_or("This runtime did not attest support for that setting.")?;
        if !(1..=3).contains(&alternatives.len())
            || alternatives.iter().enumerate().any(|(i, value)| {
                !declared.values.contains(value)
                    || alternatives[..i].contains(value)
                    || target.baseline.value(*parameter) == Some(*value)
                    || !target.baseline.switched(*parameter, *value).coherent()
            })
        {
            return Err("Choose one to three distinct alternatives from the reported values, excluding the baseline.".into());
        }
        Ok(std::iter::once(target.baseline.clone())
            .chain(
                alternatives
                    .iter()
                    .map(|&value| target.baseline.switched(*parameter, value)),
            )
            .collect())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
pub enum ProfileRequest {
    UseCandidate { run_id: String, case_index: usize },
    Revert { target_id: String },
}

#[cfg(test)]
mod workload_tests {
    use super::*;

    fn target(context: u32) -> Target {
        Target {
            id: "owned-fixture".into(),
            model: "Inert verified fixture".into(),
            backend: Backend::LlamaCpp,
            runtime: "Pinned fixture runtime".into(),
            device: "Inert CPU fixture".into(),
            fingerprint: Fingerprint {
                model_receipt_sha256: "1".repeat(64),
                runtime_sha256: "2".repeat(64),
                hardware_sha256: "3".repeat(64),
                environment_sha256: "4".repeat(64),
            },
            max_context_tokens: context,
            observed_slot_context_tokens: None,
            model_training_context_tokens: None,
            model_file_bytes: 4_096,
            baseline: Profile::default(),
            parameters: Vec::new(),
        }
    }

    #[test]
    fn only_speed_specific_evidence_can_offer_an_independent_evaluation_target() {
        use Unavailable::{
            ActiveService, InvalidEvidence, ModelTrainingContextUnverified, SlotContextInconsistent,
        };
        let mut t = target(4096);
        t.observed_slot_context_tokens = Some(2048);
        for (reason, trained) in [
            (ModelTrainingContextUnverified, None),
            (SlotContextInconsistent, Some(1024)),
        ] {
            t.model_training_context_tokens = trained;
            let result = Inventory::for_stopped_target(t.clone(), Err(reason)).validated();
            assert_eq!(result.unavailable, Some(reason));
            assert_eq!(result.evaluation_only_target.as_ref(), Some(&t));
            assert!(result.targets.is_empty());
            let wire = serde_json::to_value(&result).unwrap();
            assert_eq!(wire["evaluationOnlyTarget"]["id"], t.id);
            let invalid = Inventory {
                targets: vec![t.clone()],
                ..result
            }
            .validated();
            assert_eq!(invalid.unavailable, Some(InvalidEvidence));
            assert!(invalid.evaluation_only_target.is_none());
        }
        t.model_training_context_tokens = Some(8192);
        for reason in [
            ActiveService,
            InvalidEvidence,
            ModelTrainingContextUnverified,
            SlotContextInconsistent,
        ] {
            let invalid = Inventory::for_stopped_target(t.clone(), Err(reason)).validated();
            assert!(invalid.evaluation_only_target.is_none());
            assert!(invalid.targets.is_empty());
        }
        let normal = Inventory::for_stopped_target(t.clone(), Ok(())).validated();
        assert_eq!(normal.targets, [t]);
        assert!(!serde_json::to_value(normal)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("evaluationOnlyTarget"));
    }

    #[test]
    fn rejects_workload_that_consumes_the_owner_runtimes_final_slot() {
        let standard = Workload::default();
        let minimum = Workload {
            prompt_tokens: 16,
            generate_tokens: 1,
            repeats: 2,
            ..standard
        };
        for (workload, sum) in [(standard, 192), (minimum, 17)] {
            let request = RunRequest {
                target_id: "owned-fixture".into(),
                workload,
                search: Search::Baseline,
            };
            assert_eq!(target(sum).verified(), sum >= MIN_CONTEXT_TOKENS);
            assert!(target(sum + 1).verified());
            assert!(!workload.valid(&target(sum - 1)));
            assert!(!workload.valid(&target(sum)));
            assert!(request.profiles(&target(sum)).is_err());
            assert!(workload.valid(&target(sum + 1)));
            assert_eq!(
                request.profiles(&target(sum + 1)),
                Ok(vec![Profile::default()])
            );
            assert_eq!(
                request.workload, workload,
                "never shorten an approved request"
            );
        }
    }

    #[test]
    fn pinned_llama_reserves_the_final_slot_even_without_a_previous_observation() {
        let as_configured = target(8192);
        let mut review = as_configured.clone();
        let exact_training = Workload {
            prompt_tokens: 1984,
            generate_tokens: 64,
            ..Workload::default()
        };
        let within_training = Workload {
            prompt_tokens: 1983,
            ..exact_training
        };
        assert_eq!(as_configured.benchmark_total_tokens(), 8191);
        review.model_training_context_tokens = Some(2048);
        for observed in [None, Some(2048)] {
            review.observed_slot_context_tokens = observed;
            assert_eq!(review.benchmark_total_tokens(), 2047);
            assert!(within_training.valid(&review));
            assert!(!exact_training.valid(&review));
        }
        review.observed_slot_context_tokens = Some(2049);
        assert!(!within_training.valid(&review));

        // The file fact is inclusive for other backends. Their independently
        // known slot can be greater, but must still reserve its own last token.
        review.backend = Backend::Vllm;
        assert_eq!(review.benchmark_total_tokens(), 2048);
        assert!(exact_training.valid(&review));
        review.observed_slot_context_tokens = Some(2048);
        assert!(!exact_training.valid(&review));

        review.backend = Backend::LlamaCpp;
        review.observed_slot_context_tokens = None;
        review.model_training_context_tokens = Some(17);
        let minimum = Workload {
            prompt_tokens: 16,
            generate_tokens: 1,
            ..Workload::default()
        };
        assert_eq!(review.benchmark_total_tokens(), 16);
        assert!(!minimum.valid(&review));
        assert_eq!(review.max_context_tokens, as_configured.max_context_tokens);
        assert_eq!(exact_training.generate_tokens, 64);
    }

    #[test]
    fn smallest_eligible_context_is_typed_and_can_run_one_complete_workload() {
        for context in [None, Some(0), Some(16), Some(17)] {
            assert_eq!(
                explicit_benchmark_context(context),
                Err(Unavailable::ExplicitContextRequired)
            );
        }
        assert_eq!(explicit_benchmark_context(Some(18)), Ok(18));
        assert_eq!(explicit_benchmark_context(Some(4_096)), Ok(4_096));
        assert!(Unavailable::ExplicitContextRequired
            .to_string()
            .contains("18 tokens"));
    }

    #[test]
    fn still_enforces_existing_caps_and_usual_supported_workloads() {
        let usual = Workload::default();
        assert!(usual.valid(&target(4_096)));
        let maximum = Workload {
            prompt_tokens: MAX_PROMPT,
            generate_tokens: MAX_GENERATION,
            repeats: 5,
            ..usual
        };
        assert!(maximum.valid(&target(MAX_PROMPT + MAX_GENERATION + 1)));
        for invalid in [
            Workload {
                prompt_tokens: u32::MAX,
                ..usual
            },
            Workload {
                generate_tokens: u32::MAX,
                ..usual
            },
            Workload {
                prompt_tokens: 15,
                ..usual
            },
            Workload {
                generate_tokens: 0,
                ..usual
            },
            Workload {
                repeats: 1,
                ..usual
            },
            Workload {
                repeats: 6,
                ..usual
            },
        ] {
            assert!(!invalid.valid(&target(u32::MAX)));
        }
    }
}
