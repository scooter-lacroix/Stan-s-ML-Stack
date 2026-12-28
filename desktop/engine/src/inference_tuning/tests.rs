use super::*;
use crate::inference_service::CgroupState;
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
use tokio::sync::Notify;

const FIXTURE_FILE_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Clone, Copy, Default)]
enum MemoryState {
    #[default]
    Healthy,
    Pressure,
    Unknown,
}

impl MemoryState {
    fn review(self, file_bytes: u64) -> MemoryReview {
        let (host_available_bytes, cgroup_headroom_bytes, cgroup_state, requires_acknowledgement) =
            match self {
                Self::Healthy => (
                    Some(fixture_room()),
                    None,
                    CgroupState::NoVisibleLimit,
                    false,
                ),
                Self::Pressure => (
                    Some(fixture_room() / 8),
                    Some(fixture_room() / 16),
                    CgroupState::Limited,
                    true,
                ),
                Self::Unknown => (None, None, CgroupState::Unavailable, true),
            };
        MemoryReview {
            model_file_bytes: file_bytes,
            host_available_bytes,
            cgroup_headroom_bytes,
            cgroup_state,
            requires_acknowledgement,
        }
    }
}

fn fixture_room() -> u64 {
    FIXTURE_FILE_BYTES * 2
}

fn target() -> Target {
    Target {
        id: "owned-case".into(),
        model: "Fixture model".into(),
        runtime: "Fixture runtime".into(),
        device: "Mock device (not hardware)".into(),
        backend: Backend::LlamaCpp,
        fingerprint: Fingerprint {
            model_receipt_sha256: "a".repeat(64),
            runtime_sha256: "b".repeat(64),
            hardware_sha256: "c".repeat(64),
            environment_sha256: "d".repeat(64),
        },
        max_context_tokens: 512,
        observed_slot_context_tokens: None,
        model_training_context_tokens: None,
        model_file_bytes: FIXTURE_FILE_BYTES,
        baseline: Profile {
            settings: vec![Setting {
                parameter: Parameter::CpuThreads,
                value: 4,
            }],
        },
        parameters: vec![SupportedParameter {
            parameter: Parameter::CpuThreads,
            values: vec![2, 4, 8],
        }],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Start(u32),
    Measure,
    Stop,
}

#[derive(Default)]
struct InventoryPause {
    entered: Notify,
    resume: Notify,
}

impl InventoryPause {
    async fn entered(&self) {
        tokio::time::timeout(Duration::from_secs(2), self.entered.notified())
            .await
            .expect("the earlier review reached inventory");
    }
}

struct Fixture {
    target: Mutex<Target>,
    pause_inventory_once: Mutex<Option<Arc<InventoryPause>>>,
    pause_prepare_once: Mutex<Option<Arc<InventoryPause>>>,
    events: Arc<Mutex<Vec<Event>>>,
    prepares: AtomicUsize,
    memory: Mutex<MemoryState>,
    memory_reads: AtomicUsize,
    per_case_memory: Mutex<VecDeque<MemoryState>>,
    effective_slots: Arc<Mutex<VecDeque<Option<u32>>>>,
    synthetic_elapsed_us: Arc<Mutex<VecDeque<u64>>>,
    pause_memory_once: Mutex<Option<Arc<InventoryPause>>>,
    block: Arc<AtomicBool>,
    fail_stop: Arc<AtomicBool>,
    short: Arc<AtomicBool>,
    touched: Arc<Notify>,
}

impl Default for Fixture {
    fn default() -> Self {
        Self {
            target: Mutex::new(target()),
            pause_inventory_once: Mutex::new(None),
            pause_prepare_once: Mutex::new(None),
            events: Arc::default(),
            prepares: AtomicUsize::new(0),
            memory: Mutex::default(),
            memory_reads: AtomicUsize::new(0),
            per_case_memory: Mutex::default(),
            effective_slots: Arc::default(),
            synthetic_elapsed_us: Arc::default(),
            pause_memory_once: Mutex::new(None),
            block: Arc::default(),
            fail_stop: Arc::default(),
            short: Arc::default(),
            touched: Arc::default(),
        }
    }
}

impl Fixture {
    fn pause_next_inventory(&self) -> Arc<InventoryPause> {
        let pause = Arc::new(InventoryPause::default());
        let previous = self
            .pause_inventory_once
            .lock()
            .unwrap()
            .replace(pause.clone());
        assert!(
            previous.is_none(),
            "the preceding pause must have been consumed"
        );
        pause
    }
}

struct Worker {
    events: Arc<Mutex<Vec<Event>>>,
    configured: u32,
    effective_slots: Arc<Mutex<VecDeque<Option<u32>>>>,
    synthetic_elapsed_us: Arc<Mutex<VecDeque<u64>>>,
    block: Arc<AtomicBool>,
    fail_stop: Arc<AtomicBool>,
    short: Arc<AtomicBool>,
    touched: Arc<Notify>,
}

impl TuningBackend for Fixture {
    fn inventory(&self) -> AdapterFuture<'_, Inventory> {
        Box::pin(async {
            let paused = self.pause_inventory_once.lock().unwrap().take();
            if let Some(pause) = paused {
                pause.entered.notify_one();
                pause.resume.notified().await;
            }
            Ok(Inventory {
                targets: vec![self.target.lock().unwrap().clone()],
                ..Inventory::default()
            })
        })
    }
    fn review_memory(&self, model_file_bytes: u64) -> AdapterFuture<'_, MemoryReview> {
        Box::pin(async move {
            self.memory_reads.fetch_add(1, Ordering::Relaxed);
            let review = self.memory.lock().unwrap().review(model_file_bytes);
            let paused = self.pause_memory_once.lock().unwrap().take();
            if let Some(pause) = paused {
                pause.entered.notify_one();
                pause.resume.notified().await;
            }
            Ok(review)
        })
    }

    fn prepare<'a>(
        &'a self,
        target: &'a Target,
        memory: MemoryApproval,
        _cancel: watch::Receiver<bool>,
        _deadline: Instant,
    ) -> AdapterFuture<'a, Box<dyn TuningSweep + 'a>> {
        Box::pin(async move {
            self.prepares.fetch_add(1, Ordering::Relaxed);
            let paused = self.pause_prepare_once.lock().unwrap().take();
            if let Some(pause) = paused {
                pause.entered.notify_one();
                pause.resume.notified().await;
            }
            Ok(Box::new(FixtureSweep {
                fixture: self,
                target,
                memory,
            }) as Box<dyn TuningSweep>)
        })
    }
}

struct FixtureSweep<'a> {
    fixture: &'a Fixture,
    target: &'a Target,
    memory: MemoryApproval,
}

impl TuningSweep for FixtureSweep<'_> {
    fn start<'a>(
        &'a self,
        profile: &'a Profile,
        _cancel: watch::Receiver<bool>,
        _deadline: Instant,
    ) -> AdapterFuture<'a, Box<dyn TuningWorker>> {
        Box::pin(async move {
            if self.target != &*self.fixture.target.lock().unwrap() {
                return Err(Unavailable::IdentityChanged);
            }
            let memory = self
                .fixture
                .per_case_memory
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| *self.fixture.memory.lock().unwrap());
            self.memory
                .accept_current(memory.review(self.target.model_file_bytes))
                .map_err(|_| Unavailable::MemoryReviewChanged)?;
            self.fixture
                .events
                .lock()
                .unwrap()
                .push(Event::Start(profile.value(Parameter::CpuThreads).unwrap()));
            Ok(Box::new(Worker {
                events: self.fixture.events.clone(),
                configured: self.target.max_context_tokens,
                effective_slots: self.fixture.effective_slots.clone(),
                synthetic_elapsed_us: self.fixture.synthetic_elapsed_us.clone(),
                block: self.fixture.block.clone(),
                fail_stop: self.fixture.fail_stop.clone(),
                short: self.fixture.short.clone(),
                touched: self.fixture.touched.clone(),
            }) as Box<dyn TuningWorker>)
        })
    }
}

impl TuningWorker for Worker {
    fn measure<'a>(
        &'a mut self,
        capacity: &'a mut RequestCapacity,
        _cancel: watch::Receiver<bool>,
        _deadline: Instant,
    ) -> AdapterFuture<'a, Sample> {
        Box::pin(async move {
            let effective = self
                .effective_slots
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(Some(self.configured));
            if let Some(effective) = effective {
                capacity.attest_effective(effective)?;
            }
            let workload = capacity.workload();
            self.events.lock().unwrap().push(Event::Measure);
            self.touched.notify_one();
            if self.block.load(Ordering::Relaxed) {
                return std::future::pending().await;
            }
            Ok(Sample {
                prompt_tokens: workload.prompt_tokens,
                generated_tokens: workload.generate_tokens
                    - if self.short.load(Ordering::Relaxed) {
                        1
                    } else {
                        0
                    },
                elapsed_us: self
                    .synthetic_elapsed_us
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or(150_000),
                first_output_us: Some(35_000),
                first_token_us: None,
                prefill: Some(BackendPhase {
                    tokens: workload.prompt_tokens,
                    elapsed_us: 30_000,
                }),
                decode: None,
            })
        })
    }
    fn process_peak_rss(&mut self) -> AdapterFuture<'_, Option<u64>> {
        Box::pin(async { Ok(Some(17 * 1024 * 1024)) })
    }
    fn stop(self: Box<Self>) -> AdapterFuture<'static, ()> {
        Box::pin(async move {
            self.events.lock().unwrap().push(Event::Stop);
            if self.fail_stop.load(Ordering::Relaxed) {
                Err(Unavailable::WorkerUnavailable)
            } else {
                Ok(())
            }
        })
    }
}

fn request() -> RunRequest {
    RunRequest {
        target_id: target().id,
        workload: Workload::default(),
        search: Search::Sweep {
            parameter: Parameter::CpuThreads,
            alternatives: vec![2, 8],
        },
    }
}

#[tokio::test]
async fn no_actions_without_exact_review_and_only_one_worker_at_a_time() {
    let fixture = Arc::new(Fixture::default());
    let tuning = InferenceTuning::new(fixture.clone());
    let plan = tuning.preview(request()).await.unwrap();
    assert!(fixture.events.lock().unwrap().is_empty());
    assert!(tuning.run(&plan.id, false, false, &|_| {}).await.is_err());
    assert!(!tuning.cancel(&plan.id));
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert_eq!(fixture.prepares.load(Ordering::Relaxed), 1);
    let events = fixture.events.lock().unwrap().clone();
    assert_eq!(events.len(), 24);
    for (sequence, setting) in events.chunks(6).zip([4, 2, 8, 4]) {
        assert_eq!(
            sequence,
            [
                Event::Start(setting),
                Event::Measure,
                Event::Measure,
                Event::Measure,
                Event::Measure,
                Event::Stop
            ]
        );
    }
    assert!(report
        .cases
        .iter()
        .all(|report| report.comparable && report.samples.len() == 3));
    assert_eq!(
        report.cases[0].summary.first_output_ms.unwrap().median,
        35.0
    );
    assert!(report.cases[0].summary.prefill_tokens_per_second.is_some());
    assert!(report.cases[0].summary.decode_tokens_per_second.is_none());
    assert_eq!(
        report.cases[0].worker_peak_rss_bytes,
        Some(17 * 1024 * 1024)
    );
    assert!(tuning.run(&plan.id, true, false, &|_| {}).await.is_err());
}

#[tokio::test]
async fn identity_change_and_short_real_workloads_cannot_apply_and_revert_restores() {
    let fixture = Arc::new(Fixture::default());
    let tuning = InferenceTuning::new(fixture.clone());
    let plan = tuning.preview(request()).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    let choice = ProfileRequest::UseCandidate {
        run_id: report.id,
        case_index: 1,
    };
    let original = fixture.target.lock().unwrap().clone();
    let profile = tuning.profile_preview(choice.clone()).await.unwrap();
    assert!(tuning.profile_for(&original).is_none());
    assert!(tuning.profile_apply(&profile.id, false).await.is_err());
    let result = tuning.profile_apply(&profile.id, true).await.unwrap();
    assert_eq!(result.active.unwrap().value(Parameter::CpuThreads), Some(2));
    assert_eq!(
        tuning
            .profile_for(&original)
            .unwrap()
            .active
            .unwrap()
            .value(Parameter::CpuThreads),
        Some(2)
    );
    let revert = tuning
        .profile_preview(ProfileRequest::Revert {
            target_id: original.id.clone(),
        })
        .await
        .unwrap();
    let result = tuning.profile_apply(&revert.id, true).await.unwrap();
    assert!(result.active.is_none() && tuning.profile_for(&original).is_none());
    let stale = tuning.profile_preview(choice).await.unwrap();
    fixture
        .target
        .lock()
        .unwrap()
        .fingerprint
        .environment_sha256 = "e".repeat(64);
    assert!(tuning.profile_apply(&stale.id, true).await.is_err());

    fixture.short.store(true, Ordering::Relaxed);
    let plan = tuning.preview(request()).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert_eq!(report.cases[0].samples[0].generated_tokens, 63);
    assert!(!report.cases[1].comparable);
    assert!(tuning
        .profile_preview(ProfileRequest::UseCandidate {
            run_id: report.id,
            case_index: 1
        })
        .await
        .is_err());
}

#[tokio::test]
async fn single_profile_slot_preserves_only_the_exact_next_generation() {
    let fixture = Arc::new(Fixture::default());
    let tuning = InferenceTuning::new(fixture.clone());
    let original = target();
    let plan = tuning.preview(request()).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    let choice = ProfileRequest::UseCandidate {
        run_id: report.id.clone(),
        case_index: 1,
    };
    let preview = tuning.profile_preview(choice.clone()).await.unwrap();
    let first = tuning.profile_apply(&preview.id, true).await.unwrap();
    assert_eq!(first.active.unwrap().value(Parameter::CpuThreads), Some(2));
    assert!(tuning.profile_apply(&preview.id, true).await.is_err());
    assert!(tuning
        .profile_preview(choice)
        .await
        .unwrap_err()
        .contains("already active"));

    // A different measured value for the same generation can be reverted
    // to the preceding value exactly once.
    let different = tuning
        .profile_preview(ProfileRequest::UseCandidate {
            run_id: report.id,
            case_index: 2,
        })
        .await
        .unwrap();
    assert_eq!(
        different.before.unwrap().value(Parameter::CpuThreads),
        Some(2)
    );
    let second = tuning.profile_apply(&different.id, true).await.unwrap();
    assert_eq!(second.active.unwrap().value(Parameter::CpuThreads), Some(8));
    let revert = tuning
        .profile_preview(ProfileRequest::Revert {
            target_id: original.id.clone(),
        })
        .await
        .unwrap();
    let reverted = tuning.profile_apply(&revert.id, true).await.unwrap();
    assert_eq!(
        reverted.active.unwrap().value(Parameter::CpuThreads),
        Some(2)
    );
    assert!(!reverted.can_revert);

    // Even when the opaque id matches, an altered proof is not the target.
    let mut altered = original.clone();
    altered.fingerprint.environment_sha256 = "9".repeat(64);
    *fixture.target.lock().unwrap() = altered.clone();
    assert!(tuning.profile_for(&altered).is_none());
    assert!(tuning.workspace().await.profiles.is_empty());

    // A new stopped generation has no rollback link to the preceding one.
    let mut next = original.clone();
    next.id = "next-owned-generation".into();
    *fixture.target.lock().unwrap() = next.clone();
    let plan = tuning
        .preview(RunRequest {
            target_id: next.id.clone(),
            ..request()
        })
        .await
        .unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    let preview = tuning
        .profile_preview(ProfileRequest::UseCandidate {
            run_id: report.id,
            case_index: 2,
        })
        .await
        .unwrap();
    assert!(preview.before.is_none());
    let applied = tuning.profile_apply(&preview.id, true).await.unwrap();
    assert_eq!(
        applied.active.unwrap().value(Parameter::CpuThreads),
        Some(8)
    );
    assert!(tuning.profile_for(&original).is_none());
    assert_eq!(tuning.workspace().await.profiles[0].target_id, next.id);
    let revert = tuning
        .profile_preview(ProfileRequest::Revert {
            target_id: next.id.clone(),
        })
        .await
        .unwrap();
    assert!(revert.after.is_none());
    assert!(tuning
        .profile_apply(&revert.id, true)
        .await
        .unwrap()
        .active
        .is_none());
    assert!(tuning.workspace().await.profiles.is_empty());
}

#[tokio::test]
async fn exact_cancel_cleans_only_real_active_worker_and_stops_remaining_cases() {
    let fixture = Arc::new(Fixture::default());
    fixture.block.store(true, Ordering::Relaxed);
    let tuning = Arc::new(InferenceTuning::new(fixture.clone()));
    let plan = tuning.preview(request()).await.unwrap();
    let run_id = plan.id.clone();
    let child = tuning.clone();
    let task =
        tokio::spawn(async move { child.run(&plan.id, true, false, &|_| {}).await.unwrap() });
    fixture.touched.notified().await;
    assert!(!tuning.cancel("wrong-id"));
    assert!(tuning.preview(request()).await.is_err());
    assert!(tuning.cancel(&run_id));
    assert!(!tuning.cancel(&run_id));
    let report = task.await.unwrap();
    assert!(report.cancelled);
    assert_eq!(
        *fixture.events.lock().unwrap(),
        vec![Event::Start(4), Event::Measure, Event::Stop]
    );
    assert_eq!(report.cases[0].status, CaseStatus::Cancelled);
    assert!(report.cases[1..]
        .iter()
        .all(|entry| entry.status == CaseStatus::Skipped));
}

async fn measured_choice(tuning: &InferenceTuning) -> ProfileRequest {
    let planned = tuning.preview(request()).await.unwrap();
    let measured = tuning.run(&planned.id, true, false, &|_| {}).await.unwrap();
    ProfileRequest::UseCandidate {
        run_id: measured.id,
        case_index: 1,
    }
}

#[tokio::test]
async fn workspace_only_offers_the_current_completed_candidate_and_keeps_applied_profile_separate()
{
    let fixture = Arc::new(Fixture::default());
    let tuning = Arc::new(InferenceTuning::new(fixture.clone()));
    let choice = measured_choice(&tuning).await;
    let ProfileRequest::UseCandidate { run_id: first, .. } = &choice else {
        unreachable!("measured comparison fixture");
    };
    let reviewed = tuning.profile_preview(choice.clone()).await.unwrap();
    let applied = tuning.profile_apply(&reviewed.id, true).await.unwrap();
    let workspace = tuning.workspace().await;
    assert_eq!(
        workspace
            .latest_profile_run_id
            .as_ref()
            .and_then(Option::as_deref),
        Some(first.as_str())
    );
    assert_eq!(
        serde_json::to_value(&workspace).unwrap()["latestProfileRunId"],
        first.as_str()
    );

    let interrupted = tuning.preview(request()).await.unwrap();
    assert!(tuning
        .run(&interrupted.id, false, false, &|_| {})
        .await
        .is_err());
    assert_eq!(
        tuning
            .workspace()
            .await
            .latest_profile_run_id
            .as_ref()
            .and_then(Option::as_deref),
        Some(first.as_str())
    );

    let admitted = Arc::clone(&tuning);
    let run_id = interrupted.id.clone();
    let pause = fixture.pause_next_inventory();
    let running = tokio::spawn(async move { admitted.run(&run_id, true, false, &|_| {}).await });
    pause.entered().await;
    assert_eq!(tuning.workspace().await.latest_profile_run_id, Some(None));
    assert!(tuning.cancel(&interrupted.id));
    assert_eq!(
        running.await.unwrap().unwrap_err(),
        Unavailable::Cancelled.to_string()
    );
    let after_cancel = tuning.workspace().await;
    assert_eq!(after_cancel.latest_profile_run_id, Some(None));
    assert!(serde_json::to_value(&after_cancel).unwrap()["latestProfileRunId"].is_null());
    assert_eq!(after_cancel.profiles.len(), 1);
    assert_eq!(after_cancel.profiles[0].active, applied.active);
    assert!(after_cancel.profiles[0].can_revert);
    assert!(tuning.profile_preview(choice).await.is_err());

    let reviewed = tuning.preview(request()).await.unwrap();
    let report = tuning
        .run(&reviewed.id, true, false, &|_| {})
        .await
        .unwrap();
    assert_eq!(
        tuning.workspace().await.latest_profile_run_id,
        Some(Some(report.id))
    );

    let mut target = fixture.target.lock().unwrap().clone();
    target.fingerprint.environment_sha256 = "f".repeat(64);
    *fixture.target.lock().unwrap() = target;
    assert_eq!(tuning.workspace().await.latest_profile_run_id, Some(None));

    fixture.target.lock().unwrap().max_context_tokens = 0;
    let unavailable = tuning.workspace().await;
    assert!(unavailable.inventory.unavailable.is_some());
    assert!(unavailable.latest_profile_run_id.is_none());
    assert!(serde_json::to_value(&unavailable)
        .unwrap()
        .get("latestProfileRunId")
        .is_none());
}

#[tokio::test]
async fn newest_review_wins_when_benchmark_and_profile_lookups_finish_in_reverse() {
    for older_is_benchmark in [true, false] {
        let fixture = Arc::new(Fixture::default());
        let tuning = Arc::new(InferenceTuning::new(fixture.clone()));
        let choice = measured_choice(&tuning).await;
        let pause = fixture.pause_next_inventory();
        let old_tuning = tuning.clone();
        let old_choice = choice.clone();
        let older = tokio::spawn(async move {
            if older_is_benchmark {
                old_tuning.preview(request()).await.map(|plan| plan.id)
            } else {
                old_tuning
                    .profile_preview(old_choice)
                    .await
                    .map(|plan| plan.id)
            }
        });
        pause.entered().await;
        let newest = if older_is_benchmark {
            tuning.profile_preview(choice).await.unwrap().id
        } else {
            tuning.preview(request()).await.unwrap().id
        };
        pause.resume.notify_one();
        assert!(older.await.unwrap().unwrap_err().contains("newer"));
        if older_is_benchmark {
            let selected = tuning.profile_apply(&newest, true).await.unwrap();
            assert_eq!(
                selected.active.unwrap().value(Parameter::CpuThreads),
                Some(2)
            );
            assert!(tuning.profile_apply(&newest, true).await.is_err());
        } else {
            assert_eq!(
                tuning.run(&newest, true, false, &|_| {}).await.unwrap().id,
                newest
            );
            assert!(tuning.run(&newest, true, false, &|_| {}).await.is_err());
        }
    }
}

#[tokio::test]
async fn rejected_new_preview_revokes_published_old_revert_but_preserves_applied_profile() {
    let fixture = Arc::new(Fixture::default());
    let tuning = InferenceTuning::new(fixture);
    let choice = measured_choice(&tuning).await;
    let reviewed = tuning.profile_preview(choice).await.unwrap();
    tuning.profile_apply(&reviewed.id, true).await.unwrap();
    let active_target = target();
    let revert = tuning
        .profile_preview(ProfileRequest::Revert {
            target_id: active_target.id.clone(),
        })
        .await
        .unwrap();
    let rejected = RunRequest {
        target_id: "!invalid target!".into(),
        ..request()
    };
    assert!(tuning.preview(rejected).await.is_err());
    assert!(tuning.profile_apply(&revert.id, true).await.is_err());
    let current = tuning.profile_for(&active_target).unwrap();
    assert_eq!(
        current.active.unwrap().value(Parameter::CpuThreads),
        Some(2)
    );
    assert!(current.can_revert);
}

#[tokio::test]
async fn pending_benchmark_cannot_publish_after_rejected_profile_dispatch() {
    let fixture = Arc::new(Fixture::default());
    let tuning = Arc::new(InferenceTuning::new(fixture.clone()));
    let prior = tuning.preview(request()).await.unwrap();
    let pause = fixture.pause_next_inventory();
    let owner = tuning.clone();
    let older = tokio::spawn(async move { owner.preview(request()).await });
    pause.entered().await;
    assert!(tuning
        .profile_preview(ProfileRequest::UseCandidate {
            run_id: "missing-run".into(),
            case_index: 1
        })
        .await
        .unwrap_err()
        .contains("latest measured run"));
    pause.resume.notify_one();
    assert!(older.await.unwrap().unwrap_err().contains("newer"));
    assert!(tuning.run(&prior.id, true, false, &|_| {}).await.is_err());
    assert!(fixture.events.lock().unwrap().is_empty());
}

#[tokio::test]
async fn dropping_newest_lookup_does_not_restore_any_superseded_review() {
    let fixture = Arc::new(Fixture::default());
    let tuning = Arc::new(InferenceTuning::new(fixture.clone()));
    let prior = tuning.preview(request()).await.unwrap();
    let first_pause = fixture.pause_next_inventory();
    let engine = tuning.clone();
    let older = tokio::spawn(async move { engine.preview(request()).await });
    first_pause.entered().await;
    let second_pause = fixture.pause_next_inventory();
    let engine = tuning.clone();
    let newest = tokio::spawn(async move { engine.preview(request()).await });
    second_pause.entered().await;
    newest.abort();
    assert!(newest.await.unwrap_err().is_cancelled());
    first_pause.resume.notify_one();
    assert!(older.await.unwrap().unwrap_err().contains("newer"));
    assert!(tuning.run(&prior.id, true, false, &|_| {}).await.is_err());
    assert!(fixture.events.lock().unwrap().is_empty());
}

#[tokio::test]
async fn cancelled_preparation_keeps_benchmark_admission_until_owned_cleanup() {
    let fixture = Arc::new(Fixture::default());
    let held = Arc::new(InventoryPause::default());
    fixture
        .pause_prepare_once
        .lock()
        .unwrap()
        .replace(held.clone());
    let tuning = Arc::new(InferenceTuning::new(fixture.clone()));
    let plan = tuning.preview(request()).await.unwrap();
    let run_id = plan.id.clone();
    let engine = tuning.clone();
    let stopping = Arc::new(Notify::new());
    let progress = stopping.clone();
    let run = tokio::spawn(async move {
        engine
            .run(&run_id, true, false, &|event| {
                if matches!(event.stage, Stage::Stopping) {
                    progress.notify_one();
                }
            })
            .await
    });
    held.entered().await;
    assert!(tuning.cancel(&plan.id));
    tokio::time::timeout(Duration::from_secs(2), stopping.notified())
        .await
        .unwrap();
    assert!(!run.is_finished());
    assert!(tuning
        .preview(request())
        .await
        .unwrap_err()
        .contains("active benchmark"));
    assert!(fixture.events.lock().unwrap().is_empty());

    held.resume.notify_one();
    let report = run.await.unwrap().unwrap();
    assert!(report.cancelled);
    assert!(matches!(report.cases[0].status, CaseStatus::Cancelled));
    assert!(report
        .cases
        .iter()
        .skip(1)
        .all(|case| case.status == CaseStatus::Skipped));
    assert!(fixture.events.lock().unwrap().is_empty());
    assert!(tuning.preview(request()).await.is_ok());
}

#[tokio::test]
async fn unknown_stop_does_not_admit_second_child() {
    let fixture = Arc::new(Fixture::default());
    fixture.fail_stop.store(true, Ordering::Relaxed);
    let tuning = InferenceTuning::new(fixture.clone());
    let plan = tuning.preview(request()).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert_eq!(report.cases[0].reason, Some(Unavailable::WorkerUnavailable));
    assert!(report.cases[1..]
        .iter()
        .all(|entry| entry.status == CaseStatus::Skipped));
    assert_eq!(fixture.events.lock().unwrap().len(), 6);
}

#[test]
fn rejects_unknown_parameters_duplicate_values_and_unattested_phase_timing() {
    let target = target();
    for alternatives in [vec![], vec![2, 2], vec![4], vec![1000], vec![2, 8, 16, 32]] {
        let mut request = request();
        request.search = Search::Sweep {
            parameter: Parameter::CpuThreads,
            alternatives,
        };
        assert!(request.profiles(&target).is_err());
    }
    let denied = serde_json::from_str::<RunRequest>(
        r#"{"targetId":"fixture","workload":{"pattern":"prose","promptTokens":128,"generateTokens":64,"repeats":3},"search":{"kind":"baseline"},"address":"127.0.0.1"}"#,
    );
    assert!(denied.is_err());
    let sample = Sample {
        prompt_tokens: 128,
        generated_tokens: 64,
        elapsed_us: 1000,
        first_output_us: Some(1250),
        first_token_us: Some(1250),
        prefill: Some(BackendPhase {
            tokens: 200,
            elapsed_us: 50,
        }),
        decode: Some(BackendPhase {
            tokens: 64,
            elapsed_us: 0,
        }),
    };
    let proof = sample.checked(Workload::default()).unwrap();
    assert!(
        proof.first_output_ms.is_none()
            && proof.prefill_tokens_per_second.is_none()
            && proof.decode_tokens_per_second.is_none()
    );
}

#[tokio::test]
async fn pressure_and_unknown_are_eligible_but_no_preparation_is_allowed_without_opt_in() {
    for condition in [MemoryState::Pressure, MemoryState::Unknown] {
        let fixture = Arc::new(Fixture::default());
        *fixture.memory.lock().unwrap() = condition;
        // Represent a ready/stopped setup with an explicit offload setting.
        // The fixture proves policy only, not actual mapped or device memory.
        fixture
            .target
            .lock()
            .unwrap()
            .baseline
            .settings
            .push(Setting {
                parameter: Parameter::GpuLayers,
                value: 4,
            });
        let tuning = InferenceTuning::new(fixture.clone());
        assert_eq!(tuning.workspace().await.inventory.targets.len(), 1);
        assert_eq!(fixture.memory_reads.load(Ordering::Relaxed), 0);

        let plan = tuning.preview(request()).await.unwrap();
        assert_eq!(plan.memory, condition.review(FIXTURE_FILE_BYTES));
        assert!(plan.memory.requires_acknowledgement);
        assert!(tuning
            .check_run_consent(&plan.id, false)
            .unwrap_err()
            .contains("Acknowledge"));
        assert!(tuning
            .run(&plan.id, true, false, &|_| {})
            .await
            .unwrap_err()
            .contains("Acknowledge"));
        assert_eq!(fixture.memory_reads.load(Ordering::Relaxed), 1);
        assert_eq!(fixture.prepares.load(Ordering::Relaxed), 0);
        assert!(fixture.events.lock().unwrap().is_empty());

        // Same one-use plan remains actionable after explicit acknowledgement.
        tuning.check_run_consent(&plan.id, true).unwrap();
        let report = tuning.run(&plan.id, true, true, &|_| {}).await.unwrap();
        assert!(report.cases.iter().all(|case| case.comparable));
        assert_eq!(report.workload, request().workload);
        assert_eq!(fixture.prepares.load(Ordering::Relaxed), 1);
        assert!(tuning.check_run_consent(&plan.id, true).is_err());
        let readings = fixture.memory_reads.load(Ordering::Relaxed);
        let profile = tuning
            .profile_preview(ProfileRequest::UseCandidate {
                run_id: report.id,
                case_index: 1,
            })
            .await
            .unwrap();
        assert!(tuning
            .profile_apply(&profile.id, true)
            .await
            .unwrap()
            .active
            .is_some());
        assert_eq!(fixture.memory_reads.load(Ordering::Relaxed), readings);
    }
}

#[tokio::test]
async fn worsened_or_unknown_memory_requires_a_fresh_review_before_any_preparation() {
    for later in [MemoryState::Pressure, MemoryState::Unknown] {
        let fixture = Arc::new(Fixture::default());
        let tuning = InferenceTuning::new(fixture.clone());
        let initial = tuning.preview(request()).await.unwrap();
        assert!(!initial.memory.requires_acknowledgement);
        let id = initial.id;
        *fixture.memory.lock().unwrap() = later;
        // An unrequested true bit on a healthy plan is not standing consent
        // for a different observation, nor does it let any worker start.
        assert_eq!(
            tuning.run(&id, true, true, &|_| {}).await.unwrap_err(),
            Unavailable::MemoryReviewChanged.to_string(),
        );
        assert_eq!(fixture.prepares.load(Ordering::Relaxed), 0);
        assert!(fixture.events.lock().unwrap().is_empty());
        assert!(tuning.check_run_consent(&id, true).is_err());
        let refreshed = tuning.preview(request()).await.unwrap();
        assert_ne!(refreshed.id, id);
        assert!(refreshed.memory.requires_acknowledgement);
    }
}

#[tokio::test]
async fn memory_change_between_cases_keeps_results_but_does_not_shorten_or_continue_the_sweep() {
    let fixture = Arc::new(Fixture::default());
    fixture
        .per_case_memory
        .lock()
        .unwrap()
        .extend([MemoryState::Healthy, MemoryState::Pressure]);
    let tuning = InferenceTuning::new(fixture.clone());
    let plan = tuning.preview(request()).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert_eq!(report.workload, request().workload);
    assert_eq!(report.cases.len(), plan.cases.len());
    assert_eq!(report.cases[0].status, CaseStatus::Completed);
    assert_eq!(report.cases[0].samples.len(), 3);
    assert_eq!(
        report.cases[1].reason,
        Some(Unavailable::MemoryReviewChanged)
    );
    assert!(report.cases[2..]
        .iter()
        .all(|case| case.status == CaseStatus::Skipped));
    assert!(report.cases.iter().all(|case| !case.comparable));
    assert_eq!(fixture.events.lock().unwrap().len(), 6);
}

#[tokio::test]
async fn delayed_memory_observation_cannot_restore_superseded_review() {
    let fixture = Arc::new(Fixture::default());
    let tuning = Arc::new(InferenceTuning::new(fixture.clone()));
    let pause = Arc::new(InventoryPause::default());
    *fixture.pause_memory_once.lock().unwrap() = Some(pause.clone());
    let older = {
        let tuning = tuning.clone();
        tokio::spawn(async move { tuning.preview(request()).await })
    };
    pause.entered().await;
    *fixture.memory.lock().unwrap() = MemoryState::Unknown;
    let newest = tuning.preview(request()).await.unwrap();
    pause.resume.notify_one();
    assert!(older.await.unwrap().unwrap_err().contains("newer"));
    assert!(newest.memory.requires_acknowledgement);
    assert!(tuning.check_run_consent(&newest.id, false).is_err());
    assert!(tuning.check_run_consent(&newest.id, true).is_ok());
}

#[tokio::test]
async fn held_configured_workload_stops_on_unusable_effective_context() {
    for (reported, reason, dispatched) in [
        (Some(192), Unavailable::EffectiveContextTooSmall, false),
        (Some(1), Unavailable::EffectiveContextUnverified, false),
        (None, Unavailable::EffectiveContextUnverified, true),
    ] {
        let fixture = Arc::new(Fixture::default());
        fixture.target.lock().unwrap().max_context_tokens = 193;
        fixture.effective_slots.lock().unwrap().push_back(reported);
        let engine = InferenceTuning::new(fixture.clone());
        let request = RunRequest {
            search: Search::Baseline,
            ..request()
        };
        let plan = engine.preview(request.clone()).await.unwrap();
        let report = engine.run(&plan.id, true, false, &|_| {}).await.unwrap();
        assert_eq!(report.workload, request.workload);
        let case = &report.cases[0];
        assert_eq!(case.reason, Some(reason));
        assert_eq!(case.status, CaseStatus::Failed);
        assert!(!case.comparable && case.samples.is_empty());
        assert_eq!(case.effective_context_tokens, None);
        let mut expected = vec![Event::Start(4)];
        // A test adapter that forgot to prove capacity can still return data,
        // but the runner must reject that data even when the counts match.
        if dispatched {
            expected.push(Event::Measure);
        }
        expected.push(Event::Stop);
        assert_eq!(*fixture.events.lock().unwrap(), expected);
        assert_eq!(engine.workspace().await.latest_profile_run_id, Some(None));
    }
}

#[tokio::test]
async fn measured_and_baseline_repeat_capacities_remain_one_cohort() {
    for changed in [Some(1), Some(2), Some(3), Some(6), None] {
        // Two measured repetitions plus warmup per case, three fresh workers.
        let fixture = Arc::new(Fixture::default());
        fixture.target.lock().unwrap().max_context_tokens = 4096;
        let mut contexts = vec![Some(2048); 9];
        if let Some(at) = changed {
            contexts[at] = Some(2049);
        }
        *fixture.effective_slots.lock().unwrap() = contexts.into();
        let engine = InferenceTuning::new(fixture.clone());
        let request = RunRequest {
            workload: Workload {
                repeats: 2,
                ..Workload::default()
            },
            search: Search::Sweep {
                parameter: Parameter::CpuThreads,
                alternatives: vec![2],
            },
            ..request()
        };
        let plan = engine.preview(request.clone()).await.unwrap();
        let report = engine.run(&plan.id, true, false, &|_| {}).await.unwrap();
        assert_eq!(report.workload, request.workload);
        assert_eq!(report.cases.len(), 3);
        let profile = engine
            .profile_preview(ProfileRequest::UseCandidate {
                run_id: report.id.clone(),
                case_index: 1,
            })
            .await;
        let workspace = engine.workspace().await;
        if let Some(at) = changed {
            assert!(profile.is_err());
            assert_eq!(workspace.latest_profile_run_id, Some(None));
            assert!(report.cases.iter().all(|entry| !entry.comparable));
            let failed = &report.cases[at / 3];
            assert_eq!(failed.status, CaseStatus::Failed);
            assert_eq!(failed.reason, Some(Unavailable::EffectiveContextChanged));
            let retained = (at % 3).saturating_sub(1);
            assert_eq!(failed.samples.len(), retained);
            assert_eq!(
                failed.effective_context_tokens,
                (at % 3 != 0).then_some(2048)
            );
            assert!(report.cases[..at / 3]
                .iter()
                .all(|entry| entry.effective_context_tokens == Some(2048)
                    && entry.samples.len() == 2));
            assert!(report.cases[(at / 3 + 1)..]
                .iter()
                .all(|entry| entry.status == CaseStatus::Skipped));
            let events = fixture.events.lock().unwrap();
            assert_eq!(events.iter().filter(|&&e| e == Event::Measure).count(), at);
            assert_eq!(
                events.iter().filter(|&&e| e == Event::Stop).count(),
                at / 3 + 1
            );
        } else {
            assert!(profile.is_ok());
            assert_eq!(workspace.latest_profile_run_id, Some(Some(report.id)));
            assert!(report
                .cases
                .iter()
                .all(|entry| entry.effective_context_tokens == Some(2048)
                    && entry.samples.len() == 2
                    && entry.comparable));
        }
    }
}

#[tokio::test]
async fn witnessed_slot_and_trained_limit_are_checked_before_the_first_measurement() {
    for (live, reason) in [
        (2049, Unavailable::EffectiveContextChanged),
        (4097, Unavailable::SlotContextInconsistent),
    ] {
        let fixture = Arc::new(Fixture::default());
        {
            let mut target = fixture.target.lock().unwrap();
            target.max_context_tokens = 8192;
            target.observed_slot_context_tokens = Some(2048);
            target.model_training_context_tokens = Some(4096);
        }
        *fixture.effective_slots.lock().unwrap() = vec![Some(live)].into();
        let engine = InferenceTuning::new(fixture.clone());
        let reviewed = request();
        let plan = engine.preview(reviewed.clone()).await.unwrap();
        let report = engine.run(&plan.id, true, false, &|_| {}).await.unwrap();
        assert_eq!(report.workload, reviewed.workload);
        assert_eq!(report.cases[0].status, CaseStatus::Failed);
        assert_eq!(report.cases[0].reason, Some(reason));
        assert!(report.cases[0].samples.is_empty());
        assert_eq!(report.cases[0].effective_context_tokens, None);
        assert!(!report.cases[0].comparable);
        let events = fixture.events.lock().unwrap();
        assert!(!events.contains(&Event::Measure));
        assert!(events.contains(&Event::Stop));
    }
}

#[tokio::test]
async fn pinned_training_cap_blocks_impossible_workload_before_prepare() {
    let fixture = Arc::new(Fixture::default());
    {
        let mut target = fixture.target.lock().unwrap();
        target.max_context_tokens = 8192;
        target.model_training_context_tokens = Some(2048);
    }
    let tuning = InferenceTuning::new(fixture.clone());
    let mut request = request();
    request.workload.prompt_tokens = 1983;
    let allowed = tuning.preview(request.clone()).await.unwrap();
    assert_eq!(allowed.workload, request.workload);
    assert_eq!(allowed.target.observed_slot_context_tokens, None);
    assert_eq!(allowed.target.model_training_context_tokens, Some(2048));

    request.workload.prompt_tokens = 1984;
    assert!(tuning.preview(request.clone()).await.is_err());
    // A rejected replacement review cannot fall back to the older plan.
    assert!(tuning.run(&allowed.id, true, false, &|_| {}).await.is_err());
    fixture.target.lock().unwrap().model_training_context_tokens = Some(17);
    request.workload.prompt_tokens = 16;
    request.workload.generate_tokens = 1;
    assert!(tuning.preview(request).await.is_err());
    assert_eq!(fixture.prepares.load(Ordering::Relaxed), 0);
    assert!(fixture.events.lock().unwrap().is_empty());
}

async fn establish_profile_and_restore_link(tuning: &InferenceTuning, fixture: &Fixture) -> Target {
    let seeded_target = {
        let mut target = fixture.target.lock().unwrap();
        target.max_context_tokens = 8192;
        target.model_training_context_tokens = Some(4096);
        target.clone()
    };
    // Simulate missing Ready capacity, followed by a genuinely admitted
    // per-shot capacity in the first four-case, four-shot sweep.
    fixture
        .effective_slots
        .lock()
        .unwrap()
        .extend([Some(2048); 16]);
    let running = tuning.preview(request()).await.unwrap();
    let report = tuning.run(&running.id, true, false, &|_| {}).await.unwrap();
    assert!(!report.invalidated_profile);
    for selected in [1, 2] {
        let profile = tuning
            .profile_preview(ProfileRequest::UseCandidate {
                run_id: report.id.clone(),
                case_index: selected,
            })
            .await
            .unwrap();
        let applied = tuning.profile_apply(&profile.id, true).await.unwrap();
        assert!(applied.can_revert);
    }
    let rollback = tuning
        .profile_preview(ProfileRequest::Revert {
            target_id: seeded_target.id.clone(),
        })
        .await
        .unwrap();
    assert_eq!(
        rollback.after.unwrap().value(Parameter::CpuThreads),
        Some(2)
    );
    fixture.events.lock().unwrap().clear();
    seeded_target
}

#[tokio::test]
async fn attested_context_conflict_retires_exact_override_and_rollback() {
    for (observed, bad_capacity, cleanup_failed, reason) in [
        (None, 2049, false, Unavailable::EffectiveContextChanged),
        (None, 4097, false, Unavailable::SlotContextInconsistent),
        (None, 192, false, Unavailable::EffectiveContextTooSmall),
        (
            Some(2048),
            2049,
            false,
            Unavailable::EffectiveContextChanged,
        ),
        (None, 2049, true, Unavailable::WorkerUnavailable),
    ] {
        let fixture = Arc::new(Fixture::default());
        fixture.target.lock().unwrap().observed_slot_context_tokens = observed;
        let tuning = InferenceTuning::new(fixture.clone());
        let profile_target = establish_profile_and_restore_link(&tuning, &fixture).await;
        assert!(tuning.profile_for(&profile_target).is_some());

        fixture
            .effective_slots
            .lock()
            .unwrap()
            .push_back(Some(bad_capacity));
        fixture.fail_stop.store(cleanup_failed, Ordering::Relaxed);
        let plan = tuning.preview(request()).await.unwrap();
        let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
        assert_eq!(report.cases[0].reason, Some(reason));
        assert!(report.invalidated_profile);
        assert_eq!(
            serde_json::to_value(&report).unwrap()["invalidatedProfile"],
            true
        );
        assert!(report.cases.iter().all(|case| !case.comparable));
        assert_eq!(
            *fixture.events.lock().unwrap(),
            [Event::Start(4), Event::Stop]
        );
        assert!(tuning.profile_for(&profile_target).is_none());
        let state = tuning.workspace().await;
        assert!(state.profiles.is_empty());
        assert_eq!(state.latest_profile_run_id, Some(None));
        assert!(tuning
            .profile_preview(ProfileRequest::Revert {
                target_id: profile_target.id.clone(),
            })
            .await
            .is_err());
        assert!(tuning
            .profile_preview(ProfileRequest::UseCandidate {
                run_id: report.id,
                case_index: 1,
            })
            .await
            .is_err());
    }
}

#[tokio::test]
async fn larger_workload_cancel_pressure_or_another_generation_keeps_the_exact_profile() {
    let fixture = Arc::new(Fixture::default());
    let tuning = Arc::new(InferenceTuning::new(fixture.clone()));
    let profile_target = establish_profile_and_restore_link(&tuning, &fixture).await;
    let mut larger = request();
    larger.workload.prompt_tokens = 2000;
    fixture
        .effective_slots
        .lock()
        .unwrap()
        .push_back(Some(2048));
    let plan = tuning.preview(larger).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert_eq!(
        report.cases[0].reason,
        Some(Unavailable::EffectiveContextTooSmall)
    );
    assert!(!report.invalidated_profile);
    assert!(tuning.profile_for(&profile_target).unwrap().can_revert);

    fixture.effective_slots.lock().unwrap().push_back(Some(1));
    let plan = tuning.preview(request()).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert_eq!(
        report.cases[0].reason,
        Some(Unavailable::EffectiveContextUnverified)
    );
    assert!(!report.invalidated_profile);
    assert!(tuning.profile_for(&profile_target).unwrap().can_revert);

    fixture
        .per_case_memory
        .lock()
        .unwrap()
        .push_back(MemoryState::Pressure);
    let plan = tuning.preview(request()).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert_eq!(
        report.cases[0].reason,
        Some(Unavailable::MemoryReviewChanged)
    );
    assert!(!report.invalidated_profile);
    assert!(tuning.profile_for(&profile_target).unwrap().can_revert);

    fixture.block.store(true, Ordering::Relaxed);
    fixture
        .effective_slots
        .lock()
        .unwrap()
        .push_back(Some(2048));
    let plan = tuning.preview(request()).await.unwrap();
    let cancelled = tuning
        .run(&plan.id, true, false, &|progress| {
            if matches!(progress.stage, Stage::WarmingUp) {
                tuning.cancel(&plan.id);
            }
        })
        .await
        .unwrap();
    assert!(cancelled.cancelled && !cancelled.invalidated_profile);
    assert!(tuning.profile_for(&profile_target).unwrap().can_revert);
    fixture.block.store(false, Ordering::Relaxed);

    let mut next = profile_target.clone();
    next.id = "other-owned-generation".to_owned();
    next.observed_slot_context_tokens = Some(2048);
    *fixture.target.lock().unwrap() = next.clone();
    *fixture.effective_slots.lock().unwrap() = [Some(4097)].into();
    let plan = tuning
        .preview(RunRequest {
            target_id: next.id.clone(),
            ..request()
        })
        .await
        .unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert_eq!(
        report.cases[0].reason,
        Some(Unavailable::SlotContextInconsistent)
    );
    assert!(!report.invalidated_profile);
    assert!(tuning.workspace().await.profiles.is_empty());
    assert!(tuning.profile_for(&next).is_none());
    assert!(tuning.profile_for(&profile_target).unwrap().can_revert);
}

// The real native tuning state machine returns a report using a wholly
// synthetic worker. Archiving and reopening it must not grant a new session
// the old run's profile authority, even when its session sequence restarts.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn actual_runner_history_round_trip_cannot_authorize_a_profile() {
    let fixture = Arc::new(Fixture::default());
    let id = format!("native-{}", "a".repeat(64));
    fixture.target.lock().unwrap().id = id.clone();
    let tuning = InferenceTuning::new(fixture.clone());
    let mut request = request();
    request.target_id = id;
    request.search = Search::Sweep {
        parameter: Parameter::CpuThreads,
        alternatives: vec![2],
    };
    let plan = tuning.preview(request).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert!(report.cases[1].comparable);
    let temp = tempfile::tempdir().unwrap();
    let app = temp.path().join("app");
    assert_eq!(
        History::new(app.clone()).save(&report, true).await,
        HistoryStorage::Saved
    );
    let listing = History::new(app)
        .page_while(HistoryRequest::default(), || true)
        .await
        .unwrap();
    let saved = &listing.reports[0];
    assert_eq!(saved.report.id, report.id);
    assert_eq!(saved.report.target, report.target);
    assert_eq!(saved.report.workload, report.workload);
    assert!(saved.report.cases[1].comparable);
    assert_ne!(saved.archive_id, saved.report.id);
    assert!(tuning
        .profile_preview(ProfileRequest::UseCandidate {
            run_id: saved.archive_id.clone(),
            case_index: 1
        })
        .await
        .is_err());
    assert!(tuning
        .profile_preview(ProfileRequest::UseCandidate {
            run_id: report.id.clone(),
            case_index: 1
        })
        .await
        .is_ok());
    let restarted = InferenceTuning::new(fixture);
    assert!(restarted
        .profile_preview(ProfileRequest::UseCandidate {
            run_id: saved.report.id.clone(),
            case_index: 1
        })
        .await
        .is_err());
}

// Actual native state machine, synthetic timings only. Live advice cannot
// apply a profile and history storage can neither create nor revoke advice.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn actual_runner_measured_advice_stays_separate_from_storage_and_profile_authority() {
    let fixture = Arc::new(Fixture::default());
    let id = format!("native-{}", "a".repeat(64));
    {
        let mut target = fixture.target.lock().unwrap();
        target.id = id.clone();
        target.fingerprint.runtime_sha256 =
            crate::inference_service::RUSTY_LLAMA_ARCHIVE_SHA256.into();
        target.parameters[0].values = vec![1, 2, 4];
    }
    fixture.synthetic_elapsed_us.lock().unwrap().extend([
        150_000, 150_000, 140_000, 160_000, 90_000, 90_000, 85_000, 100_000, 120_000, 120_000,
        125_000, 130_000, 155_000, 145_000, 155_000, 165_000,
    ]);
    let tuning = InferenceTuning::new(fixture.clone());
    let mut request = request();
    request.target_id = id;
    request.search = Search::Sweep {
        parameter: Parameter::CpuThreads,
        alternatives: vec![1, 2],
    };
    let plan = tuning.preview(request).await.unwrap();
    let report = tuning.run(&plan.id, true, false, &|_| {}).await.unwrap();
    assert!(fixture.synthetic_elapsed_us.lock().unwrap().is_empty());
    for storage in [
        HistoryStorage::Saved,
        HistoryStorage::Full,
        HistoryStorage::NotSaved,
        HistoryStorage::PublicationUnconfirmed,
    ] {
        for cleaned in [true, false] {
            let wire = serde_json::to_value(HistoryResult::after_cleanup(
                report.clone(),
                storage,
                cleaned,
            ))
            .unwrap();
            assert_eq!(wire["cleanupConfirmed"], cleaned);
            assert_eq!(
                wire["measuredAdvisory"],
                if cleaned {
                    serde_json::json!({"state":"observedFaster","caseIndex":1})
                } else {
                    serde_json::json!({"state":"inconclusive","reason":"cleanupUnconfirmed"})
                }
            );
        }
    }
    assert!(tuning.workspace().await.profiles.is_empty());
    let plan = tuning
        .profile_preview(ProfileRequest::UseCandidate {
            run_id: report.id.clone(),
            case_index: 1,
        })
        .await
        .unwrap();
    assert_eq!(
        plan.after.as_ref().unwrap().value(Parameter::CpuThreads),
        Some(1)
    );
    assert!(tuning.profile_apply(&plan.id, false).await.is_err());
    assert!(tuning.workspace().await.profiles.is_empty());
    let applied = tuning.profile_apply(&plan.id, true).await.unwrap();
    assert_eq!(
        applied.active.unwrap().value(Parameter::CpuThreads),
        Some(1)
    );
    let original = fixture.target.lock().unwrap().clone();
    for mutate in [
        (|t: &mut Target| t.fingerprint.model_receipt_sha256 = "f".repeat(64)) as fn(&mut Target),
        |t| t.fingerprint.runtime_sha256 = "f".repeat(64),
        |t| t.fingerprint.hardware_sha256 = "f".repeat(64),
        |t| t.fingerprint.environment_sha256 = "f".repeat(64),
        |t| t.max_context_tokens += 1,
    ] {
        *fixture.target.lock().unwrap() = original.clone();
        mutate(&mut fixture.target.lock().unwrap());
        assert_eq!(tuning.workspace().await.latest_profile_run_id, Some(None));
        assert!(tuning
            .profile_preview(ProfileRequest::UseCandidate {
                run_id: report.id.clone(),
                case_index: 1,
            })
            .await
            .is_err());
    }
}
