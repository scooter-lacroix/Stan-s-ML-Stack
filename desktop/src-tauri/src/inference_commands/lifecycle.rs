//! App-owned UI lifetime and exclusive Workbench activity. A renderer
//! subscription is just one replaceable recipient, not a task or a grant.
use super::{service, tuning, Snapshot};
use std::{
    future::Future,
    sync::{Arc, Mutex, MutexGuard},
};
use tauri::ipc::Channel;
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};

#[derive(Clone)]
pub(super) struct ViewTicket {
    pub(super) closed: watch::Receiver<bool>,
}

impl ViewTicket {
    pub(super) fn ensure_open(&self) -> Result<(), String> {
        if *self.closed.borrow() {
            Err("This local inference view closed; its request was not started.".into())
        } else {
            Ok(())
        }
    }

    pub(super) async fn closed(&mut self) {
        let _ = self.closed.wait_for(|closed| *closed).await;
    }

    pub(super) async fn until_closed<T>(
        mut self,
        work: impl Future<Output = Result<T, String>>,
    ) -> Result<T, String> {
        tokio::select! {
            biased;
            _ = self.closed() => Err("This local inference view closed; review again.".into()),
            result = work => result,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Exit {
    Proceed,
    Defer,
    Draining,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Shutdown {
    #[default]
    Open,
    Draining,
    Exit,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ReviewKind {
    Benchmark,
    Profile,
}

struct ViewChat {
    id: String,
    streaming: bool,
}

pub(super) struct LaunchReview {
    pub id: String,
    pub request: service::StartRequest,
    pub plan: tuning::InteractivePlan,
    pub memory: service::MemoryReview,
}

// Review compares the selected built-in, not its transient checkbox. The
// actual start independently requires true if a built-in was selected.
pub(super) fn launch_intent(mut request: service::StartRequest) -> service::StartRequest {
    if let service::PromptFormatRequest::ExplicitBuiltIn { format, .. } = request.prompt_format {
        request.prompt_format = service::PromptFormatRequest::ExplicitBuiltIn {
            format,
            acknowledged: true,
        };
    }
    request
}

struct View {
    lifetime: watch::Sender<bool>,
    subscriber: Option<Channel<Snapshot>>,
    // Saved independently of the renderer and tuning workers. A page
    // replacement can recover the exact lifecycle without adopting a service.
    last: Option<Snapshot>,
    chat: Option<ViewChat>,
    review: Option<(ReviewKind, String)>,
    pending_launch_review: Option<String>,
    launch_review: Option<LaunchReview>,
    shutdown: Shutdown,
    uncertain: Option<OwnedSemaphorePermit>,
}

impl Default for View {
    fn default() -> Self {
        Self {
            lifetime: watch::channel(false).0,
            subscriber: None,
            last: None,
            chat: None,
            review: None,
            pending_launch_review: None,
            launch_review: None,
            shutdown: Shutdown::default(),
            uncertain: None,
        }
    }
}

pub(super) struct Hub {
    view: Mutex<View>,
    active: watch::Sender<usize>,
}

impl Default for Hub {
    fn default() -> Self {
        Self {
            view: Mutex::default(),
            active: watch::channel(0).0,
        }
    }
}

impl Hub {
    fn view(&self) -> MutexGuard<'_, View> {
        self.view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn ticket(&self) -> Result<ViewTicket, String> {
        let view = self.view();
        let ticket = ViewTicket {
            closed: view.lifetime.subscribe(),
        };
        ticket.ensure_open()?;
        Ok(ticket)
    }

    pub(super) fn replace_view(&self, open: bool) -> Option<String> {
        let mut view = self.view();
        view.lifetime.send_replace(true);
        view.subscriber = None;
        view.review = None;
        view.pending_launch_review = None;
        view.launch_review = None;
        if open && view.shutdown == Shutdown::Open {
            view.lifetime = watch::channel(false).0;
        }
        view.chat.take().map(|chat| chat.id)
    }

    pub(super) fn observe(
        &self,
        subscriber: Channel<Snapshot>,
    ) -> Result<Option<Snapshot>, String> {
        let mut view = self.view();
        if *view.lifetime.borrow() {
            return Err("The local inference view is no longer available.".into());
        }
        view.subscriber = Some(subscriber);
        Ok(view.last.clone())
    }

    pub(super) fn status(&self) -> Option<Snapshot> {
        self.view().last.clone()
    }

    pub(super) fn publish(&self, snapshot: Snapshot) {
        let channel = {
            let mut view = self.view();
            if view.last.as_ref().is_some_and(|last| {
                last.0.id == snapshot.0.id && last.0.revision >= snapshot.0.revision
            }) {
                return;
            }
            view.last = Some(snapshot.clone());
            view.subscriber.clone()
        };
        if let Some(channel) = channel {
            // Tauri send failures do not own lifetime, so a failed old
            // subscriber cannot poison a newer replacement channel.
            let _ = channel.send(snapshot);
        }
    }

    pub(super) fn remember_review(
        &self,
        ticket: &ViewTicket,
        kind: ReviewKind,
        id: &str,
    ) -> Result<(), String> {
        let mut view = self.view();
        ticket.ensure_open()?;
        view.review = Some((kind, id.to_owned()));
        Ok(())
    }

    pub(super) fn take_review(
        &self,
        ticket: &ViewTicket,
        kind: ReviewKind,
        id: &str,
    ) -> Result<(), String> {
        let mut view = self.view();
        ticket.ensure_open()?;
        if !view
            .review
            .as_ref()
            .is_some_and(|(known_kind, known_id)| *known_kind == kind && known_id == id)
        {
            return Err(
                "This review expired or belongs to a different view. Create a new review.".into(),
            );
        }
        view.review = None;
        Ok(())
    }

    pub(super) fn begin_launch_review(
        &self,
        ticket: &ViewTicket,
        id: String,
    ) -> Result<(), String> {
        let mut view = self.view();
        ticket.ensure_open()?;
        view.pending_launch_review = Some(id);
        view.launch_review = None;
        Ok(())
    }

    pub(super) fn remember_launch(
        &self,
        ticket: &ViewTicket,
        review: LaunchReview,
    ) -> Result<(), String> {
        let mut view = self.view();
        ticket.ensure_open()?;
        if view.pending_launch_review.as_deref() != Some(review.id.as_str()) {
            return Err("A newer service review has replaced this request.".into());
        }
        view.pending_launch_review = None;
        view.launch_review = Some(review);
        Ok(())
    }

    pub(super) fn take_launch(
        &self,
        ticket: &ViewTicket,
        id: &str,
        request: &service::StartRequest,
        memory_acknowledged: bool,
    ) -> Result<(tuning::InteractivePlan, service::MemoryApproval), String> {
        let mut view = self.view();
        ticket.ensure_open()?;
        if matches!(
            request.prompt_format,
            service::PromptFormatRequest::ExplicitBuiltIn {
                acknowledged: false,
                ..
            }
        ) {
            return Err("Acknowledge the selected built-in prompt format before starting.".into());
        }
        let review = view
            .launch_review
            .as_ref()
            .filter(|review| review.id == id && &review.request == request)
            .ok_or("This service review is stale or does not match the launch. Review it again.")?;
        let approved = review
            .memory
            .approve(memory_acknowledged)
            .map_err(|e| e.to_string())?;
        // Known exact one-use review; any later failure requires a fresh review.
        let review = view
            .launch_review
            .take()
            .ok_or("Review the service launch again.")?;
        Ok((review.plan, approved))
    }

    pub(super) fn register_chat(&self, ticket: &ViewTicket, id: &str) -> Result<(), String> {
        let mut view = self.view();
        ticket.ensure_open()?;
        view.chat = Some(ViewChat {
            id: id.to_owned(),
            streaming: false,
        });
        Ok(())
    }

    pub(super) fn claim_chat_stream(&self, id: &str) -> Result<ViewTicket, String> {
        let mut view = self.view();
        let ticket = ViewTicket {
            closed: view.lifetime.subscribe(),
        };
        ticket.ensure_open()?;
        let chat = view
            .chat
            .as_mut()
            .filter(|chat| chat.id == id && !chat.streaming)
            .ok_or("This chat is unavailable or already streaming in this window.")?;
        chat.streaming = true;
        Ok(ticket)
    }

    pub(super) fn finish_chat(&self, id: &str) -> bool {
        let mut view = self.view();
        if view.chat.as_ref().is_some_and(|chat| chat.id == id) {
            view.chat = None;
            true
        } else {
            false
        }
    }

    pub(super) fn activity(
        self: &Arc<Self>,
        gate: &Arc<Semaphore>,
    ) -> Result<(ViewTicket, Activity), String> {
        let ticket = self.ticket()?;
        let activity = self.activity_for(&ticket, gate)?;
        Ok((ticket, activity))
    }

    /// Competing work must not consume the informed review. Acquire the
    /// operation first; the guard stays alive until this mutation completes.
    pub(super) fn reviewed_activity(
        self: &Arc<Self>,
        gate: &Arc<Semaphore>,
        kind: ReviewKind,
        id: &str,
    ) -> Result<(ViewTicket, Activity), String> {
        let (ticket, activity) = self.activity(gate)?;
        self.take_review(&ticket, kind, id)?;
        Ok((ticket, activity))
    }

    pub(super) fn activity_for(
        self: &Arc<Self>,
        ticket: &ViewTicket,
        gate: &Arc<Semaphore>,
    ) -> Result<Activity, String> {
        let view = self.view();
        // The caller's original renderer must still be live while reserving
        // the shared gate. A newly created renderer never adopts this ticket.
        ticket.ensure_open()?;
        if view.uncertain.is_some() {
            return Err("An owned inference worker did not confirm cleanup. Close and reopen Desktop before starting another workstation operation.".into());
        }
        let permit = gate.clone().try_acquire_owned().map_err(|_| {
            "Finish the current workstation operation, inference service or benchmark first."
                .to_owned()
        })?;
        // Count the work while serialized with renderer/window shutdown.
        // The one-permit system admits only one counted inference task.
        self.active.send_modify(|count| *count += 1);
        Ok(Activity {
            hub: self.clone(),
            permit: Some(permit),
        })
    }

    pub(super) fn begin_exit(&self) -> (Exit, Option<String>) {
        let mut view = self.view();
        match view.shutdown {
            Shutdown::Exit => return (Exit::Proceed, None),
            Shutdown::Draining => return (Exit::Draining, None),
            Shutdown::Open => {}
        }
        view.lifetime.send_replace(true);
        view.subscriber = None;
        view.review = None;
        view.pending_launch_review = None;
        view.launch_review = None;
        let disposition = if *self.active.borrow() == 0 {
            view.shutdown = Shutdown::Exit;
            Exit::Proceed
        } else {
            view.shutdown = Shutdown::Draining;
            Exit::Defer
        };
        (disposition, view.chat.take().map(|chat| chat.id))
    }

    pub(super) async fn wait_idle(&self) {
        let _ = self.active.subscribe().wait_for(|count| *count == 0).await;
    }

    pub(super) fn complete_exit(&self) {
        self.view().shutdown = Shutdown::Exit;
    }
}

pub(super) struct Activity {
    hub: Arc<Hub>,
    permit: Option<OwnedSemaphorePermit>,
}
impl Activity {
    pub(super) fn protect_uncertain(mut self) {
        let mut view = self.hub.view();
        view.uncertain = self.permit.take();
    }
}
impl Drop for Activity {
    fn drop(&mut self) {
        drop(self.permit.take());
        self.hub.active.send_modify(|count| *count -= 1);
    }
}

pub(super) fn terminal(phase: service::Phase) -> bool {
    matches!(phase, service::Phase::Stopped | service::Phase::Failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[tokio::test]
    async fn service_review_is_one_use_and_bound_to_view_exact_request_and_both_acknowledgements() {
        use rusty_stack_desktop_engine::{model_store::ModelStore, Host};
        // ModelStore construction is lazy. No-profile planning must access no
        // model data or write any path here.
        let temp = std::path::PathBuf::from("/nonexistent-rusty-service-review-test");
        let services = Arc::new(service::InferenceServices::new(Host::Linux, temp.clone()));
        let models = ModelStore::new(&temp.join("models")).unwrap();
        let manager = tuning::ManagerAuthority::new(Host::Linux, services, models);
        let tuner = manager.tuning();
        let unacknowledged = service::StartRequest {
            backend: service::Backend::RustyLlama,
            model_id: format!("gguf-{}", "ef".repeat(32)),
            settings: service::ServiceSettings {
                context_size: Some(2048),
                ..Default::default()
            },
            prompt_format: service::PromptFormatRequest::ExplicitBuiltIn {
                format: service::BuiltInPromptFormat::Llama3,
                acknowledged: false,
            },
        };
        let expected = launch_intent(unacknowledged.clone());
        let plan = manager
            .plan_interactive(&tuner, expected.clone())
            .await
            .unwrap();
        let make_review = |id: &str| LaunchReview {
            id: id.to_owned(),
            request: expected.clone(),
            plan: plan.clone(),
            memory: service::MemoryReview {
                model_file_bytes: 500,
                host_available_bytes: Some(100),
                cgroup_headroom_bytes: None,
                cgroup_state: service::CgroupState::Unavailable,
                requires_acknowledgement: true,
            },
        };
        let hub = Arc::new(Hub::default());
        let current = hub.ticket().unwrap();
        hub.begin_launch_review(&current, "old".into()).unwrap();
        hub.begin_launch_review(&current, "only".into()).unwrap();
        hub.remember_launch(&current, make_review("only")).unwrap();
        assert!(hub.remember_launch(&current, make_review("old")).is_err());
        assert!(hub.take_launch(&current, "old", &expected, true).is_err());
        assert!(hub.take_launch(&current, "only", &expected, false).is_err());
        assert!(hub
            .take_launch(&current, "only", &unacknowledged, true)
            .is_err());
        for changed in [
            service::StartRequest {
                prompt_format: service::PromptFormatRequest::ModelMetadata {},
                ..expected.clone()
            },
            service::StartRequest {
                model_id: "different".into(),
                ..expected.clone()
            },
            service::StartRequest {
                settings: Default::default(),
                ..expected.clone()
            },
        ] {
            assert!(hub.take_launch(&current, "only", &changed, true).is_err());
        }
        assert!(hub.take_launch(&current, "only", &expected, true).is_ok());
        assert!(hub.take_launch(&current, "only", &expected, true).is_err());
        assert!(hub
            .remember_launch(&current, make_review("discard"))
            .is_err());
        hub.begin_launch_review(&current, "discard".into()).unwrap();
        hub.remember_launch(&current, make_review("discard"))
            .unwrap();
        hub.replace_view(true);
        assert!(hub
            .take_launch(&current, "discard", &expected, true)
            .is_err());
        let next = hub.ticket().unwrap();
        assert!(hub.take_launch(&next, "discard", &expected, true).is_err());
        // Merely reading or orphaning receipt information cannot claim work.
        assert_eq!(hub.begin_exit().0, Exit::Proceed);
    }

    #[tokio::test]
    async fn closing_one_view_does_not_revive_its_work_or_wait_on_external_gate() {
        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let (old, owned) = hub.activity(&gate).unwrap();
        assert!(hub.activity(&gate).is_err());
        hub.register_chat(&old, "chat-old").unwrap();
        assert_eq!(hub.replace_view(true).as_deref(), Some("chat-old"));
        assert!(old.ensure_open().is_err());
        assert!(hub.register_chat(&old, "late-old").is_err());
        let fresh = hub.ticket().unwrap();
        assert!(fresh.ensure_open().is_ok());
        assert_eq!(hub.begin_exit().0, Exit::Defer);
        assert_eq!(hub.begin_exit().0, Exit::Draining);
        assert!(fresh.ensure_open().is_err());
        hub.replace_view(true);
        assert!(hub.ticket().is_err());
        drop(owned);
        hub.wait_idle().await;
        hub.complete_exit();
        assert_eq!(hub.begin_exit().0, Exit::Proceed);
        let outside = gate.try_acquire().unwrap();
        assert_eq!(hub.begin_exit().0, Exit::Proceed);
        drop(outside);
    }

    #[test]
    fn uncertain_cleanup_latches_real_mutation_gate_only_until_exit() {
        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let (_, active) = hub.activity(&gate).unwrap();
        active.protect_uncertain();
        assert!(hub
            .activity(&gate)
            .err()
            .unwrap()
            .contains("confirm cleanup"));
        assert_eq!(gate.available_permits(), 0);
        assert_eq!(hub.begin_exit().0, Exit::Proceed);
        drop(hub);
        assert_eq!(gate.available_permits(), 1);
    }

    #[test]
    fn one_subscriber_replaces_observer_without_exposing_endpoint_or_regressing_status() {
        use tauri::ipc::InvokeResponseBody;
        fn sink(items: &Arc<Mutex<Vec<String>>>) -> Channel<Snapshot> {
            let items = items.clone();
            Channel::new(move |body| {
                let InvokeResponseBody::Json(json) = body else {
                    panic!("receipt must be typed JSON")
                };
                items.lock().unwrap().push(json);
                Ok(())
            })
        }
        fn snapshot(revision: u64, phase: service::Phase) -> Snapshot {
            service::Snapshot {
                id: "owned-id".into(),
                revision,
                backend: service::Backend::RustyLlama,
                model_id: "model".into(),
                purpose: service::Purpose::Interactive,
                phase,
                prompt_format: None,
                detail: "status".into(),
                logs: Vec::new(),
                logs_truncated: false,
            }
            .into()
        }
        let hub = Hub::default();
        let first = Arc::new(Mutex::new(Vec::new()));
        let second = Arc::new(Mutex::new(Vec::new()));
        assert!(hub.observe(sink(&first)).unwrap().is_none());
        hub.publish(snapshot(1, service::Phase::Starting));
        assert_eq!(hub.observe(sink(&second)).unwrap().unwrap().0.revision, 1);
        hub.publish(snapshot(2, service::Phase::Ready));
        hub.publish(snapshot(1, service::Phase::Starting));
        assert_eq!(first.lock().unwrap().len(), 1);
        {
            let saved = second.lock().unwrap();
            assert_eq!(saved.len(), 1);
            assert!(saved[0].contains("\"phase\":\"ready\""));
            // Future internal fields (addresses, keys, aliases or telemetry)
            // may not reach the renderer without an explicit wire change.
            let observed = InvokeResponseBody::Json(saved[0].clone())
                .deserialize::<std::collections::BTreeMap<String, serde::de::IgnoredAny>>()
                .unwrap()
                .into_keys()
                .collect::<Vec<_>>();
            assert_eq!(
                observed,
                [
                    "backend",
                    "detail",
                    "id",
                    "logs",
                    "logsTruncated",
                    "modelId",
                    "phase",
                    "promptFormat",
                    "purpose",
                    "revision",
                ]
            );
        }
        hub.replace_view(true);
        hub.publish(snapshot(3, service::Phase::Stopped));
        assert_eq!(second.lock().unwrap().len(), 1);
        assert_eq!(hub.status().unwrap().0.phase, service::Phase::Stopped);
    }

    #[tokio::test]
    async fn stalled_admission_keeps_original_view_and_duplicate_stream_does_not_clear_ownership() {
        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let old = hub.ticket().unwrap();
        let (resume, pending) = tokio::sync::oneshot::channel();
        let old_hub = hub.clone();
        let old_gate = gate.clone();
        let work = tokio::spawn(async move {
            pending.await.unwrap();
            old_hub.activity_for(&old, &old_gate).is_ok()
        });
        hub.replace_view(true);
        resume.send(()).unwrap();
        assert!(!work.await.unwrap());
        assert_eq!(gate.available_permits(), 1);
        let view = hub.ticket().unwrap();
        hub.register_chat(&view, "chat-a").unwrap();
        let mut streaming = hub.claim_chat_stream("chat-a").unwrap();
        assert!(hub.claim_chat_stream("chat-a").is_err());
        assert!(hub.claim_chat_stream("other").is_err());
        assert!(!hub.finish_chat("other"));
        assert_eq!(hub.replace_view(true).as_deref(), Some("chat-a"));
        streaming.closed().await;
        assert!(hub.claim_chat_stream("chat-a").is_err());
        let replacement = hub.ticket().unwrap();
        hub.register_chat(&replacement, "chat-b").unwrap();
        assert!(!hub.finish_chat("chat-a"));
        assert!(hub.claim_chat_stream("chat-b").is_ok());
        assert!(hub.finish_chat("chat-b"));
    }

    #[test]
    fn profile_apply_and_start_share_one_gate_without_spending_a_blocked_review() {
        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let view = hub.ticket().unwrap();
        hub.remember_review(&view, ReviewKind::Profile, "measured")
            .unwrap();

        let (_view, startup) = hub.activity(&gate).unwrap();
        assert!(hub
            .reviewed_activity(&gate, ReviewKind::Profile, "measured")
            .is_err());
        drop(startup);
        let (_same_view, applying) = hub
            .reviewed_activity(&gate, ReviewKind::Profile, "measured")
            .unwrap();
        assert!(hub.activity(&gate).is_err());
        drop(applying);
        assert!(hub
            .reviewed_activity(&gate, ReviewKind::Profile, "measured")
            .is_err());
        assert_eq!(gate.available_permits(), 1);
    }

    #[tokio::test]
    async fn review_tickets_are_kind_exact_one_use_and_cannot_cross_a_reload() {
        let hub = Hub::default();
        let old = hub.ticket().unwrap();
        hub.remember_review(&old, ReviewKind::Benchmark, "review-1")
            .unwrap();
        assert!(hub
            .take_review(&old, ReviewKind::Profile, "review-1")
            .is_err());
        hub.replace_view(true);
        assert!(old
            .clone()
            .until_closed::<()>(async { unreachable!("revoked view must not poll the request") })
            .await
            .is_err());
        let next = hub.ticket().unwrap();
        assert!(hub
            .take_review(&next, ReviewKind::Benchmark, "review-1")
            .is_err());
        assert!(hub
            .remember_review(&old, ReviewKind::Benchmark, "review-1")
            .is_err());
        hub.remember_review(&next, ReviewKind::Profile, "review-2")
            .unwrap();
        hub.take_review(&next, ReviewKind::Profile, "review-2")
            .unwrap();
        assert!(hub
            .take_review(&next, ReviewKind::Profile, "review-2")
            .is_err());
    }
}
