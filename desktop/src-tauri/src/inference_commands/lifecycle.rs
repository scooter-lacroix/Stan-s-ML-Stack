//! App-owned UI lifetime and exclusive Workbench activity. A renderer
//! subscription is just one replaceable recipient, not a task or a grant.
use super::{chat::CancelOutcome, service, tuning, ServiceObservation, Snapshot};
use std::{
    future::Future,
    sync::{Arc, Mutex, MutexGuard},
};
use tauri::ipc::Channel;
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};

#[derive(Clone)]
pub(crate) struct ViewTicket {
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
    Evaluation,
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
    subscriber: Option<Channel<ServiceObservation>>,
    // Saved independently of the renderer and tuning workers. A page
    // replacement can recover the exact lifecycle without adopting a service.
    last: Option<Snapshot>,
    cleanup_pending: bool,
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
            cleanup_pending: false,
            chat: None,
            review: None,
            pending_launch_review: None,
            launch_review: None,
            shutdown: Shutdown::default(),
            uncertain: None,
        }
    }
}

impl View {
    fn remember_snapshot(&mut self, snapshot: Snapshot) -> bool {
        if self.last.as_ref().is_some_and(|last| {
            last.0.id == snapshot.0.id && last.0.revision >= snapshot.0.revision
        }) {
            return false;
        }
        self.last = Some(snapshot);
        true
    }

    fn observation(&self) -> ServiceObservation {
        if self.uncertain.is_some() {
            ServiceObservation::restart_required(self.last.clone())
        } else if self.cleanup_pending {
            ServiceObservation::cleanup_pending()
        } else {
            ServiceObservation::Current(self.last.clone())
        }
    }

    fn delivery(&self) -> Option<(Channel<ServiceObservation>, ServiceObservation)> {
        self.subscriber
            .clone()
            .map(|channel| (channel, self.observation()))
    }
}

pub(super) struct Hub {
    view: Mutex<View>,
    // Acquire delivery before View for publications and Activity transitions.
    // Never hold View over a channel callback.
    observation_delivery: Mutex<()>,
    active: watch::Sender<usize>,
}

impl Default for Hub {
    fn default() -> Self {
        Self {
            view: Mutex::default(),
            observation_delivery: Mutex::default(),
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

    fn observation_delivery(&self) -> MutexGuard<'_, ()> {
        self.observation_delivery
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
        let _ordered = self.observation_delivery();
        let mut view = self.view();
        view.lifetime.send_replace(true);
        view.subscriber = None;
        view.review = None;
        view.pending_launch_review = None;
        view.launch_review = None;
        if open && view.shutdown == Shutdown::Open {
            view.lifetime = watch::channel(false).0;
            view.cleanup_pending = view.uncertain.is_none() && *self.active.borrow() != 0;
        }
        view.chat.take().map(|chat| chat.id)
    }

    pub(super) fn observe(
        &self,
        subscriber: Channel<ServiceObservation>,
    ) -> Result<ServiceObservation, String> {
        let _ordered = self.observation_delivery();
        let mut view = self.view();
        if *view.lifetime.borrow() {
            return Err("The local inference view is no longer available.".into());
        }
        view.subscriber = Some(subscriber);
        Ok(view.observation())
    }

    pub(super) fn status(&self) -> ServiceObservation {
        self.view().observation()
    }

    pub(super) fn cleanup_state(&self) -> (bool, bool) {
        let view = self.view();
        let restart_required = view.uncertain.is_some();
        (restart_required, !restart_required && view.cleanup_pending)
    }

    pub(super) fn publish_progress(&self, snapshot: Snapshot) {
        if terminal(snapshot.0.phase) {
            // Final receipts belong to the Activity that owns the permit.
            return;
        }
        let _ordered = self.observation_delivery();
        let delivery = {
            let mut view = self.view();
            if view.uncertain.is_some() || !view.remember_snapshot(snapshot) {
                return;
            }
            if view.cleanup_pending {
                return;
            }
            view.delivery()
        };
        if let Some((channel, event)) = delivery {
            // Delivery errors do not own or change the worker or view lifetime.
            let _ = channel.send(event);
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

    pub(super) fn cancel_chat(
        &self,
        id: &str,
        cancel_owned: impl FnOnce(&str) -> CancelOutcome,
    ) -> CancelOutcome {
        let owns = self.view().chat.as_ref().is_some_and(|chat| chat.id == id);
        if !owns {
            return CancelOutcome::NotActive;
        }

        // The engine also requires this exact ID. Do not nest the view
        // lock with the engine slot lock or let a late A clear a new B.
        let outcome = cancel_owned(id);
        if outcome != CancelOutcome::StopRequested {
            self.finish_chat(id);
        }
        // A claimed stream's task (or view teardown) still owns the ID
        // until its terminal. A retry must not pretend it is inactive
        // just because the first acknowledgement may have been lost.
        outcome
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
        let _ordered = self.observation_delivery();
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
            completion: None,
        })
    }

    pub(super) fn begin_exit(&self) -> (Exit, Option<String>) {
        let _ordered = self.observation_delivery();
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
    completion: Option<Snapshot>,
}
impl Activity {
    // Supply a terminal only after the exact service's cleanup is known.
    // Drop restores admission and records this owner's result together.
    pub(super) fn complete(mut self, receipt: Option<Snapshot>) {
        self.completion = receipt.filter(|value| terminal(value.0.phase));
    }

    pub(super) fn protect_uncertain(mut self, terminal: Option<Snapshot>) {
        let _ordered = self.hub.observation_delivery();
        let delivery = {
            let mut view = self.hub.view();
            if view.uncertain.is_some() {
                return;
            }
            let Some(permit) = self.permit.take() else {
                return;
            };
            // Bind any displayed process failure to this Activity alone.
            // An absent terminal (e.g. a tuning cleanup lock) must not
            // attach a previous interactive service's Ready or Failed state.
            view.last = terminal;
            view.uncertain = Some(permit);
            view.cleanup_pending = false;
            view.delivery()
        };
        if let Some((channel, event)) = delivery {
            let _ = channel.send(event);
        }
    }
}
impl Drop for Activity {
    fn drop(&mut self) {
        let _ordered = self.hub.observation_delivery();
        let delivery = {
            let mut view = self.hub.view();
            drop(self.permit.take());
            let mut idle = false;
            self.hub.active.send_modify(|count| {
                *count -= 1;
                idle = *count == 0;
            });
            if !idle || view.uncertain.is_some() {
                return;
            }
            let receipt = self.completion.take();
            if view.cleanup_pending {
                // An unrelated benchmark/verification owner has no previous
                // service to adopt after reload; settle that view with null.
                view.cleanup_pending = false;
                view.last = receipt;
            } else if !receipt.is_some_and(|value| view.remember_snapshot(value)) {
                return;
            }
            view.delivery()
        };
        if let Some((channel, event)) = delivery {
            let _ = channel.send(event);
        }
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

    fn service_channel(items: &Arc<Mutex<Vec<String>>>) -> Channel<ServiceObservation> {
        use tauri::ipc::InvokeResponseBody;
        let items = items.clone();
        Channel::new(move |body| {
            let InvokeResponseBody::Json(json) = body else {
                panic!("receipt must be typed JSON")
            };
            items.lock().unwrap().push(json);
            Ok(())
        })
    }

    fn service_snapshot(revision: u64, phase: service::Phase) -> Snapshot {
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

    #[test]
    fn final_service_observation_only_arrives_with_workbench_admission_restored() {
        #[derive(serde::Deserialize)]
        struct ObservedPhase {
            phase: String,
        }

        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let (_ticket, activity) = hub.activity(&gate).unwrap();
        let observations = Arc::new(Mutex::new(Vec::new()));
        let captured = observations.clone();
        let observing_gate = gate.clone();
        hub.observe(Channel::new(move |body| {
            let receipt = body.deserialize::<ObservedPhase>().unwrap();
            captured
                .lock()
                .unwrap()
                .push((receipt.phase, observing_gate.available_permits()));
            Ok(())
        }))
        .unwrap();
        hub.publish_progress(service_snapshot(1, service::Phase::Ready));
        // Nothing on the progress path may advertise a final receipt.
        hub.publish_progress(service_snapshot(2, service::Phase::Stopped));
        assert!(matches!(
            hub.status(),
            ServiceObservation::Current(Some(value)) if value.0.phase == service::Phase::Ready
        ));
        activity.complete(Some(service_snapshot(2, service::Phase::Stopped)));
        assert_eq!(
            *observations.lock().unwrap(),
            [("ready".into(), 0), ("stopped".into(), 1)]
        );

        let (_, next) = hub.activity(&gate).unwrap();
        let mut next_receipt = service_snapshot(1, service::Phase::Starting);
        Arc::get_mut(&mut next_receipt.0).unwrap().id = "next-service".into();
        hub.publish_progress(next_receipt);
        hub.publish_progress(service_snapshot(3, service::Phase::Failed));
        assert!(matches!(
            hub.status(),
            ServiceObservation::Current(Some(value)) if value.0.id == "next-service"
        ));
        drop(next);
    }

    #[test]
    fn healthy_or_uncounted_cold_view_has_no_pending_cleanup() {
        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        assert_eq!(hub.cleanup_state(), (false, false));
        assert!(matches!(hub.status(), ServiceObservation::Current(None)));
        let outside = gate.clone().try_acquire_owned().unwrap();
        hub.replace_view(true);
        assert_eq!(hub.cleanup_state(), (false, false));
        assert!(matches!(hub.status(), ServiceObservation::Current(None)));
        drop(outside);
    }

    #[test]
    fn reload_drops_old_ready_without_a_matching_terminal_after_releasing_permit() {
        use tauri::ipc::InvokeResponseBody;
        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let (revoked, active) = hub.activity(&gate).unwrap();
        hub.publish_progress(service_snapshot(1, service::Phase::Ready));
        hub.replace_view(true);
        assert!(revoked.ensure_open().is_err());
        assert!(hub.activity(&gate).is_err());
        assert_eq!(hub.cleanup_state(), (false, true));
        let observed = Arc::new(Mutex::new(Vec::new()));
        let weak_hub = Arc::downgrade(&hub);
        let copied_gate = gate.clone();
        let callback_receipts = observed.clone();
        let subscriber = Channel::new(move |wire| {
            assert_eq!(
                copied_gate.available_permits(),
                1,
                "signal follows actual release"
            );
            assert_eq!(weak_hub.upgrade().unwrap().cleanup_state(), (false, false));
            let InvokeResponseBody::Json(json) = wire else {
                panic!("expected the ordinary null JSON receipt");
            };
            callback_receipts.lock().unwrap().push(json);
            Ok(())
        });
        let pending = hub.observe(subscriber).unwrap();
        assert!(matches!(pending, ServiceObservation::CleanupPending { .. }));
        let pending_wire = Arc::new(Mutex::new(Vec::new()));
        service_channel(&pending_wire).send(pending).unwrap();
        assert_eq!(
            *pending_wire.lock().unwrap(),
            [r#"{"kind":"cleanupPending","snapshot":null}"#]
        );
        hub.publish_progress(service_snapshot(2, service::Phase::Stopping));
        assert!(observed.lock().unwrap().is_empty());
        assert!(matches!(
            hub.status(),
            ServiceObservation::CleanupPending { .. }
        ));
        drop(active);
        assert_eq!(*observed.lock().unwrap(), ["null"]);
        assert!(matches!(hub.status(), ServiceObservation::Current(None)));
    }

    #[test]
    fn reload_preserves_only_the_terminal_completed_by_the_exact_activity() {
        for complete_before_reload in [false, true] {
            let hub = Arc::new(Hub::default());
            let gate = Arc::new(Semaphore::new(1));
            let (_, active) = hub.activity(&gate).unwrap();
            hub.publish_progress(service_snapshot(1, service::Phase::Stopping));
            let receipt = service_snapshot(2, service::Phase::Failed);
            if complete_before_reload {
                active.complete(Some(receipt));
                hub.replace_view(true);
            } else {
                hub.replace_view(true);
                assert!(matches!(
                    hub.status(),
                    ServiceObservation::CleanupPending { .. }
                ));
                active.complete(Some(receipt));
            }
            // A return after completion cannot depend on a missed notification.
            let channel = Arc::new(Mutex::new(Vec::new()));
            assert!(matches!(
                hub.observe(service_channel(&channel)).unwrap(),
                ServiceObservation::Current(Some(snapshot))
                    if snapshot.0.revision == 2 && snapshot.0.phase == service::Phase::Failed
            ));
            assert!(channel.lock().unwrap().is_empty());
            assert_eq!(hub.cleanup_state(), (false, false));
            assert_eq!(gate.available_permits(), 1);

            // An unrelated successor's cleanup never adopts that receipt.
            let (_, another) = hub.activity(&gate).unwrap();
            hub.replace_view(true);
            let fresh = Arc::new(Mutex::new(Vec::new()));
            assert!(matches!(
                hub.observe(service_channel(&fresh)).unwrap(),
                ServiceObservation::CleanupPending { .. }
            ));
            another.complete(None);
            assert!(matches!(hub.status(), ServiceObservation::Current(None)));
            assert_eq!(*fresh.lock().unwrap(), ["null"]);
            assert!(channel.lock().unwrap().is_empty());
        }
    }

    #[test]
    fn repeated_reload_delivers_one_restart_only_to_the_current_observer() {
        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let (_, active) = hub.activity(&gate).unwrap();
        let first = Arc::new(Mutex::new(Vec::new()));
        let second = Arc::new(Mutex::new(Vec::new()));
        let current = Arc::new(Mutex::new(Vec::new()));
        hub.observe(service_channel(&first)).unwrap();
        hub.replace_view(true);
        assert!(matches!(
            hub.observe(service_channel(&second)).unwrap(),
            ServiceObservation::CleanupPending { .. }
        ));
        hub.replace_view(false);
        hub.replace_view(true);
        assert!(matches!(
            hub.observe(service_channel(&current)).unwrap(),
            ServiceObservation::CleanupPending { .. }
        ));
        assert_eq!(hub.cleanup_state(), (false, true));
        active.protect_uncertain(None);
        for retired in [&first, &second] {
            assert!(retired.lock().unwrap().is_empty());
        }
        assert_eq!(
            *current.lock().unwrap(),
            [r#"{"kind":"restartRequired","snapshot":null}"#],
        );
        assert_eq!(hub.cleanup_state(), (true, false));
        assert_eq!(gate.available_permits(), 0);
        hub.replace_view(true);
        assert_eq!(hub.cleanup_state(), (true, false));
        assert!(matches!(
            hub.status(),
            ServiceObservation::RestartRequired { snapshot: None, .. }
        ));
        hub.publish_progress(service_snapshot(3, service::Phase::Stopped));
        assert_eq!(current.lock().unwrap().len(), 1);
        assert_eq!(gate.available_permits(), 0);
    }

    #[test]
    fn uncertain_cleanup_latches_real_mutation_gate_only_until_exit() {
        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let channel = Arc::new(Mutex::new(Vec::new()));
        assert!(matches!(
            hub.observe(service_channel(&channel)).unwrap(),
            ServiceObservation::Current(None)
        ));
        let (_, active) = hub.activity(&gate).unwrap();
        active.protect_uncertain(None);
        assert_eq!(
            *channel.lock().unwrap(),
            [r#"{"kind":"restartRequired","snapshot":null}"#]
        );
        assert!(matches!(
            hub.status(),
            ServiceObservation::RestartRequired { snapshot: None, .. }
        ));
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
    fn uncertain_terminal_is_published_once_and_cannot_be_replaced_or_regressed() {
        use tauri::ipc::InvokeResponseBody;
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Restart {
            kind: String,
            snapshot: Terminal,
        }
        #[derive(serde::Deserialize)]
        struct Terminal {
            id: String,
            revision: u64,
            phase: String,
        }

        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let original = Arc::new(Mutex::new(Vec::new()));
        hub.observe(service_channel(&original)).unwrap();
        let (_, activity) = hub.activity(&gate).unwrap();
        hub.publish_progress(service_snapshot(1, service::Phase::Ready));
        activity.protect_uncertain(Some(service_snapshot(2, service::Phase::Failed)));
        for late in [1, 3] {
            hub.publish_progress(service_snapshot(late, service::Phase::Stopped));
        }
        let mut unrelated = service_snapshot(1, service::Phase::Starting);
        Arc::get_mut(&mut unrelated.0).unwrap().id = "other-id".into();
        hub.publish_progress(unrelated);
        {
            let saved = original.lock().unwrap();
            assert_eq!(saved.len(), 2, "no ordinary failed or late event");
            assert!(saved[0].contains(r#""phase":"ready""#));
            let observed = InvokeResponseBody::Json(saved[1].clone())
                .deserialize::<Restart>()
                .unwrap();
            assert_eq!(observed.kind, "restartRequired");
            assert_eq!(observed.snapshot.id, "owned-id");
            assert_eq!(observed.snapshot.revision, 2);
            assert_eq!(observed.snapshot.phase, "failed");
        }
        let check = |receipt| {
            let ServiceObservation::RestartRequired {
                snapshot: Some(snapshot),
                ..
            } = receipt
            else {
                panic!("the native latch must be visible with its terminal receipt")
            };
            assert_eq!(snapshot.0.id, "owned-id");
            assert_eq!(snapshot.0.revision, 2);
            assert_eq!(snapshot.0.phase, service::Phase::Failed);
        };
        check(hub.status());
        hub.replace_view(true);
        let replacement = Arc::new(Mutex::new(Vec::new()));
        check(hub.observe(service_channel(&replacement)).unwrap());
        hub.publish_progress(service_snapshot(4, service::Phase::Ready));
        check(hub.status());
        assert!(replacement.lock().unwrap().is_empty());
        assert_eq!(original.lock().unwrap().len(), 2);
        assert_eq!(gate.available_permits(), 0);
    }

    #[test]
    fn uncertainty_without_its_own_terminal_cannot_adopt_a_previous_service_receipt() {
        for historical in [service::Phase::Ready, service::Phase::Failed] {
            let hub = Arc::new(Hub::default());
            let gate = Arc::new(Semaphore::new(1));
            let channel = Arc::new(Mutex::new(Vec::new()));
            let (_, completed) = hub.activity(&gate).unwrap();
            if terminal(historical) {
                completed.complete(Some(service_snapshot(5, historical)));
            } else {
                hub.publish_progress(service_snapshot(5, historical));
                drop(completed);
            }
            let (_, tuning) = hub.activity(&gate).unwrap();
            hub.observe(service_channel(&channel)).unwrap();
            tuning.protect_uncertain(None);
            assert_eq!(
                *channel.lock().unwrap(),
                [r#"{"kind":"restartRequired","snapshot":null}"#],
            );
            assert!(matches!(
                hub.status(),
                ServiceObservation::RestartRequired { snapshot: None, .. }
            ));
        }
    }

    #[test]
    fn one_subscriber_replaces_observer_without_exposing_endpoint_or_regressing_status() {
        use tauri::ipc::InvokeResponseBody;
        let hub = Arc::new(Hub::default());
        let gate = Arc::new(Semaphore::new(1));
        let (_, activity) = hub.activity(&gate).unwrap();
        let first = Arc::new(Mutex::new(Vec::new()));
        let second = Arc::new(Mutex::new(Vec::new()));
        let readback = Arc::new(Mutex::new(Vec::new()));
        let empty = hub.observe(service_channel(&first)).unwrap();
        assert!(matches!(empty, ServiceObservation::Current(None)));
        service_channel(&readback).send(empty).unwrap();
        assert_eq!(*readback.lock().unwrap(), ["null"]);
        hub.publish_progress(service_snapshot(1, service::Phase::Starting));
        assert!(matches!(
            hub.observe(service_channel(&second)).unwrap(),
            ServiceObservation::Current(Some(snapshot)) if snapshot.0.revision == 1
        ));
        hub.publish_progress(service_snapshot(2, service::Phase::Ready));
        hub.publish_progress(service_snapshot(1, service::Phase::Starting));
        assert_eq!(first.lock().unwrap().len(), 1);
        {
            let saved = second.lock().unwrap();
            assert_eq!(saved.len(), 1);
            assert!(saved[0].contains(r#""phase":"ready""#));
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
        activity.complete(Some(service_snapshot(3, service::Phase::Failed)));
        assert!(second.lock().unwrap()[1].contains(r#""phase":"failed""#));
        assert!(!second.lock().unwrap()[1].contains("restartRequired"));
        hub.replace_view(true);
        hub.publish_progress(service_snapshot(4, service::Phase::Stopped));
        assert_eq!(second.lock().unwrap().len(), 2);
        assert!(matches!(
            hub.status(),
            ServiceObservation::Current(Some(snapshot)) if snapshot.0.phase == service::Phase::Failed
        ));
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
    fn cancel_accepts_an_exact_claimed_retry_without_releasing_stream_ownership() {
        let hub = Hub::default();
        let ticket = hub.ticket().unwrap();
        hub.register_chat(&ticket, "claimed").unwrap();
        let _stream = hub.claim_chat_stream("claimed").unwrap();
        for _ in 0..2 {
            assert_eq!(
                hub.cancel_chat("claimed", |id| {
                    assert_eq!(id, "claimed");
                    CancelOutcome::StopRequested
                }),
                CancelOutcome::StopRequested
            );
            assert!(hub.claim_chat_stream("claimed").is_err());
        }

        assert!(hub.finish_chat("claimed"));
        assert_eq!(
            hub.cancel_chat("claimed", |_| panic!("finished request reached the engine")),
            CancelOutcome::NotActive
        );
    }

    #[test]
    fn released_or_expired_chat_keeps_no_record_even_after_hub_dispatch() {
        for (id, result) in [
            ("unclaimed", CancelOutcome::ReleasedBeforeStream),
            ("expired", CancelOutcome::NotActive),
        ] {
            let hub = Hub::default();
            hub.register_chat(&hub.ticket().unwrap(), id).unwrap();
            let _dispatch = hub.claim_chat_stream(id).unwrap();
            assert_eq!(hub.cancel_chat(id, |_| result), result);
            assert!(hub.claim_chat_stream(id).is_err());
            assert_eq!(hub.replace_view(true), None);
            hub.register_chat(&hub.ticket().unwrap(), "successor")
                .unwrap();
            assert_eq!(
                hub.cancel_chat(id, |_| panic!("stale request reached the engine")),
                CancelOutcome::NotActive
            );
            assert!(hub.claim_chat_stream("successor").is_ok());
        }
    }

    #[test]
    fn old_release_cannot_clear_a_new_view_while_the_engine_is_canceling() {
        let hub = Hub::default();
        hub.register_chat(&hub.ticket().unwrap(), "old").unwrap();
        let outcome = hub.cancel_chat("old", |id| {
            drop(
                hub.view
                    .try_lock()
                    .expect("held the view across engine cancel"),
            );
            assert_eq!(hub.replace_view(true).as_deref(), Some(id));
            hub.register_chat(&hub.ticket().unwrap(), "current")
                .unwrap();
            CancelOutcome::ReleasedBeforeStream
        });
        assert_eq!(outcome, CancelOutcome::ReleasedBeforeStream);
        assert_eq!(
            hub.cancel_chat("old", |_| panic!("retired request reached the engine")),
            CancelOutcome::NotActive
        );
        assert!(hub.claim_chat_stream("current").is_ok());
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
