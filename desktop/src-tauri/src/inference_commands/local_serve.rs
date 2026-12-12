//! One explicit, local-window review promotes one already-ready, app-owned
//! worker. The WebView chooses a port, never an address, path, upstream or key.
use super::{InferenceCommands, Workbench};
use rusty_stack_desktop_engine::local_serve::LocalServeProtocols;
use serde::Serialize;
use tauri::State;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Offer {
    protocols: LocalServeProtocols,
    session_id: String,
    service_id: String,
    model_id: String,
    port: u16,
}
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Status {
    protocols: LocalServeProtocols,
    session_id: String,
    service_id: String,
    port: u16,
    phase: &'static str,
    can_reveal_key: bool,
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux {
    use super::*;
    use crate::inference_commands::{service, ViewTicket};
    use rusty_stack_desktop_engine::{
        local_serve::{
            LocalServe, LocalServeError, LocalServePhase, LocalServeReview, LocalServeStatus,
        },
        Host,
    };
    use std::{
        sync::{Arc, Mutex, MutexGuard, OnceLock},
        time::{Duration, Instant},
    };
    use tokio::sync::watch;

    const TTL: Duration = Duration::from_secs(180);
    struct Review<T> {
        protocols: LocalServeProtocols,
        id: String,
        service_id: String,
        port: u16,
        scope: watch::Receiver<bool>,
        at: Instant,
        plan: T,
    }
    struct Owner {
        protocols: LocalServeProtocols,
        id: String,
        service_id: String,
        port: u16,
        scope: watch::Receiver<bool>,
        revoke: watch::Sender<bool>,
        opening: bool,
    }
    struct StateMachine<T> {
        review: Option<Review<T>>,
        owner: Option<Owner>,
        declined: Option<Owner>,
    }
    impl<T> Default for StateMachine<T> {
        fn default() -> Self {
            Self {
                review: None,
                owner: None,
                declined: None,
            }
        }
    }
    impl<T> StateMachine<T> {
        fn offer(&mut self, view: &ViewTicket, review: Review<T>) -> Result<(), String> {
            if *view.closed.borrow() || !review.scope.same_channel(&view.closed) {
                return Err("reviewRequired".into());
            }
            self.review = Some(review);
            Ok(())
        }
        fn discard(&mut self, id: &str, view: &ViewTicket) -> bool {
            if !*view.closed.borrow()
                && self
                    .review
                    .as_ref()
                    .is_some_and(|r| r.id == id && r.scope.same_channel(&view.closed))
            {
                self.review = None;
                return true;
            }
            false
        }
        fn retire(&mut self) {
            if self.review.as_ref().is_some_and(|r| *r.scope.borrow()) {
                self.review = None;
            }
            if self.declined.as_ref().is_some_and(|r| *r.scope.borrow()) {
                self.declined = None;
            }
            if let Some(owner) = self.owner.as_ref().filter(|o| *o.scope.borrow()) {
                owner.revoke.send_replace(true);
            }
        }
        fn admit(
            &mut self,
            id: &str,
            view: &ViewTicket,
            retired: Option<&str>,
        ) -> Result<(T, watch::Receiver<bool>), String> {
            if *view.closed.borrow()
                || !self.review.as_ref().is_some_and(|r| {
                    r.id == id && r.scope.same_channel(&view.closed) && r.at.elapsed() < TTL
                })
            {
                return Err("reviewRequired".into());
            }
            if self
                .owner
                .as_ref()
                .is_some_and(|o| o.opening || Some(o.id.as_str()) != retired)
            {
                return Err("busy".into());
            }
            let r = self.review.take().ok_or("reviewRequired")?;
            let (revoke, receiver) = watch::channel(false);
            self.declined = None;
            self.owner = Some(Owner {
                protocols: r.protocols,
                id: r.id,
                service_id: r.service_id,
                port: r.port,
                scope: r.scope,
                revoke,
                opening: true,
            });
            Ok((r.plan, receiver))
        }
        fn finish(&mut self, id: &str, opened: bool) {
            if let Some(o) = self.owner.as_mut().filter(|o| o.id == id && o.opening) {
                if opened {
                    o.opening = false
                } else {
                    // An engine refusal never publishes the requested session or stops the original worker.
                    // Preserve this exact negative acknowledgement without retaining a key or a plan.
                    self.declined = self.owner.take();
                }
            }
        }
        fn may_reveal(&self, id: &str, view: &ViewTicket) -> bool {
            !*view.closed.borrow()
                && self.owner.as_ref().is_some_and(|o| {
                    o.id == id && !*o.revoke.borrow() && o.scope.same_channel(&view.closed)
                })
        }
        fn stop_opening(&mut self, id: &str, view: &ViewTicket) -> Option<Status> {
            let o = self.owner.as_ref().filter(|o| {
                o.id == id
                    && o.opening
                    && !*view.closed.borrow()
                    && o.scope.same_channel(&view.closed)
            })?;
            o.revoke.send_replace(true);
            Some(o.interim())
        }
        fn render(&self, value: Option<LocalServeStatus>, view: &ViewTicket) -> Option<Status> {
            if let Some(o) = self.owner.as_ref().filter(|o| {
                o.opening
                    && !*view.closed.borrow()
                    && o.scope.same_channel(&view.closed)
                    && value.as_ref().is_none_or(|raw| raw.session_id != o.id)
            }) {
                return Some(o.interim());
            }
            if let Some(refused) = self.declined.as_ref().filter(|r| {
                r.scope.same_channel(&view.closed)
                    && !*view.closed.borrow()
                    && self.owner.is_none()
                    && value.as_ref().is_none_or(|raw| {
                        raw.phase == LocalServePhase::Stopped && raw.session_id != r.id
                    })
            }) {
                return Some(Status {
                    protocols: refused.protocols,
                    session_id: refused.id.clone(),
                    service_id: refused.service_id.clone(),
                    port: refused.port,
                    phase: "notStarted",
                    can_reveal_key: false,
                });
            }
            value.map(|s| {
                let phase = match s.phase {
                    LocalServePhase::Serving => "serving",
                    LocalServePhase::Stopping => "stopping",
                    LocalServePhase::Settling => "settling",
                    LocalServePhase::Stopped => "stopped",
                    LocalServePhase::CleanupUnconfirmed => "cleanupUnconfirmed",
                };
                Status {
                    protocols: s.protocols,
                    can_reveal_key: s.can_reveal_key && self.may_reveal(&s.session_id, view),
                    phase,
                    session_id: s.session_id,
                    service_id: s.service_id,
                    port: s.port,
                }
            })
        }
    }
    impl Owner {
        fn interim(&self) -> Status {
            Status {
                protocols: self.protocols,
                session_id: self.id.clone(),
                service_id: self.service_id.clone(),
                port: self.port,
                phase: if *self.revoke.borrow() {
                    "stopping"
                } else {
                    "starting"
                },
                can_reveal_key: false,
            }
        }
    }
    #[derive(Default)]
    pub(crate) struct Controller {
        engine: OnceLock<Arc<LocalServe>>,
        state: Mutex<StateMachine<LocalServeReview>>,
    }
    impl Controller {
        fn lock(&self) -> MutexGuard<'_, StateMachine<LocalServeReview>> {
            self.state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }
        pub(in crate::inference_commands) fn retire(&self) {
            self.lock().retire();
        }
    }
    fn code(e: LocalServeError) -> String {
        e.code().into()
    }
    fn view(w: &Workbench, i: &InferenceCommands) -> Result<ViewTicket, String> {
        if w.host != Host::Linux {
            return Err("unsupported".into());
        }
        i.hub.ticket().map_err(|_| "unavailable".into())
    }
    pub(super) fn review(
        service_id: String,
        port: u16,
        protocols: LocalServeProtocols,
        w: &Workbench,
        i: &InferenceCommands,
    ) -> Result<Offer, String> {
        let view = view(w, i)?;
        if port < 1024 {
            return Err("invalidPort".into());
        }
        if i.hub.cleanup_state() != (false, false) {
            return Err("busy".into());
        }
        let services = i.services.get().ok_or("notReady")?.clone();
        let c = &i.local_serve;
        let engine = c
            .engine
            .get_or_init(|| Arc::new(LocalServe::new(Arc::new(i.chats.clone()), services)));
        let plan = engine
            .review_with_protocols(&service_id, port, protocols)
            .map_err(code)?;
        let model_id = plan.fingerprint().model_id.clone();
        let session_id = service::InferenceServices::new_review_id().map_err(|_| "unavailable")?;
        c.lock().offer(
            &view,
            Review {
                protocols,
                id: session_id.clone(),
                service_id: service_id.clone(),
                port,
                scope: view.closed.clone(),
                at: Instant::now(),
                plan,
            },
        )?;
        Ok(Offer {
            protocols,
            session_id,
            service_id,
            model_id,
            port,
        })
    }
    pub(super) fn discard(id: &str, w: &Workbench, i: &InferenceCommands) -> Result<bool, String> {
        let view = view(w, i)?;
        Ok(i.local_serve.lock().discard(id, &view))
    }
    pub(super) async fn start(
        id: String,
        confirmed: bool,
        w: &Workbench,
        i: &InferenceCommands,
    ) -> Result<Status, String> {
        let ticket = view(w, i)?;
        if !confirmed {
            return Err("reviewRequired".into());
        }
        if i.hub.cleanup_state() != (false, false) {
            return Err("busy".into());
        }
        let c = i.local_serve.clone();
        let engine = c.engine.get().ok_or("reviewRequired")?.clone();
        let last = engine.status();
        let retired = last
            .as_ref()
            .filter(|s| s.phase == LocalServePhase::Stopped)
            .map(|s| s.session_id.as_str());
        let (plan, revoke) = c.lock().admit(&id, &ticket, retired)?;
        // Dropped IPC responses never release a listener or undo native custody.
        // View revocation and explicit Stop both signal the same owned scope.
        tauri::async_runtime::spawn(async move {
            let attempt = engine.start(&id, plan, revoke).await;
            let mut state = c.lock();
            state.finish(&id, attempt.is_ok());
            let raw = attempt.map_err(code)?;
            state
                .render(Some(raw), &ticket)
                .ok_or_else(|| "unavailable".into())
        })
        .await
        .map_err(|_| "unavailable".to_owned())?
    }
    pub(super) fn status(w: &Workbench, i: &InferenceCommands) -> Result<Option<Status>, String> {
        let view = view(w, i)?;
        let c = &i.local_serve;
        let native = c.engine.get().and_then(|e| e.status());
        Ok(c.lock().render(native, &view))
    }
    pub(super) fn reveal(id: &str, w: &Workbench, i: &InferenceCommands) -> Result<String, String> {
        let view = view(w, i)?;
        let c = &i.local_serve;
        let state = c.lock();
        if !state.may_reveal(id, &view) {
            return Err("keyUnavailable".into());
        }
        let key = c
            .engine
            .get()
            .ok_or("keyUnavailable")?
            .reveal_key(id)
            .map_err(code)?;
        if *view.closed.borrow() {
            return Err("keyUnavailable".into());
        }
        Ok(key)
    }
    pub(super) fn stop(id: &str, w: &Workbench, i: &InferenceCommands) -> Result<Status, String> {
        let ticket = view(w, i)?;
        let c = &i.local_serve;
        let mut state = c.lock();
        if state.discard(id, &ticket) {
            return Err("canceledBeforeStart".into());
        }
        if let Some(waiting) = state.stop_opening(id, &ticket) {
            return Ok(waiting);
        }
        let engine = c.engine.get().ok_or("staleSession")?;
        let raw = engine.stop(id).map_err(code)?;
        state
            .render(Some(raw), &ticket)
            .ok_or_else(|| "staleSession".into())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        fn view_ticket() -> (watch::Sender<bool>, ViewTicket) {
            let (tx, closed) = watch::channel(false);
            (tx, ViewTicket { closed })
        }
        fn offer(state: &mut StateMachine<u8>, v: &ViewTicket, id: &str, age: u64) {
            state
                .offer(
                    v,
                    Review {
                        protocols: LocalServeProtocols::Messages,
                        id: id.into(),
                        service_id: "selected-worker".into(),
                        port: 8080,
                        scope: v.closed.clone(),
                        at: Instant::now() - Duration::from_secs(age),
                        plan: 7,
                    },
                )
                .unwrap();
        }
        #[test]
        fn canceled_expired_wrong_view_and_replayed_reviews_cannot_promote() {
            let (_l, v) = view_ticket();
            let (_other, w) = view_ticket();
            let mut s = StateMachine::default();
            offer(&mut s, &v, "old", 0);
            offer(&mut s, &v, "new", 0);
            assert!(!s.discard("old", &v));
            assert!(!s.discard("new", &w));
            assert!(s.admit("old", &v, None).is_err());
            assert!(s.admit("new", &w, None).is_err());
            assert!(s.discard("new", &v));
            assert!(s.admit("new", &v, None).is_err());
            offer(&mut s, &v, "expired", 180);
            assert!(s.admit("expired", &v, None).is_err());
            offer(&mut s, &v, "accepted", 0);
            let (p, rx) = s.admit("accepted", &v, None).unwrap();
            assert_eq!(p, 7);
            assert!(!*rx.borrow());
            assert!(s.admit("accepted", &v, None).is_err());
        }
        #[test]
        fn lost_reply_and_stop_before_bound_preserve_exact_identity_and_no_secret() {
            let (_l, v) = view_ticket();
            let (_ol, w) = view_ticket();
            let mut s = StateMachine::default();
            offer(&mut s, &v, "session", 0);
            let (_, rx) = s.admit("session", &v, None).unwrap();
            let pending = s.render(None, &v).unwrap();
            assert_eq!(pending.phase, "starting");
            assert!(!pending.can_reveal_key);
            assert!(s.stop_opening("other", &v).is_none());
            assert!(s.stop_opening("session", &w).is_none());
            assert_eq!(s.stop_opening("session", &v).unwrap().phase, "stopping");
            assert!(*rx.borrow());
            s.finish("session", false);
            let not_started = s.render(None, &v).unwrap();
            assert_eq!(
                (
                    not_started.phase,
                    not_started.session_id.as_str(),
                    not_started.can_reveal_key
                ),
                ("notStarted", "session", false)
            );
            assert!(s.render(None, &w).is_none());
            assert!(!s.may_reveal("session", &v));
            offer(&mut s, &v, "fresh", 0);
            assert!(s.admit("fresh", &v, None).is_ok());
            assert_eq!(s.render(None, &v).unwrap().phase, "starting");
        }
        #[test]
        fn reopened_view_recovers_only_a_published_worker_not_a_tentative_open() {
            let (first, old) = view_ticket();
            let (_second, new) = view_ticket();
            let mut s = StateMachine::default();
            offer(&mut s, &old, "promoting", 0);
            let (_, closing) = s.admit("promoting", &old, None).unwrap();
            assert_eq!(s.render(None, &old).unwrap().phase, "starting");
            first.send_replace(true);
            s.retire();
            assert!(*closing.borrow());
            assert!(s.render(None, &old).is_none());
            assert!(s.render(None, &new).is_none());
            assert!(s.stop_opening("promoting", &new).is_none());
            let closing_native = LocalServeStatus {
                protocols: LocalServeProtocols::ChatCompletions,
                session_id: "promoting".into(),
                service_id: "selected-worker".into(),
                port: 8080,
                phase: LocalServePhase::Settling,
                can_reveal_key: false,
            };
            let held = s.render(Some(closing_native), &new).unwrap();
            assert_eq!(held.protocols, LocalServeProtocols::ChatCompletions);
            assert_eq!(
                (held.phase, held.session_id.as_str(), held.can_reveal_key),
                ("settling", "promoting", false)
            );
            s.finish("promoting", false);
            assert!(s.render(None, &new).is_none());
        }
        #[test]
        fn revoked_owner_cannot_reveal_and_replacement_requires_exact_native_terminal() {
            let (l, v) = view_ticket();
            let (_ll, next) = view_ticket();
            let mut s = StateMachine::default();
            offer(&mut s, &v, "one", 0);
            let (_, rx) = s.admit("one", &v, None).unwrap();
            s.finish("one", true);
            assert!(s.may_reveal("one", &v));
            assert!(!s.may_reveal("one", &next));
            l.send_replace(true);
            s.retire();
            assert!(*rx.borrow());
            assert!(!s.may_reveal("one", &v));
            offer(&mut s, &next, "two", 0);
            assert!(s.admit("two", &next, None).is_err());
            assert!(s.admit("two", &next, Some("other")).is_err());
            let (_, child) = s.admit("two", &next, Some("one")).unwrap();
            assert!(!*child.borrow());
            assert!(!s.may_reveal("one", &next));
        }
    }
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use linux::Controller;

#[tauri::command]
pub(crate) fn local_serve_review(
    service_id: String,
    port: u16,
    protocols: Option<LocalServeProtocols>,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Offer, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::review(
            service_id,
            port,
            protocols.unwrap_or_default(),
            &workbench,
            &inference,
        )
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (service_id, port, protocols, workbench, inference);
        Err("unsupported".into())
    }
}
#[tauri::command]
pub(crate) async fn local_serve_start(
    session_id: String,
    confirmed: bool,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Status, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::start(session_id, confirmed, &workbench, &inference).await
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (session_id, confirmed, workbench, inference);
        Err("unsupported".into())
    }
}
#[tauri::command]
pub(crate) fn local_serve_status(
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Option<Status>, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::status(&workbench, &inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (workbench, inference);
        Err("unsupported".into())
    }
}
#[tauri::command]
pub(crate) fn local_serve_reveal(
    session_id: String,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<String, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::reveal(&session_id, &workbench, &inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (session_id, workbench, inference);
        Err("unsupported".into())
    }
}
#[tauri::command]
pub(crate) async fn local_serve_stop(
    session_id: String,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<Status, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::stop(&session_id, &workbench, &inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (session_id, workbench, inference);
        Err("unsupported".into())
    }
}
#[tauri::command]
pub(crate) fn local_serve_discard(
    session_id: String,
    workbench: State<'_, Workbench>,
    inference: State<'_, InferenceCommands>,
) -> Result<bool, String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        linux::discard(&session_id, &workbench, &inference)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (session_id, workbench, inference);
        Err("unsupported".into())
    }
}
