//! One-use, expiring, current-view reviews for explicit app-owned setup.
//! Each operation has its own Controller<T>; no file or path authority crosses operations.
use super::{service, ViewTicket};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};
use tokio::sync::watch;
const REVIEW_LIFETIME: Duration = Duration::from_secs(600);
struct Review<T> {
    id: String,
    view: watch::Receiver<bool>,
    issued: Instant,
    stopped_before_apply: bool,
    target: Option<T>,
}
struct Running {
    id: String,
    view: watch::Receiver<bool>,
    cancel: Arc<AtomicBool>,
}
struct Slot<T> {
    review: Option<Review<T>>,
    running: Option<Running>,
}
pub(super) struct Controller<T>(Mutex<Slot<T>>);
impl<T> Default for Controller<T> {
    fn default() -> Self {
        Self(Mutex::new(Slot {
            review: None,
            running: None,
        }))
    }
}
impl<T> Controller<T> {
    fn lock(&self) -> MutexGuard<'_, Slot<T>> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    pub(super) fn begin(&self, ticket: &ViewTicket) -> Result<String, String> {
        let mut slot = self.lock();
        ticket.ensure_open()?;
        if slot.running.is_some() {
            return Err("Wait for the current reviewed setup operation to finish.".into());
        }
        let id = service::InferenceServices::new_review_id()
            .map_err(|_| "Could not prepare this review.")?;
        slot.review = Some(Review {
            id: id.clone(),
            view: ticket.closed.clone(),
            issued: Instant::now(),
            stopped_before_apply: false,
            target: None,
        });
        Ok(id)
    }
    pub(super) fn complete(
        &self,
        ticket: &ViewTicket,
        id: &str,
        target: Option<T>,
    ) -> Result<(), String> {
        let mut slot = self.lock();
        ticket.ensure_open()?;
        let review = slot
            .review
            .as_mut()
            .filter(|r| {
                r.id == id && !r.stopped_before_apply && r.view.same_channel(&ticket.closed)
            })
            .ok_or("A newer install review replaced this one. Check this computer again.")?;
        review.target = target;
        Ok(())
    }
    pub(super) fn take(
        self: &Arc<Self>,
        ticket: &ViewTicket,
        id: &str,
    ) -> Result<Option<(Lease<T>, T)>, String> {
        let mut slot = self.lock();
        ticket.ensure_open()?;
        if slot.review.as_ref().is_some_and(|r| {
            r.id == id && r.stopped_before_apply && r.view.same_channel(&ticket.closed)
        }) {
            slot.review = None;
            return Ok(None);
        }
        let current = slot.review.as_ref().is_some_and(|r| {
            r.id == id
                && r.target.is_some()
                && r.view.same_channel(&ticket.closed)
                && r.issued.elapsed() <= REVIEW_LIFETIME
        });
        if !current || slot.running.is_some() {
            return Err(
                "This install review expired or changed. Check this computer again.".into(),
            );
        }
        let r = slot.review.take().expect("validated review");
        let cancel = Arc::new(AtomicBool::new(false));
        slot.running = Some(Running {
            id: r.id.clone(),
            view: r.view,
            cancel: cancel.clone(),
        });
        Ok(Some((
            Lease {
                owner: self.clone(),
                id: r.id,
                cancel,
            },
            r.target.expect("validated install destination"),
        )))
    }
    pub(super) fn retire_revoked(&self) {
        let mut slot = self.lock();
        if slot.review.as_ref().is_some_and(|r| *r.view.borrow()) {
            slot.review = None
        }
    }
    pub(super) fn discard(&self, ticket: &ViewTicket, id: &str) -> bool {
        let mut slot = self.lock();
        if ticket.ensure_open().is_ok()
            && slot
                .review
                .as_ref()
                .is_some_and(|r| r.id == id && r.view.same_channel(&ticket.closed))
        {
            slot.review = None;
            true
        } else {
            false
        }
    }
    pub(super) fn cancel(&self, ticket: &ViewTicket, id: &str) -> bool {
        let mut slot = self.lock();
        if ticket.ensure_open().is_err() {
            return false;
        }
        if let Some(job) = slot
            .running
            .as_ref()
            .filter(|r| r.id == id && r.view.same_channel(&ticket.closed))
        {
            job.cancel.store(true, Ordering::Release);
            return true;
        }
        if let Some(r) = slot
            .review
            .as_mut()
            .filter(|r| r.id == id && r.view.same_channel(&ticket.closed))
        {
            // Stop may overtake admission. Drop its anchor immediately and
            // keep only the exact canceled receipt until it is consumed.
            r.target = None;
            r.stopped_before_apply = true;
            return true;
        }
        false
    }
}
pub(super) struct Lease<T> {
    owner: Arc<Controller<T>>,
    id: String,
    pub(super) cancel: Arc<AtomicBool>,
}
impl<T> Drop for Lease<T> {
    fn drop(&mut self) {
        let mut slot = self.owner.lock();
        if slot.running.as_ref().is_some_and(|r| r.id == self.id) {
            slot.running = None
        }
    }
}
pub(super) struct CancelWhenDropped(pub(super) Arc<AtomicBool>);
impl Drop for CancelWhenDropped {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release)
    }
}
