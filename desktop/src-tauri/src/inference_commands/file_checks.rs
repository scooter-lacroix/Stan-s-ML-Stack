//! One explicit managed file check, bound to the caller's current view.
//! Its control channel has no filesystem, runtime, or model authority.
use super::{service, Channel, ViewTicket};
use serde::Serialize;
use std::{
    future::Future,
    sync::{Mutex, MutexGuard},
};
use tokio::sync::watch;

#[derive(Default)]
pub(super) struct FileChecks {
    active: Mutex<Option<Active>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Runtime,
    RuntimeDependencies,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    RocmDependencyPlan,
    Model,
}

pub(super) enum CheckFailure<E> {
    Busy,
    Closed,
    Start,
    Work(E),
}

struct Active {
    id: String,
    kind: Kind,
    view: watch::Receiver<bool>,
    stop: watch::Sender<bool>,
}

#[derive(Clone, Serialize)]
pub(crate) struct Started {
    id: String,
}

struct Lease<'a> {
    owner: &'a FileChecks,
    id: String,
}

impl FileChecks {
    fn lock(&self) -> MutexGuard<'_, Option<Active>> {
        self.active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn reserve<E>(
        &self,
        kind: Kind,
        ticket: &ViewTicket,
    ) -> Result<(Lease<'_>, watch::Receiver<bool>), CheckFailure<E>> {
        let mut active = self.lock();
        ticket.ensure_open().map_err(|_| CheckFailure::Closed)?;
        if active.is_some() {
            return Err(CheckFailure::Busy);
        }
        let id = service::InferenceServices::new_review_id().map_err(|_| CheckFailure::Start)?;
        let (stop, watch) = watch::channel(false);
        *active = Some(Active {
            id: id.clone(),
            kind,
            view: ticket.closed.clone(),
            stop,
        });
        Ok((Lease { owner: self, id }, watch))
    }

    pub(super) fn cancel(&self, kind: Kind, ticket: &ViewTicket, id: &str) -> bool {
        if ticket.ensure_open().is_err() {
            return false;
        }
        self.lock().as_ref().is_some_and(|active| {
            if active.kind != kind || active.id != id || !active.view.same_channel(&ticket.closed) {
                return false;
            }
            active.stop.send_replace(true);
            true
        })
    }

    pub(super) async fn run<T, E, F: Future<Output = Result<T, E>>>(
        &self,
        kind: Kind,
        mut ticket: ViewTicket,
        events: Channel<Started>,
        work: impl FnOnce(watch::Receiver<bool>) -> F,
    ) -> Result<T, CheckFailure<E>> {
        let (lease, stop) = self.reserve(kind, &ticket)?;
        events
            .send(Started {
                id: lease.id.clone(),
            })
            .map_err(|_| CheckFailure::Closed)?;
        let work = work(stop);
        tokio::pin!(work);
        tokio::select! {
            biased;
            _ = ticket.closed() => {
                lease.interrupt();
                let _ = work.await;
                Err(CheckFailure::Closed)
            }
            result = &mut work => result.map_err(CheckFailure::Work),
        }
    }
}

impl Lease<'_> {
    fn interrupt(&self) {
        if let Some(active) = self.owner.lock().as_ref().filter(|item| item.id == self.id) {
            active.stop.send_replace(true);
        }
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut active = self.owner.lock();
        if active.as_ref().is_some_and(|item| item.id == self.id) {
            if let Some(item) = active.take() {
                item.stop.send_replace(true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_original_view_and_exact_active_id_can_cancel() {
        let checks = FileChecks::default();
        let (lifetime, closed) = watch::channel(false);
        let original = ViewTicket { closed };
        let other = ViewTicket {
            closed: watch::channel(false).1,
        };
        let (lease, cancel) = checks.reserve::<()>(Kind::Model, &original).ok().unwrap();
        assert!(checks.reserve::<()>(Kind::Runtime, &original).is_err());
        assert!(!checks.cancel(Kind::Runtime, &original, &lease.id));
        assert!(!checks.cancel(Kind::Model, &other, &lease.id));
        assert!(!checks.cancel(Kind::Model, &original, &"00".repeat(16)));
        assert!(!*cancel.borrow());
        assert!(checks.cancel(Kind::Model, &original, &lease.id));
        assert!(*cancel.borrow());
        assert!(checks.reserve::<()>(Kind::Model, &original).is_err());
        drop(lease);
        let (pending, canceled) = checks.reserve::<()>(Kind::Runtime, &original).ok().unwrap();
        drop(pending);
        assert!(
            *canceled.borrow(),
            "abandonment closes the owned stop signal"
        );
        let (owned, abort) = checks
            .reserve::<()>(Kind::RuntimeDependencies, &original)
            .ok()
            .unwrap();
        assert!(!checks.cancel(Kind::Runtime, &original, &owned.id));
        assert!(!checks.cancel(Kind::RuntimeDependencies, &other, &owned.id));
        assert!(!*abort.borrow());
        assert!(checks.cancel(Kind::RuntimeDependencies, &original, &owned.id));
        assert!(*abort.borrow());
        drop(owned);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let (review, abort) = checks
                .reserve::<()>(Kind::RocmDependencyPlan, &original)
                .ok()
                .unwrap();
            assert!(!checks.cancel(Kind::RuntimeDependencies, &original, &review.id));
            assert!(!checks.cancel(Kind::RocmDependencyPlan, &other, &review.id));
            assert!(!*abort.borrow());
            assert!(checks.cancel(Kind::RocmDependencyPlan, &original, &review.id));
            assert!(*abort.borrow());
            drop(review);
        }
        lifetime.send_replace(true);
        assert!(checks.reserve::<()>(Kind::Model, &original).is_err());
    }
}
