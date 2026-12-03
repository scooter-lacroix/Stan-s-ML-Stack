//! One explicit read-only runtime check, bound to the caller's current view.
//! Its control channel has no filesystem, runtime, or model authority.
use super::{service, Channel, ViewTicket};
use serde::Serialize;
use std::sync::{Mutex, MutexGuard};
use tokio::sync::watch;

#[derive(Default)]
pub(super) struct RuntimeChecks {
    active: Mutex<Option<Active>>,
}

struct Active {
    id: String,
    view: watch::Receiver<bool>,
    stop: watch::Sender<bool>,
}

#[derive(Clone, Serialize)]
pub(crate) struct Started {
    id: String,
}

struct Lease<'a> {
    owner: &'a RuntimeChecks,
    id: String,
}

impl RuntimeChecks {
    fn lock(&self) -> MutexGuard<'_, Option<Active>> {
        self.active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn reserve(&self, ticket: &ViewTicket) -> Result<(Lease<'_>, watch::Receiver<bool>), String> {
        let mut active = self.lock();
        ticket.ensure_open()?;
        if active.is_some() {
            return Err("A Rusty Llama file check is already in progress.".into());
        }
        let id = service::InferenceServices::new_review_id().map_err(|err| err.to_string())?;
        let (stop, watch) = watch::channel(false);
        *active = Some(Active {
            id: id.clone(),
            view: ticket.closed.clone(),
            stop,
        });
        Ok((Lease { owner: self, id }, watch))
    }

    pub(super) fn cancel(&self, ticket: &ViewTicket, id: &str) -> bool {
        if ticket.ensure_open().is_err() {
            return false;
        }
        self.lock().as_ref().is_some_and(|active| {
            if active.id != id || !active.view.same_channel(&ticket.closed) {
                return false;
            }
            active.stop.send_replace(true);
            true
        })
    }

    pub(super) async fn verify(
        &self,
        services: &service::InferenceServices,
        mut ticket: ViewTicket,
        events: Channel<Started>,
    ) -> Result<service::BackendInfo, String> {
        let (lease, stop) = self.reserve(&ticket)?;
        events
            .send(Started {
                id: lease.id.clone(),
            })
            .map_err(|_| "The runtime file check view closed. No file check started.".to_owned())?;
        let work = services.verify_runtime(stop);
        tokio::pin!(work);
        tokio::select! {
            biased;
            _ = ticket.closed() => {
                lease.interrupt();
                let _ = work.await;
                Err("The view closed; the runtime file check was canceled.".into())
            }
            result = &mut work => result.map_err(|error| error.to_string()),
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
        let checks = RuntimeChecks::default();
        let (lifetime, closed) = watch::channel(false);
        let original = ViewTicket { closed };
        let other = ViewTicket {
            closed: watch::channel(false).1,
        };
        let (lease, cancel) = checks.reserve(&original).unwrap();
        assert!(checks.reserve(&original).is_err());
        assert!(!checks.cancel(&other, &lease.id));
        assert!(!checks.cancel(&original, &"00".repeat(16)));
        assert!(!*cancel.borrow());
        assert!(checks.cancel(&original, &lease.id));
        assert!(*cancel.borrow());
        assert!(checks.reserve(&original).is_err());
        drop(lease);
        let (pending, canceled) = checks.reserve(&original).unwrap();
        drop(pending);
        assert!(
            *canceled.borrow(),
            "abandonment closes the owned stop signal"
        );
        lifetime.send_replace(true);
        assert!(checks.reserve(&original).is_err());
    }
}
