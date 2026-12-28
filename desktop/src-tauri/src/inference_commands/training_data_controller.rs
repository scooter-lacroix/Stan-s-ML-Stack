//! One view-bound native selection, bounded check and scalar review.
//! Renderer tokens identify only the already-selected native data; they do
//! not carry file paths, file handles, picker grants or training permission.
use super::training_data_types::{Error, Receipt};
use rusty_stack_desktop_engine::training_dataset::ReviewedDataset;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};
use tokio::sync::watch;

const REVIEW_LIFETIME: Duration = Duration::from_secs(600);
struct Bound {
    id: String,
    view: watch::Receiver<bool>,
}
impl Bound {
    fn matches(&self, view: &watch::Receiver<bool>, id: &str) -> bool {
        !*view.borrow() && self.id == id && self.view.same_channel(view)
    }
}
struct Active {
    bound: Bound,
    stop: Arc<AtomicBool>,
}
struct Review {
    bound: Bound,
    issued: Instant,
    data: ReviewedDataset,
}
#[derive(Default)]
struct Slot {
    active: Option<Active>,
    review: Option<Review>,
}
#[derive(Default)]
pub(super) struct Controller(Mutex<Slot>);
impl Controller {
    fn lock(&self) -> MutexGuard<'_, Slot> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    fn reap(slot: &mut Slot) {
        if slot.review.as_ref().is_some_and(|item| {
            *item.bound.view.borrow() || item.issued.elapsed() > REVIEW_LIFETIME
        }) {
            slot.review = None;
        }
    }
    fn admit(self: &Arc<Self>, slot: &mut Slot, view: watch::Receiver<bool>, id: String) -> Lease {
        let stop = Arc::new(AtomicBool::new(false));
        slot.active = Some(Active {
            bound: Bound {
                id: id.clone(),
                view: view.clone(),
            },
            stop: stop.clone(),
        });
        Lease {
            owner: self.clone(),
            view,
            id,
            stop,
        }
    }
    pub(super) fn begin(
        self: &Arc<Self>,
        view: watch::Receiver<bool>,
        id: String,
    ) -> Result<Lease, Error> {
        let mut slot = self.lock();
        Self::reap(&mut slot);
        if *view.borrow() {
            return Err(Error::Stale);
        }
        if slot.active.is_some() {
            return Err(Error::Busy);
        }
        // A new affirmative chooser replaces any old held review, including
        // when the new chooser is canceled. Never resurrect the older dataset.
        slot.review = None;
        Ok(self.admit(&mut slot, view, id))
    }
    pub(super) fn review_manifest(
        &self,
        view: &watch::Receiver<bool>,
        id: &str,
    ) -> Result<rusty_stack_desktop_engine::training_dataset::DatasetManifest, Error> {
        let mut slot = self.lock();
        Self::reap(&mut slot);
        if slot.active.is_some() {
            return Err(Error::Busy);
        }
        slot.review
            .as_ref()
            .filter(|r| r.bound.matches(view, id))
            .map(|r| r.data.manifest().clone())
            .ok_or(Error::Stale)
    }

    pub(super) fn begin_recheck(
        self: &Arc<Self>,
        view: watch::Receiver<bool>,
        old_id: &str,
        new_id: String,
    ) -> Result<(Lease, ReviewedDataset), Error> {
        let mut slot = self.lock();
        Self::reap(&mut slot);
        if *view.borrow() {
            return Err(Error::Stale);
        }
        if slot.active.is_some() {
            return Err(Error::Busy);
        }
        if new_id == old_id {
            return Err(Error::Stale);
        }
        if !slot
            .review
            .as_ref()
            .is_some_and(|r| r.bound.matches(&view, old_id))
        {
            return Err(Error::Stale);
        }
        let data = slot.review.take().expect("checked review").data;
        let lease = self.admit(&mut slot, view, new_id);
        Ok((lease, data))
    }
    pub(super) fn cancel(&self, view: &watch::Receiver<bool>, id: &str) -> bool {
        let mut slot = self.lock();
        Self::reap(&mut slot);
        if let Some(job) = slot
            .active
            .as_ref()
            .filter(|job| job.bound.matches(view, id))
        {
            job.stop.store(true, Ordering::Release);
            return true;
        }
        // Completion can overtake a stop/discard IPC. Retire that exact
        // completed review too; do not cancel a successor or another view.
        if slot
            .review
            .as_ref()
            .is_some_and(|r| r.bound.matches(view, id))
        {
            slot.review = None;
            return true;
        }
        false
    }
    pub(super) fn retire_revoked(&self) {
        let mut slot = self.lock();
        Self::reap(&mut slot);
        if let Some(active) = slot.active.as_ref().filter(|a| *a.bound.view.borrow()) {
            active.stop.store(true, Ordering::Release);
        }
        // The active lease remains reserved until its actual picker/check
        // drains. Reload/close cannot admit a second overlapping chooser.
    }
}

pub(super) struct Lease {
    owner: Arc<Controller>,
    view: watch::Receiver<bool>,
    id: String,
    stop: Arc<AtomicBool>,
}
impl Lease {
    pub(super) fn id(&self) -> &str {
        &self.id
    }
    pub(super) fn stop_signal(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }
    pub(super) fn canceled(&self) -> bool {
        *self.view.borrow() || self.stop.load(Ordering::Acquire)
    }
    pub(super) fn finish(self, data: ReviewedDataset, rechecked: bool) -> Result<Receipt, Error> {
        let mut slot = self.owner.lock();
        let current = slot.active.as_ref().is_some_and(|item| {
            item.bound.matches(&self.view, self.id()) && Arc::ptr_eq(&item.stop, &self.stop)
        });
        if !current || self.canceled() {
            return Err(Error::Canceled);
        }
        let m = data.manifest();
        let receipt = Receipt {
            id: self.id.clone(),
            schema: m.schema(),
            bytes: m.bytes(),
            records: m.records(),
            longest_line_bytes: m.longest_line_bytes(),
            sha256: m.sha256().to_owned(),
            rechecked,
        };
        slot.active = None;
        slot.review = Some(Review {
            bound: Bound {
                id: self.id.clone(),
                view: self.view.clone(),
            },
            issued: Instant::now(),
            data,
        });
        Ok(receipt)
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        let mut slot = self.owner.lock();
        if slot
            .active
            .as_ref()
            .is_some_and(|item| Arc::ptr_eq(&item.stop, &self.stop))
        {
            slot.active = None;
        }
    }
}

#[cfg(test)]
mod tests;
