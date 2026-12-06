//! Bounded, cancellable hashing of already-owned model files. The handle
//! which owns the hash slot stays in the actual blocking reader's closure.
use super::{err, ModelError, Result};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use tokio::{
    sync::{watch, OwnedSemaphorePermit},
    task::AbortHandle,
    time::{self, Instant},
};

pub(super) fn canceled() -> ModelError {
    err(
        "verifyCancelled",
        "The local model file check was canceled. No model was verified.",
    )
}

fn deadline_error() -> ModelError {
    err(
        "verifyDeadline",
        "The local model file check exceeded its time limit. No model was verified.",
    )
}

struct AbortOnDrop {
    abandoned: Arc<AtomicBool>,
    queued: AbortHandle,
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.abandoned.store(true, Ordering::Release);
        self.queued.abort();
    }
}

pub(super) async fn run<T: Send + 'static>(
    mut stop: watch::Receiver<bool>,
    deadline: Instant,
    permit: OwnedSemaphorePermit,
    work: impl FnOnce(&dyn Fn() -> bool) -> Result<T> + Send + 'static,
) -> Result<T> {
    if *stop.borrow() || stop.has_changed().is_err() {
        return Err(canceled());
    }
    if Instant::now() >= deadline {
        return Err(deadline_error());
    }
    let abandoned = Arc::new(AtomicBool::new(false));
    let watch = stop.clone();
    let abandon = abandoned.clone();
    let mut task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let cancel_requested =
            || *watch.borrow() || watch.has_changed().is_err() || abandon.load(Ordering::Acquire);
        let timed_out = || Instant::now() >= deadline;
        let interrupted = || cancel_requested() || timed_out();
        let result = work(&interrupted);
        if cancel_requested() {
            Err(canceled())
        } else if timed_out() {
            Err(deadline_error())
        } else {
            result
        }
    });
    let _abandon = AbortOnDrop {
        abandoned,
        queued: task.abort_handle(),
    };
    let reason = tokio::select! {
        biased;
        _ = stop.wait_for(|flag| *flag) => canceled(),
        _ = time::sleep_until(deadline) => deadline_error(),
        result = &mut task => return result
            .map_err(|_| err("worker", "The local model file check did not complete."))?,
    };
    task.abort();
    // Only a queued task can abort immediately. Keep the actual reader and
    // its slot owned until the current filesystem call can return.
    let _ = task.await;
    Err(reason)
}
