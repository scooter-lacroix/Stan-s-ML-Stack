//! One owned blocking verification. A deadline stops admitting work and
//! requests cancellation; it cannot interrupt a kernel filesystem call.
use super::ServiceError;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use tokio::{
    sync::{watch, OwnedSemaphorePermit},
    task::AbortHandle,
    time::{self, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Interruption {
    Cancelled,
    Deadline,
}

impl Interruption {
    pub(super) fn error(self) -> ServiceError {
        match self {
            Self::Cancelled => {
                ServiceError::Canceled("The local file verification was canceled.".into())
            }
            Self::Deadline => ServiceError::Failed("The local file verification timed out.".into()),
        }
    }

    pub(super) fn pending(self) -> &'static str {
        match self {
            Self::Cancelled => "Canceling service startup. Waiting for local file verification to finish…",
            Self::Deadline => "Verification exceeded its deadline. Waiting for the local file check to finish before retrying…",
        }
    }
}

pub(super) struct Check {
    stop: watch::Receiver<bool>,
    deadline: Instant,
    abandoned: Arc<AtomicBool>,
}

impl Check {
    pub(super) fn checkpoint(&self) -> Result<(), ServiceError> {
        if *self.stop.borrow()
            || self.stop.has_changed().is_err()
            || self.abandoned.load(Ordering::Acquire)
        {
            return Err(Interruption::Cancelled.error());
        }
        if Instant::now() >= self.deadline {
            return Err(Interruption::Deadline.error());
        }
        Ok(())
    }
}

struct CancelOnDrop {
    abandoned: Arc<AtomicBool>,
    abort_queued: AbortHandle,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.abandoned.store(true, Ordering::Release);
        self.abort_queued.abort();
    }
}

pub(super) async fn run<T: Send + 'static>(
    mut stop: watch::Receiver<bool>,
    deadline: Instant,
    verification: OwnedSemaphorePermit,
    interrupted: impl FnOnce(Interruption),
    verify: impl FnOnce(&Check) -> Result<T, ServiceError> + Send + 'static,
) -> Result<T, ServiceError> {
    let abandoned = Arc::new(AtomicBool::new(false));
    let check = Check {
        stop: stop.clone(),
        deadline,
        abandoned: abandoned.clone(),
    };
    check.checkpoint()?;
    let mut worker = tokio::task::spawn_blocking(move || {
        let _verification = verification;
        check.checkpoint()?;
        let result = verify(&check);
        check.checkpoint()?;
        result
    });
    let _cancel_on_drop = CancelOnDrop {
        abandoned,
        abort_queued: worker.abort_handle(),
    };
    let reason = tokio::select! {
        biased;
        _ = stop.wait_for(|stop| *stop) => Interruption::Cancelled,
        _ = time::sleep_until(deadline) => Interruption::Deadline,
        joined = &mut worker => return joined.map_err(|_| {
            ServiceError::Failed("The pinned native runtime could not be verified.".into())
        })?,
    };

    // Tokio can abort a queued blocking task, not one already executing.
    // Keep the run owned and nonterminal until the worker, including every
    // owned handle and the single verification permit, has dropped.
    worker.abort();
    interrupted(reason);
    let _ = worker.await;
    Err(reason.error())
}
