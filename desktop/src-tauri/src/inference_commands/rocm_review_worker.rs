//! Join the read-only dependency planner's blocking worker even on Stop.
//! This bridge owns only the cancel token, no package-manager mutation authority.
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use tokio::sync::watch;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorkerFailure {
    Canceled,
    Unconfirmed,
}

fn stopped(stop: &watch::Receiver<bool>) -> bool {
    *stop.borrow() || stop.has_changed().is_err()
}

pub(super) async fn run_stoppable<T: Send + 'static>(
    stop: watch::Receiver<bool>,
    work: impl FnOnce(Arc<AtomicBool>) -> T + Send + 'static,
) -> Result<T, WorkerFailure> {
    if stopped(&stop) {
        return Err(WorkerFailure::Canceled);
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = cancel.clone();
    let mut task = tokio::task::spawn_blocking(move || work(worker_cancel));
    let mut cancel_watch = stop.clone();
    tokio::select! {
        biased;
        _ = async { let _ = cancel_watch.wait_for(|requested| *requested).await; } => {
            cancel.store(true, Ordering::Release);
            // Stop is a request, not a result. The worker still owns its
            // bounded transport/OS probes until they actually settle.
            let _ = task.await;
            Err(WorkerFailure::Canceled)
        }
        result = &mut task => {
            if stopped(&stop) {
                Err(WorkerFailure::Canceled)
            } else {
                result.map_err(|_| WorkerFailure::Unconfirmed)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{
        sync::oneshot,
        time::{sleep, timeout, Duration},
    };

    #[tokio::test]
    async fn pre_cancel_never_runs_and_normal_result_returns() {
        let (tx, stop) = watch::channel(true);
        assert_eq!(
            run_stoppable(stop, |_| -> u32 { panic!("not admitted") }).await,
            Err(WorkerFailure::Canceled)
        );
        drop(tx);
        let (_tx, stop) = watch::channel(false);
        assert_eq!(run_stoppable(stop, |_| 42).await, Ok(42));
    }

    #[tokio::test]
    async fn stop_waits_for_actual_worker_cleanup_and_discards_late_result() {
        let (tx, stop) = watch::channel(false);
        let (entered, entered_rx) = oneshot::channel();
        let (stopped_tx, stopped_rx) = oneshot::channel();
        let (release, release_rx) = std::sync::mpsc::channel();
        let task = tokio::spawn(run_stoppable(stop, move |cancel| {
            entered.send(()).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !cancel.load(Ordering::Acquire) {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            stopped_tx.send(()).unwrap();
            release_rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            42
        }));
        timeout(Duration::from_secs(5), entered_rx)
            .await
            .unwrap()
            .unwrap();
        tx.send_replace(true);
        timeout(Duration::from_secs(5), stopped_rx)
            .await
            .unwrap()
            .unwrap();
        assert!(!task.is_finished());
        release.send(()).unwrap();
        assert_eq!(
            timeout(Duration::from_secs(5), task)
                .await
                .unwrap()
                .unwrap(),
            Err(WorkerFailure::Canceled)
        );
    }

    #[tokio::test]
    async fn abandoned_renderer_sender_cancels_detached_owned_worker() {
        let (tx, stop) = watch::channel(false);
        let (entered, entered_rx) = oneshot::channel();
        let (settled, settled_rx) = oneshot::channel();
        let task = tokio::spawn(run_stoppable(stop, move |cancel| {
            entered.send(()).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !cancel.load(Ordering::Acquire) {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            settled.send(()).unwrap();
            1
        }));
        timeout(Duration::from_secs(5), entered_rx)
            .await
            .unwrap()
            .unwrap();
        drop(task); // detaches, not abort; owns blocking join until settlement
        drop(tx);
        timeout(Duration::from_secs(5), settled_rx)
            .await
            .unwrap()
            .unwrap();
        sleep(Duration::from_millis(10)).await;
    }
}
