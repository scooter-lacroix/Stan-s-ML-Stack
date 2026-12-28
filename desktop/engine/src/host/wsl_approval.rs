//! In-process permission for one named WSL target. Nothing here is a wire
//! type. The same short lock linearizes revoke and the OS spawn invocation.
#[cfg(any(windows, test))]
use super::HostActionTarget;
use std::sync::{Mutex, MutexGuard};
use tokio::sync::watch;

const REVOKED: &str = "The WSL connection was closed. Review it again before starting a command.";

pub struct WslApproval {
    #[cfg(any(windows, test))]
    target: HostActionTarget,
    launch: Mutex<Option<watch::Sender<()>>>,
}

impl WslApproval {
    #[cfg(any(windows, test))]
    pub(super) fn new(distribution: String) -> Self {
        let (sender, _) = watch::channel(());
        Self {
            target: HostActionTarget::Wsl2 { distribution },
            launch: Mutex::new(Some(sender)),
        }
    }

    fn gate(&self) -> MutexGuard<'_, Option<watch::Sender<()>>> {
        self.launch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn revoke(&self) {
        self.gate().take();
    }

    pub fn is_active(&self) -> bool {
        self.gate().is_some()
    }

    pub(super) fn ensure_live(&self) -> Result<(), String> {
        self.is_active().then_some(()).ok_or_else(|| REVOKED.into())
    }

    #[cfg(any(windows, test))]
    pub(super) fn check_target(
        &self,
        current: HostActionTarget,
    ) -> Result<HostActionTarget, String> {
        if self.target != current {
            self.revoke();
            return Err("The default WSL distribution changed. Rusty Stack will not start another guest command for this request. Review a new WSL connection.".into());
        }
        self.ensure_live()?;
        Ok(current)
    }
}

pub(crate) fn with_launch<T>(
    approval: Option<&WslApproval>,
    spawn: impl FnOnce() -> Result<T, String>,
) -> Result<(T, Option<watch::Receiver<()>>), String> {
    let Some(approval) = approval else {
        return spawn().map(|result| (result, None));
    };
    let gate = approval.gate();
    let revoked = gate.as_ref().ok_or(REVOKED)?.subscribe();
    // No await or result collection while holding this guard.
    spawn().map(|result| (result, Some(revoked)))
}
