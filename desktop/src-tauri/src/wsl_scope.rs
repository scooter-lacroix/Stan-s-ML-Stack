use rusty_stack_desktop_engine as engine;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

/// A permission belongs to one native workbench view generation. It is never
/// accepted as an IPC argument or persisted in renderer storage.
#[derive(Default)]
pub(crate) struct WslReview {
    revision: u64,
    epoch: Arc<AtomicBool>,
    target: Option<Arc<engine::WslApproval>>,
}
impl WslReview {
    #[cfg(windows)]
    pub(crate) fn approval(
        &self,
        view: Option<u64>,
    ) -> Result<Option<Arc<engine::WslApproval>>, String> {
        self.check_view(view)?;
        Ok(self.target.clone())
    }

    pub(crate) fn view(&self) -> Option<u64> {
        (1..=9_007_199_254_740_991)
            .contains(&self.revision)
            .then_some(self.revision)
    }

    pub(crate) fn check_view(&self, view: Option<u64>) -> Result<(), String> {
        if view.is_some() && self.view() == view {
            Ok(())
        } else {
            Err("The workbench view changed. Return to the current WSL view and review the connection again.".into())
        }
    }

    pub(crate) fn reset(&mut self) -> Arc<AtomicBool> {
        // Rotate on both navigation and a permission boundary. A queued
        // request may have been admitted before either native reset.
        self.revision = self.revision.saturating_add(1);
        self.epoch.store(false, Ordering::Release);
        self.epoch = Arc::new(AtomicBool::new(true));
        if let Some(approval) = self.target.take() {
            approval.revoke();
        }
        Arc::clone(&self.epoch)
    }

    pub(crate) fn record(
        &mut self,
        epoch: &Arc<AtomicBool>,
        target: Option<engine::WslApproval>,
    ) -> Result<bool, &'static str> {
        if !Arc::ptr_eq(epoch, &self.epoch) {
            return Err("The workbench changed during the WSL connection review.");
        }
        self.target = target.map(Arc::new);
        Ok(self.target.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_current_native_prompt_can_record_a_session() {
        let mut state = WslReview::default();
        assert!(state.target.is_none());
        assert!(state.check_view(None).is_err());
        state.reset();
        let initial_view = state.view();
        assert!(state.check_view(initial_view).is_ok());
        let stale = state.reset();
        state.reset();
        assert!(state.check_view(initial_view).is_err());
        assert!(state.check_view(state.view()).is_ok());
        let current = state.reset();
        assert!(!stale.load(Ordering::Acquire));
        assert!(current.load(Ordering::Acquire));
        assert!(!state.record(&current, None).unwrap());
        assert!(state.record(&stale, None).is_err());
        assert!(state.target.is_none());
        state.reset(); // native target selection, reload, or window close
        assert!(state.record(&current, None).is_err());
        assert!(state.target.is_none());
    }
}
