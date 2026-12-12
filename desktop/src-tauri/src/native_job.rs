//! Pair cancellation with one admitted Windows operation, not whichever
//! request happens to hold the workstation when the IPC arrives.
use serde::Deserialize;
use std::sync::{Mutex, MutexGuard, PoisonError};
use tokio::sync::watch;

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(try_from = "String")]
pub(crate) struct JobId([u8; 32]);

impl TryFrom<String> for JobId {
    type Error = &'static str;

    fn try_from(raw: String) -> Result<Self, Self::Error> {
        const INVALID: &str = "The Windows operation ID is invalid.";
        let bytes: [u8; 32] = raw.as_bytes().try_into().map_err(|_| INVALID)?;
        if !bytes
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
        {
            return Err(INVALID);
        }
        Ok(Self(bytes))
    }
}

struct Active {
    id: JobId,
    cancel: watch::Sender<bool>,
}

#[derive(Default)]
pub(crate) struct NativeJob(Mutex<Option<Active>>);

impl NativeJob {
    fn slot(&self) -> MutexGuard<'_, Option<Active>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn begin(
        &self,
        id: JobId,
    ) -> Result<(Pending<'_>, watch::Receiver<bool>), &'static str> {
        let mut slot = self.slot();
        if slot.is_some() {
            return Err("Wait for the current Windows operation to finish.");
        }
        let (cancel, response) = watch::channel(false);
        *slot = Some(Active { id, cancel });
        Ok((Pending { job: self, id }, response))
    }

    pub(crate) fn cancel(&self, id: JobId) -> bool {
        self.slot()
            .as_ref()
            .filter(|current| current.id == id)
            .is_some_and(|current| current.cancel.send(true).is_ok())
    }
}

pub(crate) struct Pending<'a> {
    job: &'a NativeJob,
    id: JobId,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        self.job.slot().take_if(|current| current.id == self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(byte: char) -> JobId {
        JobId::try_from(byte.to_string().repeat(32)).unwrap()
    }

    #[test]
    fn cancel_rejects_finished_and_other_operations_even_after_admission_of_successor() {
        let jobs = NativeJob::default();
        let first = id('a');
        let second = id('b');
        let (owned_first, first_stop) = jobs.begin(first).unwrap();
        assert!(jobs.begin(second).is_err());
        assert!(!jobs.cancel(second));
        assert!(!*first_stop.borrow());
        drop(owned_first);
        assert!(!jobs.cancel(first));
        assert!(first_stop.has_changed().is_err());

        let (owned_second, second_stop) = jobs.begin(second).unwrap();
        assert!(
            !jobs.cancel(first),
            "late IPC must not cancel the successor"
        );
        assert!(!*second_stop.borrow());
        assert!(jobs.cancel(second));
        assert!(*second_stop.borrow());
        drop(owned_second);
        assert!(!jobs.cancel(second));
        assert!(second_stop.has_changed().is_err());
    }

    #[test]
    fn finished_receiver_does_not_acknowledge_cancellation() {
        let jobs = NativeJob::default();
        let token = id('1');
        let (_owned, stop) = jobs.begin(token).unwrap();
        drop(stop);
        assert!(!jobs.cancel(token));
    }

    #[test]
    fn wire_id_requires_exact_lowercase_hex() {
        for invalid in [
            String::new(),
            "a".repeat(31),
            "a".repeat(33),
            "A".repeat(32),
            format!("{} ", "d".repeat(31)),
            format!("{}\0", "d".repeat(31)),
            "é".repeat(16),
        ] {
            assert!(JobId::try_from(invalid).is_err());
        }
        assert!(JobId::try_from("0123456789abcdef".repeat(2)).is_ok());
    }
}
