//! Fixed native broker acquisition request/control framing. It grants no OS
//! privileges and cannot itself queue acquisition or execute package code.
use super::body_custody::{CommitGate, StopDisposition};
use std::sync::Arc;

const MAGIC: &[u8; 13] = b"RUSTY-ROCM/2\n";
const HEADER: usize = MAGIC.len() + 4;
pub const MAX_REVIEW_BYTES: usize = super::MAX_CONSTRAINT;
const STOP: u8 = b'S';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolError {
    WrongMagic,
    MalformedLength,
    Truncated,
    MalformedControl,
    Closed,
    ReviewNotReady,
    ReviewAlreadyTaken,
    Stopped,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolSignal {
    WaitingForReview,
    ReviewReady,
    ReviewAlreadyTaken,
    Stop(StopDisposition),
}
/// Exactly one bounded canonical review body followed only by STOP bytes or
/// client EOF. Unknown control, malformed framing or client abandonment
/// requests pre-admission cancellation; no input token can grant a privilege
/// or a second transaction. The native method/commit authority is separate.
pub struct ReviewFrameDecoder {
    header: [u8; HEADER],
    header_used: usize,
    expected: Option<usize>,
    body: Vec<u8>,
    taken: bool,
    closed: bool,
    gate: Arc<CommitGate>,
}
impl ReviewFrameDecoder {
    pub fn new(gate: Arc<CommitGate>) -> Self {
        Self {
            header: [0; HEADER],
            header_used: 0,
            expected: None,
            body: Vec::new(),
            taken: false,
            closed: false,
            gate,
        }
    }
    fn fail<T>(&mut self, error: ProtocolError) -> Result<T, ProtocolError> {
        self.closed = true;
        self.gate.request_stop();
        Err(error)
    }
    fn complete(&self) -> bool {
        self.expected
            .is_some_and(|n| self.taken || self.body.len() == n)
    }
    /// Feed trusted transport bytes. No waiting or I/O here; the installed
    /// broker must impose its bounded poll deadline and own the control pipe.
    /// Bytes after a complete review are controls, never another frame.
    pub fn feed(&mut self, mut data: &[u8]) -> Result<ProtocolSignal, ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        if self.header_used < HEADER {
            let n = (HEADER - self.header_used).min(data.len());
            self.header[self.header_used..self.header_used + n].copy_from_slice(&data[..n]);
            self.header_used += n;
            data = &data[n..];
            let checked = self.header_used.min(MAGIC.len());
            if self.header[..checked] != MAGIC[..checked] {
                return self.fail(ProtocolError::WrongMagic);
            }
            if self.header_used < HEADER {
                return Ok(ProtocolSignal::WaitingForReview);
            }
            let raw: [u8; 4] = self.header[MAGIC.len()..HEADER]
                .try_into()
                .expect("fixed length");
            let expected = u32::from_be_bytes(raw) as usize;
            if expected == 0 || expected > MAX_REVIEW_BYTES {
                return self.fail(ProtocolError::MalformedLength);
            }
            self.expected = Some(expected);
            self.body = Vec::with_capacity(expected);
        }
        let expected = self.expected.expect("header parsed");
        if !self.complete() {
            let n = (expected - self.body.len()).min(data.len());
            self.body.extend_from_slice(&data[..n]);
            data = &data[n..];
        }
        if !self.complete() {
            return Ok(ProtocolSignal::WaitingForReview);
        }
        // Repeated STOP is idempotent; any other byte closes the stream and
        // cancels before admission. Neither case advances an admitted request.
        if !data.is_empty() {
            if data.iter().any(|b| *b != STOP) {
                return self.fail(ProtocolError::MalformedControl);
            }
            return Ok(ProtocolSignal::Stop(self.gate.request_stop()));
        }
        if self.gate.stop_requested() {
            return Ok(ProtocolSignal::Stop(
                StopDisposition::StoppedBeforeAdmission,
            ));
        }
        if self.taken {
            Ok(ProtocolSignal::ReviewAlreadyTaken)
        } else {
            Ok(ProtocolSignal::ReviewReady)
        }
    }
    /// Move exact supplied review bytes once. The broker must still validate
    /// canonical schema2, fresh source plan, signed bodies, actual OS auth and
    /// held locks. This is a frame, not an install approval or bearer token.
    pub fn take_review(&mut self) -> Result<Vec<u8>, ProtocolError> {
        if self.gate.stop_requested() {
            return Err(ProtocolError::Stopped);
        }
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        if self.taken {
            return Err(ProtocolError::ReviewAlreadyTaken);
        }
        if !self.complete() {
            return Err(ProtocolError::ReviewNotReady);
        }
        self.taken = true;
        Ok(std::mem::take(&mut self.body))
    }
    /// Client disconnect cancels a pending operation; after actual atomic
    /// admission it is too late to kill a package manager or claim rollback.
    pub fn eof(&mut self) -> Result<StopDisposition, ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        self.closed = true;
        let disposition = self.gate.request_stop();
        if !self.complete() {
            Err(ProtocolError::Truncated)
        } else {
            Ok(disposition)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn frame(body: &[u8]) -> Vec<u8> {
        let mut v = MAGIC.to_vec();
        v.extend_from_slice(&(body.len() as u32).to_be_bytes());
        v.extend_from_slice(body);
        v
    }
    #[test]
    fn all_chunk_boundaries_preserve_exact_one_review() {
        let body = b"{\"schema\":2,\"fixture\":true}\n";
        let bytes = frame(body);
        for split in 0..=bytes.len() {
            let gate = Arc::new(CommitGate::new());
            let mut decoder = ReviewFrameDecoder::new(Arc::clone(&gate));
            let first = decoder.feed(&bytes[..split]).unwrap();
            if split < bytes.len() {
                assert_eq!(first, ProtocolSignal::WaitingForReview);
            }
            assert_eq!(
                decoder.feed(&bytes[split..]).unwrap(),
                ProtocolSignal::ReviewReady
            );
            assert_eq!(decoder.take_review().unwrap(), body);
            assert_eq!(
                decoder.take_review(),
                Err(ProtocolError::ReviewAlreadyTaken)
            );
            assert_eq!(decoder.feed(&[]), Ok(ProtocolSignal::ReviewAlreadyTaken));
            assert!(!gate.stop_requested());
        }
    }
    #[test]
    fn malformed_caps_and_truncated_eof_fail_before_admission() {
        for length in [0u32, (MAX_REVIEW_BYTES + 1) as u32, u32::MAX] {
            let gate = Arc::new(CommitGate::new());
            let mut decoder = ReviewFrameDecoder::new(Arc::clone(&gate));
            let mut header = MAGIC.to_vec();
            header.extend_from_slice(&length.to_be_bytes());
            assert_eq!(decoder.feed(&header), Err(ProtocolError::MalformedLength));
            assert_eq!(decoder.body.capacity(), 0);
            assert!(gate.stop_requested());
        }
        let gate = Arc::new(CommitGate::new());
        let mut d = ReviewFrameDecoder::new(Arc::clone(&gate));
        assert_eq!(d.feed(b"wrong"), Err(ProtocolError::WrongMagic));
        assert!(gate.stop_requested());
        for prefix in [0, 1, HEADER - 1, HEADER, HEADER + 1] {
            let gate = Arc::new(CommitGate::new());
            let mut d = ReviewFrameDecoder::new(Arc::clone(&gate));
            let bytes = frame(b"longer");
            d.feed(&bytes[..prefix]).unwrap();
            assert_eq!(d.eof(), Err(ProtocolError::Truncated));
            assert!(gate.stop_requested());
            assert_eq!(d.take_review(), Err(ProtocolError::Stopped));
        }
        let gate = Arc::new(CommitGate::new());
        let mut d = ReviewFrameDecoder::new(gate);
        let max = vec![b'x'; MAX_REVIEW_BYTES];
        assert_eq!(d.feed(&frame(&max)), Ok(ProtocolSignal::ReviewReady));
        assert_eq!(d.take_review().unwrap(), max);
    }
    #[test]
    fn stop_in_same_or_later_chunk_and_disconnect_never_rearm() {
        let gate = Arc::new(CommitGate::new());
        let mut d = ReviewFrameDecoder::new(Arc::clone(&gate));
        let mut bytes = frame(b"exact");
        bytes.push(STOP);
        assert_eq!(
            d.feed(&bytes),
            Ok(ProtocolSignal::Stop(
                StopDisposition::StoppedBeforeAdmission
            ))
        );
        assert_eq!(d.take_review(), Err(ProtocolError::Stopped));
        assert_eq!(
            d.feed(b"SS"),
            Ok(ProtocolSignal::Stop(
                StopDisposition::StoppedBeforeAdmission
            ))
        );
        assert!(gate.stop_requested());
        assert_eq!(
            d.feed(&[]),
            Ok(ProtocolSignal::Stop(
                StopDisposition::StoppedBeforeAdmission
            ))
        );
        let gate = Arc::new(CommitGate::new());
        let mut d = ReviewFrameDecoder::new(Arc::clone(&gate));
        d.feed(&frame(b"exact")).unwrap();
        assert_eq!(d.take_review().unwrap(), b"exact");
        assert_eq!(d.eof(), Ok(StopDisposition::StoppedBeforeAdmission));
        assert!(gate.stop_requested());
        assert_eq!(d.feed(&frame(b"second")), Err(ProtocolError::Closed));
        let gate = Arc::new(CommitGate::new());
        let mut d = ReviewFrameDecoder::new(Arc::clone(&gate));
        d.feed(&frame(b"one")).unwrap();
        d.take_review().unwrap();
        assert_eq!(d.feed(&frame(b"two")), Err(ProtocolError::MalformedControl));
        assert!(gate.stop_requested());
    }
    #[test]
    fn late_stop_and_eof_do_not_revoke_atomic_admission() {
        let gate = Arc::new(CommitGate::new());
        let mut d = ReviewFrameDecoder::new(Arc::clone(&gate));
        d.feed(&frame(b"exact")).unwrap();
        d.take_review().unwrap();
        assert!(gate.admit_for_protocol_test());
        assert_eq!(
            d.feed(b"S"),
            Ok(ProtocolSignal::Stop(StopDisposition::AlreadyAdmitted))
        );
        assert_eq!(d.eof(), Ok(StopDisposition::AlreadyAdmitted));
        assert!(!gate.stop_requested());
    }
}
