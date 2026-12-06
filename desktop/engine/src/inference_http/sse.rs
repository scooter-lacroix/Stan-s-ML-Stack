//! Small bounded implementation of the event-stream data-field framing used by
//! both local engines. Do not use lossy UTF-8 or treat a TCP chunk as an event.
use super::{HttpError, SseEnd};
use tokio::time::Instant;

const MAX_EVENT: usize = 128 * 1024;

#[derive(Default)]
pub(super) struct Decoder {
    line: Vec<u8>,
    data: Vec<u8>,
    pending_cr: bool,
    got_data: bool,
    first_line: bool,
}

impl Decoder {
    pub(super) fn new() -> Self {
        Self {
            first_line: true,
            ..Self::default()
        }
    }

    pub(super) fn push(
        &mut self,
        mut bytes: &[u8],
        timestamp: Instant,
        emit: &mut impl FnMut(&[u8], Instant) -> Result<(), HttpError>,
    ) -> Result<Option<SseEnd>, HttpError> {
        while !bytes.is_empty() {
            if self.pending_cr {
                self.pending_cr = false;
                if bytes[0] == b'\n' {
                    bytes = &bytes[1..];
                    continue;
                }
            }
            let n = bytes
                .iter()
                .position(|b| matches!(b, b'\r' | b'\n'))
                .unwrap_or(bytes.len());
            if self.line.len() + n > MAX_EVENT {
                return Err(HttpError::Limit);
            }
            self.line.extend_from_slice(&bytes[..n]);
            bytes = &bytes[n..];
            if bytes.is_empty() {
                break;
            }
            self.pending_cr = bytes[0] == b'\r';
            bytes = &bytes[1..];
            let line = if self.first_line {
                self.first_line = false;
                self.line
                    .strip_prefix(&[0xef, 0xbb, 0xbf])
                    .unwrap_or(&self.line)
            } else {
                &self.line
            };
            if line.is_empty() {
                if self.got_data {
                    if self.data == b"[DONE]" {
                        return Ok(Some(SseEnd::Done));
                    }
                    std::str::from_utf8(&self.data).map_err(|_| HttpError::Protocol)?;
                    emit(&self.data, timestamp)?;
                    self.data.clear();
                    self.got_data = false;
                }
            } else {
                let pos = line.iter().position(|b| *b == b':').unwrap_or(line.len());
                if &line[..pos] == b"data" {
                    let rest = line.get(pos + 1..).unwrap_or_default();
                    let v = rest.strip_prefix(b" ").unwrap_or(rest);
                    if self.data.len() + v.len() + usize::from(self.got_data) > MAX_EVENT {
                        return Err(HttpError::Limit);
                    }
                    if self.got_data {
                        self.data.push(b'\n');
                    }
                    self.data.extend_from_slice(v);
                    self.got_data = true;
                }
            }
            self.line.clear();
        }
        Ok(None)
    }

    pub(super) fn eof(&self) -> Result<SseEnd, HttpError> {
        if self.got_data || !self.line.is_empty() {
            Err(HttpError::Incomplete)
        } else {
            Ok(SseEnd::Eof)
        }
    }
}
