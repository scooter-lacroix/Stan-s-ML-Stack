//! Deliver small UTF-8 chunks to the UI. Coalesce fast tokens, never delay the
//! first available text, and do no work when there is no text to deliver.
use std::{collections::VecDeque, sync::Mutex, time::Duration};
use tokio::{
    sync::Notify,
    time::{sleep_until, Instant},
};
const CHUNK: usize = 8192;
#[derive(Default)]
struct State {
    pending: VecDeque<String>,
    done: bool,
}
#[derive(Default)]
pub(super) struct Batch {
    state: Mutex<State>,
    wake: Notify,
}
impl Batch {
    pub(super) fn append(&self, mut text: &str) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let wake = state.pending.is_empty();
        while !text.is_empty() {
            let need = text.chars().next().expect("nonempty").len_utf8();
            let tail = match state.pending.back_mut() {
                Some(value) if CHUNK - value.len() >= need => value,
                _ => {
                    state.pending.push_back(String::new());
                    state.pending.back_mut().expect("new chunk")
                }
            };
            let n = text.floor_char_boundary(text.len().min(CHUNK - tail.len()));
            tail.push_str(&text[..n]);
            text = &text[n..];
        }
        drop(state);
        if wake {
            self.wake.notify_one();
        }
    }
    pub(super) fn finish(&self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .done = true;
        self.wake.notify_one();
    }
    pub(super) async fn drain(&self, mut emit: impl FnMut(String) -> bool) -> bool {
        enum Next {
            Send(String, bool),
            Wait,
            Pause,
            End,
        }
        let mut next = Instant::now();
        loop {
            let event = {
                let mut s = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if s.pending.is_empty() {
                    if s.done {
                        Next::End
                    } else {
                        Next::Wait
                    }
                } else if s.done || s.pending.len() > 1 || Instant::now() >= next {
                    Next::Send(s.pending.pop_front().expect("nonempty"), s.done)
                } else {
                    Next::Pause
                }
            };
            match event {
                Next::Send(text, done) => {
                    if !emit(text) {
                        return false;
                    }
                    if done {
                        tokio::task::yield_now().await;
                    }
                    next = Instant::now() + Duration::from_millis(32);
                }
                Next::End => return true,
                Next::Wait => self.wake.notified().await,
                Next::Pause => {
                    tokio::select! {_=sleep_until(next)=>{},_=self.wake.notified()=>{}}
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn rapid_unicode_text_is_bounded_and_lossless() {
        let batch = Batch::default();
        let text = format!("{}🪷{}", "a".repeat(CHUNK - 2), "工".repeat(CHUNK));
        batch.append(&text);
        batch.finish();
        let mut out = String::new();
        let mut chunks = 0;
        assert!(
            batch
                .drain(|chunk| {
                    assert!(chunk.len() <= CHUNK && !chunk.is_empty());
                    out.push_str(&chunk);
                    chunks += 1;
                    true
                })
                .await
        );
        assert!(chunks > 2);
        assert_eq!(out, text);
    }
}
