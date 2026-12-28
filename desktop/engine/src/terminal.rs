use serde::Serialize;
use std::{
    process::{ExitStatus, Stdio},
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    process::{Child, Command},
};

const DIAGNOSTIC_BYTES: usize = 2048;
const DIAGNOSTIC_GRACE: Duration = Duration::from_millis(150);

/// An observation about the launcher, not the installation or claimed visibility.
#[derive(Debug, Serialize)]
pub struct TerminalReceipt {
    pub detail: Option<String>,
}

/// A terminal process the user chose to start. Closing the app does not kill it.
pub struct Terminal(Child);

impl Terminal {
    pub(crate) fn start(mut command: Command, capture_diagnostics: bool) -> Result<Self, String> {
        if capture_diagnostics {
            command.stderr(Stdio::piped());
        }
        command
            .spawn()
            .map(Self)
            .map_err(|e| format!("Could not start the host terminal launcher: {e}"))
    }

    /// Wait without polling, and never wait indefinitely on stderr after the
    /// launcher exits: an independently detached terminal may retain the pipe.
    pub async fn receipt(self) -> TerminalReceipt {
        let Self(mut child) = self;
        let mut diagnostics = Vec::new();
        let stderr = child.stderr.take();
        let status = {
            let drain = async {
                if let Some(stderr) = stderr {
                    read_diagnostics(stderr, &mut diagnostics).await;
                }
            };
            tokio::pin!(drain);
            tokio::select! {
                result = child.wait() => {
                    let _ = tokio::time::timeout(DIAGNOSTIC_GRACE, &mut drain).await;
                    result
                }
                _ = &mut drain => child.wait().await,
            }
        };
        let detail = match status {
            Ok(status) if status.success() => None,
            Ok(status) => Some(exit_notice(status, &diagnostics)),
            Err(error) => Some(format!(
                "Could not confirm the terminal launcher result: {error}. If no window opened, use the command in your own terminal."
            )),
        };
        TerminalReceipt { detail }
    }
}

async fn read_diagnostics(mut stderr: impl AsyncRead + Unpin, captured: &mut Vec<u8>) {
    let mut chunk = [0; 4096];
    while let Ok(count) = stderr.read(&mut chunk).await {
        if count == 0 {
            return;
        }
        let kept = count.min(DIAGNOSTIC_BYTES - captured.len());
        captured.extend_from_slice(&chunk[..kept]);
    }
}

fn exit_notice(status: ExitStatus, diagnostics: &[u8]) -> String {
    let mut message = format!(
        "The terminal launcher returned {status}. If no window opened, use the command in your own terminal."
    );
    if !diagnostics.is_empty() {
        let decoded = String::from_utf8_lossy(diagnostics);
        let clean: String = decoded
            .chars()
            .map(|ch| if ch.is_control() { ' ' } else { ch })
            .collect();
        if !clean.trim().is_empty() {
            message.push(' ');
            message.push_str(clean.trim());
        }
    }
    message
}

#[cfg(all(unix, test))]
mod tests {
    use super::*;

    fn prepare(source: &str) -> Terminal {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", source]);
        Terminal::start(cmd, true).unwrap()
    }

    #[tokio::test]
    async fn spawn_failure_is_immediate() {
        let error = Terminal::start(Command::new("/dev/null/not-a-terminal"), true)
            .err()
            .unwrap();
        assert!(error.contains("Could not start the host terminal launcher"));
    }

    #[tokio::test]
    async fn late_launcher_error_preserves_diagnostics() {
        let report = prepare("sleep .55; printf 'Display unavailable\\n' >&2; exit 7")
            .receipt()
            .await;
        let detail = report.detail.unwrap();
        assert!(detail.contains("exit status: 7"));
        assert!(detail.contains("Display unavailable"));
        assert!(!detail.contains("installation failed"));
    }

    #[tokio::test]
    async fn prevents_inherited_diagnostic_pipe_from_stranding_receipt() {
        let report = tokio::time::timeout(
            Duration::from_secs(2),
            prepare("sleep 3 & exit 0").receipt(),
        )
        .await
        .expect("receipt must not wait for a detached process");
        assert!(report.detail.is_none());
    }

    #[tokio::test]
    async fn diagnostic_capture_drains_output_with_bounded_memory() {
        let (mut writer, reader) = tokio::io::duplex(512);
        let noisy = async move {
            use tokio::io::AsyncWriteExt;
            for _ in 0..10 {
                writer.write_all(&[b'e'; 4096]).await.unwrap();
            }
        };
        let mut captured = Vec::new();
        tokio::join!(noisy, read_diagnostics(reader, &mut captured));
        assert_eq!(captured, vec![b'e'; DIAGNOSTIC_BYTES]);
    }
}
