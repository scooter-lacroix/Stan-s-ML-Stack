use crate::host::wsl_approval::{self, WslApproval};
use serde::Serialize;
use std::{io, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    process::Command,
    sync::watch,
};

const STREAM_BYTES: usize = 128 * 1024;

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", content = "message", rename_all = "camelCase")]
pub enum RunError {
    Canceled(String),
    Timeout(String),
    Host(String),
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Canceled(s) | Self::Timeout(s) | Self::Host(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for RunError {}
impl From<String> for RunError {
    fn from(s: String) -> Self {
        Self::Host(s)
    }
}
impl From<&str> for RunError {
    fn from(s: &str) -> Self {
        Self::Host(s.into())
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    pub ok: bool,
    pub exit_code: Option<i32>,
    pub output: String,
    pub diagnostics: String,
    pub output_truncated: bool,
    pub diagnostics_truncated: bool,
}

async fn capture(mut input: impl AsyncRead + Unpin) -> io::Result<(String, bool)> {
    let mut buf = [0u8; 8192];
    let mut kept = Vec::new();
    let mut truncated = false;
    loop {
        let n = input.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        let take = n.min(STREAM_BYTES - kept.len());
        kept.extend_from_slice(&buf[..take]);
        truncated |= take < n;
    }
    let text = match String::from_utf8(kept) {
        Ok(text) => text,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    };
    Ok((text, truncated))
}

pub(crate) async fn run(
    mut command: Command,
    deadline: Duration,
    mut cancel: watch::Receiver<bool>,
    reviewed_wsl: Option<&WslApproval>,
) -> Result<Report, RunError> {
    if *cancel.borrow() {
        return Err(RunError::Canceled("Check canceled before launch.".into()));
    }
    command
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.as_std_mut().process_group(0);
    }
    let (mut child, mut wsl_revoked) = wsl_approval::with_launch(reviewed_wsl, || {
        command
            .spawn()
            .map_err(|e| format!("Could not start the host command: {e}"))
    })?;
    let pipe = child
        .stdin
        .take()
        .ok_or("Could not establish the operation lease.")?;
    let stdout = child.stdout.take().ok_or("Host did not expose stdout.")?;
    let stderr = child.stderr.take().ok_or("Host did not expose stderr.")?;
    let done = {
        let collect = async {
            let (status, (output, a), (diagnostics, b)) =
                tokio::try_join!(child.wait(), capture(stdout), capture(stderr))?;
            Ok::<_, io::Error>(Report {
                ok: status.success(),
                exit_code: status.code(),
                output,
                diagnostics,
                output_truncated: a,
                diagnostics_truncated: b,
            })
        };
        tokio::select! {
            biased;
            // A definitive process result wins if it was ready with the cancel request.
            result = collect => result.map_err(|e| RunError::Host(format!("Could not read the host result: {e}"))),
            _ = async {
                if let Some(revoked) = &mut wsl_revoked {
                    let _ = revoked.changed().await;
                } else {
                    std::future::pending().await
                }
            } => Err(RunError::Canceled("The WSL connection was closed. The check was canceled.".into())),
            _ = cancel.wait_for(|flag| *flag) => Err(RunError::Canceled("Check canceled. No installation was requested.".into())),
            _ = tokio::time::sleep(deadline) => Err(RunError::Timeout(format!("The host did not finish within {} seconds. Refresh runtime status, then retry the check.", deadline.as_secs()))),
        }
    };
    drop(pipe); // signals the host supervisor even across Windows/Flatpak bridges
    if done.is_err() {
        // Do not strand descendants holding pipes if the wrapper already exited.
        // First give the host its stdin-close notification; do not await forever.
        if tokio::time::timeout(Duration::from_millis(500), child.wait())
            .await
            .is_err()
        {
            // process_group(0) above isolated the local wrapper. If it also
            // spawned local helpers and ignored EOF, terminate that group; the
            // host script owns its separate CLI group and input lease.
            #[cfg(unix)]
            if let Some(pid) = child.id().and_then(|id| i32::try_from(id).ok()) {
                // SAFETY: pid is a live child; its process group was set to that PID.
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                }
            }
            let _ = child.start_kill();
            let _ = child.wait().await;
        }
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn canceled_before_launch_never_spawns() {
        let (_keep, rx) = watch::channel(true);
        let err = run(
            Command::new("unavailable-on-purpose"),
            Duration::from_secs(5),
            rx,
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, RunError::Canceled(_)));
    }
    #[cfg(unix)]
    #[tokio::test]
    async fn deadline_and_nonzero_exit_are_distinct_from_cancellation() {
        let (_hold, rx) = watch::channel(false);
        let err = run(
            Command::new("/bin/cat"),
            Duration::from_millis(20),
            rx.clone(),
            None,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, RunError::Timeout(_)));
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "printf report; printf diagnostic >&2; exit 9"]);
        let report = run(cmd, Duration::from_secs(3), rx, None).await.unwrap();
        assert_eq!(report.exit_code, Some(9));
        assert!(!report.ok && !report.output_truncated && !report.diagnostics_truncated);
        assert_eq!(
            (&*report.output, &*report.diagnostics),
            ("report", "diagnostic")
        );
    }
    #[tokio::test]
    async fn output_is_bounded_but_drained_and_preserves_real_failure() {
        let (text, truncated) = capture(&vec![b'x'; STREAM_BYTES + 1][..]).await.unwrap();
        assert_eq!(text.len(), STREAM_BYTES);
        assert!(truncated);
        assert!(!capture(&b"okay"[..]).await.unwrap().1);
    }
}
