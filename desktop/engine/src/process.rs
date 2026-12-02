use serde::Serialize;
use std::{io, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    process::Command,
    sync::watch,
};

const STREAM_BYTES: usize = 128 * 1024;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Report {
    pub ok: bool,
    pub exit_code: Option<i32>,
    pub output: String,
    pub diagnostics: String,
    pub truncated: bool,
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
) -> Result<Report, String> {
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
    let mut child = command
        .spawn()
        .map_err(|e| format!("Could not start the host command: {e}"))?;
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
                truncated: a || b,
            })
        };
        tokio::select! {
            result = collect => result.map_err(|e| format!("Could not read the host result: {e}")),
            _ = cancel.wait_for(|flag| *flag) => Err("Check canceled. No installation was requested.".into()),
            _ = tokio::time::sleep(deadline) => Err(format!("The host did not finish within {} seconds. Check its terminal, then retry.", deadline.as_secs())),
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
    async fn output_is_bounded_but_drained_and_preserves_real_failure() {
        let (text, truncated) = capture(&vec![b'x'; STREAM_BYTES + 1][..]).await.unwrap();
        assert_eq!(text.len(), STREAM_BYTES);
        assert!(truncated);
        assert!(!capture(&b"okay"[..]).await.unwrap().1);
    }
}
