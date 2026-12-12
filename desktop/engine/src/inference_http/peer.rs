//! Connect before HTTP exists. Only the already-open stream attested here can
//! be handed to Hyper, so no resolver, reconnect or listener race can change
//! the target after SO_PEERCRED.
use super::{HttpError, Wired};
use std::{
    os::fd::{AsRawFd, OwnedFd},
    path::PathBuf,
    sync::Arc,
};
use tokio::{io::unix::AsyncFd, net::UnixStream};

#[derive(Clone)]
pub(crate) struct Peer {
    socket: Arc<PathBuf>,
    pid: libc::pid_t,
    uid: libc::uid_t,
    exited: Arc<AsyncFd<OwnedFd>>,
}

impl Peer {
    pub(crate) fn new(socket: PathBuf, pid: libc::pid_t, exited: Arc<AsyncFd<OwnedFd>>) -> Self {
        // SAFETY: read-only credential query without arguments. The just
        // spawned native server runs under this app's ordinary effective UID.
        let uid = unsafe { libc::geteuid() };
        Self {
            socket: socket.into(),
            pid,
            uid,
            exited,
        }
    }

    pub(super) fn live(&self) -> Result<(), HttpError> {
        let mut check = libc::pollfd {
            fd: self.exited.get_ref().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one live owned pidfd and writable poll slot; zero timeout.
        if unsafe { libc::poll(&mut check, 1, 0) } != 0 {
            return Err(HttpError::Stopped);
        }
        Ok(())
    }

    pub(super) fn owned_pid(&self) -> libc::pid_t {
        self.pid
    }

    pub(super) async fn open(&self) -> Result<Wired, HttpError> {
        self.live()?;
        let stream = UnixStream::connect(self.socket.as_path())
            .await
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused => {
                    HttpError::Unavailable
                }
                _ => HttpError::WrongService,
            })?;
        self.wire(stream).await
    }

    async fn wire(&self, stream: UnixStream) -> Result<Wired, HttpError> {
        let credentials = stream.peer_cred().map_err(|_| HttpError::WrongService)?;
        if credentials.pid() != Some(self.pid) || credentials.uid() != self.uid {
            return Err(HttpError::WrongService);
        }
        self.live()?;
        super::handshake(stream, hyper::header::HeaderValue::from_static("localhost")).await
    }

    pub(super) async fn exited(&self) {
        // A readable pidfd or an observation failure both revoke admission.
        // monitor retains the unreaped owned child; this does not signal it.
        let _ = self.exited.readable().await;
    }
}

#[cfg(test)]
mod tests;
