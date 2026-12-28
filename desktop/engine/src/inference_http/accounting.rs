//! Observe only the verified direct worker. A Linux pidfd stays associated
//! with the original process after numeric IDs and /proc names are recycled.
use super::OwnedHttpGrant;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use super::{Peer, Target};

impl OwnedHttpGrant {
    pub(crate) async fn process_peak_rss(&self) -> Option<u64> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if *self.ended.borrow() {
                return None;
            }
            let peer = match &self.target {
                Target::Unix(p) => p.clone(),
                #[cfg(test)]
                Target::TcpFixture(_) => return None,
            };
            let bytes = tokio::task::spawn_blocking(move || worker_rss(&peer))
                .await
                .ok()??;
            (!*self.ended.borrow()).then_some(bytes)
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            None
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn worker_rss(peer: &Peer) -> Option<u64> {
    peer.live().ok()?;
    // The PID comes only from Group::spawn. Never accept a user or WebView PID.
    let status = std::fs::File::open(format!("/proc/{}/status", peer.owned_pid())).ok()?;
    let bytes = peak_from(status)?;
    peer.live().ok()?;
    Some(bytes)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn peak_from(status: impl std::io::Read) -> Option<u64> {
    use std::io::{BufRead, BufReader};
    // Stop at VmHWM, before large affinity fields; never retain the status
    // document or expose IDs, paths, process names or other process metadata.
    let mut input = BufReader::new(status.take(16 * 1024));
    let mut line = Vec::with_capacity(80);
    while input.read_until(b'\n', &mut line).ok()? > 0 {
        if let Some(row) = line.strip_prefix(b"VmHWM:") {
            let row = std::str::from_utf8(row.strip_suffix(b"\n")?).ok()?;
            let mut fields = row.split_ascii_whitespace();
            let value = fields.next()?;
            if !value.bytes().all(|c| c.is_ascii_digit())
                || fields.next() != Some("kB")
                || fields.next().is_some()
            {
                return None;
            }
            return value
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
                .filter(|&n| n > 0);
        }
        line.clear();
    }
    None
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::peak_from;
    #[test]
    fn parses_only_complete_kernel_rss_high_water_in_kibibytes() {
        assert_eq!(
            peak_from(&b"Name:\t\xff\nVmRSS:\t1 kB\nVmHWM:\t 2549 kB\n"[..]),
            Some(2549 * 1024)
        );
        for row in [
            b"VmRSS: 11 kB\n".as_slice(),
            b"VmHWM: 2 MB\n",
            b"VmHWM: +3 kB\n",
            b"VmHWM: 4 kB",
            b"VmHWM: 1 kB plus\n",
            b"VmHWM: 18446744073709551615 kB\n",
            b"VmHWM: 0 kB\n",
        ] {
            assert_eq!(peak_from(row), None);
        }
        let mut long = vec![b' '; 16 * 1024];
        long.extend_from_slice(b"\nVmHWM: 20 kB\n");
        assert_eq!(peak_from(long.as_slice()), None);
    }
}
