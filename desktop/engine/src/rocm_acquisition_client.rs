//! Desktop-side client for the acquisition-only broker. Distribution and OS
//! authorization are separate gates. No package-system mutation is exposed.
use crate::rocm_dependency_plan::{ExpectedInstallPlan, MAX_REVIEW_BYTES};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{MetadataExt, OpenOptionsExt},
    },
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    thread,
    time::Duration,
};

const HELPER: &str = "/usr/libexec/rusty-stack-rocm-broker";
const PKEXEC: &str = "/usr/bin/pkexec";
const POLICY: &str = "/usr/share/polkit-1/actions/org.rustystack.owner-rocm.policy";
const POLICY_BYTES: &[u8] =
    include_bytes!("../../packaging/linux/rocm-broker/org.rustystack.owner-rocm.policy");
// Only a qualified distro packaging build may embed the exact independently
// verified acquisition-only helper digest. Ordinary builds leave this unset.
// Neither an environment override at runtime nor policy presence alone suffices.
const QUALIFIED_SHA: Option<&str> = option_env!("RUSTY_ROCM_BROKER_SHA256");
const MAX_HELPER: u64 = 128 * 1024 * 1024;
const MAX_OUTPUT: usize = 256;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum AcquisitionResult {
    BrokerUnavailable,
    CompletedBeforeStop,
    AuthorizationUnavailable,
    ReviewMalformed,
    ReviewMalformedOrStopped,
    NativeOwnerUnavailable,
    AcquisitionStoppedNotInstalled,
    ExactNativeMethodUnavailable,
    PublisherOrHostUnverified,
    ExactNativeTransactionUnavailable,
    FreshReviewRequired,
    ExactArchiveAcquisitionFailed,
    ArchiveStageCapacityUnavailable,
    NativeOwnerOrStageCleanupUncertain,
    ArchiveStageCleanupUncertain,
    ExactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled,
}
#[derive(Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AcquisitionReceipt {
    pub result: AcquisitionResult,
    pub installed: bool,
}
impl AcquisitionReceipt {
    pub fn new(result: AcquisitionResult) -> Self {
        Self {
            result,
            installed: false,
        }
    }
    pub fn cleanup_uncertain(&self) -> bool {
        matches!(
            self.result,
            AcquisitionResult::NativeOwnerOrStageCleanupUncertain
                | AcquisitionResult::ArchiveStageCleanupUncertain
        )
    }
}

fn root_file(path: &Path, executable: bool, setuid: bool) -> Option<fs::File> {
    if fs::canonicalize(path).ok()?.as_path() != path {
        return None;
    }
    // Non-root users cannot change any ancestor, so ordinary pathname exec
    // is bound to root-managed distribution paths, not the renderer or PATH.
    for parent in path.ancestors().skip(1) {
        let m = fs::symlink_metadata(parent).ok()?;
        if !m.is_dir() || m.uid() != 0 || m.mode() & 0o022 != 0 {
            return None;
        }
    }
    let file = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)
        .ok()?;
    let m = file.metadata().ok()?;
    let flags = if setuid { 0o4000 } else { 0 };
    if !m.is_file()
        || m.uid() != 0
        || m.nlink() != 1
        || m.mode() & 0o6022 != flags
        || (executable && m.mode() & 0o111 == 0)
    {
        return None;
    }
    Some(file)
}
fn digest_matches(mut file: fs::File, expected: &str) -> bool {
    let Ok(before) = file.metadata() else {
        return false;
    };
    if before.len() == 0 || before.len() > MAX_HELPER {
        return false;
    }
    let mut hash = Sha256::new();
    let mut count = 0u64;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let Ok(n) = file.read(&mut buffer) else {
            return false;
        };
        if n == 0 {
            break;
        }
        count += n as u64;
        if count > before.len() {
            return false;
        }
        hash.update(&buffer[..n]);
    }
    let Ok(after) = file.metadata() else {
        return false;
    };
    let mut actual = String::with_capacity(64);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for b in hash.finalize() {
        actual.push(HEX[(b >> 4) as usize] as char);
        actual.push(HEX[(b & 15) as usize] as char);
    }
    count == before.len()
        && after.len() == before.len()
        && after.mtime() == before.mtime()
        && after.mtime_nsec() == before.mtime_nsec()
        && after.ctime() == before.ctime()
        && after.ctime_nsec() == before.ctime_nsec()
        && actual == expected
}
fn qualified(expected: Option<&str>) -> bool {
    let Some(expected) = expected.filter(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }) else {
        return false;
    };
    let Some(binary) = root_file(Path::new(HELPER), true, false) else {
        return false;
    };
    let Some(policy) = root_file(Path::new(POLICY), false, false) else {
        return false;
    };
    let mut bytes = Vec::with_capacity(POLICY_BYTES.len());
    let exact_policy = policy
        .take(POLICY_BYTES.len() as u64 + 1)
        .read_to_end(&mut bytes)
        .is_ok()
        && bytes == POLICY_BYTES;
    exact_policy
        && root_file(Path::new(PKEXEC), true, true).is_some()
        && digest_matches(binary, expected)
}
/// Availability is a root-managed pathname distribution fact, not an exec-inode
/// witness across pkexec or a concurrent root package replacement, and not
/// administrator authorization.
/// Never expose a renderer-controlled path or optional development fallback.
pub fn available() -> bool {
    (unsafe { libc::getuid() != 0 && libc::geteuid() == libc::getuid() })
        && qualified(QUALIFIED_SHA)
}
fn frame(review: &[u8]) -> Option<Vec<u8>> {
    if review.is_empty() || review.len() > MAX_REVIEW_BYTES {
        return None;
    }
    let mut bytes = b"RUSTY-ROCM/2\n".to_vec();
    bytes.extend_from_slice(&(review.len() as u32).to_be_bytes());
    bytes.extend_from_slice(review);
    Some(bytes)
}
fn nonblocking(fd: i32) -> io::Result<()> {
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
fn receipt(status: ExitStatus, output: &[u8], stopped: bool) -> AcquisitionReceipt {
    use AcquisitionResult::*;
    let unknown = || AcquisitionReceipt::new(NativeOwnerOrStageCleanupUncertain);
    if output.is_empty() && matches!(status.code(), Some(126 | 127)) {
        // pkexec explicitly denied or dismissed, with no broker result.
        return AcquisitionReceipt::new(AuthorizationUnavailable);
    }
    let Ok(result) = serde_json::from_slice::<AcquisitionReceipt>(output) else {
        return unknown();
    };
    if result.installed
        || matches!(result.result, BrokerUnavailable | CompletedBeforeStop)
        || status.code()
            != Some(
                if result.result == ExactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled {
                    0
                } else {
                    1
                },
            )
    {
        return unknown();
    }
    // A racing Stop cannot turn a verified completed prep into an automatic
    // success/action. Cleanup-uncertain reports must never be hidden by Stop.
    if stopped && result.result == ExactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled {
        return AcquisitionReceipt::new(CompletedBeforeStop);
    }
    result
}
/// Only this private adapter owns the child control pipe. EOF is the broker's
/// supported Stop/abandonment control. Do not kill a possibly elevated child:
/// its own bounded supervisor must join the native worker and clean the stage.
/// While an external Polkit dialog is open, Stop closes the pipe but remains
/// pending until the dialog/helper exits. No success can result from EOF.
fn run(mut child: Child, frame: &[u8], stopped: impl Fn() -> bool) -> AcquisitionReceipt {
    use AcquisitionResult::*;
    let mut input = child.stdin.take();
    let mut output = child.stdout.take();
    let mut failed = input
        .as_ref()
        .is_none_or(|p| nonblocking(p.as_raw_fd()).is_err())
        || output
            .as_ref()
            .is_none_or(|p| nonblocking(p.as_raw_fd()).is_err());
    if failed {
        input = None;
        output = None;
    }
    let mut sent = 0;
    let mut canceled = false;
    let mut response = Vec::new();
    let mut scratch = [0u8; MAX_OUTPUT + 1];
    loop {
        if stopped() {
            canceled = true;
            input = None;
        }
        if let Some(pipe) = input.as_mut() {
            if sent < frame.len() {
                match pipe.write(&frame[sent..]) {
                    Ok(n) if n > 0 => sent += n,
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                        ) => {}
                    _ => {
                        input = None;
                    }
                }
            }
        }
        let status = match child.try_wait() {
            Ok(status) => status,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => {
                drop(input);
                // try_wait failed; close control, then perform a normal join.
                let _ = child.wait();
                return AcquisitionReceipt::new(NativeOwnerOrStageCleanupUncertain);
            }
        };
        if let Some(pipe) = output.as_mut() {
            // Drain at most one bounded read per pass. Oversized output never
            // becomes an accepted receipt or an unbounded allocation.
            match pipe.read(&mut scratch) {
                Ok(0) => output = None,
                Ok(n) if response.len() + n <= MAX_OUTPUT => {
                    response.extend_from_slice(&scratch[..n])
                }
                Ok(_) => {
                    failed = true;
                    input = None;
                    output = None;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock && status.is_none() => {}
                Err(_) => {
                    failed = true;
                    input = None;
                    output = None;
                }
            }
        }
        if let Some(status) = status {
            if failed {
                return AcquisitionReceipt::new(NativeOwnerOrStageCleanupUncertain);
            }
            // Once the exact child has exited, a legitimate fixed receipt
            // is fully available and the pipe closed; lingering writers are
            // indistinguishable from unconfirmed cleanup, never success.
            if output.is_some() {
                continue;
            }
            if sent != frame.len() && !response.is_empty() {
                if let Ok(parsed) = serde_json::from_slice::<AcquisitionReceipt>(&response) {
                    if parsed.result == ExactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled {
                        return AcquisitionReceipt::new(NativeOwnerOrStageCleanupUncertain);
                    }
                }
            }
            return receipt(status, &response, canceled || stopped());
        }
        thread::sleep(Duration::from_millis(20));
    }
}
/// Explicitly reviewed only. Ordinary desktop builds cannot invoke pkexec at
/// all. The privileged broker independently re-authenticates every condition.
pub fn prepare(review: ExpectedInstallPlan, stopped: impl Fn() -> bool) -> AcquisitionReceipt {
    use AcquisitionResult::*;
    if stopped() {
        return AcquisitionReceipt::new(AcquisitionStoppedNotInstalled);
    }
    if !available() {
        return AcquisitionReceipt::new(BrokerUnavailable);
    }
    let Some(bytes) = review.canonical_bytes().ok().and_then(|b| frame(&b)) else {
        return AcquisitionReceipt::new(ReviewMalformed);
    };
    if stopped() {
        return AcquisitionReceipt::new(AcquisitionStoppedNotInstalled);
    }
    let Ok(child) = Command::new(PKEXEC)
        .arg("--disable-internal-agent")
        .arg(HELPER)
        .env_clear()
        .current_dir("/")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return AcquisitionReceipt::new(AuthorizationUnavailable);
    };
    finish_distribution(run(child, &bytes, stopped), available)
}

fn finish_distribution(
    result: AcquisitionReceipt,
    verify: impl FnOnce() -> bool,
) -> AcquisitionReceipt {
    use AcquisitionResult::*;
    if matches!(
        result.result,
        ExactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled | CompletedBeforeStop
    ) && !verify()
    {
        return AcquisitionReceipt::new(NativeOwnerOrStageCleanupUncertain);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm_dependency_plan::{
        acquisition_fixture_plan, CommitGate, ProtocolSignal, ReviewFrameDecoder,
    };
    use std::os::unix::process::ExitStatusExt;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    const OK: &str = "{\"result\":\"exactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled\",\"installed\":false}";
    #[test]
    fn frame_is_the_actual_broker_protocol_and_bounded() {
        let review = vec![b'x'; MAX_REVIEW_BYTES];
        let framed = frame(&review).unwrap();
        let gate = Arc::new(CommitGate::new());
        let mut decoder = ReviewFrameDecoder::new(gate);
        for (index, chunk) in framed.chunks(127).enumerate() {
            let last = (index + 1) * 127 >= framed.len();
            assert_eq!(
                decoder.feed(chunk).unwrap(),
                if last {
                    ProtocolSignal::ReviewReady
                } else {
                    ProtocolSignal::WaitingForReview
                }
            );
        }
        assert_eq!(decoder.take_review().unwrap(), review);
        assert!(frame(&[]).is_none());
        assert!(frame(&vec![0; MAX_REVIEW_BYTES + 1]).is_none());
    }
    #[test]
    fn actual_immutable_constraint_frames_without_authority() {
        let plan = acquisition_fixture_plan();
        let bytes = plan.canonical_bytes().unwrap();
        let gate = Arc::new(CommitGate::new());
        let mut decoder = ReviewFrameDecoder::new(gate);
        let framed = frame(&bytes).unwrap();
        assert_eq!(decoder.feed(&framed).unwrap(), ProtocolSignal::ReviewReady);
        assert_eq!(
            plan.matches_fresh_constraint(&decoder.take_review().unwrap()),
            Ok(())
        );
        // An ordinary non-qualified build is genuinely unable to launch
        // a broker even with a precise canonical reviewed constraint.
        if QUALIFIED_SHA.is_none() {
            assert_eq!(
                prepare(plan, || false).result,
                AcquisitionResult::BrokerUnavailable
            );
        }
        assert_eq!(
            prepare(acquisition_fixture_plan(), || true).result,
            AcquisitionResult::AcquisitionStoppedNotInstalled
        );
    }
    #[test]
    fn positive_receipts_both_require_post_distribution_recheck() {
        use AcquisitionResult::*;
        for positive in [
            ExactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled,
            CompletedBeforeStop,
        ] {
            assert_eq!(
                finish_distribution(AcquisitionReceipt::new(positive), || false).result,
                NativeOwnerOrStageCleanupUncertain
            );
            assert_eq!(
                finish_distribution(AcquisitionReceipt::new(positive), || true).result,
                positive
            );
        }
        let known = AcquisitionReceipt::new(ArchiveStageCleanupUncertain);
        assert_eq!(
            finish_distribution(known, || panic!("failure must not be promoted")).result,
            ArchiveStageCleanupUncertain
        );
    }
    #[test]
    fn ordinary_build_and_unqualified_identity_refuse() {
        assert!(!qualified(None));
        assert!(!qualified(Some("development")));
        if QUALIFIED_SHA.is_none() {
            assert!(!available());
        }
    }
    #[test]
    fn strict_receipt_does_not_promote_success_or_hide_uncertain_cleanup() {
        use AcquisitionResult::*;
        let success = ExitStatus::from_raw(0);
        let failure = ExitStatus::from_raw(1 << 8);
        assert_eq!(
            receipt(success, OK.as_bytes(), false).result,
            ExactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled
        );
        assert_eq!(
            receipt(success, OK.as_bytes(), true).result,
            CompletedBeforeStop
        );
        assert_eq!(
            receipt(failure, OK.as_bytes(), false).result,
            NativeOwnerOrStageCleanupUncertain
        );
        assert_eq!(
            receipt(success, OK.replace("false", "true").as_bytes(), false).result,
            NativeOwnerOrStageCleanupUncertain
        );
        assert_eq!(
            receipt(success, b"{}", false).result,
            NativeOwnerOrStageCleanupUncertain
        );
        assert_eq!(
            receipt(
                failure,
                b"{\"result\":\"archiveStageCleanupUncertain\",\"installed\":false}",
                true
            )
            .result,
            ArchiveStageCleanupUncertain
        );
        assert_eq!(
            receipt(ExitStatus::from_raw(126 << 8), b"", true).result,
            AuthorizationUnavailable
        );
    }
    fn fixture(script: &str) -> Child {
        // Test-only, ordinary unprivileged process. No package system, no
        // pkexec, network, privilege, or renderer-supplied program.
        Command::new("/usr/bin/python3")
            .arg("-c")
            .arg(script)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    }
    #[test]
    fn actual_pipe_full_frame_success_and_eof_stop() {
        if unsafe { libc::getuid() == 0 } {
            panic!("run process fixture as non-root");
        }
        let review = vec![b'x'; MAX_REVIEW_BYTES];
        let bytes = frame(&review).unwrap();
        let child = fixture(
            r#"
import sys, struct
f=sys.stdin.buffer
assert f.read(13)==b'RUSTY-ROCM/2\n'
n=struct.unpack('>I',f.read(4))[0]
assert n==16384 and f.read(n)==b'x'*n
print('{"result":"exactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled","installed":false}',flush=True)
"#,
        );
        assert_eq!(
            run(child, &bytes, || false).result,
            AcquisitionResult::ExactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled
        );
        let child = fixture(
            r#"
import sys
while sys.stdin.buffer.read(4096): pass
print('{"result":"acquisitionStoppedNotInstalled","installed":false}',flush=True)
sys.exit(1)
"#,
        );
        let begin = std::time::Instant::now();
        let stop = AtomicBool::new(false);
        let result = run(child, &bytes, || {
            if begin.elapsed() >= Duration::from_millis(80) {
                stop.store(true, Ordering::Release);
            }
            stop.load(Ordering::Acquire)
        });
        assert_eq!(
            result.result,
            AcquisitionResult::AcquisitionStoppedNotInstalled
        );
    }
    #[test]
    fn actual_oversized_and_partial_receipts_never_accepted() {
        if unsafe { libc::getuid() == 0 } {
            panic!("run process fixture as non-root");
        }
        let bytes = frame(b"x").unwrap();
        let child = fixture("import sys; sys.stdout.write('x'*1024); sys.stdout.flush()");
        assert!(run(child, &bytes, || false).cleanup_uncertain());
        let child = fixture("import sys; sys.stdout.write('{'); sys.stdout.flush()");
        assert!(run(child, &bytes, || false).cleanup_uncertain());
    }
}
