#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
// Distro broker admission only. No package mutation is enabled in this
// checkpoint; this binary is not yet packaged or registered in the desktop.
#[allow(dead_code, unused_imports)] // Shared engine exports beyond this binary.
mod rocm_dependency_plan;
use rocm_dependency_plan::BrokerCatalog;
use std::{
    ffi::c_void,
    fs,
    io::{self, Read},
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt},
    },
    path::Path,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

const EXECUTABLE: &str = "/usr/libexec/rusty-stack-rocm-broker";
const ACTION: &str = "/usr/share/polkit-1/actions/org.rustystack.owner-rocm.policy";
const ACTION_BYTES: &[u8] =
    include_bytes!("../../packaging/linux/rocm-broker/org.rustystack.owner-rocm.policy");
const MAX_REVIEW: usize = 16 * 1024;

fn root_owned_file(path: &Path, executable: bool) -> bool {
    if fs::canonicalize(path).ok().as_deref() != Some(path) {
        return false;
    }
    let Ok(m) = fs::symlink_metadata(path) else {
        return false;
    };
    if !m.is_file()
        || m.uid() != 0
        || m.nlink() != 1
        || m.mode() & 0o6022 != 0
        || (executable && m.mode() & 0o111 == 0)
    {
        return false;
    }
    for parent in path.ancestors().skip(1) {
        let Ok(m) = fs::symlink_metadata(parent) else {
            return false;
        };
        if !m.is_dir() || m.uid() != 0 || m.mode() & 0o022 != 0 {
            return false;
        }
    }
    true
}
fn caller_uid(raw: Option<&std::ffi::OsStr>) -> Option<u32> {
    let text = raw?.to_str()?;
    if text.is_empty()
        || text.len() > 10
        || text.starts_with('0')
        || !text.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    text.parse::<u32>().ok().filter(|n| *n > 0)
}
fn authorized_entry() -> bool {
    // PKEXEC_UID alone grants nothing: this must be a normally elevated
    // process, executing the intentionally distro-installed, immutable
    // absolute path with its matching root-owned application-specific policy.
    // A user-writable extraction/non-root invocation cannot admit itself.
    (unsafe { libc::getuid() == 0 && libc::geteuid() == 0 })
        && caller_uid(std::env::var_os("PKEXEC_UID").as_deref()).is_some()
        && std::env::args_os().count() == 1
        && fs::canonicalize("/proc/self/exe").ok().as_deref() == Some(Path::new(EXECUTABLE))
        && root_owned_file(Path::new(EXECUTABLE), true)
        && root_owned_file(Path::new(ACTION), false)
        && fs::metadata(ACTION).is_ok_and(|m| m.len() == ACTION_BYTES.len() as u64)
        && fs::read(ACTION).is_ok_and(|b| b == ACTION_BYTES)
}
fn read_review_from_pipe() -> io::Result<Vec<u8>> {
    // Explicit bound and time limit. Don't open renderer-provided file paths
    // or read from a terminal/password prompt. stdin is a one-request pipe.
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    if unsafe { libc::fstat(0, st.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let st = unsafe { st.assume_init() };
    if st.st_mode & libc::S_IFMT != libc::S_IFIFO {
        return Err(io::Error::other("not review pipe"));
    }
    let current = unsafe { libc::fcntl(0, libc::F_GETFL) };
    if current < 0 || unsafe { libc::fcntl(0, libc::F_SETFL, current | libc::O_NONBLOCK) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let end = Instant::now() + Duration::from_secs(10);
    let mut bytes = Vec::new();
    let mut input = io::stdin().lock();
    let mut buf = [0u8; 4096];
    loop {
        let remain = end.saturating_duration_since(Instant::now());
        if remain.is_zero() {
            return Err(io::Error::other("review deadline"));
        }
        let mut ready = libc::pollfd {
            fd: 0,
            events: libc::POLLIN,
            revents: 0,
        };
        let n = unsafe { libc::poll(&mut ready, 1, remain.as_millis().clamp(1, 250) as i32) };
        if n < 0 {
            if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(io::Error::last_os_error());
        }
        if n == 0 {
            continue;
        }
        match input.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if n > MAX_REVIEW.saturating_sub(bytes.len()) {
                    return Err(io::Error::other("review bound"));
                }
                bytes.extend_from_slice(&buf[..n]);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                ) =>
            {
                continue
            }
            Err(e) => return Err(e),
        }
    }
    if bytes.is_empty() {
        return Err(io::Error::other("empty review"));
    }
    Ok(bytes)
}
extern "C" {
    fn rusty_rocm_plan_open(
        check: extern "C" fn(*mut c_void, u32, *const u8, usize) -> i32,
        snapshot: extern "C" fn(*mut c_void) -> i32,
        ctx: *mut c_void,
        mask: *mut u16,
    ) -> *mut c_void;
    fn rusty_rocm_plan_close(plan: *mut c_void);
}
extern "C" fn capture_snapshot(ctx: *mut c_void) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let catalog = unsafe { &mut *(ctx.cast::<BrokerCatalog>()) };
        i32::from(catalog.capture_locked_snapshot(&AtomicBool::new(false)))
    }))
    .unwrap_or(0)
}
extern "C" fn check_record(ctx: *mut c_void, index: u32, ptr: *const u8, len: usize) -> i32 {
    if ctx.is_null() || ptr.is_null() || len == 0 || len > 256 * 1024 {
        return 0;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // Only the synchronous native adapter receives this private pointer;
        // it must not retain it or invoke the callback after Open returns.
        let catalog = unsafe { &mut *(ctx.cast::<BrokerCatalog>()) };
        let raw = unsafe { std::slice::from_raw_parts(ptr, len) };
        i32::from(catalog.verify_record(index as usize, raw))
    }))
    .unwrap_or(0)
}
struct LockedPlan {
    handle: std::ptr::NonNull<c_void>,
    mask: u16,
}
impl LockedPlan {
    fn open(catalog: &mut BrokerCatalog) -> Option<Self> {
        let mut mask = 0u16;
        let raw = unsafe {
            rusty_rocm_plan_open(
                check_record,
                capture_snapshot,
                (catalog as *mut BrokerCatalog).cast(),
                &mut mask,
            )
        };
        let handle = std::ptr::NonNull::new(raw)?;
        let plan = Self { handle, mask };
        if mask == 0 || mask >> 11 != 0 {
            return None;
        }
        Some(plan)
    }
}
impl Drop for LockedPlan {
    fn drop(&mut self) {
        unsafe {
            rusty_rocm_plan_close(self.handle.as_ptr());
        }
    }
}
// libapt may honor root-configured diagnostic output (e.g. Dump of
// APT config). Keep all native stdout/stderr private from the unprivileged
// caller; the helper emits only fixed result codes after restoration.
struct NativeSilence {
    out: OwnedFd,
    err: OwnedFd,
}
impl NativeSilence {
    fn enter() -> io::Result<Self> {
        let sink = fs::OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open("/dev/null")?;
        let m = sink.metadata()?;
        if !m.file_type().is_char_device()
            || libc::major(m.rdev()) != 1
            || libc::minor(m.rdev()) != 3
        {
            return Err(io::Error::other("native diagnostics unavailable"));
        }
        let duplicate = |fd| -> io::Result<OwnedFd> {
            let saved = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
            if saved < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(unsafe { OwnedFd::from_raw_fd(saved) })
        };
        let guard = Self {
            out: duplicate(1)?,
            err: duplicate(2)?,
        };
        if unsafe { libc::dup2(sink.as_raw_fd(), 1) } < 0
            || unsafe { libc::dup2(sink.as_raw_fd(), 2) } < 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(guard)
    }
}
impl Drop for NativeSilence {
    fn drop(&mut self) {
        unsafe {
            libc::fflush(std::ptr::null_mut());
            libc::dup2(self.out.as_raw_fd(), 1);
            libc::dup2(self.err.as_raw_fd(), 2);
        }
    }
}
fn report(code: &str, success: bool) -> std::process::ExitCode {
    // No private contents, raw package-manager diagnostics, or file paths.
    println!("{{\"result\":\"{code}\",\"installed\":false}}");
    if success {
        std::process::ExitCode::SUCCESS
    } else {
        std::process::ExitCode::FAILURE
    }
}
fn main() -> std::process::ExitCode {
    // No network, native package probes or stdin read until the installed
    // root-owned entrypoint and normal privilege transition are established.
    if !authorized_entry() {
        return report("authorizationUnavailable", false);
    }
    let Ok(reviewed) = read_review_from_pipe() else {
        return report("reviewMalformed", false);
    };
    let cancel = AtomicBool::new(false);
    let Ok(mut catalog) = BrokerCatalog::authenticate(&cancel) else {
        return report("publisherOrHostUnverified", false);
    };
    let plan = {
        let Ok(_quiet) = NativeSilence::enter() else {
            return report("nativeDiagnosticsUnavailable", false);
        };
        LockedPlan::open(&mut catalog)
    };
    let Some(plan) = plan else {
        return report("exactNativeTransactionUnavailable", false);
    };
    let confirmed = catalog
        .confirm_observed(plan.mask, &reviewed, &cancel)
        .is_ok();
    // Exact root-held plan admission preparation is not permission to claim
    // installed or to execute package code. Protected body custody and final
    // native mutation/cancel/readback remain explicitly unqualified.
    // Native lock object teardown may emit diagnostics as well.
    let Ok(_quiet) = NativeSilence::enter() else {
        // No mutation, fail silent rather than publish native output.
        std::process::exit(1);
    };
    drop(plan);
    drop(_quiet);
    if !confirmed {
        return report("freshReviewRequired", false);
    }
    report("exactSourcePlanObservedAcquisitionUnavailable", false)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_uid_and_unprivileged_refusal() {
        use std::ffi::OsStr;
        for bad in ["", "0", "01", "-1", "+2", " 2", "2\n", "4294967296"] {
            assert_eq!(caller_uid(Some(OsStr::new(bad))), None);
        }
        assert_eq!(caller_uid(Some(OsStr::new("1000"))), Some(1000));
        assert_eq!(caller_uid(None), None);
        assert!(!authorized_entry()); // private binary path, not installed root helper
    }
    #[test]
    #[ignore = "actual isolated native libapt fixture, no install"]
    fn actual_owned_locked_plan_and_signed_record_callbacks() {
        let metadata = std::path::PathBuf::from(
            std::env::var_os("RUSTY_ROCM_METADATA_FIXTURE").expect("metadata"),
        );
        let fixture = std::path::PathBuf::from(
            std::env::var_os("RUSTY_BROKER_FIXTURE_DIR").expect("fixture"),
        );
        let expected = std::env::var("RUSTY_BROKER_EXPECT_MASK")
            .expect("mask")
            .parse::<u16>()
            .unwrap();
        let mut catalog = BrokerCatalog::actual_fixture(&metadata, &AtomicBool::new(false));
        catalog.fixture_root(fixture.clone());
        std::env::set_current_dir(fixture).unwrap();
        let plan = LockedPlan::open(&mut catalog);
        if expected == 0 {
            assert!(plan.is_none());
        } else {
            let plan = plan.expect("actual locked plan");
            assert_eq!(plan.mask, expected);
            assert_eq!(
                catalog.fixture_verified_records(),
                expected.count_ones() as usize
            );
            // Fixture never satisfies installed root entrypoint or actual host
            // confirmation. No elevation, acquisition or package mutation.
            assert!(catalog.snapshot_unchanged(&AtomicBool::new(false)));
            if std::env::var_os("RUSTY_BROKER_SNAPSHOT_APPEARS").is_some() {
                let path = Path::new("extended_states");
                assert!(!path.exists());
                fs::write(path, b"").unwrap();
                assert!(
                    !catalog.snapshot_unchanged(&AtomicBool::new(false)),
                    "absent vs present auto/manual state"
                );
                fs::remove_file(path).unwrap();
            }
            if std::env::var_os("RUSTY_BROKER_SNAPSHOT_CHANGED").is_some() {
                let path = Path::new("extended_states");
                let original = fs::read(path).unwrap();
                assert!(!original.is_empty());
                let mut changed = original.clone();
                changed[0] ^= 1;
                fs::write(path, &changed).unwrap();
                assert!(
                    !catalog.snapshot_unchanged(&AtomicBool::new(false)),
                    "pre-cache extended state content bracket"
                );
                fs::write(path, original).unwrap();
            }

            assert!(!authorized_entry());
            assert!(catalog
                .confirm_observed(plan.mask, b"anything", &AtomicBool::new(false))
                .is_err());
            if std::env::var_os("RUSTY_BROKER_LOCK_WITNESS").is_some() {
                // Test-only external kernel witness: the nonprivileged Python
                // parent attempts all three actual fcntl locks while this very
                // Rust caller is holding its native opaque transaction object.
                fs::write("native-held", b"ready").unwrap();
                let end = Instant::now() + Duration::from_secs(5);
                while !Path::new("native-release").exists() {
                    assert!(Instant::now() < end, "lock witness deadline");
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            drop(plan);
        }
    }
    #[test]
    #[ignore = "isolated native diagnostics descriptor witness"]
    fn native_diagnostics_are_suppressed_and_restored() {
        let quiet = NativeSilence::enter().unwrap();
        let hidden = b"private-native-diagnostic-witness\n";
        for fd in [1, 2] {
            assert_eq!(
                unsafe { libc::write(fd, hidden.as_ptr().cast(), hidden.len()) },
                hidden.len() as isize
            );
        }
        drop(quiet);
        let visible = b"fixed-native-output-restored\n";
        assert_eq!(
            unsafe { libc::write(1, visible.as_ptr().cast(), visible.len()) },
            visible.len() as isize
        );
    }
    #[test]
    fn no_enabled_install_or_passwordless_action() {
        let policy = std::str::from_utf8(ACTION_BYTES).unwrap();
        assert!(policy.contains("<allow_any>no</allow_any>"));
        assert!(policy.contains("<allow_inactive>no</allow_inactive>"));
        assert!(policy.contains("<allow_active>auth_admin</allow_active>"));
        assert!(!policy.contains("auth_admin_keep"));
        assert!(policy.contains(EXECUTABLE));
    }
}
