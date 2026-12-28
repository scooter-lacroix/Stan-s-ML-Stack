#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
// Distro broker acquisition preparation only. No system package mutation
// or install code is enabled; not yet packaged/registered in the desktop.
mod rocm_broker_owner;
#[allow(dead_code, unused_imports)] // Shared engine exports beyond this binary.
mod rocm_dependency_plan;
use rocm_broker_owner::{run_owned, SharedCancel};
use rocm_dependency_plan::{BrokerCatalog, CommitGate, ProtocolSignal, ReviewFrameDecoder};
use std::{
    ffi::c_void,
    fs, io,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt},
    },
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

const EXECUTABLE: &str = "/usr/libexec/rusty-stack-rocm-broker";
const ACTION: &str = "/usr/share/polkit-1/actions/org.rustystack.owner-rocm.policy";
const ACTION_BYTES: &[u8] =
    include_bytes!("../../packaging/linux/rocm-broker/org.rustystack.owner-rocm.policy");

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
struct ControlPipe {
    gate: Arc<CommitGate>,
    decoder: ReviewFrameDecoder,
}
impl ControlPipe {
    fn open() -> io::Result<Self> {
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        if unsafe { libc::fstat(0, st.as_mut_ptr()) } != 0
            || unsafe { st.assume_init() }.st_mode & libc::S_IFMT != libc::S_IFIFO
        {
            return Err(io::Error::other("not review pipe"));
        }
        let current = unsafe { libc::fcntl(0, libc::F_GETFL) };
        if current < 0 || unsafe { libc::fcntl(0, libc::F_SETFL, current | libc::O_NONBLOCK) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let gate = Arc::new(CommitGate::new());
        Ok(Self {
            decoder: ReviewFrameDecoder::new(Arc::clone(&gate)),
            gate,
        })
    }
    fn pump(&mut self, timeout_ms: i32) -> io::Result<Option<ProtocolSignal>> {
        if self.gate.stop_requested() {
            return Ok(None);
        }
        let mut ready = libc::pollfd {
            fd: 0,
            events: libc::POLLIN,
            revents: 0,
        };
        let n = unsafe { libc::poll(&mut ready, 1, timeout_ms) };
        if n < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                return Ok(None);
            }
            self.gate.request_stop();
            return Err(error);
        }
        if n == 0 {
            return Ok(None);
        }
        let mut buf = [0u8; 4096];
        let n = unsafe { libc::read(0, buf.as_mut_ptr().cast(), buf.len()) };
        if n == 0 {
            let _ = self.decoder.eof();
            return Ok(None);
        }
        if n < 0 {
            let error = io::Error::last_os_error();
            if matches!(
                error.kind(),
                io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
            ) {
                return Ok(None);
            }
            self.gate.request_stop();
            return Err(error);
        }
        self.decoder
            .feed(&buf[..n as usize])
            .map(Some)
            .map_err(|_| io::Error::other("review framing"))
    }
    fn review(&mut self) -> io::Result<Vec<u8>> {
        let until = Instant::now() + Duration::from_secs(10);
        while Instant::now() < until && !self.gate.stop_requested() {
            if self.pump(100)? == Some(ProtocolSignal::ReviewReady) {
                return self
                    .decoder
                    .take_review()
                    .map_err(|_| io::Error::other("stopped review"));
            }
        }
        Err(io::Error::other("review incomplete or stopped"))
    }
    fn stop_requested(&mut self) -> bool {
        // Bound each poll; malformed controls and EOF fail closed.
        for _ in 0..4 {
            match self.pump(0) {
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(_) => {
                    self.gate.request_stop();
                    break;
                }
            }
        }
        self.gate.stop_requested()
    }
}
extern "C" {
    fn rusty_rocm_plan_open(
        check: extern "C" fn(*mut c_void, u32, *const u8, usize) -> i32,
        snapshot: extern "C" fn(*mut c_void) -> i32,
        ctx: *mut c_void,
        mask: *mut u16,
    ) -> *mut c_void;
    fn rusty_rocm_plan_close(plan: *mut c_void);
    fn rusty_rocm_acquisition_preflight(
        stop: extern "C" fn(*mut c_void) -> i32,
        ctx: *mut c_void,
    ) -> i32;
    fn rusty_rocm_plan_acquire(
        plan: *mut c_void,
        stop: extern "C" fn(*mut c_void) -> i32,
        ctx: *mut c_void,
        acquired: *mut *mut c_void,
    ) -> i32;
    fn rusty_rocm_acquired_stage(acquired: *mut c_void) -> *const libc::c_char;
    fn rusty_rocm_acquired_close(acquired: *mut c_void) -> i32;
}
struct PlanContext<'a> {
    catalog: &'a mut BrokerCatalog,
    cancel: &'a AtomicBool,
}
extern "C" fn capture_snapshot(ctx: *mut c_void) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let context = unsafe { &mut *(ctx.cast::<PlanContext<'_>>()) };
        i32::from(context.catalog.capture_locked_snapshot(context.cancel))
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
        let context = unsafe { &mut *(ctx.cast::<PlanContext<'_>>()) };
        let raw = unsafe { std::slice::from_raw_parts(ptr, len) };
        i32::from(
            !context.cancel.load(Ordering::Acquire)
                && context.catalog.verify_record(index as usize, raw),
        )
    }))
    .unwrap_or(0)
}
extern "C" fn cancellation(ctx: *mut c_void) -> i32 {
    if ctx.is_null() {
        return 1;
    }
    i32::from(unsafe { &*ctx.cast::<AtomicBool>() }.load(Ordering::Acquire))
}
fn cancel_context(cancel: &AtomicBool) -> *mut c_void {
    (cancel as *const AtomicBool).cast_mut().cast()
}
struct AcquiredStage(Option<std::ptr::NonNull<c_void>>);
impl AcquiredStage {
    fn path(&self) -> Option<std::path::PathBuf> {
        let handle = self.0?;
        let p = unsafe { rusty_rocm_acquired_stage(handle.as_ptr()) };
        if p.is_null() {
            return None;
        }
        let value = unsafe { std::ffi::CStr::from_ptr(p) }.to_str().ok()?;
        Some(std::path::PathBuf::from(value))
    }
    fn close(mut self) -> bool {
        let Some(handle) = self.0.take() else {
            return false;
        };
        unsafe { rusty_rocm_acquired_close(handle.as_ptr()) == 1 }
    }
}
impl Drop for AcquiredStage {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            unsafe {
                rusty_rocm_acquired_close(handle.as_ptr());
            }
        }
    }
}
struct LockedPlan {
    handle: std::ptr::NonNull<c_void>,
    mask: u16,
}
impl LockedPlan {
    fn open(catalog: &mut BrokerCatalog, cancel: &AtomicBool) -> Option<Self> {
        let mut mask = 0u16;
        let mut context = PlanContext { catalog, cancel };
        let raw = unsafe {
            rusty_rocm_plan_open(
                check_record,
                capture_snapshot,
                (&mut context as *mut PlanContext<'_>).cast(),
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
// Worker result codes are fixed application states; no raw paths, package
// manager output, or secrets can cross the normal supervisor boundary.
const WORKER_CANCEL: i32 = 20;
const WORKER_METHOD_UNAVAILABLE: i32 = 21;
const WORKER_PUBLISHER_UNAVAILABLE: i32 = 22;
const WORKER_NATIVE_UNAVAILABLE: i32 = 23;
const WORKER_FRESH_REVIEW: i32 = 24;
const WORKER_TRANSFER_FAILED: i32 = 25;
const WORKER_CLEANUP_UNCERTAIN: i32 = 26;
const WORKER_BODIES_VERIFIED: i32 = 27;
const WORKER_STAGE_CAPACITY: i32 = 28;

fn native_worker(reviewed: &[u8], cancel: &AtomicBool) -> i32 {
    if cancel.load(Ordering::Acquire) {
        return WORKER_CANCEL;
    }
    // Child must not inherit an interactive password/command input route.
    let Ok(null) = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open("/dev/null")
    else {
        return WORKER_NATIVE_UNAVAILABLE;
    };
    if !null.metadata().is_ok_and(|m| {
        m.file_type().is_char_device() && libc::major(m.rdev()) == 1 && libc::minor(m.rdev()) == 3
    }) || unsafe { libc::dup2(null.as_raw_fd(), 0) } < 0
    {
        return WORKER_NATIVE_UNAVAILABLE;
    }
    let Ok(_quiet) = NativeSilence::enter() else {
        return WORKER_NATIVE_UNAVAILABLE;
    };
    if unsafe { rusty_rocm_acquisition_preflight(cancellation, cancel_context(cancel)) } != 1 {
        return if cancel.load(Ordering::Acquire) {
            WORKER_CANCEL
        } else {
            WORKER_METHOD_UNAVAILABLE
        };
    }
    let Ok(mut catalog) = BrokerCatalog::authenticate(cancel) else {
        return if cancel.load(Ordering::Acquire) {
            WORKER_CANCEL
        } else {
            WORKER_PUBLISHER_UNAVAILABLE
        };
    };
    let Some(plan) = LockedPlan::open(&mut catalog, cancel) else {
        return if cancel.load(Ordering::Acquire) {
            WORKER_CANCEL
        } else {
            WORKER_NATIVE_UNAVAILABLE
        };
    };
    let expected = match catalog.confirm_observed(plan.mask, reviewed, cancel) {
        Ok(plan) => plan,
        Err(rocm_dependency_plan::ConstraintError::InsufficientCapacity) => {
            return WORKER_STAGE_CAPACITY
        }
        Err(_) => {
            return if cancel.load(Ordering::Acquire) {
                WORKER_CANCEL
            } else {
                WORKER_FRESH_REVIEW
            }
        }
    };
    if cancel.load(Ordering::Acquire) {
        return WORKER_CANCEL;
    }
    let mut raw = std::ptr::null_mut();
    let acquired = unsafe {
        rusty_rocm_plan_acquire(
            plan.handle.as_ptr(),
            cancellation,
            cancel_context(cancel),
            &mut raw,
        )
    };
    let stage = AcquiredStage(std::ptr::NonNull::new(raw));
    if acquired != 1 || stage.0.is_none() {
        return match acquired {
            2 => WORKER_CANCEL,
            4 => WORKER_CLEANUP_UNCERTAIN,
            _ => WORKER_TRANSFER_FAILED,
        };
    }
    let verified = (|| {
        let directory = stage.path()?;
        let bodies = expected
            .approved_install_names()
            .map(|name| expected.hold_broker_stage_body(name, &directory, cancel))
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        let mut held = expected.assemble_held_bodies(bodies).ok()?;
        let fresh = catalog
            .confirm_after_acquisition(plan.mask, reviewed, cancel, &mut held)
            .ok()?;
        if fresh.sha256().ok()? != expected.sha256().ok()? {
            return None;
        }
        held.revalidate(cancel).ok()?;
        if cancel.load(Ordering::Acquire) {
            return None;
        }
        // No mutation admission or package-code execution in this build.
        // This exact native body set is held only through the qualification;
        // discard it when leaving the preparation, never report installed.
        Some(())
    })()
    .is_some();
    if !stage.close() {
        return WORKER_CLEANUP_UNCERTAIN;
    }
    drop(plan);
    if cancel.load(Ordering::Acquire) {
        WORKER_CANCEL
    } else if verified {
        WORKER_BODIES_VERIFIED
    } else {
        WORKER_FRESH_REVIEW
    }
}

fn main() -> std::process::ExitCode {
    if !authorized_entry() {
        return report("authorizationUnavailable", false);
    }
    let Ok(mut control) = ControlPipe::open() else {
        return report("reviewMalformed", false);
    };
    let Ok(reviewed) = control.review() else {
        return report("reviewMalformedOrStopped", false);
    };
    let Ok(cancel) = SharedCancel::new() else {
        return report("nativeOwnerUnavailable", false);
    };
    let result = run_owned(
        &cancel,
        Duration::from_secs(35 * 60),
        Duration::from_secs(25),
        || control.stop_requested(),
        |flag| native_worker(&reviewed, flag),
    );
    let Ok(owned) = result else {
        return report("nativeOwnerUnavailable", false);
    };
    if !owned.clean || owned.unexpected_live_child || owned.forced {
        return report("nativeOwnerOrStageCleanupUncertain", false);
    }
    // Stop immediately before feedback still cannot claim a success. This
    // preparation has no commit/admission-to-mutation point.
    let stopped = control.stop_requested() || cancel.flag().load(Ordering::Acquire);
    if owned.exit == Some(WORKER_CLEANUP_UNCERTAIN) {
        return report("archiveStageCleanupUncertain", false);
    }
    if stopped || owned.exit == Some(WORKER_CANCEL) || owned.exit.is_none() {
        return report("acquisitionStoppedNotInstalled", false);
    }
    match owned.exit {
        Some(WORKER_METHOD_UNAVAILABLE) => report("exactNativeMethodUnavailable", false),
        Some(WORKER_PUBLISHER_UNAVAILABLE) => report("publisherOrHostUnverified", false),
        Some(WORKER_NATIVE_UNAVAILABLE) => report("exactNativeTransactionUnavailable", false),
        Some(WORKER_FRESH_REVIEW) => report("freshReviewRequired", false),
        Some(WORKER_TRANSFER_FAILED) => report("exactArchiveAcquisitionFailed", false),
        Some(WORKER_STAGE_CAPACITY) => report("archiveStageCapacityUnavailable", false),
        Some(WORKER_BODIES_VERIFIED) => report(
            "exactArchiveBodiesVerifiedPrivateStageRemovedNotInstalled",
            true,
        ),
        _ => report("nativeOwnerOrStageCleanupUncertain", false),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "actual private framed stdin/Stop owner, no privileged helper"]
    fn actual_framed_pipe_stop_reaches_native_owner() {
        let mut request = [-1; 2];
        let mut ready = [-1; 2];
        assert_eq!(
            unsafe { libc::pipe2(request.as_mut_ptr(), libc::O_CLOEXEC) },
            0
        );
        assert_eq!(
            unsafe { libc::pipe2(ready.as_mut_ptr(), libc::O_CLOEXEC) },
            0
        );
        let child = unsafe { libc::fork() };
        assert!(child >= 0);
        if child == 0 {
            unsafe {
                libc::close(request[1]);
                libc::close(ready[0]);
            }
            if unsafe { libc::dup2(request[0], 0) } < 0 {
                unsafe { libc::_exit(1) }
            }
            unsafe {
                libc::close(request[0]);
            }
            let mut control = ControlPipe::open().unwrap();
            if control.review().unwrap() != b"exact-review" {
                unsafe { libc::_exit(2) }
            }
            let shared = SharedCancel::new().unwrap();
            let owned = run_owned(
                &shared,
                Duration::from_secs(3),
                Duration::from_millis(100),
                || control.stop_requested(),
                |flag| {
                    if unsafe { libc::write(ready[1], b"R".as_ptr().cast(), 1) } != 1 {
                        return 18;
                    }
                    while !flag.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    19
                },
            )
            .unwrap();
            let good = owned.clean
                && !owned.forced
                && !owned.unexpected_live_child
                && owned.exit == Some(19)
                && shared.flag().load(Ordering::Acquire);
            unsafe { libc::_exit(if good { 0 } else { 4 }) }
        }
        unsafe {
            libc::close(request[0]);
            libc::close(ready[1]);
        }
        let mut frame = b"RUSTY-ROCM/2\n".to_vec();
        frame.extend_from_slice(&12u32.to_be_bytes());
        frame.extend_from_slice(b"exact-review");
        assert_eq!(
            unsafe { libc::write(request[1], frame.as_ptr().cast(), frame.len()) },
            frame.len() as isize
        );
        let mut poll = libc::pollfd {
            fd: ready[0],
            events: libc::POLLIN,
            revents: 0,
        };
        assert_eq!(unsafe { libc::poll(&mut poll, 1, 3000) }, 1);
        let mut mark = [0u8];
        assert_eq!(
            unsafe { libc::read(ready[0], mark.as_mut_ptr().cast(), 1) },
            1
        );
        assert_eq!(mark, *b"R");
        // The native child itself sent ready; Stop must reach its actual
        // process-shared cancellation flag after launch.
        assert_eq!(
            unsafe { libc::write(request[1], b"S".as_ptr().cast(), 1) },
            1
        );
        unsafe {
            libc::close(request[1]);
            libc::close(ready[0]);
        }
        let mut raw = 0;
        assert_eq!(unsafe { libc::waitpid(child, &mut raw, 0) }, child);
        assert!(libc::WIFEXITED(raw));
        assert_eq!(libc::WEXITSTATUS(raw), 0);
    }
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
        let plan = LockedPlan::open(&mut catalog, &AtomicBool::new(false));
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
