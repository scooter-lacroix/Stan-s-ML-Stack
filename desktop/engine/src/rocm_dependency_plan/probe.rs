//! Bounded, fixed-argv, unprivileged OS probes. Never invoke a shell or installer.
use super::*;
use std::{
    os::{
        fd::AsRawFd,
        unix::{fs::OpenOptionsExt, process::CommandExt},
    },
    process::{Child, Command, Stdio},
    time::Instant,
};

struct Captured {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}
fn trusted(path: &Path) -> io::Result<()> {
    let canonical = fs::canonicalize(path)?;
    if canonical != path || !path.starts_with("/usr/bin") {
        return Err(io::Error::other("untrusted system executable"));
    }
    let m = fs::symlink_metadata(path)?;
    if !m.is_file() || m.uid() != 0 || m.mode() & 0o6022 != 0 || m.mode() & 0o111 == 0 {
        return Err(io::Error::other("untrusted executable"));
    }
    for parent in path.ancestors().skip(1) {
        let m = fs::symlink_metadata(parent)?;
        if !m.is_dir() || m.uid() != 0 || m.mode() & 0o022 != 0 {
            return Err(io::Error::other("untrusted executable parent"));
        }
    }
    Ok(())
}
fn nonblocking(fd: i32) -> io::Result<()> {
    let old = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if old < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, old | libc::O_NONBLOCK) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
fn read_pipe(pipe: &mut impl Read, bytes: &mut Vec<u8>, bound: usize) -> io::Result<bool> {
    let mut b = [0u8; 8192];
    // Read both channels between deadline polls, even on a continuous writer.
    for _ in 0..4 {
        match pipe.read(&mut b) {
            Ok(0) => return Ok(true),
            Ok(n) => {
                if n > bound.saturating_sub(bytes.len()) {
                    return Err(io::Error::other("bounded probe output"));
                }
                bytes.extend_from_slice(&b[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(false)
}
struct Group(Child, bool);
impl Drop for Group {
    fn drop(&mut self) {
        // If wait has not reaped the leader, its numeric process group is
        // still reserved. These read-only commands never authorize a daemon.
        if !self.1 {
            let pid = self.0.id();
            if let Ok(pid) = i32::try_from(pid) {
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                }
            }
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
}
fn run(
    cmd: &mut Command,
    bound: usize,
    timeout: Duration,
    cancel: &AtomicBool,
    error: ReviewState,
) -> Result<Captured> {
    canceled(cancel)?;
    cmd.env_clear()
        .env("LC_ALL", "C")
        .env("LANG", "C")
        .env("PATH", "/usr/bin:/bin")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    let mut ch = Group(cmd.spawn().map_err(|_| error)?, false);
    let mut stdout = ch.0.stdout.take().ok_or(error)?;
    let mut stderr = ch.0.stderr.take().ok_or(error)?;
    nonblocking(stdout.as_raw_fd()).map_err(|_| error)?;
    nonblocking(stderr.as_raw_fd()).map_err(|_| error)?;
    let mut out = Captured {
        stdout: Vec::new(),
        stderr: Vec::new(),
    };
    let deadline = Instant::now() + timeout;
    let (mut out_end, mut err_end) = (false, false);
    loop {
        canceled(cancel)?;
        if Instant::now() > deadline {
            return Err(error);
        }
        if !out_end {
            out_end = read_pipe(&mut stdout, &mut out.stdout, bound).map_err(|_| error)?;
        }
        if !err_end {
            err_end = read_pipe(&mut stderr, &mut out.stderr, bound).map_err(|_| error)?;
        }
        // No early reap while descendants still hold a pipe: retain leader/group
        // identity for bounded cleanup until both pipes actually close.
        if out_end && err_end {
            if let Some(status) = ch.0.try_wait().map_err(|_| error)? {
                ch.1 = true;
                canceled(cancel)?;
                return if status.success() {
                    Ok(out)
                } else {
                    Err(error)
                };
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn tool(path: &str, error: ReviewState) -> Result<Command> {
    trusted(Path::new(path)).map_err(|_| error)?;
    Ok(Command::new(path))
}
fn utf8(data: Vec<u8>, error: ReviewState) -> Result<String> {
    String::from_utf8(data).map_err(|_| error)
}
fn status_accepts(stderr: &[u8], fingerprint: &str) -> bool {
    let Ok(s) = std::str::from_utf8(stderr) else {
        return false;
    };
    let mut valid = Vec::new();
    for line in s.lines().filter_map(|l| l.strip_prefix("[GNUPG:] ")) {
        let mut words = line.split_ascii_whitespace();
        match words.next() {
            Some("VALIDSIG") => valid.push(words.next()),
            Some(
                "BADSIG" | "ERRSIG" | "REVKEYSIG" | "EXPKEYSIG" | "EXPSIG" | "KEYEXPIRED"
                | "SIGEXPIRED" | "NO_PUBKEY" | "NODATA" | "FAILURE",
            ) => return false,
            _ => {}
        }
    }
    valid == [Some(fingerprint)]
}
fn gpg_prefix(path: &Path, home: &Path) -> Command {
    let mut c = Command::new(path);
    c.arg("--batch")
        .arg("--no-options")
        .arg("--no-tty")
        .arg("--no-autostart")
        .arg("--homedir")
        .arg(home)
        .arg("--no-default-keyring")
        .arg("--no-auto-key-retrieve")
        .arg("--no-auto-key-import")
        .arg("--no-auto-check-trustdb");
    c
}
fn signature(
    path: &Path,
    key: &[u8],
    signed: &[u8],
    fingerprint: &str,
    cancel: &AtomicBool,
) -> Result<Vec<u8>> {
    // Private files only, authenticated public data, no user keyring/config.
    let bad = ReviewState::CatalogRejected;
    canceled(cancel)?;
    let scratch = tempfile::tempdir().map_err(|_| ReviewState::CatalogUnavailable)?;
    let dir = scratch.path();
    let arm = dir.join("key.asc");
    let ring = dir.join("trusted.gpg");
    let message = dir.join("InRelease");
    fs::write(&arm, key).map_err(|_| bad)?;
    fs::write(&message, signed).map_err(|_| bad)?;
    let mut dearmor = gpg_prefix(path, dir);
    dearmor
        .arg("--output")
        .arg(&ring)
        .arg("--dearmor")
        .arg(&arm);
    run(&mut dearmor, META_MAX, Duration::from_secs(10), cancel, bad)?;
    let mut verify = gpg_prefix(path, dir);
    verify
        .arg("--keyring")
        .arg(&ring)
        .arg("--status-fd")
        .arg("2")
        .arg("--decrypt")
        .arg(&message);
    let body = run(&mut verify, META_MAX, Duration::from_secs(10), cancel, bad)?;
    if !status_accepts(&body.stderr, fingerprint) || body.stdout.is_empty() {
        return Err(bad);
    }
    Ok(body.stdout)
}
#[cfg(test)]
pub(super) fn actual_fixture_signature(
    key: &[u8],
    signed: &[u8],
    fpr: &str,
    cancel: &AtomicBool,
) -> Result<Vec<u8>> {
    signature(Path::new("/usr/bin/gpg"), key, signed, fpr, cancel)
}
pub(super) fn official_signature(
    key: &[u8],
    signed: &[u8],
    fpr: &str,
    cancel: &AtomicBool,
) -> Result<Vec<u8>> {
    let path = Path::new("/usr/bin/gpg");
    trusted(path).map_err(|_| ReviewState::CatalogUnavailable)?;
    signature(path, key, signed, fpr, cancel)
}
const STATUS_DB: &str = "/var/lib/dpkg/status";
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct StatusIdentity {
    dev: u64,
    ino: u64,
    len: u64,
    mode: u32,
    uid: u32,
    nlink: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
}
pub(super) fn status_identity() -> Result<StatusIdentity> {
    let bad = ReviewState::InventoryUnavailable;
    let path = Path::new(STATUS_DB);
    if fs::canonicalize(path).map_err(|_| bad)? != path {
        return Err(bad);
    }
    let m = fs::symlink_metadata(path).map_err(|_| bad)?;
    if !m.is_file() || m.uid() != 0 || m.mode() & 0o022 != 0 {
        return Err(bad);
    }
    for parent in path.ancestors().skip(1) {
        let data = fs::symlink_metadata(parent).map_err(|_| bad)?;
        if !data.is_dir() || data.uid() != 0 || data.mode() & 0o022 != 0 {
            return Err(bad);
        }
    }
    Ok(metadata_identity(&m))
}
pub(super) fn metadata_identity(m: &fs::Metadata) -> StatusIdentity {
    StatusIdentity {
        dev: m.dev(),
        ino: m.ino(),
        len: m.len(),
        mode: m.mode(),
        uid: m.uid(),
        nlink: m.nlink(),
        mtime: (m.mtime(), m.mtime_nsec()),
        ctime: (m.ctime(), m.ctime_nsec()),
    }
}

const STATUS_DIGEST_LIMIT: u64 = 64 * 1024 * 1024;

pub(super) fn held_status_digest(
    path: &Path,
    expected: &StatusIdentity,
    cancel: &AtomicBool,
) -> Result<String> {
    let bad = ReviewState::SnapshotChanged;
    canceled(cancel)?;
    if expected.len > STATUS_DIGEST_LIMIT || expected.nlink != 1 {
        return Err(ReviewState::InventoryUnavailable);
    }
    // Pin the target without opening a device or FIFO for I/O. Read from
    // the same held ordinary inode via its own procfd, never a new path.
    let pinned = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_PATH | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .map_err(|_| bad)?;
    let m = pinned.metadata().map_err(|_| bad)?;
    if !m.is_file() || metadata_identity(&m) != *expected {
        return Err(bad);
    }
    let procfd = format!("/proc/self/fd/{}", pinned.as_raw_fd());
    let input = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(procfd)
        .map_err(|_| bad)?;
    if metadata_identity(&input.metadata().map_err(|_| bad)?) != *expected {
        return Err(bad);
    }
    let checksum = install_contract::hash_exact(&input, expected.len, cancel).map_err(|e| {
        if e == ConstraintError::Canceled {
            ReviewState::Canceled
        } else {
            bad
        }
    })?;
    if metadata_identity(&input.metadata().map_err(|_| bad)?) != *expected
        || metadata_identity(&fs::symlink_metadata(path).map_err(|_| bad)?) != *expected
    {
        return Err(bad);
    }
    canceled(cancel)?;
    Ok(checksum)
}

pub(super) fn status_digest(expected: &StatusIdentity, cancel: &AtomicBool) -> Result<String> {
    if status_identity()? != *expected {
        return Err(ReviewState::SnapshotChanged);
    }
    let checksum = held_status_digest(Path::new(STATUS_DB), expected, cancel)?;
    if status_identity()? != *expected {
        return Err(ReviewState::SnapshotChanged);
    }
    Ok(checksum)
}
pub(super) fn require_same_status_digest(before: &str, after: &str) -> Result<()> {
    if before == after {
        Ok(())
    } else {
        Err(ReviewState::SnapshotChanged)
    }
}

const EXTENDED_STATES: &str = "/var/lib/apt/extended_states";
fn optional_database_identity(path: &Path, owner: u32) -> Result<Option<StatusIdentity>> {
    let bad = ReviewState::InventoryUnavailable;
    // Parent existence and trust are required even if the state file is absent.
    for parent in path.ancestors().skip(1) {
        let m = fs::symlink_metadata(parent).map_err(|_| bad)?;
        if !m.is_dir() || m.uid() != owner || m.mode() & 0o022 != 0 {
            return Err(bad);
        }
    }
    match fs::symlink_metadata(path) {
        Ok(m)
            if m.is_file()
                && m.uid() == owner
                && m.mode() & 0o022 == 0
                && m.nlink() == 1
                && fs::canonicalize(path).map_err(|_| bad)? == path =>
        {
            Ok(Some(metadata_identity(&m)))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        _ => Err(bad),
    }
}
pub(super) fn extended_state_identity() -> Result<Option<StatusIdentity>> {
    optional_database_identity(Path::new(EXTENDED_STATES), 0)
}
pub(super) fn extended_state_digest(
    expected: &Option<StatusIdentity>,
    cancel: &AtomicBool,
) -> Result<Option<String>> {
    canceled(cancel)?;
    if &extended_state_identity()? != expected {
        return Err(ReviewState::SnapshotChanged);
    }
    let checksum = expected
        .as_ref()
        .map(|i| held_status_digest(Path::new(EXTENDED_STATES), i, cancel))
        .transpose()?;
    if &extended_state_identity()? != expected {
        return Err(ReviewState::SnapshotChanged);
    }
    canceled(cancel)?;
    Ok(checksum)
}
pub(super) fn dpkg_inventory(cancel: &AtomicBool) -> Result<String> {
    let error = ReviewState::InventoryUnavailable;
    let mut c = tool("/usr/bin/dpkg-query", error)?;
    status_identity()?;
    c.args([
        "--admindir=/var/lib/dpkg",
        "-W",
        "-f=${binary:Package}\\t${Architecture}\\t${Version}\\t${db:Status-Abbrev}\\n",
    ]);
    let r = run(&mut c, DPKG_LIMIT, Duration::from_secs(10), cancel, error)?;
    if !r.stderr.is_empty() {
        return Err(error);
    }
    utf8(r.stdout, error)
}
fn read_only_apt_options(c: &mut Command) {
    c.args([
        "-o",
        "Dir::Cache::pkgcache=",
        "-o",
        "Dir::Cache::srcpkgcache=",
        "-o",
        "Debug::NoLocking=true",
    ]);
}
fn native_apt_options(c: &mut Command) {
    // Check the stock configuration before overriding values. Pin these same
    // paths even if configuration changes during the read-only observation.
    read_only_apt_options(c);
    c.args([
        "-o",
        "Dir=/",
        "-o",
        "RootDir=/",
        "-o",
        "Dir::State::status=/var/lib/dpkg/status",
        "-o",
        "APT::Architecture=amd64",
    ]);
}
fn config_shell_matches(text: &str) -> bool {
    let mut values = BTreeMap::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            return false;
        };
        let Some(value) = value
            .strip_prefix(char::from(39u8))
            .and_then(|s| s.strip_suffix(char::from(39u8)))
        else {
            return false;
        };
        if !matches!(
            key,
            "RUSTY_ROOT" | "RUSTY_DIR" | "RUSTY_STATUS" | "RUSTY_ARCH"
        ) || value.contains(char::from(39u8))
            || values.insert(key, value).is_some()
        {
            return false;
        }
    }
    // No evaluation of apt-config shell syntax. Only literals for selected
    // non-sensitive fields; any configured alternate root/status is refused.
    matches!(
        values.get("RUSTY_ROOT").copied(),
        None | Some("") | Some("/")
    ) && values.get("RUSTY_DIR").copied() == Some("/")
        && values.get("RUSTY_STATUS").copied() == Some(STATUS_DB)
        && values.get("RUSTY_ARCH").copied() == Some("amd64")
}
pub(super) fn check_apt_config(cancel: &AtomicBool) -> Result<()> {
    let error = ReviewState::ResolverUnavailable;
    let mut c = tool("/usr/bin/apt-config", error)?;
    c.args([
        "shell",
        "RUSTY_ROOT",
        "RootDir",
        "RUSTY_DIR",
        "Dir",
        "RUSTY_STATUS",
        "Dir::State::status/f",
        "RUSTY_ARCH",
        "APT::Architecture",
    ]);
    let r = run(&mut c, 4096, Duration::from_secs(10), cancel, error)?;
    if !r.stderr.is_empty() || !config_shell_matches(&utf8(r.stdout, error)?) {
        return Err(error);
    }
    Ok(())
}
fn apt_args<'a>(c: &'a mut Command, pins: &[PinnedPackage]) -> &'a mut Command {
    c.args([
        "--simulate",
        "--no-remove",
        "--no-install-recommends",
        "-o",
        "APT::Color=0",
        "-o",
        "APT::Get::Assume-Yes=false",
        "-o",
        "APT::Get::AllowUnauthenticated=false",
        "-o",
        "Acquire::AllowInsecureRepositories=false",
        "install",
    ]);
    for p in pins {
        c.arg(format!("{}:amd64={}", p.name, p.version));
    }
    c
}
pub(super) fn apt_simulate(pins: &[PinnedPackage], cancel: &AtomicBool) -> Result<String> {
    let error = ReviewState::ResolverUnavailable;
    status_identity()?;
    check_apt_config(cancel)?;
    let mut c = tool("/usr/bin/apt-get", error)?;
    native_apt_options(&mut c);
    let r = run(
        apt_args(&mut c, pins),
        APT_LIMIT,
        Duration::from_secs(30),
        cancel,
        error,
    )?;
    if !r.stderr.is_empty() {
        return Err(error);
    }
    utf8(r.stdout, error)
}
pub(super) fn apt_show(p: &PinnedPackage, cancel: &AtomicBool) -> Result<String> {
    let error = ReviewState::LocalCatalogMismatch;
    status_identity()?;
    let mut c = tool("/usr/bin/apt-cache", error)?;
    native_apt_options(&mut c);
    c.arg("show").arg(format!("{}:amd64={}", p.name, p.version));
    let r = run(&mut c, APT_LIMIT, Duration::from_secs(10), cancel, error)?;
    // Warnings about incomplete/unreadable configuration or extra package
    // records do not prove a unique pinned candidate.
    if !r.stderr.is_empty() {
        return Err(error);
    }
    utf8(r.stdout, error)
}
#[cfg(test)]
pub(super) mod tests;
