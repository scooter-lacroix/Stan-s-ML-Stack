//! Install only the immutable owner release into the shared native Linux layout.
//! The caller owns the trusted home, pinned transport and one-shot user review.
//! No credentials, arbitrary destination, downloader, launcher or renderer I/O.
use super::{fork_payload, hex_bytes, RUSTY_LLAMA_ARCHIVE_SHA256};
use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    ffi::{CStr, CString},
    fs::{self, DirBuilder, File, OpenOptions},
    io::{self, ErrorKind, Read, Seek, Write},
    mem::MaybeUninit,
    os::{
        fd::AsRawFd,
        unix::{
            ffi::OsStrExt,
            fs::{symlink, DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
        },
    },
    path::{Path, PathBuf},
};

mod transport;
pub use transport::open_pinned_archive;

const PARENTS: [&str; 2] = [".mlstack", "components"];
pub const ARCHIVE_BYTES: u64 = 44_403_219;
pub const ARCHIVE_URL: &str = "https://github.com/scooter-lacroix/Stan-s-ML-Stack/releases/download/llama-hip-8317454b64456fd372b21f6218f435376578b49c/llama-hip-linux-x86_64.tar.gz";
const EXTRA_FILES: &[(&str, u64, &str, u32)] = &[
    (
        "bin/llama-cli",
        1_499_240,
        "d328c2612fdc3e31e657260d9b1d1ddcbdf29b2346018c3349b579e73e67d26c",
        0o755,
    ),
    (
        "bin/llama-bench",
        17_864,
        "6712874a89cc09844beffa5fc10c84311c6716a64ec72b88987462af8e1e870a",
        0o755,
    ),
    (
        "LICENSE",
        1078,
        "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
        0o644,
    ),
    (
        "THIRD_PARTY_NOTICES",
        2204,
        "ff5a1d5af07b91c98e2497f6c807be0fe5391b7812be305d72252f96b1d6a4b9",
        0o644,
    ),
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Review {
    pub destination: PathBuf,
    pub existing: bool,
    pub archive_bytes: u64,
    pub installed_bytes: u64,
    pub estimated_disk_bytes: u64,
    pub available_bytes: u64,
    pub read_only: bool,
    pub no_exec: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Progress {
    Downloaded { bytes: u64, total: u64 },
    Staged { bytes: u64, total: u64 },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Published {
    Complete,
    // A failed parent fsync is not permission to run the install again.
    VisibleNeedsRescan,
}

/// Native-only one-use binding. Keep the observed directory open so its
/// identity cannot be reallocated while a consent prompt is visible.
pub struct ReviewedTarget {
    facts: Review,
    home: PathBuf,
    anchor: File,
    depth: usize,
}

impl ReviewedTarget {
    pub fn facts(&self) -> &Review {
        &self.facts
    }
}

/// Does not create a directory, open a runtime file, or contact the network.
pub fn review_target(home: &Path) -> io::Result<ReviewedTarget> {
    let (anchor, depth) = locate_nearest(home)?;
    let existing = depth == PARENTS.len() && prefix_exists(&anchor)?;
    let (estimated_disk_bytes, available_bytes, read_only, no_exec) = storage(&anchor)?;
    Ok(ReviewedTarget {
        facts: Review {
            destination: home.join(".mlstack/components/llama-cpp"),
            existing,
            archive_bytes: ARCHIVE_BYTES,
            installed_bytes: installed_bytes(),
            estimated_disk_bytes,
            available_bytes,
            read_only,
            no_exec,
        },
        home: home.to_path_buf(),
        anchor,
        depth,
    })
}

/// Read-only facts for callers which do not retain an installation offer.
pub fn review(home: &Path) -> io::Result<Review> {
    Ok(review_target(home)?.facts)
}

/// One-step wrapper for an already authorized native caller. A separate
/// user-facing review must retain its original target and call install_reviewed.
pub fn install<R: Read>(
    home: &Path,
    open_archive: impl FnOnce() -> io::Result<R>,
    canceled: impl Fn() -> bool,
    report: impl FnMut(Progress),
) -> io::Result<Published> {
    check(&canceled)?;
    install_reviewed(home, review_target(home)?, open_archive, canceled, report)
}

/// The read callback must have bounded I/O timeouts. Under typed outer
/// admission, dropping the source and returning Interrupted means no publish.
/// After atomic commit wins, a racing Stop must report the committed outcome.
pub fn install_reviewed<R: Read>(
    home: &Path,
    target: ReviewedTarget,
    open_archive: impl FnOnce() -> io::Result<R>,
    canceled: impl Fn() -> bool,
    mut report: impl FnMut(Progress),
) -> io::Result<Published> {
    check(&canceled)?;
    admit(target.facts())?;
    if home != target.home {
        return Err(stale());
    }
    let current = matching_parent(home, &target.anchor, target.depth)?;
    if target.depth == PARENTS.len() && prefix_exists(&current)? {
        return Err(exists());
    }
    let (need, available, read_only, no_exec) = storage(&current)?;
    require_storage(need, available, read_only, no_exec)?;
    let parent = create_missing_parents(home, target.anchor, target.depth, &canceled)?;
    let current = matching_parent(home, &parent, PARENTS.len())?;
    if prefix_exists(&current)? {
        return Err(exists());
    }
    let (need, available, read_only, no_exec) = storage(&current)?;
    require_storage(need, available, read_only, no_exec)?;
    drop(current);
    let anchored = fd_path(&parent);
    check(&canceled)?;
    let mut archive = open_archive()?;
    let mut raw = tempfile::tempfile_in(&anchored)?;
    let mut buffer = vec![0_u8; 128 * 1024];
    transfer(
        &mut archive,
        &mut raw,
        ARCHIVE_BYTES,
        RUSTY_LLAMA_ARCHIVE_SHA256,
        &mut buffer,
        &canceled,
        |bytes| {
            report(Progress::Downloaded {
                bytes,
                total: ARCHIVE_BYTES,
            })
        },
    )?;
    drop(archive);
    // No names or links from unauthenticated archive bytes reach the filesystem.
    raw.rewind()?;
    let stage = tempfile::Builder::new()
        .prefix(".rusty-llama-")
        .tempdir_in(&anchored)?;
    stage_verified(stage.path(), raw, &mut buffer, &canceled, &mut report)?;
    // Recheck the live path and mount restrictions without charging the
    // already-staged archive and files as a new allocation.
    publication_parent(home, &parent)?;
    check(&canceled)?;
    commit(&parent, stage.path())?;
    // TempDir still refers to the old name; avoid even attempting cleanup
    // under that name now the generation was moved and is visible.
    let _ = stage.keep();
    Ok(if parent.sync_all().is_ok() {
        Published::Complete
    } else {
        Published::VisibleNeedsRescan
    })
}

fn stage_verified(
    stage: &Path,
    raw: File,
    buffer: &mut [u8],
    canceled: &impl Fn() -> bool,
    report: &mut impl FnMut(Progress),
) -> io::Result<()> {
    let files = files();
    let mut seen = HashSet::with_capacity(files.len() + fork_payload::LIBRARY_LINKS.len() + 3);
    for dir in ["bin", "lib"] {
        DirBuilder::new().mode(0o700).create(stage.join(dir))?;
    }
    let mut written = 0;
    let total = installed_bytes();
    let mut archive = tar::Archive::new(GzDecoder::new(raw));
    // Raw mode rejects extra extension headers rather than treating their
    // path, mode or ownership metadata as authority.
    for member in archive.entries()?.raw(true) {
        check(canceled)?;
        let mut member = member?;
        let path = member.path_bytes();
        let path = path.strip_prefix(b"./").unwrap_or(&path);
        let path = path.strip_suffix(b"/").unwrap_or(path);
        let path = if path.is_empty() { b"." } else { path };
        let name = std::str::from_utf8(path).map_err(|_| invalid())?.to_owned();
        if !seen.insert(name.clone()) {
            return Err(invalid());
        }
        let kind = member.header().entry_type();
        if [".", "bin", "lib"].contains(&name.as_str()) && kind.is_dir() && member.size() == 0 {
            continue;
        }
        if let Some((_, bytes, sha, mode)) = files.iter().find(|(path, ..)| path == &name) {
            if !kind.is_file() || member.size() != *bytes {
                return Err(invalid());
            }
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(stage.join(name))?;
            transfer(&mut member, &mut out, *bytes, sha, buffer, canceled, |n| {
                report(Progress::Staged {
                    bytes: written + n,
                    total,
                })
            })?;
            written += *bytes;
            out.set_permissions(fs::Permissions::from_mode(*mode))?;
            out.sync_all()?;
            continue;
        }
        if let Some((_, target)) = name.strip_prefix("lib/").and_then(|name| {
            fork_payload::LIBRARY_LINKS
                .iter()
                .find(|(alias, _)| name == *alias)
        }) {
            if kind.is_symlink()
                && member.size() == 0
                && member.link_name_bytes().as_deref() == Some(target.as_bytes())
            {
                continue;
            }
        }
        return Err(invalid());
    }
    if written != total || seen.len() != files.len() + fork_payload::LIBRARY_LINKS.len() + 3 {
        return Err(invalid());
    }
    // Materialize only compile-time-known sibling aliases after all files match.
    for &(alias, target) in fork_payload::LIBRARY_LINKS {
        check(canceled)?;
        symlink(target, stage.join("lib").join(alias))?;
    }
    for dir in [stage.join("bin"), stage.join("lib"), stage.to_owned()] {
        File::open(dir)?.sync_all()?;
    }
    Ok(())
}

fn files() -> Vec<(String, u64, &'static str, u32)> {
    let (server, bytes, sha) = fork_payload::SERVER;
    std::iter::once((format!("bin/{server}"), bytes, sha, 0o755))
        .chain(
            fork_payload::LIBRARIES
                .iter()
                .map(|&(name, bytes, sha)| (format!("lib/{name}"), bytes, sha, 0o644)),
        )
        .chain(
            EXTRA_FILES
                .iter()
                .map(|&(name, bytes, sha, mode)| (name.to_owned(), bytes, sha, mode)),
        )
        .collect()
}

fn installed_bytes() -> u64 {
    fork_payload::SERVER.1
        + fork_payload::LIBRARIES
            .iter()
            .map(|file| file.1)
            .sum::<u64>()
        + EXTRA_FILES.iter().map(|file| file.1).sum::<u64>()
}

fn transfer(
    mut from: impl Read,
    mut to: impl Write,
    expected: u64,
    sha: &str,
    buffer: &mut [u8],
    canceled: &impl Fn() -> bool,
    mut progress: impl FnMut(u64),
) -> io::Result<()> {
    let mut checked = 0;
    let mut digest = Sha256::new();
    let mut notified = 0;
    loop {
        check(canceled)?;
        let take = (expected - checked).min(buffer.len() as u64) as usize;
        if take == 0 {
            break;
        }
        let n = read_chunk(&mut from, &mut buffer[..take], canceled)?;
        if n == 0 {
            return Err(invalid());
        }
        to.write_all(&buffer[..n])?;
        digest.update(&buffer[..n]);
        checked += n as u64;
        if checked - notified >= 1024 * 1024 || checked == expected {
            progress(checked);
            notified = checked;
        }
    }
    if read_chunk(&mut from, &mut buffer[..1], canceled)? != 0
        || hex_bytes(&digest.finalize()) != sha
    {
        return Err(invalid());
    }
    Ok(())
}

fn read_chunk(
    from: &mut impl Read,
    buffer: &mut [u8],
    canceled: &impl Fn() -> bool,
) -> io::Result<usize> {
    loop {
        check(canceled)?;
        match from.read(buffer) {
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            result => return result,
        }
    }
}

fn fd_path(dir: &File) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd()))
}

fn directory(path: &Path) -> io::Result<File> {
    let dir = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)?;
    let metadata = dir.metadata()?;
    // SAFETY: geteuid has no preconditions.
    if metadata.uid() != unsafe { libc::geteuid() } || metadata.mode() & 0o022 != 0 {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "The managed install location is not private to this account.",
        ));
    }
    Ok(dir)
}

fn locate_nearest(home: &Path) -> io::Result<(File, usize)> {
    let mut current = directory(home)?;
    for (depth, name) in PARENTS.iter().enumerate() {
        match directory(&fd_path(&current).join(name)) {
            Ok(dir) => current = dir,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok((current, depth)),
            Err(err) => return Err(err),
        }
    }
    Ok((current, PARENTS.len()))
}

fn matching_parent(home: &Path, held: &File, depth: usize) -> io::Result<File> {
    let (current, current_depth) = locate_nearest(home).map_err(|err| match err.kind() {
        ErrorKind::NotFound | ErrorKind::NotADirectory | ErrorKind::PermissionDenied => stale(),
        _ => err,
    })?;
    if current_depth != depth || identity(&current)? != identity(held)? {
        return Err(stale());
    }
    Ok(current)
}

fn create_missing_parents(
    home: &Path,
    mut held: File,
    depth: usize,
    canceled: &impl Fn() -> bool,
) -> io::Result<File> {
    for (at, name) in PARENTS.iter().enumerate().skip(depth) {
        check(canceled)?;
        matching_parent(home, &held, at)?;
        // Open our own directory before publishing its new name. A directory
        // that appears concurrently is not an extension of the reviewed path.
        let stage = tempfile::Builder::new()
            .prefix(".rusty-llama-parent-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in(fd_path(&held))?;
        let child = directory(stage.path())?;
        let target = CString::new(*name).expect("fixed managed path");
        check(canceled)?;
        matching_parent(home, &held, at)?;
        rename_noreplace(&held, stage.path(), &target).map_err(|err| {
            if err.kind() == ErrorKind::AlreadyExists {
                stale()
            } else {
                err
            }
        })?;
        let _ = stage.keep();
        held.sync_all()?;
        held = child;
    }
    Ok(held)
}

fn publication_parent(home: &Path, held: &File) -> io::Result<()> {
    let current = matching_parent(home, held, PARENTS.len())?;
    let (read_only, no_exec) = volume_flags(&volume(&current)?);
    require_volume(read_only, no_exec)
}

fn identity(dir: &File) -> io::Result<(u64, u64)> {
    let meta = dir.metadata()?;
    Ok((meta.dev(), meta.ino()))
}

fn prefix_exists(parent: &File) -> io::Result<bool> {
    match fs::symlink_metadata(fd_path(parent).join("llama-cpp")) {
        Ok(_) => Ok(true), // Includes a broken link or unknown existing receipt.
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

fn volume(dir: &File) -> io::Result<libc::statvfs> {
    let mut stat = MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: dir is live and stat provides writable storage.
    if unsafe { libc::fstatvfs(dir.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: successful fstatvfs initialized stat.
    Ok(unsafe { stat.assume_init() })
}

fn volume_flags(stat: &libc::statvfs) -> (bool, bool) {
    (
        stat.f_flag & libc::ST_RDONLY != 0,
        stat.f_flag & libc::ST_NOEXEC != 0,
    )
}

fn storage(dir: &File) -> io::Result<(u64, u64, bool, bool)> {
    let stat = volume(dir)?;
    let fragment = stat.f_frsize.max(1);
    let file_blocks = files()
        .iter()
        .map(|file| file.1.div_ceil(fragment))
        .sum::<u64>();
    // Estimate data + pinned compressed input + one fragment apiece for the
    // private stage/volume directories/links (filesystem metadata varies).
    let estimated = (file_blocks
        + ARCHIVE_BYTES.div_ceil(fragment)
        + 5
        + fork_payload::LIBRARY_LINKS.len() as u64)
        .saturating_mul(fragment);
    let (read_only, no_exec) = volume_flags(&stat);
    Ok((
        estimated,
        stat.f_bavail.saturating_mul(fragment),
        read_only,
        no_exec,
    ))
}

fn admit(review: &Review) -> io::Result<()> {
    if review.existing {
        return Err(exists());
    }
    require_storage(
        review.estimated_disk_bytes,
        review.available_bytes,
        review.read_only,
        review.no_exec,
    )
}

fn require_volume(read_only: bool, no_exec: bool) -> io::Result<()> {
    if read_only || no_exec {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "This install volume does not permit writing and executing Rusty Llama.",
        ));
    }
    Ok(())
}

fn require_storage(needed: u64, available: u64, read_only: bool, no_exec: bool) -> io::Result<()> {
    require_volume(read_only, no_exec)?;
    if available < needed {
        return Err(io::Error::new(
            ErrorKind::StorageFull,
            "There is not enough free space to stage this pinned archive.",
        ));
    }
    Ok(())
}

fn commit(parent: &File, stage: &Path) -> io::Result<()> {
    rename_noreplace(parent, stage, c"llama-cpp")
}

fn rename_noreplace(parent: &File, stage: &Path, destination: &CStr) -> io::Result<()> {
    let stage = stage.file_name().ok_or_else(invalid)?;
    let stage = CString::new(stage.as_bytes()).map_err(|_| invalid())?;
    // SAFETY: both names are NUL-terminated component names, and fd is live.
    if unsafe {
        libc::renameat2(
            parent.as_raw_fd(),
            stage.as_ptr(),
            parent.as_raw_fd(),
            destination.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    } == 0
    {
        Ok(())
    } else {
        let err = io::Error::last_os_error();
        if err.kind() == ErrorKind::AlreadyExists {
            Err(exists())
        } else {
            Err(err)
        }
    }
}

fn check(cancel: &impl Fn() -> bool) -> io::Result<()> {
    if cancel() {
        Err(io::Error::new(
            ErrorKind::Interrupted,
            "Rusty Llama install canceled before publication.",
        ))
    } else {
        Ok(())
    }
}

fn stale() -> io::Error {
    io::Error::new(
        ErrorKind::InvalidInput,
        "Rusty Llama's install location changed. Check this computer again.",
    )
}

fn exists() -> io::Error {
    io::Error::new(
        ErrorKind::AlreadyExists,
        "Rusty Llama's managed install location already exists. Nothing was replaced.",
    )
}

fn invalid() -> io::Error {
    io::Error::new(
        ErrorKind::InvalidData,
        "Rusty Llama's archive does not match the pinned owner release.",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn parent_fixture(home: &Path) -> File {
        let (held, depth) = locate_nearest(home).unwrap();
        create_missing_parents(home, held, depth, &|| false).unwrap()
    }

    #[test]
    fn replaced_existing_parent_invalidates_consent_without_transport() {
        let home = tempfile::tempdir().unwrap();
        let _old_parent = parent_fixture(home.path());
        let reviewed = review_target(home.path()).unwrap();
        assert!(!reviewed.facts().existing);
        let path = home.path().join(".mlstack/components");
        let retained = home.path().join("retained-components");
        fs::rename(&path, &retained).unwrap();
        DirBuilder::new().mode(0o700).create(&path).unwrap();
        let result = install_reviewed::<File>(
            home.path(),
            reviewed,
            || panic!("stale review must not open the download"),
            || false,
            |_| {},
        );
        assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(fs::read_dir(&path).unwrap().count(), 0);
        assert_eq!(fs::read_dir(&retained).unwrap().count(), 0);
    }

    #[test]
    fn newly_present_directory_requires_a_review_but_exact_first_install_can_create_it() {
        let home = tempfile::tempdir().unwrap();
        let reviewed = review_target(home.path()).unwrap();
        assert_eq!(fs::read_dir(home.path()).unwrap().count(), 0);
        let new = home.path().join(".mlstack");
        DirBuilder::new().mode(0o700).create(&new).unwrap();
        let stale = install_reviewed::<File>(
            home.path(),
            reviewed,
            || panic!("a new ancestor must be reviewed"),
            || false,
            |_| {},
        );
        assert_eq!(stale.unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(fs::read_dir(&new).unwrap().count(), 0);

        let reviewed = review_target(home.path()).unwrap();
        let opened = std::cell::Cell::new(false);
        let incomplete = install_reviewed(
            home.path(),
            reviewed,
            || {
                opened.set(true);
                Ok(Cursor::new(b"not the pinned archive"))
            },
            || false,
            |_| {},
        );
        assert_eq!(incomplete.unwrap_err().kind(), ErrorKind::InvalidData);
        assert!(opened.get());
        assert_eq!(fs::read_dir(new.join("components")).unwrap().count(), 0);
    }

    #[test]
    fn prepublication_rejects_a_parent_replaced_after_admission() {
        let home = tempfile::tempdir().unwrap();
        let held = parent_fixture(home.path());
        publication_parent(home.path(), &held).unwrap();
        let path = home.path().join(".mlstack/components");
        let retained = home.path().join("retained-during-stage");
        fs::rename(&path, &retained).unwrap();
        DirBuilder::new().mode(0o700).create(&path).unwrap();
        assert_eq!(
            publication_parent(home.path(), &held).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert!(!path.join("llama-cpp").exists());
        assert!(!retained.join("llama-cpp").exists());
        for (read_only, no_exec) in [(true, false), (false, true), (true, true)] {
            assert_eq!(
                require_volume(read_only, no_exec).unwrap_err().kind(),
                ErrorKind::PermissionDenied
            );
        }
    }

    #[test]
    fn review_and_early_stop_never_create_the_managed_directory() {
        let home = tempfile::tempdir().unwrap();
        let info = review(home.path()).unwrap();
        assert!(!info.existing);
        assert_eq!(info.archive_bytes, 44_403_219);
        assert_eq!(info.installed_bytes, 203_835_146);
        assert!(info.estimated_disk_bytes >= info.archive_bytes + info.installed_bytes);
        let result = install::<File>(home.path(), || panic!("unexpected input"), || true, |_| {});
        assert_eq!(result.unwrap_err().kind(), ErrorKind::Interrupted);
        assert!(!home.path().join(".mlstack").exists());
    }

    #[test]
    fn occupied_destination_including_broken_link_never_opens_input() {
        let home = tempfile::tempdir().unwrap();
        let dir = parent_fixture(home.path());
        let occupied = fd_path(&dir).join("llama-cpp");
        symlink("unresolved", &occupied).unwrap();
        assert!(review(home.path()).unwrap().existing);
        let blocked = install::<File>(home.path(), || panic!("unexpected input"), || false, |_| {});
        assert_eq!(blocked.unwrap_err().kind(), ErrorKind::AlreadyExists);
        assert_eq!(fs::read_link(occupied).unwrap(), Path::new("unresolved"));
    }

    #[test]
    fn kernel_commit_does_not_replace_an_empty_peer_directory() {
        let home = tempfile::tempdir().unwrap();
        let dir = parent_fixture(home.path());
        let root = fd_path(&dir);
        let stage = root.join("stage");
        fs::create_dir(&stage).unwrap();
        let peer = root.join("llama-cpp");
        fs::create_dir(&peer).unwrap();
        let original = identity(&directory(&peer).unwrap()).unwrap();
        assert_eq!(
            commit(&dir, &stage).unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(identity(&directory(&peer).unwrap()).unwrap(), original);
        assert!(stage.is_dir());
    }

    #[test]
    fn input_requires_exact_bytes_retries_interrupted_read_and_rejects_trailing_content() {
        let input = b"rusty";
        let sha = hex_bytes(&Sha256::digest(input));
        let mut destination = Vec::new();
        let mut scratch = [0_u8; 2];
        let mut interrupted = false;
        let mut cursor = Cursor::new(input);
        let mut retry = |buf: &mut [u8]| {
            if !std::mem::replace(&mut interrupted, true) {
                return Err(ErrorKind::Interrupted.into());
            }
            cursor.read(buf)
        };
        let mut observed = Vec::new();
        let mut reader = TestReader(&mut retry);
        transfer(
            &mut reader,
            &mut destination,
            5,
            &sha,
            &mut scratch,
            &|| false,
            |n| observed.push(n),
        )
        .unwrap();
        assert_eq!(observed, [5]);
        assert_eq!(destination, input);
        for invalid_input in [&b"rust"[..], &b"rUSTY"[..], &b"rusty!"[..]] {
            let result = transfer(
                invalid_input,
                io::sink(),
                5,
                &sha,
                &mut scratch,
                &|| false,
                |_| {},
            );
            assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidData);
        }
    }

    struct TestReader<'a, F>(&'a mut F);

    impl<F: FnMut(&mut [u8]) -> io::Result<usize>> Read for TestReader<'_, F> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            (self.0)(buf)
        }
    }
}
