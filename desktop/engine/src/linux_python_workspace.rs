//! Explicit preparation of one CLI-compatible per-user Python workspace.
//! This does not install Rusty Core, ROCm, modules, or a service.
mod process;
mod python;

use serde::Serialize;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{symlink, DirBuilderExt, MetadataExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
    time::Duration,
};

const STACK: &str = ".mlstack";
const ENVS: &str = "envs";
const STORE: &str = ".desktop-workspaces";
const NAME: &str = "desktop-workspace";
const DESTINATION: &str = "~/.mlstack/envs/desktop-workspace";
const PREPARED: &str = ".rusty-desktop-prepared-v1";
const VERIFIED: &str = ".rusty-desktop-verified-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ReviewState {
    CanPrepare,
    PreviouslyPrepared,
    ExistingUnmanaged,
    Interrupted,
    PythonUnavailable,
    DestinationUnavailable,
    Unverified,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Review {
    pub state: ReviewState,
    pub destination: &'static str,
    pub python_version: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Progress {
    CreatingEnvironment,
    SeedingPip,
    Verifying,
    Publishing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Outcome {
    Prepared,
    Stopped,
    PublishedUnverified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Error {
    NotReviewable,
    Stale,
    UnsafeDestination,
    PythonUnavailable,
    PythonFailed,
    Unverified,
    TimedOut,
    Stopped,
    CleanupUncertain,
    StageRetained,
    StorageUnavailable,
}

/// Not a wire object; carries native open evidence for the reviewed target.
pub struct ReviewedTarget {
    facts: Review,
    route: Route,
    runtime: Option<python::Python>,
}

impl ReviewedTarget {
    pub fn facts(&self) -> &Review {
        &self.facts
    }
}

struct Directory {
    file: File,
    path: PathBuf,
    identity: (u64, u64),
}
impl Directory {
    fn open(at: &Path, path: PathBuf) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(at)?;
        let meta = file.metadata()?;
        // SAFETY: reading the effective UID has no parameters or side effects.
        let uid = unsafe { libc::geteuid() };
        if uid == 0 || !meta.is_dir() || meta.uid() != uid || meta.mode() & 0o022 != 0 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(Self {
            file,
            path,
            identity: (meta.dev(), meta.ino()),
        })
    }

    fn names(&self, name: &str) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", self.file.as_raw_fd())).join(name)
    }

    fn open_child(&self, name: &str) -> io::Result<Self> {
        Self::open(&self.names(name), self.path.join(name))
    }

    fn optional(&self, name: &str) -> Result<Option<Self>, Error> {
        match self.open_child(name) {
            Ok(dir) => Ok(Some(dir)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(_) => Err(Error::UnsafeDestination),
        }
    }

    fn new_child(&self, name: &str) -> Result<Self, Error> {
        fs::DirBuilder::new()
            .mode(0o700)
            .create(self.names(name))
            .map_err(|e| {
                if e.kind() == io::ErrorKind::AlreadyExists {
                    Error::Stale
                } else {
                    Error::StorageUnavailable
                }
            })?;
        self.open_child(name).map_err(|_| Error::UnsafeDestination)
    }

    fn check(&self) -> Result<(), Error> {
        if Self::open(&self.path, self.path.clone()).is_ok_and(|now| now.identity == self.identity)
        {
            Ok(())
        } else {
            Err(Error::Stale)
        }
    }

    fn check_volume(&self) -> Result<(), Error> {
        check_volume_flags(volume_flags(&self.file)?)
    }
}

fn volume_flags(file: &File) -> Result<u64, Error> {
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: the borrowed descriptor and writable output outlive this call.
    if unsafe { libc::fstatvfs(file.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
        return Err(Error::StorageUnavailable);
    }
    // SAFETY: fstatvfs initialized the structure when it returned success.
    Ok(unsafe { stat.assume_init() }.f_flag)
}

fn check_volume_flags(flags: u64) -> Result<(), Error> {
    if flags & (libc::ST_RDONLY | libc::ST_NOEXEC) != 0 {
        return Err(Error::UnsafeDestination);
    }
    Ok(())
}

struct Route {
    home: Directory,
    stack: Option<Directory>,
    envs: Option<Directory>,
    store: Option<Directory>,
}
impl Route {
    fn open(home: &Path) -> Result<Self, Error> {
        let home = home.canonicalize().map_err(|_| Error::UnsafeDestination)?;
        let home = Directory::open(&home, home.clone()).map_err(|_| Error::UnsafeDestination)?;
        if !fs::metadata(home.names(".")).is_ok_and(|m| (m.dev(), m.ino()) == home.identity) {
            return Err(Error::UnsafeDestination);
        }
        let stack = home.optional(STACK)?;
        let envs = stack
            .as_ref()
            .map(|root| root.optional(ENVS))
            .transpose()?
            .flatten();
        let store = stack
            .as_ref()
            .map(|root| root.optional(STORE))
            .transpose()?
            .flatten();
        Ok(Self {
            home,
            stack,
            envs,
            store,
        })
    }

    fn stamp(&self) -> [(u64, u64); 4] {
        [
            Some(&self.home),
            self.stack.as_ref(),
            self.envs.as_ref(),
            self.store.as_ref(),
        ]
        .map(|dir| dir.map_or((0, 0), |d| d.identity))
    }

    fn qualify(&self, check: &impl Fn(&Directory) -> Result<(), Error>) -> Result<(), Error> {
        let fallback = self.stack.as_ref().unwrap_or(&self.home);
        let envs = self.envs.as_ref().unwrap_or(fallback);
        let store = self.store.as_ref().unwrap_or(fallback);
        check(envs)?;
        if !std::ptr::eq(envs, store) {
            check(store)?;
        }
        Ok(())
    }

    fn complete(self, check: &impl Fn(&Directory) -> Result<(), Error>) -> Result<Complete, Error> {
        // A mount can be remounted read-only/noexec without moving its inode.
        // Qualify both leaves (or their nearest anchors) before any mkdir.
        self.qualify(check)?;
        let create = |parent: &Directory, name| -> Result<Directory, Error> {
            parent.check()?;
            check(parent)?;
            let made = parent.new_child(name)?;
            check(&made)?;
            Ok(made)
        };
        let stack = match self.stack {
            Some(dir) => dir,
            None => create(&self.home, STACK)?,
        };
        let envs = match self.envs {
            Some(dir) => dir,
            None => create(&stack, ENVS)?,
        };
        let store = match self.store {
            Some(dir) => dir,
            None => create(&stack, STORE)?,
        };
        Ok(Complete {
            home: self.home,
            stack,
            envs,
            store,
        })
    }
}

struct Complete {
    home: Directory,
    stack: Directory,
    envs: Directory,
    store: Directory,
}

impl Complete {
    fn check(&self, generation: &Directory) -> Result<(), Error> {
        for d in [&self.home, &self.stack, &self.envs, &self.store, generation] {
            d.check()?;
        }
        self.envs.check_volume()?;
        self.store.check_volume()?;
        generation.check_volume()
    }
}

fn poll(canceled: &impl Fn() -> bool) -> Result<(), Error> {
    if canceled() {
        Err(Error::Stopped)
    } else {
        Ok(())
    }
}

fn exists(at: &Directory, leaf: &str) -> Result<bool, Error> {
    match fs::symlink_metadata(at.names(leaf)) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(_) => Err(Error::UnsafeDestination),
    }
}

fn reader(dir: &Directory, record: &str) -> Option<String> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(dir.names(record))
        .ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file()
        || meta.uid() != dir.file.metadata().ok()?.uid()
        || meta.mode() & 0o077 != 0
        || meta.nlink() != 1
        || meta.len() > 256
    {
        return None;
    }
    let mut result = String::new();
    file.take(257).read_to_string(&mut result).ok()?;
    (result.len() <= 256).then_some(result)
}

fn content(generation: &Directory, version: &str) -> String {
    format!(
        "rusty-desktop-workspace-v1 {} {} {version}\n",
        generation.identity.0, generation.identity.1
    )
}

fn generation_name(name: &str) -> bool {
    name.strip_prefix("workspace-").is_some_and(|tail| {
        tail.len() == 32
            && tail
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

fn target(name: &str) -> PathBuf {
    Path::new("..").join(STORE).join(name)
}

fn existing(route: &Route) -> Result<Option<(ReviewState, Option<&'static str>)>, Error> {
    let Some(envs) = &route.envs else {
        return Ok(None);
    };
    if !exists(envs, NAME)? {
        return Ok(None);
    }
    let external = || Some((ReviewState::ExistingUnmanaged, None));
    let (Some(store), Ok(link)) = (&route.store, fs::read_link(envs.names(NAME))) else {
        return Ok(external());
    };
    let Some(name) = link
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| generation_name(name))
    else {
        return Ok(external());
    };
    if link != target(name) {
        return Ok(external());
    }
    let Ok(generation) = store.open_child(name) else {
        return Ok(Some((ReviewState::Interrupted, None)));
    };
    let version = ["3.12", "3.13"].into_iter().find(|v| {
        reader(&generation, PREPARED).is_some_and(|data| data == content(&generation, v))
    });
    let verified = version.is_some_and(|v| {
        reader(&generation, VERIFIED).is_some_and(|data| data == content(&generation, v))
    });
    Ok(Some((
        if verified {
            ReviewState::PreviouslyPrepared
        } else {
            ReviewState::Interrupted
        },
        version,
    )))
}

pub fn review_target(home: &Path, canceled: &impl Fn() -> bool) -> Result<ReviewedTarget, Error> {
    review_target_with_volume(home, canceled, &Directory::check_volume)
}

fn review_target_with_volume(
    home: &Path,
    canceled: &impl Fn() -> bool,
    check_volume: &impl Fn(&Directory) -> Result<(), Error>,
) -> Result<ReviewedTarget, Error> {
    poll(canceled)?;
    let route = Route::open(home)?;
    let (state, version, runtime) = if let Some((state, version)) = existing(&route)? {
        (state, version, None)
    } else if route.qualify(check_volume).is_err() {
        (ReviewState::DestinationUnavailable, None, None)
    } else {
        match python::Python::discover() {
            Ok(Some(runtime)) => match runtime.capability(canceled) {
                Ok(()) => (
                    ReviewState::CanPrepare,
                    Some(runtime.version),
                    Some(runtime),
                ),
                Err(error @ (Error::Stopped | Error::CleanupUncertain)) => return Err(error),
                Err(_) => (ReviewState::Unverified, None, None),
            },
            Ok(None) => (ReviewState::PythonUnavailable, None, None),
            Err(_) => (ReviewState::Unverified, None, None),
        }
    };
    poll(canceled)?;
    Ok(ReviewedTarget {
        facts: Review {
            state,
            destination: DESTINATION,
            python_version: version,
        },
        route,
        runtime,
    })
}

fn write_marker(dir: &Directory, record: &str, version: &str) -> Result<(), Error> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(dir.names(record))
        .map_err(|_| Error::StorageUnavailable)?;
    file.write_all(content(dir, version).as_bytes())
        .and_then(|()| file.sync_all())
        .and_then(|()| dir.file.sync_all())
        .map_err(|_| Error::StorageUnavailable)
}

struct Attempt<'a> {
    parent: &'a Directory,
    generation: Directory,
    name: String,
}

impl Attempt<'_> {
    fn check_owner(&self) -> Result<(), Error> {
        self.parent.check().map_err(|_| Error::StageRetained)?;
        if self
            .parent
            .open_child(&self.name)
            .is_ok_and(|same| same.identity == self.generation.identity)
        {
            Ok(())
        } else {
            Err(Error::StageRetained)
        }
    }

    fn rollback(&self) -> Result<(), Error> {
        self.check_owner()?;
        // Use the held generation for content cleanup. Never recursively
        // remove a path obtained by resolving the original staging name.
        let mount = mount_identity(&self.generation.file)?;
        remove_owned_contents(&self.generation.file, mount, 0, &mut 10_240)?;
        self.check_owner()?;
        fs::remove_dir(self.parent.names(&self.name)).map_err(|_| Error::StageRetained)?;
        self.parent
            .file
            .sync_all()
            .map_err(|_| Error::StageRetained)?;
        self.parent.check().map_err(|_| Error::StageRetained)?;
        if exists(self.parent, &self.name).map_err(|_| Error::StageRetained)? {
            return Err(Error::StageRetained);
        }
        Ok(())
    }
}

fn mount_identity(file: &File) -> Result<u64, Error> {
    let mut out = std::mem::MaybeUninit::<libc::statx>::zeroed();
    // SAFETY: AT_EMPTY_PATH queries the held file, with a live output buffer.
    let called = unsafe {
        libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH | libc::AT_SYMLINK_NOFOLLOW,
            libc::STATX_MNT_ID,
            out.as_mut_ptr(),
        )
    };
    if called != 0 {
        return Err(Error::StageRetained);
    }
    // SAFETY: the kernel initialized the buffer, gated by its result mask.
    let out = unsafe { out.assume_init() };
    if out.stx_mask & libc::STATX_MNT_ID == 0 {
        return Err(Error::StageRetained);
    }
    Ok(out.stx_mnt_id)
}

fn remove_owned_contents(dir: &File, mount: u64, depth: u8, budget: &mut u32) -> Result<(), Error> {
    if depth > 32 {
        return Err(Error::StageRetained);
    }
    let at = PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd()));
    let open = |p: &Path| {
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_PATH | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(p)
    };
    let owner = dir.metadata().map_err(|_| Error::StageRetained)?.uid();
    for entry in fs::read_dir(at).map_err(|_| Error::StageRetained)? {
        *budget = budget.checked_sub(1).ok_or(Error::StageRetained)?;
        let path = entry.map_err(|_| Error::StageRetained)?.path();
        let held = open(&path).map_err(|_| Error::StageRetained)?;
        let meta = held.metadata().map_err(|_| Error::StageRetained)?;
        if meta.uid() != owner || mount_identity(&held)? != mount {
            // A different owner or a bind mount is not this attempt's data.
            return Err(Error::StageRetained);
        }
        if meta.is_dir() {
            remove_owned_contents(&held, mount, depth + 1, budget)?;
        }
        let named = open(&path).map_err(|_| Error::StageRetained)?;
        let identity = named.metadata().map_err(|_| Error::StageRetained)?;
        if (identity.dev(), identity.ino(), identity.mode())
            != (meta.dev(), meta.ino(), meta.mode())
            || mount_identity(&named)? != mount
        {
            return Err(Error::StageRetained);
        }
        // Only a nonrecursive unlink/rmdir. A concurrent replacement
        // containing unrelated files is never recursively deleted here.
        (if meta.is_dir() {
            fs::remove_dir(path)
        } else {
            fs::remove_file(path)
        })
        .map_err(|_| Error::StageRetained)?;
    }
    Ok(())
}

fn attempt(parent: &Directory) -> Result<Attempt<'_>, Error> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|_| Error::Unverified)?;
    let name = [
        "workspace-",
        &bytes.iter().map(|b| format!("{b:02x}")).collect::<String>(),
    ]
    .concat();
    fs::DirBuilder::new()
        .mode(0o700)
        .create(parent.names(&name))
        .map_err(|err| {
            if err.kind() == io::ErrorKind::AlreadyExists {
                Error::Stale
            } else {
                Error::StorageUnavailable
            }
        })?;
    let generation = parent.open_child(&name).map_err(|_| Error::StageRetained)?;
    Ok(Attempt {
        parent,
        generation,
        name,
    })
}

fn check_new_site(generation: &Directory, version: &str) -> Result<(), Error> {
    let lib = generation
        .open_child("lib")
        .map_err(|_| Error::PythonFailed)?;
    let folder = lib
        .open_child(&format!("python{version}"))
        .map_err(|_| Error::PythonFailed)?;
    let site = folder
        .open_child("site-packages")
        .map_err(|_| Error::PythonFailed)?;
    if fs::read_dir(site.names("."))
        .map_err(|_| Error::PythonFailed)?
        .next()
        .is_some()
    {
        return Err(Error::PythonFailed);
    }
    let cfg =
        fs::read_to_string(generation.names("pyvenv.cfg")).map_err(|_| Error::PythonFailed)?;
    if !cfg
        .lines()
        .any(|line| line == "include-system-site-packages = false")
    {
        return Err(Error::PythonFailed);
    }
    Ok(())
}

pub fn prepare_reviewed(
    home: &Path,
    reviewed: ReviewedTarget,
    canceled: &impl Fn() -> bool,
    progress: &impl Fn(Progress),
) -> Result<Outcome, Error> {
    match prepare(home, reviewed, canceled, progress) {
        Err(Error::Stopped) => Ok(Outcome::Stopped),
        result => result,
    }
}

fn prepare(
    home: &Path,
    reviewed: ReviewedTarget,
    canceled: &impl Fn() -> bool,
    progress: &impl Fn(Progress),
) -> Result<Outcome, Error> {
    poll(canceled)?;
    if reviewed.facts.state != ReviewState::CanPrepare {
        return Err(Error::NotReviewable);
    }
    let runtime = reviewed.runtime.ok_or(Error::PythonUnavailable)?;
    runtime.check()?;
    let route = Route::open(home)?;
    if route.home.path != reviewed.route.home.path
        || route.stamp() != reviewed.route.stamp()
        || existing(&route)?.is_some()
    {
        return Err(Error::Stale);
    }
    poll(canceled)?;
    let route = route.complete(&Directory::check_volume)?;
    route.store.check_volume()?;
    route.envs.check_volume()?;
    let owned = attempt(&route.store)?;
    let generation = &owned.generation;
    let verify_target = || {
        route.check(generation)?;
        runtime.check()
    };
    let link = target(&owned.name);
    let prepublish = || -> Result<python::Proof, Error> {
        verify_target()?;
        progress(Progress::CreatingEnvironment);
        verify_target()?;
        process::run(
            &runtime.exe,
            &[
                "-I",
                "-S",
                "-B",
                "-m",
                "venv",
                "--without-pip",
                "--copies",
                ".",
            ],
            &generation.file,
            &generation.path,
            Duration::from_secs(30),
            canceled,
        )?;
        check_new_site(generation, runtime.version)?;
        verify_target()?;
        let exe = generation.path.join("bin/python");
        progress(Progress::SeedingPip);
        verify_target()?;
        process::run(
            &exe,
            &["-I", "-B", "-m", "ensurepip", "--upgrade", "--default-pip"],
            &generation.file,
            &generation.path,
            Duration::from_secs(90),
            canceled,
        )?;
        progress(Progress::Verifying);
        let proof = python::verify(
            &exe,
            &generation.path,
            runtime.version,
            &generation.file,
            canceled,
        )?;
        write_marker(generation, PREPARED, runtime.version)?;
        verify_target()?;
        progress(Progress::Publishing);
        poll(canceled)?;
        verify_target()?;
        route
            .store
            .file
            .sync_all()
            .map_err(|_| Error::StorageUnavailable)?;
        poll(canceled)?;
        proof.check_root(&generation.path)?;
        verify_target()?;
        // A no-replace kernel operation; there is no cancellable write
        // after successful publication inside this closure.
        symlink(&link, route.envs.names(NAME)).map_err(|e| {
            if e.kind() == io::ErrorKind::AlreadyExists {
                Error::Stale
            } else {
                Error::StorageUnavailable
            }
        })?;
        Ok(proof)
    };
    let proof = match prepublish() {
        Ok(proof) => proof,
        Err(Error::CleanupUncertain) => return Err(Error::CleanupUncertain),
        Err(error) => {
            // Only confirm cancellation after the owned stage has been
            // verified absent. A retained stage is not a live process error.
            owned.rollback()?;
            return Err(error);
        }
    };
    // Commit point: never erase a name someone may already have started
    // using. After this, Stop cannot misreport a canceled installation.
    let confirm = || -> Result<(), Error> {
        route
            .envs
            .file
            .sync_all()
            .map_err(|_| Error::StorageUnavailable)?;
        verify_target()?;
        if fs::read_link(route.envs.names(NAME)).ok().as_ref() != Some(&link) {
            return Err(Error::Stale);
        }
        // Never execute code after making the generation visible. Reopen the
        // CLI-facing interpreter, pip origin and configuration read-only and
        // compare them with the original held prepublication proof.
        proof.check_root(&route.envs.names(NAME))?;
        verify_target()?;
        if fs::read_link(route.envs.names(NAME)).ok().as_ref() != Some(&link) {
            return Err(Error::Stale);
        }
        write_marker(generation, VERIFIED, runtime.version)
    };
    Ok(if confirm().is_ok() {
        Outcome::Prepared
    } else {
        Outcome::PublishedUnverified
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::cell::{Cell, RefCell};

    const PYTHON_SHA: &str = "23bc148d2b48964b621c5561ff2b81c1d9c7b717967a7491efbf12f4304882b5";
    const PIP_SHA: &str = "2b1292bc2a127072db0647d3f97cf5f335b08b6a430aa1cc4066d99fdd628c8a";
    const PIP_WHEEL: &str = "lib/python3.12/ensurepip/_bundled/pip-26.2.2-py3-none-any.whl";

    fn reviewed(home: &Path, exe: PathBuf) -> ReviewedTarget {
        ReviewedTarget {
            facts: Review {
                state: ReviewState::CanPrepare,
                destination: DESTINATION,
                python_version: Some("3.12"),
            },
            route: Route::open(home).unwrap(),
            runtime: Some(python::Python::fixture(exe)),
        }
    }

    #[test]
    fn noexec_or_readonly_never_offer_review_or_mkdir() {
        let home = tempfile::tempdir().unwrap();
        for denied in [libc::ST_NOEXEC, libc::ST_RDONLY] {
            let checks = RefCell::new(Vec::new());
            let undeliverable = |dir: &Directory| {
                checks.borrow_mut().push(dir.path.clone());
                check_volume_flags(denied)
            };
            let review = review_target_with_volume(home.path(), &|| false, &undeliverable).unwrap();
            assert_eq!(review.facts().state, ReviewState::DestinationUnavailable);
            assert!(review.runtime.is_none());
            assert!(matches!(
                Route::open(home.path()).unwrap().complete(&undeliverable),
                Err(Error::UnsafeDestination)
            ));
            assert_eq!(*checks.borrow(), [home.path(), home.path()]);
            assert!(!home.path().join(STACK).exists());
        }
        // Read an actual mount's kernel flags too; never remount the host.
        let procfs = File::open("/proc").unwrap();
        let flags = volume_flags(&procfs).unwrap();
        if flags & libc::ST_NOEXEC != 0 {
            assert_eq!(check_volume_flags(flags), Err(Error::UnsafeDestination));
        }
    }

    #[test]
    fn existing_ineligible_store_blocks_env_creation() {
        let home = tempfile::tempdir().unwrap();
        let stack = home.path().join(STACK);
        let store = stack.join(STORE);
        fs::create_dir_all(&store).unwrap();
        let check = |dir: &Directory| {
            if dir.path == store {
                check_volume_flags(libc::ST_NOEXEC)
            } else {
                check_volume_flags(0)
            }
        };
        let review = review_target_with_volume(home.path(), &|| false, &check).unwrap();
        assert_eq!(review.facts().state, ReviewState::DestinationUnavailable);
        assert!(matches!(
            Route::open(home.path()).unwrap().complete(&check),
            Err(Error::UnsafeDestination)
        ));
        assert!(!stack.join(ENVS).exists());
    }

    #[test]
    fn stop_with_the_staging_name_reassigned_preserves_both_and_is_not_terminal_stopped() {
        let home = tempfile::tempdir().unwrap();
        let pending = reviewed(home.path(), PathBuf::from("/usr/bin/false"));
        let stop = Cell::new(false);
        let store = home.path().join(STACK).join(STORE);
        let moved = store.join("externally-moved");
        let actual = RefCell::new(PathBuf::new());
        let result = prepare_reviewed(home.path(), pending, &|| stop.get(), &|step| {
            if step == Progress::CreatingEnvironment {
                let stage = fs::read_dir(&store)
                    .unwrap()
                    .next()
                    .unwrap()
                    .unwrap()
                    .path();
                fs::write(stage.join("held"), b"original").unwrap();
                fs::rename(&stage, &moved).unwrap();
                fs::create_dir(&stage).unwrap();
                fs::write(stage.join("foreign"), b"replacement").unwrap();
                *actual.borrow_mut() = stage;
                stop.set(true);
            }
        });
        assert_eq!(result, Err(Error::StageRetained));
        assert_eq!(fs::read(moved.join("held")).unwrap(), b"original");
        assert_eq!(
            fs::read(actual.borrow().join("foreign")).unwrap(),
            b"replacement"
        );
        assert!(!home.path().join(STACK).join(ENVS).join(NAME).exists());
    }

    #[test]
    fn stop_with_unlink_denied_returns_filesystem_retained() {
        use std::os::unix::fs::PermissionsExt;
        let home = tempfile::tempdir().unwrap();
        let pending = reviewed(home.path(), PathBuf::from("/usr/bin/false"));
        let stop = Cell::new(false);
        let store = home.path().join(STACK).join(STORE);
        let retained = RefCell::new(PathBuf::new());
        let result = prepare_reviewed(home.path(), pending, &|| stop.get(), &|step| {
            if step == Progress::CreatingEnvironment {
                let stage = fs::read_dir(&store)
                    .unwrap()
                    .next()
                    .unwrap()
                    .unwrap()
                    .path();
                fs::write(stage.join("held"), b"retained").unwrap();
                fs::set_permissions(&stage, fs::Permissions::from_mode(0o500)).unwrap();
                *retained.borrow_mut() = stage;
                stop.set(true);
            }
        });
        let retained = retained.into_inner();
        fs::set_permissions(&retained, fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(result, Err(Error::StageRetained));
        assert_eq!(fs::read(retained.join("held")).unwrap(), b"retained");
        assert!(!home.path().join(STACK).join(ENVS).join(NAME).exists());
    }

    #[test]
    fn foreign_existing_env_never_executes_or_writes() {
        let home = tempfile::tempdir().unwrap();
        let foreign = home.path().join(".mlstack/envs/desktop-workspace/bin");
        fs::create_dir_all(&foreign).unwrap();
        fs::write(foreign.join("python"), b"existing user data").unwrap();
        let existing = review_target(home.path(), &|| false).unwrap();
        assert_eq!(existing.facts().state, ReviewState::ExistingUnmanaged);
        assert_eq!(
            prepare_reviewed(home.path(), existing, &|| false, &|_| {}),
            Err(Error::NotReviewable)
        );
        assert_eq!(
            fs::read(foreign.join("python")).unwrap(),
            b"existing user data"
        );
        assert!(!home.path().join(".mlstack/.desktop-workspaces").exists());
    }

    #[test]
    fn changed_route_refused_and_original_target_preserved() {
        let home = tempfile::tempdir().unwrap();
        let pending = reviewed(home.path(), PathBuf::from("/usr/bin/false"));
        let competing = home.path().join(".mlstack/envs/desktop-workspace");
        fs::create_dir_all(&competing).unwrap();
        fs::write(competing.join("keep"), b"external").unwrap();
        assert_eq!(
            prepare_reviewed(home.path(), pending, &|| false, &|_| {}),
            Err(Error::Stale)
        );
        assert_eq!(fs::read(competing.join("keep")).unwrap(), b"external");
        assert!(!home.path().join(".mlstack/.desktop-workspaces").exists());
    }

    #[test]
    fn cancellation_before_admission_and_before_python_does_not_publish() {
        for stop_at_start in [false, true] {
            let home = tempfile::tempdir().unwrap();
            let pending = reviewed(home.path(), PathBuf::from("/usr/bin/false"));
            let stop = Cell::new(stop_at_start);
            let result =
                prepare_reviewed(home.path(), pending, &|| stop.get(), &|_| stop.set(true));
            assert_eq!(result, Ok(Outcome::Stopped));
            assert!(!home.path().join(".mlstack/envs/desktop-workspace").exists());
            let store = home.path().join(".mlstack/.desktop-workspaces");
            if stop_at_start {
                assert!(!store.exists());
            } else {
                assert_eq!(fs::read_dir(store).unwrap().count(), 0);
            }
        }
    }

    #[test]
    fn foreign_symlink_and_app_owned_interruption_are_not_ready() {
        let home = tempfile::tempdir().unwrap();
        let route = Route::open(home.path())
            .unwrap()
            .complete(&Directory::check_volume)
            .unwrap();
        symlink("/usr", route.envs.names(NAME)).unwrap();
        assert_eq!(
            review_target(home.path(), &|| false).unwrap().facts().state,
            ReviewState::ExistingUnmanaged
        );
        fs::remove_file(route.envs.names(NAME)).unwrap();
        symlink(
            target("workspace-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
            route.envs.names(NAME),
        )
        .unwrap();
        assert_eq!(
            review_target(home.path(), &|| false).unwrap().facts().state,
            ReviewState::Interrupted
        );
    }

    #[test]
    #[ignore = "requires the independently pinned private staging interpreter and offline pip wheel"]
    fn managed_venv_and_local_pip_via_the_real_cli_name() {
        let prefix = PathBuf::from(std::env::var_os("RUSTY_QA_PINNED_CPYTHON_PREFIX").expect(
            "set RUSTY_QA_PINNED_CPYTHON_PREFIX to the independently pinned offline test fixture",
        ));
        assert!(prefix.is_absolute());
        let exe = prefix.join("bin/python3.12");
        let digest = |p| {
            Sha256::digest(fs::read(p).unwrap())
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        };
        assert_eq!(digest(&exe), PYTHON_SHA);
        assert_eq!(digest(&prefix.join(PIP_WHEEL)), PIP_SHA);
        let home = tempfile::tempdir().unwrap();
        let other = home.path().join(".mlstack/envs/another");
        fs::create_dir_all(&other).unwrap();
        fs::write(other.join("keep"), b"preserved").unwrap();
        let pending = reviewed(home.path(), exe.clone());
        let steps = RefCell::new(Vec::new());
        let stop = Cell::new(false);
        let result = prepare_reviewed(home.path(), pending, &|| stop.get(), &|phase| {
            steps.borrow_mut().push(phase);
        });
        assert_eq!(result, Ok(Outcome::Prepared), "{:?}", steps.borrow());
        assert_eq!(
            *steps.borrow(),
            [
                Progress::CreatingEnvironment,
                Progress::SeedingPip,
                Progress::Verifying,
                Progress::Publishing
            ]
        );
        let alias = home.path().join(".mlstack/envs/desktop-workspace");
        let canonical = alias.canonicalize().unwrap();
        assert!(canonical.starts_with(home.path().join(".mlstack/.desktop-workspaces")));
        assert_ne!(canonical, alias);
        let pip = fs::read_to_string(alias.join("bin/pip")).unwrap();
        assert!(pip
            .lines()
            .take(3)
            .any(|line| line.contains(canonical.to_str().unwrap())));
        assert_eq!(fs::read(other.join("keep")).unwrap(), b"preserved");
        assert!(!home.path().join(".mlstack/global").exists());
        assert_eq!(
            review_target(home.path(), &|| false).unwrap().facts().state,
            ReviewState::PreviouslyPrepared
        );

        // An explicitly added hook must not be executed by the pinned proof.
        // This hook would exit 89 if site processing ever invoked it.
        fs::write(
            canonical.join("lib/python3.12/site-packages/review-fixture.pth"),
            "import sys; sys.exit(89)\n",
        )
        .unwrap();
        let held = Directory::open(&canonical, canonical.clone()).unwrap();
        let named = python::verify(
            &alias.join("bin/python"),
            &canonical,
            "3.12",
            &held.file,
            &|| false,
        )
        .expect("offline check through canonical named alias, without executing its .pth hook");
        named.check_root(&alias).unwrap();
        let origin = alias.join("lib/python3.12/site-packages/pip/__init__.py");
        let displaced = canonical.join("previous-origin");
        fs::rename(&origin, &displaced).unwrap();
        fs::write(&origin, b"not the checked pip origin").unwrap();
        assert_eq!(named.check_root(&alias), Err(Error::Stale));
        fs::remove_file(&origin).unwrap();
        fs::rename(&displaced, &origin).unwrap();

        // Cancellation kills the admitted owned group, not just the parent
        // interpreter. A surviving child keeps its inherited pipe open and
        // would not permit a confirmed stop.
        let admitted = canonical.join("group-admitted");
        let script = "import sys,subprocess; subprocess.run([sys.executable,'-I','-S','-B','-c',\"from pathlib import Path; import time; Path('group-admitted').touch(); time.sleep(10)\"])";
        let group = process::run(
            &exe,
            &["-I", "-S", "-B", "-c", script],
            &held.file,
            &canonical,
            Duration::from_secs(3),
            &|| admitted.is_file(),
        );
        assert!(admitted.is_file());
        assert_eq!(group, Err(Error::Stopped));

        let other_home = tempfile::tempdir().unwrap();
        let contender = other_home.path().join(".mlstack/envs/desktop-workspace");
        let second = reviewed(other_home.path(), exe);
        let result = prepare_reviewed(other_home.path(), second, &|| false, &|p| {
            if p == Progress::Publishing {
                fs::create_dir(&contender).unwrap();
                fs::write(contender.join("keep"), b"fresh competing environment").unwrap();
            }
        });
        assert_eq!(result, Err(Error::Stale));
        assert_eq!(
            fs::read(contender.join("keep")).unwrap(),
            b"fresh competing environment"
        );
        assert_eq!(
            fs::read_dir(other_home.path().join(".mlstack/.desktop-workspaces"))
                .unwrap()
                .count(),
            0
        );
    }
}
