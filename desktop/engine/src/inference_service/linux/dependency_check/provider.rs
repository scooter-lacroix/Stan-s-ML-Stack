use super::trace::{self, Source};
use std::{
    fs::{self, File, Metadata, OpenOptions},
    io,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
};
const ROCM_LIB: &str = "/opt/rocm-7.2.1/lib";
const PRELOAD: &str = "/etc/ld.so.preload";
const CACHE: &str = "/etc/ld.so.cache";

#[derive(Debug, PartialEq, Eq)]
struct Stamp(u64, u64, u32, u32, u64, u64, (i64, i64), (i64, i64));

fn stamp(meta: &Metadata) -> Stamp {
    Stamp(
        meta.dev(),
        meta.ino(),
        meta.mode(),
        meta.uid(),
        meta.nlink(),
        meta.len(),
        (meta.mtime(), meta.mtime_nsec()),
        (meta.ctime(), meta.ctime_nsec()),
    )
}
fn untrusted() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "Unverified native loader provider.",
    )
}
fn trusted(meta: &Metadata) -> bool {
    meta.uid() == 0 && meta.mode() & 0o022 == 0
}
fn system_path(path: &Path) -> bool {
    ["/usr/lib", "/usr/lib64", "/lib", "/lib64"]
        .iter()
        .any(|base| path.starts_with(base))
}

/// The already-required system administrator boundary, not a caller path.
fn require_admin_dirs(path: &Path, allow_absent: bool) -> io::Result<()> {
    if !path.is_absolute() {
        return Err(untrusted());
    }
    for parent in path.ancestors().skip(1) {
        let m = match fs::symlink_metadata(parent) {
            Ok(value) => value,
            Err(error) if allow_absent && error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        let merged_usr = (parent == Path::new("/lib") || parent == Path::new("/lib64"))
            && m.is_symlink()
            && m.uid() == 0
            && match fs::read_link(parent)?.as_path().to_str() {
                Some("usr/lib" | "/usr/lib") => parent == Path::new("/lib"),
                Some("usr/lib64" | "/usr/lib64") => parent == Path::new("/lib64"),
                _ => false,
            };
        if (!m.is_dir() || !trusted(&m)) && !merged_usr {
            return Err(untrusted());
        }
    }
    Ok(())
}

struct SystemFile {
    path: PathBuf,
    canonical: PathBuf,
    metadata: Stamp,
    file: File,
}

impl SystemFile {
    fn open(path: &Path, allowed: impl FnOnce(&Path) -> bool) -> io::Result<Self> {
        let canonical = path.canonicalize()?;
        if !allowed(&canonical) {
            return Err(untrusted());
        }
        require_admin_dirs(path, false)?;
        require_admin_dirs(&canonical, false)?;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(&canonical)?;
        let meta = file.metadata()?;
        if !meta.is_file() || !trusted(&meta) || meta.mode() & 0o6000 != 0 {
            return Err(untrusted());
        }
        let value = Self {
            path: path.into(),
            canonical,
            metadata: stamp(&meta),
            file,
        };
        value.check()?;
        Ok(value)
    }

    fn check(&self) -> io::Result<()> {
        require_admin_dirs(&self.path, false)?;
        require_admin_dirs(&self.canonical, false)?;
        let actual = self.path.canonicalize()?;
        if actual != self.canonical
            || stamp(&self.file.metadata()?) != self.metadata
            || stamp(&fs::symlink_metadata(actual)?) != self.metadata
        {
            return Err(untrusted());
        }
        Ok(())
    }

    fn same_at(&self, path: &Path) -> io::Result<bool> {
        self.check()?;
        require_admin_dirs(path, false)?;
        Ok(path.canonicalize()? == self.canonical && stamp(&path.metadata()?) == self.metadata)
    }

    fn optional(path: &Path, allowed: impl FnOnce(&Path) -> bool) -> io::Result<Option<Self>> {
        match Self::open(path, allowed) {
            Ok(value) => Ok(Some(value)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                // Dangling or inaccessible existing paths are not absence.
                Self::absent(path)?;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    fn absent(path: &Path) -> io::Result<()> {
        // In the negative case do not let a writable/symlinked provider
        // parent become trusted just because the leaf was absent at review.
        require_admin_dirs(path, true)?;
        match fs::symlink_metadata(path) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
            Ok(_) => Err(untrusted()),
        }
    }
}

pub(super) struct Context {
    interpreter: SystemFile,
    preload: Option<SystemFile>,
    cache: Option<SystemFile>,
    rocm: Vec<(&'static str, Option<SystemFile>)>,
}

impl Context {
    pub(super) fn admit() -> io::Result<Self> {
        let interpreter = SystemFile::open(Path::new(trace::INTERPRETER), system_path)?;
        let preload = SystemFile::optional(Path::new(PRELOAD), |p| p == Path::new(PRELOAD))?;
        if preload.as_ref().is_some_and(|entry| entry.metadata.5 != 0) {
            // Do not inspect contents or opt into administrator interposition.
            return Err(untrusted());
        }
        let cache = SystemFile::optional(Path::new(CACHE), |p| p == Path::new(CACHE))?;
        let rocm = trace::ROCM
            .iter()
            .map(|&(soname, _)| {
                let path = Path::new(ROCM_LIB).join(soname);
                SystemFile::optional(&path, |p| p.starts_with(ROCM_LIB))
                    .map(|entry| (soname, entry))
            })
            .collect::<io::Result<_>>()?;
        Ok(Self {
            interpreter,
            preload,
            cache,
            rocm,
        })
    }

    pub(super) fn check_all(&self) -> io::Result<()> {
        self.interpreter.check()?;
        for (name, pin) in [(PRELOAD, &self.preload), (CACHE, &self.cache)] {
            match pin {
                Some(pin) => pin.check()?,
                None => SystemFile::absent(Path::new(name))?,
            }
        }
        for (soname, pin) in &self.rocm {
            match pin {
                Some(pin) => pin.check()?,
                None => SystemFile::absent(&Path::new(ROCM_LIB).join(soname))?,
            }
        }
        Ok(())
    }

    pub(super) fn authorize(
        &self,
        source: Source,
        soname: &str,
        path: &Path,
        alias: &Path,
    ) -> bool {
        let result = match source {
            // Held owner files and expected alias chains are checked before and
            // after tracing the original native loader; never admit another path.
            Source::OwnedAlias => return path == alias.join(soname),
            Source::ApprovedRocm if path.starts_with(ROCM_LIB) => self
                .rocm
                .iter()
                .find(|(name, _)| *name == soname)
                .and_then(|(_, pin)| pin.as_ref())
                .map_or(Ok(false), |held| held.same_at(path)),
            Source::System if path == Path::new(trace::INTERPRETER) => {
                self.interpreter.same_at(path)
            }
            Source::System => SystemFile::open(path, system_path).map(|_| true),
            Source::ApprovedRocm => return false,
        };
        result.unwrap_or(false)
    }
}
