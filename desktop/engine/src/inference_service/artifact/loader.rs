//! Launch aliases retain open file identity without copying the pinned payload.
//! File descriptors stay close-on-exec in the app; the same-UID worker uses
//! its private aliases to the parent's /proc descriptor entries.
use std::{
    ffi::CString,
    fs::{self, File, Metadata, Permissions},
    io,
    mem::MaybeUninit,
    os::{
        fd::AsRawFd,
        unix::{
            ffi::OsStrExt,
            fs::{symlink, MetadataExt, PermissionsExt},
        },
    },
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::inference_service) struct Stamp {
    dev: u64,
    ino: u64,
    links: u64,
    owner: u32,
    mode: u32,
    len: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl Stamp {
    pub(super) fn new(meta: &Metadata) -> Self {
        Self {
            dev: meta.dev(),
            ino: meta.ino(),
            links: meta.nlink(),
            owner: meta.uid(),
            mode: meta.mode(),
            len: meta.len(),
            modified: (meta.mtime(), meta.mtime_nsec()),
            changed: (meta.ctime(), meta.ctime_nsec()),
        }
    }

    fn matches(self, meta: libc::stat) -> bool {
        self == Self {
            dev: meta.st_dev,
            ino: meta.st_ino,
            links: meta.st_nlink,
            owner: meta.st_uid,
            mode: meta.st_mode,
            len: meta.st_size as u64,
            modified: (meta.st_mtime, meta.st_mtime_nsec),
            changed: (meta.st_ctime, meta.st_ctime_nsec),
        }
    }
}

pub(in crate::inference_service) struct PinnedFile {
    pub(super) file: File,
    pub(super) stamp: Stamp,
}

impl PinnedFile {
    pub(super) fn check_named(&self, path: &Path) -> io::Result<()> {
        if Stamp::new(&self.file.metadata()?) != self.stamp
            || Stamp::new(&fs::symlink_metadata(path)?) != self.stamp
        {
            return Err(io::Error::from_raw_os_error(libc::ESTALE));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::inference_service) fn fixture(file: File) -> Self {
        let stamp = Stamp::new(&file.metadata().expect("regular fixture"));
        Self { file, stamp }
    }
}

pub(in crate::inference_service) struct Loader {
    private: tempfile::TempDir,
    bin: PathBuf,
    lib: PathBuf,
}

pub(in crate::inference_service) struct Checks(Vec<(CString, Stamp)>);

pub(in crate::inference_service) fn private_launch_dir(
    prefix: &str,
) -> io::Result<tempfile::TempDir> {
    tempfile::Builder::new()
        .prefix(prefix)
        .permissions(Permissions::from_mode(0o700))
        .tempdir_in("/tmp")
}

impl Loader {
    pub(super) fn new(
        executable: &PinnedFile,
        libraries: &[(&'static str, PinnedFile)],
        links: &[(&str, &str)],
    ) -> io::Result<(Self, Checks)> {
        let private = private_launch_dir("rusty-llama-loader-")?;
        let bin_dir = private.path().join("bin");
        let lib = private.path().join("lib");
        fs::create_dir(&bin_dir)?;
        fs::create_dir(&lib)?;
        let bin = bin_dir.join("llama-server");
        let parent = PathBuf::from(format!("/proc/{}/fd", std::process::id()));
        let mut checks = Checks(Vec::with_capacity(libraries.len() + 1));
        add_alias(&bin, executable, &parent, &mut checks)?;
        for (name, file) in libraries {
            add_alias(&lib.join(name), file, &parent, &mut checks)?;
        }
        for (name, target) in links {
            symlink(target, lib.join(name))?;
        }
        Ok((Self { private, bin, lib }, checks))
    }

    pub(in crate::inference_service) fn executable(&self) -> &Path {
        &self.bin
    }

    pub(in crate::inference_service) fn libraries(&self) -> &Path {
        &self.lib
    }

    pub(in crate::inference_service) fn directory(&self) -> &Path {
        self.private.path()
    }
}

fn add_alias(
    alias: &Path,
    file: &PinnedFile,
    parent: &Path,
    checks: &mut Checks,
) -> io::Result<()> {
    symlink(parent.join(file.file.as_raw_fd().to_string()), alias)?;
    checks.add(alias, file.stamp)
}

impl Checks {
    pub(in crate::inference_service) fn add_verified_metadata(
        &mut self,
        alias: &Path,
        metadata: &Metadata,
    ) -> io::Result<()> {
        self.add(alias, Stamp::new(metadata))
    }

    fn add(&mut self, alias: &Path, stamp: Stamp) -> io::Result<()> {
        self.0
            .push((CString::new(alias.as_os_str().as_bytes())?, stamp));
        Ok(())
    }

    // Called immediately before exec. Prove the child's actual ability to
    // read every checked alias as well as its identity, without any I/O on
    // inherited long-lived FDs and without allocation in the fork callback.
    pub(in crate::inference_service) fn verify_in_child(&self) -> io::Result<()> {
        for (alias, stamp) in &self.0 {
            // SAFETY: known NUL-terminated owned alias. The open/fstat/close
            // calls are async-signal-safe. The fd is always closed below.
            let opened = unsafe {
                libc::open(
                    alias.as_ptr(),
                    libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NONBLOCK,
                )
            };
            if opened < 0 {
                return Err(io::Error::from_raw_os_error(libc::EACCES));
            }
            let mut meta = MaybeUninit::<libc::stat>::uninit();
            // SAFETY: live owned fd and writable output.
            let query = unsafe { libc::fstat(opened, meta.as_mut_ptr()) };
            // SAFETY: unique fd from the synchronous open; never inherited.
            unsafe { libc::close(opened) };
            if query != 0 {
                return Err(io::Error::from_raw_os_error(libc::EACCES));
            }
            // SAFETY: fstat succeeded and filled the output.
            if !stamp.matches(unsafe { meta.assume_init() }) {
                return Err(io::Error::from_raw_os_error(libc::ESTALE));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
