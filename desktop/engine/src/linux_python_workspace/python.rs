use super::{process, Error};
use std::{
    fs, io,
    os::{
        fd::AsRawFd,
        unix::fs::{MetadataExt, OpenOptionsExt},
    },
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Stamp(u64, u64, u32, u32, u64, i64, i64, i64, i64);

pub(super) fn trusted_path(path: &Path) -> io::Result<Stamp> {
    // No execution from an inherited interpreter/PATH or remapped system tree.
    for parent in path.ancestors().skip(1) {
        let m = fs::symlink_metadata(parent)?;
        if !m.is_dir() || m.uid() != 0 || m.mode() & 0o022 != 0 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
    }
    let m = fs::symlink_metadata(path)?;
    if !m.is_file() || m.uid() != 0 || m.mode() & 0o6022 != 0 {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(stamp(&m))
}

pub(super) fn stamp(m: &fs::Metadata) -> Stamp {
    Stamp(
        m.dev(),
        m.ino(),
        m.uid(),
        m.mode(),
        m.size(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    )
}

pub(super) struct Python {
    pub exe: PathBuf,
    pub version: &'static str,
    witnesses: Vec<(PathBuf, Stamp)>,
    #[cfg(test)]
    independently_pinned_fixture: bool,
}

impl Python {
    pub(super) fn discover() -> Result<Option<Self>, Error> {
        for (version, exe, lib) in [
            ("3.12", "/usr/bin/python3.12", "/usr/lib/python3.12"),
            ("3.13", "/usr/bin/python3.13", "/usr/lib/python3.13"),
        ] {
            let path = Path::new(exe);
            match fs::symlink_metadata(path) {
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(_) => return Err(Error::Unverified),
            }
            let stamp = trusted_path(path).map_err(|_| Error::Unverified)?;
            if stamp.3 & 0o100 == 0 {
                return Err(Error::Unverified);
            }
            let mut files = vec![path.to_owned()];
            for item in [
                "venv/__init__.py",
                "venv/__main__.py",
                "ensurepip/__init__.py",
                "ensurepip/__main__.py",
            ] {
                files.push(Path::new(lib).join(item));
            }
            let wheel = [
                Path::new(lib).join("ensurepip/_bundled"),
                PathBuf::from("/usr/share/python-wheels"),
            ]
            .into_iter()
            .find_map(|dir| {
                let mut paths: Vec<_> = fs::read_dir(dir)
                    .ok()?
                    .filter_map(Result::ok)
                    .map(|item| item.path())
                    .filter(|p| {
                        p.file_name().and_then(|s| s.to_str()).is_some_and(|s| {
                            s.starts_with("pip-") && s.ends_with("-py3-none-any.whl")
                        })
                    })
                    .take(2)
                    .collect();
                if paths.len() == 1 {
                    paths.pop()
                } else {
                    None
                }
            });
            let Some(wheel) = wheel else { continue };
            files.push(wheel);
            match files
                .into_iter()
                .map(|p| {
                    let stamp = trusted_path(&p)?;
                    Ok((p, stamp))
                })
                .collect::<io::Result<Vec<_>>>()
            {
                Ok(witnesses) => {
                    return Ok(Some(Self {
                        exe: path.to_owned(),
                        version,
                        witnesses,
                        #[cfg(test)]
                        independently_pinned_fixture: false,
                    }))
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(_) => return Err(Error::Unverified),
            }
        }
        Ok(None)
    }

    pub(super) fn capability(&self, canceled: &impl Fn() -> bool) -> Result<(), Error> {
        let work = fs::File::open("/usr/bin").map_err(|_| Error::Unverified)?;
        let args = [
            "-I", "-S", "-B", "-c",
            "import sys, venv, ensurepip; assert sys.implementation.name == 'cpython' and sys.maxsize > 2**32 and sys.prefix == sys.base_prefix; assert ensurepip.version(); print('%d.%d' % sys.version_info[:2])",
        ];
        let out = process::run(
            &self.exe,
            &args,
            &work,
            Path::new("/dev/null"),
            Duration::from_secs(5),
            canceled,
        )?;
        if out.strip_suffix(b"\n") != Some(self.version.as_bytes()) {
            return Err(Error::Unverified);
        }
        self.check()
    }

    pub(super) fn mpi_capability(&self, canceled: &impl Fn() -> bool) -> Result<(), Error> {
        let work = fs::File::open("/usr/bin").map_err(|_| Error::Unverified)?;
        let code="import os,sys,sysconfig; assert os.confstr('CS_GNU_LIBC_VERSION').startswith('glibc '); assert sysconfig.get_config_var('SOABI') == 'cpython-%d%d-x86_64-linux-gnu' % sys.version_info[:2]; print('rusty-mpi-python-abi-v1')";
        self.check()?;
        let out = process::run(
            &self.exe,
            &["-I", "-S", "-B", "-c", code],
            &work,
            Path::new("/dev/null"),
            Duration::from_secs(5),
            canceled,
        )?;
        self.check()?;
        if out != b"rusty-mpi-python-abi-v1\n" {
            return Err(Error::Unverified);
        }
        Ok(())
    }

    pub(super) fn check(&self) -> Result<(), Error> {
        #[cfg(test)]
        if self.independently_pinned_fixture {
            return Ok(());
        }
        if self
            .witnesses
            .iter()
            .any(|(p, s)| !trusted_path(p).is_ok_and(|now| now == *s))
        {
            return Err(Error::Stale);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn fixture(exe: PathBuf) -> Self {
        Self {
            exe,
            version: "3.12",
            witnesses: Vec::new(),
            independently_pinned_fixture: true,
        }
    }
}

const VERIFY: &str = r#"
import os, sys, site
from pathlib import Path
root = Path(sys.argv[1]).resolve(strict=True)
entry = Path(sys.argv[2])
assert Path(sys.executable) == entry
assert entry.resolve(strict=True).is_relative_to(root)
# On 3.12/3.13, site.venv establishes sys.prefix. Its initial import
# here runs no hooks because -S is in force. Do not process .pth files
# or dependency/browser hooks, even when using the published CLI alias.
site_dir = root / 'lib' / ('python%d.%d' % sys.version_info[:2]) / 'site-packages'
def direct(path, known_paths=None):
    if Path(path).resolve() == site_dir:
        if str(site_dir) not in sys.path:
            sys.path.append(str(site_dir))
    return known_paths or set()
site.addsitedir = direct
site.execsitecustomize = lambda: None
site.execusercustomize = lambda: None
site.main()
assert Path(sys.prefix).resolve(strict=True) == root
assert Path(sys.base_prefix).resolve(strict=True) != root
import pip
assert Path(pip.__file__).resolve(strict=True) == site_dir / "pip" / "__init__.py"
assert sys.flags.isolated and sys.flags.no_user_site
print('rusty-workspace-v1')
"#;

pub(super) struct Held {
    file: fs::File,
    identity: Stamp,
    relative: PathBuf,
}

impl Held {
    fn open(path: &Path) -> io::Result<fs::File> {
        let entry = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_PATH | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        let meta = entry.metadata()?;
        if !meta.is_file() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let file = fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(format!("/proc/self/fd/{}", entry.as_raw_fd()))?;
        if stamp(&file.metadata()?) != stamp(&meta) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(file)
    }

    pub(super) fn admit(root: &Path, relative: PathBuf) -> Result<Self, Error> {
        let file = Self::open(&root.join(&relative)).map_err(|_| Error::PythonFailed)?;
        let meta = file.metadata().map_err(|_| Error::PythonFailed)?;
        // SAFETY: reads effective uid, with no pointer arguments.
        let uid = unsafe { libc::geteuid() };
        if !meta.is_file() || meta.mode() & 0o6022 != 0 || meta.uid() != uid {
            return Err(Error::Stale);
        }
        Ok(Self {
            file,
            identity: stamp(&meta),
            relative,
        })
    }

    pub(super) fn verify_digest(&self, size: u64, digest: &str) -> Result<(), Error> {
        use sha2::{Digest, Sha256};
        use std::io::{Read, Seek, SeekFrom};
        if self.file.metadata().map_err(|_| Error::Stale)?.len() != size || size > 5 * 1024 * 1024 {
            return Err(Error::PackageIntegrity);
        }
        let mut file = self.file.try_clone().map_err(|_| Error::Stale)?;
        file.seek(SeekFrom::Start(0)).map_err(|_| Error::Stale)?;
        let mut body = Vec::new();
        file.take(size + 1)
            .read_to_end(&mut body)
            .map_err(|_| Error::Stale)?;
        let result = Sha256::digest(&body)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        if body.len() as u64 != size || result != digest {
            return Err(Error::PackageIntegrity);
        }
        Ok(())
    }

    pub(super) fn check_root(&self, root: &Path) -> Result<(), Error> {
        self.check_at(&root.join(&self.relative))
    }
    pub(super) fn run_interpreter(
        &self,
        root: &Path,
        exe: &Path,
        args: &[&str],
        cwd: &fs::File,
        timeout: Duration,
        canceled: &impl Fn() -> bool,
    ) -> Result<Vec<u8>, Error> {
        self.check_root(root)?;
        self.check_at(exe)?;
        let launch = PathBuf::from(format!("/proc/self/fd/{}", self.file.as_raw_fd()));
        let out = process::run_as(
            process::Program {
                exe: &launch,
                logical_name: Some(exe),
            },
            args,
            cwd,
            root,
            timeout,
            canceled,
        )?;
        self.check_root(root)?;
        Ok(out)
    }

    fn check_at(&self, path: &Path) -> Result<(), Error> {
        let held = self.file.metadata().map_err(|_| Error::Stale)?;
        let named = Self::open(path)
            .and_then(|f| f.metadata())
            .map_err(|_| Error::Stale)?;
        if stamp(&held) != self.identity || stamp(&named) != self.identity {
            return Err(Error::Stale);
        }
        Ok(())
    }
}

/// Private custody: use the same verified bytes and original stamps for the
/// publication readback. This object cannot run the newly published path.
pub(super) struct Proof {
    executable: Held,
    pip_origin: Held,
    venv_cfg: Held,
}

impl Proof {
    pub(super) fn run_pinned(
        &self,
        exe: &Path,
        generation: &Path,
        args: &[&str],
        cwd: &fs::File,
        timeout: Duration,
        canceled: &impl Fn() -> bool,
    ) -> Result<Vec<u8>, Error> {
        self.check_root(generation)?;
        self.executable.check_at(exe)?;
        let launch = PathBuf::from(format!(
            "/proc/self/fd/{}",
            self.executable.file.as_raw_fd()
        ));
        let result = process::run_as(
            process::Program {
                exe: &launch,
                logical_name: Some(exe),
            },
            args,
            cwd,
            generation,
            timeout,
            canceled,
        );
        // Preserve uncertain cleanup errors; do not let a stale file replace it.
        let out = result?;
        self.check_root(generation)?;
        Ok(out)
    }

    pub(super) fn check_root(&self, root: &Path) -> Result<(), Error> {
        for item in [&self.executable, &self.pip_origin, &self.venv_cfg] {
            item.check_at(&root.join(&item.relative))?;
        }
        Ok(())
    }
}

pub(super) fn verify(
    exe: &Path,
    generation: &Path,
    version: &str,
    cwd: &fs::File,
    canceled: &impl Fn() -> bool,
) -> Result<Proof, Error> {
    let root = generation.to_str().ok_or(Error::Unverified)?;
    let entry = exe.to_str().ok_or(Error::Unverified)?;
    let prove = Proof {
        executable: Held::admit(generation, PathBuf::from("bin/python"))?,
        pip_origin: Held::admit(
            generation,
            PathBuf::from(format!("lib/python{version}/site-packages/pip/__init__.py")),
        )?,
        venv_cfg: Held::admit(generation, PathBuf::from("pyvenv.cfg"))?,
    };
    prove.executable.check_at(exe)?;
    prove.check_root(generation)?;
    let launch = PathBuf::from(format!(
        "/proc/self/fd/{}",
        prove.executable.file.as_raw_fd()
    ));
    let out = process::run_as(
        process::Program {
            exe: &launch,
            logical_name: Some(exe),
        },
        &["-I", "-S", "-B", "-c", VERIFY, root, entry],
        cwd,
        generation,
        Duration::from_secs(10),
        canceled,
    )?;
    prove.executable.check_at(exe)?;
    prove.check_root(generation)?;
    if out != b"rusty-workspace-v1\n" {
        return Err(Error::PythonFailed);
    }
    Ok(prove)
}
