//! A fixed Linux mpi4py binding, sharing the reviewed workspace lifecycle.
//! Never install or select a system MPI package, compiler or GPU implementation.
use super::{poll, python, Directory, Error, Progress};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::{self, OpenOptions},
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    time::Duration,
};

const VERSION: &str = "4.1.2";

#[derive(Clone, Copy)]
pub(super) struct Wheel {
    file: &'static str,
    size: u64,
    hash: &'static str,
    url: &'static str,
    abi: &'static str,
    files: &'static str,
}
fn wheel(version: &str) -> Option<Wheel> {
    Some(match version {
        "3.12" => Wheel {
            file: "mpi4py-4.1.2-cp312-cp312-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
            size: 1_358_844,
            hash: "00f4cce8999d19f35243c3442ea22debbe3336f69c309cd5d3176df4e51c717a",
            url: "https://files.pythonhosted.org/packages/9f/2b/1e48c4c5f9acbdca8dd28beeba9123dde140cd2ca520f8e3a3cf22faeeaa/mpi4py-4.1.2-cp312-cp312-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
            abi: "312", files: include_str!("mpi4py-cp312.files"),
        },
        "3.13" => Wheel {
            file: "mpi4py-4.1.2-cp313-cp313-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
            size: 1_358_571,
            hash: "085e0cb05427398fe2281856f27a87984b9f234cd6d98a2a384a6fbfe679a56f",
            url: "https://files.pythonhosted.org/packages/0d/5e/493415cdb0da0c1c0b6ec9a1fb65ab57a174e8111b25c87f7507f663d0b4/mpi4py-4.1.2-cp313-cp313-manylinux1_x86_64.manylinux_2_5_x86_64.whl",
            abi: "313", files: include_str!("mpi4py-cp313.files"),
        },
        _ => return None,
    })
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MpiReview {
    pub version: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    pub source: &'static str,
    pub library: String,
    pub implementation: &'static str,
}

#[derive(Clone)]
pub(super) struct SystemMpi {
    path: PathBuf,
    stamp: python::Stamp,
    abi: &'static str,
    #[cfg(test)]
    fixture: bool,
}

impl SystemMpi {
    pub(super) fn discover() -> Option<Self> {
        let mut possible: Vec<Self> = Vec::new();
        for root in ["/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib"] {
            for (name, abi) in [
                ("libmpi.so.40", "openmpi"),
                ("libmpi.so.12", "mpich"),
                ("libmpich.so.12", "mpich"),
            ] {
                let candidate = Path::new(root).join(name);
                let path = match fs::canonicalize(&candidate) {
                    Ok(p) => p,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(_) => return None,
                };
                // The ABI must be a preinstalled system library, not a user
                // configured override, inherited search path or another package.
                if !path.starts_with("/usr/lib") && !path.starts_with("/usr/lib64") {
                    return None;
                }
                let stamp = python::trusted_path(&path).ok()?;
                if possible.iter().any(|p| p.path == path && p.abi == abi) {
                    continue;
                }
                possible.push(Self {
                    path,
                    stamp,
                    abi,
                    #[cfg(test)]
                    fixture: false,
                });
            }
        }
        if possible.len() == 1 {
            possible.pop()
        } else {
            None
        }
    }

    pub(super) fn check(&self) -> Result<(), Error> {
        #[cfg(test)]
        if self.fixture {
            return if fs::metadata(&self.path).is_ok_and(|meta| python::stamp(&meta) == self.stamp)
            {
                Ok(())
            } else {
                Err(Error::Stale)
            };
        }
        if python::trusted_path(&self.path).is_ok_and(|stamp| stamp == self.stamp) {
            Ok(())
        } else {
            Err(Error::Stale)
        }
    }

    pub(super) fn review(&self, version: &str) -> Option<MpiReview> {
        let pin = wheel(version)?;
        Some(MpiReview {
            version: VERSION,
            bytes: pin.size,
            sha256: pin.hash,
            source: pin.url,
            library: self.path.to_str()?.to_owned(),
            implementation: if self.abi == "openmpi" {
                "Open MPI"
            } else {
                "MPICH"
            },
        })
    }
}

pub(super) fn open_pinned(pin: Wheel) -> Result<Box<dyn Read>, Error> {
    let config = ureq::Agent::config_builder()
        .https_only(true)
        .proxy(None)
        .max_redirects(0)
        .max_redirects_will_error(false)
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_secs(5)))
        .timeout_connect(Some(Duration::from_secs(6)))
        .timeout_global(Some(Duration::from_secs(30)))
        .build();
    let agent = ureq::Agent::new_with_config(config);
    let reply = agent
        .get(pin.url)
        .header("Accept-Encoding", "identity")
        .call()
        .map_err(|_| Error::PackageUnavailable)?;
    if reply.status() != 200 || reply.headers().contains_key("Content-Range") {
        return Err(Error::PackageUnavailable);
    }
    for (name, expected) in [
        ("Content-Encoding", "identity"),
        ("Content-Length", &pin.size.to_string()),
    ] {
        let all = reply.headers().get_all(name);
        let mut it = all.iter();
        if it
            .next()
            .is_some_and(|v| v.to_str().map_or(true, |v| v != expected))
            || it.next().is_some()
        {
            return Err(Error::PackageIntegrity);
        }
    }
    Ok(Box::new(reply.into_body().into_reader()))
}

fn download(
    generation: &Directory,
    pin: Wheel,
    open: &impl Fn(Wheel) -> Result<Box<dyn Read>, Error>,
    canceled: &impl Fn() -> bool,
) -> Result<(), Error> {
    poll(canceled)?;
    let mut source = open(pin)?;
    poll(canceled)?;
    let mut dest = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(generation.names(pin.file))
        .map_err(|_| Error::StorageUnavailable)?;
    let mut hash = Sha256::new();
    let mut seen = 0u64;
    let mut block = [0u8; 32 * 1024];
    loop {
        poll(canceled)?;
        let n = source
            .read(&mut block)
            .map_err(|_| Error::PackageUnavailable)?;
        poll(canceled)?;
        if n == 0 {
            break;
        }
        seen += n as u64;
        if seen > pin.size {
            return Err(Error::PackageIntegrity);
        }
        hash.update(&block[..n]);
        dest.write_all(&block[..n])
            .map_err(|_| Error::StorageUnavailable)?;
    }
    if seen != pin.size
        || hash
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            != pin.hash
    {
        return Err(Error::PackageIntegrity);
    }
    dest.sync_all().map_err(|_| Error::StorageUnavailable)?;
    Ok(())
}

// Use the newly seeded, reviewed venv only. -S disables sitecustomize and
// .pth execution; pip re-hashes the fixed local binary and cannot fetch deps.
const INSTALL: &str = r#"
import os, pathlib, runpy, sys, sysconfig
root=pathlib.Path(sys.argv[1])
site=root/'lib'/('python%d.%d' % sys.version_info[:2])/'site-packages'
assert root==root.resolve(strict=True)
assert all(not p.is_symlink() and p.is_dir() for p in [root/'bin',root/'lib',site.parent,site,site/'pip'])
assert site.resolve(strict=True)==site
sys.prefix=sys.exec_prefix=str(root)
assert pathlib.Path(sysconfig.get_path('purelib'))==site
sys.path.append(str(site))
os.environ['PIP_CONFIG_FILE']=os.devnull
archive=root/sys.argv[2]
assert archive.parent==root and archive.is_file() and not archive.is_symlink()
requirement='mpi4py @ '+archive.as_uri()+'#sha256='+sys.argv[3]
sys.argv=['pip','--isolated','--disable-pip-version-check','--no-input','--require-virtualenv','install','--no-index','--no-deps','--only-binary=:all:','--require-hashes','--no-compile',requirement]
runpy.run_module('pip',run_name='__main__')
"#;

const VERIFY: &str = r#"
import pathlib, sys
root=pathlib.Path(sys.argv[1])
site=root/'lib'/('python%d.%d' % sys.version_info[:2])/'site-packages'
expected=pathlib.Path(sys.argv[2])
sys.path.append(str(site))
import mpi4py
assert mpi4py.__version__=='4.1.2'
assert pathlib.Path(mpi4py.__file__)==site/'mpi4py/__init__.py'
mpi4py.rc.initialize=False
mpi4py.rc.finalize=False
from mpi4py import MPI
assert pathlib.Path(MPI.__file__)==site/'mpi4py'/sys.argv[3]
assert not MPI.Is_initialized()
assert MPI.Get_version()[0]>=2
loaded=set()
for line in pathlib.Path('/proc/self/maps').read_text().splitlines():
    fields=line.split(maxsplit=5)
    if len(fields)==6 and fields[5].startswith('/'):
        p=pathlib.Path(fields[5])
        if p.name.startswith(('libmpi.so','libmpich.so')):
            loaded.add(p.resolve(strict=True))
assert loaded=={expected}
print('rusty-mpi4py-abi-v1')
"#;

pub(super) struct PackageProof {
    checked: Vec<python::Held>,
    selected: SystemMpi,
    pub(super) diagnostics: bool,
    site: PathBuf,
    expected_top_level: BTreeSet<String>,
    expected_package: BTreeSet<PathBuf>,
    layout: Option<Layout>,
}
impl PackageProof {
    pub(super) fn check_root(&self, root: &Path) -> Result<(), Error> {
        self.selected.check()?;
        if let Some(layout) = &self.layout {
            layout.check()?;
        }
        if top_level(&root.join(&self.site))? != self.expected_top_level {
            return Err(Error::PackageIntegrity);
        }
        if package_tree(&root.join(&self.site))? != self.expected_package {
            return Err(Error::PackageIntegrity);
        }

        for checked in &self.checked {
            checked.check_root(root)?;
        }
        Ok(())
    }
}

fn top_level(path: &Path) -> Result<BTreeSet<String>, Error> {
    let mut out = BTreeSet::new();
    for entry in fs::read_dir(path).map_err(|_| Error::PackageIntegrity)? {
        let entry = entry.map_err(|_| Error::PackageIntegrity)?;
        let kind = entry.file_type().map_err(|_| Error::PackageIntegrity)?;
        if (!kind.is_file() && !kind.is_dir()) || out.len() >= 128 {
            return Err(Error::PackageIntegrity);
        }
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| Error::PackageIntegrity)?;
        out.insert(name);
    }
    Ok(out)
}

fn check_tree(
    path: &Path,
    prefix: &Path,
    out: &mut BTreeSet<PathBuf>,
    depth: usize,
    budget: &mut usize,
) -> Result<(), Error> {
    if depth > 8 || out.len() > 128 {
        return Err(Error::PackageIntegrity);
    }
    for entry in fs::read_dir(path).map_err(|_| Error::PackageIntegrity)? {
        *budget = budget.checked_sub(1).ok_or(Error::PackageIntegrity)?;
        let entry = entry.map_err(|_| Error::PackageIntegrity)?;
        let kind = entry.file_type().map_err(|_| Error::PackageIntegrity)?;
        if kind.is_dir() {
            check_tree(&entry.path(), prefix, out, depth + 1, budget)?;
        } else if kind.is_file() {
            if out.len() >= 128 {
                return Err(Error::PackageIntegrity);
            }
            out.insert(
                entry
                    .path()
                    .strip_prefix(prefix)
                    .map_err(|_| Error::PackageIntegrity)?
                    .to_owned(),
            );
        } else {
            return Err(Error::PackageIntegrity);
        }
    }
    Ok(())
}

// Pin the actual directories before each stage callback or Python launch.
// This protects against obvious pre-admission replacement, not arbitrary
// continuous interference by a process already controlling the same UID.
pub(super) struct Layout {
    directories: Vec<Directory>,
}
impl Layout {
    pub(super) fn open(generation: &Directory, version: &str) -> Result<Self, Error> {
        Self::open_for(generation, version, true)
    }
    pub(super) fn open_for(
        generation: &Directory,
        version: &str,
        pip_present: bool,
    ) -> Result<Self, Error> {
        let bin = generation.open_child("bin").map_err(|_| Error::Stale)?;
        let lib = generation.open_child("lib").map_err(|_| Error::Stale)?;
        let abi = lib
            .open_child(&format!("python{version}"))
            .map_err(|_| Error::Stale)?;
        let site = abi.open_child("site-packages").map_err(|_| Error::Stale)?;
        let mut directories = vec![bin, lib, abi];
        if pip_present {
            directories.push(site.open_child("pip").map_err(|_| Error::Stale)?);
        }
        directories.push(site);
        Ok(Self { directories })
    }
    pub(super) fn check(&self) -> Result<(), Error> {
        for d in &self.directories {
            d.check()?;
        }
        Ok(())
    }
}

fn package_tree(prefix: &Path) -> Result<BTreeSet<PathBuf>, Error> {
    let mut actual = BTreeSet::new();
    let mut budget = 128;
    for module in ["mpi4py", "mpi4py-4.1.2.dist-info"] {
        let path = prefix.join(module);
        if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
            return Err(Error::PackageIntegrity);
        }
        check_tree(&path, prefix, &mut actual, 0, &mut budget)?;
    }
    for item in ["RECORD", "INSTALLER", "REQUESTED", "direct_url.json"] {
        actual.remove(&Path::new("mpi4py-4.1.2.dist-info").join(item));
    }
    Ok(actual)
}
fn seeded_site(path: &Path) -> Result<BTreeSet<String>, Error> {
    let rows = top_level(path)?;
    if rows.len() != 2
        || !rows.contains("pip")
        || !rows.iter().any(|name| {
            name.strip_prefix("pip-")
                .and_then(|n| n.strip_suffix(".dist-info"))
                .is_some_and(|v| {
                    !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                })
        })
    {
        return Err(Error::PackageIntegrity);
    }
    Ok(rows)
}

pub(super) struct InstallInputs<'a> {
    pub(super) generation: &'a Directory,
    pub(super) exe: &'a Path,
    pub(super) version: &'a str,
    pub(super) selected: &'a SystemMpi,
    pub(super) python_proof: &'a python::Proof,
}

pub(super) fn install(
    inputs: InstallInputs<'_>,
    open: &impl Fn(Wheel) -> Result<Box<dyn Read>, Error>,
    live: &impl Fn() -> Result<(), Error>,
    canceled: &impl Fn() -> bool,
    progress: &impl Fn(Progress),
) -> Result<PackageProof, Error> {
    let InstallInputs {
        generation,
        exe,
        version,
        selected,
        python_proof,
    } = inputs;
    let pin = wheel(version).ok_or(Error::PythonUnavailable)?;
    let layout = Layout::open(generation, version)?;
    let site_relative = PathBuf::from(format!("lib/python{version}/site-packages"));
    let before = seeded_site(&generation.path.join(&site_relative))?;
    let live_stage = || {
        live()?;
        layout.check()?;
        python_proof.check_root(&generation.path)
    };
    live_stage()?;
    selected.check()?;
    progress(Progress::DownloadingComponent);
    live_stage()?;
    download(generation, pin, open, canceled)?;
    poll(canceled)?;
    live_stage()?;
    let wheel_proof = python::Held::admit(&generation.path, PathBuf::from(pin.file))?;
    wheel_proof.verify_digest(pin.size, pin.hash)?;
    if seeded_site(&generation.path.join(&site_relative))? != before {
        return Err(Error::PackageIntegrity);
    }
    let mut after = before.clone();
    if !after.insert("mpi4py".into()) || !after.insert("mpi4py-4.1.2.dist-info".into()) {
        return Err(Error::PackageIntegrity);
    }
    let root = generation.path.to_str().ok_or(Error::Unverified)?;
    progress(Progress::InstallingComponent);
    live_stage()?;
    wheel_proof.check_root(&generation.path)?;
    if top_level(&generation.path.join(&site_relative))? != before {
        return Err(Error::PackageIntegrity);
    }
    python_proof.run_pinned(
        exe,
        &generation.path,
        &["-I", "-S", "-B", "-c", INSTALL, root, pin.file, pin.hash],
        &generation.file,
        Duration::from_secs(90),
        canceled,
    )?;
    poll(canceled)?;
    live_stage()?;
    wheel_proof.check_root(&generation.path)?;
    selected.check()?;
    progress(Progress::VerifyingComponent);
    live_stage()?;
    let site = site_relative;
    let prefix = generation.path.join(&site);
    if top_level(&prefix)? != after {
        return Err(Error::PackageIntegrity);
    }
    let mut expected = BTreeSet::new();
    let mut checked = Vec::new();
    for line in pin.files.lines() {
        poll(canceled)?;
        let parts: Vec<_> = line.splitn(3, ' ').collect();
        let [size, hash, name] = parts.as_slice() else {
            return Err(Error::PackageIntegrity);
        };
        let size = size.parse().map_err(|_| Error::PackageIntegrity)?;
        let name = Path::new(name);
        if !name
            .components()
            .all(|p| matches!(p, std::path::Component::Normal(_)))
        {
            return Err(Error::PackageIntegrity);
        }
        if !expected.insert(name.to_owned()) {
            return Err(Error::PackageIntegrity);
        }
        let held = python::Held::admit(&generation.path, site.join(name))?;
        held.verify_digest(size, hash)?;
        checked.push(held);
    }
    if package_tree(&prefix)? != expected {
        return Err(Error::PackageIntegrity);
    }
    let mut proof = PackageProof {
        checked,
        selected: selected.clone(),
        diagnostics: false,
        site: site.clone(),
        expected_top_level: after,
        expected_package: expected,
        layout: None,
    };
    proof.check_root(&generation.path)?;
    live_stage()?;
    let module = format!(
        "MPI.{}.cpython-{}-x86_64-linux-gnu.so",
        selected.abi, pin.abi
    );
    let library = selected.path.to_str().ok_or(Error::Unverified)?;
    let output = python_proof.run_pinned(
        exe,
        &generation.path,
        &["-I", "-S", "-B", "-c", VERIFY, root, library, &module],
        &generation.file,
        Duration::from_secs(15),
        canceled,
    );
    let out = match output {
        Err(Error::Stopped) => return Err(Error::Stopped),
        Err(Error::CleanupUncertain) => return Err(Error::CleanupUncertain),
        Err(_) => return Err(Error::MpiUnverified),
        Ok(out) => out,
    };
    // Native libraries can emit ancillary diagnostics before a successful
    // MPI_Get_version. The supervisor also requires actual exit success.
    // Preserve the presence of such output in the result, not its raw text.
    const MARKER: &[u8] = b"rusty-mpi4py-abi-v1\n";
    if !out.ends_with(MARKER)
        || (out.len() > MARKER.len() && out[out.len() - MARKER.len() - 1] != b'\n')
    {
        return Err(Error::MpiUnverified);
    }
    proof.diagnostics = out != MARKER;
    proof.check_root(&generation.path)?;
    selected.check()?;
    live_stage()?;
    poll(canceled)?;
    // No wheel retained in the finished environment.
    fs::remove_file(generation.names(pin.file)).map_err(|_| Error::StorageUnavailable)?;
    proof.layout = Some(layout);
    proof.check_root(&generation.path)?;
    Ok(proof)
}

#[cfg(test)]
mod tests;
