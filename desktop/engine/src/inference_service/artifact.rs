mod loader;

use super::{fork_payload, ServiceError};
pub(super) use loader::{private_launch_dir, Checks, Loader};
use loader::{PinnedFile, Stamp};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs::{self, Metadata, OpenOptions},
    io::{self, Read},
    os::unix::{
        ffi::OsStrExt,
        fs::{MetadataExt, OpenOptionsExt},
    },
    path::{Component, Path, PathBuf},
    sync::Arc,
};
use tokio::sync::watch;

const COMPONENT: &str = "llama-cpp";

#[cfg(test)]
thread_local! {
    static VERIFIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BYTES_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct RuntimeFiles {
    executable: PinnedFile,
    libraries: Vec<(&'static str, PinnedFile)>,
    generation_id: (u64, u64),
}

#[derive(Clone)]
pub(super) struct Artifact {
    files: Arc<RuntimeFiles>,
    pub generation: PathBuf,
    pub gpu_environment: Vec<(&'static str, OsString)>,
}

impl Artifact {
    pub(super) fn loader(&self) -> Result<(Loader, Checks), ServiceError> {
        Loader::new(
            &self.files.executable,
            &self.files.libraries,
            fork_payload::LIBRARY_LINKS,
        )
        .map_err(|_| {
            ServiceError::Failed(
                "Could not prepare private aliases for the verified Rusty Llama runtime.".into(),
            )
        })
    }

    #[cfg(test)]
    pub(super) fn fixture(
        generation: PathBuf,
        gpu_environment: Vec<(&'static str, OsString)>,
    ) -> Self {
        Self {
            files: Arc::new(RuntimeFiles {
                executable: PinnedFile::fixture(fs::File::open("/bin/true").unwrap()),
                libraries: Vec::new(),
                generation_id: (0, 0),
            }),
            generation,
            gpu_environment,
        }
    }
}

/// A hint about a known managed layout, not artifact verification. Never open
/// a runtime file, read its contents, or inspect ambient GPU environment here.
pub(super) fn hint(home: &Path) -> Result<(), ServiceError> {
    let (_, generation, uid) = installation(home)?;
    let bin = generation.join("bin");
    let lib = generation.join("lib");
    for path in [&bin, &lib] {
        private_directory(path, uid).map_err(check_context)?;
    }
    let (name, bytes, _) = fork_payload::SERVER;
    let server = check_file_shape(fs::symlink_metadata(bin.join(name)), uid, name, bytes)?;
    check_executable(server.mode())?;
    check_library_layout(&lib, &|| Ok(()))?;
    for &(name, bytes, _) in fork_payload::LIBRARIES {
        check_file_shape(fs::symlink_metadata(lib.join(name)), uid, name, bytes)?;
    }
    Ok(())
}

pub(super) fn discover_cancelable(
    home: &Path,
    is_cancelled: impl Fn() -> bool,
) -> Result<Artifact, ServiceError> {
    discover_checked(home, &|| check_canceled(is_cancelled()))
}

pub(super) fn discover_checked(
    home: &Path,
    check: &impl Fn() -> Result<(), ServiceError>,
) -> Result<Artifact, ServiceError> {
    check()?;
    let (root, generation, uid) = installation(home)?;
    check()?;
    let generation_id = directory_id(&generation)?;
    check()?;
    let gpu_environment = gpu_environment(&root, &generation, uid, std::env::var_os)?;
    let files = verify_files(&generation, uid, generation_id, check)?;
    Ok(Artifact {
        files: Arc::new(files),
        generation,
        gpu_environment,
    })
}

/// Dependency inspection only. No GPU-selector environment or service start
/// authority: the sanitized dynamic loader does not evaluate device settings.
pub(super) fn for_dependency_check(
    home: &Path,
    check: &impl Fn() -> Result<(), ServiceError>,
) -> Result<Artifact, ServiceError> {
    check()?;
    let (_, generation, uid) = installation(home)?;
    check()?;
    let files = verify_files(&generation, uid, directory_id(&generation)?, check)?;
    Ok(Artifact {
        files: Arc::new(files),
        generation,
        gpu_environment: Vec::new(),
    })
}

/// Read and validate the pinned file set, not the environment for a launch.
pub(super) fn verify_pinned_files(
    home: &Path,
    check: &impl Fn() -> Result<(), ServiceError>,
) -> Result<(), ServiceError> {
    check()?;
    let (_, generation, uid) = installation(home)?;
    check()?;
    let generation_id = directory_id(&generation)?;
    verify_files(&generation, uid, generation_id, check).map(drop)
}

fn verify_files(
    generation: &Path,
    uid: u32,
    generation_id: (u64, u64),
    check: &impl Fn() -> Result<(), ServiceError>,
) -> Result<RuntimeFiles, ServiceError> {
    let bin = generation.join("bin");
    let libraries = generation.join("lib");
    for dir in [&bin, &libraries] {
        check()?;
        private_directory(dir, uid).map_err(check_context)?;
    }
    let executable = verify_file(&bin, fork_payload::SERVER, uid, check)?;
    check()?;
    check_executable(executable.file.metadata().map_err(check_context)?.mode())?;
    check_library_layout(&libraries, check)?;
    let files = fork_payload::LIBRARIES
        .iter()
        .map(|&(name, size, hash)| {
            verify_file(&libraries, (name, size, hash), uid, check).map(|pin| (name, pin))
        })
        .collect::<Result<Vec<_>, _>>()?;
    check()?;
    Ok(RuntimeFiles {
        executable,
        libraries: files,
        generation_id,
    })
}

fn check_executable(mode: u32) -> Result<(), ServiceError> {
    if mode & (libc::S_ISUID | libc::S_ISGID) != 0 || mode & 0o100 == 0 {
        return Err(invalid("The pinned Rusty Llama server is not executable."));
    }
    Ok(())
}

fn check_library_layout(
    libraries: &Path,
    check: &impl Fn() -> Result<(), ServiceError>,
) -> Result<(), ServiceError> {
    check()?;
    // Loader order includes this exact directory. Reject outsiders before any
    // invocation, even if the expected executable itself matches.
    let mut count = 0;
    let mut entries = fs::read_dir(libraries).map_err(check_context)?;
    loop {
        check()?;
        let Some(entry) = entries.next() else {
            break;
        };
        let entry = entry.map_err(check_context)?;
        let name = entry.file_name();
        if !fork_payload::LIBRARIES
            .iter()
            .any(|(key, _, _)| name == *key)
            && !fork_payload::LIBRARY_LINKS
                .iter()
                .any(|(key, _)| name == *key)
        {
            return Err(invalid("The Rusty Llama library directory has unexpected files. Reinstall the pinned build."));
        }
        count += 1;
    }
    if count != fork_payload::LIBRARIES.len() + fork_payload::LIBRARY_LINKS.len() {
        return Err(invalid(
            "The Rusty Llama library directory is incomplete. Reinstall the pinned build.",
        ));
    }
    for &(name, target) in fork_payload::LIBRARY_LINKS {
        check()?;
        if fs::read_link(libraries.join(name)).map_err(check_context)? != Path::new(target) {
            return Err(invalid(
                "A Rusty Llama library link does not match the pinned build.",
            ));
        }
    }
    Ok(())
}

fn check_file_shape(
    metadata: io::Result<Metadata>,
    uid: u32,
    name: &str,
    bytes: u64,
) -> Result<Metadata, ServiceError> {
    let metadata = metadata.map_err(check_context)?;
    if !metadata.is_file() || !trusted_permissions(&metadata, uid) || metadata.len() != bytes {
        return Err(mismatch(name));
    }
    Ok(metadata)
}

impl Artifact {
    pub(super) fn check_dependency_generation(&self, home: &Path) -> Result<(), ServiceError> {
        let (_, generation, uid) = installation(home)?;
        self.matches_generation(&generation, uid)?;
        check_library_layout(&generation.join("lib"), &|| Ok(()))
    }

    fn matches_generation(&self, generation: &Path, uid: u32) -> Result<(), ServiceError> {
        if generation != self.generation || directory_id(generation)? != self.files.generation_id {
            return Err(stale_runtime());
        }
        let bin = generation.join("bin");
        let lib = generation.join("lib");
        for dir in [&bin, &lib] {
            private_directory(dir, uid).map_err(|_| stale_runtime())?;
        }
        self.files
            .executable
            .check_named(&bin.join(fork_payload::SERVER.0))
            .map_err(|_| stale_runtime())?;
        for (name, pin) in &self.files.libraries {
            pin.check_named(&lib.join(name))
                .map_err(|_| stale_runtime())?;
        }
        Ok(())
    }

    pub(super) fn sweep_case(&self, home: &Path) -> Result<Self, ServiceError> {
        let (root, generation, uid) = installation(home)?;
        self.matches_generation(&generation, uid)?;
        let gpu_environment = gpu_environment(&root, &generation, uid, std::env::var_os)?;
        Ok(Self {
            files: self.files.clone(),
            generation,
            gpu_environment,
        })
    }
}

fn stale_runtime() -> ServiceError {
    ServiceError::Stale("The verified runtime generation or its files changed during the sweep. No substitute was started.".into())
}

fn directory_id(path: &Path) -> Result<(u64, u64), ServiceError> {
    let data = fs::symlink_metadata(path).map_err(|_| stale_runtime())?;
    if !data.is_dir() {
        return Err(stale_runtime());
    }
    Ok((data.dev(), data.ino()))
}

fn installation(home: &Path) -> Result<(PathBuf, PathBuf, u32), ServiceError> {
    let home = fs::canonicalize(home)
        .map_err(|_| invalid("Could not resolve the local user directory."))?;
    let uid = unsafe { libc::geteuid() }; // Effective ID is the account launching the process.
    let mut root = home;
    for dir in [".mlstack", "components", COMPONENT] {
        root.push(dir);
        private_directory(&root, uid).map_err(install_context)?;
    }
    let generation = selected_generation(&root, uid).map_err(install_context)?;
    Ok((root, generation, uid))
}

pub(super) fn current_scope_digest(home: &Path) -> Result<String, ServiceError> {
    let (root, generation, uid) = installation(home)?;
    let vars = gpu_environment(&root, &generation, uid, std::env::var_os)?;
    Ok(scope_digest(&vars))
}

pub(super) fn scope_digest(vars: &[(&'static str, OsString)]) -> String {
    // Hash the effective selector namespace in a fixed order. Distinguish
    // absent from explicitly empty and preserve Unix non-UTF8 bytes.
    let mut digest = Sha256::new();
    digest.update(b"rusty-llama-gpu-scope/v1\0");
    for key in GPU_KEYS {
        if let Some((_, value)) = vars.iter().find(|(name, _)| *name == key) {
            let bytes = value.as_bytes();
            digest.update([1]);
            digest.update((bytes.len() as u64).to_le_bytes());
            digest.update(bytes);
        } else {
            digest.update([0]);
        }
    }
    super::hex_bytes(&digest.finalize())
}

const GPU_KEYS: [&str; 5] = [
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "HSA_OVERRIDE_GFX_VERSION",
];

const VISIBILITY: [&str; 3] = [
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
];
const GPU_SCOPE: &str = ".mlstack-verified-rocr-visible-devices";
const GPU_SCOPE_REQUIRED: &str = ".mlstack-require-verified-gpu-scope";

fn gpu_environment(
    root: &Path,
    generation: &Path,
    uid: u32,
    mut read_env: impl FnMut(&'static str) -> Option<OsString>,
) -> Result<Vec<(&'static str, OsString)>, ServiceError> {
    let required = match fs::symlink_metadata(root.join(GPU_SCOPE_REQUIRED)) {
        Ok(meta) if meta.is_file() && trusted_permissions(&meta, uid) => true,
        Ok(_) => return Err(scope_error()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(_) => return Err(scope_error()),
    };
    let mut env: Vec<_> = VISIBILITY
        .into_iter()
        .filter_map(|key| read_env(key).map(|value| (key, value)))
        .collect();
    if !env.is_empty() && env.iter().all(|(_, value)| value.is_empty()) {
        return Err(invalid("All explicit GPU visibility masks are empty. The desktop will not start with a broader GPU selection."));
    }
    let scope_path = generation.join(GPU_SCOPE);
    match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(scope_path)
    {
        Ok(file) => {
            let metadata = file.metadata().map_err(|_| scope_error())?;
            if !metadata.is_file() || !trusted_permissions(&metadata, uid) {
                return Err(scope_error());
            }
            let mut text = String::new();
            file.take(4097)
                .read_to_string(&mut text)
                .map_err(|_| scope_error())?;
            let row = text.strip_suffix('\n').ok_or_else(scope_error)?;
            if text.len() > 4096 || !uuid_mask(row) {
                return Err(scope_error());
            }
            if let Some((_, explicit)) = env.iter().find(|(key, _)| *key == VISIBILITY[0]) {
                if !explicit.eq_ignore_ascii_case(row) {
                    return Err(invalid("The explicit ROCr selection differs from this generation's verified device scope. Review the launch environment or reinstall Rusty Llama."));
                }
            } else {
                // Initial physical UUID scope; existing relative HIP/CUDA
                // positions stay unchanged, including explicitly empty ones.
                env.push((VISIBILITY[0], row.into()));
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound && !required => {}
        Err(_) => return Err(scope_error()),
    }
    for key in ["GPU_DEVICE_ORDINAL", "HSA_OVERRIDE_GFX_VERSION"] {
        if let Some(value) = read_env(key) {
            env.push((key, value));
        }
    }
    Ok(env)
}

fn uuid_mask(text: &str) -> bool {
    let mut seen = std::collections::HashSet::new();
    text.split(',').all(|token| {
        token.strip_prefix("GPU-").is_some_and(|value| {
            !value.is_empty()
                && value.bytes().all(|byte| byte.is_ascii_hexdigit())
                && seen.insert(value.to_ascii_lowercase())
        })
    })
}

fn scope_error() -> ServiceError {
    invalid("The installed Rusty Llama generation requires or contains an unreadable GPU scope. Reinstall or verify its device scope; no unfiltered launch was attempted.")
}

fn selected_generation(root: &Path, uid: u32) -> io::Result<PathBuf> {
    let active = root.join("active");
    let selected = match fs::read_link(&active) {
        Ok(path) => path,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(root.to_path_buf()),
        Err(e) => return Err(e),
    };
    let generations = root.join("generations");
    private_directory(&generations, uid)?;
    let relative = if selected.is_absolute() {
        selected.strip_prefix(&generations)
    } else {
        selected.strip_prefix("generations")
    }
    .map_err(|_| io::Error::other("active target is outside its managed generations"))?;
    let mut components = relative.components();
    let Some(Component::Normal(name)) = components.next() else {
        return Err(io::Error::other("active target is not a single generation"));
    };
    if components.next().is_some() {
        return Err(io::Error::other("active target is not a single generation"));
    }
    let selected = generations.join(name);
    private_directory(&selected, uid)?;
    Ok(selected)
}

fn private_directory(path: &Path, uid: u32) -> io::Result<()> {
    let data = fs::symlink_metadata(path)?;
    if data.is_dir() && trusted_permissions(&data, uid) {
        Ok(())
    } else {
        Err(io::Error::other(
            "not a user-owned non-redirected directory",
        ))
    }
}

fn trusted_permissions(metadata: &Metadata, uid: u32) -> bool {
    metadata.uid() == uid && metadata.mode() & 0o022 == 0
}

fn verify_file(
    dir: &Path,
    (name, size, expected): (&str, u64, &str),
    uid: u32,
    check: &impl Fn() -> Result<(), ServiceError>,
) -> Result<PinnedFile, ServiceError> {
    check()?;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(dir.join(name))
        .map_err(check_context)?;
    check()?;
    let initial = check_file_shape(file.metadata(), uid, name, size)?;
    let stamp = Stamp::new(&initial);
    let digest = verify_bytes(&file, size, check)?;
    let current = Stamp::new(&file.metadata().map_err(check_context)?);
    check()?;
    if stamp != current || super::hex_bytes(&digest) != expected {
        return Err(mismatch(name));
    }
    #[cfg(test)]
    VERIFIES.set(VERIFIES.get() + 1);
    Ok(PinnedFile { file, stamp })
}

/// Checks even after the final read, before certifying its bytes. This is
/// cooperative: a read already inside the kernel must still return.
pub(super) fn verify_bytes(
    mut file: impl Read,
    size: u64,
    check: &impl Fn() -> Result<(), ServiceError>,
) -> Result<[u8; 32], ServiceError> {
    let mut hash = Sha256::new();
    let mut buf = [0; 64 * 1024];
    let mut remaining = size;
    check()?;
    while remaining != 0 {
        let block = usize::try_from(remaining.min(buf.len() as u64)).unwrap_or(buf.len());
        file.read_exact(&mut buf[..block]).map_err(check_context)?;
        #[cfg(test)]
        BYTES_READ.set(BYTES_READ.get() + block);
        check()?;
        hash.update(&buf[..block]);
        remaining -= block as u64;
    }
    check()?;
    Ok(hash.finalize().into())
}

fn mismatch(name: &str) -> ServiceError {
    invalid(&format!("{name} does not match the authenticated Rusty Llama build. Reinstall it; no substitute was started."))
}

fn invalid(detail: &str) -> ServiceError {
    ServiceError::Unavailable(detail.to_owned())
}

fn install_context(error: io::Error) -> ServiceError {
    if error.kind() == io::ErrorKind::NotFound {
        ServiceError::Missing("The pinned Rusty Llama component is not installed in the default managed location. Install Rusty Llama from Components.".into())
    } else {
        invalid("The Rusty Llama install location is unsafe or unreadable. Reinstall into the default managed location.")
    }
}

fn check_context(_: io::Error) -> ServiceError {
    invalid("The pinned Rusty Llama payload is incomplete, redirected, or unreadable. Reinstall it from Components.")
}

pub(super) fn canceled(cancel: &watch::Receiver<bool>) -> Result<(), ServiceError> {
    check_canceled(*cancel.borrow())
}

fn check_canceled(cancel: bool) -> Result<(), ServiceError> {
    if cancel {
        Err(ServiceError::Canceled("Service launch canceled.".into()))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn sparse_runtime_layout(home: &Path) -> (PathBuf, PathBuf, u64) {
        use std::os::unix::fs::PermissionsExt;

        let generation = home.join(".mlstack/components/llama-cpp");
        let bin = generation.join("bin");
        let libraries = generation.join("lib");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir(&libraries).unwrap();
        // Sparse metadata-only files. No vendor bytes are fetched or hashed.
        let (name, len, _) = fork_payload::SERVER;
        let server = bin.join(name);
        fs::File::create(&server).unwrap().set_len(len).unwrap();
        fs::set_permissions(&server, fs::Permissions::from_mode(0o700)).unwrap();
        for &(name, len, _) in fork_payload::LIBRARIES {
            fs::File::create(libraries.join(name))
                .unwrap()
                .set_len(len)
                .unwrap();
        }
        for &(name, target) in fork_payload::LIBRARY_LINKS {
            symlink(target, libraries.join(name)).unwrap();
        }
        (server, libraries, len)
    }

    #[test]
    fn exact_layout_is_only_a_zero_byte_hint_and_known_bytes_must_still_be_verified() {
        let home = tempfile::tempdir().unwrap();
        assert!(matches!(hint(home.path()), Err(ServiceError::Missing(_))));
        let (server, libraries, len) = sparse_runtime_layout(home.path());
        let before = BYTES_READ.get();
        for _ in 0..8 {
            hint(home.path()).unwrap();
        }
        assert_eq!(
            BYTES_READ.get(),
            before,
            "no exact bytes were checked by the hint"
        );
        assert!(discover_checked(home.path(), &|| Ok(())).is_err());
        assert_eq!(
            BYTES_READ.get(),
            before + len as usize,
            "verify reads the real server bytes and rejects their SHA before bulk libraries"
        );
        fs::remove_file(&server).unwrap();
        symlink(libraries.join(fork_payload::LIBRARIES[0].0), &server).unwrap();
        assert!(
            hint(home.path()).is_err(),
            "shape detection refuses symlinked server names"
        );
    }

    #[test]
    fn integrity_check_reads_exact_files_even_when_gpu_scope_disallows_launch() {
        let home = tempfile::tempdir().unwrap();
        let (_, _, len) = sparse_runtime_layout(home.path());
        let (root, generation, uid) = installation(home.path()).unwrap();
        let before = BYTES_READ.get();
        let gpu_error = gpu_environment(&root, &generation, uid, |key| {
            (key == VISIBILITY[0]).then(OsString::new)
        })
        .unwrap_err()
        .to_string();
        assert!(gpu_error.contains("All explicit GPU visibility masks are empty"));
        assert_eq!(BYTES_READ.get(), before);

        // Native launch rejects the missing required scope independently of
        // ambient process settings; the byte check identifies the bad file.
        fs::write(root.join(GPU_SCOPE_REQUIRED), []).unwrap();
        assert!(discover_checked(home.path(), &|| Ok(())).is_err());
        assert_eq!(
            BYTES_READ.get(),
            before,
            "launch scope is still checked first"
        );
        assert!(verify_pinned_files(home.path(), &|| Ok(())).is_err());
        assert_eq!(
            BYTES_READ.get(),
            before + len as usize,
            "explicit verification must read and reject the wrong server digest, not a launch policy"
        );
    }

    #[test]
    fn retained_runtime_hashes_each_input_once_and_rejects_stale_managed_inode() {
        let home = tempfile::tempdir().unwrap();
        let generation = home.path().join(".mlstack/components/llama-cpp");
        let bin = generation.join("bin");
        let lib = generation.join("lib");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir(&lib).unwrap();
        let program = bin.join(fork_payload::SERVER.0);
        let library = lib.join("libfixture.so");
        fs::write(&program, b"abc").unwrap();
        fs::write(&library, b"abc").unwrap();
        let sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let uid = unsafe { libc::geteuid() };
        let before = VERIFIES.get();
        let runtime = Artifact {
            files: Arc::new(RuntimeFiles {
                executable: verify_file(&bin, (fork_payload::SERVER.0, 3, sha), uid, &|| Ok(()))
                    .unwrap(),
                libraries: vec![(
                    "libfixture.so",
                    verify_file(&lib, ("libfixture.so", 3, sha), uid, &|| Ok(())).unwrap(),
                )],
                generation_id: directory_id(&generation).unwrap(),
            }),
            generation,
            gpu_environment: Vec::new(),
        };
        assert_eq!(VERIFIES.get() - before, 2);
        let first = runtime.sweep_case(home.path()).unwrap();
        let candidate = runtime.sweep_case(home.path()).unwrap();
        let repeat = runtime.sweep_case(home.path()).unwrap();
        assert!(
            Arc::ptr_eq(&first.files, &candidate.files) && Arc::ptr_eq(&first.files, &repeat.files)
        );
        assert_eq!(VERIFIES.get() - before, 2);
        fs::rename(&library, lib.join("old")).unwrap();
        fs::write(library, b"xyz").unwrap();
        assert!(matches!(
            runtime.sweep_case(home.path()),
            Err(ServiceError::Stale(_))
        ));
        assert_eq!(VERIFIES.get() - before, 2);
    }

    #[test]
    fn launch_gpu_digest_distinguishes_unset_empty_and_ordered_values() {
        let a = [
            ("ROCR_VISIBLE_DEVICES", "GPU-ab,GPU-cd".into()),
            ("HIP_VISIBLE_DEVICES", "0,1".into()),
        ];
        let b = [
            ("HIP_VISIBLE_DEVICES", "0,1".into()),
            ("ROCR_VISIBLE_DEVICES", "GPU-ab,GPU-cd".into()),
        ];
        assert_eq!(scope_digest(&a), scope_digest(&b));
        assert_ne!(scope_digest(&a), scope_digest(&a[..1]));
        assert_ne!(
            scope_digest(&[]),
            scope_digest(&[("ROCR_VISIBLE_DEVICES", "".into())])
        );
        let c = [
            ("ROCR_VISIBLE_DEVICES", "GPU-cd,GPU-ab".into()),
            ("HIP_VISIBLE_DEVICES", "0,1".into()),
        ];
        assert_ne!(scope_digest(&a), scope_digest(&c));
    }

    #[test]
    fn required_scope_is_bounded_and_does_not_silently_override_explicit_hip_or_rocr() {
        let root = tempfile::tempdir().unwrap();
        let uid = root.path().metadata().unwrap().uid();
        let path = root.path().join(GPU_SCOPE);
        fs::write(root.path().join(GPU_SCOPE_REQUIRED), "").unwrap();
        assert!(gpu_environment(root.path(), root.path(), uid, |_| None).is_err());
        fs::write(&path, "GPU-a1,GPU-b2\n").unwrap();
        let actual = gpu_environment(root.path(), root.path(), uid, |key| {
            (key == "HIP_VISIBLE_DEVICES").then(|| "1,0".into())
        })
        .unwrap();
        assert!(actual.contains(&("HIP_VISIBLE_DEVICES", "1,0".into())));
        assert!(actual.contains(&("ROCR_VISIBLE_DEVICES", "GPU-a1,GPU-b2".into())));
        assert!(gpu_environment(root.path(), root.path(), uid, |key| {
            (key == "ROCR_VISIBLE_DEVICES").then(|| "GPU-b2,GPU-a1".into())
        })
        .is_err());
        for invalid in [
            "GPU-a1,GPU-A1\n".into(),
            "GPU-a1\nGPU-b2\n".into(),
            format!("GPU-{}\n", "a".repeat(4096)),
        ] {
            fs::write(&path, invalid).unwrap();
            assert!(gpu_environment(root.path(), root.path(), uid, |_| None).is_err());
        }
    }

    #[test]
    fn generation_selection_never_follows_external_or_nested_targets() {
        let root = tempfile::tempdir().unwrap();
        let uid = root.path().metadata().unwrap().uid();
        let generations = root.path().join("generations");
        let inside = generations.join("generation-123");
        fs::create_dir_all(&inside).unwrap();
        let active = root.path().join("active");
        assert_eq!(selected_generation(root.path(), uid).unwrap(), root.path());
        for invalid in [
            Path::new("/home/arbitrary"),
            Path::new("generations/../offsite"),
            Path::new("generations/generation-123/nested"),
        ] {
            symlink(invalid, &active).unwrap();
            assert!(selected_generation(root.path(), uid).is_err());
            fs::remove_file(&active).unwrap();
        }
        symlink(&inside, &active).unwrap();
        assert_eq!(selected_generation(root.path(), uid).unwrap(), inside);
    }

    #[test]
    fn verifies_exact_same_handle_and_refuses_wrong_bytes_links_or_cancel() {
        let root = tempfile::tempdir().unwrap();
        let uid = root.path().metadata().unwrap().uid();
        fs::write(root.path().join("native"), b"matched").unwrap();
        let sha = super::super::hex_bytes(&Sha256::digest(b"matched"));
        let (stop, cancel) = watch::channel(false);
        assert!(verify_file(root.path(), ("native", 7, &sha), uid, &|| canceled(&cancel)).is_ok());
        assert!(verify_file(root.path(), ("native", 6, &sha), uid, &|| canceled(&cancel)).is_err());
        fs::write(root.path().join("native"), b"changed").unwrap();
        assert!(verify_file(root.path(), ("native", 7, &sha), uid, &|| canceled(&cancel)).is_err());
        symlink("native", root.path().join("link")).unwrap();
        assert!(verify_file(root.path(), ("link", 7, &sha), uid, &|| canceled(&cancel)).is_err());
        stop.send_replace(true);
        assert!(matches!(
            verify_file(root.path(), ("native", 7, &sha), uid, &|| canceled(&cancel)),
            Err(ServiceError::Canceled(_))
        ));
    }
}
