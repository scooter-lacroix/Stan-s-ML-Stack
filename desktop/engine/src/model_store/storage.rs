use super::{
    chat_metadata::ChatMetadata,
    gguf::{KvGeometry, TrainingContext},
    hub::{artifact_leaf, artifact_ok, downloadable_license, lower_hex, repo_ok, variant_id},
    wire::*,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BinaryHeap,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, Write},
    path::{Component, Path, PathBuf},
};

const RECEIPT: &str = "receipt.json";
const RESERVE: u64 = 64 * 1024 * 1024;
const MAX_RECEIPT: u64 = 128 * 1024;
const OWNED_PAGE_SIZE: usize = 24;

pub(crate) struct StoreLease(File);
impl Drop for StoreLease {
    fn drop(&mut self) {
        // flock belongs to the open file description. A concurrent fork
        // can retain a reference until exec even though the FD is CLOEXEC.
        // The transaction is over now, not when the last duplicate closes.
        let _ = self.0.unlock();
    }
}

#[derive(Clone)]
pub(crate) struct Storage {
    pub(crate) root: PathBuf,
}
impl Storage {
    pub(crate) fn new(local_app_data: &Path) -> Result<Self> {
        if !local_app_data.is_absolute()
            || local_app_data
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
        {
            return Err(storage_err());
        }
        #[cfg(windows)]
        {
            let known = crate::windows_native::os::local_app_data().map_err(|_| storage_err())?;
            if local_app_data.parent() != Some(known.as_path()) {
                return Err(storage_err());
            }
        }
        Ok(Self {
            root: local_app_data.join("models-v1"),
        })
    }
    #[cfg(windows)]
    pub(super) fn prepare_windows_shell_directory(&self) -> Result<()> {
        let app = self.app_data()?;
        // Storage::new admits a direct child of the native known folder.
        // Reject redirected or missing ancestors before any possible create.
        validate_dir_chain(app.parent().ok_or_else(storage_err)?)?;
        if !dir_present(app)? {
            // Same atomic owner-only creation and handle verification already
            // used for models. A racing existing leaf is never rewritten.
            owned_dir(app)?;
        }
        Ok(())
    }

    pub(crate) fn lease(&self) -> Result<StoreLease> {
        prepare_app_data(self.app_data()?)?;
        owned_dir(&self.root)?;
        let file = regular_open(&self.root.join("store.lock"), true, true)?;
        file.try_lock().map_err(|_| {
            err(
                "busy",
                "Another application instance is updating or reading the managed model store.",
            )
        })?;
        let lease = StoreLease(file);
        owned_dir(&self.root.join("owned"))?;
        owned_dir(&self.root.join("partial"))?;
        Ok(lease)
    }
    fn app_data(&self) -> Result<&Path> {
        self.root.parent().ok_or_else(storage_err)
    }
    pub(crate) fn stage(&self, handle: &ModelHandle) -> PathBuf {
        self.root.join("partial").join(handle.as_str())
    }
    fn owned(&self, handle: &ModelHandle) -> PathBuf {
        self.root.join("owned").join(handle.as_str())
    }
    pub(crate) fn prepare(&self, model: &OwnedModel) -> Result<(u64, u64, u64, bool)> {
        let path = self.owned(&model.handle);
        let already = dir_present(&path)?;
        if already {
            self.read_owned(&model.handle)?;
        }
        let stage = self.stage(&model.handle);
        let mut resumed = 0u64;
        if !already && dir_present(&stage)? {
            for (i, file) in model.variant.files.iter().enumerate() {
                let staged = stage.join(artifact_leaf(&file.name));
                if let Some(length) = plain_size(&staged)? {
                    if length != file.bytes {
                        return Err(storage_err());
                    }
                    resumed = resumed.checked_add(length).ok_or_else(storage_err)?;
                } else if read_resume(&stage, i)?.is_some() {
                    let part = stage.join(part_name(i));
                    if let Some(length) = plain_size(&part)? {
                        if length <= file.bytes {
                            resumed = resumed.checked_add(length).ok_or_else(storage_err)?;
                        }
                    }
                }
            }
        }
        let free = free_size(&self.root)?;
        let need = if already {
            0
        } else {
            model
                .variant
                .bytes
                .saturating_sub(resumed)
                .saturating_add(RESERVE)
        };
        Ok((free, need, resumed, already))
    }
    /// Cursor order is the exact model handle, independent of filesystem order.
    /// Only retain a page plus one sentinel; never open off-page receipts.
    fn handle_page(
        &self,
        cursor: Option<&ModelHandle>,
    ) -> Result<(Vec<ModelHandle>, Option<ModelHandle>)> {
        let app = self.app_data()?;
        // A missing Windows shell leaf is empty only under the checked
        // Local AppData chain; a refused startup preflight is not absence.
        #[cfg(windows)]
        validate_dir_chain(app.parent().ok_or_else(storage_err)?)?;
        if !dir_present(app)? {
            return Ok((Vec::new(), None));
        }
        // A wrong-type or replaced app directory is not an empty library.
        // Inspect the first app-owned component before trusting child absence.
        check_app_data(app)?;
        let Some(root) = existing_dir(&self.root)? else {
            return Ok((Vec::new(), None));
        };
        private_dir(&root)?;
        let Some(owned) = existing_dir(&root.join("owned"))? else {
            return Ok((Vec::new(), None));
        };
        private_dir(&owned)?;
        let mut candidates: BinaryHeap<ModelHandle> =
            BinaryHeap::with_capacity(OWNED_PAGE_SIZE + 1);
        for entry in fs::read_dir(owned).map_err(|_| storage_err())? {
            let entry = entry.map_err(|_| storage_err())?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            // ModelHandle's ordering is its exact string. Before owning it,
            // reject names that cannot fit the exclusive cursor/page window.
            if cursor.is_some_and(|prior| name <= prior.as_str())
                || (candidates.len() == OWNED_PAGE_SIZE + 1
                    && candidates.peek().is_some_and(|last| name >= last.as_str()))
            {
                continue;
            }
            let Ok(handle) = ModelHandle::parse(name) else {
                continue;
            };
            if candidates.len() < OWNED_PAGE_SIZE + 1 {
                candidates.push(handle);
            } else if let Some(mut greatest) = candidates.peek_mut() {
                *greatest = handle;
            }
        }
        let mut handles = candidates.into_sorted_vec();
        let next_cursor = if handles.len() > OWNED_PAGE_SIZE {
            handles.pop(); // sentinel is the first row of the next page, not its cursor
            handles.last().cloned()
        } else {
            None
        };
        Ok((handles, next_cursor))
    }
    pub(crate) fn list(&self, cursor: Option<&ModelHandle>) -> Result<OwnedModelsPage> {
        let (handles, next_cursor) = self.handle_page(cursor)?;
        let items = handles
            .into_iter()
            .map(|handle| self.owned_metadata(&handle))
            .collect::<Result<Vec<_>>>()?;
        Ok(OwnedModelsPage { items, next_cursor })
    }
    pub(crate) fn owned_metadata(&self, handle: &ModelHandle) -> Result<OwnedModel> {
        let mut model = self.read_owned(handle)?;
        model.integrity = Integrity::NotChecked;
        Ok(model)
    }
    fn read_owned(&self, handle: &ModelHandle) -> Result<OwnedModel> {
        self.read_owned_checked(handle, &|| false)
    }
    fn read_owned_checked(
        &self,
        handle: &ModelHandle,
        check: &impl Fn() -> bool,
    ) -> Result<OwnedModel> {
        local_check(check)?;
        validate_dir_chain(&self.root)?;
        check_app_data(self.app_data()?)?;
        private_dir(&self.root)?;
        private_dir(&self.root.join("owned"))?;
        let dir = self.owned(handle);
        private_dir(&dir)?;
        let model = read_receipt(&dir)?;
        local_check(check)?;
        if &model.handle != handle {
            return Err(storage_err());
        }
        validate_receipt(&model)?;
        for file in &model.variant.files {
            local_check(check)?;
            if plain_size(&dir.join(artifact_leaf(&file.name)))? != Some(file.bytes) {
                return Err(storage_err());
            }
        }
        Ok(model)
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn check_sweep_current(&self, verified: &VerifiedModel) -> Result<()> {
        let handle = &verified.receipt().handle;
        let current = self.read_owned(handle)?;
        let old = verified.receipt();
        if current.variant != old.variant
            || current.repo != old.repo
            || current.revision != old.revision
            || current.license != old.license
        {
            return Err(storage_err());
        }
        verified.check_sweep_shards(&self.owned(handle))
    }
    #[cfg(test)]
    pub(crate) fn resolve(&self, handle: &ModelHandle) -> Result<VerifiedModel> {
        self.resolve_cancelable(handle, || false)
    }
    pub(crate) fn resolve_cancelable(
        &self,
        handle: &ModelHandle,
        canceled: impl Fn() -> bool,
    ) -> Result<VerifiedModel> {
        let mut model = self.read_owned_checked(handle, &canceled)?;
        let dir = self.owned(handle);
        #[cfg(test)]
        let entrypoint = dir.join(artifact_leaf(&model.variant.files[0].name));
        let shard_count = model.variant.files.len();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let mut chat_metadata = ChatMetadata::default();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let mut training_context = TrainingContext::Absent;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let mut kv_geometry = KvGeometry::default();
        let files = model
            .variant
            .files
            .iter()
            .enumerate()
            .map(|(index, f)| {
                local_check(&canceled)?;
                let file = regular_open(&dir.join(artifact_leaf(&f.name)), false, false)?;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                let stamp = super::launch_view::ShardStamp::initial(&file)?;
                let observe_launch = cfg!(all(target_os = "linux", target_arch = "x86_64"));
                let (file, (_chat, _context, _geometry)) =
                    verify_file_impl(file, f, index, shard_count, &canceled, observe_launch)
                        .map_err(|error| {
                            if error.code == "cancelled" {
                                super::verification::canceled()
                            } else {
                                error
                            }
                        })?;
                local_check(&canceled)?;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    training_context = if index == 0 {
                        _context
                    } else {
                        training_context.corroborate(_context)
                    };
                    kv_geometry = if index == 0 {
                        _geometry
                    } else {
                        kv_geometry.corroborate(_geometry)
                    };
                    chat_metadata = if index == 0 {
                        _chat
                    } else {
                        chat_metadata.corroborate(_chat)
                    };
                }

                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                stamp.check(&file)?;
                Ok(VerifiedShard {
                    _file: file,
                    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                    stamp,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        local_check(&canceled)?;
        model.integrity = Integrity::Verified;
        Ok(VerifiedModel {
            model,
            #[cfg(test)]
            entrypoint,
            _files: files,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            chat_metadata,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            training_context,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            kv_geometry,
        })
    }
    pub(crate) fn publish(&self, stage: &Path, model: &OwnedModel) -> Result<()> {
        validate_receipt(model)?;
        if plain_size(&stage.join(RECEIPT))?.is_some() {
            let existing = read_receipt(stage)?;
            if existing.handle != model.handle
                || existing.variant != model.variant
                || existing.repo != model.repo
                || existing.revision != model.revision
                || existing.license != model.license
                || existing.storage_scope != model.storage_scope
            {
                return Err(storage_err());
            }
        } else {
            let mut receipt = regular_open(&stage.join(RECEIPT), false, true)?;
            let bytes = serde_json::to_vec(model).map_err(|_| storage_err())?;
            receipt.write_all(&bytes).map_err(|_| storage_err())?;
            receipt.sync_all().map_err(|_| storage_err())?;
        }
        #[cfg(target_os = "linux")]
        File::open(stage)
            .and_then(|f| f.sync_all())
            .map_err(|_| storage_err())?;
        no_replace(stage, &self.owned(&model.handle))?;
        #[cfg(target_os = "linux")]
        File::open(self.root.join("owned"))
            .and_then(|f| f.sync_all())
            .map_err(|_| err("commitUncertain","The listed files were verified, but Windows or Linux could not confirm the store’s final disk commit. Refresh the owned list, then verify before using it."))?;
        Ok(())
    }
}

fn validate_receipt(model: &OwnedModel) -> Result<()> {
    let v = &model.variant;
    if !repo_ok(&model.repo)
        || !hex(&model.revision, 40)
        || !downloadable_license(&model.license)
        || model.handle != v.id.handle()
        || model.storage_scope != StorageScope::current()
        || !v.downloadable
        || v.format != Format::Gguf
        || v.architecture.as_deref() != Some("llama")
        || v.files.is_empty()
        || v.files.len() > 64
        || v.bytes > 512 * 1024 * 1024 * 1024
        || variant_id(
            &model.repo,
            &model.revision,
            Some(&model.license),
            &v.architecture,
            &v.files,
        ) != v.id
        || v.files
            .iter()
            .any(|f| !artifact_ok(&f.name) || f.bytes < 24 || !hex(&f.sha256, 64))
        || v.files.iter().try_fold(0u64, |n, f| n.checked_add(f.bytes)) != Some(v.bytes)
    {
        return Err(storage_err());
    }
    let mut unique = std::collections::HashSet::new();
    if v.files
        .iter()
        .any(|f| !unique.insert(artifact_leaf(&f.name).to_ascii_lowercase()))
    {
        return Err(storage_err());
    }
    Ok(())
}
fn read_receipt(path: &Path) -> Result<OwnedModel> {
    let file = regular_open(&path.join(RECEIPT), false, false)?;
    if file.metadata().map_err(|_| storage_err())?.len() > MAX_RECEIPT {
        return Err(storage_err());
    }
    serde_json::from_reader(file.take(MAX_RECEIPT)).map_err(|_| storage_err())
}
pub(crate) fn verify_file(
    file: File,
    planned: &ModelFile,
    index: usize,
    shard_count: usize,
    canceled: impl Fn() -> bool,
) -> Result<File> {
    verify_file_impl(file, planned, index, shard_count, canceled, false).map(|(file, _)| file)
}

#[cfg(test)]
thread_local! {
    pub(super) static HASHED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static READ_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn verify_file_impl(
    file: File,
    planned: &ModelFile,
    index: usize,
    shard_count: usize,
    canceled: impl Fn() -> bool,
    observe_launch: bool,
) -> Result<(File, (ChatMetadata, TrainingContext, KvGeometry))> {
    let metadata = verify_open_file_with_geometry(
        &file,
        planned,
        index,
        shard_count,
        canceled,
        observe_launch,
    )?;
    Ok((file, metadata))
}

/// Re-attests bytes on the original descriptor, never a pathname. Callers
/// own the verification phase and check exact inode metadata around the read.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) fn verify_open_file(
    file: &File,
    planned: &ModelFile,
    index: usize,
    shard_count: usize,
    canceled: impl Fn() -> bool,
    observe_launch: bool,
) -> Result<(ChatMetadata, TrainingContext)> {
    verify_open_file_with_geometry(file, planned, index, shard_count, canceled, observe_launch)
        .map(|(chat, context, _)| (chat, context))
}

fn verify_open_file_with_geometry(
    mut file: &File,
    planned: &ModelFile,
    index: usize,
    shard_count: usize,
    canceled: impl Fn() -> bool,
    observe_launch: bool,
) -> Result<(ChatMetadata, TrainingContext, KvGeometry)> {
    if canceled() {
        return Err(super::download::canceled());
    }
    if file.metadata().map_err(|_| storage_err())?.len() != planned.bytes {
        return Err(err(
            "integrity",
            "A managed artifact has the wrong byte count.",
        ));
    }
    file.rewind().map_err(|_| storage_err())?;
    // BufReader may look ahead beyond the GGUF header. Hash all underlying
    // bytes fetched by it, including lookahead, then continue the remaining
    // range from the same open file offset. No second time-of-read or rewind
    // can attach a different template to the subsequently verified hash.
    struct VerifiedRead<'a, R, F> {
        source: &'a mut R,
        canceled: &'a F,
        hash: &'a mut Sha256,
        left: &'a mut u64,
    }
    impl<R: Read, F: Fn() -> bool> Read for VerifiedRead<'_, R, F> {
        fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
            if (self.canceled)() {
                return Err(std::io::Error::other(
                    "Managed model verification was stopped.",
                ));
            }
            let cap = (*self.left).min(bytes.len() as u64) as usize;
            let count = self.source.read(&mut bytes[..cap])?;
            #[cfg(test)]
            READ_BYTES.set(READ_BYTES.get() + count);
            if (self.canceled)() {
                return Err(std::io::Error::other(
                    "Managed model verification was stopped.",
                ));
            }
            *self.left -= count as u64;
            self.hash.update(&bytes[..count]);
            Ok(count)
        }
    }
    let mut hash = Sha256::new();
    let mut remaining = planned.bytes;
    let identity = super::gguf::verify_identity(
        VerifiedRead {
            source: &mut file,
            canceled: &canceled,
            hash: &mut hash,
            left: &mut remaining,
        },
        index,
        shard_count,
        observe_launch,
    );
    if canceled() {
        return Err(super::download::canceled());
    }
    let metadata = identity?;
    let mut scratch = vec![0u8; 128 * 1024];
    while remaining > 0 {
        if canceled() {
            return Err(super::download::canceled());
        }
        let chunk = remaining.min(scratch.len() as u64) as usize;
        file.read_exact(&mut scratch[..chunk])
            .map_err(|_| storage_err())?;
        #[cfg(test)]
        READ_BYTES.set(READ_BYTES.get() + chunk);
        if canceled() {
            return Err(super::download::canceled());
        }
        hash.update(&scratch[..chunk]);
        remaining -= chunk as u64;
    }
    if canceled() {
        return Err(super::download::canceled());
    }
    if file.read(&mut scratch[..1]).map_err(|_| storage_err())? != 0
        || lower_hex(&hash.finalize()) != planned.sha256
    {
        return Err(err(
            "integrity",
            "A managed artifact failed the reviewed SHA-256 checksum.",
        ));
    }
    file.rewind().map_err(|_| storage_err())?;
    if canceled() {
        return Err(super::download::canceled());
    }
    #[cfg(test)]
    HASHED.set(HASHED.get() + 1);
    Ok(metadata)
}

fn local_check(canceled: &impl Fn() -> bool) -> Result<()> {
    if canceled() {
        Err(super::verification::canceled())
    } else {
        Ok(())
    }
}

pub(crate) fn storage_err() -> ModelError {
    err("storage","The private model store could not be safely read or updated; no existing model is overwritten.")
}
fn not_found(error: &std::io::Error) -> bool {
    error.kind() == std::io::ErrorKind::NotFound
}
fn reparse(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(target_os = "linux")]
    {
        metadata.file_type().is_symlink()
    }
}
pub(crate) fn dir_present(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() && !reparse(&meta) => Ok(true),
        Err(e) if not_found(&e) => Ok(false),
        _ => Err(storage_err()),
    }
}
fn existing_dir(path: &Path) -> Result<Option<PathBuf>> {
    if !dir_present(path)? {
        return Ok(None);
    }
    validate_dir_chain(path)?;
    Ok(Some(path.to_owned()))
}
pub(crate) fn validate_dir_chain(path: &Path) -> Result<()> {
    for p in path.ancestors().filter(|p| p.is_absolute()) {
        if !dir_present(p)? {
            return Err(storage_err());
        }
    }
    Ok(())
}
#[cfg(target_os = "linux")]
fn ensure_tree(path: &Path) -> Result<()> {
    let mut chain = path
        .ancestors()
        .filter(|p| p.is_absolute())
        .collect::<Vec<_>>();
    chain.reverse();
    for p in chain {
        if !dir_present(p)? {
            owned_dir(p)?;
        }
    }
    Ok(())
}
pub(crate) fn prepare_app_data(path: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        ensure_tree(path)?;
        check_app_data(path)
    }
    #[cfg(windows)]
    {
        // Storage::new admits only the application leaf of the actual known
        // folder. Never create or modify the profile/known folder itself.
        validate_dir_chain(path.parent().ok_or_else(storage_err)?).map_err(|_| {
            err("storage", "The Windows Local AppData folder is missing or redirected. The private model store was not created.")
        })?;
        owned_dir(path)
    }
}
pub(crate) fn check_app_data(path: &Path) -> Result<()> {
    #[cfg(windows)]
    {
        private_dir(path)
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        let metadata = fs::symlink_metadata(path).map_err(|_| storage_err())?;
        // The parent cannot lend another principal rename/delete authority
        // over the protected root. A regular 0755 user-owned base is fine.
        // SAFETY: read-only UID query without arguments.
        if !metadata.is_dir()
            || metadata.uid() != unsafe { libc::geteuid() }
            || metadata.mode() & 0o022 != 0
        {
            return Err(storage_err());
        }
        Ok(())
    }
}
pub(crate) fn private_dir(path: &Path) -> Result<()> {
    if !dir_present(path)? {
        return Err(storage_err());
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        let meta = fs::symlink_metadata(path).map_err(|_| storage_err())?;
        // SAFETY: read-only UID query without arguments.
        if meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
            return Err(storage_err());
        }
    }
    #[cfg(windows)]
    super::win_storage::private_acl(path)?;
    Ok(())
}
pub(crate) fn owned_dir(path: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::DirBuilderExt;
        match fs::DirBuilder::new().mode(0o700).create(path) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
            Err(_) => return Err(storage_err()),
        }
        private_dir(path)
    }
    #[cfg(windows)]
    super::win_storage::ensure_private_dir(path)
}

pub(crate) fn plain_size(path: &Path) -> Result<Option<u64>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if safe_file_meta(&meta) => Ok(Some(meta.len())),
        Err(e) if not_found(&e) => Ok(None),
        _ => Err(storage_err()),
    }
}
pub(super) fn safe_file_meta(meta: &fs::Metadata) -> bool {
    if !meta.is_file() || reparse(meta) {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: read-only UID query without arguments.
        meta.nlink() == 1 && meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o077 == 0
    }
    #[cfg(windows)]
    {
        true
    }
}

/// Write existing only when explicitly allowed; immutable reads exclude a
/// second write/delete handle on Windows and never follow a final redirect.
pub(crate) fn regular_open(path: &Path, existing: bool, write: bool) -> Result<File> {
    if !write || existing {
        match plain_size(path)? {
            Some(_) => (),
            None if write => (),
            None => return Err(storage_err()),
        }
    }
    let mut opt = OpenOptions::new();
    opt.read(true);
    if write {
        opt.write(true);
        if existing {
            opt.create(true);
        } else {
            opt.create_new(true);
        }
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opt.mode(0o600)
            .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opt.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
                                       // The lock file needs independent shared handles for the OS byte lock.
        if !write {
            opt.share_mode(1);
        }
    }
    let file = opt.open(path).map_err(|_| storage_err())?;
    if !safe_file_meta(&file.metadata().map_err(|_| storage_err())?) {
        return Err(storage_err());
    }
    #[cfg(windows)]
    super::win_storage::one_link(&file)?;
    Ok(file)
}
pub(crate) fn remove_owned_file(path: &Path) -> Result<()> {
    if plain_size(path)?.is_some() {
        fs::remove_file(path).map_err(|_| storage_err())?;
    }
    Ok(())
}

pub(crate) fn part_name(index: usize) -> String {
    format!("pending-{index}.part")
}
fn resume_name(index: usize) -> String {
    format!("pending-{index}.etag")
}
pub(crate) fn strong_etag(value: &str) -> bool {
    value.len() <= 144
        && value.len() > 2
        && value.starts_with('"')
        && value.ends_with('"')
        && value.as_bytes()[1..value.len() - 1]
            .iter()
            .all(|&b| b.is_ascii_graphic() && b != b'"')
}
pub(crate) fn read_resume(stage: &Path, index: usize) -> Result<Option<String>> {
    let path = stage.join(resume_name(index));
    let Some(size) = plain_size(&path)? else {
        return Ok(None);
    };
    if size > 144 {
        return Ok(None);
    }
    let mut tag = String::new();
    regular_open(&path, false, false)?
        .take(145)
        .read_to_string(&mut tag)
        .map_err(|_| storage_err())?;
    Ok(strong_etag(&tag).then_some(tag))
}
pub(crate) fn write_resume(stage: &Path, index: usize, value: Option<&str>) -> Result<()> {
    let path = stage.join(resume_name(index));
    remove_owned_file(&path)?;
    if let Some(value) = value.filter(|v| strong_etag(v)) {
        let mut file = regular_open(&path, false, true)?;
        file.write_all(value.as_bytes())
            .map_err(|_| storage_err())?;
        file.sync_all().map_err(|_| storage_err())?;
    }
    Ok(())
}

pub(crate) fn no_replace(from: &Path, to: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    let success = {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        let old = CString::new(from.as_os_str().as_bytes()).map_err(|_| storage_err())?;
        let new = CString::new(to.as_os_str().as_bytes()).map_err(|_| storage_err())?;
        // SAFETY: both NUL-terminated paths remain live, with no-replace flags.
        unsafe {
            libc::renameat2(
                libc::AT_FDCWD,
                old.as_ptr(),
                libc::AT_FDCWD,
                new.as_ptr(),
                libc::RENAME_NOREPLACE,
            ) == 0
        }
    };
    #[cfg(windows)]
    let success = {
        use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_WRITE_THROUGH};
        let old = wide(from);
        let new = wide(to);
        // SAFETY: live NUL-terminated buffers; no replace/copy flags.
        unsafe { MoveFileExW(old.as_ptr(), new.as_ptr(), MOVEFILE_WRITE_THROUGH) != 0 }
    };
    if success {
        Ok(())
    } else {
        Err(storage_err())
    }
}
#[cfg(windows)]
fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}
fn free_size(path: &Path) -> Result<u64> {
    #[cfg(target_os = "linux")]
    {
        use std::{ffi::CString, mem::MaybeUninit, os::unix::ffi::OsStrExt};
        let path = CString::new(path.as_os_str().as_bytes()).map_err(|_| storage_err())?;
        let mut out = MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: live C path and correctly typed output, trusted only on success.
        if unsafe { libc::statvfs(path.as_ptr(), out.as_mut_ptr()) } != 0 {
            return Err(storage_err());
        }
        let out = unsafe { out.assume_init() };
        u64::try_from(u128::from(out.f_bavail) * u128::from(out.f_frsize))
            .map_err(|_| storage_err())
    }
    #[cfg(windows)]
    {
        use std::ptr::null_mut;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
        let path = wide(path);
        let mut bytes = 0;
        // SAFETY: live NUL-terminated path and valid writable free-byte output only.
        if unsafe { GetDiskFreeSpaceExW(path.as_ptr(), &mut bytes, null_mut(), null_mut()) } == 0 {
            Err(storage_err())
        } else {
            Ok(bytes)
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod pagination_tests {
    use super::*;
    #[test]
    fn ends_the_transaction_even_when_an_open_file_description_is_still_referenced() {
        let tmp = tempfile::tempdir().unwrap();
        let storage = Storage {
            root: tmp.path().join("models"),
        };
        let lease = storage.lease().unwrap();
        // try_clone duplicates the same POSIX open file description, just
        // as a child can inherit it temporarily between fork and exec.
        let inherited = lease.0.try_clone().unwrap();
        assert!(matches!(storage.lease(),Err(error) if error.code=="busy"));
        drop(lease);
        let next = storage
            .lease()
            .expect("ending the scoped transaction releases the lock immediately");
        assert!(matches!(storage.lease(),Err(error) if error.code=="busy"));
        drop(inherited);
        drop(next);
        assert!(storage.lease().is_ok());
    }

    #[test]
    fn stable_bounded_cursor_enumerates_more_than_the_former_cap() {
        let tmp = tempfile::tempdir().unwrap();
        let storage = Storage {
            root: tmp.path().join("models"),
        };
        let _lease = storage.lease().unwrap();
        // Reverse insertion makes filesystem enumeration order irrelevant.
        let handles = (0..529)
            .map(|i| ModelHandle::from_digest(&format!("{i:064x}")))
            .collect::<Vec<_>>();
        for handle in handles.iter().rev() {
            owned_dir(&storage.owned(handle)).unwrap();
        }
        // Malformed UTF-8, a likely heap contender with a non-hex suffix,
        // and a rejected name near the opposite lexical bound never enter a page.
        use std::{ffi::OsString, os::unix::ffi::OsStringExt};
        let namespace = storage.root.join("owned");
        let malformed = [
            OsString::from_vec(b"gguf-\xff".to_vec()),
            OsString::from(format!("gguf-{}g", "0".repeat(63))),
            OsString::from(format!("gguf-{}G", "f".repeat(63))),
        ];
        for name in malformed {
            owned_dir(&namespace.join(name)).unwrap();
        }
        let mut actual = Vec::new();
        let mut after = None;
        loop {
            let (page, next) = storage.handle_page(after.as_ref()).unwrap();
            assert!(page.len() <= OWNED_PAGE_SIZE);
            if let Some(ref n) = next {
                assert_eq!(page.last(), Some(n));
            }
            actual.extend(page);
            if next.is_none() {
                break;
            }
            after = next;
        }
        assert_eq!(actual, handles);
        let empty = storage.list(actual.last()).unwrap();
        assert!(empty.items.is_empty());
        assert!(empty.next_cursor.is_none());
    }
}
