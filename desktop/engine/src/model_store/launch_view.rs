//! Native Linux launch binds verified model inodes without copying shards.
//! The installed files are normally immutable: Rusty downloads to private
//! staging and publishes a new directory, never rewriting a published file.
//! Open handles preserve identity through rename/unlink; metadata checks
//! detect observable changes before launch. Filesystem timestamps can coalesce:
//! a same-size in-place edit with identical observed timestamps and link count
//! is not distinguishable from an unchanged file. The store never does that;
//! arbitrary same-UID writers to live inodes are not isolated by this cache.

use super::{hub::artifact_leaf, wire::*};
use std::{
    fs::{self, File, Metadata, Permissions},
    os::{
        fd::AsRawFd,
        unix::fs::{symlink, MetadataExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ShardStamp {
    device: u64,
    inode: u64,
    links: u64,
    owner: u32,
    size: u64,
    mtime: (i64, i64),
    ctime: (i64, i64),
    mode: u32,
}

impl ShardStamp {
    fn from_meta(meta: &Metadata) -> Result<Self> {
        if !meta.is_file() {
            return Err(binding_error());
        }
        Ok(Self {
            device: meta.dev(),
            inode: meta.ino(),
            links: meta.nlink(),
            owner: meta.uid(),
            size: meta.len(),
            mtime: (meta.mtime(), meta.mtime_nsec()),
            ctime: (meta.ctime(), meta.ctime_nsec()),
            mode: meta.mode(),
        })
    }

    pub(super) fn initial(file: &File) -> Result<Self> {
        let meta = file.metadata().map_err(|_| binding_error())?;
        // Bind the original ownership/single-link policy to the same stamp
        // that will bracket verification, not just the earlier open call.
        if !super::storage::safe_file_meta(&meta) {
            return Err(changed());
        }
        Self::from_meta(&meta)
    }

    fn read(file: &File) -> Result<Self> {
        Self::from_meta(&file.metadata().map_err(|_| binding_error())?)
    }

    pub(super) fn check(self, file: &File) -> Result<()> {
        self.require_exact(Self::read(file)?)
    }

    fn require_exact(self, current: Self) -> Result<()> {
        if self != current {
            return Err(changed());
        }
        Ok(())
    }

    fn launch_metadata(
        self,
        file: &File,
        strict: bool,
        reverify: impl FnOnce() -> Result<()>,
    ) -> Result<Metadata> {
        let meta = file.metadata().map_err(|_| binding_error())?;
        let observed = Self::from_meta(&meta)?;
        if observed != self {
            // A name may be added or removed even when ctime coalesces. A
            // ctime change or retirement of its sole name is not evidence
            // of unchanged bytes. Interactive start can re-attest the
            // original held file. A multiply-linked file is never admitted.
            if strict
                || observed.links > 1
                || (Self {
                    ctime: self.ctime,
                    links: self.links,
                    ..observed
                }) != self
            {
                return Err(changed());
            }
            reverify()?;
            observed.check(file)?;
        }
        Ok(meta)
    }
}

struct LaunchAlias {
    path: PathBuf,
    metadata: Metadata,
}

/// Owns both the ephemeral alias namespace and every verified read-only
/// descriptor for the lifetime of the child and its process-group cleanup.
pub(crate) struct ModelLaunchView {
    directory: tempfile::TempDir,
    aliases: Vec<LaunchAlias>,
    model: Arc<VerifiedModel>,
}

impl ModelLaunchView {
    /// Observed while hashing the very same retained files the worker receives.
    /// This is a declaration in the file, not the worker's per-slot context.
    pub(crate) fn model_training_context(&self) -> (Option<u32>, bool) {
        self.model.training_context.facts()
    }

    pub(crate) fn entrypoint(&self) -> &Path {
        // Construction rejects empty receipt/file inventories.
        &self.aliases[0].path
    }

    pub(crate) fn root(&self) -> &Path {
        self.directory.path()
    }

    /// Exact verifier-approved stamps for the native child's pre-exec checks.
    /// Do not obtain a fresh stamp from the current file here.
    pub(crate) fn stamps(&self) -> impl Iterator<Item = (&Path, &Metadata)> {
        self.aliases
            .iter()
            .map(|alias| (alias.path.as_path(), &alias.metadata))
    }

    #[cfg(test)]
    pub(crate) fn files(&self) -> impl Iterator<Item = (&Path, &File)> {
        self.stamps()
            .map(|(path, _)| path)
            .zip(self.model._files.iter().map(|shard| &shard._file))
    }

    pub(crate) fn check_open_files(&self) -> Result<()> {
        for (alias, shard) in self.aliases.iter().zip(&self.model._files) {
            ShardStamp::from_meta(&alias.metadata)?.check(&shard._file)?;
        }
        Ok(())
    }
}

impl VerifiedModel {
    #[cfg(test)]
    pub(crate) fn into_launch_view(self) -> Result<ModelLaunchView> {
        Arc::new(self).launch_view(false, || false)
    }

    pub(crate) fn check_sweep_shards(&self, dir: &Path) -> Result<()> {
        for (file, shard) in self.model.variant.files.iter().zip(&self._files) {
            let named =
                fs::symlink_metadata(dir.join(artifact_leaf(&file.name))).map_err(|_| changed())?;
            shard.stamp.require_exact(ShardStamp::from_meta(&named)?)?;
            shard.stamp.check(&shard._file)?;
        }
        Ok(())
    }

    pub(crate) fn launch_view(
        self: Arc<Self>,
        strict: bool,
        canceled: impl Fn() -> bool,
    ) -> Result<ModelLaunchView> {
        let files = &self.model.variant.files;
        let names = names(files)?;
        if names.len() != self._files.len() {
            return Err(binding_error());
        }
        let directory = tempfile::Builder::new()
            .prefix("rusty-model-")
            .permissions(Permissions::from_mode(0o700))
            .tempdir_in("/tmp")
            .map_err(|_| binding_error())?;
        let pid = std::process::id();
        let mut aliases = Vec::with_capacity(names.len());
        for (index, (basename, shard)) in names.into_iter().zip(&self._files).enumerate() {
            if canceled() {
                return Err(super::download::canceled());
            }
            let metadata = shard.stamp.launch_metadata(&shard._file, strict, || {
                super::storage::verify_open_file(
                    &shard._file,
                    &files[index],
                    index,
                    files.len(),
                    &canceled,
                    false,
                )
                .map(drop)
            })?;
            let path = directory.path().join(basename);
            let held = format!("/proc/{pid}/fd/{}", shard._file.as_raw_fd());
            symlink(held, &path).map_err(|_| binding_error())?;
            // The exact same observation must describe the resolved alias as
            // well as the descriptor the child will validate before exec.
            let resolved = fs::metadata(&path).map_err(|_| binding_error())?;
            ShardStamp::from_meta(&metadata)?.require_exact(ShardStamp::from_meta(&resolved)?)?;
            aliases.push(LaunchAlias { path, metadata });
        }
        Ok(ModelLaunchView {
            directory,
            aliases,
            model: self,
        })
    }
}

fn names(files: &[ModelFile]) -> Result<Vec<&str>> {
    if files.is_empty() || files.len() > 64 {
        return Err(binding_error());
    }
    let names: Vec<_> = files.iter().map(|file| artifact_leaf(&file.name)).collect();
    if names.len() > 1 {
        let suffix = format!("-00001-of-{:05}.gguf", names.len());
        let prefix = names[0]
            .strip_suffix(&suffix)
            .filter(|base| !base.is_empty())
            .ok_or_else(binding_error)?;
        // The pinned runtime derives siblings from the first lexical path,
        // not by enumerating arbitrary files. Preserve its required ordered
        // basename contract even after the source files' names are replaced.
        for (index, basename) in names.iter().enumerate() {
            let expected = format!("-{:05}-of-{:05}.gguf", index + 1, names.len());
            if basename.strip_prefix(prefix) != Some(expected.as_str()) {
                return Err(binding_error());
            }
        }
    }
    Ok(names)
}

fn binding_error() -> ModelError {
    err("runtimeBinding", "Could not bind the checked model to a private native launch view. Ensure this Linux session allows access to its own process descriptors, then retry. No substitute was opened.")
}

fn changed() -> ModelError {
    err("integrity", "A checked model file changed before launch. Reverify it in Models; no substitute was opened.")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_store::{hub::digest, verified_fd_fixture};
    use std::{
        io::{Seek, Write},
        os::fd::AsRawFd,
        process::Command,
    };

    const CHILD: &str = "model_store::launch_view::tests::mmap_child";

    #[test]
    fn unchanged_interactive_view_does_not_rehash_and_late_unlink_fails_closed() {
        use super::super::storage::HASHED;

        let home = tempfile::tempdir().unwrap();
        let model = Arc::new(verified_fd_fixture(home.path(), 1));
        let before = HASHED.get();
        let existing = model.clone().launch_view(false, || false).unwrap();
        assert_eq!(HASHED.get(), before);
        let (alias, pinned) = existing.stamps().next().unwrap();
        assert_eq!(
            ShardStamp::from_meta(pinned).unwrap(),
            model._files[0].stamp
        );

        let original = model.entrypoint();
        fs::remove_file(original).unwrap();
        // Unlink changes the original inode's link count even on a coarse
        // filesystem. An already-admitted view cannot refresh this stamp.
        assert!(existing.check_open_files().is_err());
        assert_eq!(HASHED.get(), before);
        assert!(alias.exists());
    }

    #[test]
    fn held_file_rehash_obeys_cancel_and_a_new_metadata_change_invalidates_the_read() {
        use super::super::storage::HASHED;
        use std::cell::Cell;

        let home = tempfile::tempdir().unwrap();
        let model = Arc::new(verified_fd_fixture(home.path(), 1));
        let original = model.entrypoint();
        let held = &model._files[0]._file;
        fs::remove_file(original).unwrap();
        assert_eq!(held.metadata().unwrap().nlink(), 0);
        let before_mode = held.metadata().unwrap().mode() & 0o777;
        let before = HASHED.get();

        let reads = Cell::new(0);
        let outcome = model.clone().launch_view(false, || {
            reads.set(reads.get() + 1);
            reads.get() >= 3
        });
        assert!(matches!(outcome, Err(e) if e.code == super::super::download::canceled().code));
        assert_eq!(HASHED.get(), before);

        let reads = Cell::new(0);
        let outcome = model.clone().launch_view(false, || {
            reads.set(reads.get() + 1);
            if reads.get() == 2 {
                // The retired inode is still the one being read. Toggle
                // only owner-write on this private test file, yielding an
                // independently observable post-review stamp at any clock resolution.
                held.set_permissions(Permissions::from_mode(before_mode ^ 0o200))
                    .unwrap();
            }
            false
        });
        assert!(matches!(outcome, Err(e) if e.code == "integrity"));
        assert_eq!(
            HASHED.get(),
            before + 1,
            "unchanged bytes passed, changed mode did not"
        );
        assert!(!original.exists());
    }

    #[test]
    fn newly_multiply_linked_inode_is_rejected_before_hash_or_reuse() {
        use super::super::storage::HASHED;
        let home = tempfile::tempdir().unwrap();
        let model = Arc::new(verified_fd_fixture(home.path(), 1));
        let before = HASHED.get();
        fs::hard_link(model.entrypoint(), home.path().join("unexpected-link")).unwrap();
        assert!(ShardStamp::initial(&model._files[0]._file).is_err());
        for strict in [false, true] {
            assert!(
                matches!(model.clone().launch_view(strict, || false), Err(e) if e.code == "integrity")
            );
        }
        assert_eq!(
            HASHED.get(),
            before,
            "The extra link is not an eligible rehash path."
        );
    }

    #[test]
    fn ctime_only_difference_requires_interactive_reverification_not_a_strict_sweep() {
        use std::cell::Cell;

        let home = tempfile::tempdir().unwrap();
        let model = verified_fd_fixture(home.path(), 1);
        let file = &model._files[0]._file;
        let observed = ShardStamp::read(file).unwrap();
        // Deliberately supply an older comparable observation. Whether the
        // local filesystem assigned two distinct ctimes is not under test.
        let earlier = ShardStamp {
            ctime: (observed.ctime.0 - 1, observed.ctime.1),
            ..observed
        };
        let calls = Cell::new(0);
        let review = || {
            calls.set(calls.get() + 1);
            Ok(())
        };
        assert!(
            matches!(earlier.launch_metadata(file, true, review), Err(e) if e.code == "integrity")
        );
        assert_eq!(calls.get(), 0);
        let checked = earlier.launch_metadata(file, false, review).unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(ShardStamp::from_meta(&checked).unwrap(), observed);
    }

    #[test]
    fn strict_sweep_reuses_real_hashes_and_rejects_rewritten_shard_with_restored_mtime() {
        use super::super::storage::{Storage, HASHED};
        use std::fs::FileTimes;

        let home = tempfile::tempdir().unwrap();
        // Set up a normal owned two-shard model, then count only the
        // subsequent real production re-resolve for this sweep.
        let fixture = verified_fd_fixture(home.path(), 2);
        let handle = fixture.receipt().handle.clone();
        drop(fixture);
        let store = Storage::new(&home.path().join("verified-fd-models")).unwrap();
        let before = HASHED.get();
        let model = Arc::new(store.resolve(&handle).unwrap());
        assert_eq!(HASHED.get() - before, 2);
        let benchmark = model.clone().launch_view(true, || false).unwrap();
        let second = model.clone().launch_view(true, || false).unwrap();
        assert_ne!(benchmark.root(), second.root());
        assert!(Arc::ptr_eq(&benchmark.model, &second.model));
        store.check_sweep_current(&model).unwrap();
        assert_eq!(HASHED.get() - before, 2);

        let path = model.entrypoint();
        let original_mtime = fs::metadata(path).unwrap().modified().unwrap();
        let mut writer = File::options().write(true).open(path).unwrap();
        writer.seek(std::io::SeekFrom::End(-1)).unwrap();
        writer.write_all(b"x").unwrap();
        writer
            .set_times(FileTimes::new().set_modified(original_mtime))
            .unwrap();
        assert_eq!(
            fs::metadata(path).unwrap().modified().unwrap(),
            original_mtime
        );
        // Retire the old generation as a real publisher can. A retained,
        // single-link-then-unlinked inode requires a successful new hash
        // before interactive use even if the kernel coalesced timestamps.
        fs::remove_file(path).unwrap();
        assert_eq!(writer.metadata().unwrap().nlink(), 0);
        assert!(store.check_sweep_current(&model).is_err());
        assert!(
            matches!(model.clone().launch_view(true, || false), Err(e) if e.code == "integrity")
        );
        assert!(matches!(benchmark.check_open_files(), Err(e) if e.code == "integrity"));
        assert!(matches!(model.clone().launch_view(false, || false),
            Err(e) if e.code == "integrity" && e.message.contains("checksum")));
        assert_eq!(HASHED.get() - before, 2);
    }

    #[test]
    #[ignore = "invoked only by the owned cross-exec model binding fixture"]
    fn mmap_child() {
        let head = std::env::var_os("RUSTY_MODEL_QA_HEAD").expect("isolated test launch");
        let head = PathBuf::from(head);
        let count = std::env::var("RUSTY_MODEL_QA_SHARDS")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        let inherited = std::env::var("RUSTY_MODEL_QA_PARENT_FDS").unwrap();
        let inherited: Vec<_> = inherited
            .split(',')
            .map(|fd| fd.parse::<i32>().unwrap())
            .collect();
        assert_eq!(inherited.len(), count);
        let root = head.parent().unwrap();
        let prefix = if count > 1 {
            let suffix = format!("-00001-of-{count:05}.gguf");
            Some(
                head.file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .strip_suffix(&suffix)
                    .unwrap(),
            )
        } else {
            None
        };
        assert_eq!(fs::read_dir(root).unwrap().count(), count);
        for (index, inherited_fd) in inherited.into_iter().enumerate() {
            let path = match prefix {
                None => head.clone(),
                Some(prefix) => root.join(format!("{prefix}-{:05}-of-{count:05}.gguf", index + 1)),
            };
            let actual = fs::metadata(&path).unwrap();
            // A reused fd number is not an inherited model handle.
            if let Ok(unexpected) = fs::metadata(format!("/proc/self/fd/{inherited_fd}")) {
                assert_ne!(
                    (actual.dev(), actual.ino()),
                    (unexpected.dev(), unexpected.ino())
                );
            }
            let model = File::open(&path).unwrap();
            let size = model.metadata().unwrap().len() as usize;
            // SAFETY: the file is live, size is the verified fixture's
            // positive size, and the exact range is unmapped before return.
            let memory = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    size,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    model.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(memory, libc::MAP_FAILED);
            let mapped = unsafe { std::slice::from_raw_parts(memory.cast::<u8>(), size) };
            assert_eq!(&mapped[..4], b"GGUF");
            println!("verified-shard:{index}:{}", digest(mapped));
            assert_eq!(unsafe { libc::munmap(memory, size) }, 0);
        }
    }

    #[test]
    fn every_replaced_and_unlinked_shard_stays_bound_after_exec_and_mmap() {
        use std::fs::OpenOptions;

        for count in [1, 2] {
            let home = tempfile::tempdir().unwrap();
            let verified = verified_fd_fixture(home.path(), count);
            let root = verified.entrypoint().parent().unwrap().to_path_buf();
            let mut expected = Vec::with_capacity(count);
            let mut descriptors = Vec::with_capacity(count);
            for (index, (file, shard)) in verified
                .receipt()
                .variant
                .files
                .iter()
                .zip(&verified._files)
                .enumerate()
            {
                let path = root.join(artifact_leaf(&file.name));
                let moved = root.join(format!("old-model-{index}"));
                let data = fs::read(&path).unwrap();
                expected.push(digest(&data));
                descriptors.push(shard._file.as_raw_fd().to_string());
                // Simulate a benign atomic replacement; exact names remain
                // present with same-size, independently backed wrong bytes.
                fs::rename(&path, &moved).unwrap();
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .unwrap()
                    .write_all(&vec![b'x'; data.len()])
                    .unwrap();
                fs::remove_file(moved).unwrap();
                assert_ne!(digest(&fs::read(path).unwrap()), expected[index]);
            }

            use super::super::storage::HASHED;
            let before = HASHED.get();
            let view = verified.into_launch_view().unwrap();
            assert_eq!(HASHED.get() - before, count);
            let aliases = view.root().to_path_buf();
            assert_eq!(
                fs::metadata(&aliases).unwrap().permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(fs::read_dir(&aliases).unwrap().count(), count);
            for (path, fd) in view.files() {
                let link = fs::symlink_metadata(path).unwrap();
                assert!(link.file_type().is_symlink());
                assert!(link.len() < 64, "No model data was copied into an alias");
                let data = fd.metadata().unwrap();
                let linked = fs::metadata(path).unwrap();
                assert_eq!(data.nlink(), 0); // open inode survived removal
                assert_eq!((data.dev(), data.ino()), (linked.dev(), linked.ino()));
                // SAFETY: flag query on an existing live file descriptor.
                assert_ne!(
                    unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFD) } & libc::FD_CLOEXEC,
                    0
                );
                assert_eq!(
                    // SAFETY: the descriptor belongs to this live verified file.
                    unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GETFL) } & libc::O_ACCMODE,
                    libc::O_RDONLY,
                );
            }
            view.check_open_files().unwrap();
            let got = Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", CHILD, "--nocapture"])
                .env("RUSTY_MODEL_QA_HEAD", view.entrypoint())
                .env("RUSTY_MODEL_QA_SHARDS", count.to_string())
                .env("RUSTY_MODEL_QA_PARENT_FDS", descriptors.join(","))
                .output()
                .unwrap();
            assert!(
                got.status.success(),
                "{}",
                String::from_utf8_lossy(&got.stderr)
            );
            let observed = String::from_utf8(got.stdout).unwrap();
            for (index, sha) in expected.iter().enumerate() {
                assert!(
                    observed.contains(&format!("verified-shard:{index}:{sha}")),
                    "{observed}"
                );
            }
            drop(view);
            assert!(!aliases.exists());
        }
    }

    #[test]
    fn rejects_same_size_in_place_change_before_a_view_and_after_its_admission_stamp() {
        use std::os::fd::AsFd;

        fn modify_held_inode(model: &VerifiedModel) {
            let file = &model._files[0]._file;
            let path = model.entrypoint();
            let mut writer = File::options().write(true).open(path).unwrap();
            let last = file.metadata().unwrap().len() - 1;
            writer.seek(std::io::SeekFrom::Start(last)).unwrap();
            writer.write_all(b"X").unwrap();
            // Force a distinct mtime even on coarse timestamp filesystems.
            let before = model._files[0].stamp.mtime.0;
            let marks = [
                libc::timespec {
                    tv_sec: 0,
                    tv_nsec: libc::UTIME_OMIT,
                },
                libc::timespec {
                    tv_sec: before + 2,
                    tv_nsec: 0,
                },
            ];
            // SAFETY: writer and the two-element timestamps array are live.
            assert_eq!(
                unsafe { libc::futimens(writer.as_fd().as_raw_fd(), marks.as_ptr()) },
                0
            );
        }

        let home = tempfile::tempdir().unwrap();
        let model = verified_fd_fixture(home.path(), 1);
        modify_held_inode(&model);
        assert!(matches!(model.into_launch_view(), Err(error) if error.code == "integrity"));
        let second = tempfile::tempdir().unwrap();
        let model = verified_fd_fixture(second.path(), 1);
        let view = model.into_launch_view().unwrap();
        modify_held_inode(&view.model);
        assert!(matches!(view.check_open_files(), Err(error) if error.code == "integrity"));
    }

    #[test]
    fn refuses_misordered_or_differently_named_split_shards() {
        let file = |name: &str| ModelFile {
            name: name.into(),
            bytes: 0,
            sha256: String::new(),
        };
        let first = "subdir/tiny-00001-of-00002.gguf";
        let second = "subdir/tiny-00002-of-00002.gguf";
        assert_eq!(
            names(&[file(first), file(second)]).unwrap(),
            ["tiny-00001-of-00002.gguf", "tiny-00002-of-00002.gguf"]
        );
        for pair in [
            [second, first],
            [first, "tiny-other-00002-of-00002.gguf"],
            [first, "tiny-00002-of-00003.gguf"],
        ] {
            assert!(names(&[file(pair[0]), file(pair[1])]).is_err());
        }
    }
}
