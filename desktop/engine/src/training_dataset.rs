//! Private native dataset validation and sealed admission foundation. No picker,
//! IPC, tokenizer, trainer launch or persistent data storage in this module.
//!
//! Only the trusted native controller may create a Selection immediately from
//! a user-confirmed native file picker result. Never accept a path from a
//! renderer payload. Selection/ReviewedDataset are deliberately not wire types.
//! The scalar manifest describes bytes read during validation, not permission
//! to train. The admitted stage is created only after explicit native consent;
//! it independently hashes the exact sealed bytes, not a renderer digest.
//! Cooperative cancel at read/record boundaries is not a guarantee that a
//! blocked kernel filesystem read can be interrupted.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    ffi::CString,
    fmt,
    fs::{File, Metadata, OpenOptions},
    io::{self, Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
        },
    },
    path::{Component, Path, PathBuf},
};
use zeroize::{Zeroize, Zeroizing};

pub const DATASET_SCHEMA: &str = "rusty-training-text-jsonl/v1";
pub const MAX_DATASET_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_RECORDS: u32 = 100_000;
/// Physical line bytes excluding LF, including CR for CRLF files.
pub const MAX_LINE_BYTES: usize = 256 * 1024;
const READ_BYTES: usize = 32 * 1024;
const MAX_PATH_BYTES: usize = 4096;
const MAX_PATH_COMPONENTS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum DatasetError {
    Canceled,
    InvalidSelection,
    Unavailable,
    UnsafeSource,
    UnsupportedFilesystem,
    Changed,
    StageUnavailable,
    TooLarge,
    EmptyDataset,
    TooManyRecords { line: u32 },
    LineTooLong { line: u32 },
    InvalidUtf8 { line: u32 },
    InvalidRecord { line: u32 },
    EmptyText { line: u32 },
    InvalidText { line: u32 },
}

impl fmt::Display for DatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Canceled => f.write_str("Dataset validation canceled."),
            Self::InvalidSelection => f.write_str("Select one local dataset file again."),
            Self::Unavailable => f.write_str("The selected dataset could not be read."),
            Self::UnsafeSource => {
                f.write_str("The selected source is not an eligible ordinary file.")
            }
            Self::UnsupportedFilesystem => f.write_str("This dataset filesystem is not qualified."),
            Self::Changed => {
                f.write_str("The selected dataset changed. Select and review it again.")
            }
            Self::StageUnavailable => {
                f.write_str("The private dataset stage could not be created or sealed.")
            }
            Self::TooLarge => f.write_str("The dataset exceeds the 64 MiB limit."),
            Self::EmptyDataset => f.write_str("The dataset contains no records."),
            Self::TooManyRecords { line } => write!(f, "Row {line} exceeds the record limit."),
            Self::LineTooLong { line } => write!(f, "Row {line} exceeds the line byte limit."),
            Self::InvalidUtf8 { line } => write!(f, "Row {line} is not valid UTF-8."),
            Self::InvalidRecord { line } => {
                write!(f, "Row {line} is not a single text JSON object.")
            }
            Self::EmptyText { line } => write!(f, "Row {line} has no non-whitespace text."),
            Self::InvalidText { line } => write!(f, "Row {line} contains a prohibited NUL."),
        }
    }
}
impl std::error::Error for DatasetError {}

/// Scalar receipt only. Never includes file name, filename/path, inode,
/// raw data, parser details or token counts (nothing tokenized here).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetManifest {
    schema: &'static str,
    bytes: u64,
    records: u32,
    longest_line_bytes: u32,
    sha256: String,
}
impl DatasetManifest {
    pub fn schema(&self) -> &'static str {
        self.schema
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn records(&self) -> u32 {
        self.records
    }
    pub fn longest_line_bytes(&self) -> u32 {
        self.longest_line_bytes
    }
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    mount: u64,
    dev: u64,
    inode: u64,
    mode: u32,
    links: u64,
    uid: u32,
    gid: u32,
    len: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

fn ordinary_local_filesystem(file: &File) -> Result<(), DatasetError> {
    // SAFETY: a live held descriptor, kernel-initialized statfs on success.
    let mut stat = std::mem::MaybeUninit::<libc::statfs>::zeroed();
    if unsafe { libc::fstatfs(file.as_raw_fd(), stat.as_mut_ptr()) } != 0 {
        return Err(DatasetError::Unavailable);
    }
    let ty = unsafe { stat.assume_init() }.f_type;
    // Deliberately narrow first native slice: no proc/sysfs, network/FUSE,
    // device filesystems or unqualified timestamp/identity semantics. These
    // are recognized filesystem types, not proof of physical disk locality.
    if matches!(
        ty,
        libc::EXT4_SUPER_MAGIC
            | libc::XFS_SUPER_MAGIC
            | libc::BTRFS_SUPER_MAGIC
            | libc::F2FS_SUPER_MAGIC
            | libc::TMPFS_MAGIC
            | libc::OVERLAYFS_SUPER_MAGIC
    ) {
        Ok(())
    } else {
        Err(DatasetError::UnsupportedFilesystem)
    }
}

fn mount_id(file: &File) -> Result<u64, DatasetError> {
    let mut out = std::mem::MaybeUninit::<libc::statx>::zeroed();
    // SAFETY: metadata query only, a live held descriptor and live buffer.
    if unsafe {
        libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH | libc::AT_SYMLINK_NOFOLLOW,
            libc::STATX_MNT_ID,
            out.as_mut_ptr(),
        )
    } != 0
    {
        return Err(DatasetError::Unavailable);
    }
    let out = unsafe { out.assume_init() };
    if out.stx_mask & libc::STATX_MNT_ID == 0 {
        return Err(DatasetError::Unavailable);
    }
    Ok(out.stx_mnt_id)
}
impl Stamp {
    fn read(file: &File) -> Result<Self, DatasetError> {
        let meta: Metadata = file.metadata().map_err(|_| DatasetError::Unavailable)?;
        if !meta.is_file() || meta.nlink() != 1 {
            return Err(DatasetError::UnsafeSource);
        }
        ordinary_local_filesystem(file)?;
        Ok(Self {
            mount: mount_id(file)?,
            dev: meta.dev(),
            inode: meta.ino(),
            mode: meta.mode(),
            links: meta.nlink(),
            uid: meta.uid(),
            gid: meta.gid(),
            len: meta.len(),
            modified: (meta.mtime(), meta.mtime_nsec()),
            changed: (meta.ctime(), meta.ctime_nsec()),
        })
    }
}

fn open_child(dir: &File, name: &std::ffi::OsStr, directory: bool) -> Result<File, DatasetError> {
    let name = CString::new(name.as_bytes()).map_err(|_| DatasetError::InvalidSelection)?;
    let flags = libc::O_PATH
        | libc::O_NOFOLLOW
        | libc::O_CLOEXEC
        | if directory { libc::O_DIRECTORY } else { 0 };
    // SAFETY: one ordinary component relative to a held directory. O_PATH
    // never opens a FIFO/device for I/O; O_NOFOLLOW rejects symlink traversal.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags) };
    if fd < 0 {
        return Err(match io::Error::last_os_error().raw_os_error() {
            Some(libc::ELOOP | libc::ENOTDIR) => DatasetError::UnsafeSource,
            _ => DatasetError::Unavailable,
        });
    }
    // SAFETY: successful openat returns a fresh owned descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn pin_path(path: &Path) -> Result<File, DatasetError> {
    let raw = path.as_os_str().as_bytes();
    // The native picker must supply an absolute, lexical ordinary path.
    // Path::components otherwise hides '.', duplicate separators and a
    // terminal slash, which could silently reinterpret a malformed choice.
    if !path.is_absolute()
        || raw.len() > MAX_PATH_BYTES
        || raw[1..]
            .split(|byte| *byte == b'/')
            .any(|part| part.is_empty() || part == b"." || part == b"..")
    {
        return Err(DatasetError::InvalidSelection);
    }
    // SAFETY: uid inspection is side-effect-free. Do not validate as root.
    if unsafe { libc::geteuid() } == 0 {
        return Err(DatasetError::InvalidSelection);
    }
    let mut components = path.components();
    if components.next() != Some(Component::RootDir) {
        return Err(DatasetError::InvalidSelection);
    }
    let names: Vec<_> = components
        .map(|component| match component {
            Component::Normal(n) => Ok(n),
            _ => Err(DatasetError::InvalidSelection),
        })
        .collect::<Result<_, _>>()?;
    if names.is_empty() || names.len() > MAX_PATH_COMPONENTS {
        return Err(DatasetError::InvalidSelection);
    }
    let mut dir = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open("/")
        .map_err(|_| DatasetError::Unavailable)?;
    for name in &names[..names.len() - 1] {
        dir = open_child(&dir, name, true)?;
    }
    // O_PATH pins the leaf before any possible I/O.
    let pin = open_child(&dir, names[names.len() - 1], false)?;
    Ok(pin)
}

fn check_cancel(canceled: &mut impl FnMut() -> bool) -> Result<(), DatasetError> {
    if canceled() {
        Err(DatasetError::Canceled)
    } else {
        Ok(())
    }
}

/// Native-only selection; no Serialize/Deserialize/Debug/Clone. Keeps the
/// actual selected inode alive. The pathname is an identity recheck, not a
/// new authority to read other bytes if it changes.
pub struct Selection {
    path: PathBuf,
    pin: File,
    stamp: Stamp,
}
impl Selection {
    /// Call only from the trusted native controller following a confirmed
    /// native file picker result. This records metadata, not corpus content.
    pub fn from_native_selection(path: &Path) -> Result<Self, DatasetError> {
        let pin = pin_path(path)?;
        let stamp = Stamp::read(&pin)?;
        if stamp.len > MAX_DATASET_BYTES {
            return Err(DatasetError::TooLarge);
        }
        if stamp.len == 0 {
            return Err(DatasetError::EmptyDataset);
        }
        let selection = Self {
            path: path.to_owned(),
            pin,
            stamp,
        };
        selection.check_current()?;
        Ok(selection)
    }

    fn check_file(&self, file: &File) -> Result<(), DatasetError> {
        if Stamp::read(file).is_ok_and(|current| current == self.stamp) {
            Ok(())
        } else {
            Err(DatasetError::Changed)
        }
    }

    fn check_current(&self) -> Result<(), DatasetError> {
        self.check_file(&self.pin)?;
        let named = pin_path(&self.path).map_err(|_| DatasetError::Changed)?;
        self.check_file(&named)
    }

    // Reopen only the held, metadata-qualified descriptor. A swapped name
    // cannot cause I/O on a symlink/device or read replacement content.
    fn reader(&self) -> Result<File, DatasetError> {
        self.check_current()?;
        let held = PathBuf::from(format!("/proc/self/fd/{}", self.pin.as_raw_fd()));
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(held)
            .map_err(|_| DatasetError::Unavailable)?;
        self.check_file(&file)?;
        self.check_current()?;
        Ok(file)
    }

    /// Read-only validation of selected bytes. Checks every physical line,
    /// returns only scalar facts. No copy, training, tokenizer or model work.
    pub fn validate(
        self,
        mut canceled: impl FnMut() -> bool,
    ) -> Result<ReviewedDataset, DatasetError> {
        let manifest = self.scan(&mut canceled, None)?;
        Ok(ReviewedDataset {
            selection: self,
            manifest,
        })
    }

    fn scan(
        &self,
        canceled: &mut impl FnMut() -> bool,
        mut stage: Option<&mut File>,
    ) -> Result<DatasetManifest, DatasetError> {
        check_cancel(canceled)?;
        let mut file = self.reader()?;
        check_cancel(canceled)?;
        let mut parser = Parser::new();
        let mut hash = Sha256::new();
        let mut bytes = 0u64;
        let mut buffer = Zeroizing::new([0u8; READ_BYTES]);
        loop {
            check_cancel(canceled)?;
            // Read at most one byte beyond the originally reviewed length
            // to detect growth, rather than consume a whole new chunk.
            let wanted = ((self.stamp.len - bytes).min((READ_BYTES - 1) as u64) + 1) as usize;
            let n = match file.read(&mut buffer[..wanted]) {
                Ok(n) => n,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(DatasetError::Unavailable),
            };
            check_cancel(canceled)?;
            if n == 0 {
                break;
            }
            bytes += n as u64;
            // Never accept a stream bigger than the originally held file,
            // even if growth occurs during validation.
            if bytes > self.stamp.len || bytes > MAX_DATASET_BYTES {
                return Err(DatasetError::Changed);
            }
            hash.update(&buffer[..n]);
            parser.push(&buffer[..n], canceled)?;
            if let Some(stage) = stage.as_deref_mut() {
                stage
                    .write_all(&buffer[..n])
                    .map_err(|_| DatasetError::StageUnavailable)?;
            }
        }
        if bytes != self.stamp.len {
            return Err(DatasetError::Changed);
        }
        parser.finish(canceled)?;
        check_cancel(canceled)?;
        self.check_file(&file)?;
        self.check_current()?;
        check_cancel(canceled)?;
        Ok(DatasetManifest {
            schema: DATASET_SCHEMA,
            bytes,
            records: parser.records,
            longest_line_bytes: parser.longest as u32,
            sha256: hash
                .finalize()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect(),
        })
    }
}

/// Reviewed but not a training grant. Only contains native selection and its
/// scalar manifest. The future trainer must consume a freshly sealed owned
/// stage rather than rely on this historical receipt or a renderer digest.
pub struct ReviewedDataset {
    selection: Selection,
    manifest: DatasetManifest,
}
impl ReviewedDataset {
    pub fn manifest(&self) -> &DatasetManifest {
        &self.manifest
    }

    /// Re-read held exact source and require the same receipt. Does not copy
    /// or expose raw bytes. A changed pathname/source requires new selection.
    pub fn revalidate(&self, mut canceled: impl FnMut() -> bool) -> Result<(), DatasetError> {
        if self.selection.scan(&mut canceled, None)? == self.manifest {
            Ok(())
        } else {
            Err(DatasetError::Changed)
        }
    }
}

/// Private owned corpus bytes for one admitted native job. The original
/// selected pathname is no longer needed. Both the data and its receipt
/// are immutable after sealing. This deliberately is not a persistent
/// checkpoint or permission to launch a trainer, nor a wire type.
pub struct StagedDataset {
    file: File,
    manifest: DatasetManifest,
}

const DATA_SEALS: libc::c_int =
    libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;

impl ReviewedDataset {
    /// Call only after deliberate data-retention consent and an owned work
    /// lease, reserving the aggregate bounded dataset/output budget before
    /// allocating this memfd. This is not a secure-erasure or no-swap promise.
    /// Consume the native review, copy exact bytes and independently
    /// re-hash the sealed stage; never follow a new source pathname.
    pub fn stage_for_training(
        self,
        mut canceled: impl FnMut() -> bool,
    ) -> Result<StagedDataset, DatasetError> {
        check_cancel(&mut canceled)?;
        let label = c"rusty-training-dataset";
        // SAFETY: static C string and supported Linux memfd flags.
        let fd = unsafe {
            libc::memfd_create(label.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        if fd < 0 {
            return Err(DatasetError::StageUnavailable);
        }
        // SAFETY: the newly returned descriptor is uniquely owned.
        let mut stage = unsafe { File::from_raw_fd(fd) };
        // No disk namespace or persistent path, owner-only permission.
        // SAFETY: the owned descriptor is alive and mode is a plain scalar.
        if unsafe { libc::fchmod(stage.as_raw_fd(), 0o600) } != 0 {
            return Err(DatasetError::StageUnavailable);
        }
        let actual = self.selection.scan(&mut canceled, Some(&mut stage))?;
        if actual != self.manifest {
            return Err(DatasetError::Changed);
        }
        check_cancel(&mut canceled)?;
        // SAFETY: the memfd is alive, created with sealing enabled; no
        // writable mappings exist. Seal even future writes through duplicates.
        if unsafe { libc::fcntl(stage.as_raw_fd(), libc::F_ADD_SEALS, DATA_SEALS) } != 0 {
            return Err(DatasetError::StageUnavailable);
        }
        let staged = StagedDataset {
            file: stage,
            manifest: actual,
        };
        let mut reader = staged.open_reader()?;
        let mut hash = Sha256::new();
        let mut bytes = 0u64;
        let mut buffer = Zeroizing::new([0u8; READ_BYTES]);
        loop {
            check_cancel(&mut canceled)?;
            let n = match reader.read(&mut buffer[..]) {
                Ok(n) => n,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(DatasetError::StageUnavailable),
            };
            if n == 0 {
                break;
            }
            bytes += n as u64;
            if bytes > staged.manifest.bytes() {
                return Err(DatasetError::Changed);
            }
            hash.update(&buffer[..n]);
        }
        let digest: String = hash
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        check_cancel(&mut canceled)?;
        if bytes != staged.manifest.bytes() || digest != staged.manifest.sha256() {
            return Err(DatasetError::Changed);
        }
        Ok(staged)
    }
}

impl StagedDataset {
    pub fn manifest(&self) -> &DatasetManifest {
        &self.manifest
    }

    /// Native-only fresh read descriptor, starting at offset zero. Use
    /// as the stdin of the exact qualified trainer, never pass a source
    /// path to a renderer/service. The held original remains CLOEXEC.
    pub fn open_reader(&self) -> Result<File, DatasetError> {
        // SAFETY: read-only fcntl of the held descriptor.
        let seals = unsafe { libc::fcntl(self.file.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 || seals & DATA_SEALS != DATA_SEALS {
            return Err(DatasetError::StageUnavailable);
        }
        let name = PathBuf::from(format!("/proc/self/fd/{}", self.file.as_raw_fd()));
        let reader = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_CLOEXEC)
            .open(name)
            .map_err(|_| DatasetError::StageUnavailable)?;
        let original = self
            .file
            .metadata()
            .map_err(|_| DatasetError::StageUnavailable)?;
        let read = reader
            .metadata()
            .map_err(|_| DatasetError::StageUnavailable)?;
        if read.dev() != original.dev()
            || read.ino() != original.ino()
            || read.len() != self.manifest.bytes()
        {
            return Err(DatasetError::StageUnavailable);
        }
        Ok(reader)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TextRecord {
    text: String,
}

struct Parser {
    line: Zeroizing<Vec<u8>>,
    records: u32,
    longest: usize,
}
impl Parser {
    fn new() -> Self {
        Self {
            line: Zeroizing::new(Vec::with_capacity(MAX_LINE_BYTES)),
            records: 0,
            longest: 0,
        }
    }
    fn append(&mut self, part: &[u8]) -> Result<(), DatasetError> {
        if part.len() > MAX_LINE_BYTES - self.line.len() {
            return Err(DatasetError::LineTooLong {
                line: self.records + 1,
            });
        }
        self.line.extend_from_slice(part);
        Ok(())
    }
    fn record(&mut self, canceled: &mut impl FnMut() -> bool) -> Result<(), DatasetError> {
        check_cancel(canceled)?;
        let line = self.records + 1;
        if line > MAX_RECORDS {
            return Err(DatasetError::TooManyRecords { line });
        }
        let raw =
            std::str::from_utf8(&self.line).map_err(|_| DatasetError::InvalidUtf8 { line })?;
        // serde struct types can also deserialize positional arrays. Require
        // an actual JSON object before deserializing the exact one-field schema.
        if !raw.trim_start_matches([' ', '\t', '\r']).starts_with('{') {
            return Err(DatasetError::InvalidRecord { line });
        }
        let record: TextRecord =
            serde_json::from_str(raw).map_err(|_| DatasetError::InvalidRecord { line })?;
        let text = Zeroizing::new(record.text);
        if text.contains('\0') {
            return Err(DatasetError::InvalidText { line });
        }
        if text.trim().is_empty() {
            return Err(DatasetError::EmptyText { line });
        }
        self.longest = self.longest.max(self.line.len());
        self.records = line;
        self.line.as_mut_slice().zeroize();
        self.line.clear();
        check_cancel(canceled)
    }
    fn push(
        &mut self,
        bytes: &[u8],
        canceled: &mut impl FnMut() -> bool,
    ) -> Result<(), DatasetError> {
        for part in bytes.split_inclusive(|byte| *byte == b'\n') {
            let complete = part.last() == Some(&b'\n');
            let part = if complete {
                &part[..part.len() - 1]
            } else {
                part
            };
            self.append(part)?;
            if complete {
                self.record(canceled)?;
            }
        }
        Ok(())
    }
    fn finish(&mut self, canceled: &mut impl FnMut() -> bool) -> Result<(), DatasetError> {
        if !self.line.is_empty() {
            self.record(canceled)?;
        }
        if self.records == 0 {
            Err(DatasetError::EmptyDataset)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
