//! Same-volume private staging and handle-bound publication for one chosen leaf.
mod owner_acl;

use super::{local_disk, wide};
use crate::windows_acl::{CurrentUser, DescriptorBuffer};
use std::{
    ffi::{c_void, OsStr, OsString},
    fmt::Write,
    fs::{self, File, OpenOptions},
    io,
    mem::{offset_of, size_of, size_of_val},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    path::{Path, PathBuf},
    ptr::{self, null_mut},
};
use windows_sys::Wdk::Storage::FileSystem::{
    FileRenameInformation, NtSetInformationFile, FILE_RENAME_INFORMATION,
};
use windows_sys::Win32::{
    Foundation::{
        ERROR_ALREADY_EXISTS, ERROR_FILE_EXISTS, GENERIC_READ, NTSTATUS,
        STATUS_OBJECT_NAME_COLLISION, STATUS_SUCCESS,
    },
    Security::{
        AddAccessAllowedAceEx,
        Cryptography::{BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG},
        InitializeAcl, InitializeSecurityDescriptor, SetSecurityDescriptorControl,
        SetSecurityDescriptorDacl, SetSecurityDescriptorOwner, ACL, ACL_REVISION,
        CONTAINER_INHERIT_ACE, OBJECT_INHERIT_ACE, SECURITY_ATTRIBUTES, SECURITY_DESCRIPTOR,
        SE_DACL_PROTECTED,
    },
    Storage::FileSystem::{
        CreateDirectoryW, FileDispositionInfo, GetFinalPathNameByHandleW,
        GetVolumeInformationByHandleW, SetFileInformationByHandle, DELETE, FILE_ALL_ACCESS,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_DISPOSITION_INFO, FILE_FLAG_BACKUP_SEMANTICS,
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES, FILE_SHARE_READ,
        FILE_SHARE_WRITE, FILE_TRAVERSE, READ_CONTROL,
    },
    System::IO::IO_STATUS_BLOCK,
};

// Windows SDK: fileapi.h/winnt.h. Kept here to avoid pulling all SystemServices.
const FILE_PERSISTENT_ACLS: u32 = 0x0000_0008;
const SECURITY_DESCRIPTOR_REVISION: u32 = 1;
const INHERIT_CHILDREN: u32 = OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE;
const ALTERNATIVE: &str = r"Choose a folder on an NTFS drive, such as Rusty Stack under your Local AppData folder (%LOCALAPPDATA%\Rusty Stack).";
const NO_ACL: &str = "This output drive does not support persistent Windows file permissions.";

fn cannot_stage(reason: &str) -> String {
    format!("{reason} {ALTERNATIVE} The selected path was not changed.")
}

fn checked_open(path: &Path, directory: bool, access: u32, sharing: u32) -> io::Result<File> {
    let mut options = OpenOptions::new();
    let flags = FILE_FLAG_OPEN_REPARSE_POINT
        | if directory {
            FILE_FLAG_BACKUP_SEMANTICS
        } else {
            0
        };
    let file = options
        .access_mode(access)
        .share_mode(sharing)
        .custom_flags(flags)
        .open(path)?;
    let meta = file.metadata()?;
    if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
        || !(if directory {
            meta.is_dir()
        } else {
            meta.is_file()
        })
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "redirected or wrong type",
        ));
    }
    Ok(file)
}

fn open_plain_directory(path: &Path, access: u32) -> io::Result<File> {
    // No FILE_SHARE_DELETE: the selected parent and every opened ancestor
    // retain their actual names until all I/O has completed.
    checked_open(path, true, access, FILE_SHARE_READ | FILE_SHARE_WRITE)
}

pub(in crate::windows_native::graphics) fn staged_file(path: &Path) -> Result<File, String> {
    checked_open(path, false, GENERIC_READ | DELETE, FILE_SHARE_READ)
        .map_err(|_| "Could not pin a plain staged PFM before saving.".into())
}

pub(in crate::windows_native::graphics) fn staged_directory(path: &Path) -> Result<File, String> {
    open_plain_directory(path, FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | DELETE)
        .map_err(|_| "Could not pin the completed temporal folder before saving.".into())
}

struct Parent {
    selected: PathBuf,
    directory: File,
    _ancestors: Vec<File>,
}

impl Parent {
    fn pin(path: &Path) -> Result<Self, String> {
        local_disk(path)?;
        let mut chain: Vec<_> = path
            .ancestors()
            .filter(|piece| piece.is_absolute())
            .collect();
        chain.reverse();
        let mut pinned = Vec::with_capacity(chain.len());
        for piece in chain {
            let mut access = FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES;
            if piece == path {
                access |= FILE_TRAVERSE;
            }
            pinned.push(open_plain_directory(piece, access).map_err(|_| {
                cannot_stage("Windows could not safely hold the selected output folder open.")
            })?);
        }
        let directory = pinned
            .pop()
            .ok_or("An existing output folder is required.")?;
        let mut flags = 0;
        // SAFETY: the pinned directory is live and only the flags output is requested.
        let queried = unsafe {
            GetVolumeInformationByHandleW(
                directory.as_raw_handle(),
                null_mut(),
                0,
                null_mut(),
                null_mut(),
                &mut flags,
                null_mut(),
                0,
            )
        };
        check_volume(queried != 0, flags)?;
        Ok(Self {
            selected: path.to_owned(),
            directory,
            _ancestors: pinned,
        })
    }
}

fn check_volume(observed: bool, flags: u32) -> Result<(), String> {
    if !observed {
        return Err(cannot_stage(
            "Windows could not prove the selected drive's file permissions.",
        ));
    }
    if flags & FILE_PERSISTENT_ACLS == 0 {
        return Err(cannot_stage(NO_ACL));
    }
    Ok(())
}

fn secure_create(path: &Path, user: &CurrentUser) -> io::Result<()> {
    let name = wide(path);
    let sid = user.sid();
    let mut entries = [0usize; 16];
    let acl = entries.as_mut_ptr().cast::<ACL>();
    let mut descriptor = SECURITY_DESCRIPTOR::default();
    let desc: *mut c_void = ptr::addr_of_mut!(descriptor).cast();
    // SAFETY: a known TOKEN_USER SID, an aligned writable ACL with room for
    // one maximal SID, and an aligned writable absolute descriptor all
    // stay live through the synchronous creation call.
    unsafe {
        if InitializeAcl(acl, size_of_val(&entries) as u32, ACL_REVISION) == 0
            || AddAccessAllowedAceEx(acl, ACL_REVISION, INHERIT_CHILDREN, FILE_ALL_ACCESS, sid) == 0
            || InitializeSecurityDescriptor(desc, SECURITY_DESCRIPTOR_REVISION) == 0
            || SetSecurityDescriptorOwner(desc, sid, 0) == 0
            || SetSecurityDescriptorDacl(desc, 1, acl, 0) == 0
            || SetSecurityDescriptorControl(desc, SE_DACL_PROTECTED, SE_DACL_PROTECTED) == 0
        {
            return Err(io::Error::last_os_error());
        }
        let attrs = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: desc,
            bInheritHandle: 0,
        };
        if CreateDirectoryW(name.as_ptr(), &attrs) == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

fn is_owner_only(directory: &File, user: &CurrentUser) -> bool {
    DescriptorBuffer::<512>::new()
        .read(directory)
        .is_ok_and(|bytes| {
            owner_acl::matches(
                bytes,
                user.sid_bytes(),
                INHERIT_CHILDREN as u8,
                FILE_ALL_ACCESS,
            )
        })
}

fn random_name() -> Result<String, String> {
    let mut nonce = [0u8; 16];
    // SAFETY: system RNG, correctly sized and writable buffer.
    if unsafe {
        BCryptGenRandom(
            null_mut(),
            nonce.as_mut_ptr(),
            nonce.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    } != 0
    {
        return Err(cannot_stage(
            "Windows could not name a private scratch folder.",
        ));
    }
    let mut name = String::from(".rusty-amdnr-");
    for byte in nonce {
        write!(name, "{byte:02x}").expect("writing to a String");
    }
    Ok(name)
}

fn final_local_directory(file: &File) -> Result<PathBuf, String> {
    let refused = || cannot_stage("Windows could not resolve the pinned local output folder.");
    // Flags 0 request the normalized path with an ordinary Windows drive.
    // SAFETY: a live directory handle. A zero-length call queries capacity,
    // including its terminator; the second call receives that writable buffer.
    let capacity = unsafe { GetFinalPathNameByHandleW(file.as_raw_handle(), null_mut(), 0, 0) };
    if !(1..=32_768).contains(&capacity) {
        return Err(refused());
    }
    let mut name = vec![0u16; capacity as usize];
    let count =
        unsafe { GetFinalPathNameByHandleW(file.as_raw_handle(), name.as_mut_ptr(), capacity, 0) };
    if count == 0 || count >= capacity {
        return Err(refused());
    }
    let path = PathBuf::from(OsString::from_wide(&name[..count as usize]));
    local_disk(&path)?;
    Ok(path)
}

pub(in crate::windows_native::graphics) struct OutputStage {
    path: PathBuf,
    directory: Option<File>,
    parent: Parent,
}

impl OutputStage {
    pub(in crate::windows_native::graphics) fn new(parent_path: &Path) -> Result<Self, String> {
        let parent = Parent::pin(parent_path)?;
        let absolute = final_local_directory(&parent.directory)?;
        let user = CurrentUser::query().map_err(|_| {
            cannot_stage("Windows did not identify this user's private staging permissions.")
        })?;
        for _ in 0..8 {
            let path = absolute.join(random_name()?);
            match secure_create(&path, &user) {
                Ok(()) => {
                    let directory = open_plain_directory(
                        &path,
                        FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | READ_CONTROL | DELETE,
                    )
                    .map_err(|_| {
                        cannot_stage("Windows could not hold the private staging folder open.")
                    })?;
                    // Verify what was opened, not what was passed to CreateDirectoryW.
                    // On verification failure never clean up an unproven pathname.
                    if final_local_directory(&directory)? != path
                        || !is_owner_only(&directory, &user)
                    {
                        return Err(cannot_stage(
                            "Windows could not verify a current-user-only staging folder.",
                        ));
                    }
                    return Ok(Self {
                        path,
                        directory: Some(directory),
                        parent,
                    });
                }
                Err(error)
                    if [ERROR_ALREADY_EXISTS, ERROR_FILE_EXISTS]
                        .iter()
                        .any(|&c| error.raw_os_error() == Some(c as i32)) =>
                {
                    continue
                }
                Err(_) => return Err(cannot_stage(
                    "Windows could not create a private staging folder beside the selected output.",
                )),
            }
        }
        Err(cannot_stage(
            "Windows could not reserve a new private staging folder.",
        ))
    }

    pub(in crate::windows_native::graphics) fn path(&self) -> &Path {
        &self.path
    }

    /// Confirm that an unpublished same-volume stage was removed, while
    /// keeping the destination parent and all its ancestors pinned.
    pub(in crate::windows_native::graphics) fn discard(mut self) -> Result<(), String> {
        let uncertain = || {
            "Could not confirm removal of the private temporary image files. The selected output was not changed.".to_owned()
        };
        let directory = self.directory.as_ref().ok_or_else(uncertain)?;
        for child in fs::read_dir(&self.path).map_err(|_| uncertain())? {
            remove_stage_child(child.map_err(|_| uncertain())?).map_err(|_| uncertain())?;
        }
        mark_stage_for_deletion(directory).map_err(|_| uncertain())?;
        drop(self.directory.take());
        match self.path.symlink_metadata() {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            _ => Err(uncertain()),
        }
    }

    pub(in crate::windows_native::graphics) fn rename(
        &self,
        source: &File,
        destination: &Path,
    ) -> Result<(), PublishError> {
        // The leaf is the only user-controlled value in the rename request.
        // The receiving directory is the same pinned handle used for staging.
        let name = destination
            .file_name()
            .filter(|_| destination.parent() == Some(&self.parent.selected))
            .ok_or(PublishError::InvalidDestination)?;
        rename_without_replacement(source, &self.parent.directory, name)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::windows_native::graphics) enum PublishError {
    InvalidDestination,
    Occupied,
    Windows(NTSTATUS),
}

impl PublishError {
    pub(in crate::windows_native::graphics) fn message(&self, refusal: &str) -> String {
        match self {
            Self::Occupied => refusal.into(),
            Self::InvalidDestination => {
                format!("{refusal} The requested name did not match the pinned output folder.")
            }
            Self::Windows(status) => {
                format!("{refusal} Windows rename status: 0x{:08X}.", *status as u32)
            }
        }
    }
}

fn rename_without_replacement(
    source: &File,
    parent: &File,
    name: &OsStr,
) -> Result<(), PublishError> {
    let filename: Vec<u16> = name.encode_wide().collect();
    if filename.is_empty()
        || filename
            .iter()
            .any(|c| matches!(*c, 0 | 0x2F | 0x3A | 0x5C))
        || name == "."
        || name == ".."
    {
        return Err(PublishError::InvalidDestination);
    }
    let filename_bytes = size_of_val(filename.as_slice());
    let total = (offset_of!(FILE_RENAME_INFORMATION, FileName) + filename_bytes + size_of::<u16>())
        .max(size_of::<FILE_RENAME_INFORMATION>());
    let length = u32::try_from(total).map_err(|_| PublishError::InvalidDestination)?;
    let mut storage = vec![0usize; total.div_ceil(size_of::<usize>())];
    let info = storage.as_mut_ptr().cast::<FILE_RENAME_INFORMATION>();
    let mut completion = IO_STATUS_BLOCK::default();
    // Use the documented user-mode Nt entry point for FILE_RENAME_INFORMATION.
    // It explicitly supports a single leaf relative to an open target directory.
    // Never substitute an absolute path if the filesystem refuses the rename.
    // SAFETY: aligned zeroed storage contains the whole flexible tail, with
    // ReplaceIfExists=false. Production source handles are opened synchronously
    // by staged_file/staged_directory (no FILE_FLAG_OVERLAPPED), so no pending
    // I/O outlives the storage; both checked handles stay live through the call.
    let status = unsafe {
        ptr::addr_of_mut!((*info).RootDirectory).write(parent.as_raw_handle());
        ptr::addr_of_mut!((*info).FileNameLength).write(filename_bytes as u32);
        ptr::copy_nonoverlapping(
            filename.as_ptr(),
            ptr::addr_of_mut!((*info).FileName).cast(),
            filename.len(),
        );
        NtSetInformationFile(
            source.as_raw_handle(),
            &mut completion,
            info.cast(),
            length,
            FileRenameInformation,
        )
    };
    match status {
        STATUS_SUCCESS => Ok(()),
        STATUS_OBJECT_NAME_COLLISION => Err(PublishError::Occupied),
        status => Err(PublishError::Windows(status)),
    }
}

fn remove_stage_child(child: fs::DirEntry) -> io::Result<()> {
    // Standard removal does not recurse through directory symlinks.
    if child.file_type()?.is_dir() {
        fs::remove_dir_all(child.path())
    } else {
        fs::remove_file(child.path())
    }
}

fn mark_stage_for_deletion(directory: &File) -> io::Result<()> {
    let info = FILE_DISPOSITION_INFO { DeleteFile: true };
    // SAFETY: a live DELETE-capable handle, exact fixed struct. Mark this
    // opened object, not whichever pathname could exist after it is released.
    if unsafe {
        SetFileInformationByHandle(
            directory.as_raw_handle(),
            FileDispositionInfo,
            ptr::addr_of!(info).cast(),
            size_of::<FILE_DISPOSITION_INFO>() as u32,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

impl Drop for OutputStage {
    fn drop(&mut self) {
        let Some(directory) = self.directory.as_ref() else {
            return;
        };
        // A failure or unwind still gets best-effort cleanup. Unlike discard,
        // this does not warrant a claim that the private files are gone.
        if let Ok(children) = fs::read_dir(&self.path) {
            for child in children.flatten() {
                let _ = remove_stage_child(child);
            }
        }
        let _ = mark_stage_for_deletion(directory);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Storage::FileSystem::{
        FileIdInfo, GetFileInformationByHandleEx, FILE_ID_INFO,
    };

    fn file_id(file: &File) -> (u64, [u8; 16]) {
        let mut id = FILE_ID_INFO::default();
        // SAFETY: an open ordinary file handle and a correctly sized SDK buffer.
        assert_ne!(
            unsafe {
                GetFileInformationByHandleEx(
                    file.as_raw_handle(),
                    FileIdInfo,
                    ptr::addr_of_mut!(id).cast(),
                    size_of::<FILE_ID_INFO>() as u32,
                )
            },
            0
        );
        (id.VolumeSerialNumber, id.FileId.Identifier)
    }

    #[test]
    fn volume_capability_proves_acl_not_a_disk_label() {
        let denied = check_volume(true, 0).unwrap_err();
        assert!(denied.contains(NO_ACL) && denied.contains("Local AppData"));
        assert!(check_volume(false, FILE_PERSISTENT_ACLS).is_err());
        assert!(check_volume(true, FILE_PERSISTENT_ACLS).is_ok());
    }

    #[test]
    fn owner_only_stage_keeps_name_until_cleanup_and_publishes_same_open_file() {
        let home = tempfile::tempdir().unwrap();
        let stage = OutputStage::new(home.path()).unwrap();
        assert!(is_owner_only(
            stage.directory.as_ref().unwrap(),
            &CurrentUser::query().unwrap()
        ));
        let scratch = stage.path().to_owned();
        let staged = scratch.join("fixture.pfm");
        fs::write(&staged, b"known private bytes").unwrap();
        let file = staged_file(&staged).unwrap();
        let checked_id = file_id(&file);
        let selected = home.path().join("fresh café.pfm");
        fs::write(&selected, b"keep existing").unwrap();
        assert_eq!(
            stage.rename(&file, &selected),
            Err(PublishError::Occupied),
            "pinned single-file collision (native status on unexpected failure)"
        );
        assert_eq!(fs::read(&selected).unwrap(), b"keep existing");
        assert_eq!(
            stage.rename(&file, &scratch.join("not-selected.pfm")),
            Err(PublishError::InvalidDestination)
        );
        fs::remove_file(&selected).unwrap();
        stage.rename(&file, &selected).expect("publish pinned file");
        assert_eq!(file_id(&File::open(&selected).unwrap()), checked_id);
        drop(file);
        drop(stage);
        assert!(!scratch.exists());
        assert_eq!(fs::read(&selected).unwrap(), b"known private bytes");
    }

    #[test]
    fn discard_confirms_removal_and_preserves_the_selected_output_sibling() {
        let home = tempfile::tempdir().unwrap();
        let selected = home.path().join("keep.pfm");
        fs::write(&selected, b"untouched output sibling").unwrap();
        let stage = OutputStage::new(home.path()).unwrap();
        let scratch = stage.path().to_owned();
        let subfolder = scratch.join("result");
        fs::create_dir(&subfolder).unwrap();
        fs::write(subfolder.join("history.pfm"), b"temporary image").unwrap();
        stage.discard().unwrap();
        assert_eq!(
            scratch.symlink_metadata().unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        assert_eq!(fs::read(selected).unwrap(), b"untouched output sibling");
    }

    #[test]
    fn discard_does_not_confirm_removal_when_its_inert_file_is_held_without_delete_sharing() {
        let home = tempfile::tempdir().unwrap();
        let stage = OutputStage::new(home.path()).unwrap();
        let scratch = stage.path().to_owned();
        let path = scratch.join("result.pfm");
        fs::write(&path, b"temporary image").unwrap();
        let locked = staged_file(&path).unwrap();
        assert!(stage
            .discard()
            .unwrap_err()
            .contains("Could not confirm removal"));
        assert_eq!(fs::read(&path).unwrap(), b"temporary image");
        drop(locked);
        fs::remove_dir_all(scratch).unwrap();
    }

    #[test]
    fn publishes_same_open_folder_never_replacing_an_occupied_folder() {
        let home = tempfile::tempdir().unwrap();
        let stage = OutputStage::new(home.path()).unwrap();
        let scratch = stage.path().to_owned();
        let source = scratch.join("staged");
        let destination = home.path().join("results");
        fs::create_dir(&source).unwrap();
        fs::write(source.join("child.pfm"), b"new child").unwrap();
        fs::create_dir(&destination).unwrap();

        let directory = staged_directory(&source).unwrap();
        let checked_id = file_id(&directory);
        assert_eq!(
            stage.rename(&directory, &destination),
            Err(PublishError::Occupied),
            "pinned folder collision (native status on unexpected failure)"
        );
        assert!(fs::read_dir(&destination).unwrap().next().is_none());
        fs::remove_dir(&destination).unwrap();
        stage
            .rename(&directory, &destination)
            .expect("publish pinned folder");
        drop(directory);

        let opened = open_plain_directory(&destination, FILE_READ_ATTRIBUTES).unwrap();
        assert_eq!(file_id(&opened), checked_id);
        assert_eq!(
            fs::read(destination.join("child.pfm")).unwrap(),
            b"new child"
        );
        drop(stage);
        assert!(!scratch.exists());
    }

    #[test]
    fn diagnostics_expose_only_the_native_code() {
        let refused = PublishError::Windows(0xC000000D_u32 as i32).message("Not saved.");
        assert_eq!(refused, "Not saved. Windows rename status: 0xC000000D.");
        assert_eq!(PublishError::Occupied.message("Not saved."), "Not saved.");
    }
}
