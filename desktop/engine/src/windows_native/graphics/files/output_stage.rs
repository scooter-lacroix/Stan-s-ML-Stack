//! Same-volume private staging and handle-bound publication for one chosen leaf.
use super::{local_disk, wide};
use std::{
    ffi::{c_void, OsStr, OsString},
    fmt::Write,
    fs::{self, File, OpenOptions},
    io,
    mem::{offset_of, size_of, size_of_val},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::{MetadataExt, OpenOptionsExt},
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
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
        EqualSid, GetAce, GetKernelObjectSecurity, GetLengthSid, GetSecurityDescriptorControl,
        GetSecurityDescriptorDacl, GetSecurityDescriptorOwner, GetTokenInformation, InitializeAcl,
        InitializeSecurityDescriptor, SetSecurityDescriptorControl, SetSecurityDescriptorDacl,
        SetSecurityDescriptorOwner, TokenUser, ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, ACL_REVISION,
        CONTAINER_INHERIT_ACE, DACL_SECURITY_INFORMATION, OBJECT_INHERIT_ACE,
        OWNER_SECURITY_INFORMATION, PSID, SECURITY_ATTRIBUTES, SECURITY_DESCRIPTOR,
        SE_DACL_PROTECTED, TOKEN_QUERY, TOKEN_USER,
    },
    Storage::FileSystem::{
        CreateDirectoryW, FileDispositionInfo, GetFinalPathNameByHandleW,
        GetVolumeInformationByHandleW, SetFileInformationByHandle, DELETE, FILE_ALL_ACCESS,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_DISPOSITION_INFO, FILE_FLAG_BACKUP_SEMANTICS,
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES, FILE_SHARE_READ,
        FILE_SHARE_WRITE, FILE_TRAVERSE, READ_CONTROL,
    },
    System::{
        Threading::{GetCurrentProcess, OpenProcessToken},
        IO::IO_STATUS_BLOCK,
    },
};

// Windows SDK: fileapi.h/winnt.h. Kept here to avoid pulling all SystemServices.
const FILE_PERSISTENT_ACLS: u32 = 0x0000_0008;
const SECURITY_DESCRIPTOR_REVISION: u32 = 1;
const ALLOW_ACE_TYPE: u8 = 0;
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

struct CurrentUser(Box<[usize; 16]>);

impl CurrentUser {
    fn query() -> Result<Self, String> {
        let mut token = null_mut();
        // SAFETY: current process pseudohandle; output slot and resulting
        // TOKEN_QUERY handle are owned here. No elevation or impersonation.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
            return Err(cannot_stage(
                "Windows did not identify this user's private staging permissions.",
            ));
        }
        // SAFETY: OpenProcessToken succeeded and transfers ownership.
        let token = unsafe { OwnedHandle::from_raw_handle(token) };
        let mut result = Self(Box::new([0; 16]));
        let mut needed = 0;
        // TOKEN_USER plus the maximum 68-byte SID fits this aligned buffer.
        // SAFETY: real token and writable aligned buffer of the supplied size.
        let read = unsafe {
            GetTokenInformation(
                token.as_raw_handle(),
                TokenUser,
                result.0.as_mut_ptr().cast(),
                size_of_val(result.0.as_ref()) as u32,
                &mut needed,
            )
        };
        if read == 0 || result.sid().is_null() {
            return Err(cannot_stage(
                "Windows did not identify this user's private staging permissions.",
            ));
        }
        Ok(result)
    }

    fn sid(&self) -> PSID {
        // SAFETY: the aligned heap allocation stays in place from the
        // successful TOKEN_USER query through its use; the SID lives in it.
        unsafe { (*self.0.as_ptr().cast::<TOKEN_USER>()).User.Sid }
    }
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
    let mut bytes = [0usize; 64];
    let desc = bytes.as_mut_ptr().cast();
    let mut needed = 0;
    let mut owner = null_mut();
    let mut defaulted = 0;
    let mut control = 0;
    let mut revision = 0;
    let mut present = 0;
    let mut acl = null_mut();
    let mut ace = null_mut();
    // SAFETY: valid handles, aligned descriptor buffer and writable output
    // slots. The Win32 getters supply its SID/ACL/ACE pointers only on success.
    unsafe {
        if GetKernelObjectSecurity(
            directory.as_raw_handle(),
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            desc,
            size_of_val(&bytes) as u32,
            &mut needed,
        ) == 0
            || GetSecurityDescriptorOwner(desc, &mut owner, &mut defaulted) == 0
            || owner.is_null()
            || EqualSid(owner, user.sid()) == 0
            || GetSecurityDescriptorControl(desc, &mut control, &mut revision) == 0
            || control & SE_DACL_PROTECTED == 0
            || GetSecurityDescriptorDacl(desc, &mut present, &mut acl, &mut defaulted) == 0
            || present == 0
            || acl.is_null()
            || (*acl).AceCount != 1
            || GetAce(acl, 0, &mut ace) == 0
            || ace.is_null()
        {
            return false;
        }
        let header = &*ace.cast::<ACE_HEADER>();
        if header.AceType != ALLOW_ACE_TYPE
            || u32::from(header.AceFlags) != INHERIT_CHILDREN
            || usize::from(header.AceSize)
                != offset_of!(ACCESS_ALLOWED_ACE, SidStart) + GetLengthSid(user.sid()) as usize
        {
            return false;
        }
        let entry = &*ace.cast::<ACCESS_ALLOWED_ACE>();
        entry.Mask == FILE_ALL_ACCESS
            && EqualSid(ptr::addr_of!(entry.SidStart).cast_mut().cast(), user.sid()) != 0
    }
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
    directory: File,
    parent: Parent,
}

impl OutputStage {
    pub(in crate::windows_native::graphics) fn new(parent_path: &Path) -> Result<Self, String> {
        let parent = Parent::pin(parent_path)?;
        let absolute = final_local_directory(&parent.directory)?;
        let user = CurrentUser::query()?;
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
                        directory,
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

impl Drop for OutputStage {
    fn drop(&mut self) {
        // Leave the staging root pinned while removing its private contents.
        // Standard removal does not recurse through directory symlinks.
        if let Ok(children) = fs::read_dir(&self.path) {
            for child in children.flatten() {
                if child.file_type().is_ok_and(|kind| kind.is_dir()) {
                    let _ = fs::remove_dir_all(child.path());
                } else {
                    let _ = fs::remove_file(child.path());
                }
            }
        }
        let info = FILE_DISPOSITION_INFO { DeleteFile: true };
        // SAFETY: a live DELETE-capable handle, exact fixed struct. Mark
        // this opened object instead of removing whichever path is present
        // after its name lease has been released.
        unsafe {
            SetFileInformationByHandle(
                self.directory.as_raw_handle(),
                FileDispositionInfo,
                ptr::addr_of!(info).cast(),
                size_of::<FILE_DISPOSITION_INFO>() as u32,
            )
        };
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
            &stage.directory,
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
