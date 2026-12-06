//! Per-user Windows directory creation, ACL read-back and hard-link checks.
mod acl_policy;

use super::{
    storage::storage_err,
    wire::{err, ModelError, Result},
};
use crate::windows_acl::{CurrentUser, DescriptorBuffer};
use std::{
    fs::{File, OpenOptions},
    io,
    mem::size_of,
    os::windows::{
        ffi::OsStrExt,
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    path::Path,
};
use windows_sys::Win32::{
    Security::{
        AddAccessAllowedAceEx, InitializeAcl, InitializeSecurityDescriptor,
        SetSecurityDescriptorControl, SetSecurityDescriptorDacl, SetSecurityDescriptorOwner, ACL,
        ACL_REVISION, CONTAINER_INHERIT_ACE, OBJECT_INHERIT_ACE, SECURITY_ATTRIBUTES,
        SECURITY_DESCRIPTOR, SE_DACL_PROTECTED,
    },
    Storage::FileSystem::{
        CreateDirectoryW, GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION, FILE_ALL_ACCESS,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_READ_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE, READ_CONTROL,
    },
};

pub(super) fn one_link(file: &File) -> Result<()> {
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: live regular handle and correctly sized output.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0
        || info.nNumberOfLinks != 1
    {
        return Err(storage_err());
    }
    Ok(())
}

fn failure(message: &'static str) -> ModelError {
    err("storage", message)
}

fn current_user() -> Result<CurrentUser> {
    CurrentUser::query().map_err(|_| {
        failure("Windows could not identify the current account for the private model store.")
    })
}

pub(super) fn private_acl(path: &Path) -> Result<()> {
    verify_directory(path, &current_user()?)
}

fn open_directory(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .access_mode(READ_CONTROL | FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
}

fn open_failure(error: io::Error) -> ModelError {
    #[cfg(test)]
    eprintln!(
        "model store open directory: Win32 {}",
        error.raw_os_error().unwrap_or(0)
    );
    let _ = error;
    failure("Windows could not open the private model folder to check its permissions.")
}

fn verify_directory(path: &Path, user: &CurrentUser) -> Result<()> {
    let directory = open_directory(path).map_err(open_failure)?;
    verify_open_directory(&directory, user)
}

fn verify_open_directory(directory: &File, user: &CurrentUser) -> Result<()> {
    let actual = directory.metadata().map_err(|_| storage_err())?;
    if !actual.is_dir() || actual.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(failure(
            "The Windows model folder is redirected or is not a directory.",
        ));
    }
    let mut storage = DescriptorBuffer::<4096>::new();
    let bytes = storage.read(directory).map_err(|_| {
        failure("Windows could not read the private model folder’s owner and permissions.")
    })?;
    use acl_policy::Rejection::*;
    acl_policy::verify(bytes, user.sid_bytes()).map_err(|reason| failure(match reason {
        DifferentOwner => "The Windows model folder is not owned by the current Windows account. Rusty Stack left the folder unchanged.",
        OutsideGrant => "The Windows model folder grants access outside the current account, SYSTEM and Administrators. Rusty Stack left the folder unchanged.",
        UnreadableAcl => "The Windows model folder has permissions Rusty Stack cannot verify. Rusty Stack left the folder unchanged.",
        NoGrant => "The Windows model folder has no verifiable private access grant. Rusty Stack left the folder unchanged.",
    }))
}

/// Install the account SID and inheritable, protected ACL *at creation*, not
/// through an ACL rewrite. Directory creation does not necessarily use the
/// token's account as its default owner (e.g. an administrator's token).
fn create_directory(
    path: &Path,
    user: &CurrentUser,
    add_entries: impl FnOnce(*mut ACL) -> io::Result<()>,
) -> io::Result<()> {
    let name: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut entries = [0u32; 44];
    let acl = entries.as_mut_ptr().cast::<ACL>();
    let mut descriptor = SECURITY_DESCRIPTOR::default();
    let desc = (&mut descriptor as *mut SECURITY_DESCRIPTOR).cast();
    // SAFETY: aligned buffers sized for an ACL header and both maximum SIDs.
    // The owner SID points into the live, verified CurrentUser. Windows copies
    // the ACL and descriptor during CreateDirectoryW; neither is retained.
    unsafe {
        if InitializeAcl(acl, size_of::<[u32; 44]>() as u32, ACL_REVISION) == 0
            || AddAccessAllowedAceEx(
                acl,
                ACL_REVISION,
                OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE,
                FILE_ALL_ACCESS,
                user.sid(),
            ) == 0
            || InitializeSecurityDescriptor(desc, 1) == 0
            || SetSecurityDescriptorOwner(desc, user.sid(), 0) == 0
            || SetSecurityDescriptorDacl(desc, 1, acl, 0) == 0
            || SetSecurityDescriptorControl(desc, SE_DACL_PROTECTED, SE_DACL_PROTECTED) == 0
        {
            return Err(io::Error::last_os_error());
        }
        add_entries(acl)?;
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

pub(super) fn ensure_private_dir(path: &Path) -> Result<()> {
    let user = current_user()?;
    let directory = match open_directory(path) {
        Ok(existing) => existing,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            match create_directory(path, &user, |_| Ok(())) {
                Ok(()) => (),
                // Another app instance could have created it. Verify the result
                // using the same checks as any other existing directory.
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
                Err(error) => {
                    #[cfg(test)]
                    eprintln!(
                        "model store create directory: Win32 {}",
                        error.raw_os_error().unwrap_or(0)
                    );
                    let _ = error;
                    return Err(failure("Windows could not create a private folder for models in Local AppData. Check that this Windows profile allows private application storage."));
                }
            }
            open_directory(path).map_err(open_failure)?
        }
        Err(e) => return Err(open_failure(e)),
    };
    // Verify a live non-reparse handle. An existing ACL is never changed.
    verify_open_directory(&directory, &user)
}

#[cfg(test)]
pub(super) mod tests;
