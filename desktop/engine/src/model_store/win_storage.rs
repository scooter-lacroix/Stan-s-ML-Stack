//! Read-only Windows ACL and hard-link checks for app LocalAppData.
mod acl_policy;

use super::{storage::storage_err, wire::Result};
use crate::windows_acl::{CurrentUser, DescriptorBuffer};
use std::{
    fs::{File, OpenOptions},
    os::windows::{
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    path::Path,
};
use windows_sys::Win32::Storage::FileSystem::{
    GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_REPARSE_POINT,
    FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ, FILE_SHARE_WRITE, READ_CONTROL,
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

pub(super) fn private_acl(path: &Path) -> Result<()> {
    let directory = OpenOptions::new()
        .access_mode(READ_CONTROL | FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(|_| storage_err())?;
    let actual = directory.metadata().map_err(|_| storage_err())?;
    if !actual.is_dir() || actual.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(storage_err());
    }
    let user = CurrentUser::query().map_err(|_| storage_err())?;
    let mut storage = DescriptorBuffer::<4096>::new();
    let bytes = storage.read(&directory).map_err(|_| storage_err())?;
    if !acl_policy::matches(bytes, user.sid_bytes()) {
        return Err(storage_err());
    }
    Ok(())
}
