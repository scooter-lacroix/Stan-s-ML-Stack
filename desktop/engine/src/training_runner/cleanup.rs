//! Remove only a finished, exact native-owned attempt. All descent uses held
//! descriptors; no follow, no mount crossings, no unverified pathname walk.
use super::{cstr, Directory, TrainingRunError as E};
use std::{
    ffi::OsStr,
    fs::{self, File},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::fs::MetadataExt,
    },
};

const MAX_DEPTH: usize = 64;
const MAX_ENTRIES: usize = 100_000;
#[repr(C)]
struct OpenHow {
    flags: u64,
    mode: u64,
    resolve: u64,
}

fn open_member(parent: &File, name: &OsStr, directory: bool) -> Result<File, E> {
    let name = cstr(name)?;
    // NO_XDEV | NO_MAGICLINKS | NO_SYMLINKS | BENEATH. O_PATH and
    // O_NOFOLLOW may pin a final symlink solely for unlinking its name.
    let flags = if directory {
        libc::O_RDONLY | libc::O_DIRECTORY
    } else {
        libc::O_PATH
    };
    let how = OpenHow {
        flags: (flags | libc::O_NOFOLLOW | libc::O_CLOEXEC) as u64,
        mode: 0,
        resolve: 0x0f,
    };
    let fd = unsafe {
        libc::syscall(
            libc::SYS_openat2,
            parent.as_raw_fd(),
            name.as_ptr(),
            &how as *const OpenHow,
            std::mem::size_of::<OpenHow>(),
        )
    };
    if fd < 0 {
        return Err(E::CleanupUncertain);
    }
    Ok(unsafe { File::from_raw_fd(fd as i32) })
}
fn same(a: &File, b: &File) -> Result<(), E> {
    let a = a.metadata().map_err(|_| E::CleanupUncertain)?;
    let b = b.metadata().map_err(|_| E::CleanupUncertain)?;
    if (a.dev(), a.ino(), a.mode()) != (b.dev(), b.ino(), b.mode()) {
        return Err(E::CleanupUncertain);
    }
    Ok(())
}
fn unlink(parent: &File, name: &OsStr, held: &File, directory: bool) -> Result<(), E> {
    same(held, &open_member(parent, name, directory)?)?;
    let name = cstr(name)?;
    if unsafe {
        libc::unlinkat(
            parent.as_raw_fd(),
            name.as_ptr(),
            if directory { libc::AT_REMOVEDIR } else { 0 },
        )
    } != 0
    {
        return Err(E::CleanupUncertain);
    }
    Ok(())
}
fn clear(dir: &File, depth: usize, budget: &mut usize) -> Result<(), E> {
    if depth >= MAX_DEPTH {
        return Err(E::CleanupUncertain);
    }
    let proc_path = format!("/proc/self/fd/{}", dir.as_raw_fd());
    for entry in fs::read_dir(proc_path).map_err(|_| E::CleanupUncertain)? {
        let entry = entry.map_err(|_| E::CleanupUncertain)?;
        *budget = budget.checked_sub(1).ok_or(E::CleanupUncertain)?;
        let name = entry.file_name();
        let held = open_member(dir, &name, false)?;
        let m = held.metadata().map_err(|_| E::CleanupUncertain)?;
        if m.uid() != unsafe { libc::geteuid() } {
            return Err(E::CleanupUncertain);
        }
        if m.is_dir() {
            let child = open_member(dir, &name, true)?;
            same(&held, &child)?;
            clear(&child, depth + 1, budget)?;
            unlink(dir, &name, &child, true)?;
        } else if m.is_file() || m.file_type().is_symlink() {
            unlink(dir, &name, &held, false)?;
        } else {
            return Err(E::CleanupUncertain);
        }
    }
    dir.sync_all().map_err(|_| E::CleanupUncertain)
}

pub(super) fn remove_attempt(parent: &Directory, name: &str, held: &Directory) -> Result<(), E> {
    parent.named().map_err(|_| E::CleanupUncertain)?;
    held.named().map_err(|_| E::CleanupUncertain)?;
    let original = open_member(&parent.file, OsStr::new(name), true)?;
    same(&original, &held.file)?;
    // Quarantine is unique per native-generated attempt. A collision or
    // substitution retains all affected files; never replace either name.
    let quarantine = format!(".cleanup-{name}");
    let src = cstr(OsStr::new(name))?;
    let dst = cstr(OsStr::new(&quarantine))?;
    if unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            parent.file.as_raw_fd(),
            src.as_ptr(),
            parent.file.as_raw_fd(),
            dst.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    } != 0
    {
        return Err(E::CleanupUncertain);
    }
    let exact = open_member(&parent.file, OsStr::new(&quarantine), true)?;
    same(&exact, &held.file)?;
    let mut budget = MAX_ENTRIES;
    clear(&exact, 0, &mut budget)?;
    unlink(&parent.file, OsStr::new(&quarantine), &exact, true)?;
    parent.file.sync_all().map_err(|_| E::CleanupUncertain)
}
