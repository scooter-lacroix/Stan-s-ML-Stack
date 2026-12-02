//! Windows Attachment Services and Internet-origin evidence for managed files.
//! Permission to save is not permission to run code or bypass Windows execution policy.

use super::{
    check_program, exact_file_path, extension_matches, require_nonredirected_directory, wide,
};
use std::{
    ffi::{OsStr, OsString},
    fs::{self, File, OpenOptions},
    io::Read,
    os::windows::fs::{MetadataExt, OpenOptionsExt},
    path::Path,
};
use windows::{
    core::{Interface, GUID, PCWSTR},
    Win32::{
        System::Com::{
            CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
            COINIT_APARTMENTTHREADED,
        },
        UI::Shell::{AttachmentServices, IAttachmentExecute},
    },
};
use windows_sys::Win32::{
    Foundation::ERROR_FILE_NOT_FOUND,
    Storage::FileSystem::{
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ,
    },
};

fn zone_stream(path: &Path) -> OsString {
    let mut name = path.as_os_str().to_owned();
    name.push(":Zone.Identifier");
    name
}

pub(super) fn lease_installed_executable(path: &Path) -> Result<File, String> {
    let file = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(|error| format!("Could not open the installed Windows executable: {error}"))?;
    let meta = file
        .metadata()
        .map_err(|error| format!("Could not verify the installed Windows executable: {error}"))?;
    if !meta.is_file() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err("The installed Windows executable is not a regular non-reparse file.".into());
    }
    // CreateProcess is not the Shell/SmartScreen policy path. Do not run
    // anything with download evidence, even malformed or a low-zone marker.
    match File::open(zone_stream(path)) {
        Ok(_) => Err("The executable has Windows download-zone evidence and requires standard Windows Shell handling; it was not run.".into()),
        Err(error) if error.raw_os_error() == Some(ERROR_FILE_NOT_FOUND as i32) => Ok(file),
        Err(error) => Err(format!("Could not rule out Windows download-zone evidence: {error}")),
    }
}

pub(super) fn attachment_source(source: &str) -> Result<Vec<u16>, String> {
    // The downloader separately verifies the pinned HTTPS publisher and digest.
    let authority = source
        .strip_prefix("https://")
        .unwrap_or("")
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    if authority.is_empty()
        || authority.contains('@')
        || source.contains('\\')
        || source.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err("Windows attachment source is not an HTTPS asset URL.".into());
    }
    wide(OsStr::new(source))
}

pub(super) fn has_internet_zone(text: &str) -> bool {
    if text.contains('\0') {
        return false;
    }
    let mut in_zone = false;
    let mut seen_section = false;
    let mut zone = None;
    for line in text.trim_start_matches('\u{feff}').lines().map(str::trim) {
        if line.starts_with('[') {
            in_zone = line.eq_ignore_ascii_case("[ZoneTransfer]");
            if in_zone && std::mem::replace(&mut seen_section, true) {
                return false;
            }
            continue;
        }
        if let Some((key, value)) = line.split_once('=') {
            if in_zone
                && key.trim().eq_ignore_ascii_case("ZoneId")
                && zone.replace(matches!(value.trim(), "3" | "4")).is_some()
            {
                return false;
            }
        }
    }
    zone == Some(true)
}

pub(super) fn require_internet_mark(path: &Path) -> Result<(), String> {
    let mut data = Vec::new();
    File::open(zone_stream(path))
        .and_then(|file| file.take(4097).read_to_end(&mut data))
        .map_err(|error| {
            format!("Windows did not preserve readable downloaded-file zone evidence: {error}")
        })?;
    if data.len() > 4096 || !std::str::from_utf8(&data).is_ok_and(has_internet_zone) {
        return Err(
            "Windows did not preserve Internet-zone evidence on the downloaded file.".into(),
        );
    }
    Ok(())
}

struct ComApartment;

impl Drop for ComApartment {
    fn drop(&mut self) {
        // SAFETY: paired same-thread CoInitializeEx succeeded.
        unsafe { CoUninitialize() }
    }
}

const ATTACHMENT_CLIENT: GUID = GUID::from_u128(0xa5f6c83a_4e51_422a_bb6f_b262f0d39ff5);

fn with_attachment<T>(
    path: &Path,
    https_source: &str,
    run: impl FnOnce(&IAttachmentExecute) -> Result<T, String>,
) -> Result<T, String> {
    if !exact_file_path(path) {
        return Err("Attachment Services requires an exact local file path.".into());
    }
    let source = attachment_source(https_source)?;
    require_nonredirected_directory(
        path.parent()
            .ok_or("Missing attachment parent directory.")?,
    )?;
    let meta = fs::symlink_metadata(path)
        .map_err(|error| format!("Could not verify the Windows attachment: {error}"))?;
    if !meta.is_file() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err("Attachment Services requires a regular, nonredirected file.".into());
    }
    let path_wide = wide(path.as_os_str())?;
    // SAFETY: the guard balances initialization and this call never moves threads.
    unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }
        .ok()
        .map_err(|error| format!("Windows Attachment Services could not initialize: {error}"))?;
    let _com = ComApartment;
    // SAFETY: initialized apartment; the interface drops before the guard.
    let attachment: IAttachmentExecute =
        unsafe { CoCreateInstance(&AttachmentServices, None, CLSCTX_INPROC_SERVER) }
            .map_err(|error| format!("Windows Attachment Services is unavailable: {error}"))?;
    let vtable = attachment.vtable();
    let raw = attachment.as_raw();
    // SAFETY: the interface, vtable and argument buffers are live and on the same COM thread.
    let evidence = unsafe {
        [
            (vtable.SetClientGuid)(raw, &ATTACHMENT_CLIENT),
            (vtable.SetLocalPath)(raw, PCWSTR(path_wide.as_ptr())),
            (vtable.SetSource)(raw, PCWSTR(source.as_ptr())),
        ]
    };
    for result in evidence {
        if result.0 != 0 {
            return Err(format!(
                "Windows could not evaluate the download evidence (0x{:08X}).",
                result.0 as u32
            ));
        }
    }
    run(&attachment)
}

fn attachment_policy(attachment: &IAttachmentExecute) -> Result<bool, String> {
    // Preserve S_FALSE (prompt), which the high-level projection would turn
    // into Ok(()). S_OK is Attachment Services approval, not shell reputation.
    // SAFETY: the live interface is on its initialized COM apartment.
    let policy = unsafe { (attachment.vtable().CheckPolicy)(attachment.as_raw()) };
    match policy.0 {
        0 => Ok(true),
        1 => Ok(false),
        status => Err(format!(
            "Windows attachment policy blocked the downloaded file (0x{:08X}).",
            status as u32
        )),
    }
}

fn save_attachment(
    path: &Path,
    https_source: &str,
    allow_shell_prompt: bool,
) -> Result<(), String> {
    with_attachment(path, https_source, |attachment| {
        // SAFETY: valid apartment-local interface. Normal Windows security
        // scanners may act on this file; the caller revalidates bytes afterward.
        let saved = unsafe { (attachment.vtable().Save)(attachment.as_raw()) };
        if saved.0 != 0 {
            return Err(format!(
                "Windows did not approve saving the downloaded file (0x{:08X}).",
                saved.0 as u32
            ));
        }
        require_internet_mark(path)?;
        if attachment_policy(attachment)? || allow_shell_prompt {
            Ok(())
        } else {
            Err("Windows requires its own approval prompt for this downloaded file; Rusty Stack did not open it.".into())
        }
    })
}

/// Save and assess a pinned archive or EXE. A required prompt is a stop, not
/// approval. Windows Save may modify/quarantine data; always reverify bytes.
pub(crate) fn check_attachment(path: &Path, https_source: &str) -> Result<(), String> {
    let tar = extension_matches(path, "gz")
        && path
            .file_stem()
            .is_some_and(|stem| extension_matches(Path::new(stem), "tar"));
    if !tar && !extension_matches(path, "whl") && !extension_matches(path, "exe") {
        return Err("Unsupported downloaded attachment type.".into());
    }
    save_attachment(path, https_source, false)
}

/// Save only. When a prompt is required, standard Windows Shell handling
/// remains the user's later decision. This does not execute anything.
pub(crate) fn save_attachment_for_shell(path: &Path, https_source: &str) -> Result<(), String> {
    check_program(path)?;
    save_attachment(path, https_source, true)
}

/// Nonmutating positive attachment-policy check for an already managed marked
/// vendor DLL. No Save or execution. The caller still validates publisher,
/// bytes, path and DLL dependency search policy.
pub(crate) fn attachment_allows_load(path: &Path, https_source: &str) -> Result<(), String> {
    if !extension_matches(path, "dll") {
        return Err("Attachment loading policy only accepts the managed vendor DLL.".into());
    }
    with_attachment(path, https_source, |attachment| {
        require_internet_mark(path)?;
        if attachment_policy(attachment)? {
            Ok(())
        } else {
            Err(
                "Windows requires an approval prompt for the marked vendor DLL; it was not loaded."
                    .into(),
            )
        }
    })
}
