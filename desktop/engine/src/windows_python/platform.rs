use std::{
    ffi::OsString,
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    mem::size_of,
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    path::{Component, Path, PathBuf, Prefix},
    ptr::{null, null_mut},
};
use windows_sys::Win32::{
    Foundation::{ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND, ERROR_SUCCESS},
    Security::{
        Cryptography::{CertGetNameStringW, CERT_NAME_SIMPLE_DISPLAY_TYPE},
        WinTrust::*,
    },
    System::Registry::*,
};

const MICROSOFT: &str = "Microsoft Corporation";
const PSF: &str = "Python Software Foundation";
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
const FILE_SHARE_READ: u32 = 1;

struct Key(HKEY);
impl Drop for Key {
    fn drop(&mut self) {
        // SAFETY: This wrapper only owns a successful RegOpenKeyExW result.
        unsafe { RegCloseKey(self.0) };
    }
}

fn wide(s: &std::ffi::OsStr) -> Vec<u16> {
    s.encode_wide().chain([0]).collect()
}

fn registry_path(hive: HKEY, subkey: &str, name: Option<&str>) -> Result<Option<PathBuf>, String> {
    let subkey = wide(subkey.as_ref());
    let value = name.map(|s| wide(s.as_ref()));
    let mut key = null_mut();
    // SAFETY: NUL-terminated key name and correctly sized mutable HKEY.
    let code = unsafe {
        RegOpenKeyExW(
            hive,
            subkey.as_ptr(),
            0,
            KEY_QUERY_VALUE | KEY_WOW64_64KEY,
            &mut key,
        )
    };
    match code {
        ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND => return Ok(None),
        ERROR_SUCCESS => {}
        _ => return Err(format!("Windows registry read failed ({code}).")),
    }
    let key = Key(key);
    let ptr = value.as_ref().map_or(null(), |s| s.as_ptr());
    let mut buffer = [0u16; 4096];
    let mut bytes = size_of::<[u16; 4096]>() as u32;
    // SAFETY: Writable buffer of 'bytes' bytes with returned length checked.
    let code = unsafe {
        RegGetValueW(
            key.0,
            null(),
            ptr,
            RRF_RT_REG_SZ | RRF_ZEROONFAILURE,
            null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    match code {
        ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND => return Ok(None),
        ERROR_SUCCESS => {}
        _ => {
            return Err(format!(
                "Windows registry value was not a usable path ({code})."
            ))
        }
    }
    let length = bytes as usize;
    if !(4..=size_of::<[u16; 4096]>()).contains(&length) || !length.is_multiple_of(2) {
        return Err("Windows registry returned an invalid path length.".into());
    }
    let (terminator, data) = buffer[..length / 2].split_last().expect("length checked");
    if *terminator != 0 || data.contains(&0) {
        return Err("Windows registry returned an invalid path.".into());
    }
    Ok(Some(PathBuf::from(OsString::from_wide(data))))
}

pub(super) fn plain_path(path: &Path, is_dir: bool) -> Result<(), String> {
    if !matches!(
        path.components().next(),
        Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
    ) || !path.is_absolute()
        || path.components().skip(2).any(|c| !matches!(c, Component::Normal(value)
            if !matches!(value.encode_wide().last(), Some(0x20 | 0x2e))
               && !value.encode_wide().any(|c| c < 32 || matches!(c, 34 | 42 | 58 | 60 | 62 | 63 | 124))))
    {
        return Err("Expected an absolute local Windows path.".into());
    }
    for (depth, ancestor) in path.ancestors().enumerate() {
        if matches!(ancestor.components().count(), 0 | 1) {
            continue;
        }
        let meta = ancestor
            .symlink_metadata()
            .map_err(|_| "A required Windows file or directory is missing.".to_string())?;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
            || if depth == 0 && !is_dir {
                !meta.is_file()
            } else {
                !meta.is_dir()
            }
        {
            return Err("A required Windows path is redirected or has the wrong file type.".into());
        }
    }
    Ok(())
}

pub(super) fn native_image(path: &Path, dll: bool) -> Result<File, String> {
    plain_path(path, false)?;
    let mut file = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(path)
        .map_err(|_| "A required Windows executable could not be opened safely.".to_string())?;
    let mut dos = [0u8; 64];
    file.read_exact(&mut dos)
        .map_err(|_| "Missing DOS header.")?;
    let offset = u32::from_le_bytes(dos[60..64].try_into().expect("four bytes"));
    if dos[..2] != *b"MZ" || !(64..=1_048_576).contains(&offset) {
        return Err("Invalid DOS/PE header.".into());
    }
    file.seek(SeekFrom::Start(u64::from(offset)))
        .map_err(|_| "Unreadable PE header.")?;
    let mut pe = [0u8; 26];
    file.read_exact(&mut pe).map_err(|_| "Missing PE header.")?;
    let flags = u16::from_le_bytes([pe[22], pe[23]]);
    if pe[..4] != *b"PE\0\0"
        || pe[4..6] != [0x64, 0x86]
        || u16::from_le_bytes([pe[20], pe[21]]) < 112
        || pe[24..26] != [0x0b, 0x02]
        || flags & 0x0002 == 0
        || (flags & 0x2000 != 0) != dll
    {
        return Err("The installed binary is not the expected native Windows x64 image.".into());
    }
    Ok(file)
}

fn signature(path: &Path, file: &File, signer: &str) -> Result<(), String> {
    let path = wide(path.as_os_str());
    let mut input = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: path.as_ptr(),
        hFile: file.as_raw_handle().cast(),
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_WHOLECHAIN,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut input },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT,
        ..Default::default()
    };
    // SAFETY: WinTrust owns returned state until close. Its retained file path,
    // read-only handle and input structures outlive both VERIFY and CLOSE.
    let trusted = unsafe {
        let verified = WinVerifyTrust(
            null_mut(),
            &mut action,
            (&mut data as *mut WINTRUST_DATA).cast(),
        );
        let good = verified == 0 && signer_matches(data.hWVTStateData, signer);
        data.dwStateAction = WTD_STATEACTION_CLOSE;
        if !data.hWVTStateData.is_null() {
            WinVerifyTrust(
                null_mut(),
                &mut action,
                (&mut data as *mut WINTRUST_DATA).cast(),
            );
        }
        good
    };
    if trusted {
        Ok(())
    } else {
        Err(format!("Windows could not verify the expected {signer} publisher using its local trust cache. Use the vendor's official installer or contact your administrator."))
    }
}

unsafe fn signer_matches(state: windows_sys::Win32::Foundation::HANDLE, signer: &str) -> bool {
    if state.is_null() {
        return false;
    }
    let provider = WTHelperProvDataFromStateData(state);
    if provider.is_null() {
        return false;
    }
    let signed = WTHelperGetProvSignerFromChain(provider, 0, 0, 0);
    if signed.is_null() {
        return false;
    }
    let cert = WTHelperGetProvCertFromChain(signed, 0);
    if cert.is_null() || (*cert).pCert.is_null() || (*cert).fTestCert != 0 || (*cert).dwError != 0 {
        return false;
    }
    let mut name = [0u16; 128];
    let len = CertGetNameStringW(
        (*cert).pCert,
        CERT_NAME_SIMPLE_DISPLAY_TYPE,
        0,
        null(),
        name.as_mut_ptr(),
        name.len() as u32,
    ) as usize;
    len > 1 && len <= name.len() && name[..len - 1].iter().copied().eq(signer.encode_utf16())
}

#[derive(Debug)]
pub(super) struct Python {
    pub(super) root: PathBuf,
    pub(super) exe: PathBuf,
    _exe_handle: File,
    _dll_handle: File,
}

pub(super) fn python_candidates() -> Result<Vec<PathBuf>, String> {
    let mut roots = Vec::new();
    for hive in [HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE] {
        for tag in ["3.13", "3.13-64"] {
            let key = format!("Software\\Python\\PythonCore\\{tag}\\InstallPath");
            let Some(root) = registry_path(hive, &key, None)? else {
                continue;
            };
            if let Some(explicit) = registry_path(hive, &key, Some("ExecutablePath"))? {
                // Fail closed on redirecting/non-standard PEP 514 hints, rather
                // than letting a registry value become an arbitrary command.
                if !same_path(&explicit, &root.join("python.exe")) {
                    continue;
                }
            }
            if !roots.iter().any(|known: &PathBuf| same_path(known, &root)) {
                roots.push(root);
            }
        }
    }
    Ok(roots)
}

pub(super) fn same_path(a: &Path, b: &Path) -> bool {
    // Canonicalize before comparing: handle case aliases/8.3 spelling without
    // locale folding. Canonical file names are obtained from the native FS.
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

fn require_missing(path: &Path) -> Result<(), String> {
    match path.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        _ => Err("Windows Python has a path override or an unreadable configuration.".into()),
    }
}

pub(super) fn trusted_python(root: &Path) -> Result<Python, String> {
    plain_path(root, true)?;
    for special in [
        "python._pth",
        "python313._pth",
        "python313.zip",
        "pyvenv.cfg",
    ] {
        require_missing(&root.join(special))?;
    }
    if let Some(parent) = root.parent() {
        require_missing(&parent.join("pyvenv.cfg"))?;
    }
    let lib = root.join("Lib");
    plain_path(&lib.join("os.py"), false)?;
    plain_path(&lib.join("encodings").join("__init__.py"), false)?;
    plain_path(&root.join("DLLs"), true)?;
    let exe = root.join("python.exe");
    let dll = root.join("python313.dll");
    let executable = native_image(&exe, false)?;
    let library = native_image(&dll, true)?;
    signature(&exe, &executable, PSF)?;
    signature(&dll, &library, PSF)?;
    Ok(Python {
        root: root.to_path_buf(),
        exe,
        _exe_handle: executable,
        _dll_handle: library,
    })
}

pub(super) struct MicrosoftMpi {
    pub(super) exe: PathBuf,
    _launcher_handle: File,
    _dll_handle: File,
}

pub(super) fn microsoft_mpi(system: &Path) -> Result<MicrosoftMpi, String> {
    let programs = registry_path(
        HKEY_LOCAL_MACHINE,
        "Software\\Microsoft\\Windows\\CurrentVersion",
        Some("ProgramFilesDir"),
    )?
    .ok_or("Windows Program Files was not registered.")?;
    let exe = programs
        .join("Microsoft MPI")
        .join("Bin")
        .join("mpiexec.exe");
    let dll = system.join("msmpi.dll");
    let executable = native_image(&exe, false).map_err(|_| {
        "Install the official Microsoft MPI runtime (not just its developer SDK), then rerun the check."
    })?;
    let library = native_image(&dll, true).map_err(|_| {
        "The official x64 Microsoft MPI runtime is missing from the Windows system directory."
    })?;
    signature(&exe, &executable, MICROSOFT)?;
    signature(&dll, &library, MICROSOFT)?;
    Ok(MicrosoftMpi {
        exe,
        _launcher_handle: executable,
        _dll_handle: library,
    })
}

// Pip does not propagate Internet zone metadata from a wheel to installed code.
// Keep that metadata on the native packages and scripts that came from the
// wheelhouse. The copied CPython redirectors themselves were never downloaded.
pub(super) fn mark_downloaded_code(
    venv: &Path,
    cancel: impl Fn() -> Result<(), String>,
) -> Result<(), String> {
    fn is_code(path: &Path) -> bool {
        path.extension()
            .and_then(|x| x.to_str())
            .is_some_and(|ext| {
                [
                    "py", "pyw", "exe", "dll", "pyd", "com", "bat", "cmd", "ps1", "psm1", "vbs",
                    "js", "sys", "msi",
                ]
                .iter()
                .any(|suffix| ext.eq_ignore_ascii_case(suffix))
            })
    }
    let script_dir = venv.join("Scripts");
    let mut dirs = vec![venv.to_owned()];
    while let Some(dir) = dirs.pop() {
        let entries = std::fs::read_dir(&dir)
            .map_err(|_| "Could not enumerate Windows Python installation files.")?;
        for entry in entries {
            cancel()?;
            let path = entry
                .map_err(|_| "Could not enumerate a Windows Python installation file.")?
                .path();
            let metadata = path
                .symlink_metadata()
                .map_err(|_| "Windows Python installation file disappeared.")?;
            if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return Err("Refusing a redirected Windows Python installation file.".into());
            }
            if metadata.is_dir() {
                dirs.push(path);
                continue;
            }
            if !metadata.is_file() {
                return Err("Unexpected type of Windows Python installation file.".into());
            }
            if !is_code(&path) {
                continue;
            }
            if dir == script_dir
                && path.file_name().is_some_and(|n| {
                    [
                        "python.exe",
                        "pythonw.exe",
                        "activate.bat",
                        "deactivate.bat",
                        "Activate.ps1",
                    ]
                    .iter()
                    .any(|name| n.eq_ignore_ascii_case(name))
                })
            {
                continue;
            }
            let mut stream = path.into_os_string();
            stream.push(":Zone.Identifier");
            OpenOptions::new().write(true).create_new(true).open(stream)
                .and_then(|mut file| file.write_all(b"[ZoneTransfer]\r\nZoneId=3\r\nHostUrl=https://files.pythonhosted.org/packages/\r\n"))
                .map_err(|_| "Could not keep the Windows Internet-origin marking for wheel code.")?;
        }
    }
    Ok(())
}
