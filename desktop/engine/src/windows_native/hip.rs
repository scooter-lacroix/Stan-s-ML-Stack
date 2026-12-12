//! Explicit, read-only diagnostic in a separate owned *Rusty Stack* process.
//! Use the vendor HIP API, not a marked external EXE, shell, WSL or GPU mask.
//! A retired machine SDK never participates in DLL search. If Windows policy
//! or a needed vendor dependency does not permit this load, report the boundary.
use super::{
    installer::{hash_file, HIP_KPACK_SHA, HIP_RUNTIME_SHA, ROCM_URL},
    os, paths, store,
};
use serde::{Deserialize, Serialize};
use std::{
    ffi::{c_char, c_int, c_void, CStr},
    fs::{File, OpenOptions},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::OpenOptionsExt,
    },
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};
use tokio::sync::watch;
use windows_sys::Win32::{
    Foundation::{FreeLibrary, HMODULE},
    Storage::FileSystem::FILE_SHARE_READ,
    System::LibraryLoader::{
        GetModuleFileNameW, GetModuleHandleExW, GetModuleHandleW, GetProcAddress, LoadLibraryExW,
        SetDefaultDllDirectories, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, LOAD_LIBRARY_REQUIRE_SIGNED_TARGET,
        LOAD_LIBRARY_SEARCH_SYSTEM32,
    },
};

const VERSION: &str = "10.2.0";
const RUNTIME: Binary = Binary {
    filename: "amdhip64_7.dll",
    bytes: 17_362_896,
    sha256: HIP_RUNTIME_SHA,
};
const KPACK: Binary = Binary {
    filename: "rocm_kpack.dll",
    bytes: 193_488,
    sha256: HIP_KPACK_SHA,
};
// Static non-OS closure of the exact KPack file. The other dependencies are
// Windows system or API-set DLLs. Both AMD PE delay-import tables are empty.
const VC_RUNTIME: [&str; 3] = ["VCRUNTIME140.dll", "VCRUNTIME140_1.dll", "MSVCP140.dll"];
// The three exact FirstThunk slots in the pinned HIP x64 PE, independently
// read from that SHA-locked DLL's rocm_kpack.dll import descriptor.
const KPACK_IMPORTS: [(usize, &[u8]); 3] = [
    (0x9067a0, b"kpack_free_code_object\0"),
    (0x9067a8, b"kpack_load_code_object\0"),
    (0x9067b0, b"kpack_cache_create\0"),
];

// AMD's versioned amdhip64_7.dll ABI + vendor hipRuntimeGetVersion coding
// (major * 10_000_000 + minor * 100_000 + patch). The package hash pins
// ROCm 10.2.0 independently; a HIP API version is not a ROCm release number.
const HIP_ABI: c_int = 7;
const MAX_REPORTED_ORDINALS: usize = 128;
const NAME_BUFFER: usize = 256;
const PROTOCOL: &str = "RUSTY-HIP/1 ";
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Receipt {
    schema_version: u8,
    generation: String,
    loaded_module: PathBuf,
    loaded_kpack: PathBuf,
    runtime_version: c_int,
    visible_ordinals: Vec<String>,
}

fn verified_runtime_version(code: c_int) -> Result<(), String> {
    if code <= 0 || code / 10_000_000 != HIP_ABI {
        return Err(format!("The pinned HIP runtime returned an invalid ABI version code ({code}); no device proof was accepted."));
    }
    Ok(())
}

fn reported_count(count: c_int) -> Result<usize, String> {
    let count = usize::try_from(count).unwrap_or(0);
    if count == 0 {
        Err("The native SDK files match; the AMD runtime reported no visible device. Check the driver and your chosen visibility policy; neither was modified.".into())
    } else if count > MAX_REPORTED_ORDINALS {
        Err("The AMD runtime returned more HIP-visible ordinals than the bounded diagnostic can verify. No device proof was accepted.".into())
    } else {
        Ok(count)
    }
}

fn valid_label(name: &str) -> bool {
    !name.trim().is_empty()
        && name.chars().count() < NAME_BUFFER
        && !name.chars().any(char::is_control)
}

fn verified_receipt(
    output: &str,
    generation: &str,
    module: &Path,
    kpack: &Path,
) -> Result<Receipt, String> {
    let report = output.trim_end_matches(['\r', '\n']);
    let raw = report
        .strip_prefix(PROTOCOL)
        .filter(|raw| !raw.contains(['\r', '\n']))
        .ok_or("The native SDK probe did not return a single complete device receipt.")?;
    let receipt: Receipt = serde_json::from_str(raw)
        .map_err(|_| "The native SDK probe returned an invalid device receipt.")?;
    if receipt.schema_version != 1
        || receipt.generation != generation
        || receipt.loaded_module != module
        || receipt.loaded_kpack != kpack
    {
        return Err("The native SDK device receipt does not match the reviewed generation and mapped module.".into());
    }
    verified_runtime_version(receipt.runtime_version)?;
    reported_count(c_int::try_from(receipt.visible_ordinals.len()).unwrap_or(c_int::MAX))?;
    if !receipt.visible_ordinals.iter().all(|v| valid_label(v)) {
        return Err("The native SDK returned a missing or invalid HIP device name.".into());
    }
    Ok(receipt)
}
struct Module(HMODULE);
impl Drop for Module {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { FreeLibrary(self.0) };
        }
    }
}
fn okay(n: c_int, op: &str) -> Result<(), String> {
    if n != 0 {
        Err(format!(
            "AMD HIP {op} returned {n}. The native SDK is present; no device result was inferred."
        ))
    } else {
        Ok(())
    }
}

struct Binary {
    filename: &'static str,
    bytes: u64,
    sha256: &'static str,
}

struct Loaded {
    module: Module,
    path: PathBuf,
    _file: File,
}

fn mapped_name(name: &str) -> HMODULE {
    let name: Vec<_> = name.encode_utf16().chain([0]).collect();
    // SAFETY: a fixed compiled basename; this merely inspects the existing
    // module list of our own disposable process and acquires no reference.
    unsafe { GetModuleHandleW(name.as_ptr()) }
}

fn loaded_path(module: HMODULE, name: &str) -> Result<PathBuf, String> {
    let mut mapped = vec![0u16; 32768];
    // SAFETY: verified live module, correctly sized writable UTF-16 buffer.
    let count =
        unsafe { GetModuleFileNameW(module, mapped.as_mut_ptr(), mapped.len() as u32) } as usize;
    if count == 0 || count >= mapped.len() {
        return Err(format!("Could not identify the mapped {name}."));
    }
    PathBuf::from(std::ffi::OsString::from_wide(&mapped[..count]))
        .canonicalize()
        .map_err(|e| e.to_string())
}

fn crt_prerequisite(name: &str, detail: &str) -> String {
    format!(
        "The managed SDK needs Microsoft's supported x64 Visual C++ Redistributable in Windows System32 ({name}: {detail}). Rusty did not install or change it."
    )
}

fn system_crt() -> Result<Vec<Module>, String> {
    let system = os::system_directory()?;
    let mut approved = Vec::with_capacity(VC_RUNTIME.len());
    for name in VC_RUNTIME {
        let path = system.join(name);
        paths::regular(&path, false)
            .map_err(|_| crt_prerequisite(name, "missing or redirected"))?;
        let path = path
            .canonicalize()
            .map_err(|_| crt_prerequisite(name, "could not resolve file"))?;
        let prior = mapped_name(name);
        if !prior.is_null() && loaded_path(prior, name)? != path {
            return Err(crt_prerequisite(
                name,
                "a copy outside System32 was already mapped",
            ));
        }
        approved.push((name, path));
    }
    let mut references = Vec::with_capacity(approved.len());
    // Preflight the whole set before mapping any of it. Map the two VCRuntime
    // files before MSVCP, which may itself import them.
    for (name, path) in approved {
        let raw: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: exact absolute System32 path and a terminated UTF-16 string.
        let module = Module(unsafe {
            LoadLibraryExW(
                raw.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_REQUIRE_SIGNED_TARGET,
            )
        });
        if module.0.is_null() {
            return Err(crt_prerequisite(
                name,
                &std::io::Error::last_os_error().to_string(),
            ));
        }
        if loaded_path(module.0, name)? != path || mapped_name(name) != module.0 {
            return Err(crt_prerequisite(
                name,
                "the mapped file is not the intended System32 runtime",
            ));
        }
        references.push(module);
    }
    Ok(references)
}

fn load_pinned(bin: &Path, binary: &Binary) -> Result<Loaded, String> {
    if !mapped_name(binary.filename).is_null() {
        return Err(format!("A module named {} was already loaded before the isolated HIP probe. No ambient SDK module was accepted.", binary.filename));
    }
    let dll = bin.join(binary.filename);
    paths::regular(&dll, false)?;
    let file = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(&dll)
        .map_err(|e| {
            format!(
                "Could not hold the verified native HIP file {}: {e}",
                binary.filename
            )
        })?;
    if file.metadata().map_err(|e| e.to_string())?.len() != binary.bytes {
        return Err(format!(
            "The selected {} has a different length from the pinned SDK.",
            binary.filename
        ));
    }
    let (_tx, rx) = watch::channel(false);
    hash_file(&dll, binary.sha256, &rx)?;
    os::attachment_allows_load(&dll, ROCM_URL)?;
    let path = dll.canonicalize().map_err(|e| e.to_string())?;
    let raw: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: exact native file held against write/delete, hash verified,
    // normal Windows attachment policy honored, and NUL-terminated UTF-16.
    // The loader may use a peer only if we explicitly preloaded that pinned
    // module; uncategorized peers must not be searched on disk.
    let module = Module(unsafe {
        LoadLibraryExW(
            raw.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_REQUIRE_SIGNED_TARGET,
        )
    });
    if module.0.is_null() {
        let e = std::io::Error::last_os_error();
        return Err(format!("SDK integrity passed; Windows did not load pinned {} under the current signature/driver policy ({e}). Neither security settings nor another HIP installation were changed.", binary.filename));
    }
    let live = loaded_path(module.0, binary.filename)?;
    if live != path || mapped_name(binary.filename) != module.0 {
        return Err(format!(
            "The mapped {} did not match the reviewed managed file.",
            binary.filename
        ));
    }
    Ok(Loaded {
        module,
        path: live,
        _file: file,
    })
}

fn same_module_address(module: HMODULE, address: *const ()) -> bool {
    let mut owner = std::ptr::null_mut();
    // SAFETY: FROM_ADDRESS treats the value as an address rather than a
    // string. Our existing Module reference keeps its lifetime.
    let located = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address.cast(),
            &mut owner,
        )
    };
    located != 0 && owner == module
}

fn verify_kpack_imports(runtime: &Loaded, kpack: &Loaded) -> Result<(), String> {
    for (rva, symbol) in KPACK_IMPORTS {
        // SAFETY: exact pinned KPack module and established NUL-terminated names.
        let expected = unsafe { GetProcAddress(kpack.module.0, symbol.as_ptr()) }
            .ok_or("The selected KPack helper did not export the required HIP functions.")?;
        if !same_module_address(kpack.module.0, expected as *const ()) {
            return Err("An AMD KPack export was redirected outside the managed helper.".into());
        }
        // SAFETY: HMODULE is the mapped PE base. Each aligned slot is in the
        // verified PE's mapped import table, using RVAs locked to its SHA.
        // We read only that mapped pointer, never a caller supplied address.
        let imported = unsafe {
            std::ptr::read_volatile(runtime.module.0.cast::<u8>().add(rva).cast::<usize>())
        };
        if imported != expected as usize {
            return Err(
                "The mapped HIP runtime did not bind its exact managed KPack dependency.".into(),
            );
        }
    }
    Ok(())
}

fn devices(generation: String, path: &Path) -> Result<Receipt, String> {
    let bin = path.join("bin");
    paths::regular(&bin, true)?;
    let _system_crt = system_crt()?;
    let kpack = load_pinned(&bin, &KPACK)?;
    let runtime = load_pinned(&bin, &RUNTIME)?;
    verify_kpack_imports(&runtime, &kpack)?;
    macro_rules! bind {
        ($name:literal,$ty:ty) => {{
            // SAFETY: symbol and exact C ABI are from AMD's published HIP runtime API.
            let proc =
                unsafe { GetProcAddress(runtime.module.0, concat!($name, "\0").as_ptr()) }
                    .ok_or_else(|| format!("The pinned HIP runtime does not export {}.", $name))?;
            if !same_module_address(runtime.module.0, proc as *const ()) {
                return Err(format!(
                    "The HIP export {} is not implemented by the pinned managed module.",
                    $name
                ));
            }
            unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, $ty>(proc) }
        }};
    }
    let get_version = bind!(
        "hipRuntimeGetVersion",
        unsafe extern "C" fn(*mut c_int) -> c_int
    );
    let init = bind!("hipInit", unsafe extern "C" fn(u32) -> c_int);
    let count = bind!(
        "hipGetDeviceCount",
        unsafe extern "C" fn(*mut c_int) -> c_int
    );
    let name = bind!(
        "hipDeviceGetName",
        unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int
    );
    let set = bind!("hipSetDevice", unsafe extern "C" fn(c_int) -> c_int);
    let alloc = bind!(
        "hipMalloc",
        unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int
    );
    let fill = bind!(
        "hipMemset",
        unsafe extern "C" fn(*mut c_void, c_int, usize) -> c_int
    );
    let copy = bind!(
        "hipMemcpy",
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int
    );
    let sync = bind!("hipDeviceSynchronize", unsafe extern "C" fn() -> c_int);
    let free = bind!("hipFree", unsafe extern "C" fn(*mut c_void) -> c_int);
    // SAFETY: bounded, initialized output slots; no application/GPU memory is
    // inspected. The only device allocation is a private 16-byte test vector.
    let mut n = 0;
    let mut hv = 0;
    unsafe {
        okay(init(0), "initialization")?;
        okay(get_version(&mut hv), "runtime version")?;
    }
    verified_runtime_version(hv)?;
    unsafe {
        okay(count(&mut n), "device enumeration")?;
    }
    let mut verified = Vec::with_capacity(reported_count(n)?);
    for i in 0..n {
        let mut label = [0 as c_char; NAME_BUFFER];
        let mut sample = [0u8; 16];
        let mut ptr = std::ptr::null_mut();
        unsafe {
            okay(
                name(label.as_mut_ptr(), (NAME_BUFFER - 1) as c_int, i),
                "device name",
            )?;
            okay(set(i), "selection of the reported visible device")?;
            okay(alloc(&mut ptr, sample.len()), "private test allocation")?;
            if ptr.is_null() {
                return Err("AMD returned a null test allocation.".into());
            }
            let operations = (|| {
                okay(fill(ptr, 0xA5, sample.len()), "device fill")?;
                okay(
                    copy(
                        sample.as_mut_ptr().cast(),
                        ptr,
                        sample.len(),
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    ),
                    "device-to-host readback",
                )?;
                okay(sync(), "synchronization")
            })();
            let released = okay(free(ptr), "test allocation release");
            operations?;
            released?;
            if sample != [0xa5; 16] {
                return Err("The native AMD device returned an incorrect test pattern.".into());
            }
            let clean = CStr::from_ptr(label.as_ptr())
                .to_string_lossy()
                .chars()
                .filter(|c| !c.is_control())
                .collect::<String>();
            if !valid_label(&clean) {
                return Err(
                    "The native AMD runtime did not identify a reported visible ordinal.".into(),
                );
            }
            verified.push(clean);
        }
    }
    Ok(Receipt {
        schema_version: 1,
        generation,
        loaded_module: runtime.path.clone(),
        loaded_kpack: kpack.path.clone(),
        runtime_version: hv,
        visible_ordinals: verified,
    })
}

/// Only called in the fixed diagnostic child mode. No path or env selector
/// is accepted on the command line. Resolve the app's own committed pointer.
pub fn run_probe_mode() -> Result<String, String> {
    os::require_native_x64()?;
    let local = os::local_app_data()?;
    let root = store::directory(&local, "rocm", VERSION, false)?
        .ok_or("No managed Windows ROCm SDK is selected.")?;
    let (generation, payload) = store::selected(&root, "rocm", VERSION)?
        .ok_or("No managed Windows ROCm install receipt.")?;
    for name in ["HIP_PATH", "ROCM_PATH"] {
        // Only the reviewed SDK root can reach the isolated loader. Do not
        // let a changed CURRENT or a prior SDK's environment select its peer.
        if std::env::var_os(name).as_deref() != Some(payload.as_os_str()) {
            return Err(
                "The owned HIP probe no longer names the same reviewed SDK generation.".into(),
            );
        }
    }
    // SAFETY: only this disposable child changes its local search defaults,
    // before any vendor library is loaded. This adds no directory or OS policy.
    if unsafe { SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32) } == 0 {
        return Err("Windows could not constrain the native HIP probe's DLL search.".into());
    }
    let observed = devices(generation, &payload)?;
    serde_json::to_string(&observed).map_err(|_| "Could not encode the native HIP receipt.".into())
}
pub(super) async fn verify_device(
    payload: &Path,
    cancel: watch::Receiver<bool>,
) -> Result<String, String> {
    let generation = payload
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .ok_or("The reviewed HIP installation generation is invalid.")?;
    let expected = payload
        .join("bin")
        .join(RUNTIME.filename)
        .canonicalize()
        .map_err(|_| "Could not resolve the reviewed managed HIP module.")?;
    let expected_kpack = payload
        .join("bin")
        .join(KPACK.filename)
        .canonicalize()
        .map_err(|_| "Could not resolve the reviewed managed AMD KPack helper.")?;
    let mut command = Command::new(std::env::current_exe().map_err(|e| e.to_string())?);
    command
        .arg("--windows-native-hip-check")
        .env("HIP_PATH", payload)
        .env("ROCM_PATH", payload);
    let r = os::run_owned(command, Duration::from_secs(45), cancel).await?;
    if r.output_truncated || r.diagnostics_truncated {
        return Err("The native device report exceeded its diagnostic window.".into());
    }
    if !r.ok {
        return Err(if r.diagnostics.trim().is_empty() {
            "SDK files match, but the Windows native device check did not finish.".into()
        } else {
            r.diagnostics.trim().to_owned()
        });
    }
    let result = verified_receipt(&r.output, generation, &expected, &expected_kpack)?;
    let devices = result
        .visible_ordinals
        .iter()
        .enumerate()
        .map(|(ordinal, label)| format!("#{ordinal} {label}"))
        .collect::<Vec<_>>()
        .join("; ");
    Ok(format!("Pinned native ROCm SDK {VERSION}: HIP allocation, fill, readback and comparison passed on {} HIP-reported visible ordinal(s): {devices}. Loaded HIP module: {}. HIP runtime version code: {}. Loaded and bound the managed KPack helper. Ordinals do not establish distinct physical adapters, GPU kernel throughput, inference or game performance.",
        result.visible_ordinals.len(), expected.display(), result.runtime_version))
}

#[cfg(test)]
mod tests {
    use super::*;
    const GEN: &str = "generation-abcdefghijklmnop";

    fn receipt() -> Receipt {
        Receipt {
            schema_version: 1,
            generation: GEN.into(),
            loaded_module: PathBuf::from(r"C:\managed\payload\bin\amdhip64_7.dll"),
            loaded_kpack: PathBuf::from(r"C:\managed\payload\bin\rocm_kpack.dll"),
            runtime_version: 70_200_000,
            // A vendor label can repeat. Neither the structured nor displayed
            // receipt turns ordinal count into a physical-adapter claim.
            visible_ordinals: vec!["AMD Radeon".into(), "AMD Radeon".into()],
        }
    }
    fn wire(receipt: &Receipt) -> String {
        format!("{PROTOCOL}{}\n", serde_json::to_string(receipt).unwrap())
    }

    #[test]
    fn rejects_success_status_with_no_or_different_abi_version() {
        for code in [-1, 0, 12_080, 60_402_001, 100_200_000] {
            assert!(verified_runtime_version(code).is_err(), "{code}");
        }
        assert!(verified_runtime_version(70_200_000).is_ok());
    }

    #[test]
    fn requires_exact_generation_module_and_a_single_typed_receipt() {
        let ok = receipt();
        let module = &ok.loaded_module;
        let kpack = &ok.loaded_kpack;
        let accepted = verified_receipt(&wire(&ok), GEN, module, kpack).unwrap();
        assert_eq!(accepted.visible_ordinals.len(), 2);
        assert!(
            verified_receipt(&wire(&ok), "generation-0000000000000000", module, kpack).is_err()
        );
        assert!(verified_receipt(
            &wire(&ok),
            GEN,
            Path::new(r"C:\Windows\System32\amdhip64_7.dll"),
            kpack
        )
        .is_err());
        assert!(verified_receipt("RUSTY-HIP/1 arbitrary success", GEN, module, kpack).is_err());
        assert!(verified_receipt(
            &wire(&ok),
            GEN,
            module,
            Path::new(r"C:\Windows\System32\rocm_kpack.dll")
        )
        .is_err());

        assert!(
            verified_receipt(&format!("{}{}", wire(&ok), wire(&ok)), GEN, module, kpack).is_err()
        );
        let mut malformed = receipt();
        malformed.visible_ordinals = vec!["".into()];
        assert!(verified_receipt(&wire(&malformed), GEN, module, kpack).is_err());
        malformed.visible_ordinals = vec!["same device".into(); MAX_REPORTED_ORDINALS + 1];
        assert!(verified_receipt(&wire(&malformed), GEN, module, kpack).is_err());
    }
}
