//! Windows primitives for backend-selected local paths. Process ownership is
//! not a sandbox for untrusted executables.

use crate::Report;
use std::{
    collections::BTreeMap,
    env,
    ffi::{OsStr, OsString},
    fs::{self, File, OpenOptions},
    io::{self, Read},
    marker::PhantomData,
    mem::{size_of, size_of_val},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::{MetadataExt, OpenOptionsExt},
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    },
    path::{Component, Path, PathBuf, Prefix},
    process::Command,
    ptr::{null, null_mut},
    time::Duration,
};
use tokio::{sync::watch, time::Instant};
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
    Foundation::{
        SetHandleInformation, ERROR_BROKEN_PIPE, ERROR_FILE_NOT_FOUND, ERROR_INSUFFICIENT_BUFFER,
        ERROR_NO_DATA, HANDLE, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE, WAIT_OBJECT_0,
        WAIT_TIMEOUT,
    },
    Security::SECURITY_ATTRIBUTES,
    Storage::FileSystem::{
        ReadFile, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ,
    },
    System::{
        Com::CoTaskMemFree,
        JobObjects::{
            CreateJobObjectW, JobObjectBasicAccountingInformation,
            JobObjectExtendedLimitInformation, QueryInformationJobObject, SetInformationJobObject,
            TerminateJobObject, JOBOBJECT_BASIC_ACCOUNTING_INFORMATION,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        },
        Pipes::{CreatePipe, PeekNamedPipe},
        SystemInformation::{
            GetSystemDirectoryW, IMAGE_FILE_MACHINE_AMD64, IMAGE_FILE_MACHINE_UNKNOWN,
        },
        Threading::{
            CreateProcessW, DeleteProcThreadAttributeList, GetCurrentProcess, GetExitCodeProcess,
            InitializeProcThreadAttributeList, IsWow64Process2, ResumeThread,
            UpdateProcThreadAttribute, WaitForSingleObject, CREATE_NO_WINDOW, CREATE_SUSPENDED,
            CREATE_UNICODE_ENVIRONMENT, EXTENDED_STARTUPINFO_PRESENT, LPPROC_THREAD_ATTRIBUTE_LIST,
            PROCESS_INFORMATION, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROC_THREAD_ATTRIBUTE_JOB_LIST,
            STARTF_USESTDHANDLES, STARTUPINFOEXW,
        },
    },
    UI::Shell::{FOLDERID_LocalAppData, SHGetKnownFolderPath},
};

const MAX_WIDE: usize = 32_768;
const MAX_CAPTURE: usize = 128 * 1024;
const MAX_DRAIN: usize = 64 * 1024;
const PRIVATE_PROFILE_PATHS: [&str; 6] = [
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOME",
    "LOCALAPPDATA",
    "APPDATA",
];
// Absent and present-but-empty must remain distinct. No explicit overrides.
const GPU_VISIBILITY: [&str; 4] = [
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
];

fn os_error(action: &str) -> String {
    format!("{action}: {}", io::Error::last_os_error())
}

fn local_absolute(path: &Path) -> bool {
    let mut parts = path.components();
    let Some(Component::Prefix(prefix)) = parts.next() else {
        return false;
    };
    matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
        && matches!(parts.next(), Some(Component::RootDir))
        && parts.all(|part| matches!(part, Component::Normal(value)
            if !matches!(value.encode_wide().last(), Some(32 | 46))
                && !value.encode_wide().any(|c| c < 32 || matches!(c, 34 | 42 | 58 | 60 | 62 | 63 | 124))))
}

fn wide(value: &OsStr) -> Result<Vec<u16>, String> {
    let mut units: Vec<_> = value.encode_wide().collect();
    if units.contains(&0) {
        return Err("Windows input contains NUL.".into());
    }
    units.push(0);
    Ok(units)
}

pub(super) fn require_native_x64() -> Result<(), String> {
    let (mut guest, mut machine) = (IMAGE_FILE_MACHINE_UNKNOWN, IMAGE_FILE_MACHINE_UNKNOWN);
    // SAFETY: the current-process pseudohandle is always valid; both out
    // parameters have the Win32 IMAGE_FILE_MACHINE size.
    let read = unsafe { IsWow64Process2(GetCurrentProcess(), &mut guest, &mut machine) };
    if read != 0 && guest == IMAGE_FILE_MACHINE_UNKNOWN && machine == IMAGE_FILE_MACHINE_AMD64 {
        Ok(())
    } else {
        Err("This native component requires x64 Windows. An emulated or unidentified process cannot install or verify it; no download was started.".into())
    }
}

pub(crate) fn local_app_data() -> Result<PathBuf, String> {
    let mut ptr = null_mut();
    // SAFETY: valid FOLDERID and out pointer. Null token means current user.
    let status = unsafe { SHGetKnownFolderPath(&FOLDERID_LocalAppData, 0, null_mut(), &mut ptr) };
    let path = if status == 0 && !ptr.is_null() {
        // SAFETY: successful call allocated a NUL-terminated UTF-16 string.
        unsafe {
            let len = (0..)
                .find(|offset| *ptr.add(*offset) == 0)
                .expect("Known Folder is terminated");
            Some(PathBuf::from(OsString::from_wide(
                std::slice::from_raw_parts(ptr, len),
            )))
        }
    } else {
        None
    };
    // SAFETY: documentation requires CoTaskMemFree even on failure; null is valid.
    unsafe { CoTaskMemFree(ptr.cast()) };
    path.filter(|p| local_absolute(p)).ok_or_else(|| {
        format!(
            "Local AppData did not resolve to a local Windows directory (0x{:08X}).",
            status as u32
        )
    })
}

pub(crate) fn system_directory() -> Result<PathBuf, String> {
    let mut buffer = vec![0; 260];
    loop {
        // SAFETY: capacity matches the specified writable buffer size.
        let len = unsafe { GetSystemDirectoryW(buffer.as_mut_ptr(), buffer.len() as u32) } as usize;
        if len == 0 {
            return Err(os_error("Could not locate the Windows system directory"));
        }
        if len < buffer.len() {
            let path = PathBuf::from(OsString::from_wide(&buffer[..len]));
            return local_absolute(&path)
                .then_some(path)
                .ok_or("Windows returned a nonlocal system directory.".into());
        }
        if len >= MAX_WIDE {
            return Err("Windows returned an oversized system directory.".into());
        }
        buffer.resize(len + 1, 0);
    }
}

fn exact_file_path(path: &Path) -> bool {
    local_absolute(path)
        && !matches!(
            path.as_os_str().encode_wide().last(),
            Some(32 | 46 | 47 | 92)
        )
}

fn extension_matches(path: &Path, extension: &str) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
}

fn check_program(path: &Path) -> Result<(), String> {
    if !exact_file_path(path) || !extension_matches(path, "exe") {
        return Err("Only an exact local Windows .exe path can be launched.".into());
    }
    Ok(())
}

fn command_line(
    program: &Path,
    args: impl Iterator<Item = impl AsRef<OsStr>>,
) -> Result<Vec<u16>, String> {
    const QUOTE: u16 = 34;
    const SLASH: u16 = 92;
    // argv[0] has its own CRT rule: exact Windows executable names cannot
    // contain quotes or end in a backslash.
    let path = wide(program.as_os_str())?;
    let mut line = vec![QUOTE];
    line.extend_from_slice(&path[..path.len() - 1]);
    line.push(QUOTE);
    for arg in args {
        line.extend([32, QUOTE]);
        let mut slashes = 0;
        for c in arg.as_ref().encode_wide() {
            match c {
                0 => return Err("Windows argument contains NUL.".into()),
                SLASH => slashes += 1,
                _ => {
                    // Double slashes only before a literal or closing quote.
                    line.extend(std::iter::repeat_n(
                        SLASH,
                        if c == QUOTE { slashes * 2 + 1 } else { slashes },
                    ));
                    slashes = 0;
                    line.push(c);
                }
            }
        }
        line.extend(std::iter::repeat_n(SLASH, slashes * 2));
        line.push(QUOTE);
    }
    if line.len() >= MAX_WIDE {
        return Err("Windows command line exceeds the supported limit.".into());
    }
    line.push(0);
    Ok(line)
}

fn require_nonredirected_directory(path: &Path) -> Result<(), String> {
    if !local_absolute(path) {
        return Err("Expected an exact local Windows directory.".into());
    }
    for ancestor in path.ancestors() {
        let meta = fs::symlink_metadata(ancestor)
            .map_err(|error| format!("Could not verify the Windows directory: {error}"))?;
        if !meta.is_dir() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(
                "Windows directory contains a redirected or non-directory component.".into(),
            );
        }
    }
    Ok(())
}

fn private_profile_value(
    command: &Command,
    value: &OsStr,
    cached: &mut Option<PathBuf>,
) -> Result<bool, String> {
    let cwd = command
        .get_current_dir()
        .ok_or("Profile overrides require an explicit working directory.")?;
    let candidate = Path::new(value);
    // The six override values generally all point to the same private folder.
    if cached.is_none() {
        require_nonredirected_directory(cwd)?;
        *cached = Some(cwd.canonicalize().map_err(|error| {
            format!("Could not resolve the Windows working directory: {error}")
        })?);
    }
    if candidate == cwd {
        return Ok(true);
    }
    require_nonredirected_directory(candidate)?;
    let candidate = candidate
        .canonicalize()
        .map_err(|error| format!("Could not resolve the Windows profile directory: {error}"))?;
    Ok(cached.as_ref() == Some(&candidate))
}

fn child_environment(command: &Command) -> Result<Vec<u16>, String> {
    child_environment_from(command, |name| env::var_os(name))
}

fn child_environment_from(
    command: &Command,
    lookup: impl Fn(&str) -> Option<OsString>,
) -> Result<Vec<u16>, String> {
    let system = system_directory()?;
    let windows = system
        .parent()
        .ok_or("No parent for the system directory.")?;
    let mut entries: BTreeMap<String, OsString> = BTreeMap::from([
        ("SYSTEMROOT".into(), windows.as_os_str().into()),
        ("WINDIR".into(), windows.as_os_str().into()),
        ("PATH".into(), system.into_os_string()),
        ("LOCALAPPDATA".into(), local_app_data()?.into_os_string()),
    ]);
    let temp = env::temp_dir();
    if local_absolute(&temp) {
        entries.insert("TEMP".into(), temp.as_os_str().into());
        entries.insert("TMP".into(), temp.into_os_string());
    }
    if let Some(value) = lookup("USERPROFILE").filter(|v| local_absolute(Path::new(v))) {
        entries.insert("USERPROFILE".into(), value);
    }
    for name in GPU_VISIBILITY {
        if let Some(value) = lookup(name) {
            entries.insert(name.into(), value);
        }
    }
    let mut canonical_cwd = None;
    for (name, value) in command.get_envs() {
        let key = name
            .to_str()
            .ok_or("Invalid child environment key.")?
            .to_ascii_uppercase();
        let valid = match (&*key, value) {
            (key, _) if GPU_VISIBILITY.contains(&key) => false,
            (key, Some(value)) if PRIVATE_PROFILE_PATHS.contains(&key) => {
                private_profile_value(command, value, &mut canonical_cwd)?
            }
            (key, None) if PRIVATE_PROFILE_PATHS.contains(&key) => false,
            ("PATH", Some(value)) => env::split_paths(value).all(|part| local_absolute(&part)),
            ("HIP_PATH" | "ROCM_PATH" | "PIP_CONFIG_FILE", Some(value)) => {
                local_absolute(Path::new(value))
            }
            (
                "PYTHONNOUSERSITE" | "PYTHONUTF8" | "PYTHONIOENCODING" | "PIP_NO_INDEX"
                | "HF_HUB_OFFLINE" | "WANDB_MODE",
                Some(_),
            ) => true,
            (key, None) if !entries.contains_key(key) => true,
            _ => false,
        };
        if !valid {
            return Err(format!(
                "Unsupported or invalid child environment override: {key}."
            ));
        }
        if let Some(value) = value {
            entries.insert(key, value.to_owned());
        }
    }
    // Uppercase ASCII keys put entries in required case-insensitive order.
    let mut block = Vec::new();
    for (key, value) in entries {
        block.extend(key.encode_utf16());
        block.push(61);
        block.extend(wide(&value)?);
    }
    block.push(0);
    Ok(block)
}

fn own(handle: HANDLE, operation: &str) -> Result<OwnedHandle, String> {
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return Err(os_error(operation));
    }
    // SAFETY: callers transfer exactly one newly opened kernel handle.
    Ok(unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn child_pipe() -> Result<(OwnedHandle, OwnedHandle), String> {
    let attrs = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: null_mut(),
        bInheritHandle: 1,
    };
    let (mut read, mut write) = (null_mut(), null_mut());
    // SAFETY: both handle slots and attributes are valid until return.
    if unsafe { CreatePipe(&mut read, &mut write, &attrs, 0) } == 0 {
        return Err(os_error("Could not create a private Windows pipe"));
    }
    Ok((
        own(read, "Missing pipe read handle")?,
        own(write, "Missing pipe write handle")?,
    ))
}

fn unmark_inheritable(handle: &OwnedHandle) -> Result<(), String> {
    // SAFETY: handle is owned and valid.
    if unsafe { SetHandleInformation(handle.as_raw_handle(), HANDLE_FLAG_INHERIT, 0) } == 0 {
        return Err(os_error("Could not restrict pipe inheritance"));
    }
    Ok(())
}

struct Attributes<'a> {
    storage: Vec<usize>,
    _values: PhantomData<&'a [HANDLE]>,
}

impl<'a> Attributes<'a> {
    fn new(job: &'a [HANDLE; 1], handles: &'a [HANDLE; 3]) -> Result<Self, String> {
        let mut bytes = 0;
        // SAFETY: documented sizing call, with a valid output slot.
        let result = unsafe { InitializeProcThreadAttributeList(null_mut(), 2, 0, &mut bytes) };
        if result != 0
            || io::Error::last_os_error().raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32)
            || bytes == 0
        {
            return Err(os_error("Could not size Windows process attributes"));
        }
        let mut storage = vec![0_usize; bytes.div_ceil(size_of::<usize>())];
        // SAFETY: correctly aligned, sufficiently sized backing storage.
        if unsafe {
            InitializeProcThreadAttributeList(storage.as_mut_ptr().cast(), 2, 0, &mut bytes)
        } == 0
        {
            return Err(os_error("Could not initialize Windows process attributes"));
        }
        let mut list = Self {
            storage,
            _values: PhantomData,
        };
        for (kind, data, size) in [
            (
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                handles.as_ptr().cast(),
                size_of_val(handles),
            ),
            (
                PROC_THREAD_ATTRIBUTE_JOB_LIST,
                job.as_ptr().cast(),
                size_of_val(job),
            ),
        ] {
            // SAFETY: value arrays remain valid for the attribute list lifetime.
            if unsafe {
                UpdateProcThreadAttribute(
                    list.raw(),
                    0,
                    kind as usize,
                    data,
                    size,
                    null_mut(),
                    null(),
                )
            } == 0
            {
                return Err(os_error(
                    "Could not apply Windows process ownership attributes",
                ));
            }
        }
        Ok(list)
    }
    fn raw(&mut self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        self.storage.as_mut_ptr().cast()
    }
}

impl Drop for Attributes<'_> {
    fn drop(&mut self) {
        // SAFETY: instance is created only after successful initialization.
        unsafe { DeleteProcThreadAttributeList(self.raw()) }
    }
}

struct Job(OwnedHandle);

impl Job {
    fn new() -> Result<Self, String> {
        // SAFETY: no name or inheritable security attributes.
        let job = Self(own(
            unsafe { CreateJobObjectW(null(), null()) },
            "Could not create a Windows job",
        )?);
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: owned job; information level matches the input structure.
        if unsafe {
            SetInformationJobObject(
                job.0.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of_val(&limits) as u32,
            )
        } == 0
        {
            return Err(os_error("Could not set Windows job lifetime protection"));
        }
        Ok(job)
    }

    fn active(&self) -> Result<bool, String> {
        let mut accounting = JOBOBJECT_BASIC_ACCOUNTING_INFORMATION::default();
        // SAFETY: owned job; information level matches the writable structure.
        if unsafe {
            QueryInformationJobObject(
                self.0.as_raw_handle(),
                JobObjectBasicAccountingInformation,
                (&mut accounting as *mut JOBOBJECT_BASIC_ACCOUNTING_INFORMATION).cast(),
                size_of_val(&accounting) as u32,
                null_mut(),
            )
        } == 0
        {
            return Err(os_error("Could not confirm that the Windows job exited"));
        }
        Ok(accounting.ActiveProcesses != 0)
    }

    async fn terminate(&self) -> Result<(), String> {
        // SAFETY: job is live and no child can inherit it or break away.
        if unsafe { TerminateJobObject(self.0.as_raw_handle(), 1) } == 0 {
            return Err(os_error("Windows did not confirm job termination"));
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while self.active()? {
            if Instant::now() >= deadline {
                return Err("Windows did not confirm that the process tree exited.".into());
            }
            tokio::time::sleep(Duration::from_millis(8)).await;
        }
        Ok(())
    }
}

struct Capture {
    handle: OwnedHandle,
    data: Vec<u8>,
    truncated: bool,
}

impl Capture {
    fn new(handle: OwnedHandle) -> Self {
        Self {
            handle,
            data: Vec::new(),
            truncated: false,
        }
    }

    fn drain(&mut self) -> Result<usize, String> {
        let mut buffer = [0; 8192];
        let mut drained = 0;
        let handle = self.handle.as_raw_handle();
        while drained < MAX_DRAIN {
            let mut available = 0;
            // SAFETY: exclusive reader; no outstanding IO on this synchronous pipe.
            if unsafe {
                PeekNamedPipe(
                    handle,
                    null_mut(),
                    0,
                    null_mut(),
                    &mut available,
                    null_mut(),
                )
            } == 0
            {
                if pipe_closed() {
                    break;
                }
                return Err(os_error("Could not inspect Windows output"));
            }
            if available == 0 {
                break;
            }
            let count = (available as usize)
                .min(buffer.len())
                .min(MAX_DRAIN - drained) as u32;
            let mut read = 0;
            // SAFETY: read only observed bytes, which no other reader can consume.
            if unsafe { ReadFile(handle, buffer.as_mut_ptr(), count, &mut read, null_mut()) } == 0 {
                if pipe_closed() {
                    break;
                }
                return Err(os_error("Could not read Windows output"));
            }
            if read == 0 {
                break;
            }
            let read = read as usize;
            let take = read.min(MAX_CAPTURE - self.data.len());
            self.data.extend_from_slice(&buffer[..take]);
            self.truncated |= take < read;
            drained += read;
        }
        Ok(drained)
    }

    fn finish(mut self) -> Result<(String, bool), String> {
        // Process tree is finished. Read only the currently buffered bytes.
        while self.drain()? == MAX_DRAIN && !self.truncated {}
        let text = String::from_utf8(self.data)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned());
        Ok((text, self.truncated))
    }
}

fn pipe_closed() -> bool {
    matches!(io::Error::last_os_error().raw_os_error(), Some(code)
        if code == ERROR_BROKEN_PIPE as i32 || code == ERROR_NO_DATA as i32)
}

fn zone_stream(path: &Path) -> OsString {
    let mut name = path.as_os_str().to_owned();
    name.push(":Zone.Identifier");
    name
}

fn lease_installed_executable(path: &Path) -> Result<File, String> {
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

struct OwnedProcess {
    job: Job,
    process: OwnedHandle,
    _executable_lease: File,
    stdout: Capture,
    stderr: Capture,
}

impl OwnedProcess {
    fn launch(command: Command) -> Result<(Self, OwnedHandle), String> {
        let path = Path::new(command.get_program());
        check_program(path)?;
        let lease = lease_installed_executable(path)?;
        let program = wide(path.as_os_str())?;
        let mut line = command_line(path, command.get_args())?;
        let dir = command
            .get_current_dir()
            .or_else(|| path.parent())
            .ok_or("Missing working directory.")?;
        if !local_absolute(dir) {
            return Err("Working directory is not a local absolute path.".into());
        }
        let dir = wide(dir.as_os_str())?;
        let environment = child_environment(&command)?;
        let job = Job::new()?;

        let (stdin, eof) = child_pipe()?;
        drop(eof);
        let (stdout, out) = child_pipe()?;
        let (stderr, err) = child_pipe()?;
        unmark_inheritable(&stdout)?;
        unmark_inheritable(&stderr)?;
        let jobs = [job.0.as_raw_handle()];
        let allowed = [
            stdin.as_raw_handle(),
            out.as_raw_handle(),
            err.as_raw_handle(),
        ];
        let mut attributes = Attributes::new(&jobs, &allowed)?;
        let mut start = STARTUPINFOEXW::default();
        start.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
        start.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        start.StartupInfo.hStdInput = allowed[0];
        start.StartupInfo.hStdOutput = allowed[1];
        start.StartupInfo.hStdError = allowed[2];
        start.lpAttributeList = attributes.raw();
        let mut process = PROCESS_INFORMATION::default();
        // SAFETY: terminated wide strings, live mutable argv and attribute
        // storage. The kernel assigns the job during creation, before any
        // process instruction. No unowned suspended-process interval exists.
        if unsafe {
            CreateProcessW(
                program.as_ptr(),
                line.as_mut_ptr(),
                null(),
                null(),
                1,
                CREATE_NO_WINDOW
                    | CREATE_SUSPENDED
                    | CREATE_UNICODE_ENVIRONMENT
                    | EXTENDED_STARTUPINFO_PRESENT,
                environment.as_ptr().cast(),
                dir.as_ptr(),
                &start.StartupInfo,
                &mut process,
            )
        } == 0
        {
            return Err(os_error(
                "Could not start the exact Windows executable in its job",
            ));
        }
        let process_handle = own(process.hProcess, "Missing process handle")?;
        let thread = own(process.hThread, "Missing primary thread handle")?;
        Ok((
            Self {
                job,
                process: process_handle,
                _executable_lease: lease,
                stdout: Capture::new(stdout),
                stderr: Capture::new(stderr),
            },
            thread,
        ))
    }

    fn completed(&self) -> Result<bool, String> {
        if self.job.active()? {
            return Ok(false);
        }
        // SAFETY: live process handle, nonblocking check. Windows code 259 may
        // also be a real exit code; process completion is based on signaling.
        match unsafe { WaitForSingleObject(self.process.as_raw_handle(), 0) } {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            _ => Err(os_error("Could not test Windows process completion")),
        }
    }

    fn finish(self) -> Result<Report, String> {
        let mut code = 0;
        // SAFETY: root is owned and signaled; code points to a writable slot.
        if unsafe { GetExitCodeProcess(self.process.as_raw_handle(), &mut code) } == 0 {
            return Err(os_error("Could not read the Windows exit status"));
        }
        let (output, output_truncated) = self.stdout.finish()?;
        let (diagnostics, diagnostics_truncated) = self.stderr.finish()?;
        Ok(Report {
            ok: code == 0,
            exit_code: Some(code as i32),
            output,
            diagnostics,
            output_truncated,
            diagnostics_truncated,
        })
    }
}

fn canceled(cancel: &watch::Receiver<bool>) -> bool {
    *cancel.borrow() || cancel.has_changed().is_err()
}

async fn stop(job: &Job, reason: String) -> String {
    match job.terminate().await {
        Ok(()) => reason,
        Err(error) => format!("{reason} {error} Windows kill-on-close remains active."),
    }
}

/// Only program, ordinary args, cwd and documented environment overrides are
/// forwarded. Callers verify trust of the installed executable before launch;
/// custom stdio, raw arguments and process creation flags are not forwarded.
pub(crate) async fn run_owned(
    command: Command,
    timeout: Duration,
    mut cancel: watch::Receiver<bool>,
) -> Result<Report, String> {
    let expired = || {
        format!(
            "Windows executable timed out after {} ms.",
            timeout.as_millis()
        )
    };
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or("Invalid Windows process timeout.")?;
    if canceled(&cancel) {
        return Err("Windows executable canceled before launch.".into());
    }
    if Instant::now() >= deadline {
        return Err(expired());
    }
    let (mut owned, thread) = OwnedProcess::launch(command)?;
    if canceled(&cancel) {
        return Err(stop(
            &owned.job,
            "Windows executable canceled before it ran.".into(),
        )
        .await);
    }
    if Instant::now() >= deadline {
        return Err(stop(&owned.job, expired()).await);
    }
    // SAFETY: owned suspended primary thread of a job-assigned process.
    match unsafe { ResumeThread(thread.as_raw_handle()) } {
        1 => {}
        u32::MAX => {
            return Err(stop(
                &owned.job,
                os_error("Could not resume the owned Windows executable"),
            )
            .await)
        }
        _ => {
            return Err(stop(
                &owned.job,
                "Unexpected Windows thread suspension count.".into(),
            )
            .await)
        }
    }
    drop(thread);

    let mut delay = Duration::from_millis(2);
    loop {
        let (done, drained) = match (|| {
            let drained = owned.stdout.drain()? + owned.stderr.drain()?;
            Ok::<_, String>((owned.completed()?, drained))
        })() {
            Ok(result) => result,
            Err(error) => return Err(stop(&owned.job, error).await),
        };
        if done {
            return owned.finish();
        }
        if canceled(&cancel) {
            return Err(stop(&owned.job, "Windows executable canceled.".into()).await);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(stop(&owned.job, expired()).await);
        }
        if drained == 0 {
            tokio::select! {
                _ = cancel.wait_for(|flag| *flag) => {},
                _ = tokio::time::sleep(delay.min(remaining)) => {},
            }
            delay = (delay * 2).min(Duration::from_millis(32));
        } else {
            delay = Duration::from_millis(2);
            tokio::task::yield_now().await;
        }
    }
}

fn attachment_source(source: &str) -> Result<Vec<u16>, String> {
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

fn has_internet_zone(text: &str) -> bool {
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

fn require_internet_mark(path: &Path) -> Result<(), String> {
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

#[cfg(test)]
#[path = "os/tests.rs"]
mod tests;
