use super::*;
use std::{fs, io::Write, os::windows::process::CommandExt};
use windows_sys::Win32::{
    Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT},
    Storage::FileSystem::SYNCHRONIZE,
    System::Threading::{OpenProcess, WaitForSingleObject},
    UI::Shell::CommandLineToArgvW,
};

#[test]
fn real_os_paths_are_local_existing_directories() {
    assert!(local_app_data().unwrap().is_dir());
    assert!(system_directory().unwrap().join("kernel32.dll").is_file());
    for path in [
        "tool.exe",
        "C:tool.exe",
        r"\\server\share\tool.exe",
        r"\\.\C:\tool.exe",
        r"C:\bin\..\tool.exe",
        r"C:\bin\tool.exe:Alternate",
        r"C:\bin\tool.exe ",
        r"C:\bin\tool.cmd",
    ] {
        assert!(check_program(Path::new(path)).is_err(), "{path}");
    }
    assert!(check_program(Path::new(r"C:\bin\tool.exe")).is_ok());
    assert!(check_program(Path::new(r"\\?\C:\bin\tool.EXE")).is_ok());
}

#[test]
fn quotes_and_unicode_roundtrip_through_windows_parser() {
    let program = Path::new(r"C:\with spaces\check.exe");
    let args = ["", "one two", "trailing\\\\", "x\\\\\"y", "\t", "é💫", "\""];
    let line = command_line(program, args.into_iter()).unwrap();
    let mut num = 0;
    // SAFETY: line is NUL-terminated; parser allocates a vector of NUL-terminated strings.
    let parsed = unsafe { CommandLineToArgvW(line.as_ptr(), &mut num) };
    assert!(!parsed.is_null());
    let values: Vec<_> = (0..num as usize)
        .map(|i| unsafe {
            let p = *parsed.add(i);
            let len = (0..).find(|n| *p.add(*n) == 0).unwrap();
            OsString::from_wide(std::slice::from_raw_parts(p, len))
        })
        .collect();
    // SAFETY: CommandLineToArgvW documents LocalFree for the returned block.
    unsafe { windows_sys::Win32::Foundation::LocalFree(parsed.cast()) };
    assert_eq!(values[0], program.as_os_str());
    assert_eq!(values[1..], args.map(OsString::from));
    assert!(command_line(program, ["null\0byte"].into_iter()).is_err());
}

#[test]
fn environment_never_inherits_arbitrary_python_or_gpu_control() {
    let mut cmd = Command::new(r"C:\check.exe");
    cmd.env_clear()
        .env("HIP_PATH", r"C:\managed\hip")
        .env("Path", r"C:\managed\hip\bin;C:\Windows\System32")
        .env("PYTHONNOUSERSITE", "1")
        .env_remove("PYTHONPATH");
    let block = child_environment_from(&cmd, |name| match name {
        "HIP_VISIBLE_DEVICES" => Some("GPU-ID0, 2".into()),
        "CUDA_VISIBLE_DEVICES" => Some(OsString::new()),
        _ => None,
    })
    .unwrap();
    assert!(block.ends_with(&[0, 0]));
    let entries: Vec<_> = block[..block.len() - 2]
        .split(|c| *c == 0)
        .map(String::from_utf16)
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(entries.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(entries.contains(&r"HIP_PATH=C:\managed\hip".to_owned()));
    assert!(entries.contains(&"PYTHONNOUSERSITE=1".to_owned()));
    assert!(
        !entries
            .iter()
            .any(|entry| entry.starts_with("PYTHONPATH=")
                || entry.starts_with("HIP_VISIBLE_DEVICES="))
    );
    cmd.env("PYTHONPATH", "C:\\unmanaged");
    assert!(child_environment(&cmd).is_err());
    cmd.env_remove("PYTHONPATH")
        .env("PATH", r"C:\Windows\System32;;relative");
    assert!(child_environment(&cmd).is_err());
}

#[test]
fn profile_overrides_are_confined_to_the_explicit_working_directory() {
    let work = tempfile::tempdir().unwrap();
    let unrelated = tempfile::tempdir().unwrap();
    let mut command = Command::new(r"C:\check.exe");
    const KEYS: [&str; 6] = [
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOME",
        "LOCALAPPDATA",
        "APPDATA",
    ];
    command.current_dir(work.path());
    for name in KEYS {
        command.env(name, work.path());
    }
    let block = child_environment_from(&command, |_| None).unwrap();
    let entries: Vec<_> = block[..block.len() - 2]
        .split(|c| *c == 0)
        .map(String::from_utf16)
        .collect::<Result<_, _>>()
        .unwrap();
    for name in KEYS {
        assert!(entries.contains(&format!("{name}={}", work.path().display())));
    }
    assert!(child_environment_from(command.env("HOME", unrelated.path()), |_| None).is_err());
    assert!(child_environment_from(command.env("HOME", "relative-home"), |_| None).is_err());

    let mut no_cwd = Command::new(r"C:\check.exe");
    assert!(child_environment_from(no_cwd.env("TMP", work.path()), |_| None).is_err());
}

#[test]
fn wheel_and_tar_types_reach_https_validation_before_any_os_prompt() {
    let root = tempfile::tempdir().unwrap();
    for file in ["approved.whl", "approved.tar.gz", "approved.EXE"] {
        let error =
            check_attachment(&root.path().join(file), "http://rejected.example/file").unwrap_err();
        assert!(error.contains("HTTPS asset URL"), "{error}");
    }
    assert!(check_attachment(
        &root.path().join("unrelated.gz"),
        "https://example.com/file"
    )
    .unwrap_err()
    .contains("Unsupported"));
}

#[test]
fn requires_real_ads_without_rewriting_mark() {
    let dir = tempfile::tempdir().unwrap();
    let exe = dir.path().join("does-not-execute.exe");
    fs::write(&exe, "inert fixture").unwrap();
    assert!(require_internet_mark(&exe).is_err());
    let lease = lease_installed_executable(&exe).unwrap();
    assert!(fs::write(&exe, "must not replace image bytes").is_err());
    drop(lease);
    let ads = dir.path().join("does-not-execute.exe:Zone.Identifier");
    let before = b"[ZoneTransfer]\r\nZoneId=3\r\nHostUrl=https://example.com/test.exe\r\n";
    fs::write(&ads, before).unwrap();
    require_internet_mark(&exe).unwrap();
    let blocked = OwnedProcess::launch(Command::new(&exe)).err().unwrap();
    assert!(blocked.contains("requires standard Windows Shell handling"));
    assert_eq!(fs::read(&ads).unwrap(), before);
    assert!(check_attachment(&exe, "http://unsafe.example/test.exe").is_err());
    assert!(save_attachment_for_shell(&exe, "http://unsafe.example/test.exe").is_err());
    assert!(attachment_allows_load(&exe, "https://example.com/test.exe").is_err());
    assert_eq!(fs::read(&ads).unwrap(), before);
    assert_eq!(fs::read(&exe).unwrap(), b"inert fixture");
}

#[test]
fn rejects_unsafe_source_and_absent_weak_or_duplicate_zone() {
    for source in [
        "http://example.com/file.exe",
        "https:///file.exe",
        "https://user@example.com/file.exe",
        "https://example.com/\nfile.exe",
    ] {
        assert!(attachment_source(source).is_err(), "{source:?}");
    }
    assert!(attachment_source("https://example.com/file.exe").is_ok());
    for text in [
        "",
        "[ZoneTransfer]\nZoneId=1",
        "[Another]\nZoneId=3",
        "[ZoneTransfer]\nZoneId=3\nZoneId=1",
        "[ZoneTransfer]\nZoneId=3\n[ZoneTransfer]\nZoneId=4",
    ] {
        assert!(!has_internet_zone(text), "{text:?}");
    }
    assert!(has_internet_zone(
        "\u{feff}[ZoneTransfer]\r\nZoneId=3\r\nHostUrl=https://example.com/file.exe\r\n"
    ));
    assert!(has_internet_zone("[ZoneTransfer]\nZoneId=4"));
}

fn fixture(dir: &Path) -> Command {
    let mut command = Command::new(env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "windows_native::os::tests::child_fixture",
            "--nocapture",
        ])
        .current_dir(dir);
    command
}

#[test]
fn child_fixture() {
    let dir = env::current_dir().unwrap();
    let Ok(mode) = fs::read_to_string(dir.join("native-process-fixture-mode")) else {
        return;
    };
    match mode.as_str() {
        "marker" => fs::write(dir.join("ran"), "yes").unwrap(),
        "capture" => {
            let mut byte = [0];
            assert_eq!(io::stdin().read(&mut byte).unwrap(), 0);
            io::stdout()
                .write_all(&vec![b'x'; MAX_CAPTURE + 1])
                .unwrap();
            io::stderr()
                .write_all(&vec![b'z'; MAX_CAPTURE + 1])
                .unwrap();
            io::stdout().flush().unwrap();
            io::stderr().flush().unwrap();
            std::process::exit(9);
        }
        "tree" => {
            let mut child = fixture(&dir.join("child"));
            child.creation_flags(CREATE_NO_WINDOW);
            let child = child.spawn().unwrap();
            fs::write(
                dir.join("tree.pids"),
                format!("{} {}\n", std::process::id(), child.id()),
            )
            .unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(20);
            while !dir.join("exit-root").exists() {
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(10));
            }
            // Parent exits while its descendant still holds the pipes.
            std::process::exit(0);
        }
        "hang" => std::thread::sleep(Duration::from_secs(120)),
        other => panic!("Unknown test mode: {other}"),
    }
}

#[tokio::test]
async fn starts_suspended_owned_and_honors_prelaunch_cancel() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("native-process-fixture-mode"), "marker").unwrap();
    let (_ctl, cancel) = watch::channel(true);
    let result = run_owned(fixture(dir.path()), Duration::from_secs(5), cancel).await;
    assert!(result.unwrap_err().contains("canceled before launch"));
    assert!(!dir.path().join("ran").exists());

    let (owned, suspended) = OwnedProcess::launch(fixture(dir.path())).unwrap();
    assert!(owned.job.active().unwrap());
    assert_eq!(
        unsafe { WaitForSingleObject(owned.process.as_raw_handle(), 100) },
        WAIT_TIMEOUT
    );
    assert!(!dir.path().join("ran").exists());
    owned.job.terminate().await.unwrap();
    assert_eq!(
        unsafe { WaitForSingleObject(owned.process.as_raw_handle(), 1000) },
        WAIT_OBJECT_0
    );
    drop(suspended);
    assert!(!dir.path().join("ran").exists());
}

#[tokio::test]
async fn captures_both_streams_with_eof_stdin_and_exact_failure_status() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("native-process-fixture-mode"), "capture").unwrap();
    let (_ctl, cancel) = watch::channel(false);
    let report = run_owned(fixture(dir.path()), Duration::from_secs(10), cancel)
        .await
        .unwrap();
    assert_eq!(report.exit_code, Some(9));
    assert!(!report.ok);
    assert_eq!(report.output.len(), MAX_CAPTURE);
    assert!(report.output.contains("xxxx"));
    assert_eq!(report.diagnostics.len(), MAX_CAPTURE);
    assert!(report.diagnostics.bytes().all(|b| b == b'z'));
    assert!(report.output_truncated && report.diagnostics_truncated);
}

fn tree(dir: &Path) {
    let child = dir.join("child");
    fs::create_dir(&child).unwrap();
    fs::write(dir.join("native-process-fixture-mode"), "tree").unwrap();
    fs::write(child.join("native-process-fixture-mode"), "hang").unwrap();
}

fn hold_live_process(pid: u32) -> OwnedHandle {
    // SAFETY: OpenProcess acquires a stable, waitable kernel reference.
    let handle = own(
        unsafe { OpenProcess(SYNCHRONIZE, 0, pid) },
        "Could not open fixture process",
    )
    .unwrap();
    assert_eq!(
        unsafe { WaitForSingleObject(handle.as_raw_handle(), 0) },
        WAIT_TIMEOUT
    );
    handle
}

async fn hold_live_descendant_after_root_exit(dir: &Path) -> OwnedHandle {
    let deadline = Instant::now() + Duration::from_secs(4);
    let (root, child) = loop {
        if let Ok(text) = fs::read_to_string(dir.join("tree.pids")) {
            if let Some(line) = text.strip_suffix('\n') {
                if let Some((root, child)) = line.split_once(' ') {
                    break (
                        hold_live_process(root.parse().unwrap()),
                        hold_live_process(child.parse().unwrap()),
                    );
                }
            }
        }
        assert!(
            Instant::now() < deadline,
            "Fixture did not publish its process IDs."
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    fs::write(dir.join("exit-root"), "").unwrap();
    while unsafe { WaitForSingleObject(root.as_raw_handle(), 0) } != WAIT_OBJECT_0 {
        assert!(Instant::now() < deadline, "Fixture root did not exit.");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        unsafe { WaitForSingleObject(child.as_raw_handle(), 0) },
        WAIT_TIMEOUT
    );
    child
}

#[tokio::test]
async fn cancellation_kills_descendant_after_root_exit() {
    let dir = tempfile::tempdir().unwrap();
    tree(dir.path());
    let (ctl, cancel) = watch::channel(false);
    let operation = tokio::spawn(run_owned(
        fixture(dir.path()),
        Duration::from_secs(10),
        cancel,
    ));
    let child = hold_live_descendant_after_root_exit(dir.path()).await;
    assert!(
        !operation.is_finished(),
        "Result returned before its child exited."
    );
    ctl.send(true).unwrap();
    let result = operation.await.unwrap().unwrap_err();
    assert_eq!(result, "Windows executable canceled.");
    assert_eq!(
        unsafe { WaitForSingleObject(child.as_raw_handle(), 1000) },
        WAIT_OBJECT_0
    );
}

#[tokio::test]
async fn timeout_and_abandonment_close_the_tree_without_detached_tasks() {
    for abort in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        tree(dir.path());
        let (_ctl, cancel) = watch::channel(false);
        let operation = tokio::spawn(run_owned(
            fixture(dir.path()),
            Duration::from_secs(5),
            cancel,
        ));
        let child = hold_live_descendant_after_root_exit(dir.path()).await;
        if abort {
            operation.abort();
            assert!(operation.await.unwrap_err().is_cancelled());
        } else {
            let result = operation.await.unwrap().unwrap_err();
            assert_eq!(result, "Windows executable timed out after 5000 ms.");
        }
        assert_eq!(
            unsafe { WaitForSingleObject(child.as_raw_handle(), 1000) },
            WAIT_OBJECT_0
        );
    }
}
