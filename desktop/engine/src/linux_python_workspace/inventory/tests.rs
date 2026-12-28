use super::super::{content, target, NAME, PREPARED, VERIFIED};
use super::*;
use std::{
    ffi::CString,
    os::unix::{
        ffi::OsStrExt,
        fs::{symlink, PermissionsExt},
    },
};

fn environment(path: &Path) -> PathBuf {
    let sites = path.join("lib/python3.12/site-packages");
    fs::create_dir_all(&sites).unwrap();
    fs::write(
        path.join("pyvenv.cfg"),
        "home = /nothing-to-run\nversion = 3.12.8\n",
    )
    .unwrap();
    sites
}

fn record(sites: &Path, stem: &str, data: &str) -> PathBuf {
    let path = sites.join(format!("{stem}.dist-info"));
    fs::create_dir(&path).unwrap();
    let file = path.join("METADATA");
    fs::write(&file, data).unwrap();
    file
}

fn state<'a>(env: &'a Environment, id: &str) -> (&'a State, Option<&'a str>) {
    let package = env.packages.iter().find(|row| row.id == id).unwrap();
    (&package.evidence.state, package.evidence.version.as_deref())
}

#[test]
fn canonical_global_and_named_venv_files_are_distinct_offline_evidence() {
    let home = tempfile::tempdir().unwrap();
    let (global, workspace) = python_environments(home.path());
    assert_eq!(
        (global.state, workspace.state),
        (State::NotObserved, State::NotObserved)
    );
    assert!(
        !home.path().join(STACK).exists(),
        "checking may not create the stack"
    );
    let stack = home.path().join(STACK);
    let sites = environment(&stack.join("global"));
    let named = stack.join(ENVS).join(NAME);
    let named_sites = environment(&named);
    let path = record(
        &sites,
        "torch-2.13.0+rocm7.2",
        "Metadata-Version: 2.1\nName: torch\nVersion: 2.13.0+rocm7.2\n\nDescription.",
    );
    record(
        &sites,
        "pytorch_triton_rocm-3.7.0",
        "Name: pytorch-triton-rocm\r\nVersion: 3.7.0\r\n\r\n",
    );
    record(
        &named_sites,
        "mpi4py-4.1.2",
        "Name: mpi4py\nVersion: 4.1.2\n",
    );
    let bytes = fs::read(&path).unwrap();
    fs::write(
        sites.join("sitecustomize.py"),
        "raise RuntimeError('must not run')",
    )
    .unwrap();
    let (global, desktop) = python_environments(home.path());
    assert_eq!(
        (global.state, desktop.state),
        (State::Observed, State::Observed)
    );
    assert_eq!(
        state(&global, "pytorch"),
        (&State::Observed, Some("2.13.0+rocm7.2"))
    );
    assert_eq!(state(&global, "triton"), (&State::Observed, Some("3.7.0")));
    assert_eq!(state(&global, "mpi4py"), (&State::NotObserved, None));
    assert_eq!(state(&desktop, "mpi4py"), (&State::Observed, Some("4.1.2")));
    assert_eq!(state(&desktop, "pytorch"), (&State::NotObserved, None));
    assert_eq!(fs::read(path).unwrap(), bytes);
    let wire = serde_json::to_value(scan_core_components(home.path())).unwrap();
    assert_eq!(
        wire["managedDefault"]["packages"][0]["version"],
        "2.13.0+rocm7.2"
    );
    assert_eq!(wire["desktopWorkspace"]["packages"][2]["id"], "mpi4py");
    assert!(!wire.to_string().contains(home.path().to_str().unwrap()));
}

#[test]
fn exact_desktop_generation_only_and_missing_anchor_does_not_hide_global() {
    let home = tempfile::tempdir().unwrap();
    let stack = home.path().join(STACK);
    let sites = environment(&stack.join("global"));
    record(&sites, "torch-2.2", "Name: torch\nVersion: 2.2\n");
    let envs = stack.join(ENVS);
    fs::create_dir(&envs).unwrap();
    let external = tempfile::tempdir().unwrap();
    let outside = environment(external.path());
    record(&outside, "torch-9.9", "Name: torch\nVersion: 9.9\n");
    symlink(external.path(), envs.join(NAME)).unwrap();
    let (global, desktop) = python_environments(home.path());
    assert_eq!(desktop.state, State::Unverified);
    assert_eq!(state(&global, "pytorch"), (&State::Observed, Some("2.2")));
    fs::remove_file(envs.join(NAME)).unwrap();

    let generation = format!("workspace-{}", "a".repeat(32));
    let dir = stack.join(STORE).join(&generation);
    let sites = environment(&dir);
    record(
        &sites,
        "deepspeed-0.19.7",
        "Name: deepspeed\nVersion: 0.19.7\n",
    );
    symlink(target(&generation), envs.join(NAME)).unwrap();
    assert_eq!(python_environments(home.path()).1.state, State::Unverified);
    let opened = Directory::open(&dir, dir.clone()).unwrap();
    for name in [PREPARED, VERIFIED] {
        let path = dir.join(name);
        fs::write(&path, content(&opened, "3.12")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    }
    let (_, desktop) = python_environments(home.path());
    assert_eq!(
        state(&desktop, "deepspeed"),
        (&State::Observed, Some("0.19.7"))
    );
    assert!(envs.join(NAME).is_symlink());
    let verified = dir.join(VERIFIED);
    fs::remove_file(&verified).unwrap();
    symlink(dir.join(PREPARED), &verified).unwrap();
    assert_eq!(python_environments(home.path()).1.state, State::Unverified);
    fs::remove_file(&verified).unwrap();
    let fifo = CString::new(verified.as_os_str().as_bytes()).unwrap();
    // SAFETY: owned temporary path and live null-terminated pointer.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    assert_eq!(python_environments(home.path()).1.state, State::Unverified);
}

#[test]
fn malformed_conflicting_linked_large_and_nonregular_records_fail_closed() {
    let home = tempfile::tempdir().unwrap();
    let global = home.path().join(STACK).join("global");
    let sites = environment(&global);
    let other = record(&sites, "torch-1.2", "Name: impostor\nVersion: 1.2\n");
    record(
        &sites,
        "onnxruntime_migraphx-1.27.1",
        "Name: onnxruntime-migraphx\nVersion: 1.27.1\n",
    );
    record(
        &sites,
        "onnxruntime-1.25",
        "Name: onnxruntime\nVersion: 1.25\n",
    );
    let foo = record(&sites, "mpi4py-4.1", "");
    fs::remove_file(&foo).unwrap();
    symlink(&other, &foo).unwrap();
    let foo = record(&sites, "triton-3.7", "");
    fs::remove_file(&foo).unwrap();
    let fifo = CString::new(foo.as_os_str().as_bytes()).unwrap();
    // SAFETY: the pointer is alive; the test owns this temporary pathname.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    let foo = record(&sites, "deepspeed-0.19", "");
    fs::write(foo, vec![b'a'; MAX_METADATA as usize + 1]).unwrap();
    let (env, _) = python_environments(home.path());
    assert_eq!(env.state, State::Observed);
    for (name, _) in PACKAGES {
        assert_eq!(state(&env, name), (&State::Unverified, None), "{name}");
    }
}

#[test]
fn refuses_unsafe_layout_and_bounded_walk_never_reports_false_absence() {
    let home = tempfile::tempdir().unwrap();
    let global = home.path().join(STACK).join("global");
    let sites = environment(&global);
    for i in 0..=MAX_DIRECTORY_ENTRIES {
        fs::write(sites.join(i.to_string()), "").unwrap();
    }
    assert_eq!(python_environments(home.path()).0.state, State::Unverified);
    fs::remove_dir_all(&sites).unwrap();
    symlink(home.path(), &sites).unwrap();
    assert_eq!(python_environments(home.path()).0.state, State::Unverified);
    assert_eq!(
        python_minor("version = 3.12.1\nversion_info = 3.13.1"),
        None
    );
    assert_eq!(
        python_minor("version_info = 3.13.5\nimplementation = CPython"),
        Some(13)
    );
    assert_eq!(
        python_minor("version_info = 3.13.5\nimplementation = PyPy"),
        None
    );
}

#[test]
fn rocm_only_accepts_fixed_root_alias_names_and_metadata_versions() {
    for allowed in ["rocm-7.2.1", "/opt/rocm-10.2.0"] {
        assert!(rocm_alias(Path::new(allowed)).is_some());
    }
    for refused in [
        "/home/user/rocm-7.2.1",
        "../rocm-7.2.1",
        "rocm-ssh",
        "/opt/elsewhere/rocm-7.2.1",
    ] {
        assert_eq!(rocm_alias(Path::new(refused)), None);
    }
    assert!(version_text("7.2.1-20261201"));
    assert!(!version_text("7.2.1\nnot a version"));
    assert!(!version_text("7.2.1<script>"));
}

#[test]
#[ignore = "requires a local supported system CPython stdlib venv"]
fn actual_cpython_venv_layout_can_be_inspected_without_importing_packages() {
    let home = tempfile::tempdir().unwrap();
    let stack = home.path().join(STACK);
    fs::create_dir(&stack).unwrap();
    let global = stack.join("global");
    let (python, lib) = [
        ("/usr/bin/python3.13", "lib/python3.13/site-packages"),
        ("/usr/bin/python3.12", "lib/python3.12/site-packages"),
    ]
    .into_iter()
    .find(|(path, _)| Path::new(path).is_file())
    .expect("supported local CPython");
    let output = std::process::Command::new(python)
        .env_clear()
        .current_dir(home.path())
        .args(["-I", "-m", "venv", "--without-pip"])
        .arg(&global)
        .output()
        .expect("run the isolated test venv creation");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        state(&python_environments(home.path()).0, "mpi4py"),
        (&State::NotObserved, None)
    );
    let sites = global.join(lib);
    let meta = record(&sites, "mpi4py-4.1.2", "Name: mpi4py\nVersion: 4.1.2\n");
    let before = fs::read(meta).unwrap();
    // Metadata is the fixture, not an actual mpi4py package. The production
    // scanner must not need Python import, a compiled wheel, or MPI to read it.
    let (evidence, _) = python_environments(home.path());
    assert_eq!(
        state(&evidence, "mpi4py"),
        (&State::Observed, Some("4.1.2"))
    );
    assert_eq!(before, b"Name: mpi4py\nVersion: 4.1.2\n");
}

#[test]
fn published_triton_rocm_distribution_counts_as_metadata_not_runtime_readiness() {
    let home = tempfile::tempdir().unwrap();
    let sites = environment(&home.path().join(STACK).join("global"));
    record(
        &sites,
        "triton_rocm-3.8.0",
        "Name: triton-rocm\nVersion: 3.8.0\n",
    );
    assert_eq!(
        state(&python_environments(home.path()).0, "triton"),
        (&State::Observed, Some("3.8.0"))
    );
    let wire = serde_json::to_value(scan_core_components(home.path())).unwrap();
    assert_eq!(wire["frameworkReview"]["catalogTriton"], "3.7.0");
    assert_eq!(
        wire["frameworkReview"]["candidates"][0]["runtimeVerified"],
        false
    );
    assert_eq!(
        wire["frameworkReview"]["candidates"][0]["installAvailable"],
        false
    );
    // A second recognized representation remains ambiguous; never prefer
    // the newer/AMD-named one or infer that either is suitable.
    record(&sites, "triton-3.7.0", "Name: triton\nVersion: 3.7.0\n");
    assert_eq!(
        state(&python_environments(home.path()).0, "triton"),
        (&State::Unverified, None)
    );
}

fn sdk_inventory(home: &Path) -> [UserSpaceSdk; SDK_RELEASES.len()] {
    python_environments_for_all(home).3
}

#[test]
fn fixed_cli_sdk_slots_read_actual_rocm_distribution_metadata_only() {
    let home = tempfile::tempdir().unwrap();
    let unprepared = sdk_inventory(home.path());
    assert!(unprepared
        .iter()
        .all(|row| row.evidence.state == State::NotObserved));
    assert!(!home.path().join(STACK).exists());
    let root = home.path().join(STACK).join("rocm");
    let slots = [
        (THEROCK_STABLE_RELEASE, "7.14.0"),
        (THEROCK_LATEST_RELEASE, "7.14.1+local.1"),
        (THEROCK_PREVIEW_RELEASE, "10.1.1"),
    ];
    for (release, actual) in slots {
        let dir = root.join(release);
        let sites = environment(&dir);
        fs::write(dir.join("pyvenv.cfg"), "home = /nothing-to-run\nimplementation = CPython\nversion_info = 3.12.8\nuv = 0.11.0\n").unwrap();
        // Deliberately do not create a bin/python executable. The observed
        // package record is a filesystem fact, not executable readiness.
        fs::write(
            sites.join("sitecustomize.py"),
            "raise RuntimeError('must not run')",
        )
        .unwrap();
        let data = format!(
            "Metadata-Version: 2.4\nName: rocm\nVersion: {actual}\n\nDescription not exposed."
        );
        let path = record(&sites, &format!("rocm-{actual}"), &data);
        assert_eq!(fs::read_to_string(path).unwrap(), data);
    }
    // Never read or enumerate unlisted SDK generations, even an apparent
    // valid distribution record or a link to an unrelated directory.
    let extra = environment(&root.join("9.99.99"));
    record(&extra, "rocm-9.99.99", "Name: rocm\nVersion: 9.99.99\n");
    symlink(home.path(), root.join("arbitrary-link")).unwrap();
    let rows = sdk_inventory(home.path());
    assert_eq!(
        rows.map(|row| (
            row.slot,
            row.release,
            row.evidence.state,
            row.evidence.version
        )),
        [
            (
                SdkSlot::Stable,
                THEROCK_STABLE_RELEASE,
                State::Observed,
                Some("7.14.0".into())
            ),
            (
                SdkSlot::Latest,
                THEROCK_LATEST_RELEASE,
                State::Observed,
                Some("7.14.1+local.1".into())
            ),
            (
                SdkSlot::Preview,
                THEROCK_PREVIEW_RELEASE,
                State::Observed,
                Some("10.1.1".into())
            ),
        ]
    );
    let wire = serde_json::to_value(scan_core_components(home.path())).unwrap();
    assert_eq!(
        wire["rocmUserSpace"][1],
        serde_json::json!({"slot":"latest","release":"7.14.1","state":"observed","version":"7.14.1+local.1"})
    );
    let wire = wire.to_string();
    assert!(!wire.contains("9.99.99"));
    assert!(!wire.contains("Description not exposed"));
    assert!(!wire.contains(home.path().to_str().unwrap()));
}

#[test]
fn sdk_missing_metadata_is_distinct_from_malformed_and_conflicting_records() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path().join(STACK).join("rocm");
    let stable = environment(&root.join(THEROCK_STABLE_RELEASE));
    record(
        &stable,
        "rocm_core-7.14.0",
        "Name: rocm-core\nVersion: 7.14.0\n",
    );
    let latest = environment(&root.join(THEROCK_LATEST_RELEASE));
    record(&latest, "rocm-7.14.1", "Name: rocm\nVersion: 7.14.0\n");
    let preview = environment(&root.join(THEROCK_PREVIEW_RELEASE));
    record(&preview, "rocm-10.1.0", "Name: rocm\nVersion: 10.1.0\n");
    record(&preview, "ROCM-10.1.1", "Name: ROCM\nVersion: 10.1.1\n");
    let rows = sdk_inventory(home.path());
    assert_eq!(
        rows.map(|row| row.evidence.state),
        [State::NotObserved, State::Unverified, State::Unverified]
    );
    for row in sdk_inventory(home.path()) {
        assert!(row.evidence.version.is_none());
    }
    fs::write(
        root.join(THEROCK_STABLE_RELEASE).join("pyvenv.cfg"),
        "implementation = PyPy\nversion_info = 3.12.3\n",
    )
    .unwrap();
    assert_eq!(
        sdk_inventory(home.path())[0].evidence.state,
        State::Unverified
    );
}

#[test]
fn sdk_keeps_existing_uv_hardlink_compatibility_but_refuses_links_and_unsafe_entries() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path().join(STACK).join("rocm");
    let stable = environment(&root.join(THEROCK_STABLE_RELEASE));
    let data = "Name: rocm\nVersion: 7.14.0\n";
    let meta = record(&stable, "rocm-7.14.0", data);
    let cache = home.path().join("inert-uv-cache-record");
    fs::hard_link(&meta, &cache).unwrap();
    assert_eq!(
        sdk_inventory(home.path())[0].evidence.state,
        State::Observed
    );
    assert_eq!(fs::read_to_string(&cache).unwrap(), data);
    let outside = tempfile::tempdir().unwrap();
    let external = environment(outside.path());
    record(&external, "rocm-7.14.1", "Name: rocm\nVersion: 7.14.1\n");
    symlink(outside.path(), root.join(THEROCK_LATEST_RELEASE)).unwrap();
    let preview = environment(&root.join(THEROCK_PREVIEW_RELEASE));
    let path = record(&preview, "rocm-10.1.0", "");
    fs::remove_file(&path).unwrap();
    symlink(&meta, &path).unwrap();
    assert_eq!(
        sdk_inventory(home.path()).map(|row| row.evidence.state),
        [State::Observed, State::Unverified, State::Unverified]
    );
    fs::remove_file(&path).unwrap();
    let fifo = CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: owned temporary fixture path and live NUL-terminated pointer.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    assert_eq!(
        sdk_inventory(home.path())[2].evidence.state,
        State::Unverified
    );
    fs::remove_file(&path).unwrap();
    fs::write(&path, vec![b'x'; MAX_METADATA as usize + 1]).unwrap();
    assert_eq!(
        sdk_inventory(home.path())[2].evidence.state,
        State::Unverified
    );
    fs::set_permissions(&meta, fs::Permissions::from_mode(0o666)).unwrap();
    assert_eq!(
        sdk_inventory(home.path())[0].evidence.state,
        State::Unverified
    );
    fs::rename(&root, root.with_file_name("rocm-real")).unwrap();
    symlink(root.with_file_name("rocm-real"), &root).unwrap();
    assert!(sdk_inventory(home.path())
        .iter()
        .all(|row| row.evidence.state == State::Unverified));
}

#[test]
fn sdk_bounded_walk_and_layout_refusal_never_report_false_absence() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path().join(STACK).join("rocm");
    let stable = environment(&root.join(THEROCK_STABLE_RELEASE));
    for i in 0..=MAX_DIRECTORY_ENTRIES {
        fs::write(stable.join(i.to_string()), "").unwrap();
    }
    assert_eq!(
        sdk_inventory(home.path())[0].evidence.state,
        State::Unverified
    );
    fs::remove_dir_all(&stable).unwrap();
    symlink(home.path(), &stable).unwrap();
    assert_eq!(
        sdk_inventory(home.path())[0].evidence.state,
        State::Unverified
    );
    let latest = environment(&root.join(THEROCK_LATEST_RELEASE));
    fs::set_permissions(
        root.join(THEROCK_LATEST_RELEASE),
        fs::Permissions::from_mode(0o777),
    )
    .unwrap();
    record(&latest, "rocm-7.14.1", "Name: rocm\nVersion: 7.14.1\n");
    assert_eq!(
        sdk_inventory(home.path())[1].evidence.state,
        State::Unverified
    );
    assert_eq!(
        sdk_inventory(home.path())[2].evidence.state,
        State::NotObserved
    );
}
