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
