use super::super::{
    prepare, Outcome, Recipe, Review, ReviewState, ReviewedTarget, Route, ENVS, MPI_NAME, NAME,
    STACK, STORE,
};
use super::*;
use std::{
    cell::{Cell, RefCell},
    io::Cursor,
};

#[test]
fn wheel_pin_belongs_to_exact_supported_abi_and_has_no_mutable_resolution() {
    for version in ["3.12", "3.13"] {
        let pin = wheel(version).unwrap();
        assert!(pin
            .url
            .starts_with("https://files.pythonhosted.org/packages/"));
        assert!(pin.url.ends_with(pin.file));
        assert_eq!(pin.files.lines().count(), 55);
        assert_eq!(pin.hash.len(), 64);
        assert!(pin.size < 2_000_000);
    }
    assert!(wheel("3.11").is_none());
    assert!(wheel("3.13t").is_none());
}
#[test]
fn malformed_wheel_body_never_passes_and_stop_polls_before_opening() {
    let home = tempfile::tempdir().unwrap();
    let dir = Directory::open(home.path(), home.path().to_owned()).unwrap();
    let pin = wheel("3.12").unwrap();
    assert_eq!(
        download(&dir, pin, &|_| panic!("canceled download"), &|| true),
        Err(Error::Stopped)
    );
    assert!(!home.path().join(pin.file).exists());
    assert_eq!(
        download(
            &dir,
            pin,
            &|_| Ok(Box::new(Cursor::new(vec![0u8; pin.size as usize]))),
            &|| false
        ),
        Err(Error::PackageIntegrity)
    );
}

#[test]
#[ignore = "uses independently checksum-verified local wheel and QA interpreter/system-MPI library; no product host qualification"]
fn real_pinned_mpi_wheel_install_and_no_replace_with_verified_abi() {
    let prefix = PathBuf::from(
        std::env::var_os("RUSTY_QA_MPI_PYTHON_PREFIX").expect("QA interpreter prefix"),
    );
    let exe = prefix.join("bin/python3.12");
    let pip = prefix.join("lib/python3.12/ensurepip/_bundled/pip-26.3-py3-none-any.whl");
    let selected = PathBuf::from("/usr/lib/x86_64-linux-gnu/libmpi.so.40.40.7");
    let digest = |p: &Path| {
        Sha256::digest(fs::read(p).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    assert_eq!(
        digest(&exe),
        "ffa91f4fb142089dcfe1b2b874ce8641ef1a6f55c2505b8a81ca687ed7b8e796"
    );
    assert_eq!(
        digest(&pip),
        "1135545b8402276b7da621262ed820e7ae7421b44995203425f57052f0832585"
    );
    assert_eq!(
        digest(&selected),
        "dcca32f78fe6bda5ab10ca9019a3129e1869ffe6bb7a6f5461207563d2cea446"
    );
    let pin = wheel("3.12").unwrap();
    let file = PathBuf::from(std::env::var_os("RUSTY_QA_MPI_WHEEL_DIR").unwrap()).join(pin.file);
    let bytes = fs::read(file).unwrap();
    assert_eq!(
        Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
        pin.hash
    );
    assert_eq!(bytes.len() as u64, pin.size);
    let home = tempfile::tempdir().unwrap();
    let envs = home.path().join(STACK).join(ENVS);
    fs::create_dir_all(envs.join(NAME)).unwrap();
    fs::write(envs.join(NAME).join("keep"), b"preserve").unwrap();
    let global = home.path().join(STACK).join("global");
    fs::create_dir(&global).unwrap();
    fs::write(global.join("keep"), b"default").unwrap();
    let pending = || ReviewedTarget {
        facts: Review {
            state: ReviewState::CanPrepare,
            destination: Recipe::Mpi4py.destination(),
            python_version: Some("3.12"),
        },
        route: Route::open(home.path()).unwrap(),
        runtime: Some(python::Python::fixture(exe.clone())),
        recipe: Recipe::Mpi4py,
        mpi: Some(SystemMpi {
            path: selected.clone(),
            stamp: python::stamp(&fs::metadata(&selected).unwrap()),
            abi: "openmpi",
            fixture: true,
        }),
    };
    let logs = RefCell::new(Vec::new());
    let cancel = Cell::new(false);
    let source = |_: Wheel| Ok(Box::new(Cursor::new(bytes.clone())) as Box<dyn Read>);
    let result = prepare(
        home.path(),
        pending(),
        &|| cancel.get(),
        &|stage| {
            logs.borrow_mut().push(stage);
            if stage == Progress::InstallingComponent {
                cancel.set(true);
            }
        },
        &source,
    );
    assert_eq!(
        result,
        Err(Error::Stopped),
        "stop during actual owned stage"
    );
    assert!(!envs.join(MPI_NAME).exists());
    assert_eq!(
        fs::read_dir(home.path().join(STACK).join(STORE))
            .unwrap()
            .count(),
        0
    );
    cancel.set(false);
    // Each callback owns only deliberately disposable staged files; no
    // foreign installer or script is executed. A staged link to the other
    // env must not lead pip into it or permit publication.
    let external = home.path().join("unrelated-site");
    fs::create_dir(&external).unwrap();
    fs::write(external.join("sentinel"), b"unchanged").unwrap();
    for kind in [
        "site-link",
        "exe-link",
        "extra-file",
        "late-site-link",
        "download-extra",
        "seed-extra",
    ] {
        let result = prepare(
            home.path(),
            pending(),
            &|| false,
            &|stage| {
                let at = match kind {
                    "late-site-link" => Progress::Publishing,
                    "download-extra" => Progress::DownloadingComponent,
                    "seed-extra" => Progress::SeedingPip,
                    _ => Progress::InstallingComponent,
                };
                if stage != at {
                    return;
                }
                let staged = fs::read_dir(home.path().join(STACK).join(STORE))
                    .unwrap()
                    .next()
                    .unwrap()
                    .unwrap()
                    .path();
                let site = staged.join("lib/python3.12/site-packages");
                match kind {
                    "site-link" | "late-site-link" => {
                        let moved = staged.join("moved-site");
                        fs::rename(&site, &moved).unwrap();
                        let target = if kind == "site-link" {
                            external.clone()
                        } else {
                            moved
                        };
                        std::os::unix::fs::symlink(target, &site).unwrap();
                    }
                    "exe-link" => {
                        let exe = staged.join("bin/python");
                        fs::rename(&exe, staged.join("old-python")).unwrap();
                        std::os::unix::fs::symlink(
                            exe.parent().unwrap().join("missing-inert"),
                            exe,
                        )
                        .unwrap();
                    }
                    "extra-file" | "download-extra" | "seed-extra" => {
                        fs::write(site.join("unreviewed.pth"), b"# inert test record").unwrap()
                    }
                    _ => unreachable!(),
                }
            },
            &source,
        );
        assert!(
            matches!(
                result,
                Err(Error::Stale | Error::PackageIntegrity | Error::PythonFailed)
            ),
            "{kind} {result:?}"
        );
        assert!(!envs.join(MPI_NAME).exists(), "{kind}");
        assert_eq!(fs::read(external.join("sentinel")).unwrap(), b"unchanged");
        assert_eq!(fs::read_dir(&external).unwrap().count(), 1, "{kind}");
        assert_eq!(
            fs::read_dir(home.path().join(STACK).join(STORE))
                .unwrap()
                .count(),
            0,
            "{kind}"
        );
    }
    logs.borrow_mut().clear();
    let result = prepare(
        home.path(),
        pending(),
        &|| false,
        &|stage| logs.borrow_mut().push(stage),
        &source,
    );
    assert!(
        matches!(
            result,
            Ok(Outcome::Prepared | Outcome::PreparedWithDiagnostics)
        ),
        "stage sequence {:?}, result {result:?}",
        logs.borrow()
    );
    eprintln!("actual MPI preparation outcome {result:?}");
    assert_eq!(
        logs.into_inner(),
        [
            Progress::CreatingEnvironment,
            Progress::SeedingPip,
            Progress::Verifying,
            Progress::DownloadingComponent,
            Progress::InstallingComponent,
            Progress::VerifyingComponent,
            Progress::Publishing
        ]
    );
    assert_eq!(fs::read(envs.join(NAME).join("keep")).unwrap(), b"preserve");
    assert_eq!(fs::read(global.join("keep")).unwrap(), b"default");
    let alias = envs.join(MPI_NAME);
    assert!(alias.join("bin/python").is_file());
    assert!(alias
        .join("lib/python3.12/site-packages/mpi4py/MPI.openmpi.cpython-312-x86_64-linux-gnu.so")
        .is_file());
    assert!(!alias.join(pin.file).exists());
    let conventional=std::process::Command::new(alias.join("bin/python"))
        .env_clear().env("HOME",home.path())
        .args(["-I","-B","-c","import mpi4py; mpi4py.rc.initialize=False; mpi4py.rc.finalize=False; from mpi4py import MPI; assert mpi4py.__version__=='4.1.2' and MPI.Get_version()[0]>=2 and not MPI.Is_initialized(); print('normal-alias-abi-v1')"])
        .output().unwrap();
    assert!(conventional.status.success(), "{:?}", conventional.stderr);
    assert!(conventional.stdout.ends_with(b"normal-alias-abi-v1\n"));
    assert_eq!(
        super::super::review_for_recipe(home.path(), Recipe::Mpi4py, &|| false)
            .unwrap()
            .facts()
            .state,
        ReviewState::PreviouslyPrepared
    );
    assert_eq!(
        prepare(home.path(), pending(), &|| false, &|_| {}, &source),
        Err(Error::Stale)
    );
    let json = serde_json::to_value(super::super::scan_core_components(home.path())).unwrap();
    assert_eq!(json["mpiWorkspace"]["packages"][2]["version"], "4.1.2");
}

#[test]
#[ignore = "ordinary direct HTTPS to one public pinned wheel; no product host mutation"]
fn production_direct_pinned_wheel_fetch() {
    let dir = tempfile::tempdir().unwrap();
    let stage = Directory::open(dir.path(), dir.path().to_owned()).unwrap();
    let pin = wheel("3.12").unwrap();
    assert_eq!(download(&stage, pin, &open_pinned, &|| false), Ok(()));
}
