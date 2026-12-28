use super::*;
#[test]
fn gpg_status_exact_fingerprint_not_good_text() {
    let f = &pins().unwrap().amd_key_fingerprint;
    assert!(status_accepts(
        format!("[GNUPG:] GOODSIG something\n[GNUPG:] VALIDSIG {f} other\n").as_bytes(),
        f
    ));
    for s in [
        format!("VALIDSIG {f}"),
        format!("[GNUPG:] GOODSIG {f}"),
        format!("[GNUPG:] VALIDSIG {f}\n[GNUPG:] VALIDSIG {f}"),
        format!("[GNUPG:] VALIDSIG {f}\n[GNUPG:] EXPKEYSIG other"),
    ] {
        assert!(!status_accepts(s.as_bytes(), f));
    }
}
#[test]
fn apt_argv_narrow_and_no_shell() {
    let mut c = Command::new("/usr/bin/apt-get");
    apt_args(&mut c, &expected(&pins().unwrap()).unwrap());
    let args: Vec<_> = c.get_args().map(|s| s.to_str().unwrap()).collect();
    assert_eq!(
        args[0..3],
        ["--simulate", "--no-remove", "--no-install-recommends"]
    );
    assert_eq!(args.iter().filter(|s| s.contains(":amd64=")).count(), 11);
    assert!(!args.contains(&"--allow-downgrades"));
    assert!(!args.contains(&"--allow-unauthenticated"));
    let mut native = Command::new("/usr/bin/apt-get");
    native_apt_options(&mut native);
    let native: Vec<_> = native.get_args().map(|s| s.to_str().unwrap()).collect();
    for flag in [
        "Dir::Cache::pkgcache=",
        "Dir::Cache::srcpkgcache=",
        "Debug::NoLocking=true",
        "Dir::State::status=/var/lib/dpkg/status",
        "RootDir=/",
        "Dir=/",
        "APT::Architecture=amd64",
    ] {
        assert!(native.contains(&flag));
    }
}
#[test]
fn actual_bounded_process_and_cancellation() {
    let cancel = AtomicBool::new(false);
    let mut c = Command::new("/usr/bin/printf");
    c.arg("bounded");
    let r = run(
        &mut c,
        1024,
        Duration::from_secs(2),
        &cancel,
        ReviewState::ResolverUnavailable,
    )
    .unwrap();
    assert_eq!(&r.stdout, b"bounded");
    let mut big = Command::new("/usr/bin/printf");
    big.arg("0123456789");
    assert!(run(
        &mut big,
        3,
        Duration::from_secs(2),
        &cancel,
        ReviewState::ResolverUnavailable
    )
    .is_err());
    let mut c = Command::new("/usr/bin/sleep");
    c.arg("5");
    let started = Instant::now();
    assert!(run(
        &mut c,
        1024,
        Duration::from_millis(50),
        &cancel,
        ReviewState::ResolverUnavailable
    )
    .is_err());
    assert!(started.elapsed() < Duration::from_secs(2));
}
#[test]
#[ignore = "requires exact three small actual public vendor fixture files; no installation"]
fn actual_signed_amd_catalog_and_mutations() {
    let dir = std::env::var_os("RUSTY_ROCM_METADATA_FIXTURE").expect("fixture");
    let dir = Path::new(&dir);
    let key = fs::read(dir.join("rocm.gpg.key")).unwrap();
    let sig = fs::read(dir.join("InRelease")).unwrap();
    let index = fs::read(dir.join("Packages.gz")).unwrap();
    let p = pins().unwrap();
    let cancel = AtomicBool::new(false);
    // Test-only absolute actual GPG verifier on the provided fixture. Production
    // requires root-owned trusted GPG on admitted Noble; this host is not admitted.
    let verify =
        |k: &[u8], s: &[u8], f: &str| signature(Path::new("/usr/bin/gpg"), k, s, f, &cancel);
    let catalog = authenticate_with(&p, &key, &sig, &index, verify).unwrap();
    assert_eq!(catalog.pins.len(), 11);
    let mut changed = sig.clone();
    let marker = b"Suite: noble";
    let offset = changed
        .windows(marker.len())
        .position(|w| w == marker)
        .unwrap();
    changed[offset + 7] = b'x';
    assert_eq!(
        authenticate_with(&p, &key, &changed, &index, verify),
        Err(ReviewState::CatalogRejected)
    );
    let mut wrong = index.clone();
    wrong[10] ^= 1;
    assert_eq!(
        authenticate_with(&p, &key, &sig, &wrong, verify),
        Err(ReviewState::CatalogRejected)
    );
    let mut wrong = key.clone();
    wrong[10] ^= 1;
    assert_eq!(
        authenticate_with(&p, &wrong, &sig, &index, verify),
        Err(ReviewState::CatalogRejected)
    );
}
#[test]
#[ignore = "actual disposable read-only host inventory probe, no host eligibility or installer claim"]
fn actual_dpkg_inventory_on_current_host() {
    let mut c = Command::new("/usr/bin/dpkg-query");
    c.args([
        "-W",
        "-f=${binary:Package}\\t${Architecture}\\t${Version}\\t${db:Status-Abbrev}\\n",
    ]);
    let r = run(
        &mut c,
        DPKG_LIMIT,
        Duration::from_secs(10),
        &AtomicBool::new(false),
        ReviewState::InventoryUnavailable,
    )
    .unwrap();
    let result = inventory(&String::from_utf8(r.stdout).unwrap());
    if !Path::new("/var/lib/dpkg/status").is_file() {
        // This managed host has no package state. Zero output is not absence.
        assert!(matches!(result, Err(ReviewState::InventoryUnavailable)));
    } else {
        let rows = result.expect("existing real dpkg database");
        assert!(!rows.is_empty());
        assert!(rows.iter().any(|i| i.name == "dpkg" && i.exact_state));
    }
}

fn fixture_args(c: &mut Command, dir: &Path) {
    read_only_apt_options(c);
    for (key, value) in [
        ("Dir::Etc::sourcelist", dir.join("sources.list")),
        ("Dir::Etc::sourceparts", dir.join("parts")),
        ("Dir::State::status", dir.join("status")),
        ("Dir::State::lists", dir.join("lists")),
        ("Dir::Cache", dir.join("cache")),
    ] {
        c.arg("-o").arg(format!("{key}={}", value.display()));
    }
    c.args([
        "-o",
        "APT::Architecture=amd64",
        "-o",
        "Acquire::Languages=none",
    ]);
}
fn fixture_status(names: &[&str]) -> String {
    names.iter().map(|n| format!("Package: {n}\nStatus: install ok installed\nPriority: optional\nSection: libs\nInstalled-Size: 1\nMaintainer: Fixture <fixture@invalid.example>\nArchitecture: amd64\nVersion: 99.0\nDescription: synthetic stock dependency\n\n")).collect()
}
#[test]
#[ignore = "actual stock dpkg/apt binary simulation against isolated synthetic stock status and authentic signed AMD index"]
fn actual_signed_index_and_stock_apt_resolver_fixture() {
    actual_apt_fixture(None);
}
fn actual_apt_fixture(pinned_body: Option<&Path>) {
    let dir = std::env::var_os("RUSTY_ROCM_METADATA_FIXTURE").expect("fixture");
    let source = Path::new(&dir);
    let key = fs::read(source.join("rocm.gpg.key")).unwrap();
    let sig = fs::read(source.join("InRelease")).unwrap();
    let index = fs::read(source.join("Packages.gz")).unwrap();
    let p = pins().unwrap();
    let cancel = AtomicBool::new(false);
    let catalog = authenticate_with(&p, &key, &sig, &index, |k, s, f| {
        signature(Path::new("/usr/bin/gpg"), k, s, f, &cancel)
    })
    .unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let dir = workspace.path();
    for name in ["lists", "cache", "parts"] {
        fs::create_dir(dir.join(name)).unwrap();
    }
    fs::write(dir.join("key.asc"), key).unwrap();
    fs::write(
        dir.join("sources.list"),
        format!(
            "deb [arch=amd64 signed-by={}] https://repo.radeon.com/rocm/apt/7.2.1 noble main\n",
            dir.join("key.asc").display()
        ),
    )
    .unwrap();
    let prefix = "repo.radeon.com_rocm_apt_7.2.1_dists_noble";
    let release_sha = digest(&sig);
    fs::write(dir.join("lists").join(format!("{prefix}_InRelease")), sig).unwrap();
    let mut clear = Vec::new();
    GzDecoder::new(&index[..]).read_to_end(&mut clear).unwrap();
    assert!(clear.len() <= INDEX_LIMIT);
    let list = dir
        .join("lists")
        .join(format!("{prefix}_main_binary-amd64_Packages"));
    fs::write(&list, &clear).unwrap();
    let stock = [
        "libtinfo-dev",
        "libzstd1",
        "zlib1g",
        "libc6",
        "libstdc++6",
        "libgcc-s1",
        "libnuma1",
        "libdrm-amdgpu1",
        "libelf1",
        "python3",
        "pciutils",
    ];
    let original = fixture_status(&stock);
    fs::write(dir.join("status"), &original).unwrap();
    let original_tree = fixture_tree(dir);
    let host_before = host_package_state();
    // Stock apt-config queried against this private override must be refused by
    // production's local system-status binding even though the fixture itself
    // is valid for a read-only test.
    let mut config = Command::new("/usr/bin/apt-config");
    fixture_args(&mut config, dir);
    config.args([
        "shell",
        "RUSTY_ROOT",
        "RootDir",
        "RUSTY_DIR",
        "Dir",
        "RUSTY_STATUS",
        "Dir::State::status/f",
        "RUSTY_ARCH",
        "APT::Architecture",
    ]);
    let observed = run(
        &mut config,
        4096,
        Duration::from_secs(10),
        &cancel,
        ReviewState::ResolverUnavailable,
    )
    .unwrap();
    assert!(!config_shell_matches(
        std::str::from_utf8(&observed.stdout).unwrap()
    ));
    let mut dpkg = Command::new("/usr/bin/dpkg-query");
    dpkg.arg("--admindir").arg(dir).args([
        "-W",
        "-f=${binary:Package}\\t${Architecture}\\t${Version}\\t${db:Status-Abbrev}\\n",
    ]);
    let actual = run(
        &mut dpkg,
        DPKG_LIMIT,
        Duration::from_secs(10),
        &cancel,
        ReviewState::InventoryUnavailable,
    )
    .unwrap();
    let installed = inventory(std::str::from_utf8(&actual.stdout).unwrap()).unwrap();
    assert_eq!(installed.len(), stock.len());
    let (rows, legacy) = compare(&catalog.pins, &installed);
    assert!(legacy.is_empty() && rows.iter().all(|r| r.existing == ExistingState::Missing));
    // Test-only apt reads independently verified cached metadata. The ordinary
    // OS package database/index and all body downloads are untouched.
    let mut apt = Command::new("/usr/bin/apt-get");
    fixture_args(&mut apt, dir);
    apt_args(&mut apt, &catalog.pins);
    let actual = run(
        &mut apt,
        APT_LIMIT,
        Duration::from_secs(20),
        &cancel,
        ReviewState::ResolverUnavailable,
    )
    .unwrap();
    let plan = transaction(
        std::str::from_utf8(&actual.stdout).unwrap(),
        &rows,
        &installed,
        &catalog.vendor_names,
    )
    .unwrap();
    assert_eq!(plan.amd.len(), 11);
    assert!(plan.additional.is_empty());
    let real = std::str::from_utf8(&actual.stdout).unwrap();
    for hostile in [
        real.replace("and 0 not upgraded.", "with 0 arbitrary words"),
        real.replace("and 0 not upgraded.", "and NaN not upgraded."),
        format!("{real}   Remv critical [1]\n"),
    ] {
        assert!(transaction(&hostile, &rows, &installed, &catalog.vendor_names).is_err());
    }
    // Verify actual apt-cache metadata, not the constructed argument list.
    for pin in &catalog.pins {
        let mut cache = Command::new("/usr/bin/apt-cache");
        fixture_args(&mut cache, dir);
        cache
            .arg("show")
            .arg(format!("{}:amd64={}", pin.name, pin.version));
        let actual = run(
            &mut cache,
            APT_LIMIT,
            Duration::from_secs(10),
            &cancel,
            ReviewState::LocalCatalogMismatch,
        )
        .unwrap();
        local_metadata(
            std::str::from_utf8(&actual.stdout).unwrap(),
            pin,
            &catalog.signed_rows[&pin.name],
        )
        .unwrap();
    }
    if let Some(body_path) = pinned_body {
        let checksum = held_status_digest(
            &dir.join("status"),
            &metadata_identity(&fs::symlink_metadata(dir.join("status")).unwrap()),
            &cancel,
        )
        .unwrap();
        assert_eq!(checksum, digest(original.as_bytes()));
        let expected =
            install_contract::prepare(&p, &catalog, &rows, &plan, &release_sha, &checksum, &None)
                .unwrap();
        assert_eq!(
            expected.matches_fresh_constraint(&expected.canonical_bytes().unwrap()),
            Ok(())
        );
        let name = "rocm-core-rpath7.2.1";
        let mut file = fs::File::open(body_path).unwrap();
        let witness = expected
            .verify_package_body(name, &mut file, &cancel)
            .unwrap();
        assert_eq!(witness.name(), name);
        assert_eq!(witness.bytes(), 29_140);
        assert_eq!(
            witness.sha256(),
            "d25ef0c49da9af08fb5b3d9c05ea16369a62ddb54428cdc3518c078474d45d1a"
        );
        let original = fs::read(body_path).unwrap();
        let mut changed = original.clone();
        changed[100] ^= 1;
        let mut extended = original.clone();
        extended.push(0);
        for data in [&changed[..], &original[..original.len() - 1], &extended[..]] {
            assert_eq!(
                expected.verify_package_body(name, data, &cancel),
                Err(ConstraintError::BodyMismatch)
            );
        }
        assert_eq!(
            expected.verify_package_body("not-a-reviewed-package", &original[..], &cancel),
            Err(ConstraintError::NotApprovedAddition)
        );
        cancel.store(true, Ordering::Release);
        assert_eq!(
            expected.verify_package_body(name, &original[..], &cancel),
            Err(ConstraintError::Canceled)
        );
        cancel.store(false, Ordering::Release);
        let other = install_contract::prepare(
            &p,
            &catalog,
            &rows,
            &plan,
            &release_sha,
            &"f".repeat(64),
            &None,
        )
        .unwrap();
        assert_eq!(
            other.matches_fresh_constraint(&expected.canonical_bytes().unwrap()),
            Err(ConstraintError::ChangedOrMalformed)
        );
        assert_eq!(fs::read(body_path).unwrap(), original);
        install_contract::actual_body_custody_fixture(&p, &catalog, &release_sha, body_path);
        eprintln!("actual pinned signed AMD body: {} bytes {} exact immutable review constraint digest {} (isolated read-only fixture, no lock or install)",witness.bytes(),witness.sha256(),expected.sha256().unwrap());
    }
    assert_eq!(fs::read_to_string(dir.join("status")).unwrap(), original);
    assert_eq!(fixture_tree(dir), original_tree);
    assert_eq!(host_package_state(), host_before);
    // Alter an actual cached signed-package record's relationship but keep
    // exact package SHA/filename/version/size. Actual apt-cache can expose this
    // stale/tampered record; it must not bind to the authenticated catalog.
    let pin = catalog
        .pins
        .iter()
        .find(|p| p.name == "hipblaslt-rpath7.2.1")
        .unwrap();
    let contents = std::str::from_utf8(&clear).unwrap();
    let mut changed = 0;
    let tampered = contents
        .split("\n\n")
        .map(|r| {
            if r.starts_with("Package: hipblaslt-rpath7.2.1\n") {
                let mut body = r.to_owned();
                let dep = body
                    .lines()
                    .find(|l| l.starts_with("Depends: "))
                    .unwrap()
                    .to_owned();
                body = body.replacen(&dep, "Depends: rocm-core-rpath7.2.1", 1);
                changed += 1;
                body
            } else {
                r.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    assert_eq!(changed, 1);
    fs::write(&list, tampered).unwrap();
    let mut cache = Command::new("/usr/bin/apt-cache");
    fixture_args(&mut cache, dir);
    cache
        .arg("show")
        .arg(format!("{}:amd64={}", pin.name, pin.version));
    let actual = run(
        &mut cache,
        APT_LIMIT,
        Duration::from_secs(10),
        &cancel,
        ReviewState::LocalCatalogMismatch,
    )
    .unwrap();
    let text = std::str::from_utf8(&actual.stdout).unwrap();
    assert!(matching_row(&records(text).unwrap()[0], pin));
    assert_eq!(
        local_metadata(text, pin, &catalog.signed_rows[&pin.name]),
        Err(ReviewState::LocalCatalogMismatch)
    );
    fs::write(&list, &clear).unwrap();
    assert_eq!(fixture_tree(dir), original_tree);
    // Missing necessary stock package: same signed AMD catalog no longer
    // establishes a complete transaction. No network or automatic substitution.
    fs::write(
        dir.join("status"),
        fixture_status(&stock[..stock.len() - 1]),
    )
    .unwrap();
    let negative_tree = fixture_tree(dir);
    let mut apt = Command::new("/usr/bin/apt-get");
    fixture_args(&mut apt, dir);
    apt_args(&mut apt, &catalog.pins);
    assert_eq!(
        run(
            &mut apt,
            APT_LIMIT,
            Duration::from_secs(20),
            &cancel,
            ReviewState::ResolverUnavailable
        )
        .err(),
        Some(ReviewState::ResolverUnavailable)
    );
    assert_eq!(fixture_tree(dir), negative_tree);
    assert_eq!(host_package_state(), host_before);
}

fn fixture_tree(root: &Path) -> BTreeMap<String, String> {
    fn visit(root: &Path, path: &Path, out: &mut BTreeMap<String, String>) {
        let m = fs::symlink_metadata(path).unwrap();
        let name = path
            .strip_prefix(root)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        if m.is_dir() {
            out.insert(name, "dir".into());
            for entry in fs::read_dir(path).unwrap() {
                visit(root, &entry.unwrap().path(), out)
            }
        } else {
            assert!(m.is_file());
            out.insert(name, digest(&fs::read(path).unwrap()));
        }
    }
    let mut out = BTreeMap::new();
    visit(root, root, &mut out);
    out
}
type HostFileStamp = (u64, u64, u64, i64, i64, i64, i64);
fn host_package_state() -> Vec<Option<HostFileStamp>> {
    [
        "/var/lib/dpkg",
        "/var/cache/apt",
        "/var/cache/apt/archives",
        "/var/lib/apt/lists",
        "/var/lib/dpkg/status",
        "/var/lib/dpkg/lock",
        "/var/lib/dpkg/lock-frontend",
        "/var/cache/apt/pkgcache.bin",
        "/var/cache/apt/srcpkgcache.bin",
        "/var/lib/apt/lists/lock",
    ]
    .iter()
    .map(|path| {
        fs::symlink_metadata(path).ok().map(|m| {
            (
                m.dev(),
                m.ino(),
                m.len(),
                m.mtime(),
                m.mtime_nsec(),
                m.ctime(),
                m.ctime_nsec(),
            )
        })
    })
    .collect()
}
#[test]
fn apt_config_only_exact_native_database_and_root() {
    let good = "RUSTY_DIR='/'\nRUSTY_STATUS='/var/lib/dpkg/status'\nRUSTY_ARCH='amd64'\n";
    assert!(config_shell_matches(good));
    assert!(config_shell_matches(&format!("RUSTY_ROOT='/'\n{good}")));
    for bad in [
        good.replace("/var/lib/dpkg/status", "/tmp/status"),
        good.replace("amd64", "arm64"),
        good.replace("RUSTY_DIR='/'", "RUSTY_DIR='/alternate'"),
        format!("RUSTY_ROOT='/another-root'\n{good}"),
        format!("{good}RUSTY_STATUS='/var/lib/dpkg/status'\n"),
        format!("{good}UNRELATED='surprise'\n"),
        good.replace("'/var/lib/dpkg/status'", "'/var/lib/dpkg/status'; evil"),
    ] {
        assert!(!config_shell_matches(&bad));
    }
}

#[test]
fn held_status_digest_rejects_inode_replacements_and_nonordinary_files() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("status");
    let body = b"Package: example\nStatus: install ok installed\n";
    fs::write(&path, body).unwrap();
    let initial = metadata_identity(&fs::symlink_metadata(&path).unwrap());
    let cancel = AtomicBool::new(false);
    assert_eq!(
        held_status_digest(&path, &initial, &cancel),
        Ok(digest(body))
    );
    fs::rename(&path, dir.path().join("original")).unwrap();
    fs::write(&path, body).unwrap();
    assert_eq!(
        held_status_digest(&path, &initial, &cancel),
        Err(ReviewState::SnapshotChanged)
    );
    let current = metadata_identity(&fs::symlink_metadata(&path).unwrap());
    let other = vec![b'X'; body.len()];
    fs::write(&path, &other).unwrap();
    // A same-inode, same-length rewrite can have identical timestamps on a
    // filesystem with coarse updates. Force a distinct observed modification
    // time so this metadata rejection case never depends on the clock tick.
    fs::File::open(&path)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH)
        .unwrap();
    let changed = metadata_identity(&fs::symlink_metadata(&path).unwrap());
    assert_eq!(changed.dev, current.dev);
    assert_eq!(changed.ino, current.ino);
    assert_eq!(changed.len, current.len);
    assert_ne!(changed.mtime, current.mtime);
    assert_eq!(
        held_status_digest(&path, &current, &cancel),
        Err(ReviewState::SnapshotChanged)
    );
    // A fresh exact identity must instead bind the new body, not reuse the
    // old digest even though the same inode and length were retained.
    assert_eq!(
        held_status_digest(&path, &changed, &cancel),
        Ok(digest(&other))
    );
    let before = digest(body);
    let after = held_status_digest(&path, &changed, &cancel).unwrap();
    assert_eq!(require_same_status_digest(&before, &before), Ok(()));
    // Deterministically exercise the content-bracketing control without
    // depending on whether this host coalesces the original timestamps.
    // The digest decision must reject distinct bytes even if a caller's
    // metadata checks have already succeeded.
    assert_eq!(
        require_same_status_digest(&before, &after),
        Err(ReviewState::SnapshotChanged)
    );
    fs::remove_file(&path).unwrap();
    symlink(dir.path().join("original"), &path).unwrap();
    assert_eq!(
        held_status_digest(&path, &initial, &cancel),
        Err(ReviewState::SnapshotChanged)
    );
    fs::remove_file(&path).unwrap();
    let name =
        std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str())).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    assert_eq!(
        held_status_digest(&path, &initial, &cancel),
        Err(ReviewState::SnapshotChanged)
    );
    fs::remove_file(&path).unwrap();
    fs::hard_link(dir.path().join("original"), &path).unwrap();
    let linked = metadata_identity(&fs::symlink_metadata(&path).unwrap());
    assert_eq!(
        held_status_digest(&path, &linked, &cancel),
        Err(ReviewState::InventoryUnavailable)
    );
    let mut oversized = initial;
    oversized.len = STATUS_DIGEST_LIMIT + 1;
    assert_eq!(
        held_status_digest(&path, &oversized, &cancel),
        Err(ReviewState::InventoryUnavailable)
    );
}
#[test]
#[ignore = "actual signed AMD catalog, isolated stock apt resolver and one exact official pinned body; no system install"]
fn actual_constraint_and_pinned_package_body() {
    let body = Path::new(&std::env::var_os("RUSTY_ROCM_PINNED_BODY").expect("body")).to_owned();
    actual_apt_fixture(Some(&body));
}
