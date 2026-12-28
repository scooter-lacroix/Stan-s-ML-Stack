use super::*;
fn plan() -> Vec<PinnedPackage> {
    expected(&pins().unwrap()).unwrap()
}
fn rows() -> Vec<PackageReview> {
    plan()
        .into_iter()
        .map(|p| PackageReview {
            pin: p,
            existing: ExistingState::Missing,
            observed: Vec::new(),
        })
        .collect()
}
fn simulated(rows: &[PackageReview], stock: bool) -> String {
    let count = rows
        .iter()
        .filter(|r| r.existing == ExistingState::Missing)
        .count()
        + usize::from(stock);
    let mut out=format!("Reading package lists... Done\n0 upgraded, {count} newly installed, 0 to remove and 0 not upgraded.\n");
    for row in rows.iter().filter(|r| r.existing == ExistingState::Missing) {
        out.push_str(&format!(
            "Inst {} ({} repo.radeon.com [amd64])\nConf {} ({} repo.radeon.com [amd64])\n",
            row.pin.name, row.pin.version, row.pin.name, row.pin.version
        ));
    }
    if stock {
        out.push_str("Inst libexample (2.1 Ubuntu:24.04/noble [amd64])\nConf libexample (2.1 Ubuntu:24.04/noble [amd64])\n");
    }
    out
}
#[test]
fn immutable_pins_and_scope() {
    let p = plan();
    assert_eq!(p.len(), 11);
    assert_eq!(
        p.iter().map(|p| p.download_bytes).sum::<u64>(),
        2_598_492_624
    );
    assert_eq!(p.iter().map(|p| p.installed_kib).sum::<u64>(), 7_904_001);
    assert!(p
        .iter()
        .all(|p| p.name.ends_with("-rpath7.2.1") && p.version.ends_with(".70201-81~24.04")));
    assert!(!Review::new().installation_authorized);
}
#[test]
fn only_noble_native_not_wsl_or_ambiguous_os() {
    assert!(noble("ID=ubuntu\nVERSION_ID=\"24.04\"\n", "6.8.0-generic"));
    assert!(!noble("ID=debian\nVERSION_ID=13\n", "6.18.0"));
    assert!(!noble("ID=ubuntu\nVERSION_ID=26.04\n", "6.18.0"));
    assert!(!noble(
        "ID=ubuntu\nVERSION_ID=24.04\n",
        "6.6.1-microsoft-standard-WSL2"
    ));
    assert!(!noble("ID=ubuntu\nVERSION_ID=24.04\nID=ubuntu", "6.8"));
}
#[test]
fn signed_release_sha_binding() {
    let p = pins().unwrap();
    let clear=format!("Origin: repo.radeon.com\nSuite: noble\nCodename: noble\nVersion: 7.2.1\nSHA256:\n {} {} {}\n",p.amd_index_sha256,p.amd_index_bytes,INDEX_PATH);
    assert!(validate_release(clear.as_bytes(), &p).is_ok());
    for changed in [
        clear.replace("noble", "jammy"),
        clear.replace(INDEX_PATH, "proprietary/binary-amd64/Packages.gz"),
        clear.replace(&p.amd_index_sha256, &"0".repeat(64)),
        format!(
            "{clear} {} {} {}\n",
            p.amd_index_sha256, p.amd_index_bytes, INDEX_PATH
        ),
    ] {
        assert_eq!(
            validate_release(changed.as_bytes(), &p),
            Err(ReviewState::CatalogRejected)
        );
    }
}
#[test]
fn duplicate_fields_and_continuation_strict() {
    assert_eq!(
        records("Package: test\nPackage: other\n"),
        Err(ReviewState::CatalogRejected)
    );
    assert_eq!(
        records(" Orphan\nPackage: a\n"),
        Err(ReviewState::CatalogRejected)
    );
    let r = records("Package: a\nDescription: one\n two\n\nPackage: b\nVersion: 1\n").unwrap();
    assert_eq!(r[0].get("description").unwrap(), "one\ntwo");
}
fn metadata(pin: &PinnedPackage) -> String {
    format!("Package: {}\nVersion: {}\nArchitecture: {}\nFilename: {}\nSHA256: {}\nSize: {}\nInstalled-Size: {}\n",pin.name,pin.version,pin.architecture,pin.filename,pin.sha256,pin.download_bytes,pin.installed_kib)
}
#[test]
fn signed_local_candidate_has_exact_metadata() {
    let pin = &plan()[0];
    let s = format!("{}Depends: rocm-core-rpath7.2.1, libc6\nPre-Depends: libc6\nConflicts: foreign\nBreaks: legacy\nProvides: feature\nReplaces: original\nMulti-Arch: same\nEssential: no\nProtected: no\nDescription: original\n",metadata(pin));
    let signed = records(&s).unwrap().remove(0);
    assert!(local_metadata(&s, pin, &signed).is_ok());
    assert!(local_metadata(
        &s.replace(
            "Description: original",
            "Description: translated\nDescription-md5: other"
        ),
        pin,
        &signed
    )
    .is_ok());
    for changed in [
        s.replace(&pin.sha256, &"f".repeat(64)),
        s.replace(&pin.filename, "foreign.deb"),
        s.replace("Architecture: amd64", "Architecture: arm64"),
        format!("{s}\n{}", s.replace(&pin.sha256, &"e".repeat(64))),
        s.replace("Depends: rocm-core-rpath7.2.1, libc6", "Depends: unrelated"),
        s.replace("Pre-Depends: libc6\n", ""),
        s.replace("Conflicts: foreign", "Conflicts: innocent"),
        s.replace("Breaks: legacy", "Breaks: other"),
        s.replace("Provides: feature", "Provides: different"),
        s.replace("Replaces: original", "Replaces: other"),
        s.replace("Multi-Arch: same", "Multi-Arch: foreign"),
        s.replace("Essential: no", "Essential: yes"),
        s.replace("Protected: no", "Protected: yes"),
        format!("{s}Future-Solver-Field: unreviewed\n"),
    ] {
        assert_eq!(
            local_metadata(&changed, pin, &signed),
            Err(ReviewState::LocalCatalogMismatch)
        );
    }
}
#[test]
fn inventory_exact_presence_not_loader_ready() {
    let pins = plan();
    let pin = &pins[0];
    let raw = format!(
        "base-files\tamd64\t1.0\tii \n{}:amd64\tamd64\t{}\tii \n",
        pin.name, pin.version
    );
    let all = inventory(&raw).unwrap();
    let (rows, base) = compare(&pins, &all);
    assert!(base.is_empty());
    assert_eq!(rows[0].existing, ExistingState::ExactPackage);
    assert_eq!(rows[0].observed.len(), 1);
    assert_eq!(rows[0].observed[0].version, pin.version);
    assert!(rows[1..]
        .iter()
        .all(|r| r.existing == ExistingState::Missing));
    let wrong = raw.replace(&pin.version, "1.0");
    assert_eq!(
        compare(&pins, &inventory(&wrong).unwrap()).0[0].existing,
        ExistingState::Conflict
    );
    assert_eq!(
        compare(&pins, &inventory(&raw.replace("ii \n", "iF \n")).unwrap()).0[0].existing,
        ExistingState::Conflict
    );
    let legacy = format!("{raw}hipblas\tamd64\t3.2.0\tii \n");
    assert_eq!(
        compare(&pins, &inventory(&legacy).unwrap()).1[0].name,
        "hipblas"
    );
    let duplicate = format!("{raw}{raw}");
    assert!(matches!(
        inventory(&duplicate),
        Err(ReviewState::InventoryUnavailable)
    ));
}
#[test]
fn apt_requires_exact_additions_and_configuration() {
    let rows = rows();
    let s = simulated(&rows, false);
    let c = transaction(&s, &rows, &[], &BTreeSet::new()).unwrap();
    assert_eq!(c.amd.len(), 11);
    assert!(c.additional.is_empty());
    let stock = transaction(&simulated(&rows, true), &rows, &[], &BTreeSet::new()).unwrap();
    assert_eq!(stock.additional.len(), 1);
    assert_eq!(stock.additional[0].name, "libexample");
}
#[test]
fn apt_refuses_removal_upgrade_unreviewed_amd_missing_action_and_bad_summary() {
    let rows = rows();
    let s = simulated(&rows, false);
    let wrong = s.replace("0 upgraded,", "1 upgraded,");
    let old = s.replace(
        &format!("Inst {} (", rows[0].pin.name),
        &format!("Inst {} [1] (", rows[0].pin.name),
    );
    let mut changed = vec![
        format!("{s}Remv critical-package [1]\n"),
        format!("{s}Purg critical-package [1]\n"),
        wrong,
        old,
        s.replace("0 to remove", "1 to remove"),
        s.replace("11 newly installed", "12 newly installed"),
        s.replace("and 0 not upgraded.", "with 0 arbitrary words"),
        s.replace("and 0 not upgraded.", "and two not upgraded."),
        s.replace("and 0 not upgraded.", "and +1 not upgraded."),
        s.replace("and 0 not upgraded.", "and 00 not upgraded."),
        s.replace(
            "and 0 not upgraded.",
            "and 184467440737095516160 not upgraded.",
        ),
        format!("{s}0 upgraded, 32 newly installed, 0 to remove and 1 not upgraded.\n"),
        format!("{s}  Remv critical-package [1]\n"),
        format!("{s}  Inst hidden-package (1 repo [amd64])\n"),
        format!("{s}Conf\thidden-package (1 repo [amd64])\n"),
        s.lines()
            .filter(|l| !l.starts_with(&format!("Conf {} ", rows[0].pin.name)))
            .collect::<Vec<_>>()
            .join("\n"),
    ];
    changed.push(simulated(&rows, true).replace("libexample", "rocsolver-unreviewed-rpath7.2.1"));
    for text in changed {
        assert!(
            transaction(&text, &rows, &[], &BTreeSet::new()).is_err(),
            "{text}"
        );
    }
    let installed = vec![Installed {
        name: rows[0].pin.name.clone(),
        arch: "amd64".into(),
        version: "1".into(),
        exact_state: true,
        current: b'i',
    }];
    assert_eq!(
        transaction(&s, &rows, &installed, &BTreeSet::new()),
        Err(ReviewState::ExistingConflict)
    );
}
#[test]
fn pre_canceled_native_review_has_no_catalog_or_transaction() {
    let c = AtomicBool::new(true);
    let r = review_native(&c);
    assert_eq!(r.state, ReviewState::Canceled);
    assert!(!r.signed_catalog_verified);
    assert!(!r.native_resolver_observed);
    assert!(!r.installation_authorized);
}
#[test]
fn authentic_publisher_wrong_bytes_never_reach_signature() {
    let p = pins().unwrap();
    let result = authenticate_with(&p, b"wrong", b"signed", b"index", |_, _, _| {
        panic!("not admitted")
    });
    assert_eq!(result, Err(ReviewState::CatalogRejected));
}

#[test]
fn disk_minimum_uses_shared_total_and_separate_mount_limits() {
    let floor = 10 * 1024 * 1024 * 1024;
    assert!(disk_enough(
        true,
        floor,
        floor,
        2_598_492_624,
        7_904_001,
        floor
    ));
    assert!(!disk_enough(
        true,
        floor - 1,
        floor,
        2_598_492_624,
        7_904_001,
        floor
    ));
    assert!(!disk_enough(
        false,
        7_904_001 * 1024 - 1,
        floor,
        2_598_492_624,
        7_904_001,
        floor
    ));
    assert!(!disk_enough(
        false,
        floor,
        2_598_492_623,
        2_598_492_624,
        7_904_001,
        floor
    ));
    assert!(disk_enough(
        false,
        floor,
        floor,
        2_598_492_624,
        7_904_001,
        floor
    ));
    assert!(!disk_enough(true, u64::MAX, u64::MAX, u64::MAX, 1, 0));
}

#[test]
fn apt_unpinned_vendor_or_driver_never_counted_as_ordinary_addition() {
    let rows = rows();
    let s = simulated(&rows, true);
    let vendors = BTreeSet::from(["libexample".to_owned()]);
    assert_eq!(
        transaction(&s, &rows, &[], &vendors),
        Err(ReviewState::LocalCatalogMismatch)
    );
    let driver = s.replace("libexample", "libdrm-amdgpu-amdgpu1");
    assert_eq!(
        transaction(&driver, &rows, &[], &BTreeSet::new()),
        Err(ReviewState::LocalCatalogMismatch)
    );
    let kernel = s.replace("libexample", "linux-image-example");
    assert_eq!(
        transaction(&kernel, &rows, &[], &BTreeSet::new()),
        Err(ReviewState::LocalCatalogMismatch)
    );
}

#[test]
fn known_container_group_markers_are_not_admitted_physical_hosts() {
    for marker in [
        "0::/docker/abc",
        "0::/kubepods/besteffort",
        "0::/libpod-123.scope",
        "0::/lxc/container",
        "0::/machine.slice/machine-test.scope",
    ] {
        assert!(container_cgroup(marker));
    }
    assert!(!container_cgroup("0::/user.slice/user-1000.slice"));
    assert!(!container_cgroup("0::/")); // no physical-host claim
}
