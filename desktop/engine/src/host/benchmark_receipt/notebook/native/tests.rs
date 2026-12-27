use super::*;
use crate::process::Report;
use serde_json::{json, Value};
use std::os::unix::fs::{symlink, PermissionsExt};

fn fixture(id: &str, target: HostActionTarget) -> HostCheckReport {
    let rows: Vec<Value> = serde_json::from_str(include_str!("../../fixtures.json")).unwrap();
    let row = rows.iter().find(|row| row["id"] == id).unwrap();
    let name: Benchmark = serde_json::from_value(row["name"].clone()).unwrap();
    let f = &row["report"];
    let report = Report {
        ok: f["ok"].as_bool().unwrap(),
        exit_code: f["exitCode"].as_i64().map(|n| n as i32),
        output: f["output"].as_str().unwrap().into(),
        diagnostics: f["diagnostics"].as_str().unwrap().into(),
        output_truncated: f["outputTruncated"].as_bool().unwrap(),
        diagnostics_truncated: f["diagnosticsTruncated"].as_bool().unwrap(),
    };
    let benchmark_observation = Some(HostBenchmarkObservation::project(name, &target, &report));
    HostCheckReport {
        target,
        report,
        benchmark_observation,
    }
}
fn row(n: u64, id: &str) -> NotebookRecord {
    let receipt = fixture(id, HostActionTarget::Linux {});
    let mut row = new_record(receipt.benchmark_observation.as_ref().unwrap()).unwrap();
    row.recorded_ms = n;
    row.archive_id = format!("cli-observation-{n:020}-{}", "a".repeat(32));
    assert!(validate(&row, &row.archive_id));
    row
}
fn put(root: &Path, key: &str, bytes: &[u8]) {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(root.join(format!("{key}.json")))
        .unwrap();
    file.write_all(bytes).unwrap();
}

#[test]
fn read_is_nonmutating_and_real_no_replace_reopen_preserves_closed_receipts() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("app");
    assert!(read_page(&path, &NotebookRequest::default())
        .unwrap()
        .records
        .is_empty());
    assert!(!path.exists());
    assert!(read_page(
        &tmp.path().join("absent/child"),
        &NotebookRequest::default()
    )
    .unwrap()
    .records
    .is_empty());
    assert!(!tmp.path().join("absent").exists());
    assert_eq!(
        save_record(&tmp.path().join("absent/child"), &row(1, "gemm")),
        NotebookStorage::NotSaved
    );
    assert!(!tmp.path().join("absent").exists());
    let gemm = row(10, "gemm");
    assert_eq!(save_record(&path, &gemm), NotebookStorage::Saved);
    let root = path.join(DIRECTORY);
    let bytes = fs::read(root.join(format!("{}.json", gemm.archive_id))).unwrap();
    assert_eq!(save_record(&path, &gemm), NotebookStorage::NotSaved);
    assert_eq!(
        fs::read(root.join(format!("{}.json", gemm.archive_id))).unwrap(),
        bytes
    );
    for (n, id) in [
        (11, "tensor"),
        (12, "memory"),
        (13, "inventory-unstable"),
        (14, "no-gpu"),
        (15, "gemm-degraded"),
        (16, "invalid-json"),
        (17, "legacy-empty"),
    ] {
        assert_eq!(save_record(&path, &row(n, id)), NotebookStorage::Saved);
    }
    let page = read_page(&path, &NotebookRequest::default()).unwrap();
    assert_eq!(page.records.len(), 8);
    assert_eq!(page.stored_records, 8);
    assert_eq!(page.excluded_records, 0);
    let value = serde_json::to_value(&page).unwrap();
    for record in value["records"].as_array().unwrap() {
        assert_eq!(record["cliIdentity"], "unverified");
        assert_eq!(record["workerCleanup"], "unconfirmed");
        let text = serde_json::to_string(record).unwrap();
        assert!(
            !text.contains("/fixture/")
                && !text.contains("architecture")
                && !text.contains("gpu_model")
        );
        let status = record["outcome"]["status"].as_str().unwrap();
        if !["gemm", "matmul", "memory"].contains(&status) {
            assert!(record["outcome"].get("durationMs").is_none());
        }
    }
    println!(
        "CLI_NOTEBOOK_PAGE={}",
        serde_json::to_string(&page).unwrap()
    );
}

#[test]
fn corrupted_neighbors_are_excluded_and_count_toward_bound_without_repair() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("app");
    let good = row(20, "gemm");
    assert_eq!(save_record(&path, &good), NotebookStorage::Saved);
    let root = path.join(DIRECTORY);
    let mut malformed = row(19, "gemm");
    malformed.version = 2;
    put(
        &root,
        &malformed.archive_id,
        &serde_json::to_vec(&malformed).unwrap(),
    );
    let mut bad = row(18, "gemm");
    if let ArchivedOutcome::Gemm { peak, .. } = &mut bad.outcome {
        *peak = 0.0;
    }
    put(&root, &bad.archive_id, &serde_json::to_vec(&bad).unwrap());
    let duplicate = row(17, "tensor");
    let data = serde_json::to_string(&duplicate)
        .unwrap()
        .replace("\"version\":1", "\"version\":1,\"version\":1");
    put(&root, &duplicate.archive_id, data.as_bytes());
    let extra = row(16, "inventory-unstable");
    let mut data = serde_json::to_value(&extra).unwrap();
    data["outcome"]["devices"][0]["bad"] = json!("private");
    put(
        &root,
        &extra.archive_id,
        &serde_json::to_vec(&data).unwrap(),
    );
    let oversize = row(15, "memory");
    put(
        &root,
        &oversize.archive_id,
        &vec![b'x'; RECORD_BYTES as usize + 1],
    );
    let linked = row(14, "gemm");
    fs::hard_link(
        root.join(format!("{}.json", duplicate.archive_id)),
        root.join(format!("{}.json", linked.archive_id)),
    )
    .unwrap();
    let redirected = row(13, "gemm");
    symlink(
        root.join(format!("{}.json", good.archive_id)),
        root.join(format!("{}.json", redirected.archive_id)),
    )
    .unwrap();
    let missing = row(12, "gemm");
    let mut data = serde_json::to_value(&missing).unwrap();
    data.as_object_mut().unwrap().remove("outputTruncated");
    put(
        &root,
        &missing.archive_id,
        &serde_json::to_vec(&data).unwrap(),
    );
    fs::write(root.join(".pending-fixture"), b"never promote").unwrap();
    let page = read_page(&path, &NotebookRequest::default()).unwrap();
    assert_eq!(
        (
            page.records.len(),
            page.excluded_records,
            page.stored_records
        ),
        (1, 7, 9)
    );
    let older = read_page(
        &path,
        &NotebookRequest {
            before: page.before.clone(),
        },
    )
    .unwrap();
    assert_eq!(
        (
            older.records.len(),
            older.excluded_records,
            older.stored_records
        ),
        (0, 1, 9)
    );
    assert!(older.before.is_none());
    assert_eq!(
        fs::read(root.join(".pending-fixture")).unwrap(),
        b"never promote"
    );
    println!(
        "CLI_NOTEBOOK_CORRUPT_PAGE={}",
        serde_json::to_string(&page).unwrap()
    );
    println!(
        "CLI_NOTEBOOK_CORRUPT_OLDER={}",
        serde_json::to_string(&older).unwrap()
    );
}

#[test]
fn full_lock_unsafe_parent_and_uncertain_sync_do_not_destroy_existing_data() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("app");
    let first = row(100, "gemm");
    assert_eq!(save_record(&path, &first), NotebookStorage::Saved);
    let roots = locate(&path, false).unwrap().unwrap();
    let lock =
        storage::regular_open(&roots.notebook.anchor.join(".notebook.lock"), true, true).unwrap();
    lock.try_lock().unwrap();
    assert_eq!(
        save_record(&path, &row(101, "gemm")),
        NotebookStorage::NotSaved
    );
    lock.unlock().unwrap();
    for n in 101..228 {
        let r = row(n, "gemm");
        put(&roots.notebook.anchor, &r.archive_id, b"malformed retained");
    }
    assert_eq!(save_record(&path, &row(999, "gemm")), NotebookStorage::Full);
    assert_eq!(keys(&roots.notebook.anchor).unwrap().len(), CAPACITY);
    assert_eq!(
        read_page(&path, &NotebookRequest::default())
            .unwrap()
            .stored_records,
        CAPACITY
    );
    // All correctly named malformed files count. Excess unrelated entries
    // refuse rather than scanning without a bound or silently removing them.
    for i in 0..130 {
        fs::write(roots.notebook.anchor.join(format!("unused-{i}")), b"").unwrap();
    }
    assert!(read_page(&path, &NotebookRequest::default()).is_err());
    assert_eq!(
        save_record(&path, &row(999, "gemm")),
        NotebookStorage::NotSaved
    );

    let unsafe_parent = tmp.path().join("unsafe");
    fs::create_dir(&unsafe_parent).unwrap();
    fs::set_permissions(&unsafe_parent, fs::Permissions::from_mode(0o777)).unwrap();
    assert_eq!(
        save_record(&unsafe_parent.join("app"), &first),
        NotebookStorage::NotSaved
    );
    assert!(!unsafe_parent.join("app").exists());
    fs::set_permissions(&unsafe_parent, fs::Permissions::from_mode(0o700)).unwrap();

    let external = tmp.path().join("external");
    fs::create_dir(&external).unwrap();
    fs::write(external.join("keep"), b"unchanged").unwrap();
    let redirected = tmp.path().join("redirected");
    symlink(&external, &redirected).unwrap();
    assert_eq!(save_record(&redirected, &first), NotebookStorage::NotSaved);
    assert!(read_page(&redirected, &NotebookRequest::default()).is_err());
    assert_eq!(fs::read(external.join("keep")).unwrap(), b"unchanged");
    assert!(!external.join(DIRECTORY).exists());

    let uncertain = tmp.path().join("uncertain");
    assert_eq!(
        save_with_sync(&uncertain, &first, |_| false),
        NotebookStorage::PublicationUnconfirmed
    );
    let reopened = read_page(&uncertain, &NotebookRequest::default()).unwrap();
    assert_eq!(reopened.records.len(), 1);
    assert_eq!(save_record(&uncertain, &first), NotebookStorage::NotSaved);
    let moved = tmp.path().join("moved");
    let next = row(101, "gemm");
    assert_eq!(
        save_with_sync(&uncertain, &next, |roots| {
            fs::rename(&roots.notebook.original, &moved).unwrap();
            storage::owned_dir(&roots.notebook.original).unwrap();
            true
        }),
        NotebookStorage::PublicationUnconfirmed
    );
    assert!(moved.join(format!("{}.json", next.archive_id)).is_file());
    assert!(!uncertain
        .join(DIRECTORY)
        .join(format!("{}.json", next.archive_id))
        .exists());
}

#[tokio::test]
async fn typed_terminal_only_and_detached_publication_keeps_owned_writer_lease() {
    use crate::{
        host::{check_using, HostCheckRequest},
        workstation_plan::VerifyMode,
    };
    use std::{future::ready, time::Duration};
    use tokio::{
        process::Command,
        sync::{oneshot, watch},
    };
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("app");
    let manager = BenchmarkNotebook::new(path.clone());
    assert_eq!(
        manager
            .save_terminal(
                Host::Flatpak,
                &fixture("gemm", HostActionTarget::FlatpakHost {})
            )
            .await,
        NotebookStorage::UnsupportedTarget
    );
    assert_eq!(
        manager
            .save_terminal(
                Host::Linux,
                &fixture(
                    "gemm",
                    HostActionTarget::Wsl2 {
                        distribution: "fixture".into()
                    }
                )
            )
            .await,
        NotebookStorage::UnsupportedTarget
    );
    let mut mismatched = fixture("gemm", HostActionTarget::FlatpakHost {});
    mismatched.target = HostActionTarget::Linux {};
    assert_eq!(
        manager.save_terminal(Host::Linux, &mismatched).await,
        NotebookStorage::NotSaved
    );
    let mut missing = fixture("gemm", HostActionTarget::Linux {});
    missing.benchmark_observation = None;
    assert_eq!(
        manager.save_terminal(Host::Linux, &missing).await,
        NotebookStorage::NotSaved
    );
    assert!(!path.exists());
    let (_, rx) = watch::channel(true);
    let cancelled = check_using(
        ready(Ok(HostActionTarget::Linux {})),
        |_| -> Result<Command> { panic!("not dispatched") },
        &[],
        rx,
        Duration::from_secs(1),
        None,
    )
    .await;
    assert!(cancelled.is_err());
    assert!(!path.exists());

    let full = fixture("gemm", HostActionTarget::Linux {});
    let (_send, rx) = watch::channel(false);
    let output = full.report.output;
    let direct = check_using(
        ready(Ok(HostActionTarget::Linux {})),
        |_| {
            let mut command = Command::new("/bin/sh");
            command
                .args(["-c", "printf '%s' \"$1\"", "fixture", &output])
                .env_clear()
                .current_dir("/");
            Ok(command)
        },
        &[],
        rx,
        Duration::from_secs(5),
        None,
    )
    .await
    .unwrap();
    let direct = direct.with_benchmark_observation(&HostCheckRequest::Verify {
        mode: VerifyMode::Core,
    });
    assert_eq!(
        manager.save_terminal(Host::Linux, &direct).await,
        NotebookStorage::NotSaved
    );
    let direct = direct.with_benchmark_observation(&HostCheckRequest::Benchmark {
        name: Benchmark::Gemm,
    });
    assert_eq!(
        manager.save_terminal(Host::Linux, &direct).await,
        NotebookStorage::Saved
    );
    let reopened = BenchmarkNotebook::new(path.clone())
        .page(Host::Linux, NotebookRequest::default())
        .await
        .unwrap();
    assert_eq!(reopened.records.len(), 1);

    let record = row(200, "memory");
    let path_clone = path.clone();
    let (entered, started) = oneshot::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let (finished, done) = oneshot::channel();
    let worker = manager.clone();
    let invocation = tokio::spawn(async move {
        worker
            .publish(move || {
                entered.send(()).unwrap();
                wait.recv().unwrap();
                let result = save_record(&path_clone, &record);
                finished.send(result).unwrap();
                result
            })
            .await
    });
    started.await.unwrap();
    invocation.abort();
    assert_eq!(
        manager
            .publish(|| panic!("a second writer must not enter"))
            .await,
        NotebookStorage::NotSaved
    );
    release.send(()).unwrap();
    assert_eq!(done.await.unwrap(), NotebookStorage::Saved);
    let reopened = BenchmarkNotebook::new(path)
        .page(Host::Linux, NotebookRequest::default())
        .await
        .unwrap();
    assert_eq!(reopened.records.len(), 2);
}

#[test]
fn typed_archive_refuses_contradictory_nested_status_and_numeric_receipts() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("app");
    let good = row(100, "gemm");
    assert_eq!(save_record(&path, &good), NotebookStorage::Saved);
    let root = path.join(DIRECTORY);
    let cases: [(&str, Value); 10] = [
        ("benchmark", json!("tensor-core")),
        ("recordedMs", json!(1)),
        ("sourceScope", json!("wsl2")),
        ("transport", json!("verified")),
        ("cliIdentity", json!("verified")),
        ("workerCleanup", json!("confirmed")),
        ("outputTruncated", json!(true)),
        ("diagnosticsTruncated", json!("false")),
        ("version", json!(2)),
        ("outcome", json!({"status":"failed","durationMs":5})),
    ];
    for (index, (field, value)) in cases.into_iter().enumerate() {
        let r = row(index as u64 + 101, "gemm");
        let mut data = serde_json::to_value(&r).unwrap();
        data[field] = value;
        put(&root, &r.archive_id, &serde_json::to_vec(&data).unwrap());
        assert!(read_record(&root, &r.archive_id).is_none(), "{field}");
    }
    let outcomes = [
        json!({"status":"gemm","durationMs":MAX_SAFE+1,"peak":175.25,"samples":[125.0,175.25,161.0]}),
        json!({"status":"gemm","durationMs":42,"peak":175.25,"samples":[0.0,175.25,161.0]}),
        json!({"status":"gemm","durationMs":42,"peak":175.25,"samples":[125.0,175.25]}),
        json!({"status":"gemm","durationMs":42,"peak":99.0,"samples":[125.0,175.25,161.0]}),
        json!({"status":"runtimeUnavailable","samples":[1]}),
        json!({"status":"unusable","reason":["malformedJson"]}),
    ];
    for (index, outcome) in outcomes.into_iter().enumerate() {
        let r = row(index as u64 + 120, "gemm");
        let mut data = serde_json::to_value(&r).unwrap();
        data["outcome"] = outcome;
        put(&root, &r.archive_id, &serde_json::to_vec(&data).unwrap());
        assert!(read_record(&root, &r.archive_id).is_none());
    }
    let r = row(140, "inventory-unstable");
    let mut data = serde_json::to_value(&r).unwrap();
    data["outcome"]["devices"] = json!([{"index":2,"computeUnits":96,"memoryGb":24.0},
        {"index":2,"computeUnits":96,"memoryGb":24.0}]);
    put(&root, &r.archive_id, &serde_json::to_vec(&data).unwrap());
    assert!(read_record(&root, &r.archive_id).is_none());
    assert!(read_record(&root, &good.archive_id).is_some());
    assert!(
        serde_json::from_value::<NotebookRequest>(json!({"before":null,"path":"fixture"})).is_err()
    );
    assert!(
        serde_json::from_value::<NotebookRequest>(json!({"before":null,"scope":"linux"})).is_err()
    );
}
