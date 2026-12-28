use super::*;
use std::{
    fs,
    io::Cursor,
    os::unix::fs::{symlink, PermissionsExt},
};
fn private_root() -> tempfile::TempDir {
    tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir()
        .unwrap()
}

#[test]
fn exact_review_and_no_write_on_cancel_or_existing_destination() {
    let t = private_root();
    let r = review_setup(t.path(), || false).unwrap();
    assert_eq!(r.facts().state, SetupState::CanPrepare);
    assert_eq!(r.facts().file_count, 49);
    assert_eq!(r.facts().transfer_bytes, 535881881);
    assert_eq!(
        r.prepare(|| true, |_| panic!("no progress on pre-cancel"))
            .unwrap(),
        SetupOutcome::Stopped
    );
    assert_eq!(fs::read_dir(t.path()).unwrap().count(), 0);

    let r = review_setup(t.path(), || false).unwrap();
    fs::write(t.path().join(CACHE), b"existing user data").unwrap();
    assert_eq!(
        r.prepare(|| false, |_| {}).unwrap_err(),
        Error::DestinationExists
    );
    assert_eq!(
        fs::read(t.path().join(CACHE)).unwrap(),
        b"existing user data"
    );
    assert_eq!(
        review_setup(t.path(), || false).unwrap().facts().state,
        SetupState::ExistingInvalid
    );
    fs::remove_file(t.path().join(CACHE)).unwrap();
    symlink("/unavailable", t.path().join(CACHE)).unwrap();
    assert_eq!(
        review_setup(t.path(), || false).unwrap().facts().state,
        SetupState::ExistingInvalid
    );
}

#[test]
fn response_hash_size_and_cancellation_are_fail_closed() {
    let t = private_root();
    let data = b"verified";
    let sha = digest(data);
    let a = Asset {
        group: "model",
        name: "asset",
        url: "https://huggingface.co/example",
        size: data.len() as u64,
        sha: &sha,
    };
    for (i, body, cancel, expected) in [
        (0, data.as_slice(), false, Ok(())),
        (1, b"wrong!!!".as_slice(), false, Err(Error::Integrity)),
        (2, b"verifie".as_slice(), false, Err(Error::Integrity)),
        (3, b"verified!".as_slice(), false, Err(Error::Integrity)),
        (4, data.as_slice(), true, Err(Error::Canceled)),
    ] {
        let mut f = File::create(t.path().join(format!("output{i}"))).unwrap();
        let mut p = SetupProgress {
            phase: SetupPhase::Downloading,
            transferred_bytes: 0,
            total_bytes: a.size,
            completed_files: 0,
            total_files: 1,
        };
        let result = receive(
            Cursor::new(body),
            &a,
            &mut f,
            &mut p,
            Instant::now(),
            &mut || cancel,
            &mut |_| {},
        );
        assert_eq!(result, expected);
        assert_eq!(p.completed_files, if expected.is_ok() { 1 } else { 0 });
        if expected.is_ok() {
            assert_eq!(fs::read(t.path().join(format!("output{i}"))).unwrap(), data);
        }
    }
}

#[test]
fn reviewed_download_failure_and_stop_leave_no_cache_or_partial_stage() {
    let t = private_root();
    for expected in [Error::Integrity, Error::Canceled] {
        let review = review_setup(t.path(), || false).unwrap();
        let result = review.prepare_with(
            || false,
            |_| {},
            |_, output, _, _, _, _| {
                output.write_all(b"partial").unwrap();
                Err(expected)
            },
        );
        if expected == Error::Canceled {
            assert_eq!(result.unwrap(), SetupOutcome::Stopped);
        } else {
            assert_eq!(result.unwrap_err(), expected);
        }
        assert_eq!(fs::read_dir(t.path()).unwrap().count(), 0);
    }
}

#[test]
fn redirect_policy_does_not_open_other_sources_or_credentials() {
    let lock = runtime_lock().unwrap();
    let assets = roster(&lock);
    assert!(assets.iter().all(|a| valid_initial(a.url).is_some()));
    let initial = valid_initial(
        &lock
            .model_assets
            .iter()
            .find(|m| m.name == "model.safetensors")
            .unwrap()
            .url,
    )
    .unwrap();
    let good = format!(
        "https://cas-bridge.xethub.hf.co/xet-bridge-us/{}/{}?X-Amz-Signature=dummy",
        "1".repeat(24),
        "2".repeat(64)
    );
    assert_eq!(redirect(&good, &initial), Some(good.clone()));
    for bad in [
        good.replace("https://", "http://"),
        good.replace(
            "cas-bridge.xethub.hf.co",
            "cas-bridge.xethub.hf.co.evil.test",
        ),
        good.replace("cas-bridge.xethub.hf.co", "user@cas-bridge.xethub.hf.co"),
        good.replace("xet-bridge-us", "other"),
        good.replace("?X-Amz-Signature=dummy", ""),
        "https://huggingface.co/settings/tokens".to_owned(),
        "//evil.test/a".to_owned(),
        "file:///tmp/private".to_owned(),
    ] {
        assert!(redirect(&bad, &initial).is_none(), "{bad}");
    }
    let wheel = valid_initial(&lock.wheels[0].url).unwrap();
    assert!(redirect(&good, &wheel).is_none());
}

/// Optional exact local-byte fixture uses the same staged publication,
/// verification, cancellation and no-replace path as production, but does not
/// claim a successful live network fetch. It never executes any wheel.
#[test]
#[ignore = "requires the independently acquired exact pinned closure"]
fn actual_pinned_cache_publication_and_recheck() {
    let source = std::env::var_os("RUSTY_TRAINING_VERIFIED_CACHE").expect("verified fixture path");
    let t = private_root();
    let review = review_setup(t.path(), || false).unwrap();
    let mut previous = (0, 0);
    let mut phases = Vec::new();
    let outcome = review
        .prepare_with(
            || false,
            |p| {
                assert!(p.transferred_bytes >= previous.0 && p.completed_files >= previous.1);
                previous = (p.transferred_bytes, p.completed_files);
                if phases.last() != Some(&p.phase) {
                    phases.push(p.phase);
                }
            },
            |asset, output, progress, start, canceled, report| {
                let source = Path::new(&source).join(asset.group).join(asset.name);
                let input = File::open(source).map_err(|_| Error::Unavailable)?;
                receive(input, asset, output, progress, start, canceled, report)
            },
        )
        .unwrap();
    assert_eq!(outcome, SetupOutcome::Prepared);
    assert_eq!(previous, (535881881, 49));
    assert_eq!(
        phases,
        [
            SetupPhase::Downloading,
            SetupPhase::Verifying,
            SetupPhase::Publishing
        ]
    );
    let rechecked = review_setup(t.path(), || false).unwrap();
    assert_eq!(rechecked.facts().state, SetupState::VerifiedCache);
    assert_eq!(
        review_setup(t.path(), || false)
            .unwrap()
            .prepare(|| false, |_| {})
            .unwrap_err(),
        Error::NotReviewable
    );
    assert_eq!(fs::read_dir(t.path()).unwrap().count(), 1);
    let published = open_dir(&t.path().join(CACHE)).unwrap();
    let metadata = published.metadata().unwrap();
    let lock = runtime_lock().unwrap();
    assert!(rechecked.verify_published(&metadata, &lock).is_ok());
    let changed = t.path().join(CACHE).join("model/config.json");
    fs::write(&changed, b"substitution").unwrap();
    assert!(rechecked.verify_published(&metadata, &lock).is_err());
    assert_eq!(
        review_setup(t.path(), || false).unwrap().facts().state,
        SetupState::ExistingInvalid
    );
    assert_eq!(fs::read(changed).unwrap(), b"substitution");
}

#[test]
#[ignore = "requires live HTTPS access to the pinned public publishers"]
fn actual_small_publisher_downloads() {
    let lock = runtime_lock().unwrap();
    let agent = pinned_agent();
    let all = roster(&lock);
    let temp = tempfile::tempdir().unwrap();
    for item in all
        .iter()
        .filter(|a| a.name == "config.json" || a.name.starts_with("annotated_doc-"))
    {
        let file = temp.path().join(item.name);
        let mut output = File::create(&file).unwrap();
        let start = Instant::now();
        let mut progress = SetupProgress {
            phase: SetupPhase::Downloading,
            transferred_bytes: 0,
            total_bytes: item.size,
            completed_files: 0,
            total_files: 1,
        };
        let response = fetch(&agent, item, start, &mut || false).unwrap();
        receive(
            response.into_body().into_reader(),
            item,
            &mut output,
            &mut progress,
            start,
            &mut || false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(progress.completed_files, 1);
        assert_eq!(digest(&fs::read(file).unwrap()), item.sha);
    }
}

#[test]
#[ignore = "requires the independently acquired exact pinned closure"]
fn actual_cancel_or_occupied_destination_at_publication_never_replaces() {
    use std::cell::Cell;
    let source = std::env::var_os("RUSTY_TRAINING_VERIFIED_CACHE").expect("verified fixture path");
    for cancel in [true, false] {
        let t = private_root();
        let review = review_setup(t.path(), || false).unwrap();
        let stopped = Cell::new(false);
        let outcome = review.prepare_with(
            || stopped.get(),
            |p| {
                if p.phase == SetupPhase::Publishing {
                    if cancel {
                        stopped.set(true);
                    } else {
                        fs::write(t.path().join(CACHE), b"concurrent existing file").unwrap();
                    }
                }
            },
            |asset, output, progress, start, canceled, report| {
                let file = Path::new(&source).join(asset.group).join(asset.name);
                let input = File::open(file).map_err(|_| Error::Unavailable)?;
                receive(input, asset, output, progress, start, canceled, report)
            },
        );
        if cancel {
            assert_eq!(outcome.unwrap(), SetupOutcome::Stopped);
            assert_eq!(fs::read_dir(t.path()).unwrap().count(), 0);
        } else {
            assert_eq!(outcome.unwrap_err(), Error::DestinationExists);
            assert_eq!(
                fs::read(t.path().join(CACHE)).unwrap(),
                b"concurrent existing file"
            );
            assert_eq!(fs::read_dir(t.path()).unwrap().count(), 1);
        }
    }
}

#[test]
#[ignore = "requires the independently acquired exact pinned closure"]
fn actual_mutation_or_stage_replacement_at_publication_is_refused_without_wrong_cleanup() {
    let source = std::env::var_os("RUSTY_TRAINING_VERIFIED_CACHE").expect("verified fixture path");
    for replace in [false, true] {
        let t = private_root();
        let review = review_setup(t.path(), || false).unwrap();
        let result = review.prepare_with(
            || false,
            |p| {
                if p.phase == SetupPhase::Publishing {
                    let stage = fs::read_dir(t.path())
                        .unwrap()
                        .map(|e| e.unwrap().path())
                        .find(|p| {
                            p.file_name()
                                .unwrap()
                                .to_str()
                                .unwrap()
                                .starts_with(".training-cache-")
                        })
                        .unwrap();
                    if replace {
                        fs::rename(&stage, t.path().join("parked-owned-stage")).unwrap();
                        fs::create_dir(&stage).unwrap();
                        fs::set_permissions(&stage, fs::Permissions::from_mode(0o700)).unwrap();
                        fs::write(stage.join("unrelated-sentinel"), b"must survive").unwrap();
                    } else {
                        // Same inode and same length; only the full exact digest detects it.
                        let config = stage.join("model/config.json");
                        let mut body = fs::read(&config).unwrap();
                        body[0] ^= 1;
                        fs::write(config, body).unwrap();
                    }
                }
            },
            |asset, output, progress, start, canceled, report| {
                let file = Path::new(&source).join(asset.group).join(asset.name);
                let input = File::open(file).map_err(|_| Error::Unavailable)?;
                receive(input, asset, output, progress, start, canceled, report)
            },
        );
        assert!(!t.path().join(CACHE).exists());
        if replace {
            assert_eq!(result.unwrap_err(), Error::CleanupUncertain);
            assert!(t
                .path()
                .join("parked-owned-stage/model/config.json")
                .is_file());
            let replacement = fs::read_dir(t.path())
                .unwrap()
                .map(|e| e.unwrap().path())
                .find(|p| {
                    p.file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .starts_with(".training-cache-")
                })
                .unwrap();
            assert_eq!(
                fs::read(replacement.join("unrelated-sentinel")).unwrap(),
                b"must survive"
            );
        } else {
            assert_eq!(result.unwrap_err(), Error::Integrity);
            assert_eq!(fs::read_dir(t.path()).unwrap().count(), 0);
        }
    }
}

#[test]
#[ignore = "requires the independently acquired exact pinned closure"]
fn actual_last_cancel_poll_mutation_after_preverify_reports_published_unverified() {
    use std::cell::Cell;
    let source = std::env::var_os("RUSTY_TRAINING_VERIFIED_CACHE").expect("verified fixture path");
    let t = private_root();
    let review = review_setup(t.path(), || false).unwrap();
    let lock = runtime_lock().unwrap();
    // For ordinary fixture files, stream reads one chunk per 64 KiB and
    // checks once more at EOF. The final time_check follows that complete
    // prepublication digest pass, and is the last mutation-capable callback.
    let final_poll = 2 + roster(&lock)
        .iter()
        .map(|a| a.size.div_ceil(64 * 1024) + 1)
        .sum::<u64>();
    let publishing = Cell::new(false);
    let count = Cell::new(0u64);
    let result = review
        .prepare_with(
            || {
                if publishing.get() {
                    count.set(count.get() + 1);
                    if count.get() == final_poll {
                        let stage = fs::read_dir(t.path())
                            .unwrap()
                            .map(|e| e.unwrap().path())
                            .find(|p| {
                                p.file_name()
                                    .unwrap()
                                    .to_str()
                                    .unwrap()
                                    .starts_with(".training-cache-")
                            })
                            .unwrap();
                        let config = stage.join("model/config.json");
                        let mut body = fs::read(&config).unwrap();
                        body[0] ^= 1;
                        fs::write(config, body).unwrap();
                    }
                }
                false
            },
            |p| {
                if p.phase == SetupPhase::Publishing {
                    publishing.set(true);
                }
            },
            |asset, output, progress, start, canceled, report| {
                let file = Path::new(&source).join(asset.group).join(asset.name);
                let input = File::open(file).map_err(|_| Error::Unavailable)?;
                receive(input, asset, output, progress, start, canceled, report)
            },
        )
        .unwrap();
    assert_eq!(count.get(), final_poll);
    assert_eq!(result, SetupOutcome::PublishedUnverified);
    assert!(t.path().join(CACHE).is_dir());
    assert_eq!(
        review_setup(t.path(), || false).unwrap().facts().state,
        SetupState::ExistingInvalid
    );
}
