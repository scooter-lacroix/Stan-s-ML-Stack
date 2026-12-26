use super::*;
use rusty_stack_desktop_engine::training_dataset::{DatasetError, Selection};
use std::{fs, path::Path};
use tempfile::TempDir;

const CORPUS: &str = "{\"text\":\"synthetic record ☀\"}\n";
fn fixture() -> (TempDir, std::path::PathBuf) {
    let home = tempfile::tempdir().unwrap();
    let path = home.path().join("private-name.jsonl");
    fs::write(&path, CORPUS).unwrap();
    (home, path)
}
fn validate(lease: &Lease, path: &Path) -> Result<ReviewedDataset, Error> {
    if lease.canceled() {
        return Err(Error::Canceled);
    }
    Ok(Selection::from_native_selection(path)?.validate(|| lease.canceled())?)
}
fn check(
    controller: &Arc<Controller>,
    view: &watch::Receiver<bool>,
    path: &Path,
    id: &str,
) -> Receipt {
    let lease = controller.begin(view.clone(), id.to_owned()).unwrap();
    let data = validate(&lease, path).unwrap();
    lease.finish(data, false).unwrap()
}

#[test]
fn native_selection_respects_effective_user() {
    let (_tmp, path) = fixture();
    // Linux exposes the real and effective UID separately. Test the actual
    // process identity rather than weakening the native selection guard.
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let euid: u32 = status
        .lines()
        .find_map(|line| line.strip_prefix("Uid:"))
        .and_then(|uids| uids.split_whitespace().nth(1))
        .unwrap()
        .parse()
        .unwrap();
    let (_lifetime, view) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    let lease = controller.begin(view.clone(), "identity".into()).unwrap();
    let result = validate(&lease, &path);
    if euid == 0 {
        let expected = Error::Dataset {
            error: DatasetError::InvalidSelection,
        };
        assert_eq!(result.err(), Some(expected));
        drop(lease);
        assert_eq!(
            controller
                .begin_recheck(view, "identity", "retry".into())
                .err(),
            Some(Error::Stale)
        );
    } else {
        let receipt = lease.finish(result.unwrap(), false).unwrap();
        assert_eq!(receipt.records, 1);
        assert_eq!(receipt.bytes, CORPUS.len() as u64);
    }
}

#[test]
fn actual_selection_scalar_receipt_recheck_new_id_and_no_path_or_text() {
    let (_tmp, path) = fixture();
    let (_lifetime, view) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    let first = check(&controller, &view, &path, "old");
    assert_eq!(
        controller
            .begin_recheck(view.clone(), "old", "old".into())
            .err(),
        Some(Error::Stale)
    );
    assert_eq!(first.bytes, CORPUS.len() as u64);
    assert_eq!(first.records, 1);
    assert!(!first.rechecked);
    let raw = serde_json::to_string(&first).unwrap();
    assert!(!raw.contains("private-name") && !raw.contains("synthetic record"));
    let keys = serde_json::from_str::<std::collections::BTreeMap<String, serde_json::Value>>(&raw)
        .unwrap();
    assert_eq!(
        keys.into_keys().collect::<Vec<_>>(),
        [
            "bytes",
            "id",
            "longestLineBytes",
            "rechecked",
            "records",
            "schema",
            "sha256"
        ]
    );
    let (next, data) = controller
        .begin_recheck(view.clone(), "old", "new".into())
        .unwrap();
    assert!(!controller.cancel(&view, "old"));
    assert!(controller
        .begin_recheck(view.clone(), "old", "third".into())
        .is_err());
    data.revalidate(|| next.canceled()).unwrap();
    let second = next.finish(data, true).unwrap();
    assert_eq!(first.sha256, second.sha256);
    assert_eq!(second.id, "new");
    assert!(second.rechecked);
    assert!(controller.cancel(&view, "new"));
    assert!(controller
        .begin_recheck(view, "new", "next".into())
        .is_err());
}

#[test]
fn duplicate_picker_excluded_until_the_original_drains() {
    let (_lifetime, view) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    let first = controller.begin(view.clone(), "first".into()).unwrap();
    let other = watch::channel(false).1;
    assert_eq!(
        controller.begin(view.clone(), "second".into()).err(),
        Some(Error::Busy)
    );
    assert!(!controller.cancel(&other, "first"));
    assert!(!controller.cancel(&view, "second"));
    assert!(controller.cancel(&view, "first"));
    assert!(first.canceled());
    assert_eq!(
        controller.begin(view.clone(), "second".into()).err(),
        Some(Error::Busy)
    );
    drop(first);
    let second = controller.begin(view.clone(), "second".into()).unwrap();
    assert!(!controller.cancel(&view, "first"));
    assert!(!second.canceled());
}

#[test]
fn view_replacement_revokes_active_and_completed_review() {
    let (_tmp, path) = fixture();
    let (lifetime, view) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    let lease = controller.begin(view.clone(), "a".into()).unwrap();
    let data = validate(&lease, &path).unwrap();
    lifetime.send_replace(true);
    controller.retire_revoked();
    let (_new_lifetime, new_view) = watch::channel(false);
    assert!(controller.begin(new_view.clone(), "b".into()).is_err());
    assert_eq!(lease.finish(data, false).unwrap_err(), Error::Canceled);
    let receipt = check(&controller, &new_view, &path, "b");
    assert_eq!(receipt.id, "b");
    assert_eq!(
        controller.begin_recheck(view, "b", "c".into()).err(),
        Some(Error::Stale)
    );
    assert!(!controller.cancel(&watch::channel(false).1, "b"));
    _new_lifetime.send_replace(true);
    controller.retire_revoked();
    assert!(controller
        .begin_recheck(watch::channel(false).1, "b", "c".into())
        .is_err());
}

#[test]
fn cancellation_after_full_scan_but_before_publication_produces_no_receipt() {
    let (_tmp, path) = fixture();
    let (_lifetime, view) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    let lease = controller.begin(view.clone(), "a".into()).unwrap();
    let data = validate(&lease, &path).unwrap();
    assert!(controller.cancel(&view, "a"));
    assert_eq!(lease.finish(data, false).unwrap_err(), Error::Canceled);
    assert_eq!(
        controller
            .begin_recheck(view.clone(), "a", "b".into())
            .err(),
        Some(Error::Stale)
    );
    assert!(controller.begin(view, "c".into()).is_ok());
}

#[test]
fn canceled_new_picker_never_restores_previous_review() {
    let (_tmp, path) = fixture();
    let (_lifetime, view) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    check(&controller, &view, &path, "a");
    let no_choice = controller.begin(view.clone(), "b".into()).unwrap();
    assert!(controller.cancel(&view, "b"));
    drop(no_choice);
    assert_eq!(
        controller.begin_recheck(view, "a", "c".into()).err(),
        Some(Error::Stale)
    );
}
#[test]
fn exact_recheck_refuses_replacement_and_consumes_old_review() {
    let (tmp, path) = fixture();
    let (_lifetime, view) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    check(&controller, &view, &path, "a");
    fs::rename(&path, tmp.path().join("original")).unwrap();
    fs::write(&path, CORPUS).unwrap();
    let (lease, data) = controller
        .begin_recheck(view.clone(), "a", "b".into())
        .unwrap();
    assert_eq!(
        data.revalidate(|| lease.canceled()),
        Err(DatasetError::Changed)
    );
    drop(lease);
    assert!(controller.begin_recheck(view, "a", "c".into()).is_err());
}
#[test]
fn cancel_during_real_recheck_and_expired_review_have_no_successor() {
    let (_tmp, path) = fixture();
    let (_lifetime, view) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    check(&controller, &view, &path, "a");
    let (lease, data) = controller
        .begin_recheck(view.clone(), "a", "b".into())
        .unwrap();
    assert_eq!(
        data.revalidate(|| {
            controller.cancel(&view, "b");
            lease.canceled()
        }),
        Err(DatasetError::Canceled)
    );
    drop(lease);
    assert!(controller
        .begin_recheck(view.clone(), "b", "c".into())
        .is_err());
    check(&controller, &view, &path, "d");
    controller.lock().review.as_mut().unwrap().issued =
        Instant::now() - REVIEW_LIFETIME - Duration::from_secs(1);
    assert_eq!(
        controller.begin_recheck(view, "d", "e".into()).err(),
        Some(Error::Stale)
    );
}
#[test]
fn failure_and_abandoned_operation_drop_lease_without_data_or_path_in_error() {
    let (_tmp, path) = fixture();
    let (_lifetime, view) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    let lease = controller.begin(view.clone(), "a".into()).unwrap();
    fs::write(&path, "{\"secret\":\"PRIVATE_STRING\"}\n").unwrap();
    let error = validate(&lease, &path).err().unwrap();
    let json = serde_json::to_string(&error).unwrap();
    assert_eq!(
        json,
        "{\"kind\":\"dataset\",\"error\":{\"kind\":\"invalidRecord\",\"line\":1}}"
    );
    drop(lease);
    let next = controller.begin(view.clone(), "b".into()).unwrap();
    let stop = next.stop_signal();
    stop.store(true, Ordering::Release);
    assert_eq!(validate(&next, &path).err(), Some(Error::Canceled));
    drop(next);
    assert!(controller.begin_recheck(view, "b", "c".into()).is_err());
}

#[test]
fn training_manifest_review_is_view_bound_and_does_not_consume_until_admission() {
    let (_tmp, path) = fixture();
    let (_lifetime, view) = watch::channel(false);
    let (_other, foreign) = watch::channel(false);
    let controller = Arc::new(Controller::default());
    let receipt = check(&controller, &view, &path, "held");
    let facts = controller.review_manifest(&view, "held").unwrap();
    assert_eq!(facts.sha256(), receipt.sha256);
    assert_eq!(
        controller.review_manifest(&foreign, "held").err(),
        Some(Error::Stale)
    );
    assert_eq!(
        controller.review_manifest(&view, "other").err(),
        Some(Error::Stale)
    );
    let (lease, data) = controller
        .begin_recheck(view.clone(), "held", "attempt".into())
        .unwrap();
    assert_eq!(data.manifest(), &facts);
    assert_eq!(
        controller.review_manifest(&view, "held").err(),
        Some(Error::Busy)
    );
    drop(lease);
    assert_eq!(
        controller.review_manifest(&view, "held").err(),
        Some(Error::Stale)
    );
}
