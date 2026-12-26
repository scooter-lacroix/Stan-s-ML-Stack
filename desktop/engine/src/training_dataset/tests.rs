use super::*;
use std::{
    cell::Cell,
    fs::{self, FileTimes},
    os::unix::fs::{symlink, PermissionsExt},
    time::{Duration, UNIX_EPOCH},
};

fn selected(bytes: &[u8]) -> (tempfile::TempDir, PathBuf, Selection) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("private-source.jsonl");
    fs::write(&path, bytes).unwrap();
    let selection = Selection::from_native_selection(&path).unwrap();
    (dir, path, selection)
}

fn error(bytes: &[u8]) -> DatasetError {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("private-source.jsonl");
    fs::write(&path, bytes).unwrap();
    match Selection::from_native_selection(&path) {
        Err(e) => e,
        Ok(selection) => selection.validate(|| false).err().unwrap(),
    }
}

#[test]
fn known_unicode_crlf_and_unterminated_final_row_exact_manifest() {
    let raw = "{\"text\":\"alpha\"}\r\n{\"text\":\"β\\nend\"}";
    let (_dir, path, selection) = selected(raw.as_bytes());
    let result = selection.validate(|| false).unwrap();
    let facts = result.manifest();
    assert_eq!(facts.schema(), DATASET_SCHEMA);
    assert_eq!(facts.bytes(), 36);
    assert_eq!(facts.records(), 2);
    assert_eq!(facts.longest_line_bytes(), 18);
    assert_eq!(
        facts.sha256(),
        "98caa3a18405c66af1099b7839d7270a86ed77dbe734853ef4c12a11f00951a8"
    );
    assert_eq!(fs::read(&path).unwrap(), raw.as_bytes());
    let wire = serde_json::to_value(facts).unwrap();
    assert_eq!(wire.as_object().unwrap().len(), 5);
    let all = format!("{facts:?} {wire}");
    assert!(!all.contains("alpha"));
    assert!(!all.contains("β"));
    assert!(!all.contains("private-source"));
    result.revalidate(|| false).unwrap();
}

#[test]
fn trailing_lf_changes_exact_digest_not_record_count() {
    let (_dir, _, one) = selected(br#"{"text":"row"}"#);
    let (_dir2, _, two) = selected(b"{\"text\":\"row\"}\n");
    let a = one.validate(|| false).unwrap();
    let b = two.validate(|| false).unwrap();
    assert_eq!(a.manifest.records(), 1);
    assert_eq!(b.manifest.records(), 1);
    assert_ne!(a.manifest.sha256(), b.manifest.sha256());
}

#[test]
fn malformed_duplicate_unknown_and_positional_records_are_refused() {
    let invalid = [
        br#"{}"#.as_slice(),
        br#"{"text":""#,
        br#"{"text":"first","text":"second"}"#,
        br#"{"text":"first","\u0074ext":"second"}"#,
        br#"{"text":"first","secret":"hidden"}"#,
        br#"{"text":15}"#,
        br#"{"text":null}"#,
        br#"{"text":["x"]}"#,
        br#"["positional"]"#,
        br#"{"text":"x"} {"text":"y"}"#,
    ];
    for raw in invalid {
        assert_eq!(error(raw), DatasetError::InvalidRecord { line: 1 });
    }
}

#[test]
fn invalid_utf8_empty_whitespace_and_decoded_nul_refused() {
    assert_eq!(error(b""), DatasetError::EmptyDataset);
    assert_eq!(error(b"\n"), DatasetError::InvalidRecord { line: 1 });
    assert_eq!(
        error(b"{\"text\":\"\xff\"}"),
        DatasetError::InvalidUtf8 { line: 1 }
    );
    assert_eq!(
        error(br#"{"text":""}"#),
        DatasetError::EmptyText { line: 1 }
    );
    assert_eq!(
        error(br#"{"text":" \t\n\u2003"}"#),
        DatasetError::EmptyText { line: 1 }
    );
    assert_eq!(
        error(br#"{"text":"abc\u0000def"}"#),
        DatasetError::InvalidText { line: 1 }
    );
    assert!(matches!(
        error(b"{\"text\":\"a\0b\"}"),
        DatasetError::InvalidRecord { line: 1 }
    ));
}

#[test]
fn exact_row_number_and_no_sensitive_parser_diagnostics() {
    let secret = "highly-private-unique-2026";
    let raw = format!("{{\"text\":\"okay\"}}\n{{\"text\":\"{secret}\",\"x\":1}}\n");
    let e = error(raw.as_bytes());
    assert_eq!(e, DatasetError::InvalidRecord { line: 2 });
    let diagnostic = format!("{e:?} {e} {}", serde_json::to_string(&e).unwrap());
    assert!(!diagnostic.contains(secret));
    assert!(!diagnostic.contains("private-source"));
    assert_eq!(
        error(b"{\"text\":\"x\"}\n\n"),
        DatasetError::InvalidRecord { line: 2 }
    );
}

#[test]
fn physical_line_limit_boundary_and_chunk_spanning_utf8() {
    let start = b"{\"text\":\"";
    let end = b"\"}";
    let fill = MAX_LINE_BYTES - start.len() - end.len();
    let mut raw = Vec::new();
    raw.extend_from_slice(start);
    raw.extend(std::iter::repeat_n(b'a', fill));
    raw.extend_from_slice(end);
    assert_eq!(raw.len(), MAX_LINE_BYTES);
    let (_d, _, selection) = selected(&raw);
    let receipt = selection.validate(|| false).unwrap();
    assert_eq!(receipt.manifest.longest_line_bytes(), MAX_LINE_BYTES as u32);
    raw.insert(start.len(), b'a');
    assert_eq!(error(&raw), DatasetError::LineTooLong { line: 1 });
    // Split a multibyte character across the physical read boundary.
    let mut multi = Vec::new();
    multi.extend_from_slice(start);
    multi.extend(std::iter::repeat_n(b'b', READ_BYTES - start.len() - 1));
    multi.extend_from_slice("β".as_bytes());
    multi.extend_from_slice(end);
    let (_d, _, selection) = selected(&multi);
    assert_eq!(selection.validate(|| false).unwrap().manifest.records(), 1);
}

#[test]
fn record_limit_boundary_real_temp_file_repeat_rows_valid() {
    let row = b"{\"text\":\"repeat\"}\n";
    let mut bytes = row.repeat(MAX_RECORDS as usize);
    let (_d, _, selection) = selected(&bytes);
    assert_eq!(
        selection.validate(|| false).unwrap().manifest.records(),
        MAX_RECORDS
    );
    bytes.extend_from_slice(row);
    assert_eq!(
        error(&bytes),
        DatasetError::TooManyRecords {
            line: MAX_RECORDS + 1
        }
    );
}

#[test]
fn oversized_sparse_file_rejected_at_selection_without_reading() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("oversized.jsonl");
    let f = File::create(&p).unwrap();
    f.set_len(MAX_DATASET_BYTES + 1).unwrap();
    assert_eq!(
        Selection::from_native_selection(&p).err().unwrap(),
        DatasetError::TooLarge
    );
}

#[test]
fn symlink_leaf_and_ancestor_never_selected() {
    let (d, path, _selection) = selected(br#"{"text":"untouched"}"#);
    let link = d.path().join("alias");
    symlink(&path, &link).unwrap();
    assert_eq!(
        Selection::from_native_selection(&link).err().unwrap(),
        DatasetError::UnsafeSource
    );
    let nested = d.path().join("sub");
    fs::create_dir(&nested).unwrap();
    fs::write(nested.join("data.jsonl"), b"{\"text\":\"untouched\"}").unwrap();
    let parent_link = d.path().join("linked-dir");
    symlink(&nested, &parent_link).unwrap();
    assert_eq!(
        Selection::from_native_selection(&parent_link.join("data.jsonl"))
            .err()
            .unwrap(),
        DatasetError::UnsafeSource
    );
}

#[test]
fn reject_hardlink_directory_fifo_and_bad_selection() {
    let (d, path, _selection) = selected(br#"{"text":"row"}"#);
    let alias = d.path().join("hard");
    fs::hard_link(&path, &alias).unwrap();
    assert_eq!(
        Selection::from_native_selection(&alias).err().unwrap(),
        DatasetError::UnsafeSource
    );
    assert_eq!(
        Selection::from_native_selection(d.path()).err().unwrap(),
        DatasetError::UnsafeSource
    );
    let fifo = d.path().join("fifo");
    let raw = CString::new(fifo.as_os_str().as_bytes()).unwrap();
    // SAFETY: new disposable path, never opened as data I/O.
    assert_eq!(unsafe { libc::mkfifo(raw.as_ptr(), 0o600) }, 0);
    assert_eq!(
        Selection::from_native_selection(&fifo).err().unwrap(),
        DatasetError::UnsafeSource
    );
    assert_eq!(
        Selection::from_native_selection(Path::new("relative.jsonl"))
            .err()
            .unwrap(),
        DatasetError::InvalidSelection
    );
    assert_eq!(
        Selection::from_native_selection(&d.path().join("sub/../private-source.jsonl"))
            .err()
            .unwrap(),
        DatasetError::InvalidSelection
    );
    let trailing = PathBuf::from(format!("{}/", path.display()));
    assert_eq!(
        Selection::from_native_selection(&trailing).err().unwrap(),
        DatasetError::InvalidSelection
    );
    for bad in [
        format!("{}/.", path.display()),
        format!("{}/./private-source.jsonl", d.path().display()),
        format!("{}//private-source.jsonl", d.path().display()),
    ] {
        assert_eq!(
            Selection::from_native_selection(Path::new(&bad))
                .err()
                .unwrap(),
            DatasetError::InvalidSelection
        );
    }
    // Original canonical lexical selection remains accepted after removing
    // the deliberate hard link, independently of rejected aliases.
    fs::remove_file(&alias).unwrap();
    assert!(Selection::from_native_selection(&path).is_ok());
}

#[test]
fn unreadable_regular_file_no_data_read() {
    let (_d, path, _selection) = selected(br#"{"text":"private"}"#);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o0)).unwrap();
    let chosen = Selection::from_native_selection(&path).unwrap();
    let result = chosen.validate(|| false);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(result.err().unwrap(), DatasetError::Unavailable);
}

#[test]
fn swapped_leaf_refuses_even_if_new_bytes_identical() {
    let (d, path, selection) = selected(br#"{"text":"unchanged"}"#);
    let held = d.path().join("original");
    fs::rename(&path, &held).unwrap();
    fs::write(&path, br#"{"text":"unchanged"}"#).unwrap();
    assert_eq!(
        selection.validate(|| false).err().unwrap(),
        DatasetError::Changed
    );
    assert_eq!(fs::read(held).unwrap(), br#"{"text":"unchanged"}"#);
}

#[test]
fn swapped_ancestor_refuses_not_retargeted_through_symlink() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("selected");
    fs::create_dir(&dir).unwrap();
    let path = dir.join("data.jsonl");
    fs::write(&path, br#"{"text":"original"}"#).unwrap();
    let selection = Selection::from_native_selection(&path).unwrap();
    let retained = d.path().join("retained");
    fs::rename(&dir, &retained).unwrap();
    let foreign = d.path().join("replacement");
    fs::create_dir(&foreign).unwrap();
    fs::write(foreign.join("data.jsonl"), br#"{"text":"different"}"#).unwrap();
    symlink(&foreign, &dir).unwrap();
    assert_eq!(
        selection.validate(|| false).err().unwrap(),
        DatasetError::Changed
    );
    assert_eq!(
        fs::read(retained.join("data.jsonl")).unwrap(),
        br#"{"text":"original"}"#
    );
    assert_eq!(
        fs::read(foreign.join("data.jsonl")).unwrap(),
        br#"{"text":"different"}"#
    );
}

#[test]
fn in_place_same_size_change_invalidates_review_with_deterministic_timestamp() {
    let (_d, path, selection) = selected(br#"{"text":"a"}"#);
    let reviewed = selection.validate(|| false).unwrap();
    fs::write(&path, br#"{"text":"b"}"#).unwrap();
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.set_times(FileTimes::new().set_modified(UNIX_EPOCH + Duration::from_secs(1000)))
        .unwrap();
    assert_eq!(reviewed.revalidate(|| false), Err(DatasetError::Changed));
}

#[test]
fn file_replacement_during_validation_after_first_record_refused() {
    let raw = b"{\"text\":\"same\"}\n".repeat(4000);
    let (d, path, selection) = selected(&raw);
    let held = d.path().join("old");
    let calls = Cell::new(0);
    let result = selection.validate(|| {
        calls.set(calls.get() + 1);
        // scan: pre-check, post-reader, read-before/after, record checks.
        // This runs in the middle of an actual multi-chunk read.
        if calls.get() == 8 {
            fs::rename(&path, &held).unwrap();
            fs::write(&path, &raw).unwrap();
        }
        false
    });
    assert!(calls.get() >= 8);
    assert_eq!(result.err().unwrap(), DatasetError::Changed);
    assert_eq!(fs::read(&held).unwrap(), raw);
}

#[test]
fn growth_during_validation_refused_before_hash_receipt() {
    let raw = b"{\"text\":\"grow\"}\n".repeat(4000);
    let (_d, path, selection) = selected(&raw);
    let calls = Cell::new(0);
    let result = selection.validate(|| {
        calls.set(calls.get() + 1);
        if calls.get() == 8 {
            let mut f = OpenOptions::new().append(true).open(&path).unwrap();
            use std::io::Write;
            f.write_all(b"{\"text\":\"extra\"}\n").unwrap();
        }
        false
    });
    assert!(calls.get() >= 8);
    assert_eq!(result.err().unwrap(), DatasetError::Changed);
}

#[test]
fn cancellation_before_and_during_real_validation_discards_receipt() {
    let raw = b"{\"text\":\"cancel\"}\n".repeat(4000);
    let (_d, _, selection) = selected(&raw);
    assert_eq!(
        selection.validate(|| true).err().unwrap(),
        DatasetError::Canceled
    );
    let (_d, path, selection) = selected(&raw);
    let calls = Cell::new(0);
    let result = selection.validate(|| {
        calls.set(calls.get() + 1);
        calls.get() == 12
    });
    assert_eq!(result.err().unwrap(), DatasetError::Canceled);
    assert_eq!(fs::read(&path).unwrap(), raw);
    let complete = Selection::from_native_selection(&path)
        .unwrap()
        .validate(|| false)
        .unwrap();
    assert_eq!(complete.revalidate(|| true), Err(DatasetError::Canceled));
}

#[test]
fn truncation_during_actual_multi_chunk_scan_refused() {
    let raw = b"{\"text\":\"truncate\"}\n".repeat(4000);
    let (_d, path, selection) = selected(&raw);
    let calls = Cell::new(0);
    let result = selection.validate(|| {
        calls.set(calls.get() + 1);
        if calls.get() == 8 {
            OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(READ_BYTES as u64)
                .unwrap();
        }
        false
    });
    assert!(calls.get() >= 8);
    assert_eq!(result.err().unwrap(), DatasetError::Changed);
}

#[test]
fn parent_directory_replaced_during_scan_refused_even_with_identical_bytes() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("original");
    fs::create_dir(&dir).unwrap();
    let path = dir.join("data.jsonl");
    let raw = b"{\"text\":\"parent\"}\n".repeat(4000);
    fs::write(&path, &raw).unwrap();
    let selection = Selection::from_native_selection(&path).unwrap();
    let kept = d.path().join("retained");
    let calls = Cell::new(0);
    let result = selection.validate(|| {
        calls.set(calls.get() + 1);
        if calls.get() == 8 {
            fs::rename(&dir, &kept).unwrap();
            fs::create_dir(&dir).unwrap();
            fs::write(&path, &raw).unwrap();
        }
        false
    });
    assert!(calls.get() >= 8);
    assert_eq!(result.err().unwrap(), DatasetError::Changed);
    assert_eq!(fs::read(kept.join("data.jsonl")).unwrap(), raw);
}

#[test]
fn new_hardlink_after_review_invalidates_receipt() {
    let (d, path, selection) = selected(br#"{"text":"row"}"#);
    let reviewed = selection.validate(|| false).unwrap();
    fs::hard_link(&path, d.path().join("new-link")).unwrap();
    assert_eq!(reviewed.revalidate(|| false), Err(DatasetError::Changed));
}

#[test]
fn staged_dataset_exact_bytes_sealed_and_independent_workers() {
    let raw = b"{\"text\":\"approved one\"}\n{\"text\":\"approved two\"}\n";
    let (_dir, path, selection) = selected(raw);
    let reviewed = selection.validate(|| false).unwrap();
    let manifest = reviewed.manifest().clone();
    let stage = reviewed.stage_for_training(|| false).unwrap();
    assert_eq!(stage.manifest(), &manifest);
    assert_eq!(fs::read(&path).unwrap(), raw);
    // Later source replacement is irrelevant to the already sealed stage.
    fs::write(&path, b"{\"text\":\"unapproved\"}\n").unwrap();
    assert_eq!(stage.file.metadata().unwrap().mode() & 0o777, 0o600);
    let mut reader = stage.open_reader().unwrap();
    let mut one = [0; 1];
    reader.read_exact(&mut one).unwrap();
    assert_eq!(one, [b'{']);
    let mut second = stage.open_reader().unwrap();
    let mut bytes = Vec::new();
    second.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, raw);
    // No production command or training capability claimed: this real
    // native child fixture proves independent exact stdin handoff only.
    let output = std::process::Command::new("/bin/cat")
        .env_clear()
        .stdin(std::process::Stdio::from(stage.open_reader().unwrap()))
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(output.stdout, raw);
    assert!(output.stderr.is_empty());
    assert!(stage.file.set_len(1).is_err());
    let mut writable_handle = &stage.file;
    assert!(writable_handle.write_all(b"x").is_err());
}

#[test]
fn changed_review_never_publishes_stage() {
    let (_d, p, selection) = selected(b"{\"text\":\"alpha\"}\n");
    let reviewed = selection.validate(|| false).unwrap();
    fs::write(p, b"{\"text\":\"omega\"}\n").unwrap();
    assert_eq!(
        reviewed.stage_for_training(|| false).err(),
        Some(DatasetError::Changed)
    );
}

#[test]
fn stage_cancellation_never_publishes_stage_or_changes_source() {
    let raw = b"{\"text\":\"one\"}\n";
    let (_d, p, selection) = selected(raw);
    let reviewed = selection.validate(|| false).unwrap();
    assert_eq!(
        reviewed.stage_for_training(|| true).err(),
        Some(DatasetError::Canceled)
    );
    assert_eq!(fs::read(p).unwrap(), raw);
}

#[test]
fn cancel_during_stage_copy_discards_unpublished_bytes() {
    let raw = b"{\"text\":\"first\"}\n".repeat(5000);
    let (_d, p, selection) = selected(&raw);
    // Exercise the exact private scan/copy path with a held, synthetic
    // anonymous stage descriptor. Cancel only after a real partial write.
    let mut stage = tempfile::tempfile().unwrap();
    let observed = stage.try_clone().unwrap();
    let checks = Cell::new(0);
    let err = selection.scan(
        &mut || {
            checks.set(checks.get() + 1);
            observed.metadata().unwrap().len() > 0
        },
        Some(&mut stage),
    );
    assert_eq!(err.err(), Some(DatasetError::Canceled));
    let copied = stage.metadata().unwrap().len();
    assert!(copied > 0 && copied < raw.len() as u64);
    // Repeat via the public method. Its one additional initial cancel
    // check precedes the exact same scanner callback sequence.
    let cutoff = checks.get() + 1;
    let reviewed = selection.validate(|| false).unwrap();
    let public_checks = Cell::new(0);
    let err = reviewed.stage_for_training(|| {
        public_checks.set(public_checks.get() + 1);
        public_checks.get() >= cutoff
    });
    assert_eq!(err.err(), Some(DatasetError::Canceled));
    assert_eq!(public_checks.get(), cutoff);
    assert_eq!(fs::read(p).unwrap(), raw);
}
