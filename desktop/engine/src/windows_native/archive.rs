//! Reject every entry type except files and directories. Write bytes through
//! create_new rather than tar's extract API; never materialize an archive link.
use super::{
    install_lifecycle::{check_install_request, hex, PreparationError},
    paths::{normal_member, regular},
    InstallProgress, Observer,
};
use flate2::read::MultiGzDecoder;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufReader, Read, Seek, Write},
    path::Path,
    time::{Duration, Instant},
};
use tokio::sync::watch;

#[cfg(windows)]
pub(super) fn lease_tar(path: &Path, expected_bytes: u64) -> Result<File, String> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ,
    };

    // Windows has already saved and assessed the attachment. Deny write and
    // delete access from now through extraction, including opens via aliases.
    // Inspect the handle rather than checking a path before following it.
    let file = fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(|e| format!("Could not hold the downloaded SDK archive for verification: {e}"))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("Could not inspect the downloaded SDK archive: {e}"))?;
    if !meta.is_file() || meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err("The downloaded SDK archive is not a regular non-reparse file.".into());
    }
    if meta.len() != expected_bytes {
        return Err("The approved SDK archive length does not match the reviewed package.".into());
    }
    Ok(file)
}

pub(super) struct ReviewedArchive<'a> {
    pub sha256: &'a str,
    pub expanded_bytes: u64,
    pub members: usize,
    pub critical_files: &'a [(&'a str, &'a str)],
}

fn hash_stream<E: From<String>>(
    input: &mut impl Read,
    expected: &str,
    mut check: impl FnMut() -> Result<(), E>,
) -> Result<(), E> {
    let mut buf = vec![0; 256 * 1024];
    let mut sha = Sha256::new();
    loop {
        check()?;
        let n = input.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    if hex(&sha.finalize()) != expected {
        return Err(
            "The selected file does not match the pinned SHA-256. Nothing will execute."
                .to_owned()
                .into(),
        );
    }
    Ok(())
}

pub(super) fn hash_file<E: From<String>>(
    path: &Path,
    expected: &str,
    check: impl FnMut() -> Result<(), E>,
) -> Result<(), E> {
    regular(path, false)?;
    let mut input = File::open(path).map_err(|e| e.to_string())?;
    hash_stream(&mut input, expected, check)
}

pub(super) fn validate_files<E: From<String>>(
    payload: &Path,
    files: &[(&str, &str)],
    mut check: impl FnMut() -> Result<(), E>,
) -> Result<(), E> {
    for (path, sha) in files {
        hash_file(&payload.join(path), sha, &mut check)?;
    }
    Ok(())
}

// The caller owns the reviewed input handle. Rehash, rewind, and extract
// that same handle; no pathname reopen or change to attachment policy.
pub(super) fn prepare_reviewed_tar(
    mut source: impl Read + Seek,
    dest: &Path,
    reviewed: ReviewedArchive<'_>,
    cancel: &watch::Receiver<bool>,
    observer: &Observer,
    mark_file: impl FnMut(&Path) -> Result<(), String>,
) -> Result<(), PreparationError> {
    let pulse = |stage, done, total| observer(InstallProgress { stage, done, total });
    let check = || check_install_request(cancel);
    check()?;
    pulse("Rechecking the approved bytes", 0, None);
    hash_stream(&mut source, reviewed.sha256, check)?;
    source
        .rewind()
        .map_err(|e| format!("Could not rewind the verified SDK archive: {e}"))?;
    check()?;

    let mut last = Instant::now();
    pulse("Unpacking AMD SDK", 0, Some(reviewed.expanded_bytes));
    extract_tar(
        source,
        dest,
        reviewed.expanded_bytes,
        reviewed.members,
        check,
        |n| {
            if last.elapsed() >= Duration::from_millis(250) {
                pulse("Unpacking AMD SDK", n, Some(reviewed.expanded_bytes));
                last = Instant::now();
            }
        },
        mark_file,
    )?;
    check()?;
    pulse("Verifying extracted SDK files", 0, None);
    validate_files(dest, reviewed.critical_files, check)
}

fn extract_tar(
    source: impl Read,
    dest: &Path,
    expect_bytes: u64,
    expect_members: usize,
    mut check: impl FnMut() -> Result<(), PreparationError>,
    mut on_bytes: impl FnMut(u64),
    mut after_file: impl FnMut(&Path) -> Result<(), String>,
) -> Result<(), PreparationError> {
    let error = |e: std::io::Error| format!("Could not unpack the verified component: {e}");
    check()?;
    regular(dest, true)?;
    let mut arc = tar::Archive::new(MultiGzDecoder::new(BufReader::new(source)));
    let mut seen = HashSet::new();
    let (mut total, mut count) = (0u64, 0usize);
    let mut buf = vec![0u8; 128 * 1024];
    for e in arc.entries().map_err(error)? {
        let mut e = e.map_err(error)?;
        // Preserve errors from an already parsed header before the next
        // cancellation checkpoint; no more staging I/O is admitted yet.
        let ty = e.header().entry_type();
        if !ty.is_file() && !ty.is_dir() {
            return Err("The archive contains an unsupported link or special object.".into());
        }
        count = count.checked_add(1).ok_or("Too many archive entries.")?;
        if count > expect_members {
            return Err("The archive entry count exceeds the reviewed package.".into());
        }
        let name = match normal_member(&e.path_bytes())? {
            None if ty.is_dir() => {
                check()?;
                continue;
            }
            None => return Err("A file has no name in the reviewed package.".into()),
            Some(n) => n,
        };
        if !seen.insert(name.to_string_lossy().to_lowercase()) {
            return Err("The archive contains case-colliding paths.".into());
        }
        let full = dest.join(&name);
        if ty.is_dir() {
            check()?;
            fs::create_dir_all(&full).map_err(error)?;
            continue;
        }
        let size = e.size();
        if size > expect_bytes.saturating_sub(total) {
            return Err("Archive expansion exceeds the reviewed package.".into());
        }
        let parent = full.parent().ok_or("Unexpected archive root.")?;
        check()?;
        fs::create_dir_all(parent).map_err(error)?;
        let mut out = File::create_new(&full).map_err(error)?;
        let mut actual = 0;
        loop {
            let n = e.read(&mut buf).map_err(error)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n]).map_err(error)?;
            actual += n as u64;
            check()?;
            on_bytes(total + actual);
        }
        if actual != size {
            return Err("Truncated file in component archive.".into());
        }
        drop(out);
        after_file(&full)?;
        check()?;
        total += size;
    }
    if (count, total) != (expect_members, expect_bytes) {
        return Err("The unpacked SDK does not match its reviewed inventory.".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(link: bool) -> tempfile::TempDir {
        archive_fixture(link, false)
    }

    fn archive_fixture(link: bool, two_files: bool) -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        fs::create_dir(d.path().join("payload")).unwrap();
        let out = File::create(d.path().join("sdk.gz")).unwrap();
        let gz = flate2::write::GzEncoder::new(out, flate2::Compression::fast());
        let mut tar = tar::Builder::new(gz);
        if link {
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(tar::EntryType::Symlink);
            h.set_mode(0o644);
            h.set_size(0);
            tar.append_link(&mut h, "extra", "outside").unwrap();
        }
        let mut h = tar::Header::new_gnu();
        h.set_mode(0o644);
        h.set_size(3);
        tar.append_data(&mut h, "bin/test.exe", &b"abc"[..])
            .unwrap();
        if two_files {
            let mut h = tar::Header::new_gnu();
            h.set_mode(0o644);
            h.set_size(3);
            tar.append_data(&mut h, "bin/extra.txt", &b"xyz"[..])
                .unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap();
        d
    }
    #[test]
    fn extracts_the_verified_open_stream_after_rewind() {
        let d = fixture(false);
        let source = d.path().join("sdk.gz");
        let path = d.path().join("payload");
        let expected = fs::read(&source).unwrap();
        #[cfg(windows)]
        let mut input = lease_tar(&source, expected.len() as u64).unwrap();
        #[cfg(not(windows))]
        let mut input = File::open(&source).unwrap();

        let mut reviewed = Vec::new();
        input.read_to_end(&mut reviewed).unwrap();
        assert_eq!(reviewed, expected);

        #[cfg(unix)]
        {
            // A path reopened after verification would read these wrong bytes.
            fs::rename(&source, d.path().join("reviewed.gz")).unwrap();
            fs::write(&source, b"wrong bytes").unwrap();
        }
        input.rewind().unwrap();
        let mut last = 0;
        let mut marked = Vec::new();
        extract_tar(
            input,
            &path,
            3,
            1,
            || Ok(()),
            |n| {
                assert!(n > last);
                last = n;
            },
            |file| {
                marked.push(file.to_owned());
                Ok(())
            },
        )
        .unwrap();
        let extracted = path.join("bin").join("test.exe");
        assert_eq!(last, 3);
        assert_eq!(marked.as_slice(), std::slice::from_ref(&extracted));
        assert_eq!(fs::read(extracted).unwrap(), b"abc");
    }

    #[cfg(windows)]
    #[test]
    fn archive_lease_refuses_conflicting_writers_and_removal() {
        use windows_sys::Win32::Foundation::ERROR_SHARING_VIOLATION;

        let d = fixture(false);
        let source = d.path().join("sdk.gz");
        let other = d.path().join("other.gz");
        let size = fs::metadata(&source).unwrap().len();
        assert!(lease_tar(&source, size - 1).is_err());

        let writer = fs::OpenOptions::new().write(true).open(&source).unwrap();
        assert!(lease_tar(&source, size).is_err());
        drop(writer);

        let lease = lease_tar(&source, size).unwrap();
        let error = fs::OpenOptions::new()
            .write(true)
            .open(&source)
            .unwrap_err();
        assert_eq!(error.raw_os_error(), Some(ERROR_SHARING_VIOLATION as i32));
        assert!(fs::rename(&source, &other).is_err());
        assert!(fs::remove_file(&source).is_err());
        drop(lease);

        fs::rename(&source, &other).unwrap();
        fs::remove_file(&other).unwrap();
    }

    #[test]
    fn strict_inventory_and_cancellation() {
        for (link, bytes, count, cancel, expect) in [
            (false, 3, 1, false, true),
            (false, 2, 1, false, false),
            (false, 3, 2, false, false),
            (true, 3, 2, false, false),
            (false, 3, 1, true, false),
        ] {
            let d = fixture(link);
            let path = d.path().join("payload");
            let r = extract_tar(
                File::open(d.path().join("sdk.gz")).unwrap(),
                &path,
                bytes,
                count,
                || {
                    if cancel {
                        Err(PreparationError::Canceled)
                    } else {
                        Ok(())
                    }
                },
                |_| (),
                |_| Ok(()),
            );
            assert_eq!(r.is_ok(), expect);
            if expect {
                assert_eq!(fs::read(path.join("bin/test.exe")).unwrap(), b"abc");
            }
            assert!(!path.join("extra").exists());
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PreparationCase {
        CancelRehash,
        CancelUnpack,
        CancelCritical,
        OwnerLost,
        ReadErrorRacingCancel,
        InvalidHeaderRacingCancel,
        Ready,
    }

    struct ObservedArchive {
        input: File,
        missing: std::path::PathBuf,
        request: Option<watch::Sender<bool>>,
        rewound: bool,
        case: PreparationCase,
    }

    impl Read for ObservedArchive {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            use PreparationCase::*;
            if self.rewound && self.case == ReadErrorRacingCancel {
                // Run genuine filesystem I/O while cancellation races this
                // exact extractor read, not a separate error-inference check.
                self.request.as_ref().unwrap().send(true).unwrap();
                return File::open(&self.missing).map(|_| 0);
            }
            let n = self.input.read(buf)?;
            if n != 0 && self.rewound && self.case == InvalidHeaderRacingCancel {
                self.request.as_ref().unwrap().send(true).unwrap();
            } else if n != 0 && !self.rewound {
                match self.case {
                    CancelRehash => self.request.as_ref().unwrap().send(true).unwrap(),
                    OwnerLost => drop(self.request.take()),
                    _ => (),
                }
            }
            Ok(n)
        }
    }

    impl Seek for ObservedArchive {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            let result = self.input.seek(pos)?;
            if pos == std::io::SeekFrom::Start(0) {
                self.rewound = true;
            }
            Ok(result)
        }
    }

    #[tokio::test]
    async fn reviewed_archive_worker_keeps_real_failures_and_cancels_only_clean_staging() {
        use super::super::{install_lifecycle::run_blocking, store};
        use PreparationCase::*;
        for case in [
            CancelRehash,
            CancelUnpack,
            CancelCritical,
            OwnerLost,
            ReadErrorRacingCancel,
            InvalidHeaderRacingCancel,
            Ready,
        ] {
            let invalid_header = case == InvalidHeaderRacingCancel;
            let input = archive_fixture(invalid_header, true);
            let input_path = input.path().join("sdk.gz");
            let archive_digest = hex(&Sha256::digest(fs::read(&input_path).unwrap()));
            let critical_digest = hex(&Sha256::digest(b"abc"));

            let home = tempfile::tempdir().unwrap();
            let root = store::directory(home.path(), "rocm", "10.2.0", true)
                .unwrap()
                .unwrap();
            let _lease = store::lease(&root, true).unwrap();
            let previous = store::Stage::new(&root)
                .unwrap()
                .publish(&root, "rocm", "10.2.0")
                .unwrap();
            fs::write(previous.join("prior.txt"), b"previous installation").unwrap();
            let pointer = fs::read(root.join("current.json")).unwrap();
            let stage = store::Stage::new(&root).unwrap();
            let generation = stage.dir.path().to_owned();
            let payload = stage.payload.clone();
            fs::write(stage.work.join("owned.tmp"), b"inactive stage").unwrap();
            let missing = stage.work.join("does-not-exist");
            let io_error = File::open(&missing).unwrap_err().to_string();

            let (request, cancel) = watch::channel(false);
            let _request_lifetime = (case != OwnerLost).then(|| request.clone());
            let mark_request = (case == CancelUnpack).then(|| request.clone());
            let check_request = (case == CancelCritical).then(|| request.clone());
            let source = ObservedArchive {
                input: File::open(&input_path).unwrap(),
                missing,
                request: Some(request),
                rewound: false,
                case,
            };
            let token = cancel.clone();
            let placed = payload.clone();
            let prepared = run_blocking(move || {
                prepare_reviewed_tar(
                    source,
                    &payload,
                    ReviewedArchive {
                        sha256: &archive_digest,
                        expanded_bytes: 6,
                        members: if invalid_header { 3 } else { 2 },
                        critical_files: &[("bin/test.exe", &critical_digest)],
                    },
                    &token,
                    &move |progress| {
                        if progress.stage == "Verifying extracted SDK files" {
                            if let Some(request) = &check_request {
                                assert_eq!(fs::read(placed.join("bin/test.exe")).unwrap(), b"abc");
                                assert_eq!(fs::read(placed.join("bin/extra.txt")).unwrap(), b"xyz");
                                request.send(true).unwrap();
                            }
                        }
                    },
                    |path| {
                        if let Some(request) = &mark_request {
                            assert_eq!(fs::read(path).unwrap(), b"abc");
                            assert!(!payload.join("bin/extra.txt").exists());
                            request.send(true).unwrap();
                        }
                        Ok(())
                    },
                )
            })
            .await;

            // The exact worker has joined and released its files; only the
            // real stage transaction can turn a typed cancel into a receipt.
            if case == Ready {
                assert_eq!(prepared, Ok(()));
                let next = stage
                    .finish(&root, "rocm", "10.2.0", prepared, || {
                        check_install_request(&cancel)
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(fs::read(next.join("bin/extra.txt")).unwrap(), b"xyz");
                assert_eq!(store::current(&root, "rocm", "10.2.0").unwrap(), Some(next));
                continue;
            }
            let payload = &stage.payload;
            match case {
                CancelRehash => {
                    assert!(!payload.join("bin").exists());
                    assert_eq!(prepared, Err(PreparationError::Canceled));
                }
                CancelUnpack => {
                    assert_eq!(fs::read(payload.join("bin/test.exe")).unwrap(), b"abc");
                    assert!(!payload.join("bin/extra.txt").exists());
                    assert_eq!(prepared, Err(PreparationError::Canceled));
                }
                CancelCritical => assert_eq!(prepared, Err(PreparationError::Canceled)),
                OwnerLost => {
                    assert!(!*cancel.borrow());
                    assert!(
                        matches!(&prepared, Err(PreparationError::Failed(reason)) if reason.contains("request closed"))
                    );
                }
                ReadErrorRacingCancel => {
                    assert!(*cancel.borrow());
                    assert!(
                        matches!(&prepared, Err(PreparationError::Failed(reason)) if reason.contains(&io_error))
                    );
                }
                InvalidHeaderRacingCancel => {
                    assert!(*cancel.borrow());
                    assert!(!payload.join("bin").exists());
                    assert!(
                        matches!(&prepared, Err(PreparationError::Failed(reason)) if reason.contains("unsupported link or special object"))
                    );
                }
                Ready => unreachable!(),
            }
            let outcome = stage.finish(&root, "rocm", "10.2.0", prepared, || {
                panic!("interrupted preparation must not reach the publication guard")
            });
            match case {
                OwnerLost => {
                    assert!(matches!(outcome, Err(reason) if reason.contains("request closed")))
                }
                ReadErrorRacingCancel => {
                    assert!(matches!(outcome, Err(reason) if reason.contains(&io_error)))
                }
                InvalidHeaderRacingCancel => assert!(
                    matches!(outcome, Err(reason) if reason.contains("unsupported link or special object"))
                ),
                _ => assert_eq!(outcome, Ok(None), "{case:?}"),
            }
            assert!(!generation.exists());
            assert_eq!(fs::read(root.join("current.json")).unwrap(), pointer);
            assert_eq!(
                fs::read(previous.join("prior.txt")).unwrap(),
                b"previous installation"
            );
            assert_eq!(
                store::current(&root, "rocm", "10.2.0").unwrap(),
                Some(previous)
            );
            assert!(
                store::lease(&root, false).is_err(),
                "the original operation still holds its lease"
            );
        }
    }
}
