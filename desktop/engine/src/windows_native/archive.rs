//! Reject every entry type except files and directories. Write bytes through
//! create_new rather than tar's extract API; never materialize an archive link.
use super::paths::{normal_member, regular};
use flate2::read::MultiGzDecoder;
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufReader, Read, Write},
    path::Path,
};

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

pub(super) fn extract_tar(
    source: impl Read,
    dest: &Path,
    expect_bytes: u64,
    expect_members: usize,
    mut on_bytes: impl FnMut(u64) -> Result<(), String>,
    mut after_file: impl FnMut(&Path) -> Result<(), String>,
) -> Result<(), String> {
    let error = |e: std::io::Error| format!("Could not unpack the verified component: {e}");
    regular(dest, true)?;
    let mut arc = tar::Archive::new(MultiGzDecoder::new(BufReader::new(source)));
    let mut seen = HashSet::new();
    let (mut total, mut count) = (0u64, 0usize);
    let mut buf = vec![0u8; 128 * 1024];
    for e in arc.entries().map_err(error)? {
        let mut e = e.map_err(error)?;
        let ty = e.header().entry_type();
        if !ty.is_file() && !ty.is_dir() {
            return Err("The archive contains an unsupported link or special object.".into());
        }
        count = count.checked_add(1).ok_or("Too many archive entries.")?;
        if count > expect_members {
            return Err("The archive entry count exceeds the reviewed package.".into());
        }
        let name = match normal_member(&e.path_bytes())? {
            None if ty.is_dir() => continue,
            None => return Err("A file has no name in the reviewed package.".into()),
            Some(n) => n,
        };
        if !seen.insert(name.to_string_lossy().to_lowercase()) {
            return Err("The archive contains case-colliding paths.".into());
        }
        let full = dest.join(&name);
        if ty.is_dir() {
            fs::create_dir_all(&full).map_err(error)?;
            continue;
        }
        let size = e.size();
        if size > expect_bytes.saturating_sub(total) {
            return Err("Archive expansion exceeds the reviewed package.".into());
        }
        let parent = full.parent().ok_or("Unexpected archive root.")?;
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
            on_bytes(total + actual)?;
        }
        if actual != size {
            return Err("Truncated file in component archive.".into());
        }
        drop(out);
        after_file(&full)?;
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
    use std::io::Seek;

    fn fixture(link: bool) -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        fs::create_dir(d.path().join("payload")).unwrap();
        let out = File::create(d.path().join("sdk.gz")).unwrap();
        let gz = flate2::write::GzEncoder::new(out, flate2::Compression::fast());
        let mut tar = tar::Builder::new(gz);
        let mut h = tar::Header::new_gnu();
        h.set_mode(0o644);
        h.set_size(3);
        tar.append_data(&mut h, "bin/test.exe", &b"abc"[..])
            .unwrap();
        if link {
            let mut h = tar::Header::new_gnu();
            h.set_entry_type(tar::EntryType::Symlink);
            h.set_mode(0o644);
            h.set_size(0);
            tar.append_link(&mut h, "extra", "outside").unwrap();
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
            |n| {
                assert!(n > last);
                last = n;
                Ok(())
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
                |_| {
                    if cancel {
                        Err("Canceled".into())
                    } else {
                        Ok(())
                    }
                },
                |_| Ok(()),
            );
            assert_eq!(r.is_ok(), expect);
            if expect {
                assert_eq!(fs::read(path.join("bin/test.exe")).unwrap(), b"abc");
            }
            assert!(!path.join("extra").exists());
        }
    }
}
