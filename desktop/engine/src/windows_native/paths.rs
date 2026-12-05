//! Windows archive and deployment paths, tested on all hosts. Never interpret
//! an archive member through Windows' device names, alternate streams or aliases.
use std::path::{Path, PathBuf};

fn reserved(stem: &str) -> bool {
    let name = stem
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    if matches!(
        name.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$" | "CLOCK$"
    ) {
        return true;
    }
    ["COM", "LPT"].iter().any(|p| {
        name.strip_prefix(p).is_some_and(|n| {
            matches!(
                n,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        })
    })
}

pub(super) fn normal_member(raw: &[u8]) -> Result<Option<PathBuf>, String> {
    let text = std::str::from_utf8(raw).map_err(|_| "The archive contains a non-UTF-8 path.")?;
    let text = text.strip_prefix("./").unwrap_or(text);
    if text == "." || text.is_empty() {
        return Ok(None);
    }
    let text = text.strip_suffix('/').unwrap_or(text);
    let mut path = PathBuf::new();
    for part in text.split('/') {
        if part.is_empty()
            || part == "."
            || part == ".."
            || part.ends_with(['.', ' '])
            || part
                .chars()
                .any(|c| c.is_control() || r#"\:<>"|?*"#.contains(c))
            || reserved(part)
        {
            return Err("The archive contains a path that is unsafe to install on Windows.".into());
        }
        path.push(part);
    }
    Ok(Some(path))
}

pub(super) fn regular(path: &Path, directory: bool) -> Result<(), String> {
    let md = std::fs::symlink_metadata(path)
        .map_err(|e| format!("Managed component path is unavailable: {e}"))?;
    #[cfg(windows)]
    let reparse = {
        use std::os::windows::fs::MetadataExt;
        md.file_attributes() & windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT
            != 0
    };
    #[cfg(not(windows))]
    let reparse = md.is_symlink();
    if reparse
        || if directory {
            !md.is_dir()
        } else {
            !md.is_file()
        }
    {
        Err("Refusing a redirected or unexpected managed component path.".into())
    } else {
        Ok(())
    }
}

pub(super) fn child_dir(parent: &Path, name: &str) -> Result<PathBuf, String> {
    let path = parent.join(name);
    match std::fs::create_dir(&path) {
        Ok(()) => (),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
        Err(e) => {
            return Err(format!(
                "Could not create the per-user component directory: {e}"
            ))
        }
    }
    regular(&path, true)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_relative_names_rejects_aliases_and_streams() {
        for name in [
            "../out",
            "C:/out",
            "/bin/tool",
            "//host/share",
            r"data\a",
            "a:b",
            "AUX.txt",
            "cli/COM¹.log",
            "CONIN$",
            "dir/file.",
            "dir/trail ",
            "x//y",
            "p/../q",
            "a/./b",
            "a/?",
            "x\0b",
        ] {
            assert!(normal_member(name.as_bytes()).is_err(), "{name:?}");
        }
        assert_eq!(
            normal_member(b"./bin/hipinfo.exe").unwrap(),
            Some(PathBuf::from("bin").join("hipinfo.exe"))
        );
        assert_eq!(normal_member(b".").unwrap(), None);
        assert_eq!(normal_member(b"dir/").unwrap(), Some(PathBuf::from("dir")));
    }
    #[test]
    fn refuses_an_existing_file_in_the_owned_root() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("occupied"), b"x").unwrap();
        assert!(child_dir(d.path(), "occupied").is_err());
        assert_eq!(child_dir(d.path(), "own").unwrap(), d.path().join("own"));
        assert_eq!(child_dir(d.path(), "own").unwrap(), d.path().join("own"));
    }
}
