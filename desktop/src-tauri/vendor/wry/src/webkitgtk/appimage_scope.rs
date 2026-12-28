// Local Rusty Stack integration for the pinned Wry GTK context constructor.
use std::{
    env, fs,
    path::{Path, PathBuf},
};

pub(super) fn current() -> Option<PathBuf> {
    let hint = env::var_os("APPDIR")?;
    let executable = fs::canonicalize(env::current_exe().ok()?).ok()?;
    let root = from_executable(&executable, Path::new(&hint))?;
    assert_eq!(
        env::current_dir().ok().as_deref(),
        Some(root.as_path()),
        "Rusty Stack AppImage must be started through its packaged launcher"
    );
    Some(root)
}

fn from_executable(executable: &Path, hint: &Path) -> Option<PathBuf> {
    // The environment can corroborate our executable's real directory, never
    // choose which host directory WebKit is allowed to mount.
    let usr_bin = executable.parent()?;
    let usr = usr_bin.parent()?;
    let root = usr.parent()?;
    if usr_bin.file_name()? != "bin"
        || usr.file_name()? != "usr"
        || root.parent().is_none()
        || fs::canonicalize(hint).ok()?.as_path() != root
    {
        return None;
    }
    let launcher = root.join("AppRun");
    let helpers = root.join("webkit-processes");
    if !fs::symlink_metadata(launcher).ok()?.file_type().is_file()
        || !fs::symlink_metadata(&helpers).ok()?.file_type().is_dir()
        || !fs::symlink_metadata(helpers.join("WebKitWebProcess"))
            .ok()?
            .file_type()
            .is_file()
    {
        return None;
    }
    Some(root.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn corroborates_exact_packaged_root_but_never_adopts_a_hint() {
        let root = env::temp_dir().join(format!("rusty-appimage-scope-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(root.clone());
        let root = fs::canonicalize(root).unwrap();
        let appdir = root.join("package");
        let executable = appdir.join("usr/bin/rusty-stack-desktop");
        let helpers = appdir.join("webkit-processes");
        fs::create_dir_all(executable.parent().unwrap()).unwrap();
        fs::write(&executable, b"fixture").unwrap();
        fs::create_dir_all(&helpers).unwrap();
        fs::write(helpers.join("WebKitWebProcess"), b"fixture").unwrap();
        fs::write(appdir.join("AppRun"), b"fixture").unwrap();

        assert_eq!(from_executable(&executable, &appdir), Some(appdir.clone()));
        assert_eq!(from_executable(&executable, &root), None);
        assert_eq!(from_executable(Path::new("/usr/bin/other"), &appdir), None);
        fs::remove_dir_all(&helpers).unwrap();
        symlink(&root, helpers).unwrap();
        assert_eq!(from_executable(&executable, &appdir), None);
    }
}
