//! AppRun's environment belongs to the bundled WebView, not the user's
//! Rusty Stack installation. Scrub only the host-bound child command.
use std::{
    env,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
    sync::OnceLock,
};
use tokio::process::Command;

// Path injection from AppRun and linuxdeploy-plugin-gtk. Do not remove e.g.
// ROCm/HIP variables or genuine host paths from mixed lists.
const PATH_LISTS: &[&str] = &[
    "PATH",
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "PERLLIB",
    "XDG_DATA_DIRS",
    "QT_PLUGIN_PATH",
    "GST_PLUGIN_SYSTEM_PATH",
    "GST_PLUGIN_SYSTEM_PATH_1_0",
    "GSETTINGS_SCHEMA_DIR",
    "GI_TYPELIB_PATH",
    "GIO_EXTRA_MODULES",
    "GTK_PATH",
];
const SINGLE_PATHS: &[&str] = &[
    "PYTHONHOME",
    "GIO_MODULE_DIR",
    "GTK_EXE_PREFIX",
    "GTK_DATA_PREFIX",
    "GTK_IM_MODULE_FILE",
];

struct AppDir {
    raw: PathBuf,
    canonical: PathBuf,
}

impl AppDir {
    fn detect(raw: PathBuf, exe: &Path) -> Option<Self> {
        if !raw.is_absolute() {
            return None;
        }
        let canonical = raw.canonicalize().ok()?;
        // A bare APPDIR env var can be inherited by an unrelated application.
        // Require the actual running executable to be inside the standard
        // Tauri AppDir binary directory and the launcher to exist.
        let bin_dir = canonical.join("usr/bin");
        if exe.parent()? != bin_dir || !canonical.join("AppRun").is_file() {
            return None;
        }
        Some(Self { raw, canonical })
    }

    fn contains(&self, path: &Path) -> bool {
        path.starts_with(&self.raw) || path.starts_with(&self.canonical)
    }

    fn list_edit(&self, value: &OsStr) -> Option<Option<OsString>> {
        let mut removed = false;
        let paths = env::split_paths(value)
            .filter(|path| {
                let inside = self.contains(path);
                removed |= inside;
                !inside
            })
            .collect::<Vec<_>>();
        if !removed {
            return None; // Do not rewrite unchanged host settings.
        }
        if paths.iter().all(|path| path.as_os_str().is_empty()) {
            // AppRun appends ":" when the original list is absent. In such a
            // list a leftover empty component would mean the working directory.
            return Some(None);
        }
        // Every path came from split_paths on this Unix platform, so it can
        // be rejoined without loss (including non-UTF-8 filenames).
        Some(env::join_paths(paths).ok())
    }
}

pub(crate) fn clean_appimage_environment(command: &mut Command) {
    static APP_DIR: OnceLock<Option<AppDir>> = OnceLock::new();
    let Some(appdir) = APP_DIR.get_or_init(|| {
        env::var_os("APPDIR").and_then(|raw| AppDir::detect(raw.into(), &env::current_exe().ok()?))
    }) else {
        return;
    };

    for key in PATH_LISTS {
        if let Some(edit) = env::var_os(key).and_then(|value| appdir.list_edit(&value)) {
            match edit {
                Some(value) => {
                    command.env(key, value);
                }
                None => {
                    command.env_remove(key);
                }
            }
        }
    }

    // This linuxdeploy GTK hook replaces (rather than prepends) GTK_THEME.
    if env::var_os("GTK_DATA_PREFIX").is_some_and(|p| appdir.contains(Path::new(&p))) {
        command.env_remove("GTK_THEME");
    }
    for key in SINGLE_PATHS {
        if env::var_os(key).is_some_and(|p| appdir.contains(Path::new(&p))) {
            command.env_remove(key);
        }
    }
    for key in ["APPDIR", "APPIMAGE", "ARGV0", "OWD"] {
        command.env_remove(key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn example() -> AppDir {
        AppDir {
            raw: "/tmp/Stack AppDir".into(),
            canonical: "/mnt/resolved".into(),
        }
    }

    #[test]
    fn cleans_appdir_prefixes_without_dropping_rocm_or_similar_looking_paths() {
        let dir = example();
        let mixed = OsStr::new("/tmp/Stack AppDir/usr/lib/:/opt/rocm/lib:/mnt/resolved/usr/lib:/mnt/resolved-old/usr/lib");
        assert_eq!(
            dir.list_edit(mixed),
            Some(Some("/opt/rocm/lib:/mnt/resolved-old/usr/lib".into()))
        );
        assert_eq!(
            dir.list_edit(OsStr::new("/mnt/resolved/usr/lib:")),
            Some(None)
        );
        assert_eq!(
            dir.list_edit(OsStr::new("/opt/rocm/lib:/usr/local/lib")),
            None
        );
    }

    #[test]
    fn requires_a_real_appdir_launcher_and_its_bin_directory() {
        let work = tempfile::tempdir().unwrap();
        let root = work.path().canonicalize().unwrap();
        let bin = root.join("usr/bin");
        fs::create_dir_all(&bin).unwrap();
        let exe = bin.join("rusty-stack-desktop");
        assert!(AppDir::detect(root.clone(), &exe).is_none());
        fs::write(root.join("AppRun"), b"launcher").unwrap();
        assert!(AppDir::detect(root.clone(), &exe).is_some());
        assert!(AppDir::detect(root.clone(), &root.join("other/app")).is_none());
        assert!(AppDir::detect("relative".into(), &exe).is_none());
    }

    #[test]
    fn mixed_paths_keep_non_unicode_host_bytes_and_order() {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let raw = OsStr::from_bytes(b"/opt/rocm/lib\xff:/mnt/resolved/usr/lib:/usr/lib");
        assert_eq!(
            example().list_edit(raw),
            Some(Some(OsString::from_vec(
                b"/opt/rocm/lib\xff:/usr/lib".to_vec()
            )))
        );
    }
}
