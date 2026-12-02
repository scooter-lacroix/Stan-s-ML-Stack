//! Windows file boundary for checked local paths, immutable inputs and atomic
//! no-overwrite publication. Receipt dimensions are bounded before inspection.
use super::super::paths;
mod output_stage;
pub(super) use output_stage::{staged_directory, OutputStage};
use std::{
    fs::{File, OpenOptions},
    io::{self, Read},
    os::windows::{
        ffi::OsStrExt,
        fs::{MetadataExt, OpenOptionsExt},
    },
    path::{Component, Path, PathBuf, Prefix},
};
use windows_sys::Win32::Storage::FileSystem::{
    GetDriveTypeW, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ,
};

const MAX_AXIS: u32 = 16_384;
const MAX_PIXELS: u64 = 67_108_864;

pub(super) fn private_dir(parent: &Path) -> Result<tempfile::TempDir, String> {
    local_disk(parent)?;
    paths::regular(parent, true)?;
    tempfile::Builder::new()
        .prefix(".rusty-amdnr-")
        .tempdir_in(parent)
        .map_err(|e| format!("Could not create local graphics scratch space: {e}"))
}

fn wide(path: &Path) -> Vec<u16> {
    path.as_os_str().encode_wide().chain([0]).collect()
}

pub(super) fn local_disk(path: &Path) -> Result<(), String> {
    let mut components = path.components();
    let prefix = match components.next() {
        Some(Component::Prefix(p))
            if matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)) =>
        {
            p.as_os_str()
        }
        _ => return Err("Choose a local Windows drive, not a device or network share.".into()),
    };
    if !matches!(components.next(), Some(Component::RootDir)) {
        return Err("Choose an absolute file on a local Windows drive.".into());
    }
    let mut root = prefix.to_owned();
    root.push("\\");
    // DRIVE_REMOVABLE=2, DRIVE_FIXED=3; network, optical and unknown are excluded.
    // SAFETY: the drive root is a terminated local string for the duration.
    if !matches!(
        unsafe { GetDriveTypeW(wide(Path::new(&root)).as_ptr()) },
        2 | 3
    ) {
        return Err("The selected file is not on a local fixed/removable drive.".into());
    }
    for part in components {
        if !matches!(part, Component::Normal(value) if value.to_str().is_some_and(|s| paths::normal_member(s.as_bytes()).is_ok_and(|p| p.is_some())))
        {
            return Err("The selected path has an unsupported Windows name.".into());
        }
    }
    Ok(())
}

/// Verify the opened object itself, not a separate metadata lookup of the
/// same name. Denying writes/deletes pins that regular file until drop.
pub(super) fn read_locked(path: &Path) -> Result<File, String> {
    let file = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(|e| format!("Could not safely open the selected local file: {e}"))?;
    let metadata = file.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err("Refusing a redirected or unexpected managed component path.".into());
    }
    Ok(file)
}

fn validate_pfm_location(path: &Path) -> Result<(), String> {
    local_disk(path)?;
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("pfm"))
    {
        return Err("Choose a three-channel .pfm file.".into());
    }
    for ancestor in path
        .ancestors()
        .skip(1)
        .filter(|parent| parent.is_absolute())
    {
        paths::regular(ancestor, true)?;
    }
    Ok(())
}

pub(super) struct LockedPfm {
    path: PathBuf,
    _lease: File,
}

impl LockedPfm {
    pub(super) fn open(path: PathBuf) -> Result<Self, String> {
        validate_pfm_location(&path)?;
        let lease = read_locked(&path)?;
        Ok(Self {
            path,
            _lease: lease,
        })
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

pub(super) struct NewPfm(PathBuf);

impl NewPfm {
    pub(super) fn select(path: PathBuf) -> Result<Self, String> {
        Self::validate(&path)?;
        Ok(Self(path))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }

    fn validate(path: &Path) -> Result<(), String> {
        validate_pfm_location(path)?;
        match path.symlink_metadata() {
            Ok(_) => {
                Err("Choose a new .pfm filename; existing files are never overwritten.".into())
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(_) => Err("Could not validate the selected output filename.".into()),
        }
    }

    pub(super) fn publish(&self, stage: &OutputStage, source: StagedPfm) -> Result<(), String> {
        // Recheck just before publishing: a dialog's absent destination is
        // not a reservation. The Win32 move itself never replaces or copies.
        Self::validate(&self.0)?;
        if !stage.rename(&source.0, &self.0) {
            return Err("Could not save the new PFM without replacing an existing file. Nothing was overwritten.".into());
        }
        Ok(())
    }
}

/// A checked single output owns the exact file handle used to publish it.
pub(super) struct StagedPfm(File);

pub(super) struct PfmShape {
    width: u32,
    height: u32,
    pixels: u64,
}

impl PfmShape {
    pub(super) fn from_receipt(width: u32, height: u32, pixels: u64) -> Option<Self> {
        ((1..=MAX_AXIS).contains(&width)
            && (1..=MAX_AXIS).contains(&height)
            && pixels == u64::from(width) * u64::from(height)
            && pixels <= MAX_PIXELS)
            .then_some(Self {
                width,
                height,
                pixels,
            })
    }

    pub(super) fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub(super) fn check_file(&self, path: &Path) -> Result<StagedPfm, String> {
        let mut file = output_stage::staged_file(path)?;
        self.check_open(&mut file)?;
        Ok(StagedPfm(file))
    }

    pub(super) fn check_pair_member(&self, path: &Path) -> Result<(), String> {
        // NTFS cannot rename a directory containing open children. These
        // handles close before publication; the proved owner-only workspace
        // prevents other Windows users replacing either verified member.
        self.check_open(&mut read_locked(path)?)
    }

    fn check_open(&self, file: &mut File) -> Result<(), String> {
        let expected = format!("PF\n{} {}\n-1.0\n", self.width, self.height);
        // Validated dimensions bound the header to far less than 64 bytes.
        let mut raw = [0u8; 64];
        if file.metadata().map_err(|e| e.to_string())?.len()
            != expected.len() as u64 + self.pixels * 12
            || file.read_exact(&mut raw[..expected.len()]).is_err()
            || raw[..expected.len()] != *expected.as_bytes()
        {
            return Err("The staged PFM bytes did not match the completed image receipt.".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_output_rejects_a_later_collision_and_preserves_both_files() {
        let dir = tempfile::tempdir().unwrap();
        let private = OutputStage::new(dir.path()).unwrap();
        let stage = private.path().join("stage.pfm");
        let path = dir.path().join("existing.pfm");
        let destination = NewPfm::select(path.clone()).unwrap();
        let shape = PfmShape::from_receipt(1, 1, 1).unwrap();
        let mut bytes = b"PF\n1 1\n-1.0\n".to_vec();
        bytes.extend([0; 12]);
        std::fs::write(&stage, &bytes).unwrap();
        std::fs::write(&path, b"preserve").unwrap();
        assert!(NewPfm::select(path.clone()).is_err());
        assert!(destination
            .publish(&private, shape.check_file(&stage).unwrap())
            .is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"preserve");
        assert_eq!(std::fs::read(&stage).unwrap(), bytes);

        let new = NewPfm::select(dir.path().join("résultat.pfm")).unwrap();
        new.publish(&private, shape.check_file(&stage).unwrap())
            .unwrap();
        assert_eq!(std::fs::read(new.path()).unwrap(), bytes);
        assert!(!stage.exists());
    }

    #[test]
    fn checked_pfm_shape_rejects_short_or_wrong_header() {
        let dir = tempfile::tempdir().unwrap();
        let stage = dir.path().join("stage.pfm");
        let shape = PfmShape::from_receipt(1, 1, 1).unwrap();
        let mut pfm = b"PF\n1 1\n-1.0\n".to_vec();
        pfm.extend([0; 12]);
        std::fs::write(&stage, &pfm).unwrap();
        shape.check_file(&stage).unwrap();
        std::fs::write(&stage, &pfm[..pfm.len() - 1]).unwrap();
        assert!(shape.check_file(&stage).is_err());
        pfm[1] = b'f';
        std::fs::write(&stage, &pfm).unwrap();
        assert!(shape.check_file(&stage).is_err());
    }

    #[test]
    fn locked_input_keeps_file_unchanged_and_rejects_misnamed_input() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.PFM");
        std::fs::write(&input, b"original").unwrap();
        let locked = LockedPfm::open(input.clone()).unwrap();
        assert_eq!(locked.path(), input);
        assert!(std::fs::write(&input, b"replacement").is_err());
        assert!(std::fs::remove_file(&input).is_err());
        drop(locked);
        assert_eq!(std::fs::read(input).unwrap(), b"original");

        let misnamed = dir.path().join("input.bin");
        std::fs::write(&misnamed, b"not PFM").unwrap();
        assert!(LockedPfm::open(misnamed).is_err());
    }

    #[test]
    fn impossible_receipt_dimensions_are_not_a_pfm_shape() {
        assert!(PfmShape::from_receipt(0, 1, 0).is_none());
        assert!(PfmShape::from_receipt(1, MAX_AXIS + 1, u64::from(MAX_AXIS) + 1).is_none());
        assert!(PfmShape::from_receipt(1, 2, 1).is_none());
        assert!(PfmShape::from_receipt(MAX_AXIS, MAX_AXIS, u64::from(MAX_AXIS).pow(2)).is_none());
    }
}
