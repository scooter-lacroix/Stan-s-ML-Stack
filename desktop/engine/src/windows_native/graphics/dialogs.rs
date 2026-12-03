//! Stock Windows COM file dialogs. Inputs are locked as selected; the output
//! is only a validated, not-yet-created name until the caller publishes it.
use super::{
    files::{LockedPfm, NewPfm},
    image_progress, ImageKind, Observer,
};
use std::{
    ffi::OsString,
    io,
    os::windows::ffi::{OsStrExt, OsStringExt},
    path::{Path, PathBuf},
};
use tokio::sync::watch;
use windows::{
    core::{w, Interface, PCWSTR},
    Win32::{
        Foundation::HWND,
        System::Com::{
            CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_INPROC_SERVER,
            COINIT_APARTMENTTHREADED,
        },
        UI::Shell::{
            Common::COMDLG_FILTERSPEC, FileOpenDialog, FileSaveDialog, IFileDialog,
            IFileOpenDialog, IFileSaveDialog, IShellItem, SHCreateItemFromParsingName,
            FOS_DONTADDTORECENT, FOS_FILEMUSTEXIST, FOS_FORCEFILESYSTEM, FOS_NOCHANGEDIR,
            FOS_NODEREFERENCELINKS, FOS_OVERWRITEPROMPT, FOS_PATHMUSTEXIST, SIGDN_FILESYSPATH,
        },
    },
};

const CANCELED_HRESULT: i32 = 0x800704c7_u32 as i32;

pub(super) struct Picked {
    pub(super) inputs: Vec<(&'static str, LockedPfm)>,
    pub(super) output: NewPfm,
}

fn input_fields(kind: ImageKind) -> &'static [(Choice, &'static str)] {
    match kind {
        ImageKind::Mix => &[
            (Choice::Reference, "--base"),
            (Choice::Denoised, "--denoised"),
        ],
        ImageKind::Transfer => &[(Choice::Transfer, "--input")],
        ImageKind::Residual => &[
            (Choice::Full, "--base"),
            (Choice::LowBefore, "--low-base"),
            (Choice::LowCorrected, "--low-edited"),
        ],
        ImageKind::Temporal => &[], // Dedicated folder workflow below.
    }
}

pub(super) fn choose_paths(
    owner: isize,
    kind: ImageKind,
    cancel: &watch::Receiver<bool>,
    progress: &Observer,
) -> Result<Option<Picked>, String> {
    if *cancel.borrow() {
        return Ok(None);
    }
    let fields = input_fields(kind);
    if fields.is_empty() {
        return Err("No single-file graphics workflow for this operation.".into());
    }
    let _apartment = Apartment::start()?;
    let hwnd = HWND(owner as *mut _);
    let Some(inputs) = choose_inputs(hwnd, fields, cancel, progress)? else {
        return Ok(None);
    };
    // Start Save in the folder the user explicitly chose for the primary
    // input. The native dialog remains freely navigable and owns all paths.
    let suggestion = inputs
        .first()
        .and_then(|(_, input)| DialogLocation::save_near_input(kind, input.path()));
    let Some(output) = choose_if_active(hwnd, Choice::Output, cancel, progress, suggestion)? else {
        return Ok(None);
    };
    Ok(Some(Picked {
        inputs,
        output: NewPfm::select(output)?,
    }))
}

fn temporal_input_fields(carry: bool) -> &'static [(Choice, &'static str)] {
    const ALL: &[(Choice, &str)] = &[
        (Choice::TemporalBase, "--base"),
        (Choice::TemporalEdited, "--edited"),
        (Choice::TemporalGeometry, "--geometry"),
        (Choice::TemporalPriorGuide, "--previous-geometry"),
        (Choice::TemporalHistory, "--history"),
    ];
    if carry {
        ALL
    } else {
        &ALL[..3]
    }
}

pub(super) struct PickedTemporal {
    pub(super) inputs: Vec<(&'static str, LockedPfm)>,
    pub(super) output: PathBuf,
}

pub(super) fn choose_temporal_paths(
    owner: isize,
    carry: bool,
    cancel: &watch::Receiver<bool>,
    progress: &Observer,
) -> Result<Option<PickedTemporal>, String> {
    if *cancel.borrow() {
        return Ok(None);
    }
    let _apartment = Apartment::start()?;
    let hwnd = HWND(owner as *mut _);
    let Some(inputs) = choose_inputs(hwnd, temporal_input_fields(carry), cancel, progress)? else {
        return Ok(None);
    };
    let Some(output) = choose_if_active(hwnd, Choice::TemporalOutput, cancel, progress, None)?
    else {
        return Ok(None);
    };
    Ok(Some(PickedTemporal { inputs, output }))
}

struct Apartment;
impl Apartment {
    fn start() -> Result<Self, String> {
        // SAFETY: the same blocking thread creates, shows, and releases all
        // dialog COM objects and leaves the apartment before it returns.
        unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }
            .ok()
            .map_err(|_| "Windows could not initialize its file dialogs.")?;
        Ok(Self)
    }
}
impl Drop for Apartment {
    fn drop(&mut self) {
        // SAFETY: only constructed by successful initialization on this thread.
        unsafe { CoUninitialize() };
    }
}

fn choose_inputs(
    hwnd: HWND,
    fields: &'static [(Choice, &'static str)],
    cancel: &watch::Receiver<bool>,
    progress: &Observer,
) -> Result<Option<Vec<(&'static str, LockedPfm)>>, String> {
    let mut inputs: Vec<(&'static str, LockedPfm)> = Vec::with_capacity(fields.len());
    for &(field, flag) in fields {
        let location = if field.is_spatial_input() {
            // Adjacent inputs are common, but the picker remains navigable.
            inputs
                .last()
                .and_then(|(_, input)| DialogLocation::near_input(input.path()))
        } else {
            None
        };
        let Some(path) = choose_if_active(hwnd, field, cancel, progress, location)? else {
            return Ok(None);
        };
        inputs.push((flag, LockedPfm::open(path)?));
    }
    Ok(Some(inputs))
}

fn choose_if_active(
    hwnd: HWND,
    choice: Choice,
    cancel: &watch::Receiver<bool>,
    progress: &Observer,
    suggestion: Option<DialogLocation<'_>>,
) -> Result<Option<PathBuf>, String> {
    if *cancel.borrow() {
        return Ok(None);
    }
    image_progress(progress, choice.prompt().0);
    choose(hwnd, choice, suggestion)
}

#[derive(Clone, Copy)]
enum Choice {
    Reference,
    Denoised,
    Transfer,
    Full,
    LowBefore,
    LowCorrected,
    Output,
    TemporalBase,
    TemporalEdited,
    TemporalGeometry,
    TemporalPriorGuide,
    TemporalHistory,
    TemporalOutput,
}
impl Choice {
    fn is_spatial_input(self) -> bool {
        matches!(
            self,
            Self::Reference
                | Self::Denoised
                | Self::Transfer
                | Self::Full
                | Self::LowBefore
                | Self::LowCorrected
        )
    }

    fn prompt(self) -> (&'static str, PCWSTR) {
        match self {
            Self::Reference => (
                "Waiting for the reference PFM before denoising",
                w!("Choose the reference PFM before denoising"),
            ),
            Self::Denoised => (
                "Waiting for the already-denoised PFM",
                w!("Choose the already-denoised PFM"),
            ),
            Self::Transfer => (
                "Waiting for an RGB PFM for color transfer",
                w!("Choose an RGB PFM for color transfer"),
            ),
            Self::Full => (
                "Waiting for the full-resolution base PFM",
                w!("Choose the full-resolution base PFM"),
            ),
            Self::LowBefore => (
                "Waiting for the low-resolution base PFM",
                w!("Choose the low-resolution base PFM"),
            ),
            Self::LowCorrected => (
                "Waiting for the matching low-resolution corrected PFM",
                w!("Choose the corresponding low-resolution corrected PFM"),
            ),
            Self::Output => (
                "Waiting for a new local PFM filename",
                w!("Save as a new RGB PFM (no overwrite)"),
            ),
            Self::TemporalBase => (
                "Waiting for the current base PFM",
                w!("Choose the current base PFM"),
            ),
            Self::TemporalEdited => (
                "Waiting for the current edited PFM",
                w!("Choose the current edited PFM"),
            ),
            Self::TemporalGeometry => (
                "Waiting for the current motion and depth PFM",
                w!("Choose the current motion and depth PFM"),
            ),
            Self::TemporalPriorGuide => (
                "Waiting for the previous motion and depth PFM",
                w!("Choose the previous motion and depth PFM"),
            ),
            Self::TemporalHistory => (
                "Waiting for the previous history PFM",
                w!("Choose the previous history PFM"),
            ),
            Self::TemporalOutput => (
                "Waiting for a new local temporal result folder name",
                w!("Name a new temporal result folder (no overwrite)"),
            ),
        }
    }
}

struct DialogLocation<'a> {
    folder: &'a Path,
    leaf: Option<&'static str>,
}

impl<'a> DialogLocation<'a> {
    fn near_input(input: &'a Path) -> Option<Self> {
        Some(Self {
            folder: input.parent()?,
            leaf: None,
        })
    }

    fn save_near_input(kind: ImageKind, input: &'a Path) -> Option<Self> {
        let folder = input.parent()?;
        let leaf = match kind {
            ImageKind::Mix => "rusty-mix-output.pfm",
            ImageKind::Transfer => "rusty-transfer-output.pfm",
            ImageKind::Residual => "rusty-residual-output.pfm",
            ImageKind::Temporal => return None,
        };
        // A suggestion, not a reservation. Selecting/publishing still
        // rechecks the actual path and cannot overwrite a file or folder.
        let leaf = match folder.join(leaf).symlink_metadata() {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Some(leaf),
            _ => None,
        };
        Some(Self { folder, leaf })
    }
}

fn wide(what: &std::ffi::OsStr) -> Vec<u16> {
    what.encode_wide().chain([0]).collect()
}

fn choose(
    hwnd: HWND,
    choice: Choice,
    suggestion: Option<DialogLocation<'_>>,
) -> Result<Option<PathBuf>, String> {
    fn dialog_error<T>(error: windows::core::Error) -> Result<T, String> {
        Err(format!(
            "Windows could not complete the graphics file dialog (0x{:08x}).",
            error.code().0 as u32
        ))
    }
    // SAFETY: every method is called on the current initialized apartment and
    // no COM pointer is shared with another thread. Native shell string buffers
    // are freed below on success/error; files are not opened by the shell.
    unsafe {
        let folder_name = matches!(choice, Choice::TemporalOutput);
        let output = folder_name || matches!(choice, Choice::Output);
        let dialog: IFileDialog = if output {
            CoCreateInstance::<_, IFileSaveDialog>(&FileSaveDialog, None, CLSCTX_INPROC_SERVER)
                .and_then(|d| d.cast())
                .or_else(dialog_error)?
        } else {
            CoCreateInstance::<_, IFileOpenDialog>(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)
                .and_then(|d| d.cast())
                .or_else(dialog_error)?
        };
        let defaults = dialog.GetOptions().or_else(dialog_error)?;
        let mut options = defaults
            | FOS_FORCEFILESYSTEM
            | FOS_PATHMUSTEXIST
            | FOS_DONTADDTORECENT
            | FOS_NOCHANGEDIR
            | FOS_NODEREFERENCELINKS;
        if output {
            options &= !FOS_OVERWRITEPROMPT;
        } else {
            options |= FOS_FILEMUSTEXIST;
        }
        dialog.SetOptions(options).or_else(dialog_error)?;
        if folder_name {
            // Save-style name selection does not itself create any file or folder.
            // No extension is supplied. The native engine rejects existing paths.
            dialog
                .SetFileNameLabel(w!("New folder name"))
                .or_else(dialog_error)?;
            dialog
                .SetOkButtonLabel(w!("Use new folder name"))
                .or_else(dialog_error)?;
        } else {
            dialog
                .SetFileTypes(&[COMDLG_FILTERSPEC {
                    pszName: w!("RGB Portable Float Map (*.pfm)"),
                    pszSpec: w!("*.pfm"),
                }])
                .or_else(dialog_error)?;
        }
        dialog.SetTitle(choice.prompt().1).or_else(dialog_error)?;
        if matches!(choice, Choice::Output) || choice.is_spatial_input() {
            dialog
                .SetFileNameLabel(w!("PFM filename:"))
                .or_else(dialog_error)?;
        }
        if output && !folder_name {
            dialog
                .SetDefaultExtension(w!("pfm"))
                .or_else(dialog_error)?;
            dialog
                .SetOkButtonLabel(w!("Save new PFM"))
                .or_else(dialog_error)?;
        } else if !folder_name {
            dialog
                .SetOkButtonLabel(w!("Open selected PFM"))
                .or_else(dialog_error)?;
        }
        if let Some(location) = suggestion {
            let folder = wide(location.folder.as_os_str());
            // The initial folder of this operation's next dialog follows a
            // path just chosen by the user. An input-location hint can be
            // omitted if the folder is gone; stock selection still works.
            let item: windows::core::Result<IShellItem> =
                SHCreateItemFromParsingName(PCWSTR(folder.as_ptr()), None);
            let open_folder = item.and_then(|item| dialog.SetFolder(&item));
            if output {
                open_folder.or_else(dialog_error)?;
                if let Some(leaf) = location.leaf {
                    let name = wide(std::ffi::OsStr::new(leaf));
                    dialog
                        .SetFileName(PCWSTR(name.as_ptr()))
                        .or_else(dialog_error)?;
                }
            }
        }
        if let Err(error) = dialog.Show(Some(hwnd)) {
            if error.code().0 == CANCELED_HRESULT {
                return Ok(None);
            }
            return dialog_error(error);
        }
        let item = dialog.GetResult().or_else(dialog_error)?;
        let name = item
            .GetDisplayName(SIGDN_FILESYSPATH)
            .or_else(dialog_error)?;
        if name.is_null() {
            return Err("Windows did not return a selected filesystem path.".into());
        }
        let path = PathBuf::from(OsString::from_wide(name.as_wide()));
        CoTaskMemFree(Some(name.0.cast()));
        Ok(Some(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn temporal_asks_for_prior_files_only_in_explicit_carry_mode() {
        let flags = |carry| {
            temporal_input_fields(carry)
                .iter()
                .map(|field| field.1)
                .collect::<Vec<_>>()
        };
        assert_eq!(flags(false), ["--base", "--edited", "--geometry"]);
        assert_eq!(
            flags(true),
            [
                "--base",
                "--edited",
                "--geometry",
                "--previous-geometry",
                "--history"
            ]
        );
    }

    #[test]
    fn save_suggests_only_a_new_name_in_the_explicit_input_folder() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("source.pfm");
        std::fs::write(&source, b"immutable fixture").unwrap();
        let next = DialogLocation::near_input(&source).unwrap();
        assert_eq!(next.folder, dir.path());
        assert!(next.leaf.is_none());
        let suggested = DialogLocation::save_near_input(ImageKind::Mix, &source).unwrap();
        assert_eq!(suggested.folder, dir.path());
        assert_eq!(suggested.leaf, Some("rusty-mix-output.pfm"));
        std::fs::write(
            dir.path().join(suggested.leaf.unwrap()),
            b"do not overwrite",
        )
        .unwrap();
        assert_eq!(
            DialogLocation::save_near_input(ImageKind::Mix, &source)
                .unwrap()
                .leaf,
            None
        );
        assert_eq!(
            DialogLocation::save_near_input(ImageKind::Transfer, &source)
                .unwrap()
                .leaf,
            Some("rusty-transfer-output.pfm")
        );
        assert!(DialogLocation::save_near_input(ImageKind::Temporal, &source).is_none());
    }

    #[test]
    fn residual_has_three_fixed_native_inputs_in_order() {
        assert_eq!(
            input_fields(ImageKind::Residual)
                .iter()
                .map(|field| field.1)
                .collect::<Vec<_>>(),
            ["--base", "--low-base", "--low-edited"],
        );
    }
}
