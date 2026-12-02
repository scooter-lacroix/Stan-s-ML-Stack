//! Stock Windows COM file dialogs. Inputs are locked as selected; the output
//! is only a validated, not-yet-created name until the caller publishes it.
use super::{
    files::{LockedPfm, NewPfm},
    image_progress, ImageKind, Observer,
};
use std::{ffi::OsString, os::windows::ffi::OsStringExt, path::PathBuf};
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
            IFileOpenDialog, IFileSaveDialog, FOS_DONTADDTORECENT, FOS_FILEMUSTEXIST,
            FOS_FORCEFILESYSTEM, FOS_NOCHANGEDIR, FOS_NODEREFERENCELINKS, FOS_OVERWRITEPROMPT,
            FOS_PATHMUSTEXIST, SIGDN_FILESYSPATH,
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
    // SAFETY: the blocking worker creates/uses/releases every COM object inside
    // this single apartment. HWND originates from the trusted Tauri window.
    unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }
        .ok()
        .map_err(|_| "Windows could not initialize its file dialogs.")?;
    struct Apartment;
    impl Drop for Apartment {
        fn drop(&mut self) {
            unsafe { CoUninitialize() };
        }
    }
    let _apartment = Apartment;
    let hwnd = HWND(owner as *mut _);
    let fields = input_fields(kind);
    let mut inputs = Vec::with_capacity(fields.len());
    for &(field, flag) in fields {
        if *cancel.borrow() {
            return Ok(None);
        }
        image_progress(progress, field.prompt().0);
        let Some(path) = choose(hwnd, field)? else {
            return Ok(None);
        };
        inputs.push((flag, LockedPfm::open(path)?));
    }
    if *cancel.borrow() {
        return Ok(None);
    }
    image_progress(progress, Choice::Output.prompt().0);
    let Some(output) = choose(hwnd, Choice::Output)? else {
        return Ok(None);
    };
    Ok(Some(Picked {
        inputs,
        output: NewPfm::select(output)?,
    }))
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
}
impl Choice {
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
        }
    }
}

fn choose(hwnd: HWND, choice: Choice) -> Result<Option<PathBuf>, String> {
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
        let output = matches!(choice, Choice::Output);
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
        dialog
            .SetFileTypes(&[COMDLG_FILTERSPEC {
                pszName: w!("RGB Portable Float Map (*.pfm)"),
                pszSpec: w!("*.pfm"),
            }])
            .or_else(dialog_error)?;
        dialog.SetTitle(choice.prompt().1).or_else(dialog_error)?;
        if output {
            dialog
                .SetDefaultExtension(w!("pfm"))
                .or_else(dialog_error)?;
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
