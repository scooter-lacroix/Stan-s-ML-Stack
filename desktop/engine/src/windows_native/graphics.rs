//! Optional, separately built AMDNR offline image-stage executable. There are
//! no downloadable binaries or user-supplied program paths in this module.
use super::{
    installer::canceled, os, paths, store, ComponentRecipe, Context, InstallProgress, Observer,
    Outcome,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    ffi::OsString,
    fs::{File, OpenOptions},
    io::{self, Read, Write},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::OpenOptionsExt,
    },
    path::{Component, Path, PathBuf, Prefix},
    process::Command,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};
use tokio::sync::watch;
use windows::{
    core::{w, Interface},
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
use windows_sys::Win32::Storage::FileSystem::{
    GetDriveTypeW, MoveFileExW, FILE_SHARE_READ, MOVEFILE_WRITE_THROUGH,
};

pub(super) const ID: &str = "amd-nr-stage";
const VERSION: &str = "0.3.4.2-port.1";
const EXE: &str = "rusty-amd-nr-stage.exe";
const RESOURCE: &str = "amd-nr-internal";
const INSTALL_BYTES: u64 = {
    let mut sum = 0;
    let mut index = 0;
    while index < ASSETS.len() {
        sum += ASSETS[index].bytes;
        index += 1;
    }
    sum
};
const MAX_AXIS: u32 = 16_384;
const MAX_PIXELS: u64 = 67_108_864;
const SELF_TEST_SAMPLES: u64 = 282;
const SELF_TEST_LIMIT: Duration = Duration::from_secs(35);
const IMAGE_LIMIT: Duration = Duration::from_secs(240);
const CANCELED_HRESULT: i32 = 0x800704c7_u32 as i32;

struct Asset {
    relative: &'static str,
    bytes: u64,
    digest: [u8; 32],
}
include!(concat!(env!("OUT_DIR"), "/amd_nr_internal_assets.rs"));

const AMD_NR: ComponentRecipe = ComponentRecipe {
    id: ID,
    name: "AMDNR image stages",
    version: VERSION,
    category: "Gaming",
    summary: "Run offline GPU image stages from a modified, standalone port of AMDNR source by 3zwr1.",
    source: "https://github.com/3zwr1/AMD-NR---OptiScaler/tree/f1fbfac5846987aae5adbf41a980aea82006a11d",
    download_bytes: 0,
    image_kinds: Some(&["mix", "transfer", "residual"]),
    credits: AMD_NR_RENDERER_CREDITS,
    install_label: "Install bundled image stages",
    verification: "WARP software Direct3D self-test and an independent physical-adapter self-test when selected.",
    scope: "Internal owner-held build only. RGB PFM files only. No game access, neural inference, models, upscaling or frame generation.",
};
static RESOURCE_DIR: OnceLock<PathBuf> = OnceLock::new();

#[derive(Default)]
struct Verified {
    payload: PathBuf,
    warp: bool,
    hardware: bool,
}
static VERIFIED: Mutex<Option<Verified>> = Mutex::new(None);

pub(super) fn recipe() -> Option<&'static ComponentRecipe> {
    RESOURCE_DIR.get().map(|_| &AMD_NR)
}

/// The trusted Tauri host passes the resource directory, never a renderer
/// value. No work on ordinary builds; internal builds validate all assets once.
pub fn register_resource_dir(root: &Path) -> Result<bool, String> {
    if ASSETS.is_empty() {
        return Ok(false);
    }
    if AMD_NR_RENDERER_CREDITS.is_none() {
        return Err("The internal graphics resource has no authenticated attribution.".into());
    }
    let selected = root.join(RESOURCE);
    if let Some(existing) = RESOURCE_DIR.get() {
        return if *existing == selected {
            Ok(true)
        } else {
            Err("The bundled graphics resource cannot be replaced.".into())
        };
    }
    local_disk(&selected)?;
    for asset in ASSETS {
        transfer_asset(&selected, asset, None, || Ok(()))?;
    }
    RESOURCE_DIR
        .set(selected)
        .map_err(|_| "Graphics resource registration was already attempted.")?;
    Ok(true)
}

fn checked_asset(root: &Path, name: &str, prepare: bool) -> Result<PathBuf, String> {
    paths::regular(root, true)?;
    let mut base = root.to_path_buf();
    let mut parts = name.split('/').peekable();
    while let Some(part) = parts.next() {
        if parts.peek().is_none() {
            return Ok(base.join(part));
        }
        base = if prepare {
            paths::child_dir(&base, part)?
        } else {
            let next = base.join(part);
            paths::regular(&next, true)?;
            next
        };
    }
    Err("The bundled graphics resource has an empty path.".into())
}

fn transfer_asset(
    source: &Path,
    asset: &Asset,
    destination: Option<&Path>,
    cancel: impl Fn() -> Result<(), String>,
) -> Result<File, String> {
    let input_path = checked_asset(source, asset.relative, false)?;
    let mut input = read_locked(&input_path)?;
    let mut out = if let Some(dir) = destination {
        let path = checked_asset(dir, asset.relative, true)?;
        Some(
            File::create_new(path)
                .map_err(|e| format!("Could not stage the exact graphics resource: {e}"))?,
        )
    } else {
        None
    };
    if input.metadata().map_err(|e| e.to_string())?.len() != asset.bytes {
        return Err("A bundled graphics resource has the wrong size.".into());
    }
    let mut buffer = [0; 32_768];
    let mut hasher = Sha256::new();
    let mut read = 0u64;
    loop {
        cancel()?;
        let n = input.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        read += n as u64;
        if read > asset.bytes {
            return Err("A graphics resource changed while being checked.".into());
        }
        hasher.update(&buffer[..n]);
        if let Some(file) = &mut out {
            file.write_all(&buffer[..n])
                .map_err(|e| format!("Could not copy the bundled graphics resource: {e}"))?;
        }
    }
    let actual: [u8; 32] = hasher.finalize().into();
    if read != asset.bytes || actual != asset.digest {
        return Err(
            "A graphics resource does not match this desktop build's embedded receipt.".into(),
        );
    }
    if let Some(file) = out {
        file.sync_all()
            .map_err(|e| format!("Could not finish copying the graphics resource: {e}"))?;
    }
    Ok(input)
}

pub(super) async fn install(ctx: &Context<'_>) -> Result<(), String> {
    let asset_dir = RESOURCE_DIR
        .get()
        .ok_or("No verified internal graphics resource is part of this build.")?;
    (ctx.progress)(InstallProgress {
        stage: "Copying the verified local graphics component",
        done: 0,
        total: Some(INSTALL_BYTES),
    });
    let payload = ctx.payload.to_owned();
    let token = ctx.cancel.clone();
    tokio::task::spawn_blocking(move || {
        for asset in ASSETS {
            transfer_asset(asset_dir, asset, Some(&payload), || canceled(&token))?;
        }
        canceled(&token)
    })
    .await
    .map_err(|_| "The graphics resource copy did not complete.")??;
    (ctx.progress)(InstallProgress {
        stage: "Local graphics files and source verified",
        done: INSTALL_BYTES,
        total: Some(INSTALL_BYTES),
    });
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageKind {
    Mix,
    Transfer,
    Residual,
}

impl ImageKind {
    fn operation(self) -> &'static str {
        match self {
            Self::Mix => "mix",
            Self::Transfer => "transfer",
            Self::Residual => "residual",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageBackend {
    Warp,
    Hardware,
}

impl ImageBackend {
    fn flag(self) -> &'static str {
        match self {
            Self::Warp => "warp",
            Self::Hardware => "hardware",
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ImageCurve {
    SrgbDecode,
    SrgbEncode,
    Gamma22Decode,
    Gamma22Encode,
}

impl ImageCurve {
    fn flag(self) -> &'static str {
        match self {
            Self::SrgbDecode => "srgb-decode",
            Self::SrgbEncode => "srgb-encode",
            Self::Gamma22Decode => "gamma22-decode",
            Self::Gamma22Encode => "gamma22-encode",
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum ImageSettings {
    Mix {
        detail: f32,
        colour: f32,
    },
    Transfer {
        curve: ImageCurve,
    },
    Residual {
        strength: f32,
        limit: f32,
        fade: f32,
    },
}

impl ImageSettings {
    fn validate(self, kind: ImageKind) -> Result<(), String> {
        match (kind, self) {
            (ImageKind::Mix, Self::Mix { detail, colour })
                if [detail, colour].iter().all(|v| (0.0..=1.0).contains(v)) =>
            {
                Ok(())
            }
            (ImageKind::Transfer, Self::Transfer { .. }) => Ok(()),
            (
                ImageKind::Residual,
                Self::Residual {
                    strength,
                    limit,
                    fade,
                },
            ) => {
                if [strength, limit].iter().all(|v| (0.0..=1.0).contains(v))
                    && (0.0..=0.5).contains(&fade)
                {
                    Ok(())
                } else {
                    Err("Residual strength and limit must be finite from 0 to 1, and fade from 0 to 0.5.".into())
                }
            }
            (ImageKind::Mix, Self::Mix { .. }) => {
                Err("Both mix controls must be finite numbers between 0 and 1.".into())
            }
            _ => {
                Err("The submitted controls do not belong to the selected image operation.".into())
            }
        }
    }
    fn dispatched(self) -> bool {
        !matches!(
            self,
            Self::Mix {
                detail: 1.0,
                colour: 1.0
            }
        )
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelfTest {
    schema_version: u32,
    operation: String,
    backend: String,
    available: bool,
    vendor_id: u32,
    verified_samples: u64,
}

async fn fixed_exe(
    payload: &Path,
    token: &watch::Receiver<bool>,
    verify_all: bool,
) -> Result<(PathBuf, File), String> {
    recipe().ok_or("The internal AMDNR image stages are not available in this desktop build.")?;
    let payload = payload.to_owned();
    let token = token.clone();
    tokio::task::spawn_blocking(move || {
        if verify_all {
            for asset in ASSETS.iter().filter(|asset| asset.relative != EXE) {
                transfer_asset(&payload, asset, None, || canceled(&token))?;
            }
        }
        let asset = ASSETS
            .iter()
            .find(|asset| asset.relative == EXE)
            .ok_or("No executable is registered for this build.")?;
        let handle = transfer_asset(&payload, asset, None, || canceled(&token))?;
        Ok((payload.join(EXE), handle))
    })
    .await
    .map_err(|_| "Could not check the installed graphics program.")?
}

pub(super) async fn verify(
    payload: &Path,
    cancel: watch::Receiver<bool>,
) -> Result<String, String> {
    verify_backend(payload, ImageBackend::Warp, cancel).await
}

pub(super) async fn verify_backend(
    payload: &Path,
    backend: ImageBackend,
    cancel: watch::Receiver<bool>,
) -> Result<String, String> {
    {
        let mut current = VERIFIED
            .lock()
            .map_err(|_| "Graphics verification is unavailable for this session.")?;
        if let Some(active) = current.as_mut().filter(|entry| entry.payload == payload) {
            match backend {
                ImageBackend::Warp => active.warp = false,
                ImageBackend::Hardware => active.hardware = false,
            }
        }
    }
    let (exe, _lease) = fixed_exe(payload, &cancel, true).await?;
    let scratch = private_dir(&os::local_app_data()?)?;
    let mut command = Command::new(exe);
    command
        .current_dir(scratch.path())
        .args(["self-test", "--backend", backend.flag()]);
    let report = os::run_owned(command, SELF_TEST_LIMIT, cancel.clone()).await?;
    let observed: SelfTest = read_report(report)?;
    if observed.schema_version != 1
        || observed.operation != "self-test"
        || observed.backend != backend.flag()
        || !observed.available
        || observed.verified_samples != SELF_TEST_SAMPLES
        || observed.vendor_id == 0
        || observed.vendor_id > 0xffff
    {
        return Err("The graphics stage did not return the exact requested backend proof.".into());
    }
    canceled(&cancel)?;
    let mut state = VERIFIED
        .lock()
        .map_err(|_| "Graphics verification is unavailable for this session.")?;
    if state.as_ref().is_none_or(|v| v.payload != payload) {
        *state = Some(Verified {
            payload: payload.to_owned(),
            ..Default::default()
        });
    }
    if let Some(active) = &mut *state {
        match backend {
            ImageBackend::Warp => active.warp = true,
            ImageBackend::Hardware => active.hardware = true,
        }
    }
    let hardware = match backend {
        ImageBackend::Warp => "Microsoft WARP software Direct3D",
        ImageBackend::Hardware => "physical Direct3D hardware (no software fallback)",
    };
    Ok(format!("{hardware} passed {} checked samples (vendor {:04x}). This is not a neural-inference test.", observed.verified_samples, observed.vendor_id))
}

fn can_run(payload: &Path, backend: ImageBackend) -> Result<(), String> {
    let state = VERIFIED
        .lock()
        .map_err(|_| "Graphics verification is unavailable for this session.")?;
    if state.as_ref().is_some_and(|v| {
        v.payload == payload
            && match backend {
                ImageBackend::Warp => v.warp,
                ImageBackend::Hardware => v.hardware,
            }
    }) {
        Ok(())
    } else {
        Err("Verify the selected backend for this exact installed generation before processing an image.".into())
    }
}

fn graphics_root() -> Result<PathBuf, String> {
    recipe().ok_or("This desktop build does not include the verified local graphics resource.")?;
    let local = os::local_app_data()?;
    store::directory(&local, ID, VERSION, false)?
        .ok_or_else(|| "Install the internal graphics component before choosing an image.".into())
}

fn selected_generation(root: &Path, generation: &str) -> Result<PathBuf, String> {
    let payload =
        store::current(root, ID, VERSION)?.ok_or("No selected graphics installation was found.")?;
    if payload.parent().and_then(Path::file_name) != Some(std::ffi::OsStr::new(generation)) {
        return Err(
            "The selected graphics installation changed; refresh and verify it again.".into(),
        );
    }
    Ok(payload)
}

fn lease_selected_generation(
    root: &Path,
    generation: &str,
    expected_payload: &Path,
) -> Result<File, String> {
    let operation = store::lease(root, false)?;
    if selected_generation(root, generation)? != expected_payload {
        return Err("Graphics selection changed before processing. Nothing was written.".into());
    }
    Ok(operation)
}

pub async fn image(
    window_owner: isize,
    generation: &str,
    kind: ImageKind,
    settings: ImageSettings,
    backend: ImageBackend,
    cancel: watch::Receiver<bool>,
    progress: Arc<Observer>,
) -> Result<Outcome, String> {
    settings.validate(kind)?;
    if !recipe()
        .and_then(|entry| entry.image_kinds)
        .is_some_and(|kinds| kinds.contains(&kind.operation()))
    {
        return Err(
            "The selected image operation is not present in this verified internal build.".into(),
        );
    }
    if *cancel.borrow() {
        return Ok(cancelled_outcome(generation));
    }
    if window_owner == 0 {
        return Err("The native file dialogs require the desktop window.".into());
    }
    let root = graphics_root()?;
    let payload = selected_generation(&root, generation)?;
    can_run(&payload, backend)?;
    let choice_cancel = cancel.clone();
    let choice_progress = progress.clone();
    let chosen = tokio::task::spawn_blocking(move || {
        choose_paths(window_owner, kind, &choice_cancel, &*choice_progress)
    })
    .await
    .map_err(|_| "Windows file selection did not finish.")?;
    if *cancel.borrow() {
        return Ok(cancelled_outcome(generation));
    }
    let Some(chosen) = chosen? else {
        return Ok(cancelled_outcome(generation));
    };
    if *cancel.borrow() {
        return Ok(cancelled_outcome(generation));
    }
    // File dialogs can stay open indefinitely. Only after they close, take
    // the same per-component lease used by install/verify/remove in every
    // instance. Keep it through dispatch, the final no-replace move and receipt.
    let root = graphics_root()?;
    let _operation_lease = lease_selected_generation(&root, generation, &payload)?;
    can_run(&payload, backend)?;
    let parent = chosen
        .output
        .parent()
        .ok_or("The selected output does not have a parent directory.")?;
    let temporary = private_dir(parent)?;
    let staged = temporary.path().join("result.pfm");
    image_progress(&*progress, "Checking the installed image-stage executable");
    let checked_exe = fixed_exe(&payload, &cancel, false).await;
    if *cancel.borrow() {
        return Ok(cancelled_outcome(generation));
    }
    let (exe, _asset_lock) = checked_exe?;
    let mut command = Command::new(exe);
    command
        .current_dir(temporary.path())
        .args([kind.operation(), "--backend", backend.flag()]);
    for (flag, path) in &chosen.inputs {
        command.arg(flag).arg(path);
    }
    match settings {
        ImageSettings::Mix { detail, colour } => {
            command
                .arg("--detail")
                .arg(detail.to_string())
                .arg("--colour")
                .arg(colour.to_string());
        }
        ImageSettings::Transfer { curve } => {
            command.args(["--curve", curve.flag()]);
        }
        ImageSettings::Residual {
            strength,
            limit,
            fade,
        } => {
            command
                .arg("--strength")
                .arg(strength.to_string())
                .arg("--limit")
                .arg(limit.to_string())
                .arg("--fade")
                .arg(fade.to_string());
        }
    }
    command.arg("--output").arg(&staged);
    let working = if !settings.dispatched() {
        "Copying the selected denoised samples without GPU dispatch"
    } else {
        match backend {
            ImageBackend::Warp => "Processing the selected image with WARP",
            ImageBackend::Hardware => "Processing the selected image on physical Direct3D hardware",
        }
    };
    image_progress(&*progress, working);
    let result = os::run_owned(command, IMAGE_LIMIT, cancel.clone()).await;
    if *cancel.borrow() {
        return Ok(cancelled_outcome(generation));
    }
    let product: ImageResult = read_report(result?)?;
    image_progress(&*progress, "Checking the new PFM before saving");
    product.check(kind, backend, settings)?;
    check_pfm(&staged, &product)?;
    if *cancel.borrow() {
        return Ok(cancelled_outcome(generation));
    }
    image_progress(&*progress, "Saving the selected new PFM filename");
    if *cancel.borrow() {
        return Ok(cancelled_outcome(generation));
    }
    if selected_generation(&root, generation)? != payload {
        return Err("Graphics selection changed during processing. Nothing was written.".into());
    }
    if *cancel.borrow() {
        return Ok(cancelled_outcome(generation));
    }
    publish_pfm(&staged, &chosen.output)?;
    let detail = if product.dispatched {
        format!(
            "Processed {} × {} pixels using the {} Direct3D image stage.",
            product.width,
            product.height,
            backend.flag()
        )
    } else {
        "Both mix strengths were 1, so the denoised RGB samples were copied. No GPU work was dispatched.".into()
    };
    Ok(Outcome {
        ok: true,
        summary: "New PFM saved.".into(),
        detail,
        location: Some(chosen.output.display().to_string()),
        cancelled: None,
        managed_generation: Some(generation.to_owned()),
    })
}

fn image_progress(observer: &Observer, stage: &'static str) {
    observer(InstallProgress {
        stage,
        done: 0,
        total: None,
    });
}

fn cancelled_outcome(generation: &str) -> Outcome {
    Outcome {
        ok: false,
        summary: "No PFM file was saved.".into(),
        detail: "Image processing canceled.".into(),
        location: None,
        cancelled: Some(true),
        managed_generation: Some(generation.to_owned()),
    }
}

fn read_report<T: serde::de::DeserializeOwned>(result: crate::Report) -> Result<T, String> {
    if result.output_truncated || result.diagnostics_truncated {
        return Err("The graphics stage did not supply bounded completion evidence.".into());
    }
    if !result.ok {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase", deny_unknown_fields)]
        struct Failure {
            schema_version: u32,
            status: String,
            detail: String,
        }
        if let Ok(failure) = serde_json::from_str::<Failure>(&result.diagnostics) {
            if failure.schema_version == 1
                && matches!(&*failure.status, "failed" | "invalid-arguments")
                && failure.detail.len() <= 240
                && !failure.detail.chars().any(char::is_control)
            {
                return Err(failure.detail);
            }
        }
        return Err(
            "The installed graphics stage did not complete; no output was published.".into(),
        );
    }
    serde_json::from_str(&result.output)
        .map_err(|_| "The graphics stage result did not match its fixed interface.".into())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ImageResult {
    schema_version: u32,
    status: String,
    operation: String,
    backend: String,
    dispatched: bool,
    width: u32,
    height: u32,
    pixels: u64,
}
impl ImageResult {
    fn check(
        &self,
        kind: ImageKind,
        backend: ImageBackend,
        settings: ImageSettings,
    ) -> Result<(), String> {
        if self.schema_version != 1
            || self.status != "completed"
            || self.operation != kind.operation()
            || self.backend != backend.flag()
            || self.dispatched != settings.dispatched()
            || !(1..=MAX_AXIS).contains(&self.width)
            || !(1..=MAX_AXIS).contains(&self.height)
            || self.pixels != u64::from(self.width) * u64::from(self.height)
            || self.pixels > MAX_PIXELS
        {
            return Err(
                "Graphics completion evidence is inconsistent with the requested image operation."
                    .into(),
            );
        }
        Ok(())
    }
}

fn check_pfm(path: &Path, output: &ImageResult) -> Result<(), String> {
    let expected = format!("PF\n{} {}\n-1.0\n", output.width, output.height);
    let mut file = read_locked(path)?;
    let mut raw = [0u8; 64];
    if file.metadata().map_err(|e| e.to_string())?.len()
        != expected.len() as u64 + output.pixels * 12
        || file.read_exact(&mut raw[..expected.len()]).is_err()
        || raw[..expected.len()] != *expected.as_bytes()
    {
        return Err("The staged PFM bytes did not match the completed image receipt.".into());
    }
    Ok(())
}

fn private_dir(parent: &Path) -> Result<tempfile::TempDir, String> {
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

fn local_disk(path: &Path) -> Result<(), String> {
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

fn read_locked(path: &Path) -> Result<File, String> {
    paths::regular(path, false)?;
    OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(path)
        .map_err(|e| format!("Could not safely open the selected local file: {e}"))
}

fn check_pfm_path(path: &Path, output: bool) -> Result<(), String> {
    local_disk(path)?;
    if !path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("pfm"))
    {
        return Err("Choose a three-channel .pfm file.".into());
    }
    for ancestor in path.ancestors().skip(1) {
        if ancestor.is_absolute() {
            paths::regular(ancestor, true)?;
        }
    }
    if output {
        match path.symlink_metadata() {
            Ok(_) => {
                Err("Choose a new .pfm filename; existing files are never overwritten.".into())
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(_) => Err("Could not validate the selected output filename.".into()),
        }
    } else {
        paths::regular(path, false)
    }
}

fn publish_pfm(source: &Path, destination: &Path) -> Result<(), String> {
    check_pfm_path(destination, true)?;
    let from = wide(source);
    let to = wide(destination);
    // SAFETY: both NUL-terminated local paths are live. No replace, no copy
    // across volumes; scratch is a child of the user-selected output parent.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) } == 0 {
        return Err("Could not save the new PFM without replacing an existing file. Nothing was overwritten.".into());
    }
    Ok(())
}

struct Picked {
    inputs: Vec<(&'static str, PathBuf)>,
    output: PathBuf,
    _leases: Vec<File>,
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

fn choose_paths(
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
    let mut leases = Vec::with_capacity(fields.len());
    for &(field, flag) in fields {
        if *cancel.borrow() {
            return Ok(None);
        }
        image_progress(progress, field.selection());
        let Some(path) = choose(hwnd, field)? else {
            return Ok(None);
        };
        check_pfm_path(&path, false)?;
        leases.push(read_locked(&path)?);
        inputs.push((flag, path));
    }
    if *cancel.borrow() {
        return Ok(None);
    }
    image_progress(progress, Choice::Output.selection());
    let Some(output) = choose(hwnd, Choice::Output)? else {
        return Ok(None);
    };
    check_pfm_path(&output, true)?;
    Ok(Some(Picked {
        inputs,
        output,
        _leases: leases,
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
    fn selection(self) -> &'static str {
        match self {
            Self::Reference => "Waiting for the reference PFM before denoising",
            Self::Denoised => "Waiting for the already-denoised PFM",
            Self::Transfer => "Waiting for an RGB PFM for color transfer",
            Self::Full => "Waiting for the full-resolution base PFM",
            Self::LowBefore => "Waiting for the low-resolution base PFM",
            Self::LowCorrected => "Waiting for the matching low-resolution corrected PFM",
            Self::Output => "Waiting for a new local PFM filename",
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
        dialog
            .SetTitle(match choice {
                Choice::Reference => w!("Choose the reference PFM before denoising"),
                Choice::Denoised => w!("Choose the already-denoised PFM"),
                Choice::Transfer => w!("Choose an RGB PFM for color transfer"),
                Choice::Full => w!("Choose the full-resolution base PFM"),
                Choice::LowBefore => w!("Choose the low-resolution base PFM before correction"),
                Choice::LowCorrected => w!("Choose the corresponding low-resolution corrected PFM"),
                Choice::Output => w!("Save as a new RGB PFM (no overwrite)"),
            })
            .or_else(dialog_error)?;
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
    fn renderer_can_only_pass_the_exact_named_controls() {
        let mix: ImageSettings = serde_json::from_str(r#"{"detail":0.65,"colour":0.25}"#).unwrap();
        assert!(mix.validate(ImageKind::Mix).is_ok());
        assert!(mix.validate(ImageKind::Transfer).is_err());
        for invalid in [
            r#"{"detail":0.65,"colour":0.25,"curve":"srgb-encode"}"#,
            r#"{"detail":0.65,"colour":0.25,"output":"local.pfm"}"#,
            r#"{"detail":null,"colour":0.25}"#,
            r#"{"curve":"anything"}"#,
            r#"{"curve":"gamma22Decode"}"#,
        ] {
            assert!(
                serde_json::from_str::<ImageSettings>(invalid).is_err(),
                "{invalid}"
            );
        }
        for curve in [
            "srgb-encode",
            "srgb-decode",
            "gamma22-encode",
            "gamma22-decode",
        ] {
            let curve: ImageCurve = serde_json::from_str(&format!(r#""{curve}""#)).unwrap();
            assert!(ImageSettings::Transfer { curve }
                .validate(ImageKind::Transfer)
                .is_ok());
        }
        assert!(ImageSettings::Mix {
            detail: f32::INFINITY,
            colour: 0.25
        }
        .validate(ImageKind::Mix)
        .is_err());
        assert!(ImageSettings::Mix {
            detail: -0.25,
            colour: 0.25
        }
        .validate(ImageKind::Mix)
        .is_err());
        assert!(serde_json::from_str::<ImageBackend>(r#""cpu""#).is_err());
    }

    #[test]
    fn residual_requires_three_fixed_native_inputs_and_exact_numeric_ranges() {
        let value: ImageSettings =
            serde_json::from_str(r#"{"strength":0.7,"limit":0.075,"fade":0.25}"#).unwrap();
        assert!(value.validate(ImageKind::Residual).is_ok());
        assert!(value.validate(ImageKind::Mix).is_err());
        assert!(serde_json::from_str::<ImageSettings>(
            r#"{"strength":0.7,"limit":0.075,"fade":0.25,"src":"file.pfm"}"#
        )
        .is_err());
        for invalid in [
            ImageSettings::Residual {
                strength: -0.1,
                limit: 0.2,
                fade: 0.25,
            },
            ImageSettings::Residual {
                strength: 0.1,
                limit: 1.2,
                fade: 0.25,
            },
            ImageSettings::Residual {
                strength: 0.1,
                limit: 0.2,
                fade: 0.51,
            },
            ImageSettings::Residual {
                strength: 0.1,
                limit: f32::NAN,
                fade: 0.25,
            },
        ] {
            assert!(invalid.validate(ImageKind::Residual).is_err());
        }
        assert_eq!(
            input_fields(ImageKind::Residual)
                .iter()
                .map(|field| field.1)
                .collect::<Vec<_>>(),
            ["--base", "--low-base", "--low-edited"]
        );
    }

    #[test]
    fn successful_image_requires_the_selected_backend_and_real_dispatch_semantics() {
        let mut result = ImageResult {
            schema_version: 1,
            status: "completed".into(),
            operation: "mix".into(),
            backend: "warp".into(),
            dispatched: false,
            width: 2,
            height: 1,
            pixels: 2,
        };
        let passthrough = ImageSettings::Mix {
            detail: 1.0,
            colour: 1.0,
        };
        assert!(result
            .check(ImageKind::Mix, ImageBackend::Warp, passthrough)
            .is_ok());
        assert!(result
            .check(ImageKind::Mix, ImageBackend::Hardware, passthrough)
            .is_err());
        result.dispatched = true;
        assert!(result
            .check(ImageKind::Mix, ImageBackend::Warp, passthrough)
            .is_err());
        let dispatched = ImageSettings::Mix {
            detail: 0.65,
            colour: 0.25,
        };
        assert!(result
            .check(ImageKind::Mix, ImageBackend::Warp, dispatched)
            .is_ok());
        result.pixels = MAX_PIXELS + 1;
        assert!(result
            .check(ImageKind::Mix, ImageBackend::Warp, dispatched)
            .is_err());
    }

    #[test]
    fn publish_never_replaces_a_user_file_and_pfm_receipt_checks_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let stage = dir.path().join("private.pfm");
        let destination = dir.path().join("existing.pfm");
        let mut pfm = b"PF\n1 1\n-1.0\n".to_vec();
        pfm.extend([0; 12]);
        std::fs::write(&stage, &pfm).unwrap();
        std::fs::write(&destination, b"preserve").unwrap();
        let status = ImageResult {
            schema_version: 1,
            status: "completed".into(),
            operation: "transfer".into(),
            backend: "warp".into(),
            dispatched: true,
            width: 1,
            height: 1,
            pixels: 1,
        };
        check_pfm(&stage, &status).unwrap();
        assert!(publish_pfm(&stage, &destination).is_err());
        assert_eq!(std::fs::read(&destination).unwrap(), b"preserve");
        assert_eq!(std::fs::read(&stage).unwrap(), pfm);
        std::fs::write(&stage, &pfm[..pfm.len() - 1]).unwrap();
        assert!(check_pfm(&stage, &status).is_err());
        std::fs::write(&stage, &pfm).unwrap();
        let new = dir.path().join("résultat.pfm");
        publish_pfm(&stage, &new).unwrap();
        assert_eq!(std::fs::read(&new).unwrap(), pfm);
        assert!(!stage.exists());
    }

    #[test]
    fn image_lease_allows_dialog_time_changes_but_protects_the_final_publish() {
        let temp = tempfile::tempdir().unwrap();
        let root = store::directory(temp.path(), ID, VERSION, true)
            .unwrap()
            .unwrap();
        assert!(lease_selected_generation(&root, "generation-0000000000000000", &root).is_err());
        assert!(!root.join(".operation").exists());

        let first = {
            let _installer = store::lease(&root, true).unwrap();
            store::Stage::new(&root)
                .unwrap()
                .publish(&root, ID, VERSION)
                .unwrap()
        };
        let (old_generation, _) = store::selected(&root, ID, VERSION).unwrap().unwrap();
        let observed = selected_generation(&root, &old_generation).unwrap();
        assert_eq!(observed, first);

        // Another instance may remove or replace the generation while the
        // first instance is waiting on its native file dialogs.
        let second = {
            let _installer = store::lease(&root, false).unwrap();
            store::remove(&root, ID, VERSION, &old_generation).unwrap();
            store::Stage::new(&root)
                .unwrap()
                .publish(&root, ID, VERSION)
                .unwrap()
        };
        assert!(lease_selected_generation(&root, &old_generation, &observed).is_err());
        let (generation, _) = store::selected(&root, ID, VERSION).unwrap().unwrap();
        assert!(lease_selected_generation(&root, &generation, &observed).is_err());

        let image = lease_selected_generation(&root, &generation, &second).unwrap();
        assert!(store::lease(&root, false).is_err());
        let staged = temp.path().join("staged.pfm");
        let output = temp.path().join("selected-output.pfm");
        let mut pfm = b"PF\n1 1\n-1.0\n".to_vec();
        pfm.extend([0; 12]);
        std::fs::write(&staged, &pfm).unwrap();
        publish_pfm(&staged, &output).unwrap();
        assert!(store::lease(&root, false).is_err());
        assert_eq!(selected_generation(&root, &generation).unwrap(), second);

        drop(image);
        let _remover = store::lease(&root, false).unwrap();
        store::remove(&root, ID, VERSION, &generation).unwrap();
        assert_eq!(std::fs::read(output).unwrap(), pfm);
    }

    #[test]
    fn ordinary_build_cannot_register_an_external_component() {
        if ASSETS.is_empty() {
            assert!(!register_resource_dir(Path::new("fake-resource")).unwrap());
            assert!(recipe().is_none());
            assert!(AMD_NR_RENDERER_CREDITS.is_none());
        }
    }
}
