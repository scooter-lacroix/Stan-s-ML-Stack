//! Optional, separately built AMDNR offline image-stage executable. There are
//! no downloadable binaries or user-supplied program paths in this module.
use super::{
    installer::canceled, os, paths, store, ComponentRecipe, Context, InstallProgress, Observer,
    Outcome,
};
mod dialogs;
mod files;
mod receipt;
mod temporal;

use files::{local_disk, private_dir, read_locked};
use receipt::{AdapterIdentity, BackendProof};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};
pub use temporal::TemporalSettings;
use tokio::sync::watch;

const ID: &str = super::AMD_NR_STAGE_ID;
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
const SELF_TEST_LIMIT: Duration = Duration::from_secs(35);
const IMAGE_LIMIT: Duration = Duration::from_secs(240);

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
    image_kinds: Some(&["mix", "transfer", "residual", "temporal"]),
    credits: AMD_NR_RENDERER_CREDITS,
    install_label: "Install bundled image stages",
    install_availability: super::InstallAvailability::Available,
    verification: "WARP software Direct3D self-test and an independent physical-adapter self-test when selected.",
    scope: "Internal owner-held build only. RGB PFM files only. No game access, neural inference, models, upscaling or frame generation.",
};
static RESOURCE_DIR: OnceLock<PathBuf> = OnceLock::new();

#[derive(Default)]
struct Verified {
    payload: PathBuf,
    selection_revision: String,
    warp: bool,
    hardware: Option<AdapterIdentity>,
}

impl Verified {
    fn targets(&self, payload: &Path, selection_revision: &str) -> bool {
        self.payload == payload && self.selection_revision == selection_revision
    }

    fn proof(
        &self,
        payload: &Path,
        selection_revision: &str,
        backend: ImageBackend,
    ) -> Option<BackendProof> {
        if !self.targets(payload, selection_revision) {
            return None;
        }
        match backend {
            ImageBackend::Warp => self.warp.then_some(BackendProof::Warp),
            ImageBackend::Hardware => self.hardware.map(BackendProof::Hardware),
        }
    }

    fn revoke_adapter(
        &mut self,
        payload: &Path,
        selection_revision: &str,
        adapter: AdapterIdentity,
    ) {
        if self.targets(payload, selection_revision) && self.hardware == Some(adapter) {
            self.hardware = None;
        }
    }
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

enum AssetReadError {
    Interrupted,
    Failed(String),
}

impl From<String> for AssetReadError {
    fn from(detail: String) -> Self {
        Self::Failed(detail)
    }
}

impl From<&str> for AssetReadError {
    fn from(detail: &str) -> Self {
        Self::Failed(detail.into())
    }
}

impl From<AssetReadError> for String {
    fn from(error: AssetReadError) -> Self {
        match error {
            AssetReadError::Interrupted => "Native operation canceled.".into(),
            AssetReadError::Failed(detail) => detail,
        }
    }
}

fn transfer_asset(
    source: &Path,
    asset: &Asset,
    destination: Option<&Path>,
    cancel: impl Fn() -> Result<(), AssetReadError>,
) -> Result<File, AssetReadError> {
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
            transfer_asset(asset_dir, asset, Some(&payload), || {
                canceled(&token).map_err(AssetReadError::from)
            })?;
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
    Temporal,
}

impl ImageKind {
    fn operation(self) -> &'static str {
        match self {
            Self::Mix => "mix",
            Self::Transfer => "transfer",
            Self::Residual => "residual",
            Self::Temporal => "temporal",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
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
    Temporal(TemporalSettings),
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
            (ImageKind::Temporal, Self::Temporal(settings)) => settings.validate(),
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

fn image_cancel_requested(cancel: &watch::Receiver<bool>) -> Result<bool, String> {
    match os::stop_intent(cancel) {
        None => Ok(false),
        Some(os::StopIntent::Explicit) => Ok(true),
        Some(os::StopIntent::OwnerClosed) => Err("The Windows operation owner closed.".into()),
    }
}

async fn fixed_exe(
    payload: &Path,
    token: &watch::Receiver<bool>,
    verify_all: bool,
) -> Result<Option<(PathBuf, File)>, String> {
    recipe().ok_or("The internal AMDNR image stages are not available in this desktop build.")?;
    let payload = payload.to_owned();
    let token = token.clone();
    let inspected = tokio::task::spawn_blocking(move || {
        let checkpoint = || match image_cancel_requested(&token)? {
            true => Err(AssetReadError::Interrupted),
            false => Ok(()),
        };
        if verify_all {
            for asset in ASSETS.iter().filter(|asset| asset.relative != EXE) {
                transfer_asset(&payload, asset, None, checkpoint)?;
            }
        }
        let asset = ASSETS
            .iter()
            .find(|asset| asset.relative == EXE)
            .ok_or("No executable is registered for this build.")?;
        let handle = transfer_asset(&payload, asset, None, checkpoint)?;
        Ok((payload.join(EXE), handle))
    })
    .await
    .map_err(|_| "Could not check the installed graphics program.")?;
    match inspected {
        Ok(exe) => Ok(Some(exe)),
        Err(AssetReadError::Interrupted) => Ok(None),
        Err(AssetReadError::Failed(detail)) => Err(detail),
    }
}

/// The installer holds the same component lease while checking and recording
/// this occurrence; neither a restore nor a new Verify can replace it here.
pub(super) async fn verify_backend(
    payload: &Path,
    selection_revision: &str,
    backend: ImageBackend,
    cancel: watch::Receiver<bool>,
) -> Result<String, String> {
    {
        let mut current = VERIFIED
            .lock()
            .map_err(|_| "Graphics verification is unavailable for this session.")?;
        if let Some(active) = current
            .as_mut()
            .filter(|entry| entry.targets(payload, selection_revision))
        {
            match backend {
                ImageBackend::Warp => active.warp = false,
                ImageBackend::Hardware => active.hardware = None,
            }
        }
    }
    let (exe, _lease) = fixed_exe(payload, &cancel, true)
        .await?
        .ok_or("Native operation canceled.")?;
    let scratch = private_dir(&os::local_app_data()?)?;
    let mut command = Command::new(exe);
    command
        .current_dir(scratch.path())
        .args(["self-test", "--backend", backend.flag()]);
    if backend == ImageBackend::Hardware {
        command.args(["--private-adapter-proof", "1"]);
    }
    let report = os::run_owned(command, SELF_TEST_LIMIT, cancel.clone()).await?;
    let observed = receipt::self_test(report, backend)?;
    canceled(&cancel)?;
    let mut state = VERIFIED
        .lock()
        .map_err(|_| "Graphics verification is unavailable for this session.")?;
    if state
        .as_ref()
        .is_none_or(|entry| !entry.targets(payload, selection_revision))
    {
        *state = Some(Verified {
            payload: payload.to_owned(),
            selection_revision: selection_revision.to_owned(),
            ..Default::default()
        });
    }
    if let Some(active) = &mut *state {
        match observed.proof {
            BackendProof::Warp => active.warp = true,
            BackendProof::Hardware(adapter) => active.hardware = Some(adapter),
        }
    }
    let samples = observed.samples;
    Ok(match backend {
        ImageBackend::Warp => format!(
            "Microsoft WARP software Direct3D passed {samples} checked samples (vendor {:04x}). This is not a neural-inference test.",
            observed.vendor_id
        ),
        ImageBackend::Hardware => format!(
            "Physical Direct3D hardware passed {samples} checked samples without software fallback. This is not a neural-inference test."
        ),
    })
}

fn can_run(
    payload: &Path,
    selection_revision: &str,
    backend: ImageBackend,
) -> Result<BackendProof, String> {
    VERIFIED
        .lock()
        .map_err(|_| "Graphics verification is unavailable for this session.")?
        .as_ref()
        .and_then(|state| state.proof(payload, selection_revision, backend))
        .ok_or_else(|| {
            "Verify the selected backend for this installation before processing an image.".into()
        })
}

fn graphics_root() -> Result<PathBuf, String> {
    recipe().ok_or("This desktop build does not include the verified local graphics resource.")?;
    let local = os::local_app_data()?;
    store::directory(&local, ID, VERSION, false)?
        .ok_or_else(|| "Install the internal graphics component before choosing an image.".into())
}

fn selected_occurrence(
    root: &Path,
    generation: &str,
    selection_revision: &str,
) -> Result<Option<PathBuf>, String> {
    store::selected_exact_occurrence(root, ID, VERSION, generation, selection_revision)
        .map_err(|detail| format!("Could not confirm the reviewed graphics selection. Check this PC and verify again: {detail}"))
}

fn lease_selected_occurrence(
    root: &Path,
    generation: &str,
    selection_revision: &str,
    expected_payload: &Path,
) -> Result<Option<File>, String> {
    let operation = store::lease(root, false)?;
    let matches = selected_occurrence(root, generation, selection_revision)?.as_deref()
        == Some(expected_payload);
    Ok(matches.then_some(operation))
}

struct ImageSelection<'a> {
    generation: &'a str,
    selection_revision: &'a str,
    payload: PathBuf,
    backend: ImageBackend,
    before_dialogs: BackendProof,
}

struct LeasedSelection {
    root: PathBuf,
    proof: BackendProof,
    _store: File,
}

impl<'a> ImageSelection<'a> {
    fn select(
        generation: &'a str,
        selection_revision: &'a str,
        backend: ImageBackend,
    ) -> Result<Option<Self>, String> {
        let root = graphics_root()?;
        let _operation = store::lease(&root, false)?;
        let Some(payload) = selected_occurrence(&root, generation, selection_revision)? else {
            return Ok(None);
        };
        let before_dialogs = can_run(&payload, selection_revision, backend)?;
        Ok(Some(Self {
            generation,
            selection_revision,
            payload,
            backend,
            before_dialogs,
        }))
    }

    fn take_lease(&self) -> Result<Option<LeasedSelection>, String> {
        // Native dialogs do not hold the component lease. Revalidate the
        // exact selection occurrence before using its executable or output.
        let root = graphics_root()?;
        let Some(operation) = lease_selected_occurrence(
            &root,
            self.generation,
            self.selection_revision,
            &self.payload,
        )?
        else {
            return Ok(None);
        };
        let proof = can_run(&self.payload, self.selection_revision, self.backend)?;
        if proof != self.before_dialogs {
            return Err(
                "Graphics verification changed while choosing files. Verify and try again.".into(),
            );
        }
        Ok(Some(LeasedSelection {
            root,
            proof,
            _store: operation,
        }))
    }

    fn revalidate_publication(&self, lease: &LeasedSelection) -> Result<bool, String> {
        let checked = selected_occurrence(&lease.root, self.generation, self.selection_revision)?;
        Ok(checked.as_deref() == Some(self.payload.as_path()))
    }

    fn stale_outcome(&self) -> ImageOutcome {
        ImageOutcome::stale_graphics_selection(self.generation, self.selection_revision)
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageOutcome {
    #[serde(flatten)]
    result: Outcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    invalidated_graphics_backend: Option<ImageBackend>,
    #[serde(skip_serializing_if = "Option::is_none")]
    selection_revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invalidated_selection_revision: Option<String>,
}

impl ImageOutcome {
    fn stale_graphics_selection(generation: &str, selection_revision: &str) -> Self {
        Self {
            invalidated_selection_revision: Some(selection_revision.to_owned()),
            ..super::graphics_selection_changed(generation).into()
        }
    }

    fn attest_success(mut self, selection_revision: &str) -> Self {
        if self.result.ok {
            self.selection_revision = Some(selection_revision.to_owned());
        }
        self
    }
}

impl From<Outcome> for ImageOutcome {
    fn from(result: Outcome) -> Self {
        Self {
            result,
            invalidated_graphics_backend: None,
            selection_revision: None,
            invalidated_selection_revision: None,
        }
    }
}

fn adapter_revocation(
    report: &crate::Report,
    selected: &ImageSelection<'_>,
    requested: Option<AdapterIdentity>,
) -> Result<Option<ImageOutcome>, String> {
    let Some(adapter) = receipt::revoked_adapter(report, requested) else {
        return Ok(None);
    };
    if let Some(state) = VERIFIED
        .lock()
        .map_err(|_| "Graphics verification is unavailable for this session.")?
        .as_mut()
    {
        state.revoke_adapter(&selected.payload, selected.selection_revision, adapter);
    }
    Ok(Some(ImageOutcome {
        result: Outcome {
            ok: false,
            summary: "The verified Direct3D adapter is no longer available.".into(),
            detail: "Verify Direct3D GPU again before selecting it. No files were saved and no reinstall is needed.".into(),
            location: None,
            cancelled: None,
            managed_generation: Some(selected.generation.to_owned()),
        },
        invalidated_graphics_backend: Some(ImageBackend::Hardware),
        selection_revision: None,
        invalidated_selection_revision: None,
    }))
}

pub struct ReviewedImageSelection<'a> {
    pub generation: &'a str,
    pub selection_revision: &'a str,
}

pub async fn image(
    window_owner: isize,
    reviewed: ReviewedImageSelection<'_>,
    kind: ImageKind,
    settings: ImageSettings,
    backend: ImageBackend,
    cancel: watch::Receiver<bool>,
    progress: Arc<Observer>,
) -> Result<ImageOutcome, String> {
    settings.validate(kind)?;
    let ReviewedImageSelection {
        generation,
        selection_revision,
    } = reviewed;
    if !store::valid_selection_revision(selection_revision) {
        return Err(
            "The reviewed graphics selection revision is invalid. Check this PC again.".into(),
        );
    }
    if !recipe()
        .and_then(|entry| entry.image_kinds)
        .is_some_and(|kinds| kinds.contains(&kind.operation()))
    {
        return Err(
            "The selected image operation is not present in this verified internal build.".into(),
        );
    }
    if image_cancel_requested(&cancel)? {
        return Ok(cancelled_outcome(generation).into());
    }
    if window_owner == 0 {
        return Err("The native file dialogs require the desktop window.".into());
    }
    let Some(selected) = ImageSelection::select(generation, selection_revision, backend)? else {
        return Ok(ImageOutcome::stale_graphics_selection(
            generation,
            selection_revision,
        ));
    };
    if let ImageSettings::Temporal(settings) = settings {
        return temporal::image(window_owner, &selected, settings, cancel, progress)
            .await
            .map(|outcome| outcome.attest_success(selected.selection_revision));
    }
    let choice_cancel = cancel.clone();
    let choice_progress = progress.clone();
    let chosen = tokio::task::spawn_blocking(move || {
        dialogs::choose_paths(window_owner, kind, &choice_cancel, &*choice_progress)
    })
    .await
    .map_err(|_| "Windows file selection did not finish.")??;
    let Some(chosen) = chosen else {
        return Ok(cancelled_outcome(generation).into());
    };
    if image_cancel_requested(&cancel)? {
        return Ok(cancelled_outcome(generation).into());
    }
    // Hold the generation lease before pinning any installed asset. The
    // executable handle drops before this lease can admit another operation.
    let Some(lease) = selected.take_lease()? else {
        return Ok(selected.stale_outcome());
    };
    image_progress(&*progress, "Checking the installed image-stage executable");
    let Some((exe, _asset_lock)) = fixed_exe(&selected.payload, &cancel, false).await? else {
        return Ok(cancelled_outcome(generation).into());
    };
    if image_cancel_requested(&cancel)? {
        return Ok(cancelled_outcome(generation).into());
    }
    let proof = lease.proof;
    let parent = chosen
        .output
        .path()
        .parent()
        .ok_or("The selected output does not have a parent directory.")?;
    let temporary = files::OutputStage::new(parent)?;
    let staged = temporary.path().join("result.pfm");
    let mut command = Command::new(exe);
    command
        .current_dir(temporary.path())
        .args([kind.operation(), "--backend", backend.flag()]);
    let expected_adapter = proof.dispatched_adapter(settings.dispatched());
    if let Some(adapter) = expected_adapter {
        command.arg("--expected-adapter").arg(adapter.to_string());
    }
    for (flag, input) in &chosen.inputs {
        command.arg(flag).arg(input.path());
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
        ImageSettings::Temporal(_) => {
            return Err("Temporal images need the folder workflow.".into())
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
    let result = match os::run_owned_checked(command, IMAGE_LIMIT, cancel.clone()).await {
        Ok(report) => report,
        Err(os::OwnedRunError::Canceled(_)) => {
            return cancel_unpublished(temporary, generation, false);
        }
        Err(os::OwnedRunError::Failed(detail)) => return Err(detail),
    };
    if let Some(revoked) = adapter_revocation(&result, &selected, expected_adapter)? {
        return Ok(revoked);
    }
    let result = receipt::ImageResult::parse(result)?;
    image_progress(&*progress, "Checking the new PFM before saving");
    let product = result.check(kind, proof, settings)?;
    let staged = product.shape.check_file(&staged)?;
    image_progress(&*progress, "Saving the selected new PFM filename");
    if !selected.revalidate_publication(&lease)? {
        drop(staged);
        temporary.discard()?;
        return Ok(selected.stale_outcome());
    }
    if image_cancel_requested(&cancel)? {
        drop(staged);
        return cancel_unpublished(temporary, generation, true);
    }
    chosen.output.publish(&temporary, staged)?;
    let detail = if product.dispatched {
        let (width, height) = product.shape.dimensions();
        format!(
            "Processed {width} × {height} pixels using the {} Direct3D image stage.",
            backend.flag()
        )
    } else {
        "Both mix strengths were 1, so the denoised RGB samples were copied. No GPU work was dispatched.".into()
    };
    Ok(ImageOutcome::from(Outcome {
        ok: true,
        summary: "New PFM saved.".into(),
        detail,
        location: Some(chosen.output.path().display().to_string()),
        cancelled: None,
        managed_generation: Some(generation.to_owned()),
    })
    .attest_success(selected.selection_revision))
}

fn image_progress(observer: &Observer, stage: &'static str) {
    observer(InstallProgress {
        stage,
        done: 0,
        total: None,
    });
}

fn cancel_unpublished(
    stage: files::OutputStage,
    generation: &str,
    completed: bool,
) -> Result<ImageOutcome, String> {
    stage.discard()?;
    let mut outcome = cancelled_outcome(generation);
    if completed {
        outcome.detail = "Image processing finished, but the new output was not saved.".into();
    }
    Ok(outcome.into())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asset_read_stop_cannot_mask_a_file_failure_or_match_error_copy() {
        let home = tempfile::tempdir().unwrap();
        let asset = Asset {
            relative: "fixture.pfm",
            bytes: 3,
            digest: Sha256::digest(b"pfm").into(),
        };
        assert!(matches!(
            transfer_asset(home.path(), &asset, None, || Err(
                AssetReadError::Interrupted
            )),
            Err(AssetReadError::Failed(_))
        ));
        std::fs::write(home.path().join(asset.relative), b"pfm").unwrap();
        assert!(matches!(
            transfer_asset(home.path(), &asset, None, || Err(
                AssetReadError::Interrupted
            )),
            Err(AssetReadError::Interrupted)
        ));
        assert!(matches!(
            transfer_asset(home.path(), &asset, None, || Err("Native operation canceled.".into())),
            Err(AssetReadError::Failed(detail)) if detail == "Native operation canceled."
        ));
        assert!(transfer_asset(home.path(), &asset, None, || Ok(())).is_ok());
    }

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
    fn residual_requires_exact_numeric_ranges_and_no_renderer_path() {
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
    }

    #[test]
    fn proof_is_session_local_backend_and_generation_specific() {
        let adapter: AdapterIdentity = "000010020000000000000007".parse().unwrap();
        let mut state = Verified {
            payload: PathBuf::from("generation-a"),
            selection_revision: store::INITIAL_REVISION.into(),
            warp: true,
            hardware: Some(adapter),
        };
        let selected = Path::new("generation-a");
        assert_eq!(
            state.proof(selected, store::INITIAL_REVISION, ImageBackend::Hardware),
            Some(BackendProof::Hardware(adapter))
        );
        assert_eq!(
            state.proof(selected, store::INITIAL_REVISION, ImageBackend::Warp),
            Some(BackendProof::Warp)
        );
        assert!(state
            .proof(
                Path::new("generation-b"),
                store::INITIAL_REVISION,
                ImageBackend::Hardware
            )
            .is_none());
        state.hardware = None; // Re-verification invalidates the old value first.
        assert!(state
            .proof(selected, store::INITIAL_REVISION, ImageBackend::Hardware)
            .is_none());
        assert_eq!(
            state.proof(selected, store::INITIAL_REVISION, ImageBackend::Warp),
            Some(BackendProof::Warp)
        );
    }

    #[test]
    fn adapter_loss_revokes_only_matching_hardware_proof() {
        let adapter: AdapterIdentity = "000010020000000000000007".parse().unwrap();
        let other: AdapterIdentity = "000010020000000000000008".parse().unwrap();
        let mut state = Verified {
            payload: PathBuf::from("generation-a"),
            selection_revision: store::INITIAL_REVISION.into(),
            warp: true,
            hardware: Some(adapter),
        };
        let payload = Path::new("generation-a");
        state.revoke_adapter(Path::new("generation-b"), store::INITIAL_REVISION, adapter);
        state.revoke_adapter(payload, store::INITIAL_REVISION, other);
        assert_eq!(
            state.proof(payload, store::INITIAL_REVISION, ImageBackend::Hardware),
            Some(BackendProof::Hardware(adapter))
        );
        state.revoke_adapter(payload, store::INITIAL_REVISION, adapter);
        assert!(state
            .proof(payload, store::INITIAL_REVISION, ImageBackend::Hardware)
            .is_none());
        assert_eq!(
            state.proof(payload, store::INITIAL_REVISION, ImageBackend::Warp),
            Some(BackendProof::Warp)
        );
    }

    #[test]
    fn image_lease_allows_dialog_time_changes_but_protects_the_final_publish() {
        let temp = tempfile::tempdir().unwrap();
        let root = store::directory(temp.path(), ID, VERSION, true)
            .unwrap()
            .unwrap();
        assert!(lease_selected_occurrence(
            &root,
            "generation-0000000000000000",
            store::INITIAL_REVISION,
            &root
        )
        .is_err());
        assert!(!root.join(".operation").exists());

        let first = {
            let _installer = store::lease(&root, true).unwrap();
            store::Stage::new(&root)
                .unwrap()
                .publish(&root, ID, VERSION)
                .unwrap()
        };
        let (old_generation, _) = store::selected(&root, ID, VERSION).unwrap().unwrap();
        let observed = selected_occurrence(&root, &old_generation, store::INITIAL_REVISION)
            .unwrap()
            .unwrap();
        assert_eq!(observed, first);

        // Another instance may remove or replace the generation while the
        // first instance is waiting on its native file dialogs.
        let second = {
            let _installer = store::lease(&root, false).unwrap();
            store::remove(&root, ID, VERSION, &old_generation, "initial").unwrap();
            store::Stage::new(&root)
                .unwrap()
                .publish(&root, ID, VERSION)
                .unwrap()
        };
        assert!(lease_selected_occurrence(
            &root,
            &old_generation,
            store::INITIAL_REVISION,
            &observed
        )
        .unwrap()
        .is_none());
        let (generation, _) = store::selected(&root, ID, VERSION).unwrap().unwrap();
        assert!(
            lease_selected_occurrence(&root, &generation, store::INITIAL_REVISION, &observed)
                .unwrap()
                .is_none()
        );

        let image = lease_selected_occurrence(&root, &generation, store::INITIAL_REVISION, &second)
            .unwrap()
            .unwrap();
        assert!(store::lease(&root, false).is_err());
        let scratch = files::OutputStage::new(temp.path()).unwrap();
        let staged = scratch.path().join("staged.pfm");
        let output = temp.path().join("selected-output.pfm");
        let mut pfm = b"PF\n1 1\n-1.0\n".to_vec();
        pfm.extend([0; 12]);
        std::fs::write(&staged, &pfm).unwrap();
        let checked = files::PfmShape::from_receipt(1, 1, 1)
            .unwrap()
            .check_file(&staged)
            .unwrap();
        files::NewPfm::select(output.clone())
            .unwrap()
            .publish(&scratch, checked)
            .unwrap();
        assert!(store::lease(&root, false).is_err());
        assert_eq!(
            selected_occurrence(&root, &generation, store::INITIAL_REVISION).unwrap(),
            Some(second)
        );

        drop(image);
        let _remover = store::lease(&root, false).unwrap();
        store::remove(&root, ID, VERSION, &generation, "initial").unwrap();
        assert_eq!(std::fs::read(output).unwrap(), pfm);
    }

    #[test]
    fn restored_occurrence_rejects_a_prior_proof_and_chooser_even_after_fresh_verify() {
        let temp = tempfile::tempdir().unwrap();
        let root = store::directory(temp.path(), ID, VERSION, true)
            .unwrap()
            .unwrap();
        let initial = store::INITIAL_REVISION;
        let (generation, payload, prior) = {
            let _operation = store::lease(&root, true).unwrap();
            let payload = store::Stage::new(&root)
                .unwrap()
                .publish(&root, ID, VERSION)
                .unwrap();
            let (generation, _) = store::selected(&root, ID, VERSION).unwrap().unwrap();
            assert_eq!(
                selected_occurrence(&root, &generation, initial).unwrap(),
                Some(payload.clone())
            );
            let prior = Verified {
                payload: payload.clone(),
                selection_revision: initial.into(),
                warp: true,
                hardware: Some("000010020000000000000007".parse().unwrap()),
            };
            (generation, payload, prior)
        };
        let backend = ImageBackend::Warp;
        let held_proof = prior.proof(&payload, initial, backend).unwrap();
        // Only the on-disk cooperating lease and pointer move are simulated.
        // No picker, graphics resource, worker, device, or global proof exists.
        let restored = {
            let _other = store::lease(&root, false).unwrap();
            let revision =
                store::interrupt_removal_for_test(&root, ID, VERSION, &generation, initial);
            let restored =
                store::restore_selection(&root, ID, VERSION, &generation, &revision, |from, to| {
                    os::restore_selection_pointer(from, to).map_err(Into::into)
                })
                .unwrap();
            assert_eq!(restored, (generation.clone(), payload.clone()));
            revision
        };
        assert_ne!(restored, initial);
        assert!(prior.proof(&payload, &restored, backend).is_none());
        assert!(prior
            .proof(&payload, &restored, ImageBackend::Hardware)
            .is_none());
        let mut fresh = Verified {
            payload: payload.clone(),
            selection_revision: restored.clone(),
            warp: true,
            ..Default::default()
        };
        assert_eq!(fresh.proof(&payload, &restored, backend), Some(held_proof));
        assert!(fresh.proof(&payload, initial, backend).is_none());
        for before in [initial, restored.as_str()] {
            let lease = lease_selected_occurrence(&root, &generation, before, &payload);
            assert_eq!(lease.unwrap().is_some(), before == restored);
        }
        let adapter = "000010020000000000000007".parse().unwrap();
        fresh.hardware = Some(adapter);
        fresh.revoke_adapter(&payload, initial, adapter);
        assert!(fresh
            .proof(&payload, &restored, ImageBackend::Hardware)
            .is_some());
    }

    #[test]
    fn image_receipt_attests_only_confirmed_success() {
        let generation = "generation-0123456789ABCDEF";
        let revision = store::INITIAL_REVISION;
        let mut fixture = cancelled_outcome(generation);
        let cancelled =
            serde_json::to_value(ImageOutcome::from(fixture).attest_success(revision)).unwrap();
        assert!(cancelled.get("selectionRevision").is_none());
        assert_eq!(cancelled["cancelled"], true);
        fixture = cancelled_outcome(generation);
        fixture.ok = true;
        fixture.cancelled = None;
        let confirmed =
            serde_json::to_value(ImageOutcome::from(fixture).attest_success(revision)).unwrap();
        assert_eq!(confirmed["selectionRevision"], revision);
        assert_eq!(confirmed["managedGeneration"], generation);
        assert!(confirmed.get("result").is_none());
        let stale = serde_json::to_value(
            ImageOutcome::stale_graphics_selection(generation, revision).attest_success(revision),
        )
        .unwrap();
        assert_eq!(stale["ok"], false);
        assert_eq!(stale["managedGeneration"], generation);
        assert_eq!(stale["invalidatedSelectionRevision"], revision);
        assert!(stale["location"].is_null());
        for field in [
            "selectionRevision",
            "cancelled",
            "invalidatedGraphicsBackend",
            "result",
        ] {
            assert!(stale.get(field).is_none(), "{field}");
        }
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
