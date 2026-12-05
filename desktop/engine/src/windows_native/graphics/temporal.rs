//! Offline temporal file transaction. The renderer provides only bounded
//! settings; native dialogs own every input and the new output folder name.
use super::{
    adapter_revocation, cancel_unpublished, cancelled_outcome, dialogs, files, fixed_exe,
    image_cancel_requested, image_progress, os, paths, receipt, ImageOutcome, ImageSelection,
    Observer, Outcome, IMAGE_LIMIT,
};
use serde::Deserialize;
use std::{
    ffi::OsStr,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
};
use tokio::sync::watch;

const COLOUR: &str = "colour.pfm";
const HISTORY: &str = "history.pfm";

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum HistoryMode {
    Reset,
    CarryForward,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum DepthMode {
    Normal,
    Reversed,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TemporalSettings {
    mode: HistoryMode,
    alpha: f32,
    cap: f32,
    jitter_x: f32,
    jitter_y: f32,
    depth: DepthMode,
}

impl TemporalSettings {
    pub(super) fn validate(self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.alpha) || !(0.0..=1.0).contains(&self.cap) {
            return Err(
                "History weight and correction limit must be finite numbers from 0 to 1.".into(),
            );
        }
        if !(-4.0..=4.0).contains(&self.jitter_x) || !(-4.0..=4.0).contains(&self.jitter_y) {
            return Err("Both jitter values must be finite numbers from −4 to 4 pixels.".into());
        }
        Ok(())
    }

    fn carry(self) -> bool {
        self.mode == HistoryMode::CarryForward
    }

    fn history_eligible(self) -> bool {
        self.carry() && self.alpha > 0.0
    }

    fn set_options(self, command: &mut Command) {
        command
            .arg("--alpha")
            .arg(self.alpha.to_string())
            .arg("--cap")
            .arg(self.cap.to_string())
            .arg("--jitter-x")
            .arg(self.jitter_x.to_string())
            .arg("--jitter-y")
            .arg(self.jitter_y.to_string())
            .args([
                "--depth",
                match self.depth {
                    DepthMode::Normal => "normal",
                    DepthMode::Reversed => "reversed",
                },
            ])
            .args(["--reset", if self.carry() { "no" } else { "yes" }]);
    }
}

struct NewResultFolder(PathBuf);

impl NewResultFolder {
    fn select(path: PathBuf) -> Result<Self, String> {
        let folder = Self(path);
        folder.check_destination()?;
        Ok(folder)
    }

    fn parent(&self) -> Result<&Path, String> {
        self.0
            .parent()
            .filter(|path| path.is_absolute())
            .ok_or_else(|| "Name a new folder in an existing local directory.".into())
    }

    fn check_destination(&self) -> Result<(), String> {
        files::local_disk(&self.0)?;
        if self.0.file_name().is_none() {
            return Err("Name a new folder, not the whole drive.".into());
        }
        for ancestor in self.parent()?.ancestors().filter(|path| path.is_absolute()) {
            paths::regular(ancestor, true)?;
        }
        match self.0.symlink_metadata() {
            Ok(_) => Err("Choose a new temporal result folder. Existing files and folders are never overwritten.".into()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(_) => Err("Could not safely validate the new temporal result folder name.".into()),
        }
    }

    fn publish(&self, scratch: &files::OutputStage, staged: CheckedFolder) -> Result<(), String> {
        self.check_destination()?;
        scratch.rename(&staged.0, &self.0).map_err(|failure| {
            failure.message("Could not save the new temporal result folder. Nothing was replaced.")
        })
    }
}

struct CheckedFolder(File);

impl CheckedFolder {
    fn open(path: &Path, shape: &files::PfmShape) -> Result<Self, String> {
        let directory = files::staged_directory(path)?;
        let mut present = (false, false);
        for entry in fs::read_dir(path)
            .map_err(|_| "The stage did not return a readable temporal result folder.")?
        {
            let entry =
                entry.map_err(|_| "Could not confirm the two expected temporal output files.")?;
            let name = entry.file_name();
            if name == OsStr::new(COLOUR) && !present.0 {
                present.0 = true;
            } else if name == OsStr::new(HISTORY) && !present.1 {
                present.1 = true;
            } else {
                return Err(
                    "The staged temporal folder contains an unexpected entry. Nothing was saved."
                        .into(),
                );
            }
        }
        if present != (true, true) {
            return Err(
                "The stage did not return both colour.pfm and history.pfm. Nothing was saved."
                    .into(),
            );
        }
        shape.check_pair_member(&path.join(COLOUR))?;
        shape.check_pair_member(&path.join(HISTORY))?;
        Ok(Self(directory))
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Completion {
    schema_version: u32,
    operation: String,
    status: String,
    backend: String,
    dispatched: bool,
    history_eligible: bool,
    width: u32,
    height: u32,
    pixels: u64,
    #[serde(default, deserialize_with = "receipt::private_adapter")]
    adapter_identity: Option<receipt::AdapterIdentity>,
}

impl Completion {
    fn check(
        self,
        settings: TemporalSettings,
        proof: receipt::BackendProof,
    ) -> Result<files::PfmShape, String> {
        if self.schema_version != 1
            || self.operation != "temporal"
            || self.status != "completed"
            || self.backend != proof.backend().flag()
            || !self.dispatched
            || self.history_eligible != settings.history_eligible()
        {
            return Err(
                "The stage did not return the requested temporal completion evidence.".into(),
            );
        }
        if self.adapter_identity != proof.dispatched_adapter(true) {
            return Err(
                "The temporal result did not match the verified adapter. Verify it again.".into(),
            );
        }
        files::PfmShape::from_receipt(self.width, self.height, self.pixels)
            .ok_or_else(|| "The temporal images did not report an allowed PFM extent.".into())
    }
}

pub(super) async fn image(
    owner: isize,
    selected: &ImageSelection<'_>,
    settings: TemporalSettings,
    cancel: watch::Receiver<bool>,
    progress: Arc<Observer>,
) -> Result<ImageOutcome, String> {
    let finish_canceled = || cancelled_outcome(selected.generation).into();
    let choice_cancel = cancel.clone();
    let choice_progress = progress.clone();
    let choice = tokio::task::spawn_blocking(move || {
        dialogs::choose_temporal_paths(owner, settings.carry(), &choice_cancel, &*choice_progress)
    })
    .await
    .map_err(|_| "Windows temporal file selection did not finish.")??;
    let Some(choice) = choice else {
        return Ok(finish_canceled());
    };
    // An invalid save path is a file-selection error, even if cancellation
    // arrives after the dialog returns. Pin the generation before its assets.
    let output = NewResultFolder::select(choice.output)?;
    if image_cancel_requested(&cancel)? {
        return Ok(finish_canceled());
    }
    let Some(lease) = selected.take_lease()? else {
        return Ok(selected.stale_outcome());
    };
    image_progress(&*progress, "Checking the installed temporal image stage");
    let Some((exe, _exe_lease)) = fixed_exe(&selected.payload, &cancel, false).await? else {
        return Ok(finish_canceled());
    };
    if image_cancel_requested(&cancel)? {
        return Ok(finish_canceled());
    }
    let scratch = files::OutputStage::new(output.parent()?)?;
    let staged = scratch.path().join("result");
    let mut command = Command::new(exe);
    command
        .current_dir(scratch.path())
        .args(["temporal", "--backend", selected.backend.flag()]);
    let expected_adapter = lease.proof.dispatched_adapter(true);
    if let Some(adapter) = expected_adapter {
        command.arg("--expected-adapter").arg(adapter.to_string());
    }
    for (flag, input) in &choice.inputs {
        command.arg(flag).arg(input.path());
    }
    settings.set_options(&mut command);
    command.arg("--output-dir").arg(&staged);

    image_progress(
        &*progress,
        "Running the temporal stage on the selected PFM frames",
    );
    let report = match os::run_owned_checked(command, IMAGE_LIMIT, cancel.clone()).await {
        Ok(report) => report,
        Err(os::OwnedRunError::Canceled(_)) => {
            return cancel_unpublished(scratch, selected.generation, false);
        }
        Err(os::OwnedRunError::Failed(detail)) => return Err(detail),
    };
    if let Some(revoked) = adapter_revocation(&report, selected, expected_adapter)? {
        return Ok(revoked);
    }
    let completion: Completion = receipt::read_report(report)?;
    let shape = completion.check(settings, lease.proof)?;
    image_progress(&*progress, "Checking both staged temporal PFM files");
    let checked = CheckedFolder::open(&staged, &shape)?;
    image_progress(
        &*progress,
        "Saving the new folder with colour.pfm and history.pfm",
    );
    if !selected.revalidate_publication(&lease)? {
        drop(checked);
        scratch.discard()?;
        return Ok(selected.stale_outcome());
    }
    if image_cancel_requested(&cancel)? {
        drop(checked);
        return cancel_unpublished(scratch, selected.generation, true);
    }
    output.publish(&scratch, checked)?;
    let (width, height) = shape.dimensions();
    let device = match lease.proof {
        receipt::BackendProof::Warp => "WARP software",
        receipt::BackendProof::Hardware(_) => "the verified Direct3D GPU",
    };
    let mode = if settings.history_eligible() {
        "Previous history was eligible where motion and depth matched."
    } else {
        "No previous history was blended; history.pfm starts at zero."
    };
    Ok(Outcome {
        ok: true,
        summary: "New temporal result folder saved.".into(),
        detail: format!(
            "Saved {width} × {height} colour.pfm and history.pfm using {device}. {mode}"
        ),
        location: Some(output.0.display().to_string()),
        cancelled: None,
        managed_generation: Some(selected.generation.to_owned()),
    }
    .into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::windows_native::graphics::{ImageKind, ImageSettings};
    use serde_json::{json, Value};

    fn controls() -> Value {
        json!({"mode":"reset","alpha":0.65,"cap":0.25,"jitterX":0.0,"jitterY":0.0,"depth":"normal"})
    }

    #[test]
    fn temporal_ipc_accepts_only_native_controls_not_paths_or_adapter_tokens() {
        let valid: ImageSettings = serde_json::from_value(controls()).unwrap();
        assert!(valid.validate(ImageKind::Temporal).is_ok());
        assert!(valid.validate(ImageKind::Mix).is_err());
        for extra in [
            "history",
            "geometry",
            "output",
            "adapterIdentity",
            "executable",
        ] {
            let mut rejected = controls();
            rejected[extra] = "forged".into();
            assert!(serde_json::from_value::<ImageSettings>(rejected).is_err());
        }
        for (field, bad) in [
            ("mode", json!("automatic")),
            ("depth", json!("opengl")),
            ("jitterX", json!(4.01)),
            ("jitterY", json!(-4.01)),
            ("alpha", json!(-0.1)),
            ("cap", json!(1.01)),
        ] {
            let mut rejected = controls();
            rejected[field] = bad;
            if let Ok(settings) = serde_json::from_value::<TemporalSettings>(rejected) {
                assert!(settings.validate().is_err(), "invalid {field}");
            }
        }
    }

    #[test]
    fn completion_binds_exact_mode_backend_and_adapter() {
        let mut settings: TemporalSettings = serde_json::from_value(controls()).unwrap();
        let mut raw = json!({"schemaVersion":1,"status":"completed","operation":"temporal","backend":"warp",
            "dispatched":true,"historyEligible":false,"width":1,"height":1,"pixels":1});
        let check = |raw: Value, settings, proof| {
            serde_json::from_str::<Completion>(&raw.to_string())
                .unwrap()
                .check(settings, proof)
        };
        assert!(check(raw.clone(), settings, receipt::BackendProof::Warp).is_ok());
        settings.mode = HistoryMode::CarryForward;
        assert!(check(raw.clone(), settings, receipt::BackendProof::Warp).is_err());
        raw["historyEligible"] = true.into();
        let adapter = "000010020000000000000001".parse().unwrap();
        let hardware = receipt::BackendProof::Hardware(adapter);
        raw["backend"] = "hardware".into();
        assert!(check(raw.clone(), settings, hardware).is_err());
        raw["adapterIdentity"] = "000010020000000000000002".into();
        assert!(check(raw.clone(), settings, hardware).is_err());
        raw["adapterIdentity"] = adapter.to_string().into();
        assert!(check(raw, settings, hardware).is_ok());
    }

    #[test]
    fn directory_publishes_only_two_valid_files_at_a_new_name() {
        let home = tempfile::tempdir().unwrap();
        let scratch = files::OutputStage::new(home.path()).unwrap();
        let staged = scratch.path().join("staged");
        fs::create_dir(&staged).unwrap();
        let mut pixel = b"PF\n1 1\n-1.0\n".to_vec();
        pixel.extend([0; 12]);
        fs::write(staged.join(COLOUR), &pixel).unwrap();
        let shape = files::PfmShape::from_receipt(1, 1, 1).unwrap();
        assert!(CheckedFolder::open(&staged, &shape).is_err());
        fs::write(staged.join(HISTORY), &pixel).unwrap();
        fs::write(staged.join("unexpected"), b"keep").unwrap();
        assert!(CheckedFolder::open(&staged, &shape).is_err());
        fs::remove_file(staged.join("unexpected")).unwrap();
        let final_path = home.path().join("named-pair");
        let output = NewResultFolder::select(final_path.clone()).unwrap();
        let good = CheckedFolder::open(&staged, &shape).unwrap();
        fs::create_dir(&final_path).unwrap();
        fs::write(final_path.join("existing"), b"keep").unwrap();
        assert!(output.publish(&scratch, good).is_err());
        assert_eq!(fs::read(final_path.join("existing")).unwrap(), b"keep");
        assert!(!final_path.join(COLOUR).exists() && !final_path.join(HISTORY).exists());
        let final_path = home.path().join("new-pair");
        let output = NewResultFolder::select(final_path.clone()).unwrap();
        output
            .publish(&scratch, CheckedFolder::open(&staged, &shape).unwrap())
            .unwrap();
        assert!(!staged.exists());
        for name in [COLOUR, HISTORY] {
            assert_eq!(fs::read(final_path.join(name)).unwrap(), pixel);
        }
    }
}
