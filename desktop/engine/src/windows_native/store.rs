//! Versioned, private install generations. A venv contains absolute launchers,
//! so its generation keeps the same path from creation through use. Only the
//! small current.json pointer changes. An interrupted install is never current.
use super::{
    install_lifecycle::PreparationError,
    paths::{child_dir, regular},
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Ready {
    schema: u8,
    id: String,
    version: String,
    generation: String,
}

fn receipt_bytes(path: &Path) -> Result<Vec<u8>, String> {
    regular(path, false)?;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(4097)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 4096 {
        return Err("The component receipt is too large.".into());
    }
    Ok(bytes)
}
fn decode_receipt(bytes: &[u8]) -> Result<Ready, String> {
    serde_json::from_slice(bytes).map_err(|_| "The component receipt is invalid.".into())
}
fn load(path: &Path) -> Result<Ready, String> {
    decode_receipt(&receipt_bytes(path)?)
}
fn generation_suffix(tail: &str) -> bool {
    tail.len() == 16 && tail.bytes().all(|b| b.is_ascii_alphanumeric())
}
pub(super) fn generation(name: &str) -> bool {
    name.strip_prefix("generation-")
        .is_some_and(generation_suffix)
}
pub(super) const INITIAL_REVISION: &str = "initial";

pub(super) fn bound_revision(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(super) fn valid_selection_revision(value: &str) -> bool {
    value == INITIAL_REVISION || bound_revision(value)
}

fn revision_path(dir: &Path, generation: &str) -> PathBuf {
    debug_assert!(self::generation(generation));
    dir.join(format!("selection-{generation}.revision"))
}

fn active_revision(dir: &Path, generation: &str) -> Result<Option<String>, String> {
    let path = revision_path(dir, generation);
    if !path_present(&path)? {
        return Ok(None);
    }
    regular(&path, false)?;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(33).read_to_end(&mut bytes))
        .map_err(|e| format!("Could not read the selection revision: {e}"))?;
    let revision = String::from_utf8(bytes)
        .ok()
        .filter(|value| bound_revision(value))
        .ok_or("The managed selection revision is invalid.")?;
    Ok(Some(revision))
}

fn next_revision() -> Result<String, String> {
    let mut bytes = [0; 16];
    getrandom::fill(&mut bytes).map_err(|_| "Could not reserve a new selection revision.")?;
    Ok(super::install_lifecycle::hex(&bytes))
}

fn stamp_revision(dir: &Path, generation: &str, revision: &str) -> Result<(), String> {
    // tempfile's Windows persist passes these paths directly to Win32.
    #[cfg(windows)]
    let extended = super::os::extended_selection_path(dir)?;
    #[cfg(windows)]
    let dir = extended.as_path();
    let mut stamp = tempfile::NamedTempFile::new_in(dir)
        .map_err(|e| format!("Could not stage the selection revision: {e}"))?;
    stamp
        .as_file_mut()
        .write_all(revision.as_bytes())
        .and_then(|()| stamp.as_file().sync_all())
        .map_err(|e| format!("Could not flush the selection revision: {e}"))?;
    stamp
        .persist(revision_path(dir, generation))
        .map_err(|e| format!("Could not publish the selection revision: {e}"))?;
    if active_revision(dir, generation)?.as_deref() != Some(revision) {
        return Err("The managed selection revision could not be confirmed.".into());
    }
    Ok(())
}

#[cfg(windows)]
fn move_selection_pointer(from: &Path, to: &Path) -> Result<(), String> {
    super::os::restore_selection_pointer(from, to)
}

// The portable store fixture has the same cooperating exclusive lease;
// production always uses the Windows no-replace move above.
#[cfg(not(windows))]
fn move_selection_pointer(from: &Path, to: &Path) -> Result<(), String> {
    if path_present(to)? {
        return Err("A selection receipt already exists; it was not overwritten.".into());
    }
    fs::rename(from, to).map_err(|e| e.to_string())
}

fn path_present(path: &Path) -> Result<bool, String> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("Could not inspect a managed component path: {e}")),
    }
}

pub(super) fn directory(
    local: &Path,
    id: &str,
    version: &str,
    create: bool,
) -> Result<Option<PathBuf>, String> {
    regular(local, true)?;
    let mut path = local.to_owned();
    for name in ["Rusty Stack", "components", id, version] {
        if name.is_empty()
            || name == "."
            || name == ".."
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b" .-+".contains(&b))
        {
            return Err("Invalid compiled installation path.".into());
        }
        if create {
            path = child_dir(&path, name)?;
            continue;
        }
        path.push(name);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.to_string()),
            Ok(_) => regular(&path, true)?,
        }
    }
    Ok(Some(path))
}

pub(super) fn selected(
    dir: &Path,
    id: &str,
    version: &str,
) -> Result<Option<(String, PathBuf)>, String> {
    let pointer = dir.join("current.json");
    match fs::symlink_metadata(&pointer) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
        _ => {}
    };
    let ready = load(&pointer)?;
    if ready.schema != 1
        || ready.id != id
        || ready.version != version
        || !generation(&ready.generation)
    {
        return Err("The component pointer does not identify a valid installation.".into());
    }
    let base = dir.join(&ready.generation);
    regular(&base, true)?;
    if load(&base.join("installed.json"))? != ready {
        return Err("The selected generation and component receipts disagree.".into());
    }
    let payload = base.join("payload");
    regular(&payload, true)?;
    Ok(Some((ready.generation, payload)))
}
pub(super) fn selected_exact(
    dir: &Path,
    id: &str,
    version: &str,
    expected: &str,
) -> Result<(String, PathBuf), String> {
    let found = selected(dir, id, version)?.ok_or("No selected managed component exists.")?;
    if found.0 != expected {
        return Err("The reviewed component generation has changed. Refresh and retry.".into());
    }
    Ok(found)
}
/// Under the caller's version lease, distinguish a known former
/// generation from unreadable selection evidence. Do not verify or move it.
pub(super) fn selected_generation_for_verification(
    dir: &Path,
    id: &str,
    version: &str,
    expected: &str,
) -> Result<Option<PathBuf>, String> {
    Ok(selected(dir, id, version)?
        .filter(|(generation, _)| generation == expected)
        .map(|(_, payload)| payload))
}

/// The caller holds this version's operation lease for the whole check.
/// Unlike discovery this does not acquire another lease or scan tombs.
/// Only a proved absence or different selection is `None`; unreadable or
/// malformed evidence is still an error, never an invalidation receipt.
pub(super) fn selected_exact_occurrence(
    dir: &Path,
    id: &str,
    version: &str,
    expected_generation: &str,
    expected_revision: &str,
) -> Result<Option<PathBuf>, String> {
    if !generation(expected_generation) || !valid_selection_revision(expected_revision) {
        return Err("The reviewed selection identity is invalid. Check this PC again.".into());
    }
    let Some((generation, payload)) = selected(dir, id, version)? else {
        return Ok(None);
    };
    if generation != expected_generation {
        return Ok(None);
    }
    let revision = active_revision(dir, &generation)?;
    Ok((revision.as_deref().unwrap_or(INITIAL_REVISION) == expected_revision).then_some(payload))
}

#[cfg(test)]
pub(super) fn current(dir: &Path, id: &str, version: &str) -> Result<Option<PathBuf>, String> {
    Ok(selected(dir, id, version)?.map(|(_, p)| p))
}
fn lock(dir: &Path, options: &fs::OpenOptions) -> Result<fs::File, String> {
    let name = dir.join(".operation");
    if path_present(&name)? {
        regular(&name, false)?;
    }
    let f = options
        .open(&name)
        .map_err(|e| format!("Could not access the component operation lock: {e}"))?;
    f.try_lock()
        .map_err(|_| "This component has another active operation; wait for it before retrying.")?;
    Ok(f)
}
pub(super) fn lease(dir: &Path, create: bool) -> Result<fs::File, String> {
    lock(
        dir,
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(create)
            .truncate(false),
    )
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RemovalStage {
    BeforeMove,
    ReceiptOnly,
}

#[derive(Debug)]
pub(super) struct InterruptedRemoval {
    pub(super) generation: String,
    pub(super) payload: PathBuf,
    pub(super) revision: Option<String>,
    tomb: PathBuf,
    receipt: Vec<u8>,
    stage: RemovalStage,
}

#[derive(Debug)]
pub(super) enum Inventory {
    Selected(String, PathBuf, String),
    Missing,
    Interrupted(InterruptedRemoval),
    RetainedReceipt(InterruptedRemoval),
    /// The interrupted-removal scan could not prove a safe, unique outcome.
    /// Discovery must not expose its paths or treat that uncertainty as missing.
    RecoveryBlocked,
}

/// Inspect only the named component's version directory, after proving that
/// no generation is selected and acquiring its existing exclusive lease.
fn interrupted_removal(
    dir: &Path,
    id: &str,
    version: &str,
) -> Result<Option<InterruptedRemoval>, String> {
    regular(dir, true)?;
    let mut interrupted = None;
    for entry in
        fs::read_dir(dir).map_err(|e| format!("Could not inspect retained removals: {e}"))?
    {
        let entry = entry.map_err(|e| format!("Could not inspect a retained removal: {e}"))?;
        let name = entry.file_name();
        let Some(identity) = name
            .to_str()
            .and_then(|name| name.strip_prefix("removed-"))
            .and_then(|name| name.strip_suffix(".json"))
        else {
            continue;
        };
        let (suffix, revision) = identity
            .split_once('-')
            .map_or((identity, None), |(suffix, revision)| {
                (suffix, Some(revision))
            });
        if !generation_suffix(suffix) {
            continue;
        }
        let generation = format!("generation-{suffix}");
        let original = dir.join(&generation);
        let has_original = path_present(&original)?;
        if !has_original && revision.is_none() {
            // Completed or recycled canonical history is not a pending attempt.
            // Do not read its receipt or inspect retained files.
            continue;
        }
        let retained = dir.join(format!("removed-{suffix}"));
        let (stage, location) = match (has_original, path_present(&retained)?) {
            (true, false) => (RemovalStage::BeforeMove, &original),
            (false, true) => (RemovalStage::ReceiptOnly, &retained),
            (true, true) => {
                return Err("Both the original and retained removal directories exist.".into());
            }
            (false, false) => {
                return Err("The receipt has no original or retained directory.".into());
            }
        };
        if stage == RemovalStage::ReceiptOnly && path_present(&retained.with_extension("json"))? {
            return Err("A canonical removal receipt already exists.".into());
        }
        regular(location, true)?;
        if let Some(revision) = revision {
            if !bound_revision(revision)
                || active_revision(dir, &generation)?.as_deref() != Some(revision)
            {
                return Err(
                    "The interrupted removal does not match its managed selection revision.".into(),
                );
            }
        }
        let tomb = entry.path();
        let bytes = receipt_bytes(&tomb)?;
        let ready = decode_receipt(&bytes)?;
        if ready.schema != 1
            || ready.id != id
            || ready.version != version
            || ready.generation != generation
        {
            return Err(
                "A retained removal receipt does not match this component and generation.".into(),
            );
        }
        // Both receipts use the same bytes. Never trust a moved directory,
        // or restore the original, through a mismatched record.
        if receipt_bytes(&location.join("installed.json"))? != bytes {
            return Err("The interrupted removal and installed receipts do not match.".into());
        }
        let payload = location.join("payload");
        regular(&payload, true)?;
        if interrupted.is_some() {
            return Err(
                "More than one interrupted removal was found; no generation was selected.".into(),
            );
        }
        interrupted = Some(InterruptedRemoval {
            generation,
            payload,
            revision: revision.map(str::to_owned),
            tomb,
            receipt: bytes,
            stage,
        });
    }
    Ok(interrupted)
}

/// An original selection takes only one bounded stamp check; it never reads
/// history. That snapshot can age before use: deactivation always rechecks
/// both identifiers under the lease. Read an existing stamp under the lease
/// so discovery cannot publish a new revision before deactivation commits.
pub(super) fn inventory(dir: &Path, id: &str, version: &str) -> Result<Inventory, String> {
    if let Some((generation, payload)) = selected(dir, id, version)? {
        if !path_present(&revision_path(dir, &generation))? {
            return Ok(Inventory::Selected(
                generation,
                payload,
                INITIAL_REVISION.into(),
            ));
        }
    }
    let _lease = lock(dir, fs::OpenOptions::new().read(true))?;
    if let Some((generation, payload)) = selected(dir, id, version)? {
        let revision =
            active_revision(dir, &generation)?.unwrap_or_else(|| INITIAL_REVISION.into());
        return Ok(Inventory::Selected(generation, payload, revision));
    }
    Ok(match interrupted_removal(dir, id, version) {
        Ok(Some(pending)) if pending.stage == RemovalStage::ReceiptOnly => {
            Inventory::RetainedReceipt(pending)
        }
        Ok(Some(pending)) => Inventory::Interrupted(pending),
        Ok(None) => Inventory::Missing,
        Err(_) => Inventory::RecoveryBlocked,
    })
}

/// The caller must hold the exclusive version lease through this check and
/// any subsequent install. Never stage over unresolved removal custody.
pub(super) fn selection_for_install(
    dir: &Path,
    id: &str,
    version: &str,
) -> Result<Option<(String, PathBuf)>, String> {
    if let Some(current) = selected(dir, id, version)? {
        return Ok(Some(current));
    }
    if let Some(pending) = interrupted_removal(dir, id, version)? {
        if pending.stage == RemovalStage::ReceiptOnly {
            return Err("Check this PC and finalize the removal receipt before installing.".into());
        }
        return Err(match pending.revision {
            Some(_) => "An interrupted removal retained this installation. Check this PC and review Finish removal or Restore selection before installing again.",
            None => "An older interrupted removal retained this installation. This build cannot confirm a safe restore for that receipt. No installation files were changed.",
        }.into());
    }
    Ok(None)
}

fn reviewed_interruption(
    dir: &Path,
    id: &str,
    version: &str,
    expected: &str,
    expected_revision: &str,
    expected_stage: RemovalStage,
) -> Result<InterruptedRemoval, String> {
    if !generation(expected) || !bound_revision(expected_revision) {
        return Err("The reviewed removal generation or revision is invalid.".into());
    }
    let current = dir.join("current.json");
    if path_present(&current)? {
        return Err("A current selection already exists; no generation was replaced.".into());
    }
    let pending = interrupted_removal(dir, id, version)?
        .ok_or("No interrupted removal remains. Check this PC again.")?;
    if pending.generation != expected || pending.revision.as_deref() != Some(expected_revision) {
        return Err("The reviewed removal selection has changed or has no bound revision. Check this PC again.".into());
    }
    if pending.stage != expected_stage {
        return Err("The reviewed removal state changed. Check this PC again.".into());
    }
    Ok(pending)
}

/// The caller owns the exclusive version lease and provides a no-overwrite
/// same-directory move. Only the exact reviewed pointer is moved back; this
/// does not verify or move any payload files.
pub(super) fn restore_selection(
    dir: &Path,
    id: &str,
    version: &str,
    expected: &str,
    expected_revision: &str,
    commit: impl FnOnce(&Path, &Path) -> Result<(), PreparationError>,
) -> Result<(String, PathBuf), PreparationError> {
    let pending = reviewed_interruption(
        dir,
        id,
        version,
        expected,
        expected_revision,
        RemovalStage::BeforeMove,
    )?;
    let current = dir.join("current.json");
    if path_present(&current)? {
        return Err("A current selection already exists; no generation was replaced.".into());
    }
    commit(&pending.tomb, &current)?;
    // A successful commit callback alone is not the selection receipt. Never
    // attempt to roll back or report cancellation after invoking the mover.
    let (generation, payload) = selected_exact(dir, id, version, expected).map_err(|e| {
        format!(
            "The restored selection could not be confirmed. Check this PC before trying again: {e}"
        )
    })?;
    if payload != pending.payload
        || active_revision(dir, &generation)?.as_deref() != Some(expected_revision)
        || path_present(&pending.tomb)?
    {
        return Err("The restored selection revision, original location or moved receipt could not be confirmed. Check this PC before trying again.".into());
    }
    Ok((generation, payload))
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum FinishedRemoval {
    Completed(PathBuf),
    ReceiptPending { retained: PathBuf, detail: String },
}

/// Finish a reviewed, already deactivated attempt. The caller owns the
/// existing exclusive version lease. Neither failure nor success reselects it.
pub(super) fn finish_removal(
    dir: &Path,
    id: &str,
    version: &str,
    expected: &str,
    expected_revision: &str,
    check: impl FnOnce() -> Result<(), PreparationError>,
) -> Result<FinishedRemoval, PreparationError> {
    finish_removal_with_move(
        dir,
        id,
        version,
        expected,
        expected_revision,
        check,
        move_selection_pointer,
    )
}

fn finish_removal_with_move(
    dir: &Path,
    id: &str,
    version: &str,
    expected: &str,
    expected_revision: &str,
    check: impl FnOnce() -> Result<(), PreparationError>,
    mut move_no_replace: impl FnMut(&Path, &Path) -> Result<(), String>,
) -> Result<FinishedRemoval, PreparationError> {
    let pending = reviewed_interruption(
        dir,
        id,
        version,
        expected,
        expected_revision,
        RemovalStage::BeforeMove,
    )?;
    let paths = removal_paths(dir, &pending);
    let history = paths.retained.with_extension("json");
    if path_present(&paths.pointer)? || path_present(&paths.retained)? || path_present(&history)? {
        return Err(
            "A selection or retained removal already exists; nothing was overwritten.".into(),
        );
    }
    check()?;
    move_no_replace(&paths.original, &paths.retained).map_err(unconfirmed_retention)?;
    // The payload move committed. A later cancellation cannot undo it.
    promote_retained_receipt(dir, pending, paths, |from, to| {
        move_no_replace(from, to).map_err(Into::into)
    })
}

/// Complete only the bound receipt after a previously proved payload move.
/// The caller holds the same exclusive component lease used by all mutations.
pub(super) fn finalize_removal_receipt(
    dir: &Path,
    id: &str,
    version: &str,
    expected: &str,
    expected_revision: &str,
    check: impl FnOnce() -> Result<(), PreparationError>,
) -> Result<FinishedRemoval, PreparationError> {
    let pending = reviewed_interruption(
        dir,
        id,
        version,
        expected,
        expected_revision,
        RemovalStage::ReceiptOnly,
    )?;
    let paths = removal_paths(dir, &pending);
    promote_retained_receipt(dir, pending, paths, |from, to| {
        // This branch has not moved a payload. Honor explicit cancellation
        // immediately before the first write, after rechecking custody.
        check()?;
        move_selection_pointer(from, to).map_err(Into::into)
    })
}

fn removal_paths(dir: &Path, pending: &InterruptedRemoval) -> Deactivated {
    Deactivated {
        original: dir.join(&pending.generation),
        retained: dir.join(pending.generation.replacen("generation-", "removed-", 1)),
        tomb: pending.tomb.clone(),
        pointer: dir.join("current.json"),
    }
}

fn unconfirmed_retention(detail: String) -> String {
    format!(
        "The retained removal could not be confirmed. No selection was restored. \
         Check this PC before taking another action: {detail}"
    )
}

fn promote_retained_receipt(
    dir: &Path,
    pending: InterruptedRemoval,
    paths: Deactivated,
    commit: impl FnOnce(&Path, &Path) -> Result<(), PreparationError>,
) -> Result<FinishedRemoval, PreparationError> {
    let Deactivated {
        original,
        retained,
        tomb,
        pointer,
    } = paths;
    let history = retained.with_extension("json");
    let confirm_retained = || -> Result<(), String> {
        if path_present(&original)? || path_present(&pointer)? {
            return Err("The original directory or a current selection is still present.".into());
        }
        regular(&retained, true)?;
        regular(&retained.join("payload"), true)?;
        if receipt_bytes(&retained.join("installed.json"))? != pending.receipt
            || active_revision(dir, &pending.generation)?.as_deref() != pending.revision.as_deref()
        {
            return Err(
                "The retained generation receipt or removal revision does not match.".into(),
            );
        }
        Ok(())
    };
    confirm_retained().map_err(unconfirmed_retention)?;
    let finalize_receipt = || -> Result<(), PreparationError> {
        if path_present(&history)? {
            return Err("A canonical removal receipt already exists.".into());
        }
        if receipt_bytes(&tomb)? != pending.receipt {
            return Err("The pending receipt changed before it could be finalized.".into());
        }
        commit(&tomb, &history)?;
        if path_present(&tomb)? || receipt_bytes(&history)? != pending.receipt {
            return Err("The moved receipt could not be confirmed.".into());
        }
        Ok(())
    };
    if let Err(error) = finalize_receipt() {
        let detail = match error {
            PreparationError::Canceled => return Err(PreparationError::Canceled),
            PreparationError::Failed(detail) => detail,
        };
        // Return a separate location only if the exact payload is still
        // positively known to be retained and inactive.
        if confirm_retained().is_err() {
            return Err(unconfirmed_retention(detail).into());
        }
        return Ok(FinishedRemoval::ReceiptPending { retained, detail });
    }
    confirm_retained().map_err(unconfirmed_retention)?;
    Ok(FinishedRemoval::Completed(retained))
}

struct Deactivated {
    original: PathBuf,
    retained: PathBuf,
    tomb: PathBuf,
    pointer: PathBuf,
}

fn begin_removal(
    dir: &Path,
    id: &str,
    version: &str,
    expected_generation: &str,
    expected_revision: &str,
) -> Result<Deactivated, String> {
    if !valid_selection_revision(expected_revision) {
        return Err("The reviewed selection revision is invalid.".into());
    }
    let (name, payload) = selected_exact(dir, id, version, expected_generation)?;
    let previous = active_revision(dir, &name)?;
    if previous.as_deref().unwrap_or(INITIAL_REVISION) != expected_revision {
        return Err("The reviewed selection revision changed. Check this PC again.".into());
    }
    let suffix = name
        .strip_prefix("generation-")
        .ok_or("Unexpected generation identity.")?;
    let original = payload
        .parent()
        .ok_or("Missing generation directory.")?
        .to_owned();
    let retained = dir.join(format!("removed-{suffix}"));
    let legacy_tomb = dir.join(format!("removed-{suffix}.json"));
    let revision = next_revision()?;
    let tomb = dir.join(format!("removed-{suffix}-{revision}.json"));
    if previous.as_deref() == Some(revision.as_str())
        || path_present(&retained)?
        || path_present(&legacy_tomb)?
        || path_present(&tomb)?
    {
        return Err(
            "There is already a retained removal with this identity; nothing was overwritten."
                .into(),
        );
    }
    // Publish this occurrence before moving current. If moving current fails,
    // do not rewind the revision and accidentally revalidate old reviews.
    stamp_revision(dir, &name, &revision)?;
    let pointer = dir.join("current.json");
    move_selection_pointer(&pointer, &tomb)
        .map_err(|e| format!("Could not deactivate this component: {e}"))?;
    Ok(Deactivated {
        original,
        retained,
        tomb,
        pointer,
    })
}

#[cfg(all(test, windows))]
pub(super) fn interrupt_removal_for_test(
    dir: &Path,
    id: &str,
    version: &str,
    generation: &str,
    previous_revision: &str,
) -> String {
    begin_removal(dir, id, version, generation, previous_revision).unwrap();
    active_revision(dir, generation).unwrap().unwrap()
}

pub(super) fn remove(
    dir: &Path,
    id: &str,
    version: &str,
    expected_generation: &str,
    expected_revision: &str,
) -> Result<PathBuf, String> {
    let Deactivated {
        original,
        retained,
        tomb,
        pointer,
    } = begin_removal(dir, id, version, expected_generation, expected_revision)?;
    if let Err(e) = fs::rename(original, &retained) {
        return match move_selection_pointer(&tomb, &pointer) {
            Ok(()) => Err(format!("Windows could not move the installation; it is still selected. Close any program using it and retry: {e}")),
            Err(restore) => Err(format!("The component was deactivated but its files were not moved. Its recoverable pointer is {} ({restore}).", tomb.display())),
        };
    }
    // Only a completed payload move publishes the stable historical receipt
    // used by existing readers. An interruption here remains unselected; the
    // original payload is absent, so the attempt tomb is not restorable.
    let history = retained.with_extension("json");
    move_selection_pointer(&tomb, &history).map_err(|error| {
        format!(
            "The component is inactive and its files are retained at {}. The completed removal receipt could not be finalized. Check this PC before retrying: {error}",
            retained.display()
        )
    })?;
    Ok(retained)
}
pub(super) struct Stage {
    pub(crate) dir: tempfile::TempDir,
    pub(crate) payload: PathBuf,
    pub(crate) work: PathBuf,
}
impl Stage {
    pub(super) fn new(root: &Path) -> Result<Self, String> {
        let dir = tempfile::Builder::new()
            .prefix("generation-")
            .rand_bytes(16)
            .tempdir_in(root)
            .map_err(|e| e.to_string())?;
        let payload = child_dir(dir.path(), "payload")?;
        let work = child_dir(dir.path(), "work")?;
        Ok(Self { dir, payload, work })
    }
    fn abort(self, error: PreparationError) -> Result<Option<PathBuf>, String> {
        // The exact TempDir is owned by this unregistered attempt, never a
        // selected generation. Check close explicitly rather than trusting Drop.
        let path = self.dir.path().to_owned();
        let failure = match self.dir.close() {
            Ok(()) => error,
            Err(cleanup) => error.cleanup_failed(format!(
                "Could not remove temporary installation files at {}: {cleanup}.",
                path.display()
            )),
        };
        match failure {
            PreparationError::Canceled => Ok(None),
            PreparationError::Failed(error) => Err(error),
        }
    }

    #[cfg(test)]
    pub(super) fn publish(self, root: &Path, id: &str, version: &str) -> Result<PathBuf, String> {
        self.finish(root, id, version, Ok(()), || Ok(()))?
            .ok_or_else(|| "Unexpected test publication cancellation.".into())
    }

    /// None is a confirmed pre-publication cancellation, never best-effort
    /// cleanup. The caller keeps the component lease across finish.
    pub(super) fn finish(
        self,
        root: &Path,
        id: &str,
        version: &str,
        prepared: Result<(), PreparationError>,
        check: impl Fn() -> Result<(), PreparationError>,
    ) -> Result<Option<PathBuf>, String> {
        if let Err(error) = prepared.and_then(|()| check()) {
            return self.abort(error);
        }
        let name = self
            .dir
            .path()
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or("Invalid installation generation.")?;
        if !generation(name) {
            return Err("Unexpected installation generation name.".into());
        }
        let receipt = Ready {
            schema: 1,
            id: id.into(),
            version: version.into(),
            generation: name.into(),
        };
        let data = serde_json::to_vec(&receipt).map_err(|e| e.to_string())?;
        // Only this private, never-published scratch directory is cleaned.
        fs::remove_dir_all(&self.work)
            .map_err(|e| format!("Could not clean the temporary downloads: {e}"))?;
        let save = |f: &mut fs::File| -> Result<(), String> {
            f.write_all(&data)
                .and_then(|_| f.sync_all())
                .map_err(|e| e.to_string())
        };
        save(
            &mut fs::File::create_new(self.dir.path().join("installed.json"))
                .map_err(|e| e.to_string())?,
        )?;
        // tempfile's Windows persist sends both sibling paths directly to
        // Win32. Stage the pointer in the same directory with the verbatim
        // prefix used for revision receipts; leave the payload path unchanged.
        #[cfg(windows)]
        let extended_root = super::os::extended_selection_path(root)?;
        #[cfg(windows)]
        let root = extended_root.as_path();
        let mut pointer = tempfile::NamedTempFile::new_in(root).map_err(|e| e.to_string())?;
        save(pointer.as_file_mut())?;
        if let Err(error) = check() {
            let error = match pointer.close() {
                Ok(()) => error,
                Err(cleanup) => error.cleanup_failed(format!(
                    "Could not remove the pending installation receipt: {cleanup}."
                )),
            };
            return self.abort(error);
        }
        // This replacement commits the prepared generation. Cancellation
        // after the decision cannot turn a committed result into canceled.
        // If commit fails, the TempDir is dropped and old current remains.
        pointer
            .persist(root.join("current.json"))
            .map_err(|e| format!("Could not select the verified installation: {e}"))?;
        let _kept = self.dir.keep();
        Ok(Some(self.payload))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_exact_rejects_removed_and_replaced_generations_without_mutation() {
        let tmp = tempfile::tempdir().unwrap();
        let root = directory(tmp.path(), "rocm", "10.2.0", true)
            .unwrap()
            .unwrap();
        let first = Stage::new(&root)
            .unwrap()
            .publish(&root, "rocm", "10.2.0")
            .unwrap();
        let (first_id, first_path) = selected(&root, "rocm", "10.2.0").unwrap().unwrap();
        assert_eq!(first_path, first);
        assert_eq!(
            selected_exact(&root, "rocm", "10.2.0", &first_id)
                .unwrap()
                .1,
            first
        );
        let second = Stage::new(&root)
            .unwrap()
            .publish(&root, "rocm", "10.2.0")
            .unwrap();
        assert!(selected_exact(&root, "rocm", "10.2.0", &first_id).is_err());
        assert!(
            selected_generation_for_verification(&root, "rocm", "10.2.0", &first_id)
                .unwrap()
                .is_none()
        );
        assert!(
            first.exists(),
            "A stale verification must not deactivate the old payload."
        );
        let (second_id, second_path) = selected(&root, "rocm", "10.2.0").unwrap().unwrap();
        assert_eq!(second, second_path);
        assert!(remove(&root, "rocm", "10.2.0", &first_id, INITIAL_REVISION).is_err());
        assert_eq!(
            selected_exact(&root, "rocm", "10.2.0", &second_id)
                .unwrap()
                .1,
            second
        );
        assert_eq!(
            selected_generation_for_verification(&root, "rocm", "10.2.0", &second_id).unwrap(),
            Some(second)
        );
        remove(&root, "rocm", "10.2.0", &second_id, INITIAL_REVISION).unwrap();
        assert!(selected_exact(&root, "rocm", "10.2.0", &second_id).is_err());
        assert!(
            selected_generation_for_verification(&root, "rocm", "10.2.0", &second_id)
                .unwrap()
                .is_none()
        );
        // An unreadable pointer is not proof of an absent or replaced selection.
        std::fs::write(root.join("current.json"), b"inert invalid receipt").unwrap();
        assert!(selected_generation_for_verification(&root, "rocm", "10.2.0", &second_id).is_err());
    }

    const RECOVERY_ID: &str = "rocm";
    const RECOVERY_VERSION: &str = "10.2.0";

    fn move_exact(from: &Path, to: &Path) -> Result<(), PreparationError> {
        move_selection_pointer(from, to).map_err(Into::into)
    }

    // Follow the real removal sequence just through its first rename. Ending
    // the owning lease after that point leaves the exact on-disk restart state.
    fn stop_after_deactivation(root: &Path) -> (String, PathBuf, PathBuf, String) {
        let a = Stage::new(root).unwrap();
        fs::write(
            a.payload.join("personal.txt"),
            b"leave my configuration alone",
        )
        .unwrap();
        let path = a.publish(root, RECOVERY_ID, RECOVERY_VERSION).unwrap();
        let (generation, selected) = selected(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap()
            .unwrap();
        assert_eq!(path, selected);
        let stopped = begin_removal(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            INITIAL_REVISION,
        )
        .unwrap();
        let revision = active_revision(root, &generation).unwrap().unwrap();
        (generation, selected, stopped.tomb, revision)
    }

    #[test]
    fn finish_removal_completes_only_the_pending_attempt_without_reselection() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let old_lease = lease(root, true).unwrap();
        let old = Stage::new(root)
            .unwrap()
            .publish(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap();
        fs::write(old.join("prior.txt"), b"previous generation").unwrap();
        let (generation, payload, tomb, revision) = stop_after_deactivation(root);
        let receipt = fs::read(&tomb).unwrap();
        drop(old_lease);
        assert!(matches!(
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Inventory::Interrupted(pending) if pending.generation == generation &&
                pending.revision.as_deref() == Some(revision.as_str())
        ));
        let _lease = lease(root, false).unwrap();
        assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap_err()
            .contains("review Finish removal or Restore selection"));
        assert_eq!(
            finish_removal_with_move(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                || Err(PreparationError::Canceled),
                |_, _| panic!("Cancel before the move must not commit.")
            ),
            Err(PreparationError::Canceled)
        );
        assert_eq!(fs::read(&tomb).unwrap(), receipt);
        assert!(payload.exists());
        assert!(!root.join("current.json").exists());

        let (signal, cancellation) = tokio::sync::watch::channel(false);
        let FinishedRemoval::Completed(retained) = finish_removal_with_move(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            || super::super::install_lifecycle::check_install_request(&cancellation),
            |from, to| {
                signal.send_replace(true); // This cannot turn a committed move into cancellation.
                assert!(!root.join("current.json").exists());
                move_selection_pointer(from, to)
            },
        )
        .unwrap() else {
            panic!("A late cancellation must not turn an exact completed move into a failure.");
        };
        assert!(*cancellation.borrow());
        assert_eq!(fs::read(retained.with_extension("json")).unwrap(), receipt);
        assert_eq!(
            fs::read(retained.join("payload/personal.txt")).unwrap(),
            b"leave my configuration alone"
        );
        assert_eq!(
            fs::read(old.join("prior.txt")).unwrap(),
            b"previous generation"
        );
        assert!(!tomb.exists());
        assert!(!payload.parent().unwrap().exists());
        assert!(!root.join("current.json").exists());
        assert_eq!(
            selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            None
        );
        assert!(finish_removal(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            || panic!("A completed attempt is not retryable.")
        )
        .is_err());
    }

    #[test]
    fn finish_removal_fences_stale_occurrences_and_a_new_current_selection() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let _lease = lease(root, true).unwrap();
        let (generation, payload, _, first) = stop_after_deactivation(root);
        let finish = |candidate: &str, revision: &str| {
            finish_removal(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                candidate,
                revision,
                || panic!("The exact pending attempt is not authorized."),
            )
        };
        restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &first,
            move_exact,
        )
        .unwrap();
        let reselected = fs::read(root.join("current.json")).unwrap();
        assert!(finish(&generation, &first).is_err());
        assert_eq!(fs::read(root.join("current.json")).unwrap(), reselected);

        let second =
            begin_removal(root, RECOVERY_ID, RECOVERY_VERSION, &generation, &first).unwrap();
        let revision = active_revision(root, &generation).unwrap().unwrap();
        assert_ne!(revision, first);
        assert!(finish(&generation, &first).is_err());
        assert!(finish(&generation, INITIAL_REVISION).is_err());
        assert!(finish("generation-0000000000000000", &revision).is_err());
        assert_eq!(fs::read(&second.tomb).unwrap(), reselected);
        assert!(payload.exists());
        assert!(!second.retained.exists());

        // A separately selected installation is never displaced; discovery
        // and admission are checked anew under the existing version lease.
        let successor = Stage::new(root)
            .unwrap()
            .publish(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap();
        fs::write(successor.join("new.txt"), b"new selection").unwrap();
        let current = selected(root, RECOVERY_ID, RECOVERY_VERSION).unwrap();
        assert!(finish(&generation, &revision).is_err());
        assert_eq!(
            selected(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            current
        );
        assert_eq!(
            fs::read(successor.join("new.txt")).unwrap(),
            b"new selection"
        );
        assert_eq!(fs::read(second.tomb).unwrap(), reselected);
        assert!(!second.retained.exists());
    }

    #[test]
    fn finish_removal_never_reselects_on_mover_failure_or_ambiguous_completion() {
        for fail_after_move in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let lease_handle = lease(root, true).unwrap();
            let (generation, original, tomb, revision) = stop_after_deactivation(root);
            let receipt = fs::read(&tomb).unwrap();
            let retained = root.join(generation.replacen("generation-", "removed-", 1));
            let history = retained.with_extension("json");
            let result = finish_removal_with_move(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                || Ok(()),
                |from, to| {
                    if fail_after_move && from == original.parent().unwrap() {
                        move_selection_pointer(from, to)?;
                        // A collision happens between the payload and receipt moves.
                        fs::write(&history, b"leave an existing receipt alone").unwrap();
                        Ok(())
                    } else if fail_after_move {
                        move_selection_pointer(from, to)
                    } else {
                        Err("Fixture could not move the payload.".into())
                    }
                },
            );
            match (fail_after_move, result) {
                (
                    true,
                    Ok(FinishedRemoval::ReceiptPending {
                        retained: observed,
                        detail,
                    }),
                ) => {
                    assert_eq!(observed, retained);
                    assert!(!detail.contains(&retained.display().to_string()));
                }
                (false, Err(PreparationError::Failed(message))) => {
                    assert!(message.contains("retained removal could not be confirmed"));
                    assert!(!message.contains(&retained.display().to_string()));
                }
                other => panic!("Unexpected outcome: {other:?}"),
            }
            assert!(!root.join("current.json").exists());
            assert_eq!(fs::read(tomb).unwrap(), receipt);
            let bytes = if fail_after_move {
                assert!(!original.exists());
                assert_eq!(
                    fs::read(history).unwrap(),
                    b"leave an existing receipt alone"
                );
                fs::read(retained.join("payload/personal.txt")).unwrap()
            } else {
                assert!(!retained.exists());
                assert!(!history.exists());
                fs::read(original.join("personal.txt")).unwrap()
            };
            assert_eq!(bytes, b"leave my configuration alone");
            drop(lease_handle);
            let state = inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap();
            assert!(if fail_after_move {
                matches!(state, Inventory::RecoveryBlocked)
            } else {
                matches!(state, Inventory::Interrupted(pending) if pending.generation == generation)
            });
        }
    }

    #[test]
    fn long_publication_can_cancel_or_replace_without_moving_the_previous_generation() {
        let dir = tempfile::tempdir().unwrap();
        let mut root = dir.path().to_owned();
        #[cfg(windows)]
        {
            use std::{
                ffi::OsString,
                os::windows::ffi::{OsStrExt, OsStringExt},
                path::{Component, Prefix},
            };
            // Drive the normal unprefixed production entry even if tempfile
            // is given a verbatim TEMP path by this host.
            if matches!(root.components().next(), Some(Component::Prefix(p))
                if matches!(p.kind(), Prefix::VerbatimDisk(_)))
            {
                let ordinary: Vec<_> = root.as_os_str().encode_wide().skip(4).collect();
                root = OsString::from_wide(&ordinary).into();
            }
        }
        for index in 0..7 {
            root = child_dir(&root, &format!("{index}-{}", "owned".repeat(20))).unwrap();
        }
        let pointer = root.join("current.json");
        assert!(pointer.display().to_string().len() > 600);
        #[cfg(windows)]
        assert!(
            matches!(
                root.components().next(),
                Some(std::path::Component::Prefix(prefix))
                    if matches!(prefix.kind(), std::path::Prefix::Disk(_))
            ),
            "exercise Stage with the ordinary Windows path, not a pre-prefixed fixture"
        );
        let _lease = lease(&root, true).unwrap();
        let first = Stage::new(&root).unwrap();
        fs::write(first.payload.join("previous.txt"), b"old user files").unwrap();
        let old = first.publish(&root, RECOVERY_ID, RECOVERY_VERSION).unwrap();
        let receipt = fs::read(&pointer).unwrap();
        assert_eq!(
            current(&root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Some(old.clone())
        );

        let pending = Stage::new(&root).unwrap();
        let unpublished = pending.dir.path().to_owned();
        let checkpoints = std::cell::Cell::new(0);
        assert_eq!(
            pending.finish(&root, RECOVERY_ID, RECOVERY_VERSION, Ok(()), || {
                let seen = checkpoints.get();
                checkpoints.set(seen + 1);
                if seen == 0 {
                    Ok(())
                } else {
                    Err(PreparationError::Canceled)
                }
            }),
            Ok(None)
        );
        assert_eq!(checkpoints.get(), 2);
        assert_eq!(fs::read(&pointer).unwrap(), receipt);
        assert!(!unpublished.exists());
        assert_eq!(
            current(&root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Some(old.clone())
        );

        let newest = Stage::new(&root).unwrap();
        fs::write(newest.payload.join("new.txt"), b"new generation").unwrap();
        let expected = newest.payload.clone();
        let published = newest
            .publish(&root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap();
        assert_eq!(
            published, expected,
            "the returned payload path must not be rewritten"
        );
        assert_eq!(
            current(&root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Some(expected)
        );
        assert_ne!(fs::read(&pointer).unwrap(), receipt);
        assert_eq!(
            fs::read(old.join("previous.txt")).unwrap(),
            b"old user files"
        );
        assert_eq!(
            fs::read(published.join("new.txt")).unwrap(),
            b"new generation"
        );
    }

    #[test]
    fn long_verified_retained_path_is_separate_from_the_receipt_failure_detail() {
        let dir = tempfile::tempdir().unwrap();
        let mut root = dir.path().to_owned();
        for index in 0..7 {
            root = child_dir(&root, &format!("{index}-{}", "owned".repeat(20))).unwrap();
        }
        let _lease = lease(&root, true).unwrap();
        let (generation, original, tomb, revision) = stop_after_deactivation(&root);
        let receipt = fs::read(&tomb).unwrap();
        let expected = root.join(generation.replacen("generation-", "removed-", 1));
        let history = expected.with_extension("json");
        let outcome = finish_removal_with_move(
            &root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            || Ok(()),
            |from, to| {
                if from == tomb {
                    return Err("Fixture could not finalize the completed removal receipt.".into());
                }
                move_selection_pointer(from, to)
            },
        )
        .unwrap();
        let FinishedRemoval::ReceiptPending { retained, detail } = outcome else {
            panic!(
                "Failure after the exact verified move must report retained custody separately."
            );
        };
        assert_eq!(retained, expected);
        assert!(retained.display().to_string().len() > 600);
        assert_eq!(
            detail,
            "Fixture could not finalize the completed removal receipt."
        );
        assert!(!root.join("current.json").exists());
        assert!(!original.exists());
        assert!(!history.exists());
        assert_eq!(fs::read(tomb).unwrap(), receipt);
        assert_eq!(
            fs::read(retained.join("payload/personal.txt")).unwrap(),
            b"leave my configuration alone"
        );
    }

    #[test]
    fn finish_removal_cannot_complete_when_the_mover_only_claims_success() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let _lease = lease(root, true).unwrap();
        let (generation, original, tomb, revision) = stop_after_deactivation(root);
        let calls = std::cell::Cell::new(0);
        let result = finish_removal_with_move(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            || Ok(()),
            |_, _| {
                calls.set(calls.get() + 1);
                Ok(())
            },
        );
        assert!(matches!(result, Err(PreparationError::Failed(_))));
        assert_eq!(
            calls.get(),
            1,
            "Do not finalize history without the payload move."
        );
        assert!(!root.join("current.json").exists());
        assert!(tomb.exists());
        assert_eq!(
            fs::read(original.join("personal.txt")).unwrap(),
            b"leave my configuration alone"
        );
    }

    #[test]
    fn interrupted_removal_requires_existing_uncontested_lease_and_restores_exact_receipt() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        assert!(inventory(root, RECOVERY_ID, RECOVERY_VERSION).is_err());
        assert_eq!(
            fs::read_dir(root).unwrap().count(),
            0,
            "Read-only inventory creates no lease."
        );

        let op = lease(root, true).unwrap();
        let (generation, path, tomb, revision) = stop_after_deactivation(root);
        let old_receipt = fs::read(&tomb).unwrap();
        fs::write(root.join("unrelated"), b"untouched").unwrap();
        assert!(selected(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap()
            .is_none());
        assert!(
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).is_err(),
            "An outstanding removal is not a recovery offer."
        );
        drop(op);

        let Inventory::Interrupted(found) = inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap()
        else {
            panic!("A stopped, exact deactivation must be distinguishable from a missing installation.");
        };
        assert_eq!(
            (
                &found.generation,
                &found.payload,
                &found.tomb,
                found.revision.as_deref()
            ),
            (&generation, &path, &tomb, Some(revision.as_str()))
        );
        assert!(
            !root.join("current.json").exists(),
            "Inventory must not restore anything."
        );
        assert_eq!(fs::read(&tomb).unwrap(), old_receipt);

        let op = lease(root, false).unwrap();
        assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).is_err());
        for wrong in ["not a generation", "generation-0000000000000000"] {
            assert!(restore_selection(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                wrong,
                &revision,
                |_, _| {
                    panic!("An unreviewed generation cannot reach the move.");
                }
            )
            .is_err());
        }
        assert_eq!(
            restore_selection(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                |_, _| { Err(PreparationError::Canceled) }
            ),
            Err(PreparationError::Canceled)
        );
        assert_eq!(
            restore_selection(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                |_, _| { Err("Fixture could not move the receipt.".into()) }
            ),
            Err("Fixture could not move the receipt.".into())
        );
        assert!(matches!(
            restore_selection(root, RECOVERY_ID, RECOVERY_VERSION, &generation, &revision, |_, _| Ok(())),
            Err(PreparationError::Failed(reason)) if reason.contains("restored selection could not be confirmed")
        ));
        assert_eq!(fs::read(&tomb).unwrap(), old_receipt);
        assert!(!root.join("current.json").exists());

        let calls = std::cell::Cell::new(0);
        let result = restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            |src, dst| {
                calls.set(calls.get() + 1);
                assert_eq!(src, tomb);
                assert_eq!(dst, root.join("current.json"));
                assert!(
                    !dst.exists(),
                    "The app must never ask to replace an existing selection."
                );
                #[cfg(windows)]
                super::super::os::restore_selection_pointer(src, dst)?;
                #[cfg(not(windows))]
                fs::rename(src, dst).map_err(|e| e.to_string())?;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(result, (generation.clone(), path.clone()));
        assert_eq!(calls.get(), 1);
        assert!(!tomb.exists());
        assert_eq!(fs::read(root.join("current.json")).unwrap(), old_receipt);
        assert_eq!(
            fs::read(path.join("personal.txt")).unwrap(),
            b"leave my configuration alone"
        );
        assert_eq!(fs::read(root.join("unrelated")).unwrap(), b"untouched");
        assert_eq!(
            selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Some(result)
        );
        assert!(
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).is_err(),
            "Stamped active observations do not race a live version operation."
        );
        drop(op);
        assert!(matches!(
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Inventory::Selected(_, _, active) if active == revision
        ));
        let _op = lease(root, false).unwrap();
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            |_, _| {
                panic!("A completed move cannot commit twice.");
            }
        )
        .is_err());
    }

    #[test]
    fn occurrence_refusal_distinguishes_proved_change_from_unreadable_evidence() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let _operation = lease(root, true).unwrap();
        let payload = Stage::new(root)
            .unwrap()
            .publish(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap();
        let (expected, _) = selected(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap()
            .unwrap();
        let checked = |generation, revision| {
            selected_exact_occurrence(root, RECOVERY_ID, RECOVERY_VERSION, generation, revision)
        };
        assert_eq!(checked(&expected, INITIAL_REVISION).unwrap(), Some(payload));
        assert_eq!(
            checked("generation-ZZZZZZZZZZZZZZZZ", INITIAL_REVISION).unwrap(),
            None
        );
        assert!(checked("invalid/path", INITIAL_REVISION).is_err());
        let stopped = begin_removal(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &expected,
            INITIAL_REVISION,
        )
        .unwrap();
        assert_eq!(checked(&expected, INITIAL_REVISION).unwrap(), None);
        move_selection_pointer(&stopped.tomb, &stopped.pointer).unwrap();
        let stamp = revision_path(root, &expected);
        fs::write(&stamp, "not a selection stamp").unwrap();
        assert!(checked(&expected, INITIAL_REVISION).is_err());
        fs::write(root.join("current.json"), "not a component receipt").unwrap();
        assert!(checked(&expected, INITIAL_REVISION).is_err());
    }

    #[test]
    fn review_is_bound_to_each_inactive_and_active_occurrence_of_the_same_generation() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let op = lease(root, true).unwrap();
        let (generation, original, first_tomb, first) = stop_after_deactivation(root);
        drop(op);
        let Inventory::Interrupted(first_offer) =
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap()
        else {
            panic!("The first stopped removal must be bound.");
        };
        assert_eq!(first_offer.revision.as_deref(), Some(first.as_str()));

        let op = lease(root, false).unwrap();
        restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &first,
            move_exact,
        )
        .unwrap();
        assert!(!first_tomb.exists());
        let current = root.join("current.json");
        let exact_receipt = fs::read(&current).unwrap();

        // Verify and image admission use the exact same lease and occurrence.
        // Restoration keeps the path/pointer bytes but never revives the old review.
        assert_eq!(
            selected_exact_occurrence(root, RECOVERY_ID, RECOVERY_VERSION, &generation, &first)
                .unwrap(),
            Some(original.clone())
        );
        assert!(selected_exact_occurrence(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            INITIAL_REVISION,
        )
        .unwrap()
        .is_none());
        assert!(selected_exact_occurrence(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            "invalid/path",
        )
        .is_err());

        // The initial active review is stale despite the same selected
        // generation and the same pointer bytes after restoring it.
        assert!(remove(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            INITIAL_REVISION
        )
        .unwrap_err()
        .contains("revision changed"));
        assert_eq!(fs::read(&current).unwrap(), exact_receipt);
        let stopped =
            begin_removal(root, RECOVERY_ID, RECOVERY_VERSION, &generation, &first).unwrap();
        let second = active_revision(root, &generation).unwrap().unwrap();
        assert_ne!(first, second);
        assert_ne!(first_tomb, stopped.tomb);
        assert_eq!(fs::read(&stopped.tomb).unwrap(), exact_receipt);
        drop(op);
        let Inventory::Interrupted(second_offer) =
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap()
        else {
            panic!("The second stopped removal must still be discoverable.");
        };
        assert_eq!(second_offer.revision.as_deref(), Some(second.as_str()));

        let _op = lease(root, false).unwrap();
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &first,
            |_, _| {
                panic!("A stale review of the same generation must not reach the pointer mover.");
            }
        )
        .is_err());
        assert!(!current.exists());
        assert_eq!(fs::read(&stopped.tomb).unwrap(), exact_receipt);
        restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &second,
            move_exact,
        )
        .unwrap();
        assert!(!stopped.tomb.exists());
        assert_eq!(
            selected_exact_occurrence(root, RECOVERY_ID, RECOVERY_VERSION, &generation, &second)
                .unwrap(),
            Some(original.clone())
        );
        assert!(selected_exact_occurrence(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &first,
        )
        .unwrap()
        .is_none());
        assert!(
            remove(root, RECOVERY_ID, RECOVERY_VERSION, &generation, &first)
                .unwrap_err()
                .contains("revision changed")
        );
        assert_eq!(fs::read(&current).unwrap(), exact_receipt);
        assert_eq!(
            fs::read(original.join("personal.txt")).unwrap(),
            b"leave my configuration alone"
        );
    }

    #[test]
    fn a_stamped_selection_is_not_reviewable_while_its_deactivation_lease_is_live() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let op = lease(root, true).unwrap();
        let original = Stage::new(root)
            .unwrap()
            .publish(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap();
        let Inventory::Selected(generation, observed, initial) =
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap()
        else {
            panic!("Ordinary healthy discovery does not require the lease.");
        };
        assert_eq!(observed, original);
        assert_eq!(initial, INITIAL_REVISION);
        // Model the exact phase after durable metadata, before moving the
        // pointer. A lock-free reader cannot advertise this new active epoch.
        let new = "0123456789abcdef0123456789abcdef";
        stamp_revision(root, &generation, new).unwrap();
        assert!(inventory(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap_err()
            .contains("another active operation"));
        drop(op);
        assert!(
            matches!(inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Inventory::Selected(g, p, r) if g == generation && p == original && r == new)
        );
    }

    #[test]
    fn legacy_interruption_is_visible_but_preserved_without_install_or_automatic_migration() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let op = lease(root, true).unwrap();
        let original = Stage::new(root)
            .unwrap()
            .publish(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap();
        fs::write(original.join("personal.txt"), b"existing user preference").unwrap();
        let (generation, _) = selected(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap()
            .unwrap();
        let suffix = generation.strip_prefix("generation-").unwrap();
        let legacy = root.join(format!("removed-{suffix}.json"));
        let current = root.join("current.json");
        move_selection_pointer(&current, &legacy).unwrap();
        let exact = fs::read(&legacy).unwrap();
        drop(op);

        let Inventory::Interrupted(found) = inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap()
        else {
            panic!("Existing same-generation legacy custody remains detectable.");
        };
        assert_eq!(
            (found.generation, found.payload, found.revision),
            (generation.clone(), original.clone(), None)
        );
        let _op = lease(root, false).unwrap();
        assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap_err()
            .contains("cannot confirm a safe restore"));
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            "0123456789abcdef0123456789abcdef",
            |_, _| {
                panic!("Unbound legacy recovery cannot reach the mover.");
            }
        )
        .is_err());
        assert!(finish_removal(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            "0123456789abcdef0123456789abcdef",
            || panic!("Unbound legacy recovery cannot finish removal.")
        )
        .is_err());
        assert_eq!(active_revision(root, &generation).unwrap(), None);
        assert!(!current.exists());
        assert_eq!(fs::read(&legacy).unwrap(), exact);
        assert_eq!(
            fs::read(original.join("personal.txt")).unwrap(),
            b"existing user preference"
        );
    }

    #[test]
    fn mismatched_or_malformed_stamp_blocks_first_discovery_and_mutation_until_clean_recheck() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let op = lease(root, true).unwrap();
        let (generation, payload, tomb, revision) = stop_after_deactivation(root);
        drop(op);
        let stamp = revision_path(root, &generation);
        let installed = payload.parent().unwrap().join("installed.json");
        let original = fs::read(&tomb).unwrap();
        let wrong = if revision == "0123456789abcdef0123456789abcdef" {
            "fedcba9876543210fedcba9876543210"
        } else {
            "0123456789abcdef0123456789abcdef"
        };
        for invalid in [
            wrong,
            "0123456789ABCDEF0123456789ABCDEF",
            "short",
            "0123456789abcdef0123456789abcdef0123456789abcdef",
        ] {
            let op = lease(root, false).unwrap();
            fs::write(&stamp, invalid).unwrap();
            drop(op);
            assert!(matches!(
                inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
                Inventory::RecoveryBlocked
            ));

            let _op = lease(root, false).unwrap();
            assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).is_err());
            assert!(restore_selection(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                |_, _| {
                    panic!("A malformed or mismatched stamp must never reach the mover.");
                }
            )
            .is_err());
            assert!(!root.join("current.json").exists());
            assert_eq!(fs::read(&stamp).unwrap(), invalid.as_bytes());
            assert_eq!(fs::read(&tomb).unwrap(), original);
            assert_eq!(fs::read(&installed).unwrap(), original);
            assert_eq!(
                fs::read(payload.join("personal.txt")).unwrap(),
                b"leave my configuration alone"
            );
        }

        // Repair only the owned fixture stamp; discovery itself must never
        // repair or act. Recheck the same generation and original receipt.
        let op = lease(root, false).unwrap();
        fs::write(&stamp, &revision).unwrap();
        drop(op);
        let Inventory::Interrupted(pending) =
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap()
        else {
            panic!("Correct custody should return to the ordinary exact review.");
        };
        assert_eq!(pending.generation, generation);
        assert_eq!(pending.revision.as_deref(), Some(revision.as_str()));
        assert_eq!(pending.payload, payload);
        assert_eq!(pending.tomb, tomb);
        assert!(!root.join("current.json").exists());
        assert_eq!(fs::read(&tomb).unwrap(), original);
    }

    #[test]
    fn completed_or_recycled_removal_and_unpublished_stage_offer_no_restore() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let op = lease(root, true).unwrap();
        let a = Stage::new(root).unwrap();
        fs::write(a.payload.join("retained"), b"user additions").unwrap();
        a.publish(root, RECOVERY_ID, RECOVERY_VERSION).unwrap();
        let (generation, _) = selected(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap()
            .unwrap();
        let removed = remove(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            INITIAL_REVISION,
        )
        .unwrap();
        let revision = active_revision(root, &generation).unwrap().unwrap();
        let suffix = generation.strip_prefix("generation-").unwrap();
        assert_eq!(
            fs::read(removed.with_extension("json")).unwrap(),
            fs::read(removed.join("installed.json")).unwrap(),
            "Existing readers must see the exact completed removal receipt."
        );
        assert!(!root
            .join(format!("removed-{suffix}-{revision}.json"))
            .exists());
        let staged = Stage::new(root).unwrap();
        fs::write(staged.work.join("in-progress"), b"not installed").unwrap();
        drop(op);

        assert!(matches!(
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Inventory::Missing
        ));
        let op = lease(root, false).unwrap();
        assert_eq!(
            selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            None
        );
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            |_, _| {
                panic!("A completed removal is not an interrupted one.");
            }
        )
        .is_err());
        let recycled = tempfile::tempdir().unwrap();
        let moved = recycled.path().join("manually-moved");
        fs::rename(&removed, &moved).unwrap();
        assert_eq!(
            fs::read(moved.join("payload/retained")).unwrap(),
            b"user additions"
        );
        assert_eq!(
            selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            None
        );
        drop(op);
        assert!(matches!(
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Inventory::Missing
        ));
        assert!(staged.work.join("in-progress").is_file());
    }

    #[test]
    fn moved_payload_survives_reopen_and_only_reviewed_receipt_can_finalize() {
        let sandbox = tempfile::tempdir().unwrap();
        let root = sandbox.path();
        let op = lease(root, true).unwrap();
        let (generation, original, tomb, revision) = stop_after_deactivation(root);
        let receipt = fs::read(&tomb).unwrap();
        let retained = root.join(generation.replacen("generation-", "removed-", 1));
        let history = retained.with_extension("json");

        // A future receipt-only review cannot move a still-original payload.
        assert!(
            finalize_removal_receipt(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                || panic!("BeforeMove cannot enter the receipt-only commit path."),
            )
            .is_err()
        );
        move_selection_pointer(original.parent().unwrap(), &retained).unwrap();
        drop(op);

        assert!(!history.exists() && !root.join("current.json").exists());
        let Inventory::RetainedReceipt(found) =
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap()
        else {
            panic!("A new observer must be able to find the already-retained payload.");
        };
        assert_eq!(found.generation, generation);
        assert_eq!(found.revision.as_deref(), Some(revision.as_str()));
        assert_eq!(found.payload, retained.join("payload"));

        let op = lease(root, false).unwrap();
        assert!(
            selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION)
                .unwrap_err()
                .contains("finalize the removal receipt")
        );
        assert!(
            restore_selection(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                |_, _| panic!("A moved payload can never be restored."),
            )
            .is_err()
        );
        assert!(
            finish_removal(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                || panic!("An old payload-move review must not finalize the new state."),
            )
            .is_err()
        );
        let stale = if revision == "0".repeat(32) {
            "1".repeat(32)
        } else {
            "0".repeat(32)
        };
        for expected in [&stale, &revision] {
            let result = finalize_removal_receipt(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                expected,
                || Err(PreparationError::Canceled),
            );
            if expected == &revision {
                assert_eq!(result, Err(PreparationError::Canceled));
            } else {
                assert!(matches!(result, Err(PreparationError::Failed(_))));
            }
            assert_eq!(fs::read(&tomb).unwrap(), receipt);
            assert!(!history.exists());
        }
        let (signal, cancel) = tokio::sync::watch::channel(false);
        assert_eq!(
            finalize_removal_receipt(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                || {
                    let checked = super::super::install_lifecycle::check_install_request(&cancel);
                    signal.send_replace(true);
                    checked
                },
            )
            .unwrap(),
            FinishedRemoval::Completed(retained.clone())
        );
        assert!(*cancel.borrow(), "A request after the commit decision cannot relabel it.");
        assert!(!root.join("current.json").exists() && !original.exists() && !tomb.exists());
        assert_eq!(fs::read(&history).unwrap(), receipt);
        assert_eq!(
            fs::read(retained.join("payload/personal.txt")).unwrap(),
            b"leave my configuration alone"
        );
        assert_eq!(
            selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            None
        );
        drop(op);
        assert!(matches!(
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Inventory::Missing
        ));
    }

    #[test]
    fn receipt_only_recovery_never_modifies_a_newer_selection() {
        let sandbox = tempfile::tempdir().unwrap();
        let root = sandbox.path();
        let _op = lease(root, true).unwrap();
        let (generation, original, tomb, revision) = stop_after_deactivation(root);
        let old_record = fs::read(&tomb).unwrap();
        let retained = root.join(generation.replacen("generation-", "removed-", 1));
        move_selection_pointer(original.parent().unwrap(), &retained).unwrap();
        let newer = Stage::new(root)
            .unwrap()
            .publish(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap();
        let head = fs::read(root.join("current.json")).unwrap();

        assert!(
            finalize_removal_receipt(
                root,
                RECOVERY_ID,
                RECOVERY_VERSION,
                &generation,
                &revision,
                || panic!("A new selection must prevent any receipt-only mutation."),
            )
            .is_err()
        );
        assert_eq!(
            current(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Some(newer)
        );
        assert_eq!(fs::read(root.join("current.json")).unwrap(), head);
        assert_eq!(fs::read(tomb).unwrap(), old_record);
        assert!(!retained.with_extension("json").exists());
        assert_eq!(
            fs::read(retained.join("payload/personal.txt")).unwrap(),
            b"leave my configuration alone"
        );
    }

    #[test]
    fn receipt_only_recovery_refuses_unverified_custody_or_history() {
        for damaged in ["stamp", "payload-receipt", "history", "missing"] {
            let sandbox = tempfile::tempdir().unwrap();
            let root = sandbox.path();
            let op = lease(root, true).unwrap();
            let (generation, original, tomb, revision) = stop_after_deactivation(root);
            let receipt = fs::read(&tomb).unwrap();
            let retained = root.join(generation.replacen("generation-", "removed-", 1));
            let separately_retained = root.join("fixture-manually-retained");
            let history = retained.with_extension("json");
            move_selection_pointer(original.parent().unwrap(), &retained).unwrap();
            let expected_path = if damaged == "missing" {
                move_selection_pointer(&retained, &separately_retained).unwrap();
                &separately_retained
            } else {
                &retained
            };
            match damaged {
                "stamp" => {
                    fs::write(revision_path(root, &generation), b"inconsistent stamp").unwrap();
                }
                "payload-receipt" => {
                    fs::write(retained.join("installed.json"), b"mismatched receipt").unwrap();
                }
                "history" => {
                    fs::write(&history, b"leave prior history untouched").unwrap();
                }
                "missing" => {}
                _ => unreachable!(),
            }
            drop(op);
            assert!(matches!(
                inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
                Inventory::RecoveryBlocked
            ));
            let _op = lease(root, false).unwrap();
            assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).is_err());
            assert!(
                finalize_removal_receipt(
                    root,
                    RECOVERY_ID,
                    RECOVERY_VERSION,
                    &generation,
                    &revision,
                    || panic!("Unreadable or conflicting custody must not commit."),
                )
                .is_err()
            );
            assert!(!root.join("current.json").exists());
            assert_eq!(fs::read(&tomb).unwrap(), receipt);
            assert_eq!(
                fs::read(expected_path.join("payload/personal.txt")).unwrap(),
                b"leave my configuration alone"
            );
            if damaged == "history" {
                assert_eq!(fs::read(history).unwrap(), b"leave prior history untouched");
            } else {
                assert!(!history.exists());
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn late_windows_receipts_bind_and_finalize_in_deep_local_store_without_policy_changes() {
        use std::{
            ffi::OsString,
            os::windows::ffi::{OsStrExt, OsStringExt},
            path::{Component, Prefix},
        };
        let sandbox = tempfile::tempdir().unwrap();
        let mut plain = sandbox.path().to_owned();
        if matches!(plain.components().next(), Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::VerbatimDisk(_)))
        {
            let plain_units: Vec<_> = plain.as_os_str().encode_wide().skip(4).collect();
            plain = OsString::from_wide(&plain_units).into();
        }
        assert!(
            matches!(plain.components().next(), Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::Disk(_)))
        );
        while plain.as_os_str().encode_wide().count() < 280 {
            plain.push("owned-installation-recovery-path-fixture");
        }
        fs::create_dir_all(&plain).unwrap();
        // Build only synthetic preexisting files; exercise Check, Deactivate
        // and Restore with an ordinary (not already verbatim) long path.
        let extended = super::super::os::extended_selection_path(&plain).unwrap();
        let stage = Stage::new(&extended).unwrap();
        fs::write(stage.payload.join("owned-fixture.txt"), b"preserve").unwrap();
        let op = lease(&plain, true).unwrap();
        stage
            .publish(&extended, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap();
        let Inventory::Selected(generation, payload, initial) =
            inventory(&plain, RECOVERY_ID, RECOVERY_VERSION).unwrap()
        else {
            panic!("Synthetic original generation was not selected.");
        };
        let stopped =
            begin_removal(&plain, RECOVERY_ID, RECOVERY_VERSION, &generation, &initial).unwrap();
        let original_bytes = fs::read(&stopped.tomb).unwrap();
        drop(op);

        let Inventory::Interrupted(found) =
            inventory(&plain, RECOVERY_ID, RECOVERY_VERSION).unwrap()
        else {
            panic!("The exact long-path attempt must be visible.");
        };
        let revision = found.revision.unwrap();
        let _op = lease(&plain, false).unwrap();
        let restored = restore_selection(
            &plain,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            move_exact,
        )
        .unwrap();
        assert_eq!(restored, (generation.clone(), payload.clone()));
        assert_eq!(
            fs::read(payload.join("owned-fixture.txt")).unwrap(),
            b"preserve"
        );
        let kept = remove(
            &plain,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
        )
        .unwrap();
        assert_eq!(
            fs::read(kept.with_extension("json")).unwrap(),
            original_bytes
        );
        assert_eq!(
            fs::read(kept.join("payload/owned-fixture.txt")).unwrap(),
            b"preserve"
        );
        assert!(!plain.join("current.json").exists());
    }

    #[test]
    fn damaged_history_without_an_original_does_not_block_admission_or_a_real_pending_removal() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let op = lease(root, true).unwrap();
        Stage::new(root)
            .unwrap()
            .publish(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap();
        let (historical, _) = selected(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap()
            .unwrap();
        let retained = remove(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &historical,
            INITIAL_REVISION,
        )
        .unwrap();
        let tomb = retained.with_extension("json");
        fs::write(&tomb, b"historical receipt was damaged").unwrap();
        assert_eq!(
            selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            None
        );
        fs::remove_dir_all(&retained).unwrap(); // Fixture-owned, already completed removal only.
        assert_eq!(
            selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            None
        );

        let (pending, payload, _, pending_revision) = stop_after_deactivation(root);
        drop(op);
        match inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap() {
            Inventory::Interrupted(found) => {
                assert_eq!(
                    (found.generation, found.payload, found.revision),
                    (pending, payload, Some(pending_revision))
                )
            }
            _ => panic!("Damaged completed history must not hide a different exact recovery."),
        }
        let _op = lease(root, false).unwrap();
        assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap_err()
            .contains("interrupted removal"));
        assert_eq!(fs::read(&tomb).unwrap(), b"historical receipt was damaged");
    }

    #[test]
    fn ambiguous_or_changed_custody_never_commits_and_does_not_touch_active_selection() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let op = lease(root, true).unwrap();
        let (older, old_payload, old_tomb, old_revision) = stop_after_deactivation(root);
        let (newer, new_payload, new_tomb, new_revision) = stop_after_deactivation(root);
        assert_ne!(older, newer);
        drop(op);

        assert!(matches!(
            inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Inventory::RecoveryBlocked
        ));
        let op = lease(root, false).unwrap();
        assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap_err()
            .contains("More than one"));
        let never = |_: &Path, _: &Path| {
            panic!("Ambiguous custody or a newer selection must never invoke commit.");
        };
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &older,
            &old_revision,
            never
        )
        .is_err());
        assert!(old_tomb.is_file() && new_tomb.is_file());

        // Model a selection already present on restart (e.g. an older app
        // repaired/reinstalled while the abandoned receipt was still there).
        move_selection_pointer(&new_tomb, &root.join("current.json")).unwrap();
        drop(op);
        match inventory(root, RECOVERY_ID, RECOVERY_VERSION).unwrap() {
            Inventory::Selected(new_id, new_path, active) => {
                assert_eq!(
                    (new_id, new_path, active),
                    (newer.clone(), new_payload.clone(), new_revision)
                )
            }
            _ => panic!("Historic custody must not mask a healthy current pointer."),
        }
        let _op = lease(root, false).unwrap();
        assert_eq!(
            selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION).unwrap(),
            Some((newer, new_payload))
        );
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &older,
            &old_revision,
            never
        )
        .is_err());
        assert!(old_tomb.is_file() && old_payload.join("personal.txt").is_file());
    }

    #[test]
    fn contradictory_or_malformed_removal_metadata_cannot_be_reused() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let _op = lease(root, true).unwrap();
        let (generation, payload, tomb, revision) = stop_after_deactivation(root);
        let never = |_: &Path, _: &Path| {
            panic!("Malformed removal custody cannot reach commit.");
        };
        let installed = payload.parent().unwrap().join("installed.json");
        let exact = fs::read(&installed).unwrap();
        let mut equivalent_but_edited = exact.clone();
        equivalent_but_edited.push(b'\n');
        fs::write(&installed, equivalent_but_edited).unwrap();
        assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap_err()
            .contains("receipts do not match"));
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            never
        )
        .is_err());
        fs::write(&installed, exact).unwrap();

        let suffix = generation.strip_prefix("generation-").unwrap();
        let retained = root.join(format!("removed-{suffix}"));
        fs::create_dir(&retained).unwrap();
        assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap_err()
            .contains("Both the original and retained"));
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            never
        )
        .is_err());
        fs::remove_dir(retained).unwrap();

        fs::write(&tomb, br#"{"schema":1,"id":"other","version":"10.2.0","generation":"generation-0000000000000000"}"#).unwrap();
        assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap_err()
            .contains("does not match this component"));
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            never
        )
        .is_err());
        fs::remove_file(&tomb).unwrap();
        fs::create_dir(&tomb).unwrap();
        assert!(selection_for_install(root, RECOVERY_ID, RECOVERY_VERSION)
            .unwrap_err()
            .contains("unexpected managed component path"));
        assert!(restore_selection(
            root,
            RECOVERY_ID,
            RECOVERY_VERSION,
            &generation,
            &revision,
            never
        )
        .is_err());
        assert!(!root.join("current.json").exists());
        assert_eq!(
            fs::read(payload.join("personal.txt")).unwrap(),
            b"leave my configuration alone"
        );
    }

    #[test]
    fn removing_selected_generation_preserves_old_sdk_in_both_install_orders() {
        for legacy_first in [true, false] {
            let root = tempfile::tempdir().unwrap();
            let legacy = root.path().join("hip-7.2-driver");
            let legacy_write = || {
                fs::create_dir(&legacy).unwrap();
                fs::write(legacy.join("sentinel"), b"legacy HIP untouched").unwrap();
            };
            if legacy_first {
                legacy_write()
            }
            let d = directory(root.path(), "rocm", "10.2.0", true)
                .unwrap()
                .unwrap();
            let key = lease(&d, true).unwrap();
            assert!(lease(&d, false).is_err());
            let a = Stage::new(&d).unwrap();
            fs::write(a.payload.join("owned"), b"sdk").unwrap();
            a.publish(&d, "rocm", "10.2.0").unwrap();
            if !legacy_first {
                legacy_write()
            }
            let (gen, p) = selected(&d, "rocm", "10.2.0").unwrap().unwrap();
            fs::write(p.join("user-added"), b"keep").unwrap();
            assert!(remove(&d, "rocm", "10.2.0", "generation-invalid", INITIAL_REVISION).is_err());
            let removed = remove(&d, "rocm", "10.2.0", &gen, INITIAL_REVISION).unwrap();
            assert!(current(&d, "rocm", "10.2.0").unwrap().is_none());
            assert!(!p.exists());
            assert_eq!(
                fs::read(removed.join("payload/user-added")).unwrap(),
                b"keep"
            );
            assert_eq!(
                fs::read(legacy.join("sentinel")).unwrap(),
                b"legacy HIP untouched"
            );
            drop(key);
        }
    }
    #[test]
    fn last_precommit_cancel_keeps_old_selection_and_cleans_all_staging() {
        let tmp = tempfile::tempdir().unwrap();
        let root = directory(tmp.path(), "rocm", "10.2.0", true)
            .unwrap()
            .unwrap();
        let _lease = lease(&root, true).unwrap();
        let old = Stage::new(&root)
            .unwrap()
            .publish(&root, "rocm", "10.2.0")
            .unwrap();
        let old_pointer = fs::read(root.join("current.json")).unwrap();
        let baseline_count = fs::read_dir(&root).unwrap().count();
        let staged = Stage::new(&root).unwrap();
        let path = staged.dir.path().to_owned();
        fs::write(staged.work.join("partial"), b"owned").unwrap();
        let checks = std::cell::Cell::new(0);
        let result = staged
            .finish(&root, "rocm", "10.2.0", Ok(()), || {
                let before = checks.get();
                checks.set(before + 1);
                if before == 0 {
                    Ok(())
                } else {
                    assert!(path.join("installed.json").exists());
                    assert_eq!(fs::read(root.join("current.json")).unwrap(), old_pointer);
                    Err(PreparationError::Canceled)
                }
            })
            .unwrap();
        assert_eq!(result, None);
        assert_eq!(checks.get(), 2);
        assert!(!path.exists());
        assert_eq!(fs::read_dir(&root).unwrap().count(), baseline_count);
        assert_eq!(current(&root, "rocm", "10.2.0").unwrap(), Some(old.clone()));
        assert_eq!(fs::read(root.join("current.json")).unwrap(), old_pointer);

        let (cancel, receiver) = tokio::sync::watch::channel(false);
        let calls = std::cell::Cell::new(0);
        let committed = Stage::new(&root)
            .unwrap()
            .finish(&root, "rocm", "10.2.0", Ok(()), || {
                let decision = super::super::install_lifecycle::check_install_request(&receiver);
                calls.set(calls.get() + 1);
                if calls.get() == 2 {
                    // A request after the final admission decision must not
                    // relabel the generation that this attempt commits.
                    cancel.send(true).unwrap();
                }
                decision
            })
            .unwrap()
            .unwrap();
        assert_eq!(calls.get(), 2);
        assert_ne!(old, committed);
        assert_eq!(current(&root, "rocm", "10.2.0").unwrap(), Some(committed));
    }

    #[test]
    fn uncertain_stage_cleanup_is_not_reported_as_canceled() {
        let tmp = tempfile::tempdir().unwrap();
        let root = directory(tmp.path(), "rocm", "10.2.0", true)
            .unwrap()
            .unwrap();
        let _lease = lease(&root, true).unwrap();
        let staged = Stage::new(&root).unwrap();
        let path = staged.dir.path().to_owned();
        fs::rename(&path, root.join("retained-fixture")).unwrap();
        fs::write(&path, b"unexpected file at former stage").unwrap();
        let error = staged
            .finish(
                &root,
                "rocm",
                "10.2.0",
                Err(PreparationError::Canceled),
                || panic!("failed stage cannot reach publication"),
            )
            .unwrap_err();
        assert!(error.contains("Cancellation cleanup could not be confirmed"));
        assert!(error.contains("Could not remove temporary installation files"));
        assert!(!root.join("current.json").exists());
        assert_eq!(fs::read(path).unwrap(), b"unexpected file at former stage");
    }

    #[test]
    fn discovery_never_creates_and_failure_never_displaces_a_generation() {
        let root = tempfile::tempdir().unwrap();
        assert!(directory(root.path(), "rocm", "10.2.0", false)
            .unwrap()
            .is_none());
        let dir = directory(root.path(), "rocm", "10.2.0", true)
            .unwrap()
            .unwrap();
        let a = Stage::new(&dir).unwrap();
        let expected = a.payload.clone();
        a.publish(&dir, "rocm", "10.2.0").unwrap();
        let failed = Stage::new(&dir).unwrap();
        let failed_path = failed.dir.path().to_owned();
        drop(failed);
        assert!(!failed_path.exists());
        assert_eq!(
            current(&dir, "rocm", "10.2.0").unwrap(),
            Some(expected.clone())
        );
        let b = Stage::new(&dir).unwrap();
        let new = b.publish(&dir, "rocm", "10.2.0").unwrap();
        assert_ne!(expected, new);
        assert!(expected.is_dir());
        assert_eq!(current(&dir, "rocm", "10.2.0").unwrap(), Some(new));
        fs::write(
            dir.join("current.json"),
            br#"{"schema":1,"id":"rocm","version":"10.2.0","generation":"../user"}"#,
        )
        .unwrap();
        assert!(current(&dir, "rocm", "10.2.0").is_err());
    }
}
