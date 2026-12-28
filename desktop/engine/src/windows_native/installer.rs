use super::{
    archive,
    install_lifecycle::{check_install_request, run_blocking, run_download, PreparationError},
    os, store, ComponentOutcome, ComponentRecipe, Context, Discovery, InstallAvailability,
    InstallProgress, Observer, Operation, Outcome, Status,
};
use crate::windows_python;
use std::{
    ffi::OsString,
    fs,
    io::Write,
    os::windows::{ffi::OsStrExt, process::CommandExt},
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
};
use tokio::{process::Command, sync::watch};

pub(super) const ROCM_URL: &str =
    "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-multiarch-10.2.0.tar.gz";
const ROCM_SHA: &str = "cac6dc4b98cd22308b3a98fb2a19015e895693b90f7a7c51cf943a228130518a";
pub(super) const HIP_RUNTIME_SHA: &str =
    "5d88a505027b6a5b1c1ea4d4a76b7a9fa4c866a238679d20bee923f78ed38232";
pub(super) const HIP_KPACK_SHA: &str =
    "453b5d4344996b3629eb431d7f89276344dd34a5b94224de61be60d256227e9a";
const ROCM_EXPANDED: u64 = 16_333_916_110;
const ROCM_COUNT: usize = 17_177;
const LAUNCHER_UNAVAILABLE: &str = "Launcher 0.3.5.129 is no longer offered in the pinned publisher release. Rusty Stack does not install an unreviewed replacement.";
const LAUNCHER_SHA: &str = "0819e172e0de0b7f6e90a19f00388cb7cb7efc16c57db4c6b6b62e2494710ccd";
const LAUNCHER_NAME: &str = "AMDNR-Launcher-0.3.5.129.exe";
const CRITICAL: &[(&str, &str)] = &[
    (
        ".info/version",
        "8b5969cf20acfa2ba9f3ebf72ec0f6bc2478cd3b08d7bee4ee37259c83479107",
    ),
    (
        "bin/hipInfo.exe",
        "3e65d379e0a4f8e61feb4bf33a06c42be5f679640c962315cfda819a94503ccd",
    ),
    ("bin/amdhip64_7.dll", HIP_RUNTIME_SHA),
    ("bin/rocm_kpack.dll", HIP_KPACK_SHA),
];
const BASE: &[ComponentRecipe] = &[
    ComponentRecipe {
        image_kinds: None,
        credits: None,
        id: "rocm",
        name: "AMD ROCm SDK",
        version: "10.2.0",
        category: "Foundation",
        summary: "AMD’s native Windows x64 multi-architecture SDK for HIP development and inference. Does not install drivers.",
        source: "https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html",
        download_bytes: 5_617_984_006,
        install_label: "Install ROCm SDK",
        install_availability: InstallAvailability::Available,
        verification: "Checks the pinned Windows runtime, release file and HIP diagnostic. Device verification is separate and requires an AMD driver and GPU.",
        scope: "Downloads approximately 5.62 GB; unpacked SDK 16.33 GB. Installs under your user’s Local AppData. Shell activation is optional and temporary. No machine PATH, security settings, existing SDK or driver is changed.",
    },
    ComponentRecipe {
        image_kinds: None,
        credits: None,
        id: "amd-nr-launcher",
        name: "AMD NR Launcher",
        version: "0.3.5.129",
        category: "Gaming",
        summary: "The standalone 3zwr1 Windows launcher, separate from the neural runtime and the Rusty Stack graphics port.",
        source: "https://github.com/3zwr1/AMD-NR---OptiScaler/releases/tag/Alpha0.3.5.8.30",
        download_bytes: 78_790_064,
        install_label: "",
        install_availability: InstallAvailability::Unavailable { reason: LAUNCHER_UNAVAILABLE },
        verification: "Checks the installed executable against its published release SHA-256 without launching it or connecting to a game.",
        scope: "Per-user standalone launcher only. No game scan, changes to a game, model download, automatic launch or security-policy change.",
    },
];
pub(super) fn recipes() -> impl Iterator<Item = &'static ComponentRecipe> {
    BASE.iter()
        .chain(windows_python::recipes())
        .chain(super::graphics::recipe())
}

pub(super) fn discover() -> Result<Discovery, String> {
    let local = os::local_app_data()?;
    Ok(Discovery {
        components: recipes()
            .map(|r| {
                let result =
                    store::directory(&local, r.id, r.version, false).and_then(|d| match d {
                        Some(d) => store::inventory(&d, r.id, r.version),
                        None => Ok(store::Inventory::Missing),
                    });
                match result {
                    Ok(store::Inventory::Selected(gen, path, revision)) => Status {
                        id: r.id,
                        status: "present",
                        detail:
                            "Managed files are registered. Use Verify to check their current state."
                                .into(),
                        location: Some(display(&path)),
                        managed_generation: Some(gen),
                        recovery_generation: None,
                        selection_revision: Some(revision),
                    },
                    Ok(store::Inventory::Interrupted(found)) => {
                        let (status, detail) = if found.revision.is_some() {
                            ("recoveryNeeded", "The previous selection is inactive, but its managed files are still in their original location. Review selection recovery before installing again.")
                        } else {
                            ("recoveryUnbound", "An older removal receipt has no attempt identity. Its files remain in the original location shown. Rusty Stack will not restore them or install over them.")
                        };
                        Status {
                            id: r.id,
                            status,
                            detail: detail.into(),
                            location: Some(display(&found.payload)),
                            managed_generation: None,
                            recovery_generation: Some(found.generation),
                            selection_revision: found.revision,
                        }
                    },
                    Ok(store::Inventory::RetainedReceipt(found)) => Status {
                        id: r.id,
                        status: "recoveryReceiptPending",
                        detail: "The installation was already deactivated and its files are retained. Review its unfinished removal receipt before installing again.".into(),
                        location: found.payload.parent().map(display),
                        managed_generation: None,
                        recovery_generation: Some(found.generation),
                        selection_revision: found.revision,
                    },
                    Ok(store::Inventory::RecoveryBlocked) => Status {
                        id: r.id,
                        status: "recoveryBlocked",
                        detail: "Rusty Stack could not confirm the local removal history. Check this PC before installing or restoring this component.".into(),
                        location: None,
                        managed_generation: None,
                        recovery_generation: None,
                        selection_revision: None,
                    },
                    Ok(store::Inventory::Missing) => Status {
                        id: r.id,
                        status: "notInstalled",
                        detail: "Not installed by Rusty Stack in this Windows profile.".into(),
                        location: None,
                        managed_generation: None,
                        recovery_generation: None,
                        selection_revision: None,
                    },
                    Err(e) => Status {
                        id: r.id,
                        status: "incomplete",
                        detail: e,
                        location: None,
                        managed_generation: None,
                        recovery_generation: None,
                        selection_revision: None,
                    },
                }
            })
            .collect(),
    })
}
fn display(path: &Path) -> String {
    path.display().to_string()
}
pub(super) fn canceled(rx: &watch::Receiver<bool>) -> Result<(), String> {
    if *rx.borrow() {
        Err("Canceled. The previously selected component was not changed.".into())
    } else if rx.has_changed().is_err() {
        Err("The Windows component request closed before completion.".into())
    } else {
        Ok(())
    }
}
fn pulse(
    stage: &'static str,
    done: u64,
    total: Option<u64>,
    observer: &(dyn Fn(InstallProgress) + Send + Sync),
) {
    observer(InstallProgress { stage, done, total })
}

pub(crate) fn hash_file(
    path: &Path,
    expected: &str,
    cancel: &watch::Receiver<bool>,
) -> Result<(), String> {
    archive::hash_file(path, expected, || canceled(cancel))
}

// Use Microsoft's shipped Schannel-enabled curl, never PATH or an executable
// selected by JavaScript. No .curlrc, credentials, arbitrary headers, insecure
// protocols, shell, auto-execution, or global environment changes.
pub(crate) async fn download(
    url: &str,
    bytes: u64,
    sha256: &str,
    dest: &Path,
    cancel: &watch::Receiver<bool>,
    observer: &(dyn Fn(InstallProgress) + Send + Sync),
) -> Result<(), PreparationError> {
    check_install_request(cancel)?;
    let allowed = [
        "https://stable.repo.amd.com/rocm/",
        "https://files.pythonhosted.org/packages/",
    ];
    if bytes == 0
        || sha256.len() != 64
        || !sha256.bytes().all(|c| c.is_ascii_hexdigit())
        || !allowed.iter().any(|prefix| url.starts_with(prefix))
        || url
            .bytes()
            .any(|c| !(0x21..0x7f).contains(&c) || matches!(c, b'\\' | b'#'))
    {
        return Err("This component does not have a valid reviewed download.".into());
    }
    let system = os::system_directory()?;
    let mut cmd = std::process::Command::new(system.join("curl.exe"));
    cmd.creation_flags(0x08000000).current_dir(&system).args([
        "--disable",
        "--globoff",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--location",
        "--max-redirs",
        "5",
        "--fail",
        "--silent",
        "--show-error",
        "--connect-timeout",
        "20",
        "--speed-time",
        "60",
        "--speed-limit",
        "1",
        "--url",
        url,
    ]);
    // Complete all fallible staging setup before creating an owned process.
    let output = tokio::fs::File::create_new(dest)
        .await
        .map_err(|e| format!("Could not create the temporary download file: {e}"))?;
    check_install_request(cancel)?;
    let child = Command::from(cmd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("The native Windows HTTPS downloader could not start: {e}"))?;
    run_download(child, output, bytes, sha256, cancel, observer).await
}
fn free_space(path: &Path, minimum: u64) -> Result<(), String> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let raw: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut available = 0;
    // SAFETY: a terminated directory string and valid output address remain live.
    if unsafe {
        GetDiskFreeSpaceExW(
            raw.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(format!(
            "Could not determine free space in Local AppData: {}",
            std::io::Error::last_os_error()
        ));
    }
    if available < minimum {
        return Err(format!("This install needs at least {minimum} free bytes while staging. {available} are available. No existing component was modified."));
    }
    Ok(())
}
fn mark_code(path: &Path) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|x| x.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !matches!(
        ext.as_str(),
        "exe"
            | "dll"
            | "com"
            | "bat"
            | "cmd"
            | "ps1"
            | "psm1"
            | "pyd"
            | "msi"
            | "sys"
            | "vbs"
            | "js"
    ) {
        return Ok(());
    }
    // Preserve Internet origin even when the native tar API does not propagate
    // NTFS attachment streams to decompressed executable content.
    let mut name = OsString::from(path);
    name.push(":Zone.Identifier");
    let mut stream = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(PathBuf::from(name))
        .map_err(|e| {
            format!("Could not retain Windows internet-origin marking on an extracted file: {e}")
        })?;
    write!(
        stream,
        "[ZoneTransfer]\r\nZoneId=3\r\nHostUrl={ROCM_URL}\r\n"
    )
    .map_err(|e| e.to_string())
}
fn activation(payload: &Path) -> Result<(), String> {
    let ps = r#"# Dot-source this in your chosen PowerShell window. Closing it restores the previous environment.
$env:HIP_PATH = $PSScriptRoot
$env:ROCM_PATH = $PSScriptRoot
$env:Path = (Join-Path $PSScriptRoot 'bin') + ';' + (Join-Path $PSScriptRoot 'lib\llvm\bin') + ';' + $env:Path
"#;
    let cmd="@rem Run with CALL in your chosen Command Prompt; only this terminal session changes.\r\n@set \"HIP_PATH=%~dp0.\"\r\n@set \"ROCM_PATH=%~dp0.\"\r\n@set \"PATH=%~dp0bin;%~dp0lib\\llvm\\bin;%PATH%\"\r\n";
    for (name, data) in [("Activate-RustyRocm.ps1", ps), ("activate.cmd", cmd)] {
        fs::File::create_new(payload.join(name))
            .and_then(|mut f| f.write_all(data.as_bytes()))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}
fn validate_key_files(
    r: &ComponentRecipe,
    p: &Path,
    cancel: &watch::Receiver<bool>,
) -> Result<(), String> {
    match r.id {
        "amd-nr-launcher" => hash_file(&p.join(LAUNCHER_NAME), LAUNCHER_SHA, cancel),
        "rocm" => archive::validate_files(p, CRITICAL, || canceled(cancel)),
        _ => Err("Unknown native package verification.".into()),
    }
}
fn canceled_before_publication(detail: &'static str) -> Outcome {
    Outcome {
        ok: false,
        summary: "Native operation canceled.".into(),
        detail: detail.into(),
        location: None,
        cancelled: Some(true),
        managed_generation: None,
    }
}

pub(super) async fn apply(
    id: &str,
    op: Operation,
    generation: Option<&str>,
    backend: Option<&str>,
    selection_revision: Option<&str>,
    cancel: watch::Receiver<bool>,
    observer: Arc<Observer>,
) -> Result<ComponentOutcome, String> {
    let r = recipes()
        .find(|c| c.id == id)
        .ok_or("This is not a supported native Windows component.")?;
    if backend.is_some() && (id != super::AMD_NR_STAGE_ID || !matches!(op, Operation::Verify)) {
        return Err("A graphics backend is not part of this operation.".into());
    }
    r.install_availability.admit(op)?;
    if matches!(op, Operation::Install) && generation.is_some() {
        return Err("A new installation cannot target an arbitrary generation.".into());
    }
    let expected = if matches!(
        op,
        Operation::Verify
            | Operation::Remove
            | Operation::RestoreSelection
            | Operation::FinishRemoval
            | Operation::FinalizeRemovalReceipt
    ) {
        Some(generation.ok_or("Check this PC and review the exact managed generation first.")?)
    } else {
        None
    };
    let reviewed_revision = super::reviewed_revision(id, op, selection_revision)?;
    let managed_verify_generation = match (op, expected) {
        (Operation::Verify, Some(generation)) if id != super::AMD_NR_STAGE_ID => {
            if !store::generation(generation) {
                return Err(
                    "The reviewed component identity is invalid. Check this PC again.".into(),
                );
            }
            Some(generation)
        }
        _ => None,
    };
    if *cancel.borrow() {
        return Ok(canceled_before_publication(
            "The operation stopped before changing an active installation.",
        )
        .into());
    }
    if matches!(op, Operation::Install | Operation::Verify) {
        os::require_native_x64()?;
    }
    let base = os::local_app_data()?;
    let Some(root) = store::directory(&base, r.id, r.version, matches!(op, Operation::Install))?
    else {
        return match managed_verify_generation {
            Some(generation) => Ok(ComponentOutcome::stale_managed_selection(generation)),
            None => Err("No registered installation exists for this native component.".into()),
        };
    };
    let lease = store::lease(&root, matches!(op, Operation::Install))?;
    if *cancel.borrow() {
        return Ok(canceled_before_publication(
            "The operation stopped before changing an active installation.",
        )
        .into());
    }
    if matches!(op, Operation::RestoreSelection) {
        let expected = expected.ok_or("Missing reviewed generation.")?.to_owned();
        let revision = reviewed_revision
            .ok_or("Missing reviewed removal attempt.")?
            .to_owned();
        let restored = run_blocking(move || {
            let _lease = lease;
            let (generation, payload) = store::restore_selection(
                &root,
                r.id,
                r.version,
                &expected,
                &revision,
                |from, to| {
                    check_install_request(&cancel)?;
                    os::restore_selection_pointer(from, to).map_err(Into::into)
                },
            )?;
            Ok::<_, PreparationError>((generation, payload, revision))
        })
        .await;
        let (generation, payload, revision) = match restored {
            Ok(restored) => restored,
            Err(PreparationError::Canceled) => {
                return Ok(canceled_before_publication(
                    "The operation stopped before restoring any selection.",
                )
                .into())
            }
            Err(PreparationError::Failed(error)) => return Err(error),
        };
        return Ok(ComponentOutcome {
            selection_revision: Some(revision),
            invalidated_selection_revision: None,
            invalidated_managed_generation: None,
            result: Outcome {
                ok: true,
                summary: format!("{} selected again.", r.name),
                detail: "Only Rusty Stack’s selection receipt was restored. Files were not moved, downloaded, or verified. Choose Verify to check this generation.".into(),
                location: Some(display(&payload)),
                cancelled: None,
                managed_generation: Some(generation),
            },
        });
    }
    if matches!(
        op,
        Operation::FinishRemoval | Operation::FinalizeRemovalReceipt
    ) {
        let receipt_only = matches!(op, Operation::FinalizeRemovalReceipt);
        let expected = expected.ok_or("Missing reviewed generation.")?.to_owned();
        let revision = reviewed_revision
            .ok_or("Missing reviewed removal attempt.")?
            .to_owned();
        let finished = run_blocking(move || {
            let _lease = lease;
            let check = || check_install_request(&cancel);
            let outcome = if receipt_only {
                store::finalize_removal_receipt(
                    &root, r.id, r.version, &expected, &revision, check,
                )?
            } else {
                store::finish_removal(&root, r.id, r.version, &expected, &revision, check)?
            };
            Ok::<_, PreparationError>((outcome, expected, revision))
        })
        .await;
        let (outcome, generation, revision) = match finished {
            Ok(finished) => finished,
            Err(PreparationError::Canceled) => {
                let detail = if receipt_only {
                    "The removal receipt and the retained installation files were not changed."
                } else {
                    "The previous selection remains inactive. This attempt did not move any installation files."
                };
                return Ok(canceled_before_publication(detail).into());
            }
            Err(PreparationError::Failed(error)) => return Err(error),
        };
        return Ok(ComponentOutcome::finished_removal(
            r.name, outcome, generation, revision,
        ));
    }
    if matches!(op, Operation::Remove) {
        let expected = expected.ok_or("Missing reviewed generation.")?.to_owned();
        let revision = reviewed_revision
            .ok_or("Missing reviewed selection.")?
            .to_owned();
        let kept = run_blocking(move || -> Result<_, PreparationError> {
            let _lease = lease;
            check_install_request(&cancel)?;
            store::remove(&root, r.id, r.version, &expected, &revision).map_err(Into::into)
        })
        .await;
        let kept = match kept {
            Ok(kept) => kept,
            Err(PreparationError::Canceled) => {
                return Ok(canceled_before_publication(
                    "The operation stopped before deactivating any selection.",
                )
                .into());
            }
            Err(PreparationError::Failed(error)) => return Err(error),
        };
        return Ok(Outcome {
            ok: true,
            summary: format!("{} removed from Rusty Stack.", r.name),
            detail: concat!("Only the reviewed generation was deactivated and moved. ",
                "Its files, including personal additions, remain at the displayed recovery location; ",
                "this has not freed disk space. Other installations, games, system settings and PATH were not changed."
            ).into(),
            location: Some(display(&kept)),
            cancelled: None,
            managed_generation: None,
        }
        .into());
    }
    if matches!(op, Operation::Verify) {
        let expected = expected.ok_or("Missing reviewed generation.")?;
        let (payload, detail, selection_revision) = if id == super::AMD_NR_STAGE_ID {
            let revision = reviewed_revision.ok_or("Missing reviewed graphics selection.")?;
            let Some(payload) =
                store::selected_exact_occurrence(&root, r.id, r.version, expected, revision)?
            else {
                return Ok(ComponentOutcome::stale_graphics_selection(
                    expected, revision,
                ));
            };
            let backend = match backend {
                None | Some("warp") => super::graphics::ImageBackend::Warp,
                Some("hardware") => super::graphics::ImageBackend::Hardware,
                _ => return Err("Unknown graphics verification target.".into()),
            };
            pulse("Verifying installed files", 0, None, &*observer);
            let detail =
                super::graphics::verify_backend(&payload, revision, backend, cancel).await?;
            (payload, detail, Some(revision.to_owned()))
        } else {
            let Some(payload) =
                store::selected_generation_for_verification(&root, r.id, r.version, expected)?
            else {
                return Ok(ComponentOutcome::stale_managed_selection(expected));
            };
            pulse("Verifying installed files", 0, None, &*observer);
            let detail = if windows_python::handles(id) {
                windows_python::verify(id, &payload, cancel.clone()).await?
            } else {
                let p = payload.clone();
                let c = cancel.clone();
                run_blocking(move || validate_key_files(r, &p, &c)).await?;
                match id {
                    "rocm" => super::hip::verify_device(&payload, cancel).await?,
                    _ => "Exact publisher launcher SHA-256 verified. No launcher or game was started and no neural runtime was tested.".into()
                }
            };
            (payload, detail, None)
        };
        // Keep the occurrence pinned through worker verification and receipt creation.
        let _lease = lease;
        return Ok(ComponentOutcome {
            selection_revision,
            invalidated_selection_revision: None,
            invalidated_managed_generation: None,
            result: Outcome {
                ok: true,
                summary: "Native verification complete.".into(),
                detail,
                location: Some(display(&payload)),
                cancelled: None,
                managed_generation: Some(expected.to_owned()),
            },
        });
    }
    let (root, lease, selected) = run_blocking(move || -> Result<_, String> {
        let selected = store::selection_for_install(&root, r.id, r.version)?;
        Ok((root, lease, selected))
    })
    .await?;
    if let Some((existing, payload)) = selected {
        return Ok(Outcome {
            ok: true,
            summary: format!("{} is already registered.", r.name),
            detail: concat!("No download or duplicate installation was started. Use Verify to inspect this generation; ",
                "to replace it, review its removal first. Its files remain recoverable.").into(),
            location: Some(display(&payload)),
            cancelled: None,
            managed_generation: Some(existing),
        }
        .into());
    }
    // Own the lease through staging/settlement even if the command waiter
    // goes away. The watch then closes; that is not a user cancellation.
    tokio::spawn(install_stage(r, root, lease, cancel, observer))
        .await
        .map_err(|_| "The native install worker stopped unexpectedly.")?
        .map(Into::into)
}

async fn prepare_rocm(
    r: &'static ComponentRecipe,
    stage: &store::Stage,
    cancel: &watch::Receiver<bool>,
    observer: &Arc<Observer>,
) -> Result<(), PreparationError> {
    let temp = stage.work.join("sdk.tar.gz");
    download(
        ROCM_URL,
        r.download_bytes,
        ROCM_SHA,
        &temp,
        cancel,
        observer.as_ref(),
    )
    .await?;
    check_install_request(cancel)?;
    let payload = stage.payload.clone();
    let c = cancel.clone();
    let prog = Arc::clone(observer);
    pulse(
        "Checking Windows attachment policy",
        0,
        None,
        observer.as_ref(),
    );
    run_blocking(move || -> Result<(), PreparationError> {
        check_install_request(&c)?;
        os::check_attachment(&temp, ROCM_URL)?;
        let source = archive::lease_tar(&temp, r.download_bytes)?;
        archive::prepare_reviewed_tar(
            source,
            &payload,
            archive::ReviewedArchive {
                sha256: ROCM_SHA,
                expanded_bytes: ROCM_EXPANDED,
                members: ROCM_COUNT,
                critical_files: CRITICAL,
            },
            &c,
            prog.as_ref(),
            mark_code,
        )?;
        check_install_request(&c)?;
        activation(&payload)?;
        Ok(())
    })
    .await
}

async fn prepare_install(
    r: &'static ComponentRecipe,
    stage: &store::Stage,
    cancel: &watch::Receiver<bool>,
    observer: &Arc<Observer>,
) -> Result<(), PreparationError> {
    check_install_request(cancel)?;
    let required = if r.id == "rocm" {
        r.download_bytes + ROCM_EXPANDED
    } else {
        r.download_bytes
    };
    free_space(&stage.work, required)?;
    let ctx = Context {
        work: &stage.work,
        payload: &stage.payload,
        cancel: cancel.clone(),
        progress: observer.as_ref(),
    };
    match r.id {
        "amd-nr-stage" => super::graphics::install(&ctx).await.map_err(Into::into),
        "rocm" => prepare_rocm(r, stage, cancel, observer).await,
        id if windows_python::handles(id) => windows_python::install(id, &ctx).await,
        _ => Err("This native Windows recipe does not have an installer.".into()),
    }
}

async fn install_stage(
    r: &'static ComponentRecipe,
    root: PathBuf,
    lease: fs::File,
    cancel: watch::Receiver<bool>,
    observer: Arc<Observer>,
) -> Result<Outcome, String> {
    let stage = store::Stage::new(&root)?;
    let prepared = prepare_install(r, &stage, &cancel, &observer).await;
    let phase = if prepared.is_ok() {
        "Finishing the per-user installation"
    } else {
        "Cleaning temporary installation files"
    };
    pulse(phase, 0, None, &*observer);
    let publish = run_blocking(move || {
        let _lease = lease;
        stage.finish(&root, r.id, r.version, prepared, || {
            check_install_request(&cancel)
        })
    })
    .await?;
    let Some(payload) = publish else {
        return Ok(canceled_before_publication(
            "The temporary installation files were removed. This attempt did not change an active installation.",
        ));
    };
    let detail=match r.id{
        "amd-nr-stage"=>"The independent local AMD NR graphics-stage port is installed with source and license notices. Verify it before processing your own images. It includes no neural model or game runtime.",
        "rocm"=>"The native AMD 10.2.0 SDK is installed. To configure an existing Command Prompt, CALL activate.cmd in the displayed folder; in PowerShell, dot-source Activate-RustyRocm.ps1 when your existing policy permits it. Only that shell changes. Use Verify to check your device; no driver, machine PATH or security settings were changed.",
        _=>"Installed into a private component environment in the displayed folder. Existing Python environments and system settings were not changed.",
    };
    Ok(Outcome {
        ok: true,
        summary: format!("{} installed for this Windows user.", r.name),
        detail: detail.into(),
        location: Some(display(&payload)),
        cancelled: None,
        managed_generation: payload
            .parent()
            .and_then(Path::file_name)
            .and_then(|s| s.to_str())
            .map(str::to_owned),
    })
}

#[cfg(test)]
mod offer_tests {
    use super::*;

    #[tokio::test]
    async fn rejects_stale_launcher_before_install_dispatch_but_keeps_maintenance() {
        let recipe = recipes()
            .find(|recipe| recipe.id == "amd-nr-launcher")
            .unwrap();
        assert_eq!(recipe.version, "0.3.5.129");
        let offer = serde_json::to_value(recipe).unwrap();
        assert_eq!(
            offer["installAvailability"],
            serde_json::json!({
                "state": "unavailable", "reason": LAUNCHER_UNAVAILABLE,
            })
        );

        let (_lease, cancel) = watch::channel(false);
        let progress = Arc::new(|_| panic!("No progress or side effects are expected"));
        let error = apply(
            "amd-nr-launcher",
            Operation::Install,
            None,
            None,
            None,
            cancel.clone(),
            progress.clone(),
        )
        .await
        .unwrap_err();
        assert_eq!(error, LAUNCHER_UNAVAILABLE);

        for action in [Operation::Verify, Operation::Remove] {
            let error = apply(
                "amd-nr-launcher",
                action,
                None,
                None,
                None,
                cancel.clone(),
                progress.clone(),
            )
            .await
            .unwrap_err();
            assert_eq!(
                error,
                "Check this PC and review the exact managed generation first."
            );
        }

        // This normal install still reaches its existing install-specific
        // validation. Invalid generation lets the test stop before disk/HTTPS.
        let published = recipes().find(|recipe| recipe.id == "rocm").unwrap();
        assert!(serde_json::to_value(published)
            .unwrap()
            .get("installAvailability")
            .is_none());
        let error = apply(
            "rocm",
            Operation::Install,
            Some("unreviewed"),
            None,
            None,
            cancel,
            progress,
        )
        .await
        .unwrap_err();
        assert_eq!(
            error,
            "A new installation cannot target an arbitrary generation."
        );
    }
}
