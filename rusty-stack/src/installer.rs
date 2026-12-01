use crate::benchmark_logs::{
    benchmark_log_directories, extract_benchmark_json_value, find_latest_log_in_dirs,
};
use crate::component_status::{
    component_verification_commands, is_component_installed_by_id, modules_available,
    python_search_paths, verification_commands, VerificationCommand,
};
use crate::config::InstallerConfig;
use crate::state::{Category, Component};
use anyhow::{bail, Context, Result};
use chrono::Local;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::Receiver,
    mpsc::Sender,
    Arc, Mutex,
};
use std::time::Duration;
use std::{fs, thread};

#[derive(Debug, Clone)]
pub enum InstallerEvent {
    Log(String, bool),
    Progress {
        component_id: String,
        progress: f32,
        message: String,
    },
    ComponentStart {
        component_id: String,
        name: String,
    },
    ComponentComplete {
        component_id: String,
        success: bool,
        message: String,
    },
    VerificationReport {
        component_id: String,
        lines: Vec<String>,
    },
    Finished {
        success: bool,
    },
}

pub fn run_installation(
    components: Vec<Component>,
    config: InstallerConfig,
    sudo_password: Option<String>,
    sender: Sender<InstallerEvent>,
    input_rx: Receiver<String>,
) {
    run_installation_with_version(components, config, sudo_password, sender, input_rx, None);
}

/// Run installation with an optional planner-selected target version.
///
/// Normal installs keep the historical API and let each installer choose its
/// bundled compatible default. Update applies can pass the exact manifest
/// target through this path without changing component selection or package
/// source logic.
pub fn run_installation_with_version(
    components: Vec<Component>,
    config: InstallerConfig,
    sudo_password: Option<String>,
    sender: Sender<InstallerEvent>,
    input_rx: Receiver<String>,
    target_version: Option<String>,
) {
    if let Err(error) = crate::platform::environment::ensure_current_user_managed_install() {
        let _ = sender.send(InstallerEvent::Log(error.to_string(), true));
        let _ = sender.send(InstallerEvent::Finished { success: false });
        return;
    }

    let scripts_dir = &config.scripts_dir;
    let batch_mode = config.batch_mode;
    let install_method = config.install_method.clone();
    let mut index = 0usize;
    let user_home = resolve_mlstack_user_home();
    let input_rx = Arc::new(Mutex::new(input_rx));

    // A selected environment is an explicit installation boundary. Reject it
    // before env-file refreshes, pip/native commands, or receipt writes rather
    // than allowing a malformed/missing selector to fall back to ambient Python.
    let named_python = if let Ok(name) = std::env::var("MLSTACK_ENV_NAME") {
        let valid = crate::platform::environment::validated_named_env_name(&name)
            .and_then(crate::platform::environment::managed_named_env_python);
        if valid.is_none() {
            let _ = sender.send(InstallerEvent::Log(
                "Invalid or untrusted MLSTACK_ENV_NAME; refusing installation outside the selected managed environment".into(),
                true,
            ));
            let _ = sender.send(InstallerEvent::Finished { success: false });
            return;
        }
        valid.map(|(_, python)| python.to_string_lossy().into_owned())
    } else {
        None
    };

    let mut components = components;
    if named_python.is_some() {
        components.retain(|component| {
            if !is_shared_environment_action(&component.id) {
                return true;
            }
            let _ = sender.send(InstallerEvent::Log(
                format!("Skipping {}: it updates shared shell configuration and does not apply to a named environment.", component.name),
                false,
            ));
            false
        });
    }
    let total = components.len() as f32;

    // An explicit, concrete update target (from a confirmed update apply) is
    // the consent to override sealed components: the plan showed the version
    // jump and the user selected it. registry_gate reuses a sealed install
    // unless force+unseal are set, which would silently skip the very
    // component the update advertised — and the post-install version check
    // would then fail and re-offer the same update on every scan.
    // Scoped: the previous values are restored on exit (including early
    // returns) so a later installation in the same process — e.g. the next
    // component in a sequential apply, whose target may be opaque — cannot
    // inherit this invocation's consent.
    let _unseal_scope = if is_explicit_update_target(target_version.as_deref()) {
        Some(ScopedEnvOverride::setting(&[
            ("MLSTACK_FORCE_REINSTALL", "1"),
            ("MLSTACK_UNSEAL_CORE", "1"),
        ]))
    } else {
        None
    };

    // Install and post-install verification must target the same isolated
    // managed venv. An inherited UV_PYTHON or stale env file cannot authorize
    // pip modifications to the operating system or another user's Python.
    let explicit_python = ["MLSTACK_PYTHON_BIN", "UV_PYTHON"].iter().find_map(|key| {
        std::env::var(key).ok().map(|value| value.trim().to_string()).filter(|value| !value.is_empty())
    });
    let is_global_install = named_python.is_none() && explicit_python.is_none();
    let python_bin = if let Some(python) = named_python {
        python
    } else if let Some(python) = explicit_python {
        let managed_global = Path::new(&user_home).canonicalize().ok().map(|home| home.join(".mlstack/global"));
        if managed_global.is_none() || crate::platform::environment::managed_venv_dir_for_python(Path::new(&python)) != managed_global {
            let _ = sender.send(InstallerEvent::Log(
                "The configured Python is not the verified managed global environment. Use --env NAME to select a named environment; no package or shell state was changed.".into(),
                true,
            ));
            let _ = sender.send(InstallerEvent::Finished { success: false });
            return;
        }
        python
    } else {
        let bootstrap = resolve_python_bin();
        match require_global_python(crate::platform::environment::ensure_global_venv(&bootstrap)) {
            Ok(path) => path,
            Err(err) => {
                let _ = sender.send(InstallerEvent::Log(
                    format!("[native] refusing global install because managed global Python is unavailable: {err:#}"),
                    true,
                ));
                let _ = sender.send(InstallerEvent::Finished { success: false });
                return;
            }
        }
    };
    let python_candidates = vec![python_bin.clone()];
    let _ = sender.send(InstallerEvent::Log(format!("Selected Python interpreter: {python_bin}"), false));


    match ensure_mlstack_env(&user_home, &install_method, false) {
        Ok(EnvUpdate::Created) => {
            let _ = sender.send(InstallerEvent::Log(
                format!("Created .mlstack_env in {}", user_home),
                false,
            ));
        }
        Ok(EnvUpdate::Updated) => {
            let _ = sender.send(InstallerEvent::Log(
                format!("Updated .mlstack_env in {}", user_home),
                false,
            ));
        }
        Ok(EnvUpdate::Unchanged) => {}
        Err(err) => {
            let _ = sender.send(InstallerEvent::Log(
                format!("Failed to ensure .mlstack_env: {}", err),
                false,
            ));
        }
    }

    // Check if any selected component needs sudo
    let any_component_needs_sudo = components.iter().any(|c| c.needs_sudo);

    if needs_sudo() && any_component_needs_sudo {
        if let Some(password) = sudo_password.clone() {
            if let Err(err) = validate_sudo(password) {
                let _ = sender.send(InstallerEvent::Log(
                    format!("Sudo validation failed: {}", err),
                    false,
                ));
                let _ = sender.send(InstallerEvent::Finished { success: false });
                return;
            }
        } else if can_sudo_non_interactive() {
            let _ = sender.send(InstallerEvent::Log(
                "Using cached/passwordless sudo credentials".into(),
                false,
            ));
        } else {
            let _ = sender.send(InstallerEvent::Log(
                "Sudo password missing; cannot continue".into(),
                false,
            ));
            let _ = sender.send(InstallerEvent::Finished { success: false });
            return;
        }
    }

    let mut overall_success = true;
    let env_exports = load_mlstack_env_exports(&user_home);

    // VAL-INSTALL-049: Sort components in dependency order so dependencies
    // are installed before dependents. Only sorts installer components;
    // verification and performance components maintain their original order.
    let components = sort_components_by_dependencies(components);

    let mut rocm_runtime = std::cell::OnceCell::new();
    let mut rocm_changed = false;
    for component in components {
        index += 1;
        let _ = sender.send(InstallerEvent::ComponentStart {
            component_id: component.id.clone(),
            name: component.name.clone(),
        });

        if component.category == Category::Maintenance && component.id.starts_with("verify-") {
            let outcome = run_verification(&component, &python_candidates, &sender, &user_home, &rocm_runtime);
            let _ = sender.send(InstallerEvent::VerificationReport {
                component_id: component.id.clone(),
                lines: outcome.report_lines.clone(),
            });
            if !outcome.success {
                overall_success = false;
            }
            let _ = sender.send(InstallerEvent::ComponentComplete {
                component_id: component.id.clone(),
                success: outcome.success,
                message: if outcome.success {
                    format!("{} verification complete", component.name)
                } else {
                    format!("{} verification completed with issues", component.name)
                },
            });

            let overall_progress = index as f32 / total;
            let _ = sender.send(InstallerEvent::Progress {
                component_id: "__overall__".into(),
                progress: overall_progress,
                message: format!(
                    "Finished {} ({:.0}%)",
                    component.name,
                    overall_progress * 100.0
                ),
            });
            continue;
        }

        // VAL-INSTALL-031: For native Rust installer components, dispatch
        // to the native module instead of spawning a bash subprocess.
        let is_native = crate::installers::components::is_native_component(&component.id);

        let mut install_success = true;
        let mut installed_rocm = false;
        let mut onnx_outcome: Option<OnnxInstallOutcome> = None;
        let mut error_msg = String::new();

        if is_native {
            // VAL-INSTALL-032: Dispatch to correct Rust module per component ID.
            // The native installer constructs commands and executes them directly,
            // preserving sudo behavior, environment variable injection, and
            // InstallerEvent progress reporting.
            let ctx = NativeInstallerContext {
                sudo_password: sudo_password.clone(),
                batch_mode,
                install_method: &install_method,
                sender: &sender,
                user_home: &user_home,
                env_exports: &env_exports,
                vllm_version_lag: config.vllm_version_lag,
                vllm_version_min_age_days: config.vllm_version_min_age_days,
                target_version: target_version.clone(),
                python_bin: &python_bin,
                rocm_runtime: &rocm_runtime,
            };
            // T2: sealed-core no-override gate + registry population.
            match registry_gate(&component, &ctx) {
                Ok(false) => { /* sealed core already installed — reuse, skip reinstall */ }
                Ok(true) => {
                    installed_rocm = component.id == "rocm";
                    match run_native_installer(&component, &ctx) {
                        Ok(outcome) => onnx_outcome = outcome,
                        Err(err) => {
                            install_success = false;
                            let chain = err
                                .chain()
                                .map(|e| e.to_string())
                                .collect::<Vec<_>>()
                                .join(": ");
                            error_msg = format_user_friendly_error(&component.id, &chain);
                            // Log the full error chain for debugging
                            let err_label = if component.category == Category::Performance {
                                "benchmarks"
                            } else {
                                "installation"
                            };
                            let _ = sender.send(InstallerEvent::Log(
                                format!("[ERROR] {} {} failed: {}", component.name, err_label, chain),
                                false,
                            ));
                        }
                    }
                }
                Err(blocked) => {
                    install_success = false;
                    error_msg = format_user_friendly_error(&component.id, &blocked.to_string());
                    let _ = sender.send(InstallerEvent::Log(
                        format!("[ERROR] {} blocked: {}", component.name, blocked),
                        false,
                    ));
                }
            }
        } else {
            // Legacy path: spawn bash subprocess for non-ported components
            // (verification, performance, or any future shell-based components)
            let script_path = format!("{}/{}", scripts_dir, component.script);
            if fs::metadata(&script_path).is_err() {
                overall_success = false;
                let _ = sender.send(InstallerEvent::ComponentComplete {
                    component_id: component.id.clone(),
                    success: false,
                    message: format!("Script not found: {}", script_path),
                });
                continue;
            }

            if let Err(err) = run_script(
                &component,
                &script_path,
                sudo_password.clone(),
                batch_mode,
                &install_method,
                &sender,
                Arc::clone(&input_rx),
            ) {
                install_success = false;
                let chain = err
                    .chain()
                    .map(|e| e.to_string())
                    .collect::<Vec<_>>()
                    .join(": ");
                error_msg = format_user_friendly_error(&component.id, &chain);
                // Log the full error chain for debugging
                let err_label = if component.category == Category::Performance {
                    "benchmarks"
                } else {
                    "installation"
                };
                let _ = sender.send(InstallerEvent::Log(
                    format!("[ERROR] {} {} failed: {}", component.name, err_label, chain),
                    false,
                ));
            }
        }

        // Refresh after any ROCm mutation, even a partial or failed install.
        if matches!(component.id.as_str(), "rocm" | "purge-rocm") {
            rocm_runtime.take();
            rocm_changed = false;
        }
        if installed_rocm && install_success {
            let exact_channel = update_rocm_channel(target_version.as_deref());
            rocm_runtime.get_or_init(|| {
                resolve_active_rocm_runtime_for(&user_home, &env_exports, Some(exact_channel))
            });
            rocm_changed = true;
        }

        let verify_label = if component.category == Category::Performance {
            "Validating"
        } else {
            "Verifying"
        };
        let _ = sender.send(InstallerEvent::Progress {
            component_id: component.id.clone(),
            progress: 0.8,
            message: format!("{} {}", verify_label, component.name),
        });

        // Benchmarks are their own verification — run_native_benchmark already
        // returned a definitive SUCCESS/FAILED. The file-based verification
        // below checks for benchmark log files, which the native benchmark
        // runners do not write, so it would spuriously fail a benchmark that
        // succeeded (e.g. "no benchmark logs found"). Use the benchmark's own
        // result as the verdict for Performance components.
        let verification_outcome = if component.category == Category::Performance {
            VerificationOutcome {
                success: install_success,
                report_lines: vec![format!(
                    "Benchmark {}",
                    if install_success {
                        "completed successfully"
                    } else {
                        "reported failures"
                    }
                )],
            }
        } else if is_native_maintenance_action(&component) {
            native_maintenance_action_outcome(&component, install_success)
        } else if !install_success {
            // Don't execute verification against a half-installed component.
            // Running it anyway produced the 2026-08-26 FastVideo spectacle:
            // install refused on drifted managed pins, then the smoke still
            // launched GPU child processes and crashed with confusing
            // ABI-mismatch tracebacks. The verdict below already encodes the
            // failure (Tenet 5: a failed install is never rescued).
            VerificationOutcome {
                success: false,
                report_lines: vec![format!(
                    "Verification skipped — {} installation step failed",
                    component.name
                )],
            }
        } else if is_native && component.id == "aiter" {
            // The native transaction proved the selected import, HIP backend,
            // and an AMD kernel while ownership-checked rollback was live.
            VerificationOutcome {
                success: true,
                report_lines: vec!["AITER passed selected-environment HIP/Triton RMSNorm verification".into()],
            }
        } else if let Some(onnx) = onnx_outcome.as_ref() {
            // ONNX already ran this exact strict check while rollback was live.
            onnx.verification.clone()
        } else {
            run_component_verification(&component, &python_candidates, &sender, &user_home, &rocm_runtime)
        };
        let _ = sender.send(InstallerEvent::VerificationReport {
            component_id: component.id.clone(),
            lines: verification_outcome.report_lines.clone(),
        });

        if !verification_outcome.success {
            overall_success = false;
        }

        // Verification can only make the verdict STRICTER, never rescue a
        // failed install. A failed install step means the operation did not
        // complete as intended; verification passing on pre-existing artifacts
        // (e.g. a stale `/opt/rocm` left by an incomplete purge) must NOT seal
        // the component as installed — otherwise a broken install is recorded
        // as good (Tenet 5: honest verification). The previous behavior sealed
        // ROCm as installed after a fully-aborted install merely because
        // rocminfo still ran against the surviving `/opt/rocm`.
        let final_success = install_success && verification_outcome.success;
        if !install_success && verification_outcome.success {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[{}] install step failed — NOT marking installed despite passing \
                     verification (verification likely ran against pre-existing/stale artifacts)",
                    component.name
                ),
                true,
            ));
        }
        if !final_success {
            overall_success = false;
        } else {
            // Success is sealed only after both the install step and its final
            // verification pass.
            let runtime = (component.id == "rocm").then(|| {
                let fresh = load_mlstack_env_exports(&user_home);
                rocm_runtime.get_or_init(|| resolve_active_rocm_runtime(&user_home, &fresh))
            });
            registry_record(&component, &user_home, &python_bin, runtime,
                onnx_outcome.as_ref().map(|outcome| &outcome.identity));
            // Self-healing ownership enforcement: sibling components may swap
            // centrally owned packages (vLLM's `setuptools<80`, Triton's bare
            // build-tool upgrades). Reassert the managed pins immediately so
            // every later consumer observes exact-managed state instead of
            // tripping its preflight a week later. Best-effort with loud logs;
            // never flips this component's own verdict.
            if reconciles_managed_python_packages(&component) {
                reconcile_managed_python_packages(&component, &python_bin, &sender);
            }
        }

        // Debug logging for environment components
        if component.id == "permanent-env"
            || component.id == "enhanced-env"
            || component.id == "basic-env"
        {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[DEBUG] Component {}: install_success={}, verification_success={}, final={}",
                    component.id, install_success, verification_outcome.success, final_success
                ),
                false,
            ));
            if !install_success {
                let _ = sender.send(InstallerEvent::Log(
                    format!("[DEBUG] Install error: {}", error_msg),
                    false,
                ));
            }
        }

        let completion_msg = if !install_success {
            error_msg
        } else if component.category == Category::Performance {
            if verification_outcome.success {
                format!("{} benchmarks completed", component.name)
            } else {
                format!("{} benchmarks completed with errors", component.name)
            }
        } else if verification_outcome.success {
            format!("{} completed", component.name)
        } else {
            format!("{} completed with verification errors", component.name)
        };

        let _ = sender.send(InstallerEvent::ComponentComplete {
            component_id: component.id.clone(),
            success: final_success,
            message: completion_msg,
        });

        let overall_progress = index as f32 / total;
        let _ = sender.send(InstallerEvent::Progress {
            component_id: "__overall__".into(),
            progress: overall_progress,
            message: format!(
                "Finished {} ({:.0}%)",
                component.name,
                overall_progress * 100.0
            ),
        });
    }

    // Refresh ~/.mlstack_env from POST-INSTALL state. ensure_mlstack_env ran once
    // at the start of the run, but components install the files it derives values
    // from — e.g. /opt/rocm/.info/version is absent until the ROCm component lands,
    // so a start-of-run capture would freeze ROCM_VERSION at the fallback (7.2.0).
    // Re-running here re-derives ROCM_VERSION / GPU_ARCH / HSA_OVERRIDE /
    // HIP_VISIBLE_DEVICES / MLSTACK_PYTHON_BIN from the now-installed reality.
    // Best-effort: never fail the install over an env refresh.
    match ensure_mlstack_env_using(&user_home, &install_method, false,
        if rocm_changed { rocm_runtime.get() } else { None }) {
        Ok(EnvUpdate::Created) | Ok(EnvUpdate::Updated) => {
            let _ = sender.send(InstallerEvent::Log(
                "[post-install] Refreshed ~/.mlstack_env from installed state \
                 (ROCM_VERSION / GPU_ARCH / etc.)"
                    .into(),
                false,
            ));
        }
        Ok(EnvUpdate::Unchanged) => {}
        Err(e) => {
            let _ = sender.send(InstallerEvent::Log(
                format!("[post-install] Warning: could not refresh ~/.mlstack_env: {e}"),
                false,
            ));
        }
    }

    // Auto-source ~/.mlstack_env into bash/zsh (fish auto-loads the conf.d file
    // written above) on shell launch — but ONLY for a Global install. Named /
    // env-isolated installs must not mutate the global shell; their env is sourced
    // manually. Idempotent + uninstall-safe (see offer_mlstack_env_source).
    if is_global_install {
        if let Err(e) = crate::platform::environment::offer_mlstack_env_source() {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[post-install] Warning: could not auto-source ~/.mlstack_env into shell rc: {e}"
                ),
                false,
            ));
        }
    }

    if overall_success && config.star_repos {
        let _ = star_repo(&config, &sender);
    }

    // Check for reboot-required marker (set by ROCm force-reinstall)
    if std::path::Path::new("/tmp/mlstack-reboot-required").exists() {
        let _ = sender.send(InstallerEvent::Log(
            "⚠ REBOOT REQUIRED: ROCm packages were reinstalled. A reboot is needed for kernel module changes to take effect.".to_string(),
            false,
        ));
        let _ = std::fs::remove_file("/tmp/mlstack-reboot-required");
    }

    // Fix pip cache directory ownership after all installations complete.
    // Some installation steps use sudo, which can create pip cache files
    // owned by root. This prevents the unprivileged user from writing to
    // the cache, causing permission errors on subsequent pip install runs.
    {
        use crate::installers::common::fix_pip_cache_ownership;
        let result = fix_pip_cache_ownership(&user_home);
        match &result {
            crate::installers::common::PipCacheFixResult::Fixed => {
                let _ = sender.send(InstallerEvent::Log(
                    "[post-install] Fixed pip cache directory ownership (~/.cache/pip)".into(),
                    false,
                ));
            }
            crate::installers::common::PipCacheFixResult::FixFailed(err) => {
                let _ = sender.send(InstallerEvent::Log(
                    format!(
                        "[post-install] Warning: could not fix pip cache ownership: {}",
                        err
                    ),
                    false,
                ));
            }
            _ => {
                // NoCacheDir or OwnershipCorrect — nothing to report
            }
        }
    }

    let _ = sender.send(InstallerEvent::Finished {
        success: overall_success,
    });
}

fn validate_sudo(password: String) -> Result<()> {
    let mut child = Command::new("sudo")
        .arg("-S")
        .arg("-v")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn sudo")?;

    let mut stdin = child.stdin.take().context("Failed to open stdin")?;
    stdin.write_all(password.as_bytes())?;
    stdin.write_all(b"\n")?;
    stdin.flush()?;
    drop(stdin);

    let output = child.wait_with_output()?;
    if output.status.success() {
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    let detail = stderr.lines().next().unwrap_or("sudo validation failed");
    anyhow::bail!(detail.to_string())
}

fn can_sudo_non_interactive() -> bool {
    Command::new("sudo")
        .arg("-n")
        .arg("true")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvUpdate {
    Created,
    Updated,
    Unchanged,
}

struct VerificationCheckResult {
    status: VerificationResult,
    output: Vec<String>,
}

#[derive(Debug, Clone)]
struct VerificationOutcome {
    success: bool,
    report_lines: Vec<String>,
}

struct OnnxInstallOutcome {
    identity: crate::installers::components::onnxruntime::OnnxWheelIdentity,
    verification: VerificationOutcome,
}

/// Create a symlink so libdrm can find amdgpu.ids at /opt/amdgpu/share/libdrm/.
///
/// ROCm packages (comgr, etc.) compile libdrm with a custom prefix of /opt/amdgpu,
/// causing libdrm to look for amdgpu.ids at /opt/amdgpu/share/libdrm/amdgpu.ids first.
/// On Arch and most distros the file lives at /usr/share/libdrm/amdgpu.ids.
/// Without the symlink, every libdrm call prints:
///   `/opt/amdgpu/share/libdrm/amdgpu.ids: No such file or directory`
///
/// This function tries direct filesystem creation first, then falls back to sudo.
fn fix_libdrm_amdgpu_ids() {
    let target = Path::new("/usr/share/libdrm/amdgpu.ids");
    let link = Path::new("/opt/amdgpu/share/libdrm/amdgpu.ids");

    if !target.exists() {
        return;
    }
    if link.exists() {
        return; // Already fixed
    }

    // Try direct creation (works if user has write access to /opt)
    if let Some(parent) = link.parent() {
        if fs::create_dir_all(parent).is_ok() {
            #[cfg(unix)]
            {
                let relative = compute_relative_symlink(link, target);
                if std::os::unix::fs::symlink(&relative, link).is_ok() {
                    tracing::info!(
                        "Created libdrm symlink: {} -> {}",
                        link.display(),
                        relative.display()
                    );
                    return;
                }
            }
            #[cfg(not(unix))]
            {
                let _ = (link, target);
            }
        }
    }

    // Fallback: try with sudo. `-n` keeps it strictly non-interactive — fail fast
    // (no tty password prompt) when there are no cached credentials, then fall
    // through to the manual suggestion below. `.output()` already captures
    // stderr so nothing leaks to the terminal; `-n` makes the best-effort intent
    // explicit and guarantees the install never blocks on a password read.
    let result = Command::new("sudo")
        .args(["-n", "mkdir", "-p", "/opt/amdgpu/share/libdrm/"])
        .stdin(std::process::Stdio::null())
        .output();

    if let Ok(out) = result {
        if out.status.success() {
            let result2 = Command::new("sudo")
                .args([
                    "-n",
                    "ln",
                    "-sf",
                    "/usr/share/libdrm/amdgpu.ids",
                    "/opt/amdgpu/share/libdrm/amdgpu.ids",
                ])
                .stdin(std::process::Stdio::null())
                .output();
            if let Ok(out2) = result2 {
                if out2.status.success() {
                    tracing::info!(
                        "Created libdrm symlink via sudo: {} -> {}",
                        link.display(),
                        target.display()
                    );
                    return;
                }
            }
        }
    }

    // Couldn't fix — log a suggestion
    tracing::warn!(
        "Cannot create /opt/amdgpu/share/libdrm/amdgpu.ids symlink (need sudo). \
         Run manually: sudo mkdir -p /opt/amdgpu/share/libdrm && \
         sudo ln -sf /usr/share/libdrm/amdgpu.ids /opt/amdgpu/share/libdrm/amdgpu.ids"
    );
}

/// Compute a relative path from `link` to `target` for symlink creation.
fn compute_relative_symlink(link: &Path, target: &Path) -> PathBuf {
    // Go up from link's parent to /, then down to target
    let mut ups = 0u32;
    for _ in link.parent().unwrap_or(Path::new(".")).ancestors().skip(1) {
        ups += 1;
    }
    let mut result = PathBuf::new();
    for _ in 0..ups.saturating_sub(1) {
        result.push("..");
    }
    result.push(target.strip_prefix("/").unwrap_or(target));
    result
}

/// Re-assert every MANAGED overlay block onto a merged env body.
///
/// The merge path is asymmetric: the fish mirror is REGENERATED on each refresh,
/// so fish always picks up an overlay installed since the last write, while the
/// bash body is only MERGED. `sanitize_mlstack_env` preserves an existing
/// overlay block but never emits one, so an overlay installed *after*
/// `~/.mlstack_env` already existed reached fish and never reached bash. For
/// RCCL that silently downgraded multi-GPU collectives to the stock librccl on
/// bash while fish worked — the bash/fish divergence the mirror block exists to
/// kill, in the opposite direction. For the patched MIGraphX core it left the
/// distro library winning and the compile hang intact.
///
/// Applied AFTER the sanitize pass so nothing downstream can undo it; each merge
/// is idempotent, so a second refresh is byte-identical.
///
/// Split out of `ensure_mlstack_env` so the composition is directly testable —
/// `ensure_mlstack_env` itself fails loud without a discrete GPU and cannot be
/// driven hermetically.
fn reassert_managed_env_overlays(contents: &str, user_home: &str) -> String {
    let out = crate::bootstrap::env_setup::merge_managed_migraphx_overlay(contents, user_home);
    crate::bootstrap::env_setup::merge_managed_rccl_overlay(&out, user_home)
}

fn require_global_python(result: Result<PathBuf>) -> Result<String> {
    result.map(|path| path.to_string_lossy().to_string())
}

fn ensure_mlstack_env(user_home: &str, install_method: &str, force: bool) -> Result<EnvUpdate> {
    ensure_mlstack_env_using(user_home, install_method, force, None)
}

fn ensure_mlstack_env_using(user_home: &str, install_method: &str, force: bool, active: Option<&ActiveRocmRuntime>) -> Result<EnvUpdate> {
    // ~/.mlstack_env and shell startup files are shared user state. A named
    // environment must never rewrite them with its interpreter or settings.
    if std::env::var("MLSTACK_ENV_NAME").map(|n| !n.trim().is_empty()).unwrap_or(false) {
        return Ok(EnvUpdate::Unchanged);
    }
    let env_path = PathBuf::from(user_home).join(".mlstack_env");
    let normalized_install_method = match install_method.trim().to_ascii_lowercase().as_str() {
        "global" => "global",
        "venv" => "venv",
        "auto" => "auto",
        _ => "auto",
    };
    let env_exports = load_mlstack_env_exports(user_home);
    let persistent_python = env_exports
        .get("MLSTACK_PYTHON_BIN")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    // Tenet 1: MLSTACK_ENV_NAME (set by `rusty install --env <name>`) isolates
    // ALL components into ~/.mlstack/envs/<name>/. Falls back to the persisted
    // target, then global managed python, then discovery.
    let python_bin = std::env::var("MLSTACK_ENV_NAME")
        .ok()
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
        .map(|n| {
            crate::platform::environment::mlstack_env_dir(&n)
                .join("bin")
                .join("python")
                .to_string_lossy()
                .to_string()
        })
        .or(persistent_python)
        .unwrap_or_else(|| {
            // Prefer managed global python (~/.mlstack/global/bin/python)
            let global_py = crate::platform::environment::mlstack_global_python();
            if global_py.exists() {
                global_py.to_string_lossy().to_string()
            } else {
                resolve_python_bin()
            }
        });

    // FAIL-LOUD: require discrete AMD GPU via sysfs detector
    let dgpus = crate::gpu::detect_discrete_amd_gpus();
    if dgpus.is_empty() {
        bail!("cannot detect AMD dGPU arch via sysfs — ensure amdgpu driver loaded");
    }
    let primary = &dgpus[0];
    let gpu_arch = primary.gfx_arch.as_ref().ok_or_else(|| {
        anyhow::anyhow!(
            "could not resolve gfx arch for PCI device {} — set GPU_ARCH manually",
            primary.pci_device_id
        )
    })?;
    // Canonical device mask for ROCR/HIP/CUDA_VISIBLE_DEVICES, from ONE
    // builder (crate::gpu::runtime_device_mask): uniform UUID tokens when the
    // stack exposes unique_id (enumeration-immune — iGPU insertion or dGPU
    // vfio-pinning never re-points the mask), else uniform runtime GPU
    // ordinals (compact positions among GPU-type agents, iGPU counted).
    // There is NO compacted 0..n fallback: a card with neither identity fails
    // LOUD here (compacted ordinals resolve to the iGPU's slot — the exact
    // failure this builder exists to prevent). Mixed masks are never emitted:
    // ROCr honors GPU-uuid,ordinal mixes but HIP/torch resolve only the UUID
    // token (layer skew, probed on ROCm 7.2.4).
    let discrete_indices = crate::gpu::runtime_device_mask(&dgpus)?;
    // After filtering, the dGPU is always index 0 of the *visible* (re-numbered)
    // set, regardless of its original ROCr index. PYTORCH_ROCM_DEVICE selects
    // within the post-filter visible set, so it stays "0".
    let primary_gpu = "0";
    // Per-GPU identity emitted to the env so the benchmark renders a real GPU
    // inventory from ONE source (~/.mlstack_env) — no ad-hoc detection elsewhere.
    // VRAM from the sysfs detector (dgpus.vram_bytes); clean marketing names +
    // compute units from rocminfo (crate::gpu's lspci names are ugly PCI strings).
    let gpu_vram_gb_csv = dgpus
        .iter()
        .map(|g| match g.vram_bytes {
            Some(b) => format!("{:.0}", b as f64 / (1024.0 * 1024.0 * 1024.0)),
            None => "0".to_string(),
        })
        .collect::<Vec<_>>()
        .join(",");
    let (gpu_names_csv, gpu_cus_csv) = gpu_identity_from_rocminfo(&dgpus);
    let gpu_pairs = [
        ("MLSTACK_GPU_NAMES", gpu_names_csv.as_str()),
        ("MLSTACK_GPU_VRAM_GB", gpu_vram_gb_csv.as_str()),
        ("MLSTACK_GPU_CUS", gpu_cus_csv.as_str()),
    ];

    // Precise HSA override: use GpuArchInfo mapping for gfx1101→11.0.1 etc.
    // TheRock runtimes (7.14+/10.x) fail HSA init when the override is set, so
    // an empty value means "keep it unset" (it is removed from existing files).
    let runtime = active.cloned().unwrap_or_else(|| resolve_active_rocm_runtime(user_home, &env_exports));
    let rocm_version = runtime.actual_version.unwrap_or_default();
    let rocm_home = runtime.prefix;
    let channel = runtime.desired_channel;
    let hsa_override =
        if crate::bootstrap::env_setup::rocm_version_is_therock(&rocm_version) {
            String::new()
        } else {
            crate::bootstrap::env_setup::GpuArchInfo::from_arch(gpu_arch).hsa_override_gfx_version
        };

    // `force` (force-reinstall / explicit env rewrite): skip the in-place merge
    // and fall through to the regenerate path below, which truncates-then-writes
    // the canonical env from current system state. This purges stale/drifted
    // content while staying scoped to rusty's own env file (~/.mlstack_env) —
    // no user files outside rusty's control are touched.
    if env_path.exists() && !force {
        let contents = fs::read_to_string(&env_path).context("Failed to read .mlstack_env")?;
        let rocm_lib = format!("{rocm_home}/lib");
        // R50: the HIP/CUDA layer value (R09's rule, from the one implementation
        // in `env_setup::DeviceMask`) — visible positions in ordinal mode, the
        // same identity tokens in UUID mode.
        let hip_visible = hip_visible_devices_for(&discrete_indices);
        let defaults = [
            ("ROCM_VERSION", rocm_version.as_str()),
            ("ROCM_CHANNEL", channel.as_str()),
            ("GPU_ARCH", gpu_arch),
            ("PYTORCH_ROCM_ARCH", gpu_arch),
            ("GPU_ARCHS", gpu_arch),
            ("ROCM_HOME", rocm_home.as_str()),
            ("ROCM_PATH", rocm_home.as_str()),
            ("HIP_PATH", rocm_home.as_str()),
            ("HSA_OVERRIDE_GFX_VERSION", hsa_override.as_str()),
            // R09/R50: HIP filters WITHIN the already-ROCr-filtered, renumbered
            // set, so the physical ordinal mask belongs at the ROCr layer ONLY.
            // (`hip_visible`: visible positions in ordinal mode — a mask of "1"
            // on an APU host must reach HIP as "0", or HIP filters out the only
            // visible GPU; UUID tokens mirror verbatim.)
            ("HIP_VISIBLE_DEVICES", hip_visible.as_str()),
            ("CUDA_VISIBLE_DEVICES", hip_visible.as_str()),
            // ROCR_VISIBLE_DEVICES — the Linux ROCr (HSA) runtime filter, the
            // lowest level. AMD's guidance: on Linux use ROCR_VISIBLE_DEVICES; it
            // filters before HIP. CUDA becomes usable on AMD via HIP only when the
            // device is visible at this layer, so emit all three (HIP/CUDA/ROCR).
            ("ROCR_VISIBLE_DEVICES", discrete_indices.as_str()),
            ("PYTORCH_ROCM_DEVICE", primary_gpu),
            ("MLSTACK_PYTHON_BIN", python_bin.as_str()),
            ("UV_PYTHON", python_bin.as_str()),
            ("MLSTACK_INSTALL_METHOD", normalized_install_method),
            ("INSTALL_METHOD", normalized_install_method),
            ("PYTHONPATH", rocm_lib.as_str()),
            // PYTORCH_CUDA_ALLOC_CONF — PyTorch's REAL caching-allocator var (the
            // ROCm backend reads it as-is via the HIP shim; there is no _HIP_ or
            // bare-ALLOC variant that works). Append-on-missing only — NOT
            // normalized — so a user's custom allocator config is preserved rather
            // than clobbered with this default.
            ("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512"),
            // PYTORCH_HIP_ALLOC_CONF — the ROCm/HIP-canonical allocator var
            // (docs.pytorch.org/.../hip). Emitted alongside the CUDA name so the
            // config is honored regardless of which a given PyTorch build reads.
            ("PYTORCH_HIP_ALLOC_CONF", "max_split_size_mb:512"),
            // libdrm amdgpu ASIC id table (ROCm's amdgpu.ids lookup) — constant path.
            ("AMDGPU_ASIC_ID_TABLE_PATH", "/usr/share/libdrm/amdgpu.ids"),
            ("AMDGPU_ASIC_ID_TABLE_PATHS", "/usr/share/libdrm"),
        ];
        let (sanitized, _changed) = sanitize_mlstack_env(
            &contents,
            &defaults,
            discrete_indices.as_str(),
            hip_visible.as_str(),
            &rocm_home,
            python_bin.as_str(),
            normalized_install_method,
            hsa_override.as_str(),
        );
        // Per-GPU metadata (quoted — names contain spaces; the unquoted sanitize
        // path truncates at the first space). Canonical GPU info source.
        let updated = ensure_gpu_metadata_exports(&sanitized, &gpu_pairs);
        // R40: the bash body must carry the MANAGED patched-MIGraphX-core overlay
        // whenever a fixed core is installed. `sanitize_mlstack_env` rewrites
        // LD_LIBRARY_PATH to a fixed value that omits the patched dirs, so a
        // merge-only refresh (the post-install `force: false` call after the
        // heavy core build) silently dropped the overlay from bash while the fish
        // mirror gained it — the divergence this whole block exists to kill.
        //
        // R09 wiring: the overlay is applied AFTER the sanitize pass, so nothing
        // below can undo it. Ordering matters both ways — sanitize first, merge
        // second means the managed entries always survive a refresh, and the
        // merge is idempotent (a no-op once its guard marker is present), so a
        // second refresh is byte-identical instead of accumulating the block.
        let updated = reassert_managed_env_overlays(&updated, user_home);
        // R44: compare SETTINGS, not bytes — the generator stamps a per-second
        // `# Date:` line, so `!=` rewrote the file on every no-change refresh.
        let bash_changed =
            !crate::bootstrap::env_setup::env_content_equivalent(&updated, &contents);
        if bash_changed {
            fs::write(&env_path, &updated).context("Failed to update .mlstack_env")?;
        }
        // Fish mirror refresh runs on EVERY merge (not only when bash changed):
        // a divergent mirror — stale ordinals or a stale PYTORCH_ROCM_DEVICE
        // while bash carries UUIDs — silently reintroduces the enumeration
        // fragility in fish shells via conf.d auto-load. Content-compared, so
        // an already-current mirror is left untouched.
        let fish_dir = PathBuf::from(user_home).join(".config/fish/conf.d");
        // R43: a mirror directory we cannot create is exactly the silent
        // divergence this block exists to prevent — surface it like the write
        // failure below instead of skipping the refresh invisibly.
        ensure_fish_conf_dir(&fish_dir)?;
        let fish_content = crate::bootstrap::env_setup::generate_fish_env_file_content(
            &discrete_indices,
            &rocm_home,
            &rocm_version,
            &channel,
            gpu_arch,
            &hsa_override,
            &python_bin,
        );
        let fish_path = fish_dir.join("mlstack_env.fish");
        let fish_current = fs::read_to_string(&fish_path).unwrap_or_default();
        // R44: same timestamp-blind comparison as bash.
        let fish_changed =
            !crate::bootstrap::env_setup::env_content_equivalent(&fish_current, &fish_content);
        if fish_changed {
            // Same failure surface as the regenerate path: a mirror the
            // refresh could not update is exactly the bash/fish divergence
            // this block exists to kill — never swallow it silently.
            fs::write(&fish_path, &fish_content)
                .context("Failed to update fish conf.d/mlstack_env.fish")?;
        }
        // R44: `Updated` when EITHER file changed — reporting `Unchanged` for a
        // fish-only write hid the refresh from the operator.
        return Ok(env_update_for(bash_changed, fish_changed));
    }

    if let Some(parent) = env_path.parent() {
        fs::create_dir_all(parent).context("Failed to create home directory")?;
    }


    // Single canonical env generator (bash) — shared with the bootstrap path so
    // there is ONE source of truth for the ROCm env (device filter, arch, paths,
    // perf/triton/vLLM/MPI). Only rusty-stack install metadata is appended.
    let mut content = crate::bootstrap::env_setup::generate_env_file_content(
        &discrete_indices,
        &rocm_home,
        &rocm_version,
        &channel,
        gpu_arch,
        &hsa_override,
        &python_bin,
    );
    content.push_str(&format!(
        "\n# Rusty-Stack install metadata\nexport MLSTACK_INSTALL_METHOD={}\nexport INSTALL_METHOD={}\n",
        normalized_install_method, normalized_install_method,
    ));
    // Per-GPU metadata (quoted — names contain spaces). Canonical GPU info source.
    content = ensure_gpu_metadata_exports(&content, &gpu_pairs);

    fs::write(&env_path, &content).context("Failed to create .mlstack_env")?;

    // Fish mirror — auto-loaded from ~/.config/fish/conf.d/mlstack_env.fish so
    // fish shells get the identical device-filtered ROCm env without sourcing.
    let fish_dir = PathBuf::from(user_home).join(".config/fish/conf.d");
    // R43: surface the directory failure — silently skipping the mirror leaves
    // fish on a stale env, the divergence this block exists to prevent.
    ensure_fish_conf_dir(&fish_dir)?;
    let fish_content = crate::bootstrap::env_setup::generate_fish_env_file_content(
        &discrete_indices,
        &rocm_home,
        &rocm_version,
        &channel,
        gpu_arch,
        &hsa_override,
        &python_bin,
    );
    let fish_path = fish_dir.join("mlstack_env.fish");
    fs::write(&fish_path, fish_content).context("Failed to write fish conf.d/mlstack_env.fish")?;

    // Fix libdrm amdgpu.ids symlink for ROCm packages that look in /opt/amdgpu
    // The amdgpu.ids file is typically at /usr/share/libdrm/amdgpu.ids but
    // libdrm compiled with ROCm looks at /opt/amdgpu/share/libdrm/ first.
    fix_libdrm_amdgpu_ids();

    Ok(EnvUpdate::Created)
}

/// Clean GPU marketing names + compute-unit counts from rocminfo, for the
/// discrete GPUs (Device Type: GPU, iGPUs filtered), ordered to match
/// ROCR_VISIBLE_DEVICES. lspci descriptions (what crate::gpu's marketing_name
/// holds) are ugly PCI strings; rocminfo's Marketing Name is the clean product
/// name + Compute Unit is the CU count. Returns (names_csv, cus_csv). Falls
/// back to dgpus' lspci name + 0 CUs if rocminfo is unavailable or mismatches.
fn gpu_identity_from_rocminfo(dgpus: &[crate::gpu::AmdGpu]) -> (String, String) {
    let count = dgpus.len();
    let text =
        match std::process::Command::new(crate::installers::common::utils::resolve_rocminfo_path())
            .output()
        {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).to_string(),
            _ => return gpu_identity_fallback(dgpus),
        };
    let mut entries: Vec<(String, u32)> = Vec::new();
    let mut name = String::new();
    let mut cus: u32 = 0;
    let mut is_gpu = false;
    let mut started = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("Agent ") && t.contains(char::is_numeric) {
            if started && is_gpu && !name.is_empty() && !crate::gpu::is_integrated_gpu_name(&name) {
                entries.push((name.clone(), cus));
            }
            name.clear();
            cus = 0;
            is_gpu = false;
            started = false;
        } else if let Some(v) = t.strip_prefix("Marketing Name:") {
            name = v.trim().to_string();
            started = true;
        } else if let Some(v) = t.strip_prefix("Device Type:") {
            is_gpu = v.trim().contains("GPU");
            started = true;
        } else if let Some(v) = t.strip_prefix("Compute Unit:") {
            cus = v.trim().parse().unwrap_or(0);
            started = true;
        }
    }
    if started && is_gpu && !name.is_empty() && !crate::gpu::is_integrated_gpu_name(&name) {
        entries.push((name, cus));
    }
    entries.truncate(count);
    if entries.len() == count {
        let names = entries
            .iter()
            .map(|(n, _)| n.clone())
            .collect::<Vec<_>>()
            .join(",");
        let cus = entries
            .iter()
            .map(|(_, c)| c.to_string())
            .collect::<Vec<_>>()
            .join(",");
        (names, cus)
    } else {
        gpu_identity_fallback(dgpus)
    }
}

/// Fallback: dgpus' lspci marketing names + 0 CUs (when rocminfo is unavailable
/// or its GPU-agent count doesn't match the sysfs detector's discrete count).
fn gpu_identity_fallback(dgpus: &[crate::gpu::AmdGpu]) -> (String, String) {
    let names = dgpus
        .iter()
        .map(|g| {
            g.marketing_name
                .clone()
                .unwrap_or_else(|| format!("AMD GPU {}", g.pci_device_id))
        })
        .collect::<Vec<_>>()
        .join(",");
    let cus = dgpus
        .iter()
        .map(|_| "0".to_string())
        .collect::<Vec<_>>()
        .join(",");
    (names, cus)
}

/// Ensure `MLSTACK_GPU_NAMES` + `MLSTACK_GPU_VRAM_GB` are present as QUOTED
/// exports. GPU marketing names contain spaces ("AMD Radeon RX 7900 XTX"), and
/// the sanitize path writes `export KEY=VALUE` unquoted (truncating at the first
/// space), so these two are emitted/normalized here instead. Values are
/// comma-separated, ordered to match ROCR_VISIBLE_DEVICES. This is the canonical
/// GPU info (names + VRAM + arch via GPU_ARCH) that the benchmark + verification
/// read from the env rather than re-detecting.
fn ensure_gpu_metadata_exports(contents: &str, pairs: &[(&str, &str)]) -> String {
    let mut lines: Vec<String> = contents.lines().map(|l| l.to_string()).collect();
    for (key, value) in pairs {
        let quoted = format!("export {key}=\"{value}\"");
        let prefix = format!("export {key}=");
        match lines
            .iter()
            .position(|l| l.trim_start().starts_with(&prefix))
        {
            Some(idx) => lines[idx] = quoted,
            None => lines.push(quoted),
        }
    }
    let mut out = lines.join("\n");
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn sanitize_mlstack_env(
    contents: &str,
    defaults: &[(&str, &str)],
    gpu_list: &str,
    hip_gpu_list: &str,
    rocm_home: &str,
    python_bin: &str,
    install_method: &str,
    hsa_override: &str,
) -> (String, bool) {
    let mut changed = false;
    let mut lines = Vec::new();
    let mut seen = std::collections::HashSet::new();
    // Defaults lookup for keys not covered by explicit params (ROCM_VERSION,
    // GPU_ARCH, PYTORCH_ROCM_ARCH, GPU_ARCHS, ROCM_HOME, PYTORCH_ROCM_DEVICE) so
    // they are normalized — not preserved verbatim — and the env cannot drift
    // stale (e.g. ROCM_VERSION=7.2.0 frozen in the file while 7.2.4 is installed).
    let default_for = |key: &str| -> &str {
        defaults
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
            .unwrap_or("")
    };

    for line in contents.lines() {
        let trimmed = line.trim_start();
        if let Some(key) = extract_env_key(trimmed) {
            seen.insert(key.to_string());
        }
        // Stage 2: strip vars that don't belong on a ROCm stack — decided by
        // FUNCTION, not name. CUDA-named vars ROCm actually uses are KEPT
        // (CUDA_VISIBLE_DEVICES, PYTORCH_CUDA_ALLOC_CONF — PyTorch's real caching
        // allocator var, read as-is by the ROCm backend via the HIP shim). Strip:
        //   - TORCH_CUDA_ARCH_LIST: CUDA compute-capability BUILD targets — ROCm
        //     uses PYTORCH_ROCM_ARCH (gfx), so this is meaningless/harmful here.
        //   - PYTORCH_ALLOC_CONF: a non-standard no-op rename (PyTorch never
        //     dropped the _CUDA) — strip from legacy files so only the functional
        //     PYTORCH_CUDA_ALLOC_CONF remains.
        if hsa_override.is_empty() && trimmed.starts_with("export HSA_OVERRIDE_GFX_VERSION=") {
            changed = true;
            continue;
        }
        if trimmed.starts_with("export TORCH_CUDA_ARCH_LIST=")
            || trimmed.starts_with("export PYTORCH_ALLOC_CONF=")
        {
            changed = true;
            continue;
        }
        let (line, changed_hip) = normalize_env_value(line, "HIP_PATH", rocm_home);
        let (line, changed_rocm) = normalize_env_value(&line, "ROCM_PATH", rocm_home);
        let (line, changed_python) = normalize_env_value(&line, "MLSTACK_PYTHON_BIN", python_bin);
        let (line, changed_uv_python) = normalize_env_value(&line, "UV_PYTHON", python_bin);
        let (line, changed_method) =
            normalize_env_value(&line, "MLSTACK_INSTALL_METHOD", install_method);
        let (line, changed_method_alias) =
            normalize_env_value(&line, "INSTALL_METHOD", install_method);
        let (line, changed_hsa) = if hsa_override.is_empty() {
            (line, false)
        } else {
            normalize_env_value(&line, "HSA_OVERRIDE_GFX_VERSION", hsa_override)
        };
        let (line, changed_hip_vis) =
            normalize_visible_devices(&line, "HIP_VISIBLE_DEVICES", hip_gpu_list);
        let (line, changed_cuda_vis) =
            normalize_visible_devices(&line, "CUDA_VISIBLE_DEVICES", hip_gpu_list);
        let (line, changed_rocr_vis) =
            normalize_visible_devices(&line, "ROCR_VISIBLE_DEVICES", gpu_list);
        // Normalize the remaining defaults that were previously preserved verbatim
        // and could drift stale. ROCM_VERSION was the reported bug; the arch/home
        // cluster is the same class.
        let (line, changed_rocm_ver) =
            normalize_env_value(&line, "ROCM_VERSION", default_for("ROCM_VERSION"));
        let (line, changed_rocm_channel) = if let Some((_, channel)) =
            defaults.iter().find(|(key, _)| *key == "ROCM_CHANNEL") {
            normalize_env_value(&line, "ROCM_CHANNEL", channel)
        } else {
            (line, false)
        };
        let (line, changed_gpu_arch) =
            normalize_env_value(&line, "GPU_ARCH", default_for("GPU_ARCH"));
        let (line, changed_pytorch_arch) =
            normalize_env_value(&line, "PYTORCH_ROCM_ARCH", default_for("PYTORCH_ROCM_ARCH"));
        let (line, changed_gpu_archs) =
            normalize_env_value(&line, "GPU_ARCHS", default_for("GPU_ARCHS"));
        let (line, changed_rocm_home) =
            normalize_env_value(&line, "ROCM_HOME", default_for("ROCM_HOME"));
        let (line, changed_pytorch_dev) = normalize_env_value(
            &line,
            "PYTORCH_ROCM_DEVICE",
            default_for("PYTORCH_ROCM_DEVICE"),
        );
        let (line, changed_pythonpath) = if line.starts_with("export PYTHONPATH=") {
            let lib = crate::bootstrap::env_setup::bash_quote(&format!("{rocm_home}/lib"));
            let desired = format!("export PYTHONPATH={lib}:${{PYTHONPATH:-}}");
            if line.trim() != desired {
                (desired, true)
            } else {
                (line, false)
            }
        } else {
            (line, false)
        };

        // Enforce safe PATH and LD_LIBRARY_PATH.
        // R09 wiring: `~/.mlstack/bin` holds the component-managed launchers
        // (`ft`, `vllm-serve`, `llama-serve`). It MUST be folded into the desired
        // value — the old rewrite produced a PATH without it, so every merge of
        // an existing env file silently stripped the launchers dir and turned
        // every managed command into "command not found". The generator emits it
        // as its own duplicate-guarded `case`, so the merge must agree.
        let (line, changed_path) = if line.starts_with("export PATH=") {
            let bins = crate::bootstrap::env_setup::bash_quote(&format!("{rocm_home}/bin:{rocm_home}/hip/bin"));
            let desired = format!(
                "export PATH={bins}:\"$HOME/.mlstack/bin:${{PATH:-}}\""
            );
            if line.trim() != desired {
                (desired, true)
            } else {
                (line, false)
            }
        } else {
            (line, false)
        };

        let (line, changed_ld) = if line.starts_with("export LD_LIBRARY_PATH=") {
            let libs = crate::bootstrap::env_setup::bash_quote(&format!(
                "{rocm_home}/lib:{rocm_home}/hip/lib:{rocm_home}/opencl/lib"
            ));
            let desired = format!(
                "export LD_LIBRARY_PATH=\"$HOME/.mlstack/libmpi-compat:$HOME/.mlstack/libmpi-compat-user-$(id -u)\":{libs}:\"${{LD_LIBRARY_PATH:-}}\""
            );
            if line.trim() != desired {
                (desired, true)
            } else {
                (line, false)
            }
        } else {
            (line, false)
        };

        changed |= changed_hip
            || changed_rocm
            || changed_python
            || changed_uv_python
            || changed_method
            || changed_method_alias
            || changed_hsa
            || changed_hip_vis
            || changed_cuda_vis
            || changed_rocr_vis
            || changed_rocm_ver
            || changed_rocm_channel
            || changed_gpu_arch
            || changed_pytorch_arch
            || changed_gpu_archs
            || changed_rocm_home
            || changed_pytorch_dev
            || changed_pythonpath
            || changed_path
            || changed_ld;
        lines.push(line);
    }

    for (key, value) in defaults {
        if !seen.contains(*key) {
            lines.push(format!("export {}={}", key, crate::bootstrap::env_setup::bash_quote(value)));
            changed = true;
        }
    }

    let mut output = lines.join("\n");
    output.push('\n');
    (output, changed)
}

fn extract_env_key(line: &str) -> Option<&str> {
    // Use rfind to handle both direct exports and if-guarded exports
    let export_idx = line.rfind("export ")?;
    let rest = &line[export_idx + 7..]; // skip "export "
    rest.split('=').next().map(str::trim)
}

fn normalize_env_value(line: &str, key: &str, desired: &str) -> (String, bool) {
    let marker = format!("export {}=", key);
    // Use rfind to handle both direct exports and if-guarded exports
    if let Some(export_idx) = line.rfind(&marker) {
        let after_marker = &line[export_idx + marker.len()..];
        let current = strip_shell_suffixes_from_value(after_marker.trim());
        let quoted = crate::bootstrap::env_setup::bash_quote(desired);
        if current != quoted && current.trim_matches('"') != desired {
            // Replace the entire line with a direct export (removing if-guard)
            return (format!("export {}={}", key, quoted), true);
        }
    }
    (line.to_string(), false)
}

fn normalize_visible_devices(line: &str, key: &str, desired: &str) -> (String, bool) {
    let desired = desired.trim();
    if desired.is_empty() {
        return (line.to_string(), false);
    }

    let marker = format!("export {}=", key);
    // Use rfind to handle both direct exports and if-guarded exports
    if let Some(export_idx) = line.rfind(&marker) {
        let after_marker = &line[export_idx + marker.len()..];
        let current = after_marker.trim().trim_matches('"');
        // Strip shell suffixes before comparing
        let current = strip_shell_suffixes_from_value(current);

        // Always update if current differs from desired
        // This handles:
        // 1. "0" -> "0,1" (adding more GPUs)
        // 2. "0,1,2" -> "0,1" (filtering out iGPUs)
        // 3. "0,1" -> "0,1" (no change)
        if current != desired {
            // Replace the entire line with a direct export (removing if-guard)
            return (format!("export {}={}", key, desired), true);
        }
    }
    (line.to_string(), false)
}

/// Remove `HSA_OVERRIDE_GFX_VERSION` from a child process when the active ROCm
/// runtime is TheRock (7.14+/10.x): it breaks HSA init there. Also clears any
/// value inherited from the parent shell.
fn strip_hsa_override_for_therock(command: &mut Command, runtime: &ActiveRocmRuntime) {
    if runtime.actual_version.as_deref().is_some_and(crate::bootstrap::env_setup::rocm_version_is_therock) {
        command.env_remove("HSA_OVERRIDE_GFX_VERSION");
    }
}

fn run_verification(
    component: &Component,
    python_candidates: &[String],
    sender: &Sender<InstallerEvent>,
    user_home: &str,
    rocm_runtime: &std::cell::OnceCell<ActiveRocmRuntime>,
) -> VerificationOutcome {
    let steps = verification_commands(&component.id, python_candidates);
    let env_exports = load_mlstack_env_exports(user_home);
    let mut results: HashMap<String, VerificationCheckResult> = HashMap::new();
    let mut executed = 0usize;
    let mut failed = 0usize;

    for step in &steps {
        if let Some((benchmark_ok, benchmark_output)) = verify_benchmark_target(&step.target_id) {
            executed += 1;
            if benchmark_ok {
                results.insert(
                    step.target_id.clone(),
                    VerificationCheckResult {
                        status: VerificationResult::Verified,
                        output: benchmark_output,
                    },
                );
            } else {
                failed += 1;
                results.insert(
                    step.target_id.clone(),
                    VerificationCheckResult {
                        status: VerificationResult::Failed,
                        output: benchmark_output,
                    },
                );
                let _ = sender.send(InstallerEvent::Log(
                    format!("Verification failed for {}", step.label),
                    false,
                ));
            }
            continue;
        }

        if step.target_id != "rocm" && !is_component_installed_by_id(&step.target_id, python_candidates) {
            results.insert(
                step.target_id.clone(),
                VerificationCheckResult {
                    status: VerificationResult::Missing,
                    output: vec!["Component not found in path or site-packages".to_string()],
                },
            );
            let _ = sender.send(InstallerEvent::Log(
                format!("Skipping {} (not installed)", step.label),
                false,
            ));
            continue;
        }
        if !modules_available(&step.modules, python_candidates) {
            results.insert(
                step.target_id.clone(),
                VerificationCheckResult {
                    status: VerificationResult::Missing,
                    output: vec![format!(
                        "Required Python modules missing: {}",
                        step.modules.join(", ")
                    )],
                },
            );
            let _ = sender.send(InstallerEvent::Log(
                format!("Skipping {} (module not available)", step.label),
                false,
            ));
            continue;
        }
        executed += 1;
        let _ = sender.send(InstallerEvent::Log(
            format!("Verifying {}...", step.label),
            false,
        ));
        match run_verification_command(step, sender, user_home, &env_exports,
            rocm_runtime.get_or_init(|| resolve_active_rocm_runtime(user_home, &env_exports))) {
            Ok((success, output)) => {
                if success {
                    results.insert(
                        step.target_id.clone(),
                        VerificationCheckResult {
                            status: VerificationResult::Verified,
                            output,
                        },
                    );
                } else {
                    failed += 1;
                    results.insert(
                        step.target_id.clone(),
                        VerificationCheckResult {
                            status: VerificationResult::Failed,
                            output,
                        },
                    );
                    let _ = sender.send(InstallerEvent::Log(
                        format!("Verification failed for {}", step.label),
                        false,
                    ));
                }
            }
            Err(err) => {
                failed += 1;
                results.insert(
                    step.target_id.clone(),
                    VerificationCheckResult {
                        status: VerificationResult::Failed,
                        output: vec![err.to_string()],
                    },
                );
                let _ = sender.send(InstallerEvent::Log(
                    format!("Failed to execute verification for {}: {}", step.label, err),
                    false,
                ));
            }
        }
    }

    let report_lines = build_verification_report(python_candidates, user_home, &results, &steps);
    let success = executed > 0 && failed == 0;

    if executed == 0 {
        let _ = sender.send(InstallerEvent::Log(
            "No installed components found to verify".into(),
            false,
        ));
    }

    if failed > 0 {
        let _ = sender.send(InstallerEvent::Log(
            format!("Verification completed with {} failed checks", failed),
            false,
        ));
    }

    VerificationOutcome {
        success,
        report_lines,
    }
}

fn build_verification_report(
    python_candidates: &[String],
    user_home: &str,
    results: &HashMap<String, VerificationCheckResult>,
    steps: &[VerificationCommand],
) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push("Environment:".to_string());
    for (key, value) in collect_env_info(user_home) {
        lines.push(format!("  {}: {}", key, value));
    }

    lines.push("".to_string());
    lines.push("Python Interpreters:".to_string());
    for py in python_candidates {
        lines.push(format!("  - {}", py));
    }

    lines.push("".to_string());
    lines.push("Checks:".to_string());
    for step in steps {
        if let Some(res) = results.get(&step.target_id) {
            lines.push(format!("  - {}: {}", step.label, res.status.label()));
            for out_line in &res.output {
                lines.push(format!("    > {}", out_line));
            }
        } else {
            lines.push(format!("  - {}: Skipped", step.label));
        }
    }

    lines
}

fn run_component_verification(
    component: &Component,
    python_candidates: &[String],
    sender: &Sender<InstallerEvent>,
    user_home: &str,
    rocm_runtime: &std::cell::OnceCell<ActiveRocmRuntime>,
) -> VerificationOutcome {
    let steps = component_verification_commands(&component.id, python_candidates);
    let env_exports = load_mlstack_env_exports(user_home);
    let mut results: HashMap<String, VerificationCheckResult> = HashMap::new();
    let mut executed = 0usize;
    let mut failed = 0usize;

    for step in &steps {
        if let Some((benchmark_ok, benchmark_output)) = verify_benchmark_target(&step.target_id) {
            executed += 1;
            if benchmark_ok {
                results.insert(
                    step.target_id.clone(),
                    VerificationCheckResult {
                        status: VerificationResult::Verified,
                        output: benchmark_output,
                    },
                );
            } else {
                failed += 1;
                results.insert(
                    step.target_id.clone(),
                    VerificationCheckResult {
                        status: VerificationResult::Failed,
                        output: benchmark_output,
                    },
                );
            }
            continue;
        }

        if !modules_available(&step.modules, python_candidates) {
            results.insert(
                step.target_id.clone(),
                VerificationCheckResult {
                    status: VerificationResult::Missing,
                    output: vec![format!(
                        "Required Python modules missing: {}",
                        step.modules.join(", ")
                    )],
                },
            );
            continue;
        }
        executed += 1;
        match run_verification_command(step, sender, user_home, &env_exports,
            rocm_runtime.get_or_init(|| resolve_active_rocm_runtime(user_home, &env_exports))) {
            Ok((success, output)) => {
                if success {
                    results.insert(
                        step.target_id.clone(),
                        VerificationCheckResult {
                            status: VerificationResult::Verified,
                            output,
                        },
                    );
                } else {
                    failed += 1;
                    results.insert(
                        step.target_id.clone(),
                        VerificationCheckResult {
                            status: VerificationResult::Failed,
                            output,
                        },
                    );
                }
            }
            Err(err) => {
                failed += 1;
                results.insert(
                    step.target_id.clone(),
                    VerificationCheckResult {
                        status: VerificationResult::Failed,
                        output: vec![err.to_string()],
                    },
                );
            }
        }
    }

    let report_lines = build_component_report(component, user_home, &results, &steps);
    let success = executed > 0 && failed == 0;

    VerificationOutcome {
        success,
        report_lines,
    }
}

fn is_native_maintenance_action(component: &Component) -> bool {
    component.category == Category::Maintenance && !component.id.starts_with("verify-")
}

fn native_maintenance_action_outcome(
    component: &Component,
    install_success: bool,
) -> VerificationOutcome {
    VerificationOutcome {
        success: install_success,
        report_lines: vec![format!(
            "{} native action {}",
            component.name,
            if install_success {
                "reported success"
            } else {
                "reported failure"
            }
        )],
    }
}

fn build_component_report(
    component: &Component,
    user_home: &str,
    results: &HashMap<String, VerificationCheckResult>,
    steps: &[VerificationCommand],
) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(format!("Component: {}", component.name));

    for (key, value) in collect_env_info(user_home) {
        lines.push(format!("  {}: {}", key, value));
    }

    // Add benchmark results for benchmark components
    if let Some(benchmark_lines) = extract_benchmark_results(&component.id) {
        lines.push("".to_string());
        lines.push("Benchmark Results:".to_string());
        lines.extend(benchmark_lines);
    }

    lines.push("".to_string());
    lines.push("Verification Checks:".to_string());

    for step in steps {
        if let Some(res) = results.get(&step.target_id) {
            lines.push(format!("  - {}: {}", step.label, res.status.label()));
            for out_line in &res.output {
                lines.push(format!("    > {}", out_line));
            }
        } else {
            lines.push(format!("  - {}: Skipped", step.label));
        }
    }

    lines
}

fn extract_benchmark_results(component_id: &str) -> Option<Vec<String>> {
    let log_dirs = benchmark_log_directories();
    if log_dirs.is_empty() {
        return None;
    }

    // Map component IDs to log file patterns
    let pattern = match component_id {
        "mlperf-inference" => "all_benchmarks",
        "rocm-benchmarks" => "gpu-capability_benchmarks",
        "gpu-memory-bandwidth" => "memory-bandwidth_benchmarks",
        "rocm-smi-bench" => "gpu-capability_benchmarks",
        "pytorch-performance" => "pytorch_performance",
        "vllm-performance" => "vllm_benchmarks",
        "deepspeed-performance" => "deepspeed_benchmarks",
        "megatron-performance" => "megatron_benchmarks",
        "onnx-performance" => "onnx_benchmarks",
        "all-benchmarks" => "all_benchmarks",
        _ => return None,
    };

    let log_file = find_latest_log_in_dirs(&log_dirs, pattern)?;
    let contents = std::fs::read_to_string(log_file).ok()?;

    let Some(json) = extract_benchmark_json_value(&contents) else {
        return Some(vec!["  No metrics found in log".to_string()]);
    };

    let mut result_lines = benchmark_result_lines_from_json(&json);
    if result_lines.is_empty() {
        result_lines.push("  No metrics found in log".to_string());
    }

    Some(result_lines)
}

fn benchmark_result_lines_from_json(json: &serde_json::Value) -> Vec<String> {
    let mut result_lines = Vec::new();

    // Handle nested results object (for "all" benchmarks) or a single
    // benchmark's scalar metric object persisted under `results`.
    if let Some(results) = json.get("results").and_then(|r| r.as_object()) {
        let nested_suite = results.values().any(|value| {
            value.as_object().is_some_and(|obj| {
                obj.contains_key("success")
                    || obj.contains_key("metrics")
                    || obj.contains_key("execution_time_ms")
            })
        });
        if nested_suite {
            for (bench_name, bench_data) in results {
                if bench_data.is_object() {
                    let status = bench_data
                        .get("success")
                        .and_then(|v| v.as_bool())
                        .map(|ok| if ok { "SUCCESS" } else { "FAILED" })
                        .unwrap_or("UNKNOWN");
                    let time_ms = bench_data
                        .get("execution_time_ms")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    result_lines.push(format!(
                        "  === {} ({}, {} ms) ===",
                        bench_name.replace('_', " ").to_uppercase(),
                        status,
                        time_ms
                    ));
                    if let Some(metrics) = bench_data.get("metrics").and_then(|m| m.as_object()) {
                        append_benchmark_metric_lines(&mut result_lines, metrics, "    ");
                    }
                    append_benchmark_error_lines(&mut result_lines, bench_data, "    ");
                    result_lines.push(String::new());
                }
            }
        } else {
            append_benchmark_metric_lines(&mut result_lines, results, "  ");
            append_benchmark_error_lines(&mut result_lines, json, "  ");
        }
    } else if let Some(metrics) = json.get("metrics").and_then(|m| m.as_object()) {
        // Handle single benchmark results
        append_benchmark_metric_lines(&mut result_lines, metrics, "  ");
        append_benchmark_error_lines(&mut result_lines, json, "  ");
    }

    result_lines
}

fn append_benchmark_metric_lines(
    lines: &mut Vec<String>,
    metrics: &serde_json::Map<String, serde_json::Value>,
    indent: &str,
) {
    for (key, value) in metrics {
        let value_str = match value {
            serde_json::Value::Number(n) => n.to_string(),
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Bool(b) => b.to_string(),
            serde_json::Value::Array(arr) => format!("{} values", arr.len()),
            _ => continue,
        };
        let formatted_key = key.replace('_', " ").to_uppercase();
        lines.push(format!("{}{}: {}", indent, formatted_key, value_str));
    }
}

fn append_benchmark_error_lines(lines: &mut Vec<String>, value: &serde_json::Value, indent: &str) {
    if let Some(errors) = value.get("errors").and_then(|v| v.as_array()) {
        for err in errors.iter().filter_map(|v| v.as_str()).take(3) {
            lines.push(format!("{}ERROR: {}", indent, err));
        }
    }
}

fn benchmark_pattern_for_target(target_id: &str) -> Option<&'static str> {
    match target_id {
        "mlperf-inference" => Some("all_benchmarks"),
        "rocm-benchmarks" => Some("gpu-capability_benchmarks"),
        "gpu-memory-bandwidth" => Some("memory-bandwidth_benchmarks"),
        "rocm-smi-bench" => Some("gpu-capability_benchmarks"),
        "pytorch-performance" => Some("pytorch_performance"),
        "vllm-performance" => Some("vllm_benchmarks"),
        "deepspeed-performance" => Some("deepspeed_benchmarks"),
        "megatron-performance" => Some("megatron_benchmarks"),
        "onnx-performance" => Some("onnx_benchmarks"),
        "all-benchmarks" => Some("all_benchmarks"),
        _ => None,
    }
}

fn benchmark_success_and_errors(value: &serde_json::Value) -> (bool, Vec<String>) {
    if let Some(success) = value.get("success").and_then(|v| v.as_bool()) {
        let mut details = Vec::new();
        if !success {
            if let Some(reason) = value.get("reason").and_then(|v| v.as_str()) {
                let reason = reason.trim();
                if !reason.is_empty() {
                    details.push(reason.to_string());
                }
            }
            if let Some(errors) = value.get("errors").and_then(|v| v.as_array()) {
                for err in errors.iter().filter_map(|entry| entry.as_str()).take(4) {
                    let trimmed = err.trim();
                    if !trimmed.is_empty() {
                        details.push(trimmed.to_string());
                    }
                }
            }
            if details.is_empty() {
                details.push("Benchmark JSON reported success=false".to_string());
            }
        }
        return (success, details);
    }

    if let Some(results) = value.get("results").and_then(|v| v.as_object()) {
        let mut failed = Vec::new();
        let mut seen_result = false;
        for (name, item) in results {
            if let Some(item_success) = item.get("success").and_then(|v| v.as_bool()) {
                seen_result = true;
                if !item_success {
                    let mut reason = item
                        .get("reason")
                        .and_then(|v| v.as_str())
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| format!("{name}: success=false"));
                    if reason == format!("{name}: success=false") {
                        if let Some(errors) = item.get("errors").and_then(|v| v.as_array()) {
                            if let Some(first) = errors.iter().filter_map(|v| v.as_str()).next() {
                                let first = first.trim();
                                if !first.is_empty() {
                                    reason = format!("{name}: {first}");
                                }
                            }
                        }
                    }
                    failed.push(reason);
                }
            }
        }
        if seen_result {
            return (failed.is_empty(), failed);
        }
    }

    (
        false,
        vec!["Benchmark JSON does not contain a recognizable success field".to_string()],
    )
}

fn verify_benchmark_target(target_id: &str) -> Option<(bool, Vec<String>)> {
    let pattern = benchmark_pattern_for_target(target_id)?;
    let log_dirs = benchmark_log_directories();
    if log_dirs.is_empty() {
        return Some((
            false,
            vec!["No benchmark log directories found".to_string()],
        ));
    }

    let Some(log_file) = find_latest_log_in_dirs(&log_dirs, pattern) else {
        return Some((
            false,
            vec![format!("No benchmark logs found for pattern '{pattern}'")],
        ));
    };

    let mut output = vec![format!("Latest benchmark log: {}", log_file.display())];
    let contents = match std::fs::read_to_string(&log_file) {
        Ok(contents) => contents,
        Err(err) => {
            output.push(format!("Could not read benchmark log: {err}"));
            return Some((false, output));
        }
    };

    let Some(json) = extract_benchmark_json_value(&contents) else {
        output.push("Could not parse benchmark JSON payload from log".to_string());
        return Some((false, output));
    };

    let (success, mut details) = benchmark_success_and_errors(&json);
    output.append(&mut details);
    Some((success, output))
}

fn collect_env_info(user_home: &str) -> Vec<(String, String)> {
    let mut values = load_mlstack_env_exports(user_home);

    let keys = [
        "ROCM_VERSION",
        "ROCM_CHANNEL",
        "GPU_ARCH",
        "GPU_ARCHS",
        "PYTORCH_ROCM_ARCH",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "PYTORCH_ROCM_DEVICE",
        "HSA_OVERRIDE_GFX_VERSION",
        "ROCM_HOME",
        "ROCM_PATH",
        "HIP_PATH",
        "MLSTACK_PYTHON_BIN",
        "PYTHONPATH",
    ];

    for key in keys {
        if !values.contains_key(key) {
            if let Ok(value) = std::env::var(key) {
                values.insert(key.to_string(), value);
            }
        }
    }

    keys.iter()
        .map(|key| {
            let default_val = "unknown".to_string();
            (
                key.to_string(),
                values.get(*key).cloned().unwrap_or(default_val),
            )
        })
        .collect()
}

fn load_mlstack_env_exports(user_home: &str) -> HashMap<String, String> {
    let path = Path::new(user_home).join(".mlstack_env");
    let Ok(contents) = fs::read_to_string(path) else { return HashMap::new() };
    let mut values = HashMap::new();
    for line in contents.lines() {
        if let Some((key, value)) = parse_env_export(line) {
            values.entry(key).or_insert(value);
        }
    }
    values
}

fn parse_env_export(line: &str) -> Option<(String, String)> {
    let export_idx = line.rfind("export ")?;
    let rest = &line[export_idx + 7..];
    let mut parts = rest.splitn(2, '=');
    let key = parts.next()?.trim().to_string();
    let value = parts.next()?.trim().trim_matches('"').to_string();
    // Strip shell suffixes from if-guard lines: "; fi", "&& ..."
    let value = strip_shell_suffixes_from_value(&value);
    Some((key, value))
}

/// Strip shell command suffixes from an env file value.
///
/// The `.mlstack_env` file uses if-guard patterns:
/// `if [ -z "${VAR:-}" ]; then export VAR=value; fi`
///
/// When parsing the `export VAR=value` part, the value may contain
/// the trailing `; fi`. This function strips it.
fn strip_shell_suffixes_from_value(value: &str) -> String {
    let mut v = value.to_string();
    // Strip trailing "; fi" (from if-guard lines)
    if let Some(idx) = v.find("; fi") {
        v.truncate(idx);
    }
    // Strip trailing "&& ..." (from chained commands)
    if let Some(idx) = v.find("&& ") {
        v.truncate(idx);
    }
    v.trim().to_string()
}

fn detect_onnx_rocm_provider(python: &str) -> Option<String> {
    let mut command = Command::new(python);
    command.args(["-I", "-c",
        "import onnxruntime, pathlib; base=pathlib.Path(onnxruntime.__file__).parent; libs=list(base.rglob('libonnxruntime_providers_rocm.so')); print(libs[0] if libs else '')",
    ]).stdout(Stdio::piped()).stderr(Stdio::null());
    let output = crate::proc_util::run_command_timeout(&mut command,
        "locate selected ONNX Runtime provider", std::time::Duration::from_secs(10))?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

fn push_unique_env_path(paths: &mut Vec<String>, value: &str) {
    let candidate = value.trim();
    if candidate.is_empty() {
        return;
    }
    if paths.iter().any(|existing| existing == candidate) {
        return;
    }
    paths.push(candidate.to_string());
}

fn user_home_from_passwd(user_name: &str) -> Option<String> {
    let target = user_name.trim();
    if target.is_empty() {
        return None;
    }
    let passwd = fs::read_to_string("/etc/passwd").ok()?;
    passwd.lines().find_map(|line| {
        if line.trim().is_empty() || line.starts_with('#') {
            return None;
        }
        let fields: Vec<&str> = line.split(':').collect();
        if fields.len() < 6 || fields[0] != target {
            return None;
        }
        let home = fields[5].trim();
        if home.is_empty() {
            None
        } else {
            Some(home.to_string())
        }
    })
}

fn passwd_homes_with_mlstack() -> Vec<String> {
    let mut homes = Vec::new();
    let Ok(passwd) = fs::read_to_string("/etc/passwd") else {
        return homes;
    };

    for line in passwd.lines() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split(':').collect();
        if fields.len() < 6 {
            continue;
        }
        let home = fields[5].trim();
        if home.is_empty() {
            continue;
        }
        if Path::new(home).join(".mlstack").is_dir()
            || Path::new(home).join(".mlstack_env").is_file()
        {
            push_unique_env_path(&mut homes, home);
        }
    }

    homes
}

/// Pin `name` to `==version` in pip args when an update plan supplies a
/// target version. Overrides any existing specifier on the package's
/// requirement token (`name==x`, `name>=x`, `name[extra]==x`) so the planned
/// pin wins, and drops `--upgrade`, since an exact pin already moves the
/// package (and must not upgrade sibling requirements such as einops).
fn pin_pip_requirement(args: Vec<String>, name: &str, version: Option<&str>) -> Vec<String> {
    let Some(v) = version.map(str::trim).filter(|v| !v.is_empty()) else {
        return args;
    };
    // Opaque targets ("latest", "installed") are not versions: pinning them
    // would produce `name==latest` and drop --upgrade, failing the apply.
    // Leave the installer's unversioned upgrade command untouched so pip
    // resolves a real release.
    if !is_explicit_update_target(Some(v)) {
        return args;
    }
    args.into_iter()
        .filter(|a| a != "--upgrade")
        .map(|a| {
            // Requirement token = name + optional extras/specifier; compare
            // on the bare package name only.
            let base = a
                .split(['=', '<', '>', '!', '~', '[', ' ', '\t'])
                .next()
                .unwrap_or(&a)
                .trim();
            if base == name {
                format!("{name}=={v}")
            } else {
                a
            }
        })
        .collect()
}

pub(crate) fn candidate_mlstack_homes(preferred_home: &str) -> Vec<String> {
    let mut homes = Vec::new();
    push_unique_env_path(&mut homes, preferred_home);

    if let Ok(value) = std::env::var("MLSTACK_USER_HOME") {
        push_unique_env_path(&mut homes, &value);
    }
    if let Ok(value) = std::env::var("HOME") {
        push_unique_env_path(&mut homes, &value);
    }

    for key in ["SUDO_USER", "USER", "LOGNAME"] {
        if let Ok(user_name) = std::env::var(key) {
            if let Some(home) = user_home_from_passwd(&user_name) {
                push_unique_env_path(&mut homes, &home);
            }
        }
    }

    for home in passwd_homes_with_mlstack() {
        push_unique_env_path(&mut homes, &home);
    }

    homes
}

fn resolve_mlstack_user_home() -> String {
    crate::platform::environment::resolve_user_home().to_string_lossy().into_owned()
}

fn mlstack_mpi_compat_dirs(user_home: &str) -> Vec<String> {
    let mut dirs = Vec::new();
    {
        let mlstack_dir = Path::new(user_home).join(".mlstack");

        let primary = mlstack_dir.join("libmpi-compat");
        if primary.is_dir() {
            dirs.push(primary.to_string_lossy().to_string());
        }

        if let Ok(entries) = fs::read_dir(&mlstack_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
                    continue;
                };
                if name.starts_with("libmpi-compat-user-") {
                    dirs.push(path.to_string_lossy().to_string());
                }
            }
        }
    }

    dirs.sort();
    dirs.dedup();
    dirs
}

fn build_verification_ld_library_path(user_home: &str, rocm_prefix: &str) -> String {
    let mut paths: Vec<String> = Vec::new();

    for compat_dir in mlstack_mpi_compat_dirs(user_home) {
        push_unique_env_path(&mut paths, &compat_dir);
    }

    for rocm_path in [
        PathBuf::from(&rocm_prefix).join("lib"),
        PathBuf::from(&rocm_prefix).join("lib64"),
        PathBuf::from(&rocm_prefix).join("hip/lib"),
        PathBuf::from(&rocm_prefix).join("opencl/lib"),
    ] {
        if rocm_path.exists() {
            push_unique_env_path(&mut paths, &rocm_path.to_string_lossy());
        }
    }

    if let Ok(existing) = std::env::var("LD_LIBRARY_PATH") {
        for part in existing.split(':') {
            push_unique_env_path(&mut paths, part);
        }
    }

    paths.join(":")
}

#[cfg(test)]
fn python_has_expected_prefix(program: &str, expected_env: &std::path::Path) -> bool {
    let Some(expected_prefix) = std::fs::canonicalize(expected_env).ok() else {
        return false;
    };
    let candidate = std::path::Path::new(program);
    let Some(candidate_parent) = candidate.parent().and_then(|parent| std::fs::canonicalize(parent).ok()) else {
        return false;
    };
    if !candidate.is_file() || !candidate_parent.starts_with(&expected_prefix) {
        return false;
    }
    let mut probe = Command::new(program);
    probe
        .args(["-I", "-c", "import os,sys; print(os.path.realpath(sys.prefix))"])
        .env_clear()
        .env("HOME", resolve_mlstack_user_home())
        .env("PATH", "/usr/bin:/bin");
    let Some(output) = crate::proc_util::run_command_timeout(
        &mut probe,
        "validate verification interpreter environment",
        std::time::Duration::from_secs(5),
    ) else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let Ok(prefix) = String::from_utf8(output.stdout) else {
        return false;
    };
    std::fs::canonicalize(prefix.trim()).ok().as_ref() == Some(&expected_prefix)
}

const GPU_VISIBILITY_KEYS: [&str; 3] = [
    "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
];

fn raw_gpu_visibility_with(
    shared: &HashMap<String, String>,
    process: impl Fn(&str) -> Option<String>,
) -> [(&'static str, Option<String>); 3] {
    let masks = GPU_VISIBILITY_KEYS.map(|name| (name, process(name)));
    if masks.iter().all(|(_, value)| value.is_none()) {
        GPU_VISIBILITY_KEYS.map(|name| (name, shared.get(name).cloned()))
    } else {
        masks
    }
}

fn gpu_visibility_with(
    shared: &HashMap<String, String>,
    process: impl Fn(&str) -> Option<String>,
) -> [(&'static str, Option<String>); 3] {
    let mut masks = raw_gpu_visibility_with(shared, process);
    // HIP and CUDA are aliases. Keep the effective one without treating
    // CUDA as a second relative filter. Keep explicit empty values intact.
    match crate::gpu::effective_hip_mask(masks[1].1.as_deref(), masks[2].1.as_deref()) {
        Some(("HIP_VISIBLE_DEVICES", _)) => masks[2].1 = None,
        Some(("CUDA_VISIBLE_DEVICES", _)) => masks[1].1 = None,
        _ => {}
    }
    masks
}

fn selected_gpu_visibility(shared: &HashMap<String, String>) -> [(&'static str, Option<String>); 3] {
    gpu_visibility_with(shared, |name| std::env::var(name).ok())
}

/// Resolve the same device set the llama launcher will expose. A mixed-host
/// subset is allowed to use the public gfx1100/gfx1101 archive only when it
/// can be durably pinned by a canonical UUID-only ROCr mask. Relative HIP and
/// CUDA subset selection cannot be safely persisted here because narrowing the
/// ROCr layer would change their relative ordinals.
fn resolve_native_llama_selection(
    exports: &HashMap<String, String>,
) -> Result<(String, Vec<Option<String>>, Option<String>)> {
    // Keep the ROCr GPU-agent inventory (including integrated adapters) while
    // resolving relative HIP ordinals. The selected installer set below still
    // refuses an iGPU; its slot must nevertheless be counted when resolving a
    // numeric relative mask on a host that has not applied a ROCr filter.
    let detected = crate::gpu::detect_amd_gpus();
    let mut process_environment = HashMap::new();
    for key in GPU_VISIBILITY_KEYS.into_iter().chain(["GPU_ARCH"]) {
        if let Ok(value) = std::env::var(key) {
            process_environment.insert(key.into(), value);
        }
    }
    resolve_native_llama_selection_from_inventory_with_process_environment(
        exports,
        &detected,
        &process_environment,
    )
}

fn resolve_native_llama_selection_from_inventory(
    exports: &HashMap<String, String>,
    detected: &[crate::gpu::AmdGpu],
) -> Result<(String, Vec<Option<String>>, Option<String>)> {
    resolve_native_llama_selection_from_inventory_with_process_environment(
        exports,
        detected,
        &HashMap::new(),
    )
}

fn resolve_native_llama_selection_from_inventory_with_process_environment(
    exports: &HashMap<String, String>,
    detected: &[crate::gpu::AmdGpu],
    process_environment: &HashMap<String, String>,
) -> Result<(String, Vec<Option<String>>, Option<String>)> {
    // Match the launcher exactly: if *any* visibility key is inherited by the
    // invoking process, it sources the managed env but then restores every
    // originally-set key and unsets the others. Do not merge per-key, which
    // can preserve a stale managed mask the launcher will actually discard.
    let visibility = gpu_visibility_with(exports, |name| process_environment.get(name).cloned());
    let rocr = visibility[0].1.as_deref();
    let hip = visibility[1].1.as_deref();
    let cuda = visibility[2].1.as_deref();
    if rocr.is_none()
        && hip.is_none()
        && cuda.is_none()
        && detected.iter().any(|gpu| gpu.is_integrated)
    {
        anyhow::bail!(
            "llama.cpp has no effective GPU visibility mask and the HIP runtime could expose an integrated AMD GPU; refresh the managed GPU masks or explicitly select the discrete devices"
        );
    }
    let selected = crate::gpu::resolve_selected_amd_gpus(&detected, rocr, hip, cuda)
        .map_err(|reason| anyhow::anyhow!("cannot resolve llama.cpp GPU visibility: {reason}"))?;
    if selected.iter().any(|gpu| gpu.is_integrated) {
        anyhow::bail!(
            "llama.cpp GPU visibility selects an integrated AMD GPU; select only discrete GPUs before installing"
        );
    }

    let selected_arches: Vec<Option<String>> = selected
        .iter()
        .map(|gpu| gpu.gfx_arch.clone())
        .collect();
    if let Some((index, _)) = selected_arches.iter().enumerate().find(|(_, arch)| arch.is_none()) {
        anyhow::bail!(
            "llama.cpp selected dGPU at inventory position {index} has no verified gfx architecture; refusing to choose a prebuilt or source target"
        );
    }

    // The context map usually contains a persisted, auto-detected GPU_ARCH.
    // A process-scoped value is the operator's explicit override and takes
    // precedence, but a persisted default is still accepted only when it
    // matches the physical default or one of the selected adapters below.
    let configured_arch = if process_environment
        .get("GPU_ARCH")
        .filter(|value| !value.trim().is_empty())
        .is_some()
    {
        Some(require_install_gpu_arch(process_environment, "llama.cpp")?)
    } else if exports
        .get("GPU_ARCH")
        .is_some_and(|value| !value.trim().is_empty())
    {
        Some(require_install_gpu_arch(exports, "llama.cpp")?)
    } else {
        None
    };
    let mut detected_discrete: Vec<_> = detected
        .iter()
        .filter(|gpu| !gpu.is_integrated)
        .collect();
    // Match the established no-mask/default architecture policy: PCI order,
    // not the unspecified order of sysfs or ROCr enrichment.
    detected_discrete.sort_by(|left, right| left.pci_slot.cmp(&right.pci_slot));
    let detected_primary = detected_discrete
        .iter()
        .find_map(|gpu| gpu.gfx_arch.as_deref());
    let selected_primary = selected_arches.first().and_then(Option::as_ref);
    let gpu_arch = match (configured_arch, selected_primary) {
        (Some(configured), Some(_selected))
            if selected_arches
                .iter()
                .flatten()
                .any(|arch| arch.eq_ignore_ascii_case(&configured)) => configured,
        (Some(configured), Some(selected))
            if detected_primary.is_some_and(|primary| configured.eq_ignore_ascii_case(primary)) =>
        {
            // A configured target matching the normal autodetected primary
            // may be stale when the operator masks that adapter out. In that
            // case, use the first verified selected adapter instead.
            selected.clone()
        }
        (Some(configured), Some(_)) => anyhow::bail!(
            "llama.cpp GPU_ARCH {configured} is neither present in the effective ROCr/HIP/CUDA-selected dGPU set nor the detected default primary; refusing to override physical device visibility"
        ),
        (None, Some(selected)) => selected.clone(),
        (Some(configured), None) => configured,
        (None, None) => {
            // Explicit build targets remain usable for cross-compilation on a
            // host with no AMD dGPU. They cannot make a public GPU prebuilt
            // eligible because the selected inventory is empty.
            require_install_gpu_arch(exports, "llama.cpp")?
        }
    };

    let selected_ids: Vec<_> = selected
        .iter()
        .map(|gpu| (gpu.uuid.clone(), gpu.runtime_gpu_ordinal))
        .collect();
    let unselected_discrete = detected.iter().filter(|gpu| !gpu.is_integrated).any(|gpu| {
        !selected_ids.contains(&(gpu.uuid.clone(), gpu.runtime_gpu_ordinal))
    });
    // The stack promises that iGPUs never reach Rusty Llama. Even if all
    // discrete cards are covered, runtime overrides can discard the managed
    // ROCr mask, so APU hosts need a durable UUID-only upper bound as well.
    let has_integrated_gpu = detected.iter().any(|gpu| gpu.is_integrated);
    let has_unselected_public_unsupported = detected.iter().filter(|gpu| !gpu.is_integrated).any(|gpu| {
        !selected_ids.contains(&(gpu.uuid.clone(), gpu.runtime_gpu_ordinal))
            && !matches!(gpu.gfx_arch.as_deref(), Some("gfx1100" | "gfx1101"))
    });
    let source_channel = exports
        .get("ROCM_CHANNEL")
        .map(|channel| channel.trim())
        .filter(|channel| !channel.is_empty())
        .unwrap_or("latest");
    let full_inventory_arches: Vec<_> = detected
        .iter()
        .filter(|gpu| !gpu.is_integrated)
        .map(|gpu| gpu.gfx_arch.as_deref())
        .collect();
    let selected_source_arches: Vec<_> = selected_arches.iter().map(Option::as_deref).collect();
    let source_can_select = crate::installers::components::llama_cpp::source_build_inventory_target_error(
        &gpu_arch,
        source_channel,
        &selected_source_arches,
    )
    .is_none();
    let source_build_covers_full_inventory = source_can_select
        && crate::installers::components::llama_cpp::source_build_inventory_target_error(
            &gpu_arch,
            source_channel,
            &full_inventory_arches,
        )
        .is_none();
    let public_can_select = cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && !selected_arches.is_empty()
        && selected_arches
            .iter()
            .all(|arch| matches!(arch.as_deref(), Some("gfx1100" | "gfx1101")));
    // Preserve a subset only when a viable installer route could activate a
    // candidate whose code objects do not cover a later widened launch. Source
    // coverage is based on its channel's actual target union; do not demand a
    // UUID-only pin when source cannot build the selected card at all (for
    // example gfx1100 on legacy), or when all gfx1030 cards are covered.
    let needs_durable_visibility = has_integrated_gpu
        || (unselected_discrete
            && ((public_can_select && has_unselected_public_unsupported)
                || (source_can_select && !source_build_covers_full_inventory)));
    let verified_rocr_mask = if needs_durable_visibility {
        // The effective HIP resolver ignores its losing alias. The guarded
        // launcher checks both raw inherited aliases, so validate both here
        // using the very same all-or-nothing source of masks.
        let raw = raw_gpu_visibility_with(exports, |name| process_environment.get(name).cloned());
        let hip = raw[1].1.as_deref();
        let cuda = raw[2].1.as_deref();
        let canonical = if selected.iter().all(|gpu| gpu.uuid.is_some()) {
            crate::gpu::runtime_device_mask(&selected).ok()
        } else {
            None
        };
        let aliases_are_neutral = |alias: Option<&str>| {
            alias.is_none_or(|value| canonical.as_deref() == Some(value))
        };
        let can_pin = canonical.as_deref().is_some_and(|mask| {
            rocr == Some(mask) && aliases_are_neutral(hip) && aliases_are_neutral(cuda)
        });
        if !can_pin
            && !has_integrated_gpu
            && (source_build_covers_full_inventory
                || (public_can_select && !has_unselected_public_unsupported))
        {
            // Keep only install routes whose exact targets cover every dGPU.
            // Both route checks consume this coverage set, so an unavailable
            // full-coverage prebuilt cannot fall back to a narrower source build.
            return Ok((
                gpu_arch,
                full_inventory_arches
                    .iter()
                    .map(|arch| arch.map(str::to_owned))
                    .collect(),
                None,
            ));
        }
        if selected.is_empty() || selected.iter().any(|gpu| gpu.uuid.is_none()) {
            anyhow::bail!(
                "cannot durably restrict the llama.cpp generation: every selected dGPU must have a verified stable GPU UUID"
            );
        }
        let mask = crate::gpu::runtime_device_mask(&selected)
            .map_err(|err| anyhow::anyhow!("cannot create verified llama.cpp UUID visibility mask: {err}"))?;
        if rocr != Some(mask.as_str()) {
            anyhow::bail!(
                "this masked llama.cpp install requires an explicit ROCR_VISIBLE_DEVICES UUID selection exactly matching the canonical selected UUID set {mask}"
            );
        }
        if hip.is_some_and(|value| value != mask) || cuda.is_some_and(|value| value != mask) {
            anyhow::bail!(
                "this llama.cpp install requires HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES, when set, to match the canonical ROCr UUID set {mask}; relative aliases cannot safely be persisted"
            );
        }
        Some(mask)
    } else {
        None
    };

    Ok((gpu_arch, selected_arches, verified_rocr_mask))
}

fn run_verification_command(
    step: &VerificationCommand,
    sender: &Sender<InstallerEvent>,
    user_home: &str,
    env_exports: &HashMap<String, String>,
    runtime: &ActiveRocmRuntime,
) -> Result<(bool, Vec<String>)> {
    let user_name = std::env::var("USER").unwrap_or_else(|_| "user".into());
    let rocm_prefix = runtime.prefix.as_str();

    let scoped_env = match std::env::var("MLSTACK_ENV_NAME") {
        Ok(name) => {
            let name = crate::platform::environment::validated_named_env_name(&name)
                .ok_or_else(|| anyhow::anyhow!("invalid MLSTACK_ENV_NAME; refusing unscoped verification"))?;
            Some(
                crate::platform::environment::managed_named_env_python(name)
                    .ok_or_else(|| anyhow::anyhow!("MLSTACK_ENV_NAME does not resolve to a valid managed venv"))?
                    .0,
            )
        }
        Err(_) => None,
    };
    let program = if step.target_id == "rocm" {
        runtime.rocminfo()?
    } else {
        PathBuf::from(&step.program)
    };
    let mut command = Command::new(program);
    command.env("PATH", safe_rocm_path_for(&std::env::var("PATH").unwrap_or_default(), rocm_prefix))
        .env("ROCM_VERSION", runtime.actual_version.as_deref().unwrap_or_default());
    if !step.modules.is_empty() {
        let verified = crate::platform::environment::managed_venv_dir_for_python(Path::new(&step.program))
            .context("verification interpreter is not an isolated managed environment")?;
        if scoped_env.as_ref().is_some_and(|expected| *expected != verified) {
            anyhow::bail!("verification interpreter does not belong to the selected managed environment");
        }
        command.arg("-I").env_remove("PYTHONPATH").env_remove("PYTHONHOME");
    }
    command.args(&step.args);

    let verification_ld = build_verification_ld_library_path(user_home, rocm_prefix);
    if !verification_ld.is_empty() {
        command.env("LD_LIBRARY_PATH", verification_ld);
    }

    if step.target_id == "onnx" {
        if let Some(lib) = detect_onnx_rocm_provider(&step.program) {
            command.env("ORT_ROCM_EP_PROVIDER_PATH", lib);
        }
    }

    let selected_python = if !step.modules.is_empty() {
        step.program.clone()
    } else {
        resolve_python_bin()
    };
    let gpu_arch = env_exports
        .get("GPU_ARCH")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .or_else(detect_gpu_arch)
        .unwrap_or_default();
    let py_rocm_arch = env_exports
        .get("PYTORCH_ROCM_ARCH")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| gpu_arch.clone());
    let mut gpu_archs = env_exports
        .get("GPU_ARCHS")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| gpu_arch.clone());
    if step.target_id == "aiter" {
        gpu_archs = py_rocm_arch
            .split(';')
            .next()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| gpu_arch.clone());
    }
    let masks = selected_gpu_visibility(env_exports);
    let hsa_override = env_exports
        .get("HSA_OVERRIDE_GFX_VERSION")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());

    command
        .env("HOME", &user_home)
        .env("USER", &user_name)
        .env("LOGNAME", &user_name)
        .env("MLSTACK_USER_HOME", &user_home)
        .env("MLSTACK_PYTHON_BIN", &selected_python)
        .env("UV_PYTHON", &selected_python)
        .env("PYTHONWARNINGS", "ignore")
        .env("PYTHONUNBUFFERED", "1")
        .env("ROCM_HOME", &rocm_prefix)
        .env("ROCM_PATH", &rocm_prefix)
        .env("HIP_PATH", &rocm_prefix)
        .env("GPU_ARCH", &gpu_arch)
        .env("PYTORCH_ROCM_ARCH", &py_rocm_arch)
        .env("GPU_ARCHS", &gpu_archs)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    for (name, value) in masks {
        if let Some(value) = value {
            command.env(name, value);
        } else {
            command.env_remove(name);
        }
    }
    if let Some(value) = hsa_override {
        command.env("HSA_OVERRIDE_GFX_VERSION", value);
    }
    strip_hsa_override_for_therock(&mut command, runtime);
    if step.target_id == "aiter" {
        let aiter_jit_dir = PathBuf::from(&user_home)
            .join(".mlstack")
            .join("aiter")
            .join("jit");
        let _ = fs::create_dir_all(&aiter_jit_dir);
        command.env("AITER_JIT_DIR", aiter_jit_dir);
    }

    if step.target_id == "mpi4py" {
        // Verification imports should avoid GPU-aware OpenMPI accelerator paths that can segfault.
        command
            .env("OMPI_MCA_btl", "^smcuda")
            .env("OMPI_MCA_opal_cuda_support", "0")
            .env("OMPI_MCA_opal_accelerator_rocm_enable", "0");
    }

    let output = if step.target_id == "onnx" {
        crate::proc_util::run_command_timeout(
            &mut command, "ONNX MIGraphX inference verification", std::time::Duration::from_secs(135),
        ).context("ONNX MIGraphX inference verification exceeded its deadline or could not run")?
    } else {
        command.output().with_context(|| format!("Failed to run verification for {}", step.label))?
    };

    let mut captured_output = Vec::new();
    const MAX_CAPTURED_OUTPUT_LINES: usize = 24;

    let stdout = String::from_utf8_lossy(&output.stdout);
    for raw in stdout.replace('\r', "\n").lines() {
        let clean_line = sanitize_output_line(raw);
        if should_suppress_verification_line(&clean_line, &step.target_id) {
            continue;
        }
        if !clean_line.trim().is_empty() && captured_output.len() < MAX_CAPTURED_OUTPUT_LINES {
            let line = format!("{}: {}", step.label, clean_line);
            let _ = sender.send(InstallerEvent::Log(line.clone(), false));
            captured_output.push(clean_line);
        }
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    for raw in stderr.replace('\r', "\n").lines() {
        let clean_line = sanitize_output_line(raw);
        if should_suppress_verification_line(&clean_line, &step.target_id) {
            continue;
        }
        if !clean_line.trim().is_empty() && captured_output.len() < MAX_CAPTURED_OUTPUT_LINES {
            let line = format!("{}: {}", step.label, clean_line);
            let _ = sender.send(InstallerEvent::Log(line.clone(), false));
            captured_output.push(clean_line);
        }
    }

    if output.status.success() && captured_output.len() == MAX_CAPTURED_OUTPUT_LINES {
        captured_output.push("Output truncated".to_string());
    }

    Ok((output.status.success(), captured_output))
}

// ===========================================================================
// Dependency-aware component sorting (VAL-INSTALL-049)
// ===========================================================================

/// Sort installer components in topological order so dependencies are
/// installed before dependents. Verification and performance components
/// maintain their original relative order at the end.
///
/// # Validation Assertions
///
/// - **VAL-INSTALL-048**: Dependency graph is acyclic
/// - **VAL-INSTALL-049**: installer.rs respects dependency ordering
fn sort_components_by_dependencies(components: Vec<Component>) -> Vec<Component> {
    use crate::installers::components::topological_sort;

    // Separate installer components from verification/performance components
    let mut installer_comps: Vec<Component> = Vec::new();
    let mut other_comps: Vec<Component> = Vec::new();

    for comp in components {
        if comp.category == Category::Maintenance || comp.category == Category::Performance {
            other_comps.push(comp);
        } else {
            installer_comps.push(comp);
        }
    }

    // Get IDs for topological sort
    let ids: Vec<String> = installer_comps.iter().map(|c| c.id.clone()).collect();

    match topological_sort(&ids) {
        Ok(sorted_ids) => {
            // Reorder installer_comps to match sorted IDs
            let mut reordered = Vec::with_capacity(installer_comps.len());
            for id in &sorted_ids {
                if let Some(pos) = installer_comps.iter().position(|c| c.id == *id) {
                    reordered.push(installer_comps.remove(pos));
                }
            }
            // Append any remaining (shouldn't happen if topological_sort is correct)
            reordered.extend(installer_comps);

            // Append verification/performance components at the end
            reordered.extend(other_comps);
            reordered
        }
        Err(_) => {
            // If topological sort fails (cycle), keep original order
            // but still append other components at the end
            installer_comps.extend(other_comps);
            installer_comps
        }
    }
}

// ===========================================================================
// Native Rust installer dispatch (VAL-INSTALL-031, VAL-INSTALL-032)
// ===========================================================================

/// Context for native installer execution. Groups related parameters
/// to keep function signatures under clippy's 7-argument threshold.
struct NativeInstallerContext<'a> {
    sudo_password: Option<String>,
    batch_mode: bool,
    install_method: &'a str,
    sender: &'a Sender<InstallerEvent>,
    user_home: &'a str,
    env_exports: &'a HashMap<String, String>,
    /// vLLM source-build supply-chain gate (version lag + min age), from config.
    vllm_version_lag: u32,
    vllm_version_min_age_days: u32,
    /// Exact manifest target for update-driven installs, when provided.
    target_version: Option<String>,
    /// Exact interpreter validated/selected for this install invocation.
    python_bin: &'a str,
    rocm_runtime: &'a std::cell::OnceCell<ActiveRocmRuntime>,
}

impl NativeInstallerContext<'_> {
    fn rocm_runtime(&self) -> &ActiveRocmRuntime {
        self.rocm_runtime.get_or_init(|| resolve_active_rocm_runtime(self.user_home, self.env_exports))
    }
}

// ---------------------------------------------------------------------------
// Command execution primitives (VAL-INSTALL-031)
// ---------------------------------------------------------------------------

/// A command that can be executed natively without bash.
///
/// This enum wraps the different command types produced by installer modules
/// (`ShellCommand`, `PipCommand`, `SystemCommand`, `PackageCommand`) into a
/// single type for uniform execution.
enum NativeCommand {
    /// A shell command (program + args + env vars + optional working dir).
    Shell {
        program: String,
        args: Vec<String>,
        env: Vec<(String, String)>,
        working_dir: Option<PathBuf>,
    },
    /// A pip/uv install command (program + args, no extra env).
    Pip { program: String, args: Vec<String> },
    /// A system package command (program + args, no extra env).
    System { program: String, args: Vec<String> },
    /// A package manager command (program + args, may already include sudo).
    Package { program: String, args: Vec<String> },
}

impl NativeCommand {
    /// Create a NativeCommand from any type that exposes `program`, `args`, and `env` fields.
    /// This works with all component-specific ShellCommand types since they all share
    /// the same field layout: `program: String`, `args: Vec<String>`, `env: Vec<(String, String)>`.
    fn from_shell_cmd(program: &str, args: &[String], env: &[(String, String)]) -> Self {
        NativeCommand::Shell {
            program: program.to_string(),
            args: args.to_vec(),
            env: env.to_vec(),
            working_dir: None,
        }
    }

    /// Create a NativeCommand from a ShellCommand that has a working_dir.
    fn from_shell_cmd_with_dir(
        program: &str,
        args: &[String],
        env: &[(String, String)],
        working_dir: Option<PathBuf>,
    ) -> Self {
        NativeCommand::Shell {
            program: program.to_string(),
            args: args.to_vec(),
            env: env.to_vec(),
            working_dir,
        }
    }
}

/// Execute a native command, streaming output to the event sender.
///
/// This function:
/// - Converts the command to `std::process::Command`
/// - Wraps with `sudo -S -p ''` when `sudo_pw` is `Some` and the command
///   does not already include sudo (VAL-INSTALL-033)
/// - Injects environment variables from the command struct (VAL-INSTALL-034)
/// - Spawns the process and streams stdout/stderr line-by-line as
///   `InstallerEvent::Log` (VAL-INSTALL-035)
/// - Checks exit status and returns `Err` on non-zero (VAL-INSTALL-036)
///
/// # Validation Assertions
/// Check if command output indicates a package is already up to date.
///
/// yay/pacman output patterns that should be treated as success even with
/// non-zero exit codes:
/// - `warning: <pkg> is up to date -- skipping`
/// - `there is nothing to do`
/// - `already installed`
fn is_up_to_date_output(output: &str) -> bool {
    let lower = output.to_lowercase();
    lower.contains("up to date -- skipping")
        || lower.contains("up to date, skipping")
        || lower.contains("up to date -- reinstalling")
        || lower.contains("there is nothing to do")
        || lower.contains("already installed")
        || (lower.contains("warning:") && lower.contains("up to date"))
}

/// Prepend `/opt/rocm/bin` and `/opt/rocm/hip/bin` to `inherited` (de-duplicated).
///
/// `rocm-sdk-core` (pip) installs `rocminfo`/`hipcc`/`hipconfig`/`rocm-smi`
/// shims into the venv `bin/`; these are frequently non-functional and, because
/// the venv `bin/` precedes `/opt/rocm/bin` on PATH, they shadow the working
/// `/opt/rocm/bin` binaries. Tools that resolve these via PATH — e.g. aiter's
/// `chip_info._detect_native` (rocminfo) during JIT — then fail. This restores
/// correct resolution.
///
/// Returns the inherited `PATH` unchanged when `/opt/rocm/bin` is absent (no
/// system ROCm install to prefer).
#[cfg(test)]
fn safe_rocm_path(inherited: &str) -> String {
    let user_home = std::env::var("MLSTACK_USER_HOME")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_default();
    let env_exports = HashMap::new();
    let prefix = resolve_rocm_prefix(&user_home, &env_exports);
    safe_rocm_path_for(inherited, &prefix)
}

fn safe_rocm_path_for_command(inherited: &str, prefix: &str, privileged: bool) -> Option<String> {
    if privileged {
        return None;
    }
    let bin = Path::new(prefix).join("bin");
    if !bin.is_dir() || bin == Path::new("/usr/bin") || bin == Path::new("/bin") {
        return Some(inherited.to_string());
    }
    let bins = [bin.to_string_lossy().to_string(), Path::new(prefix).join("hip/bin").to_string_lossy().to_string()];
    let mut parts = bins.to_vec();
    for entry in inherited.split(':') {
        if !entry.is_empty() && !bins.iter().any(|b| b == entry) {
            parts.push(entry.to_string());
        }
    }
    Some(parts.join(":"))
}

fn safe_rocm_path_for(inherited: &str, prefix: &str) -> String {
    safe_rocm_path_for_command(inherited, prefix, false).unwrap_or_else(|| inherited.to_string())
}

///
/// - **VAL-INSTALL-031**: No `Command::new("bash")` for native components
/// - **VAL-INSTALL-033**: sudo behavior preserved
/// - **VAL-INSTALL-034**: Environment variable injection preserved
/// - **VAL-INSTALL-035**: InstallerEvent progress reporting preserved
fn execute_native_command(
    cmd: &NativeCommand,
    sudo_pw: Option<&str>,
    sender: &Sender<InstallerEvent>,
    component_name: &str,
) -> Result<()> {
    let (program, args, envs, working_dir) = match cmd {
        NativeCommand::Shell {
            program,
            args,
            env,
            working_dir,
        } => (
            program.clone(),
            args.clone(),
            env.clone(),
            working_dir.clone(),
        ),
        NativeCommand::Pip { program, args } => (program.clone(), args.clone(), vec![], None),
        NativeCommand::System { program, args } => (program.clone(), args.clone(), vec![], None),
        NativeCommand::Package { program, args } => (program.clone(), args.clone(), vec![], None),
    };

    // ── No-CUDA chokepoint (hard-prime tenet) ──────────────────────────
    // Reject ANY explicit nvidia/cuda runtime package or CUDA wheel URL from
    // being pip-installed by ANY component, regardless of command type (covers
    // NativeCommand::Pip AND NativeCommand::Shell `python3 -m pip install …`).
    // Permits torch/triton (core, ROCm-managed, from the ROCm index) but
    // rejects nvidia-*/cuda*/cudnn/cublas/.../cupy-cuda* and +cuXXX wheels.
    // Per-component `--no-deps` + requirements filtering handle the transitive
    // case; this is the universal, unbypassable explicit-package guard.
    let invokes_pip = program == "uv"
        || program.ends_with("pip")
        || program.ends_with("pip3")
        || args.iter().any(|a| a == "pip");
    let is_install = args.iter().any(|a| a == "install");
    if invokes_pip && is_install {
        let mut skip_next = false;
        for a in &args {
            if skip_next {
                // The argument following -r/--requirement/-c/--constraint is a
                // requirements/constraint FILENAME, not a package — never block
                // it (a file named `cuda.txt` is not a CUDA package).
                skip_next = false;
                continue;
            }
            if a == "-r" || a == "--requirement" || a == "-c" || a == "--constraint" {
                skip_next = true;
                continue;
            }
            if a.starts_with('-') || a == "install" || a == "." || a == "-e" || a.is_empty() {
                continue;
            }
            if crate::installers::common::nvidia_blocklist::is_nvidia_cuda_runtime_package(a) {
                let _ = sender.send(InstallerEvent::Log(
                    format!("[native] BLOCKED nvidia/cuda package in {component_name}: {a}"),
                    true,
                ));
                anyhow::bail!(
                    "NVIDIA/CUDA contamination blocked: component '{component_name}' attempted \
                     to pip install '{a}' — violates the No-CUDA hard-prime tenet"
                );
            }
            if a.starts_with("http")
                && crate::installers::common::nvidia_blocklist::is_cuda_wheel_url(a)
            {
                let _ = sender.send(InstallerEvent::Log(
                    format!("[native] BLOCKED cuda wheel URL in {component_name}: {a}"),
                    true,
                ));
                anyhow::bail!("NVIDIA/CUDA wheel URL blocked in {component_name}: {a}");
            }
        }
    }

    // Build the std::process::Command, wrapping with sudo if needed.
    // Package commands may already include "sudo" as the program.
    let already_sudo = program == "sudo";
    let mut command = if let Some(_pw) = sudo_pw {
        if already_sudo {
            // The password is written to stdin below, so sudo must be told to
            // read credentials from stdin (sudo's default is the controlling
            // terminal). Prepend only sudo's options: preserve any existing
            // sudo flags such as -E/-u/--preserve-env rather than ending option
            // parsing with an injected `--`.
            let mut c = Command::new(&program);
            c.args(already_sudo_password_args(&args));
            c
        } else {
            let mut c = Command::new("sudo");
            c.arg("-S").arg("-p").arg("").arg("--").arg(&program);
            c.args(&args);
            // Log that we're using sudo
            let _ = sender.send(InstallerEvent::Log(
                format!("[native] Running with sudo: {} {}", program, args.join(" ")),
                false,
            ));
            c
        }
    } else {
        let mut c = Command::new(&program);
        c.args(&args);
        c
    };

    // Inject environment variables (VAL-INSTALL-034). Do not override sudo's
    // secure PATH with a user-provided command environment.
    let privileged = sudo_pw.is_some() || already_sudo;
    for (key, value) in &envs {
        if privileged && key == "PATH" {
            continue;
        }
        command.env(key, value);
    }

    // Common command env already carries the cached verified prefix. Bare
    // package/system commands do not need to re-run hipcc or inherit SDK tools.
    if !privileged {
        if let Some((_, prefix)) = envs.iter().rev().find(|(key, _)| key == "ROCM_PATH") {
            let inherited = envs.iter().rev().find(|(key, _)| key == "PATH")
                .map(|(_, value)| value.clone())
                .unwrap_or_else(|| std::env::var("PATH").unwrap_or_default());
            command.env("PATH", safe_rocm_path_for(&inherited, prefix));
        }
    }

    if let Some((_, version)) = envs.iter().rev().find(|(key, _)| key == "ROCM_VERSION") {
        if crate::bootstrap::env_setup::rocm_version_is_therock(version) {
            command.env_remove("HSA_OVERRIDE_GFX_VERSION");
        }
    }

    // Set working directory if specified (e.g., for pip install -e .)
    if let Some(ref dir) = working_dir {
        command.current_dir(dir);
    }

    // Set up stdio for streaming
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Log the command being executed
    let cmd_str = if args.is_empty() {
        program.clone()
    } else {
        format!("{} {}", program, args.join(" "))
    };
    let _ = sender.send(InstallerEvent::Log(
        format!("[native] $ {}", cmd_str),
        false,
    ));

    let mut child = command.spawn().with_context(|| {
        let mut hint = String::new();
        // Provide actionable hints for common spawn failures
        if cmd_str.starts_with("sudo") {
            hint = " — ensure sudo is installed and you have the correct permissions".to_string();
        } else if cmd_str.starts_with("pip")
            || cmd_str.starts_with("uv")
            || cmd_str.starts_with("python")
        {
            hint = " — ensure Python/pip is installed and accessible".to_string();
        } else if cmd_str.starts_with("git") {
            hint = " — ensure git is installed".to_string();
        } else if cmd_str.starts_with("cmake") || cmd_str.starts_with("make") {
            hint = " — ensure build tools (cmake, make, gcc) are installed".to_string();
        } else if cmd_str.starts_with("rocminfo") || cmd_str.starts_with("rocm-smi") {
            hint = " — ensure ROCm is installed and /opt/rocm/bin is in PATH".to_string();
        }
        format!(
            "Failed to spawn command '{}' for {}.{}",
            cmd_str, component_name, hint
        )
    })?;

    // Write sudo password to stdin if needed, then close stdin
    // Always close stdin to signal to the child that no more input is coming
    if let Some(pw) = sudo_pw {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(pw.as_bytes());
            let _ = stdin.write_all(b"\n");
            let _ = stdin.flush();
            drop(stdin);
        }
    } else {
        // Close stdin even when no sudo password to prevent child from
        // blocking on stdin read
        drop(child.stdin.take());
    }

    // Stream stdout and stderr in separate threads (VAL-INSTALL-035)
    // Also capture combined output for up-to-date pattern detection.
    let sender_stdout = sender.clone();
    let stdout_stream = match child.stdout.take() {
        Some(s) => s,
        None => {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[ERROR] {} — failed to capture stdout from spawned process",
                    component_name
                ),
                false,
            ));
            bail!(
                "{} — failed to capture stdout from spawned process. \
                 This usually indicates a system resource issue.",
                component_name
            );
        }
    };
    let stdout_captured: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let stdout_captured_clone = stdout_captured.clone();
    let stdout_handle = thread::spawn(move || {
        let reader = BufReader::new(stdout_stream);
        for line in reader.lines() {
            match line {
                Ok(l) => {
                    let clean = strip_ansi_codes(&l);
                    if !clean.trim().is_empty() {
                        let _ = sender_stdout.send(InstallerEvent::Log(clean.clone(), false));
                        if let Ok(mut buf) = stdout_captured_clone.lock() {
                            buf.push_str(&clean);
                            buf.push('\n');
                        }
                    }
                }
                Err(_) => break,
            }
        }
    });

    let sender_stderr = sender.clone();
    let stderr_stream = match child.stderr.take() {
        Some(s) => s,
        None => {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[ERROR] {} — failed to capture stderr from spawned process",
                    component_name
                ),
                false,
            ));
            bail!(
                "{} — failed to capture stderr from spawned process. \
                 This usually indicates a system resource issue.",
                component_name
            );
        }
    };
    let stderr_captured: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let stderr_captured_clone = stderr_captured.clone();
    let stderr_handle = thread::spawn(move || {
        let reader = BufReader::new(stderr_stream);
        for line in reader.lines() {
            match line {
                Ok(l) => {
                    let clean = strip_ansi_codes(&l);
                    if !clean.trim().is_empty() {
                        let _ = sender_stderr.send(InstallerEvent::Log(clean.clone(), false));
                        if let Ok(mut buf) = stderr_captured_clone.lock() {
                            buf.push_str(&clean);
                            buf.push('\n');
                        }
                    }
                }
                Err(_) => break,
            }
        }
    });

    // Wait for completion
    let status = child.wait().with_context(|| {
        format!(
            "{} — command process wait failed. \
             The process may have been killed or the system is under heavy load.",
            component_name
        )
    })?;
    let _ = stdout_handle.join();
    let _ = stderr_handle.join();

    if !status.success() {
        // Check if the output indicates the package is already up to date.
        // yay/pacman may return non-zero exit codes for warnings like
        // "warning: rocminfo is up to date -- skipping" which should be
        // treated as success, not failure.
        let combined_output = {
            let stdout_buf = stdout_captured.lock().unwrap_or_else(|e| e.into_inner());
            let stderr_buf = stderr_captured.lock().unwrap_or_else(|e| e.into_inner());
            format!("{}{}", *stdout_buf, *stderr_buf)
        };

        if is_up_to_date_output(&combined_output) {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[native] {} — package already up to date, treating as success",
                    component_name
                ),
                false,
            ));
            return Ok(());
        }

        let code = status.code().unwrap_or(-1);
        let error_detail = match code {
            1 => "General error — check the command output above for details".to_string(),
            2 => "Misuse of shell builtins — check command arguments".to_string(),
            126 => "Command not executable — check file permissions".to_string(),
            127 => "Command not found — ensure the required tool is installed".to_string(),
            130 => "Process terminated by Ctrl+C (SIGINT)".to_string(),
            137 => "Process killed (SIGKILL) — possibly out of memory".to_string(),
            139 => "Segmentation fault — this is a bug in the invoked program".to_string(),
            n if n > 128 => format!(
                "Process terminated by signal {} — check system logs",
                n - 128
            ),
            _ => format!(
                "Command exited with code {} — check the output above for details",
                code
            ),
        };
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[ERROR] {} failed: {} (exit code {} at {})",
                component_name,
                error_detail,
                code,
                Local::now().format("%H:%M:%S")
            ),
            false,
        ));
        bail!(
            "{} failed: {} (exit code {})",
            component_name,
            error_detail,
            code
        );
    }

    Ok(())
}

/// Args to add after `sudo` when a pre-prefixed native command must consume the
/// installer-provided password from stdin. Existing sudo options remain intact.
fn already_sudo_password_args(args: &[String]) -> Vec<String> {
    let mut out = vec!["-S".into(), "-p".into(), "".into()];
    out.extend_from_slice(args);
    out
}

// ---------------------------------------------------------------------------
// Helper: build base env vars shared by all native installers
// ---------------------------------------------------------------------------

/// Build the common environment variables that all native installers receive.
///
/// These mirror the environment injected by `run_script()` to ensure
/// behavioral parity (VAL-INSTALL-034).
fn build_common_env(ctx: &NativeInstallerContext) -> Vec<(String, String)> {
    let mut env = Vec::new();

    // Core environment from .mlstack_env
    env.push(("HOME".into(), ctx.user_home.to_string()));
    if let Ok(user) = std::env::var("USER") {
        env.push(("USER".into(), user.clone()));
        env.push(("LOGNAME".into(), user));
    }
    env.push(("MLSTACK_USER_HOME".into(), ctx.user_home.to_string()));
    env.push((
        "MLSTACK_BATCH_MODE".into(),
        if ctx.batch_mode { "1" } else { "0" }.into(),
    ));
    env.push((
        "MLSTACK_INSTALL_METHOD".into(),
        ctx.install_method.to_string(),
    ));
    env.push(("INSTALL_METHOD".into(), ctx.install_method.to_string()));
    env.push(("RUSTY_STACK".into(), "true".into()));
    env.push(("MLSTACK_PYTHON_BIN".into(), ctx.python_bin.to_string()));
    env.push(("UV_PYTHON".into(), ctx.python_bin.to_string()));

    // Desired channel controls future installation. Runtime version/path describe
    // the SDK actually selected for this child; never advertise the desired
    // version when resolution fell back to a different native installation.
    let runtime = ctx.rocm_runtime();
    // Empty explicitly shadows an inherited selector when no runtime has yet
    // been installed; the desired selector remains available via channel.
    env.push(("ROCM_VERSION".into(), runtime.actual_version.clone().unwrap_or_default()));
    env.push(("ROCM_CHANNEL".into(), runtime.desired_channel.clone()));
    for key in &[
        "GPU_ARCH",
        "GPU_ARCHS",
        "PYTORCH_ROCM_ARCH",
        "PYTORCH_ROCM_DEVICE",
        "HSA_OVERRIDE_GFX_VERSION",
    ] {
        if let Some(value) = ctx.env_exports.get(*key) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                env.push((key.to_string(), trimmed.to_string()));
            }
        }
    }

    for (key, value) in selected_gpu_visibility(ctx.env_exports) {
        if let Some(value) = value {
            env.push((key.to_string(), value));
        }
    }

    // One active prefix is passed to every native component. Prefer an
    // installed channel-matched TheRock wheel SDK on Arch, then the generated
    // canonical environment, then the host detector.
    for key in ["ROCM_HOME", "ROCM_PATH", "HIP_PATH", "HIP_ROOT_DIR", "ROCM_ROOT"] {
        env.push((key.into(), runtime.prefix.clone()));
    }
    env.push(("HIPCC_BIN_DIR".into(), format!("{}/bin", runtime.prefix)));

    // Do not globally opt pip/uv out of PEP 668: managed installs target their
    // explicit venv interpreter and must not mutate the host Python.
    env.push(("PYTHONUNBUFFERED".into(), "1".into()));

    env
}

/// Bind the actual toolchain to the process doing native source code work.
fn native_rocm_build_env(ctx: &NativeInstallerContext, additions: &[(String, String)]) -> Result<Vec<(String, String)>> {
    let runtime = ctx.rocm_runtime();
    let compiler = Path::new(&runtime.prefix).join("bin/hipcc");
    if runtime.actual_version.is_none() || !compiler.is_file() {
        anyhow::bail!("A verified ROCm compiler is required at {} before building; install a complete ROCm SDK first", compiler.display());
    }
    let common = build_common_env(ctx);
    let mut env = common;
    for (key, value) in additions {
        if !matches!(key.as_str(), "ROCM_VERSION" | "ROCM_HOME" | "ROCM_PATH" | "HIP_PATH" | "HIP_ROOT_DIR" | "ROCM_ROOT" | "HIPCC_BIN_DIR") {
            env.retain(|(common_key, _)| common_key != key);
            env.push((key.clone(), value.clone()));
        }
    }
    let libs = build_verification_ld_library_path(ctx.user_home, &runtime.prefix);
    env.push(("LD_LIBRARY_PATH".into(), libs));
    env.push(("HIPCC".into(), compiler.to_string_lossy().into_owned()));
    let cmake_prefix = std::env::var("CMAKE_PREFIX_PATH").unwrap_or_default();
    env.push(("CMAKE_PREFIX_PATH".into(), if cmake_prefix.is_empty() { runtime.prefix.clone() }
        else { format!("{}:{cmake_prefix}", runtime.prefix) }));
    Ok(env)
}

/// One coherent view of desired ROCm policy and the runtime actually selected.
/// `actual_version` is absent when no version has been proven for `prefix`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveRocmRuntime {
    prefix: String,
    actual_version: Option<String>,
    desired_version: String,
    desired_channel: String,
    effective_channel: Option<String>,
}

impl ActiveRocmRuntime {
    fn rocminfo(&self) -> Result<PathBuf> {
        let executable = Path::new(&self.prefix).join("bin/rocminfo");
        if !executable.is_file() {
            anyhow::bail!("selected ROCm runtime has no rocminfo at {}", executable.display());
        }
        Ok(executable)
    }
}

fn version_at_rocm_prefix(prefix: &Path) -> Option<String> {
    [".info/version", "version"].iter()
        .filter_map(|name| fs::read_to_string(prefix.join(name)).ok())
        .find_map(|raw| {
            let release = raw.trim();
            let version = release.split_once('-').map_or(release, |(semver, _revision)| semver);
            let fields = version.split('.').collect::<Vec<_>>();
            (fields.len() == 3 && fields.iter().all(|part| part.parse::<u32>().is_ok()))
                .then(|| version.to_string())
        })
}

/// Resolve a verified wheel runtime first, then a native prefix paired with
/// version metadata from that exact prefix. Desired selectors remain separate
/// from actual runtime identity, so a fallback cannot masquerade as the target.
fn effective_rocm_selector(
    env_exports: &HashMap<String, String>,
) -> (String, String) {
    use crate::installers::components::rocm::RocmChannel;
    // A non-empty process value is authoritative over the named env file.
    // Channel selectors map to their concrete version; explicit version is
    // accepted as a selector when no channel is supplied at that priority.
    let process_channel = std::env::var("ROCM_CHANNEL").ok().filter(|v| !v.trim().is_empty());
    let process_version = std::env::var("ROCM_VERSION").ok().filter(|v| !v.trim().is_empty());
    let shared_channel = env_exports.get("ROCM_CHANNEL").cloned().filter(|v| !v.trim().is_empty());
    let shared_version = env_exports.get("ROCM_VERSION").cloned().filter(|v| !v.trim().is_empty());
    let (version, channel) = if let Some(value) = process_channel {
        let selected = RocmChannel::parse(&value).unwrap_or(RocmChannel::Latest);
        (selected.version().to_string(), selected.to_string())
    } else if let Some(value) = process_version {
        let selected = RocmChannel::for_version_to_channel(&value).unwrap_or(RocmChannel::Latest);
        (value.trim().to_string(), selected.to_string())
    } else if let Some(value) = shared_channel {
        let selected = RocmChannel::parse(&value).unwrap_or(RocmChannel::Latest);
        (selected.version().to_string(), selected.to_string())
    } else if let Some(value) = shared_version {
        let selected = RocmChannel::for_version_to_channel(&value).unwrap_or(RocmChannel::Latest);
        (value.trim().to_string(), selected.to_string())
    } else {
        (RocmChannel::Latest.version().to_string(), RocmChannel::Latest.to_string())
    };
    (version, channel)
}

fn resolve_active_rocm_runtime(
    user_home: &str,
    env_exports: &HashMap<String, String>,
) -> ActiveRocmRuntime {
    resolve_active_rocm_runtime_for(user_home, env_exports, None)
}

fn resolve_active_rocm_runtime_for(
    user_home: &str,
    env_exports: &HashMap<String, String>,
    channel: Option<crate::installers::components::rocm::RocmChannel>,
) -> ActiveRocmRuntime {
    use crate::installers::components::rocm::RocmChannel;
    let (desired_version, desired_channel) = channel
        .map(|exact| (exact.version().to_string(), exact.to_string()))
        .unwrap_or_else(|| effective_rocm_selector(env_exports));
    let wheel = crate::component_status::therock_sdk_functional(Path::new(user_home), &desired_version);
    if let Some(sdk) = wheel {
        return ActiveRocmRuntime {
            prefix: sdk.prefix.to_string_lossy().into_owned(),
            actual_version: Some(sdk.version.clone()),
            effective_channel: RocmChannel::for_version_to_channel(&sdk.version).map(|c| c.to_string()),
            desired_version,
            desired_channel,
        };
    }

    let home = Path::new(user_home);
    let managed_sdk_root = fs::canonicalize(home).unwrap_or_else(|_| home.to_path_buf()).join(".mlstack/rocm");
    let explicit_path = std::env::var("ROCM_PATH").ok().filter(|v| !v.trim().is_empty())
        .or_else(|| std::env::var("ROCM_HOME").ok().filter(|v| !v.trim().is_empty()))
        .or_else(|| env_exports.get("ROCM_PATH").cloned().filter(|v| !v.trim().is_empty()))
        .or_else(|| env_exports.get("ROCM_HOME").cloned().filter(|v| !v.trim().is_empty()))
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .and_then(|path| fs::canonicalize(path).ok())
        .filter(|path| path.is_dir() && !path.starts_with(&managed_sdk_root));
    if let Some(path) = explicit_path {
        let version = version_at_rocm_prefix(&path);
        let effective_channel = version
            .as_deref()
            .and_then(RocmChannel::for_version_to_channel)
            .map(|c| c.to_string());
        return ActiveRocmRuntime {
            prefix: path.to_string_lossy().into_owned(),
            actual_version: version,
            desired_version,
            desired_channel,
            effective_channel,
        };
    }

    // Do not take version from an unrelated rocminfo/rocm-smi on PATH:
    // their reported versions need not refer to this selected installation.
    #[cfg(unix)]
    if let Some(path) = crate::platform::linux::detect_rocm_path() {
        let path = fs::canonicalize(&path).unwrap_or(path);
        if path.starts_with(&managed_sdk_root) {
            return ActiveRocmRuntime {
                prefix: "/opt/rocm".to_string(), actual_version: None,
                desired_version, desired_channel, effective_channel: None,
            };
        }
        let version = version_at_rocm_prefix(&path);
        let effective_channel = version
            .as_deref()
            .and_then(RocmChannel::for_version_to_channel)
            .map(|c| c.to_string());
        return ActiveRocmRuntime {
            prefix: path.to_string_lossy().into_owned(),
            actual_version: version,
            desired_version,
            desired_channel,
            effective_channel,
        };
    }

    ActiveRocmRuntime {
        prefix: "/opt/rocm".to_string(), actual_version: None,
        desired_version, desired_channel, effective_channel: None,
    }
}

pub(crate) fn active_rocm_settings_for(user_home: &str) -> (String, String, String) {
    let exports = load_mlstack_env_exports(user_home);
    let active = resolve_active_rocm_runtime(user_home, &exports);
    (active.prefix, active.actual_version.unwrap_or_default(), active.desired_channel)
}

pub(crate) fn active_rocm_installed_for(user_home: &str) -> bool {
    let exports = load_mlstack_env_exports(user_home);
    let runtime = resolve_active_rocm_runtime(user_home, &exports);
    if runtime.actual_version.is_none() {
        return false;
    }
    // Verified TheRock compiler health suffices for installed inventory;
    // the explicit Verify action actually runs the selected rocminfo.
    let home = Path::new(user_home);
    let root = fs::canonicalize(home).unwrap_or_else(|_| home.to_path_buf()).join(".mlstack/rocm");
    if fs::canonicalize(&runtime.prefix).is_ok_and(|prefix| prefix.starts_with(root)) {
        return true;
    }
    let Ok(program) = runtime.rocminfo() else { return false };
    let mut command = Command::new(program);
    command.env("ROCM_PATH", &runtime.prefix).env("HIP_PATH", &runtime.prefix)
        .stdout(Stdio::null()).stderr(Stdio::null());
    crate::proc_util::run_command_timeout(&mut command, "probe native rocminfo", std::time::Duration::from_secs(3))
        .is_some_and(|output| output.status.success())
}

/// Resolve the active ROCm SDK path for compatibility call sites.
pub(crate) fn resolve_rocm_prefix(user_home: &str, env_exports: &HashMap<String, String>) -> String {
    resolve_active_rocm_runtime(user_home, env_exports).prefix
}

/// Keep machine/project settings from changing the destination of either uv
/// step. The explicit target is an unpublished venv; there is no reason to
/// allow fallback to ambient/system interpreters or target/prefix installs.
fn therock_uv_command(args: Vec<String>) -> NativeCommand {
    let mut isolated = Vec::new();
    for key in [
        "VIRTUAL_ENV", "CONDA_PREFIX", "UV_PYTHON", "UV_SYSTEM_PYTHON", "UV_TARGET",
        "UV_PREFIX", "UV_BREAK_SYSTEM_PACKAGES", "UV_VENV_CLEAR", "UV_VENV_ALLOW_EXISTING",
        "UV_VENV_SEED", "UV_CONFIG_FILE", "UV_WORKING_DIR", "UV_PROJECT",
        // AMD's repository is the sole source (including build requirements).
        "UV_DEFAULT_INDEX", "UV_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL",
        "UV_INDEX_STRATEGY", "UV_FIND_LINKS", "UV_NO_INDEX", "UV_INSECURE_HOST",
    ] {
        isolated.extend(["-u".to_string(), key.to_string()]);
    }
    isolated.extend(["uv".to_string(), "--no-config".to_string()]);
    isolated.extend(args);
    NativeCommand::Shell {
        program: "/usr/bin/env".into(),
        args: isolated,
        env: Vec::new(),
        working_dir: None,
    }
}

fn requires_native_therock_gpu_arch(
    channel: crate::installers::components::rocm::RocmChannel,
    is_arch: bool,
) -> bool {
    channel.is_therock()
        && !is_arch
        && channel != crate::installers::components::rocm::RocmChannel::Preview
}

// ---------------------------------------------------------------------------
// Git clone idempotency helper (fix-git-clone-idempotency)
// ---------------------------------------------------------------------------

/// Check if a directory exists and contains a `.git` subdirectory,
/// indicating it is an existing git repository.
///
/// Uses `symlink_metadata` instead of `is_dir()` to handle root-owned
/// directories that may not be readable by the current user under sudo.
fn is_existing_git_repo(target_dir: &str) -> bool {
    let path = Path::new(target_dir);
    // Use symlink_metadata which doesn't follow symlinks and works
    // even when the directory owner differs from the current user
    match std::fs::symlink_metadata(target_dir) {
        Ok(meta) if meta.is_dir() => {
            // Also use symlink_metadata for .git check to handle permission edge cases
            path.join(".git")
                .symlink_metadata()
                .map(|m| m.is_dir() || m.is_file())
                .unwrap_or(false)
        }
        _ => false,
    }
}

/// Clone a git repository, or pull updates if the directory already exists.
///
/// This function makes git clone idempotent:
/// - If `target_dir` does **not** exist (or has no `.git` subdirectory),
///   it runs `git clone <extra_args> <repo_url> <target_dir>`.
/// - If `target_dir` exists and contains a `.git` subdirectory, it runs
///   `git -C <target_dir> pull --ff-only` to update. If that fails, it
///   falls back to `git -C <target_dir> fetch --all` followed by
///   `git -C <target_dir> reset --hard origin/HEAD`.
///
/// All commands are executed via `execute_native_command()`.
/// Fix ownership of a directory tree that may have been created by root via sudo.
///
/// When `git_clone_or_pull` runs git operations with sudo, the resulting files
/// are owned by root. This prevents subsequent user-space builds from writing
/// to the directory. This function chowns the tree back to the real user.
/// Interpreters to try, in order, when locating the FastVideo node pack (R47).
///
/// `resolve_python_bin()` prefers the PROCESS environment, but the FastVideo arm
/// installs into the interpreter it resolved itself and persists it in
/// `~/.mlstack_env`. When the two differ and only the persisted one carries the
/// node pack, probing the process interpreter fails and the bridge used to exit
/// silently, leaving ComfyUI without the link. So: explicit install interpreter
/// first, then the persisted one, then the process default — de-duplicated and
/// order-preserving, so one interpreter is probed once.
fn node_pack_interpreter_candidates(
    install_interpreter: Option<&str>,
    persisted_interpreter: Option<&str>,
    process_default: &str,
) -> Vec<String> {
    let mut candidates: Vec<String> = Vec::new();
    for candidate in [install_interpreter, persisted_interpreter]
        .into_iter()
        .flatten()
        .chain(std::iter::once(process_default))
    {
        let candidate = candidate.trim();
        if candidate.is_empty() || candidates.iter().any(|c| c == candidate) {
            continue;
        }
        candidates.push(candidate.to_string());
    }
    candidates
}

/// First interpreter (in candidate order) whose `comfyui` package resolves, with
/// that package's directory. `probe` returns the directory the pack lives in.
///
/// Split out from the bridge so the split-interpreter case is testable without a
/// real Python: the returned pairs are what the bridge links.
fn locate_node_pack_with(
    candidates: &[String],
    probe: impl Fn(&str) -> Option<String>,
) -> Option<(String, String)> {
    candidates
        .iter()
        .find_map(|interpreter| probe(interpreter).map(|dir| (interpreter.clone(), dir)))
}

/// Auto-recognition between FastVideo and ComfyUI installs.
///
/// FastVideo's wheel ships a ComfyUI custom-node pack as the top-level
/// `comfyui` package; stock ComfyUI only scans `custom_nodes/`. Called from
/// BOTH arms after a successful install so either order wires the symlink.
///
/// `install_interpreter` is the interpreter the just-finished arm installed
/// into (R47). FreeToken-style dedicated venvs matter here: probing the wrong
/// interpreter looks exactly like "not installed".
fn bridge_fastvideo_comfy_custom_nodes(
    _just_installed: &str,
    install_interpreter: Option<&str>,
    env_exports: &HashMap<String, String>,
    sender: &Sender<InstallerEvent>,
) {
    use crate::installers::common::component_bridge::{ensure_custom_node_link, LinkOutcome};

    let comfy_root: std::path::PathBuf = std::env::var("COMFYUI_DIR")
        .ok()
        .map(Into::into)
        .unwrap_or_else(|| crate::installers::components::comfyui::default_install_dir().into());
    if !comfy_root.join("main.py").is_file() {
        return; // other side not installed yet — its own arm will wire this later
    }

    let persisted = env_exports.get("MLSTACK_PYTHON_BIN").map(String::as_str);
    let candidates =
        node_pack_interpreter_candidates(install_interpreter, persisted, &resolve_python_bin());
    let located = locate_node_pack_with(&candidates, |python| {
        std::process::Command::new(python)
            .args([
                "-c",
                "import comfyui, os; print(os.path.dirname(comfyui.__file__))",
            ])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| String::from_utf8(out.stdout).ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    });
    // Never give up silently: the "installed but unlinked" state is invisible
    // otherwise, and it is exactly what a wrong-interpreter probe looks like.
    let Some((interpreter, node_src)) = located else {
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[bridge] FastVideo node pack not importable from any candidate interpreter \
                 ({}); ComfyUI recognition stays manual",
                candidates.join(", ")
            ),
            false,
        ));
        return;
    };

    match ensure_custom_node_link(
        &comfy_root,
        std::path::Path::new(&node_src),
        "fastvideo_nodes",
    ) {
        Ok(LinkOutcome::AlreadyLinked) => {}
        Ok(LinkOutcome::UnsupportedPlatform) => {
            let _ = sender.send(InstallerEvent::Log(
                "[bridge] Custom-node linking is not supported on this platform; configure it manually"
                    .into(),
                false,
            ));
        }
        Ok(LinkOutcome::OccupiedByRealDir) => {
            let _ = sender.send(InstallerEvent::Log(
                "[bridge] Existing FastVideo custom-node directory preserved; automatic linking was skipped"
                    .into(),
                false,
            ));
        }
        Ok(outcome @ (LinkOutcome::Created | LinkOutcome::Refreshed)) => {
            let verb = if outcome == LinkOutcome::Created { "linked" } else { "re-pointed" };
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[bridge] ComfyUI ↔ FastVideo custom nodes {verb}: {} -> {} (via {})",
                    comfy_root.display(),
                    node_src,
                    interpreter
                ),
                false,
            ));
        }
        Err(err) => {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[bridge] WARN could not link ComfyUI ↔ FastVideo nodes ({err}); \
                     recognition stays manual"
                ),
                false,
            ));
        }
    }
}

/// Create the fish `conf.d` directory, surfacing a failure (R43).
///
/// The mirror refresh used to run only `if fs::create_dir_all(&fish_dir).is_ok()`,
/// which silently skipped the mirror when the directory could not be created and
/// left fish on a stale env — the exact bash/fish divergence the mirror exists to
/// prevent, and the same failure the write directly beside it treats as fatal.
fn ensure_fish_conf_dir(fish_dir: &Path) -> Result<()> {
    fs::create_dir_all(fish_dir)
        .context("Failed to create fish conf.d directory .config/fish/conf.d")
}

/// The merge path's verdict: did EITHER env file change? (R44)
///
/// Reporting `Unchanged` for a fish-only write hid the refresh from the operator,
/// and the bash-only comparison did exactly that.
fn env_update_for(bash_changed: bool, fish_changed: bool) -> EnvUpdate {
    if bash_changed || fish_changed {
        EnvUpdate::Updated
    } else {
        EnvUpdate::Unchanged
    }
}

/// Does the fish mirror carry this exact device-mask line? (R45)
///
/// Exact LINE comparison, not `contains`: with a single-digit mask, `contains`
/// also matched a stale longer mask (`0` matched `0,1`) — the divergence the
/// check exists to catch.
fn fish_mask_line_matches(fish_body: &str, expected_mask: &str) -> bool {
    let expected = format!("set -gx ROCR_VISIBLE_DEVICES {}", expected_mask.trim());
    fish_body.lines().any(|line| line.trim() == expected)
}

/// Is `token` a `GPU-<uuid>` identity token rather than a bare ROCr ordinal?
///
/// Mirrors `env_setup`'s token classifier: uuid tokens are hex + dashes and
/// non-empty. Kept local because this file owns the MERGE path, and the merge
/// must reach the same HIP-layer answer as the generator.
fn is_gpu_uuid_token(token: &str) -> bool {
    token.strip_prefix("GPU-").is_some_and(|uuid| {
        !uuid.is_empty() && uuid.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
    })
}

/// The HIP/CUDA-layer value for a detected device mask (R09's rule, R50's use).
///
/// MIRRORS `bootstrap::env_setup`'s `DeviceMask::hip_value`, which is private to
/// that module. The rule: `ROCR_VISIBLE_DEVICES` is the PHYSICAL filter and
/// renumbers whatever survives; `HIP_VISIBLE_DEVICES` filters WITHIN that
/// renumbered set. So the mask may not be copied to both layers.
///
/// - Pure `GPU-<uuid>` mask ⇒ a device identity, valid at every layer ⇒ verbatim.
/// - Anything else (ordinals, or a MIXED mask like `GPU-<uuid>,1`) ⇒ VISIBLE
///   POSITIONS `0,1,…,n-1` over the surviving set. A physical ordinal at the HIP
///   layer can filter out every device: on an APU host the dGPU is ROCr ordinal
///   1 but HIP position 0, so `HIP_VISIBLE_DEVICES=1` exposes nothing.
fn hip_visible_devices_for(mask: &str) -> String {
    let tokens: Vec<&str> = mask
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();
    if !tokens.is_empty() && tokens.iter().all(|t| is_gpu_uuid_token(t)) {
        return mask.to_string();
    }
    (0..tokens.len())
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Does this component install INTO the managed Python env?
///
/// R41: reconciliation must only run for a component that could actually have
/// changed the managed interpreter's packages. Two kinds never can:
///
/// - `Category::Performance` arms are benchmarks — they read the env.
/// - Components with their OWN interpreter: `pytorch` provisions the managed
///   registry rather than drifting it, and `freetoken` installs into its
///   dedicated venv (`~/.mlstack/venvs/freetoken`). Probing the shared
///   interpreter for those reads a perfectly healthy env as "drifted" and
///   re-runs pip with `--break-system-packages` against an environment the
///   component never touched.
///
/// Standalone maintenance actions that own no env (`rccl-repair`) are excluded by
/// the same rule: they are not package installs at all.
fn reconciles_managed_python_packages(component: &Component) -> bool {
    if component.category == Category::Performance {
        return false;
    }
    !matches!(
        component.id.as_str(),
        "pytorch" | "freetoken" | "rccl-repair"
    )
}

/// Reassert centrally owned Python package pins when the environment drifted.
///
/// The managed registry is provisioned once during the pytorch arm and then
/// assumed stable, but several components legitimately pip-install overlapping
/// toolchain packages unpinned. On drift, this reconciliation performs a staged
/// install and fails closed on conflicting preexisting distributions.
fn reconcile_managed_python_packages(component: &Component, python_bin: &str, sender: &Sender<InstallerEvent>) {
    let python_bin = python_bin.to_string();
    let verify = crate::installers::common::managed_python_verify_command(python_bin.clone());
    let verify_status = std::process::Command::new(&verify.program)
        .args(&verify.args)
        .status();
    let drifted = match verify_status {
        Ok(status) => !status.success(),
        Err(_) => true,
    };
    if !drifted {
        return;
    }

    let _ = sender.send(InstallerEvent::Log(
        "[managed-deps] Centrally owned Python packages drifted; \
         staging and reconciling Rusty-owned pins without replacing existing distributions"
            .to_string(),
        false,
    ));
    let install = crate::installers::common::managed_python_install_command(python_bin.clone());
    let install_result = std::process::Command::new(&install.program)
        .args(&install.args)
        .status();
    let repaired = matches!(install_result, Ok(status) if status.success());

    // Read-only confirmation either way.
    let confirm = crate::installers::common::managed_python_verify_command(python_bin);
    let confirmed = match std::process::Command::new(&confirm.program)
        .args(&confirm.args)
        .status()
    {
        Ok(status) => status.success(),
        Err(_) => false,
    };

    let verdict = if confirmed {
        "restored exact managed pins"
    } else if repaired {
        "reinstall exited 0 but follow-up verification still reports drift"
    } else {
        "restore FAILED — next strict consumer will refuse; run the PyTorch component to repair"
    };
    let _ = sender.send(InstallerEvent::Log(
        format!(
            "[managed-deps] {} post-{} dependency reconciliation: {}",
            component.name, component.id, verdict
        ),
        false,
    ));
}

fn fix_directory_ownership(dir: &str, sudo_pw: Option<&str>, sender: &Sender<InstallerEvent>) {
    // Check if the directory is actually owned by root
    let stat_output = std::process::Command::new("stat")
        .args(["-c", "%U", dir])
        .output();

    let needs_fix = match stat_output {
        Ok(out) if out.status.success() => {
            let owner = String::from_utf8_lossy(&out.stdout).trim().to_string();
            owner == "root"
        }
        _ => true, // Can't determine — try anyway
    };

    if !needs_fix {
        return;
    }

    let real_user = std::env::var("SUDO_USER")
        .or_else(|_| std::env::var("USER"))
        .unwrap_or_else(|_| "scooter".to_string());

    let _ = sender.send(InstallerEvent::Log(
        format!("[native] Fixing ownership of {} -> {}", dir, real_user),
        false,
    ));

    if sudo_pw.is_some() {
        let chown_cmd = NativeCommand::from_shell_cmd(
            "chown",
            &[
                "-R".to_string(),
                format!("{}:{}", real_user, real_user),
                dir.to_string(),
            ],
            &[],
        );
        let _ = execute_native_command(&chown_cmd, sudo_pw, sender, "ownership-fix");
    }
    // If no sudo_pw available, the directory should already be user-owned
}

fn git_clone_or_pull(
    repo_url: &str,
    target_dir: &str,
    extra_clone_args: &[&str],
    sudo_pw: Option<&str>,
    sender: &Sender<InstallerEvent>,
    component_name: &str,
) -> Result<()> {
    if is_existing_git_repo(target_dir) {
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {} — directory '{}' already exists, pulling updates instead of cloning",
                component_name, target_dir
            ),
            false,
        ));

        // Try fast-forward pull first
        let pull_cmd = NativeCommand::from_shell_cmd(
            "git",
            &[
                "-C".to_string(),
                target_dir.to_string(),
                "pull".to_string(),
                "--ff-only".to_string(),
            ],
            &[],
        );
        let pull_result = execute_native_command(&pull_cmd, sudo_pw, sender, component_name);

        if pull_result.is_ok() {
            return Ok(());
        }

        // Pull failed — log warning and try fetch + reset
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {} — git pull --ff-only failed, trying fetch + reset --hard origin/HEAD",
                component_name
            ),
            false,
        ));

        let fetch_cmd = NativeCommand::from_shell_cmd(
            "git",
            &[
                "-C".to_string(),
                target_dir.to_string(),
                "fetch".to_string(),
                "--all".to_string(),
            ],
            &[],
        );
        let fetch_ok = execute_native_command(&fetch_cmd, sudo_pw, sender, component_name).is_ok();

        let reset_ok = if fetch_ok {
            let reset_cmd = NativeCommand::from_shell_cmd(
                "git",
                &[
                    "-C".to_string(),
                    target_dir.to_string(),
                    "reset".to_string(),
                    "--hard".to_string(),
                    "origin/HEAD".to_string(),
                ],
                &[],
            );
            execute_native_command(&reset_cmd, sudo_pw, sender, component_name).is_ok()
        } else {
            false
        };

        if fetch_ok && reset_ok {
            return Ok(());
        }

        // .git exists but pull + fetch + reset all failed → the repo is corrupt
        // or unusable (e.g. a purged/empty .git left by a prior run). Remove it
        // and re-clone fresh: the recursive call sees no .git → clone branch.
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {} — existing .git is corrupt/unusable (pull+fetch+reset failed); removing and re-cloning",
                component_name
            ),
            false,
        ));
        if std::fs::remove_dir_all(target_dir).is_err() {
            let rm_cmd = NativeCommand::from_shell_cmd(
                "rm",
                &["-rf".to_string(), target_dir.to_string()],
                &[],
            );
            let _ = execute_native_command(&rm_cmd, sudo_pw, sender, component_name);
        }
        // Guard against infinite recursion: if the corrupt repo could not be
        // removed (e.g. root-owned .git left by a prior sudo run while this call
        // has no sudo_pw), is_existing_git_repo stays true and the recursive
        // call would re-enter the pull/fetch/reset branch and recurse forever —
        // hanging the installer thread and risking stack overflow. Bail loudly
        // instead so the operator sees a clear, actionable failure.
        if Path::new(target_dir).join(".git").exists() {
            bail!(
                "{} — could not remove corrupt repo at '{}' (.git still present); \
                 aborting re-clone to avoid infinite recursion",
                component_name,
                target_dir
            );
        }
        git_clone_or_pull(
            repo_url,
            target_dir,
            extra_clone_args,
            sudo_pw,
            sender,
            component_name,
        )
    } else {
        // Directory may exist but not be a git repo, or may not exist at all.
        // If a non-empty directory exists without .git, git clone will fail with
        // "fatal: destination path already exists". Handle this by removing
        // the incomplete directory before cloning.
        let target_path = Path::new(target_dir);
        if target_path.is_dir() && !target_path.join(".git").exists() {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[native] {} — directory '{}' exists but is not a git repo; removing incomplete clone",
                    component_name, target_dir
                ),
                false,
            ));
            // Try plain remove_dir_all first (works if user owns all files)
            if std::fs::remove_dir_all(target_dir).is_err() {
                // Fallback: sudo rm -rf for root-owned files
                let rm_cmd = NativeCommand::from_shell_cmd(
                    "rm",
                    &["-rf".to_string(), target_dir.to_string()],
                    &[],
                );
                let rm_result = execute_native_command(&rm_cmd, sudo_pw, sender, component_name);
                if let Err(e) = rm_result {
                    let _ = sender.send(InstallerEvent::Log(
                        format!(
                            "[native] [WARN] {} — could not remove stale dir: {}. Clone may fail.",
                            component_name, e
                        ),
                        false,
                    ));
                }
            }
        }

        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {} — cloning '{}' into '{}'",
                component_name, repo_url, target_dir
            ),
            false,
        ));

        let mut args: Vec<String> = vec!["clone".to_string()];
        for extra in extra_clone_args {
            args.push(extra.to_string());
        }
        args.push(repo_url.to_string());
        args.push(target_dir.to_string());

        let clone_cmd = NativeCommand::from_shell_cmd("git", &args, &[]);
        execute_native_command(&clone_cmd, sudo_pw, sender, component_name)
    }
}

/// Clone `repo_url` on `branch` — or, when the checkout already exists, put THAT
/// SAME branch in place — and fail if git cannot do it (R42).
///
/// `git_clone_or_pull` deliberately works on "whatever the remote default is"
/// and swallows nothing but *branch selection*: it fast-forward pulls and, on
/// failure, resets to `origin/HEAD`. For a fork whose features live on a
/// non-default branch that is the wrong branch — silently. The component then
/// builds the branch that lacks the code it was installed for and reports
/// success.
///
/// So: clone with `--branch`, and on reuse `fetch` + `checkout` that branch
/// explicitly. Any failure here propagates, which is what stops the caller
/// before it runs pip.
fn git_clone_or_pull_branch(
    repo_url: &str,
    target_dir: &str,
    branch: &str,
    sudo_pw: Option<&str>,
    sender: &Sender<InstallerEvent>,
    component_name: &str,
) -> Result<()> {
    let branch = branch.trim();
    if branch.is_empty() {
        bail!("{component_name} — a clone branch is required; refusing to guess the default");
    }

    if is_existing_git_repo(target_dir) {
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {} — '{}' is an existing checkout; selecting branch '{}'",
                component_name, target_dir, branch
            ),
            false,
        ));
        let fetch_cmd = NativeCommand::from_shell_cmd(
            "git",
            &[
                "-C".to_string(),
                target_dir.to_string(),
                "fetch".to_string(),
                "origin".to_string(),
                branch.to_string(),
            ],
            &[],
        );
        execute_native_command(&fetch_cmd, sudo_pw, sender, component_name).with_context(|| {
            format!("{component_name} — git fetch origin {branch} failed in '{target_dir}'")
        })?;

        let checkout_cmd = NativeCommand::from_shell_cmd(
            "git",
            &[
                "-C".to_string(),
                target_dir.to_string(),
                "checkout".to_string(),
                branch.to_string(),
            ],
            &[],
        );
        execute_native_command(&checkout_cmd, sudo_pw, sender, component_name).with_context(
            || {
                format!(
                    "{component_name} — git checkout {branch} failed in '{target_dir}'; \
                 commit or stash the local changes, then re-run (refusing to build the \
                 wrong branch)"
                )
            },
        )?;

        // Fast-forward only: a diverged local branch means hand-edited source,
        // and silently resetting it would throw the operator's work away.
        let pull_cmd = NativeCommand::from_shell_cmd(
            "git",
            &[
                "-C".to_string(),
                target_dir.to_string(),
                "pull".to_string(),
                "--ff-only".to_string(),
                "origin".to_string(),
                branch.to_string(),
            ],
            &[],
        );
        execute_native_command(&pull_cmd, sudo_pw, sender, component_name).with_context(|| {
            format!(
                "{component_name} — git pull --ff-only origin {branch} failed in \
                 '{target_dir}'; the local branch has diverged from origin"
            )
        })?;
        return Ok(());
    }

    git_clone_or_pull(
        repo_url,
        target_dir,
        &["--branch", branch],
        sudo_pw,
        sender,
        component_name,
    )
    .with_context(|| format!("{component_name} — git clone --branch {branch} failed"))
}

/// Remove one managed directory, treating "already gone" as success and every
/// other failure as an error (R49).
///
/// Force-reinstall purge used to ignore the result: a failed removal left the
/// stale venv in place, the next step saw its interpreter and skipped venv
/// creation, and force mode reported a clean reinstall that reused the old
/// environment. Absent is fine — that IS the desired state.
fn remove_managed_dir(
    dir: &Path,
    sudo_pw: Option<&str>,
    sender: &Sender<InstallerEvent>,
    component_name: &str,
) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    // Plain removal first: succeeds whenever the current user owns the tree.
    if std::fs::remove_dir_all(dir).is_ok() || !dir.exists() {
        return Ok(());
    }
    let rm_cmd = NativeCommand::from_shell_cmd(
        "rm",
        &["-rf".to_string(), dir.to_string_lossy().to_string()],
        &[],
    );
    execute_native_command(&rm_cmd, sudo_pw, sender, component_name).with_context(|| {
        format!(
            "{component_name} — could not remove '{}'; aborting force reinstall \
             rather than reusing a stale environment",
            dir.display()
        )
    })?;
    if dir.exists() {
        bail!(
            "{component_name} — '{}' still exists after removal; aborting force reinstall \
             rather than reusing a stale environment",
            dir.display()
        );
    }
    Ok(())
}

/// Make a managed launcher executable, failing the install if the bit cannot be
/// set (R48).
///
/// Mirrors the launcher WRITER's contract: an installed-but-unlaunchable
/// command is not an install. Uses the file's own permission bits (never a
/// blanket `chmod 755`, which would drop group/other read semantics the umask
/// chose) and verifies the result instead of trusting the syscall.
#[cfg(unix)]
fn make_launcher_executable(path: &Path, component_name: &str) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let mut perms = fs::metadata(path)
        .with_context(|| format!("{component_name} — cannot stat launcher {path:?}"))?
        .permissions();
    perms.set_mode(perms.mode() | 0o111);
    fs::set_permissions(path, perms)
        .with_context(|| format!("{component_name} — cannot make launcher {path:?} executable"))?;

    let mode = fs::metadata(path)
        .with_context(|| format!("{component_name} — cannot re-stat launcher {path:?}"))?
        .permissions()
        .mode();
    if mode & 0o111 == 0 {
        bail!("{component_name} — launcher {path:?} is still not executable (mode {mode:o})");
    }
    Ok(())
}

#[cfg(not(unix))]
fn make_launcher_executable(_path: &Path, component_name: &str) -> Result<()> {
    bail!("{component_name} launcher installation is unsupported on this platform (requires Unix executable permissions)");
}

/// The vendored MIGraphX PR #5106 backport, compiled into the binary (R46).
///
/// Embedded rather than read from the source tree: `CARGO_MANIFEST_DIR` is a
/// build-machine path, and the release bundle ships only `bin/rusty-stack`. A
/// binary that cannot find its own patch data fails a 30–90 minute build that
/// the operator already paid for. Compiling the bytes in makes them impossible to
/// miss or to drift from `patches/`.
const MIGRAPHX_CORE_PATCH: &str =
    include_str!("../patches/amdmigraphx-5106-find_concat_transpose.patch");

/// Write [`MIGRAPHX_CORE_PATCH`] into `workdir` and return its path.
///
/// Idempotent: the same bytes are rewritten on every run, so a resumed build
/// after a partial apply sees the same patch. A failed write is an error — the
/// caller is about to spend tens of minutes compiling.
fn materialize_migraphx_core_patch(workdir: &str) -> Result<PathBuf> {
    let dir = Path::new(workdir);
    fs::create_dir_all(dir)
        .with_context(|| format!("cannot create MIGraphX build workdir {workdir}"))?;
    let path = dir.join("amdmigraphx-5106-find_concat_transpose.patch");
    fs::write(&path, MIGRAPHX_CORE_PATCH)
        .with_context(|| format!("cannot write embedded MIGraphX patch to {path:?}"))?;
    Ok(path)
}

// ---------------------------------------------------------------------------
// Per-component dispatch (VAL-INSTALL-032)
// ---------------------------------------------------------------------------

/// Execute a native Rust installer for a ported component.
///
/// This function dispatches to the appropriate Rust installer module based
/// on the component ID. It preserves:
/// - **Sudo behavior** (VAL-INSTALL-033): Components with `needs_sudo:true`
///   still elevate privileges via `sudo -S`.
/// - **Environment variable injection** (VAL-INSTALL-034): Same env vars
///   as the bash path (ROCM_VERSION, GPU_ARCH, etc.).
/// - **InstallerEvent progress reporting** (VAL-INSTALL-035): Same event
///   types emitted (Log, Progress, ComponentStart, ComponentComplete).
/// - **Error message format** (VAL-INSTALL-036): Error messages match
///   original scripts.
///
/// # Validation Assertions
///
/// - **VAL-INSTALL-031**: No bash subprocess for ported components
///
/// Filter a pip requirements file to exclude CUDA/nvidia packages and wheels.
///
/// Delegates to the single canonical blocklist
/// [`crate::installers::common::nvidia_blocklist::filter_requirements_file`]
/// (Stage 2: one unified blocklist replaces the three former divergent copies
/// in `installer.rs`, `megatron.rs`, and `textgen.rs`). Excludes `nvidia-*`,
/// `cuda*`, `cudnn`/`cublas`/`cufft`/`curand`/`cusolver`/`cusparse`/`nccl`/
/// `nvtx`/`nvjitlink`/`tensorrt`, the torch family (ROCm-managed), and any
/// URL wheel carrying a CUDA marker (`+cu1`/`cu124`/`cu128`/…).
fn filter_cuda_requirements(req_path: &str) -> std::io::Result<String> {
    crate::installers::common::nvidia_blocklist::filter_requirements_file(req_path)
}

/// Check whether force-reinstall mode is active.
///
/// Reads `MLSTACK_FORCE_REINSTALL` first, falls back to `FORCE`.
/// Recognises common truthy values: 1, true, yes, on (case-insensitive).
fn is_force_reinstall() -> bool {
    std::env::var("MLSTACK_FORCE_REINSTALL")
        .or_else(|_| std::env::var("FORCE"))
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Inspect Triton and its reverse requirements without changing the selected
/// venv. The same guard validates the actual wheel immediately before pip.
fn inspect_triton_install(python_bin: &str, args: &[&str]) -> Result<String> {
    inspect_triton_with_env(python_bin, args, &[])
}

fn inspect_triton_with_env(python_bin: &str, args: &[&str], env: &[(String, String)]) -> Result<String> {
    let mut probe = Command::new(python_bin);
    probe.args(["-I", "-B", "-c", include_str!("installers/components/triton_guard.py")])
        .args(args).envs(env.iter().map(|(key, value)| (key, value)))
        .stdout(Stdio::piped()).stderr(Stdio::piped());
    if env.iter().any(|(key, version)| key == "ROCM_VERSION"
        && crate::bootstrap::env_setup::rocm_version_is_therock(version)) {
        probe.env_remove("HSA_OVERRIDE_GFX_VERSION");
    }
    let output = crate::proc_util::run_command_timeout(
        &mut probe, "validate selected Triton provider or staged wheel", Duration::from_secs(30),
    ).context("Triton validation did not complete; no packages were changed")?;
    if !output.status.success() {
        bail!("{}", String::from_utf8_lossy(&output.stderr).trim());
    }
    Ok(std::str::from_utf8(&output.stdout)?.trim().to_string())
}

/// Build an uninstall command bound to the exact interpreter selected for this install.
///
/// Do not use a bare `uv`, `pip`, or `pip3`: those can resolve to a different
/// Python environment than the one validated in `InstallContext` (or the active
/// shell environment). `-I` prevents Python environment variables/user-site
/// configuration from redirecting module resolution; the explicit interpreter
/// remains the authority for the target environment.
fn build_pip_uninstall(python_bin: &str, packages: &[&str]) -> NativeCommand {
    let mut args = vec![
        "-I".to_string(),
        "-m".to_string(),
        "pip".to_string(),
        "--isolated".to_string(),
        "uninstall".to_string(),
        "-y".to_string(),
    ];
    for pkg in packages {
        args.push(pkg.to_string());
    }
    NativeCommand::Pip {
        program: python_bin.to_string(),
        args,
    }
}

/// Thoroughly purge selected packages from the exact Python environment used by
/// this install. The uninstall is non-fatal (logged but doesn't fail the install).
fn purge_component_packages(
    python_bin: &str,
    packages: &[&str],
    sender: &Sender<InstallerEvent>,
    component_name: &str,
) {
    let _ = sender.send(InstallerEvent::Log(
        format!(
            "[native] {} — purging packages from {}: {}",
            component_name,
            python_bin,
            packages.join(", ")
        ),
        false,
    ));

    // Run the uninstall command (non-fatal), scoped to the already-selected interpreter.
    let uninstall_cmd = build_pip_uninstall(python_bin, packages);
    let _ = execute_native_command(&uninstall_cmd, None, sender, component_name);
}

/// Freeze the selected venv's unrelated distributions before pip resolves
/// PyTorch. Only the explicitly owned trio may change during its install.
/// The auxiliary phase freezes the trio too, avoiding a PyPI Torch fallback.
fn pytorch_dependency_constraints(
    python_bin: &str,
    replace_trio: bool,
    amd_rocm: Option<&str>,
) -> Result<tempfile::NamedTempFile> {
    const SNAPSHOT: &str = r#"
import importlib.metadata as md
import json
import re
import sys
from pip._vendor.packaging.utils import canonicalize_name
from pip._vendor.packaging.version import Version

existing = {}
for dist in md.distributions():
    raw_name = dist.metadata["Name"]
    # pip 23/24 does not provide the newer canonicalize_name(validate=) API.
    if not isinstance(raw_name, str) or re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", raw_name) is None:
        raise SystemExit(f"Invalid distribution name {raw_name!r}; refusing PyTorch resolution")
    name = canonicalize_name(raw_name)
    if name in existing:
        raise SystemExit(f"Duplicate installed metadata for {name}; refusing PyTorch resolution")
    existing[name] = str(Version(dist.version))
for pin in sys.argv[1:]:
    name, expected = pin.split("==", 1)
    if existing.get(name) != expected:
        raise SystemExit(f"PyTorch requires managed pin {pin}; found {existing.get(name, 'missing')}; refusing to clobber")
print(json.dumps(existing))
"#;
    let mut command = Command::new(python_bin);
    command.args(["-I", "-B", "-c", SNAPSHOT])
        .args(crate::installers::common::MANAGED_PYTHON_PACKAGES
            .map(|(name, version)| format!("{name}=={version}")))
        .stdout(Stdio::piped()).stderr(Stdio::piped());
    let output = crate::proc_util::run_command_timeout(
        &mut command, "snapshot PyTorch resolver constraints", Duration::from_secs(15),
    ).context("Could not snapshot selected Python environment before PyTorch resolution")?;
    if !output.status.success() {
        bail!("Could not constrain PyTorch dependencies: {}", String::from_utf8_lossy(&output.stderr).trim());
    }
    let installed: std::collections::BTreeMap<String, String> = serde_json::from_slice(&output.stdout)
        .context("Invalid selected Python package inventory")?;
    let mut file = tempfile::NamedTempFile::new().context("Create PyTorch resolver constraints")?;
    for (name, version) in installed {
        if replace_trio && matches!(name.as_str(), "torch" | "torchvision" | "torchaudio") {
            continue;
        }
        // === disallows even a different local build of the same public version.
        writeln!(file, "{name}==={version}").context("Write PyTorch resolver constraint")?;
    }
    if let Some(rocm) = amd_rocm {
        // TheRock's bare rocm package is a vendor selector sdist. Permit only
        // the exact release chosen from the actual runtime, never another ABI.
        writeln!(file, "rocm==={rocm}").context("Write exact AMD ROCm selector constraint")?;
    }
    Ok(file)
}

/// Purge Flash Attention and related packages.
fn purge_flash_attn(python_bin: &str, sender: &Sender<InstallerEvent>, component_name: &str) {
    purge_component_packages(
        python_bin,
        &["flash-attn", "flash_attn", "flash_attention_amd"],
        sender,
        component_name,
    );
}

/// Purge vLLM and related packages.
fn purge_vllm(python_bin: &str, sender: &Sender<InstallerEvent>, component_name: &str) {
    purge_component_packages(python_bin, &["vllm"], sender, component_name);
}

/// ROCm channel for this installation run, in update parity with the planner.
///
/// The planner (update scan) resolves the ROCm target with
/// `RocmChannel::configured()` — `ROCM_CHANNEL` env, else `.mlstack_env`, else
/// Latest, with an invalid nonblank value authoritative for Latest. A concrete
/// planned target maps back to exactly that channel so the applied install
/// matches what the user confirmed, even if `ROCM_CHANNEL` changes between
/// scan and apply. Without a concrete target the same shared resolver runs
/// directly. (The previous env/env_exports pre-layer could select the env
/// file's channel while the planner resolved Latest, diverging the targets.)
fn update_rocm_channel(target: Option<&str>) -> crate::installers::components::rocm::RocmChannel {
    use crate::installers::components::rocm::RocmChannel;
    if is_explicit_update_target(target) {
        if let Some(channel) = target.and_then(RocmChannel::for_version_to_channel) {
            return channel;
        }
        // Unrecognized version string: fall through to the shared resolver
        // rather than guessing a channel the planner did not offer.
    }
    RocmChannel::configured()
}

/// Sets process env overrides and restores the previous values on drop.
///
/// Scopes installation consent (force-reinstall / unseal-core) to a single
/// `run_installation*` invocation: a sequential apply loop in one process
/// must not let component A's consent leak into component B, whose target may
/// deliberately be opaque (no override). Drop restores even on early returns,
/// in reverse construction order.
struct ScopedEnvOverride {
    previous: Vec<(String, Option<String>)>,
}

impl ScopedEnvOverride {
    fn setting(entries: &[(&str, &str)]) -> Self {
        let previous = entries
            .iter()
            .map(|(key, value)| {
                let old = std::env::var(key).ok();
                std::env::set_var(key, value);
                ((*key).to_string(), old)
            })
            .collect();
        Self { previous }
    }
}

impl Drop for ScopedEnvOverride {
    fn drop(&mut self) {
        for (key, old) in &self.previous {
            match old {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }
}

/// Is this an explicit, concrete update target from a confirmed apply?
///
/// `Some("7.14.1")` → yes. `None` (plain install) or an opaque placeholder
/// (`latest`, `installed`, `""`) → no: those carry no user-confirmed version
/// jump, so sealed-core reuse must stay in effect.
fn is_explicit_update_target(target: Option<&str>) -> bool {
    match target {
        Some(t) => {
            let t = t.trim();
            !t.is_empty()
                && !t.eq_ignore_ascii_case("latest")
                && !t.eq_ignore_ascii_case("installed")
        }
        None => false,
    }
}

/// Has the user explicitly requested to unseal core components (force-reinstall
/// past the sealed-core no-override gate)? Env: `MLSTACK_UNSEAL_CORE=1`.
fn unseal_core_requested() -> bool {
    std::env::var("MLSTACK_UNSEAL_CORE")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn is_shared_environment_action(component_id: &str) -> bool {
    matches!(component_id, "permanent-env" | "basic-env" | "enhanced-env")
}

/// Sealed-core no-override gate (Tenet 2). Called before each component install.
///
/// Returns:
/// - `Ok(true)`  — proceed with the install.
/// - `Ok(false)` — the component is a sealed core that is already installed;
///   REUSE it (skip reinstall) instead of overriding.
/// - `Err`       — blocked: a force-reinstall targeted a sealed core without
///   `MLSTACK_UNSEAL_CORE=1` (refuse to clobber an installed core component).
fn registry_gate(component: &Component, ctx: &NativeInstallerContext) -> Result<bool> {
    if component.id == "aiter" {
        // A stale seal alone cannot prove a working incumbent. This native
        // path independently proves exact owned reuse and refuses replacement.
        return Ok(true);
    }
    let sender = ctx.sender;
    let registry = crate::core::registry::InstalledComponentRegistry::load();
    let runtime = (component.id == "rocm").then(|| ctx.rocm_runtime());
    let target = registry_location_for(&component.id, ctx.user_home, Some(ctx.python_bin), runtime);
    if !registry.is_sealed_at(&component.id, target.as_deref()) {
        return Ok(true);
    }
    if is_force_reinstall() && !unseal_core_requested() {
        // A sealed core must never be silently overridden — but a stray
        // MLSTACK_FORCE_REINSTALL / FORCE env var (note: `FORCE` is a very
        // generic name) must NOT hard-fail the whole update either. Reuse the
        // installed core and tell the user how to actually override it. The
        // previous `bail!` here cascaded into "blocked by dependency" failures
        // and got wrapped in a misleading pip/network error.
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {} is a sealed CORE component — force ignored, reusing the installed copy. \
                 Set MLSTACK_UNSEAL_CORE=1 to intentionally override it.",
                component.name
            ),
            false,
        ));
        return Ok(false);
    }
    if !is_force_reinstall() {
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {} already installed (sealed core) — reusing, NOT reinstalling",
                component.name
            ),
            false,
        ));
        return Ok(false);
    }
    Ok(true)
}

/// The registry `location` for a component — where its single source lives.
///
/// R24: FreeToken is the one component whose artifacts live OUTSIDE the managed
/// env: a dedicated venv plus a `~/.mlstack/bin/ft` shim. Recording
/// `install_target_location()` (the named or global env) made the registry claim
/// a location that holds no FreeToken at all, so dependency-reuse and uninstall
/// reasoned about the wrong place. FreeToken records its real venv; every other
/// component keeps the shared answer.
///
/// `user_home` is the caller's already-resolved home, so the venv helper's
/// `FREETOKEN_VENV_PYTHON` override still wins and nothing here re-derives paths
/// (the FreeToken module is the single source for those three paths).
fn registry_location_for(
    component_id: &str,
    user_home: &str,
    python: Option<&str>,
    runtime: Option<&ActiveRocmRuntime>,
) -> Option<String> {
    if component_id == "rocm" {
        return runtime.filter(|r| r.actual_version.is_some()).map(|r| r.prefix.clone());
    }
    if component_id == "freetoken" {
        return crate::installers::components::freetoken::freetoken_active_generation(
            Path::new(user_home),
        )
        .map(|(venv, _)| venv.to_string_lossy().into_owned());
    }
    if let Some(python) = python {
        return Some(crate::platform::environment::managed_venv_dir_for_python(Path::new(python))
            .map(|path| path.to_string_lossy().into_owned()).unwrap_or_else(|| python.to_string()));
    }
    install_target_location()
}

/// Record a successful install in the registry (Tenet 2). Seals core AND
/// install-once components (rocm/pytorch/triton/aiter/flash-attn/…) so later
/// installs reuse them and never override. Populates source/location/pip-package
/// metadata so the registry is the real single-source-of-truth (consulted by
/// dep-reuse and uninstall), not a hollow id+seal stub.
fn registry_record(
    component: &Component,
    user_home: &str,
    python: &str,
    runtime: Option<&ActiveRocmRuntime>,
    onnx: Option<&crate::installers::components::onnxruntime::OnnxWheelIdentity>,
) {
    use crate::core::registry::{InstalledComponent, InstalledComponentRegistry};
    let mut registry = InstalledComponentRegistry::load();
    let location = registry_location_for(&component.id, user_home, Some(python), runtime);
    let (version, pip_packages, source_index) = if matches!(component.id.as_str(), "onnx" | "onnxruntime") {
        let Some(identity) = onnx else { return };
        if !identity.newly_installed {
            // Usage does not give Rusty destructive ownership of an existing
            // distribution. Only keep an exact authenticated prior receipt.
            if let Some(prior) = registry.get_at(&component.id, location.as_deref()) {
                if onnx_receipt_matches(prior, identity) {
                    return;
                }
            }
            if registry.remove_at(&component.id, location.as_deref()) {
                if let Err(err) = registry.save() {
                    eprintln!("[WARN] Failed to clear stale ONNX Runtime ownership: {err}");
                }
            }
            return;
        }
        let Some(source) = identity.provenance.clone() else {
            eprintln!("[WARN] Not recording ONNX Runtime without ownership provenance");
            return;
        };
        (Some(identity.version.clone()), vec![identity.distribution.clone()], Some(source))
    } else if component.id == "aiter" {
        use crate::installers::components::aiter::{aiter_wheel_ownership, AiterWheelIdentity};
        let identity = aiter_wheel_ownership(Path::new(python), None)
            .and_then(|proof| Ok(serde_json::from_str::<AiterWheelIdentity>(&proof)?));
        let Ok(identity) = identity else {
            eprintln!("[WARN] Not recording AITER without matching function-tested wheel provenance");
            return;
        };
        (Some(identity.version), vec!["amd-aiter".into()], Some(identity.provenance))
    } else {
        (
            runtime.and_then(|r| r.actual_version.clone()),
            component_pip_packages(&component.id),
            runtime.map(|r| r.prefix.clone()).or_else(|| component_source_index(&component.id)),
        )
    };
    let record = InstalledComponent {
        id: component.id.clone(),
        version,
        source_index,
        location,
        sealed: crate::core::registry::should_seal_component(&component.id),
        installed_at: Some(chrono::Utc::now().to_rfc3339()),
        pip_packages,
    };
    registry.mark_installed(record);
    if let Err(e) = registry.save() {
        eprintln!("[WARN] Failed to save installed component registry: {e}");
    }
}

fn onnx_receipt_matches(
    prior: &crate::core::registry::InstalledComponent,
    identity: &crate::installers::components::onnxruntime::OnnxWheelIdentity,
) -> bool {
    identity.provenance.is_some()
        && prior.source_index == identity.provenance
        && prior.version.as_deref() == Some(identity.version.as_str())
        && prior.pip_packages.as_slice() == [identity.distribution.as_str()]
}

/// The pip package names a component owns (for registry dep-tracking +
/// uninstall enumeration). Empty for system/repo components (rocm, comfyui,
/// textgen) which don't install a single owned pip package.
fn component_pip_packages(id: &str) -> Vec<String> {
    match id {
        "pytorch" => vec!["torch", "torchvision", "torchaudio", "pytorch-triton-rocm"],
        "triton" => vec!["triton", "pytorch-triton-rocm"],
        "vllm" | "vllm-multi" => vec!["vllm"],
        "deepspeed" => vec!["deepspeed", "einops"],
        "megatron" => vec!["megatron-core"],
        "bitsandbytes" => vec!["bitsandbytes"],
        "flash-attn" | "flash-attn-triton" | "flash-attn-ck" | "flash_attention" => {
            vec!["flash-attn", "flash_attn"]
        }
        "migraphx" => vec!["migraphx"],
        "mpi4py" => vec!["mpi4py"],
        "wandb" => vec!["wandb"],
        "fastvideo" => vec!["fastvideo", "fastvideo-kernel"],
        // FreeToken owns the `freetoken` package inside its dedicated venv
        // (~/.mlstack/venvs/freetoken), not the shared global env.
        "freetoken" => vec!["freetoken"],
        _ => Vec::new(),
    }
    .into_iter()
    .map(String::from)
    .collect()
}

/// Where a component was installed — the named env, the managed global env, or
/// the pinned interpreter. Recorded so the registry is the single source of
/// truth for "where the single source lives" (Tenet 2).
fn install_target_location() -> Option<String> {
    if let Ok(name) = std::env::var("MLSTACK_ENV_NAME") {
        let name = crate::platform::environment::validated_named_env_name(&name)?;
        let (dir, _) = crate::platform::environment::managed_named_env_python(name)?;
        return Some(dir.to_string_lossy().into_owned());
    }
    for key in ["MLSTACK_PYTHON_BIN", "UV_PYTHON"] {
        if let Ok(value) = std::env::var(key) {
            let value = value.trim();
            if !value.is_empty() {
                let python = Path::new(value);
                return Some(
                    crate::platform::environment::managed_venv_dir_for_python(python)
                        .unwrap_or_else(|| python.to_path_buf())
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    let global_python = crate::platform::environment::mlstack_global_python();
    if let Some(global) = crate::platform::environment::managed_venv_dir_for_python(&global_python) {
        return Some(global.to_string_lossy().into_owned());
    }
    Some(resolve_python_bin())
}

/// The wheel index / source a component was installed from, where statically
/// known. PyTorch comes from PyTorch's own ROCm wheel index
/// (download.pytorch.org/whl/rocmX.Y); triton is the `triton-rocm` wheel bundled
/// as a PyTorch dependency; ROCm lives at /opt/rocm. `None` for components with
/// no fixed index.
fn component_source_index(id: &str) -> Option<String> {
    match id {
        "pytorch" => Some("https://download.pytorch.org/whl/rocm".to_string()),
        "triton" => Some("triton-rocm (bundled with PyTorch)".to_string()),
        _ => None,
    }
}

/// Ensure the invoking user is a member of the given system groups, adding them
/// via `sudo usermod -aG` when missing.
///
/// Restores a step the original `install_rocm.sh` had (`sudo usermod -aG
/// render,video "$target_user"`) that the Rust port dropped: without `render`
/// membership a user cannot open `/dev/kfd` / render nodes on distros that mode
/// them `0660` (the documented ROCm requirement; works by accident on distros
/// that mode them `0666`).
///
/// System-aware + best-effort:
/// - Resolves the *real* target user via `SUDO_USER` (then `USER`), so an elevated
///   `rusty-stack` adds the invoking user, not root.
/// - Reads the user's *configured* groups (`id -nG <user>` → `/etc/group`), not the
///   running process's supplemental groups, so it's correct even under sudo.
/// - Silently skips any group the distro doesn't define (`getent group`).
/// - Never fails the install: every decision is logged via `sender`.
fn ensure_user_in_groups(
    groups: &[&str],
    sudo_pw: Option<&str>,
    sender: &Sender<InstallerEvent>,
    component_name: &str,
) {
    use std::process::Command;

    // Prefer SUDO_USER: if rusty-stack is elevated, USER==root but we want the
    // invoking user added to the groups.
    let user = std::env::var("SUDO_USER")
        .ok()
        .map(|u| u.trim().to_string())
        .filter(|u| !u.is_empty())
        .or_else(|| {
            std::env::var("USER")
                .ok()
                .map(|u| u.trim().to_string())
                .filter(|u| !u.is_empty())
        });
    let user = match user {
        Some(u) => u,
        None => {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[native] {component_name} — could not determine target user; skipping \
                     group check. Add yourself manually: sudo usermod -aG {} $USER",
                    groups.join(",")
                ),
                false,
            ));
            return;
        }
    };

    // The user's configured groups (resolved from /etc/group via `id -nG`), NOT
    // the running process's supplemental groups — correct even under sudo.
    let current_groups: Vec<String> = Command::new("id")
        .args(["-nG", &user])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .split_whitespace()
                .map(|s| s.to_string())
                .collect()
        })
        .unwrap_or_default();

    // Keep only groups that EXIST on this system AND that the user lacks.
    let mut to_add: Vec<&str> = Vec::new();
    for g in groups {
        let exists = Command::new("getent")
            .args(["group", g])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !exists {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[native] {component_name} — group '{g}' not present on this system; skipping"
                ),
                false,
            ));
            continue;
        }
        if !current_groups.iter().any(|c| c == g) {
            to_add.push(*g);
        }
    }

    if to_add.is_empty() {
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {component_name} — user '{user}' already in all required group(s); nothing to add"
            ),
            false,
        ));
        return;
    }

    let csv = to_add.join(",");

    // Add via `sudo usermod -aG`. Needs root → set up askpass so it's non-interactive.
    let askpass = sudo_pw.filter(|p| !p.is_empty()).and_then(|p| {
        match crate::installers::common::askpass::Askpass::new(p) {
            Ok(g) => Some(g),
            Err(e) => {
                let _ = sender.send(InstallerEvent::Log(
                    format!(
                        "[native] {component_name} — askpass setup failed ({e}); cannot add \
                         groups non-interactively"
                    ),
                    true,
                ));
                None
            }
        }
    });

    let added = if let Some(ap) = askpass {
        // `sudo -A usermod -aG …` — pass sudo_pw = None so execute_native_command
        // does not double-wrap in `sudo -S`; SUDO_ASKPASS supplies the password.
        let args = vec![
            "-A".to_string(),
            "usermod".to_string(),
            "-aG".to_string(),
            csv.clone(),
            user.clone(),
        ];
        let envs = vec![("SUDO_ASKPASS".to_string(), ap.path().to_string())];
        let cmd = NativeCommand::from_shell_cmd("sudo", &args, &envs);
        execute_native_command(&cmd, None, sender, component_name).is_ok()
    } else if sudo_pw == Some("") || !needs_sudo() {
        let args = ["usermod", "-aG", csv.as_str(), user.as_str()].map(str::to_string);
        if needs_sudo() {
            let sudo_args = std::iter::once("-n".to_string()).chain(args).collect::<Vec<_>>();
            execute_native_command(&NativeCommand::from_shell_cmd("sudo", &sudo_args, &[]), None, sender, component_name).is_ok()
        } else {
            execute_native_command(&NativeCommand::from_shell_cmd("usermod", &args[1..], &[]), None, sender, component_name).is_ok()
        }
    } else {
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {component_name} — no sudo password available; please run: \
                 sudo usermod -aG {csv} {user}"
            ),
            true,
        ));
        return;
    };

    if added {
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[native] {component_name} — added user '{user}' to group(s): {csv}. \
                 A re-login (or reboot) is required for the new groups to take effect."
            ),
            false,
        ));
    }
}

fn ensure_rocm_device_access() -> Result<()> {
    if ["/dev/kfd", "/dev/dxg"].iter().any(|path| {
        std::fs::OpenOptions::new().read(true).write(true).open(path).is_ok()
    }) {
        return Ok(());
    }
    anyhow::bail!("Cannot access AMD GPU compute devices in this login (/dev/kfd or /dev/dxg). Check the AMD driver and render/video access; log out and back in after group changes, then retry. The SDK was not changed.")
}

/// Probe and repair RCCL without installing external dependencies.
fn run_rccl_remediation(ctx: &NativeInstallerContext, component_name: &str) -> Result<()> {
    let sender = ctx.sender;
    let runtime = ctx.rocm_runtime();
    let actual_version = runtime.actual_version.clone().ok_or_else(|| anyhow::anyhow!(
        "Cannot run RCCL remediation: no verified ROCm runtime version was found at {}. Install/configure ROCm or provide a valid ROCM_PATH.", runtime.prefix
    ))?;
    let [(_, rocr), (_, hip), (_, cuda)] = selected_gpu_visibility(ctx.env_exports);
    let rccl_remediation = crate::installers::components::rccl::RcclInstaller::new_with_visibility(
        ctx.user_home,
        ctx.python_bin.to_string(),
        runtime.prefix.clone(),
        actual_version,
        runtime.effective_channel.clone().unwrap_or_else(|| runtime.desired_channel.clone()),
        rocr,
        hip,
        cuda,
    );

    let _ = sender.send(InstallerEvent::Log(
        "[native] Probing RCCL multi-GPU collectives...".into(),
        false,
    ));
    if let Some(build) = rccl_remediation.prepare_remediation()? {
        let _ = sender.send(InstallerEvent::Log(
            "[native] Known RCCL collective failure detected; building sealed overlay...".into(),
            false,
        ));
        execute_native_command(
            &NativeCommand::from_shell_cmd(&build.program, &build.args, &build.env),
            None,
            sender,
            component_name,
        )?;
        rccl_remediation.activate_and_verify()?;
        let _ = sender.send(InstallerEvent::Log(
            "[native] RCCL sealed overlay activated and validated on both GPUs".into(),
            false,
        ));
    } else {
        let _ = sender.send(InstallerEvent::Log(
            "[native] RCCL probe healthy or existing sealed overlay revalidated; no repair needed"
                .into(),
            false,
        ));
    }
    Ok(())
}

/// Execute the native Rust installer dispatch for a ported component.
///
/// - **VAL-INSTALL-032**: installer.rs dispatches to correct Rust module per ID
/// - **VAL-INSTALL-033**: sudo behavior preserved for needs_sudo:true components
/// - **VAL-INSTALL-034**: Environment variable injection preserved
/// - **VAL-INSTALL-035**: InstallerEvent progress reporting preserved
/// - **VAL-INSTALL-036**: Error message format matches original scripts
fn run_native_installer(component: &Component, ctx: &NativeInstallerContext) -> Result<Option<OnnxInstallOutcome>> {
    let sender = ctx.sender;
    let mut onnx_outcome = None;
    let _ = sender.send(InstallerEvent::Log(
        format!("[native] Installing {} via Rust module...", component.name),
        false,
    ));

    let _ = sender.send(InstallerEvent::Progress {
        component_id: component.id.clone(),
        progress: 0.1,
        message: format!("Starting {} installation", component.name),
    });

    // VAL-INSTALL-033: Preserve sudo behavior for components that need it
    let component_needs_sudo = component.needs_sudo && needs_sudo();
    let cached_sudo =
        component_needs_sudo && ctx.sudo_password.is_none() && can_sudo_non_interactive();
    let sudo_pw: Option<&str> = if component_needs_sudo {
        ctx.sudo_password
            .as_deref()
            .or(if cached_sudo { Some("") } else { None })
    } else {
        None
    };

    // VAL-INSTALL-036: Error message format matches original scripts
    if component_needs_sudo && sudo_pw.is_none() {
        bail!("{} requires sudo but no password provided", component.name);
    }

    // Build common env vars for all commands (VAL-INSTALL-034)
    let common_env = build_common_env(ctx);

    // VAL-INSTALL-032: Per-component match dispatch covering all 24 components.
    // Each arm instantiates the correct installer, calls build_*_command()
    // methods in the correct sequence, and executes via execute_native_command().
    match component.id.as_str() {
        // ── permanent-env ──────────────────────────────────────────────
        "permanent-env" => {
            if std::env::var_os("MLSTACK_ENV_NAME").is_some() {
                let _ = sender.send(InstallerEvent::Log(
                    "[native] Skipping global shell activation for a named environment".into(),
                    false,
                ));
                return Ok(None);
            }
            use crate::installers::components::permanent_env::PermanentEnvInstaller;
            // REGENERATE ~/.mlstack_env from current system state. This is the
            // component's namesake job: running it — even after initial creation,
            // even with force-reinstall — must rewrite the env file so values like
            // ROCM_VERSION track what is actually installed. (run_installation also
            // refreshes at start + post-loop, but the component owns this explicitly
            // so the option does what its name says.) Best-effort: log on error,
            // never fail the component over an env refresh.
            // Force-reinstall (or any explicit permanent-env run) regenerates
            // ~/.mlstack_env from current state instead of merging — see the
            // `force` doc on ensure_mlstack_env.
            match ensure_mlstack_env(ctx.user_home, ctx.install_method, is_force_reinstall()) {
                Ok(EnvUpdate::Created) | Ok(EnvUpdate::Updated) => {
                    let _ = sender.send(InstallerEvent::Log(
                        "[native] Permanent ROCm Env — regenerated ~/.mlstack_env from current state".into(),
                        false,
                    ));
                }
                Ok(EnvUpdate::Unchanged) => {
                    let _ = sender.send(InstallerEvent::Log(
                        "[native] Permanent ROCm Env — ~/.mlstack_env already up to date".into(),
                        false,
                    ));
                }
                Err(e) => {
                    let _ = sender.send(InstallerEvent::Log(
                        format!(
                            "[native] Permanent ROCm Env — could not regenerate ~/.mlstack_env: {e}"
                        ),
                        true,
                    ));
                }
            }
            // Build triton directories, write activate snippets, offer global prepend
            crate::platform::environment::write_activate_snippets()?;
            crate::platform::environment::offer_global_prepend(true)?;
            let inst = PermanentEnvInstaller::default();
            let cmd = inst.build_mkdir_triton_dirs_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                sudo_pw,
                sender,
                &component.name,
            )?;
        }

        // ── rocm ──────────────────────────────────────────────────────
        "rocm" => {
            use crate::installers::components::rocm::{RocmConfig, RocmInstaller};
            let rocm_force = is_force_reinstall();
            use crate::installers::components::rocm::RocmChannel;
            let rocm_channel = update_rocm_channel(ctx.target_version.as_deref());
            let distro = crate::installers::common::DistroFacade::detect();
            let is_arch = distro.is_arch_family();
            let gpu_arch = detect_gpu_arch();
            // Native TheRock repository packages are per-architecture. Refuse
            // to guess an architecture before any repo/package mutation. The
            // user-space wheel SDK path is architecture-agnostic.
            if requires_native_therock_gpu_arch(rocm_channel, is_arch) && gpu_arch.is_none() {
                bail!("Cannot install ROCm {} native packages: GPU architecture is unavailable; verify AMD GPU detection before retrying", rocm_channel.version());
            }
            let inst = RocmInstaller::new(RocmConfig {
                force_reinstall: rocm_force,
                channel: rocm_channel,
                gfx_arch: gpu_arch.unwrap_or_default(),
                legacy_fallback: std::env::var("ROCM_LEGACY_VERSION")
                    .map(|v| v.trim() == "7.2.3")
                    .unwrap_or(false),
                ..RocmConfig::default()
            });
            let wheel_sdk = rocm_channel.is_therock() && (is_arch || rocm_channel == RocmChannel::Preview);
            if wheel_sdk {
                // Staged rocminfo requires current device access. Prepare
                // membership before downloading gigabytes, then fail early if
                // the current login still cannot open the runtime device.
                ensure_user_in_groups(&["render", "video"], sudo_pw, sender, &component.name);
                ensure_rocm_device_access()?;

                // TheRock (7.14+/10.x) has no pacman packages, and 10.x has no
                // apt/rpm repo. Install a private SDK venv, verify it, and
                // publish the new generation without altering the running SDK.
                use crate::installers::components::rocm::StagedTheRockSdk;
                let version = inst.effective_version();
                let index = inst
                    .pip_index_url()
                    .ok_or_else(|| anyhow::anyhow!("TheRock channel has no pip index"))?
                    .to_string();
                let venv_python =
                    std::env::var("ROCM_VENV_PYTHON").unwrap_or_else(|_| "3.12".to_string());
                let stage = StagedTheRockSdk::new(Path::new(ctx.user_home), version)?;
                let venv = stage.venv();
                let venv_arg = venv.to_str().context("ROCm SDK venv path is not UTF-8")?;
                let python = venv.join("bin/python");
                let python_arg = python.to_str().context("ROCm SDK Python path is not UTF-8")?;
                execute_native_command(
                    &therock_uv_command(vec!["venv".into(), "--python".into(), venv_python, venv_arg.into()]),
                    None,
                    sender,
                    &component.name,
                )?;
                let python_site = stage.python_site()?;
                execute_native_command(
                    &therock_uv_command(vec![
                        "pip".into(),
                        "install".into(),
                        "--python".into(),
                        python_arg.into(),
                        "--index-url".into(),
                        index,
                        inst.pip_requirement(),
                    ]),
                    None,
                    sender,
                    &component.name,
                )?;
                stage.publish_verified(&python_site)?;
                let _ = sender.send(InstallerEvent::Log(
                    format!("[native] ROCm {version} activated from {}", venv.display()),
                    false,
                ));
            } else if is_arch {
                // Arch/pacman path. The AUR helper (`yay`) MUST run as the
                // user — makepkg refuses root, and `yay` warns "Avoid running
                // yay as root/sudo". This branch therefore does NOT reuse the
                // sudo-wrapped package loop below; it runs a single user-space
                // `yay` and feeds its internal `sudo pacman` via SUDO_ASKPASS.
                let all_pkgs = inst.pacman_rocm_packages();
                let force_reinstall = is_force_reinstall();
                let pkgs_to_install = if force_reinstall {
                    all_pkgs.clone()
                } else {
                    let need_install = RocmInstaller::filter_already_installed_pacman(&all_pkgs);
                    if need_install.is_empty() {
                        let _ = sender.send(InstallerEvent::Log(
                            format!(
                                "[native] {} — all ROCm packages already installed, skipping",
                                component.name
                            ),
                            false,
                        ));
                        return Ok(None);
                    }
                    need_install
                };

                let _ = sender.send(InstallerEvent::Log(
                    format!(
                        "[native] {} — installing {} of {} ROCm packages via yay \
                         (user-space, non-interactive): {}",
                        component.name,
                        pkgs_to_install.len(),
                        all_pkgs.len(),
                        pkgs_to_install.join(", ")
                    ),
                    false,
                ));

                // Build a fully non-interactive `yay` command. `--noconfirm`
                // skips pacman + yay menus. `--sudoflags=-A` combined with
                // SUDO_ASKPASS hands the password to yay's internal sudo with
                // no TTY. Force-reinstall omits `--needed` so yay reinstalls in
                // place — the previous explicit `pacman -Rns` pre-removal was
                // removed: it aborted on dependency conflicts
                // (hip-runtime-amd/hipblaslt/migraphx/miopen-hip depend on the
                // ROCm libs) and was redundant, since `yay -S` without
                // `--needed` already reinstalls.
                let mut args = vec!["-S".to_string()];
                if !force_reinstall {
                    args.push("--needed".to_string());
                }
                args.push("--noconfirm".to_string());

                // Askpass guard — keeps the password file alive for the op.
                let askpass = sudo_pw.filter(|p| !p.is_empty()).and_then(|p| {
                    match crate::installers::common::askpass::Askpass::new(p) {
                        Ok(g) => Some(g),
                        Err(e) => {
                            let _ = sender.send(InstallerEvent::Log(
                                format!(
                                    "[native] {} — askpass setup failed ({e}); yay's \
                                     privileged steps may not authenticate",
                                    component.name
                                ),
                                true,
                            ));
                            None
                        }
                    }
                });
                let mut envs: Vec<(String, String)> = Vec::new();
                if let Some(ref ap) = askpass {
                    envs.push(("SUDO_ASKPASS".to_string(), ap.path().to_string()));
                    args.push("--sudoflags=-A".to_string());
                } else {
                    let _ = sender.send(InstallerEvent::Log(
                        format!(
                            "[native] {} — no sudo password supplied; yay will only \
                             authenticate if sudo is cached / passwordless",
                            component.name
                        ),
                        false,
                    ));
                }
                args.extend(pkgs_to_install);

                let yay_cmd = NativeCommand::Shell {
                    program: "yay".to_string(),
                    args,
                    env: envs,
                    working_dir: None,
                };
                // Pass sudo_pw = None: `execute_native_command` would otherwise
                // wrap the program in `sudo -S` (running yay as root → refused).
                execute_native_command(&yay_cmd, None, sender, &component.name)?;
            } else {
                let therock = rocm_channel.is_therock();
                let commands = if distro.uses_apt() {
                    if therock {
                        inst.therock_apt_commands(&distro)
                            .map_err(|e| anyhow::anyhow!(e))?
                    } else {
                        inst.apt_install_commands(&distro).map_err(|e| anyhow::anyhow!(e))?
                    }
                } else if distro.uses_dnf() || distro.uses_yum() {
                    if therock {
                        inst.therock_rpm_commands(&distro)
                            .map_err(|e| anyhow::anyhow!(e))?
                    } else {
                        // Validate actual support before constructing package URLs;
                        // Fedora release numbers are not RHEL major versions.
                        inst.repo_base_url(&distro).map_err(|e| anyhow::anyhow!(e))?;
                        let rhel_ver = distro.version().split('.').next().unwrap_or("9");
                        inst.dnf_install_commands(rhel_ver)
                    }
                } else if distro.uses_zypper() {
                    if therock {
                        inst.therock_rpm_commands(&distro)
                            .map_err(|e| anyhow::anyhow!(e))?
                    } else {
                        inst.zypper_install_commands()
                    }
                } else {
                    bail!(
                        "Unsupported distribution for ROCm installation: {} ({})",
                        distro.name(),
                        distro.id()
                    );
                };
                for pkg_cmd in &commands {
                    let native_cmd = NativeCommand::Package {
                        program: pkg_cmd.program.clone(),
                        args: pkg_cmd.args.clone(),
                    };
                    // Package commands may already include "sudo" as the program;
                    // don't double-wrap with sudo.
                    execute_native_command(&native_cmd, sudo_pw, sender, &component.name)?;
                }
            }

            // After successful ROCm install, create reboot marker when force-reinstalling
            if is_force_reinstall() {
                let marker_path = std::path::Path::new("/tmp/mlstack-reboot-required");
                let _ = std::fs::write(
                    marker_path,
                    "ROCm packages were reinstalled. Reboot required for kernel module changes.\n",
                );
                let _ = sender.send(InstallerEvent::Log(
                    "[native] ROCm — reboot recommended for kernel module changes".to_string(),
                    false,
                ));
            }

            // Ensure the user can actually access GPU compute devices: add to
            // render/video if missing. The original install_rocm.sh did
            // `sudo usermod -aG render,video "$target_user"`; the Rust port had
            // dropped it. Idempotent + system-aware (skips absent groups).
            if !wheel_sdk {
                ensure_user_in_groups(&["render", "video"], sudo_pw, sender, &component.name);
            }
        }

        // ── pytorch ───────────────────────────────────────────────────
        "pytorch" => {
            use crate::installers::components::pytorch::{InstallMethod, PyTorchConfig, PyTorchInstaller};
            let force = is_force_reinstall();
            let inst = PyTorchInstaller::new(PyTorchConfig {
                method: InstallMethod::Venv,
                python_bin: ctx.python_bin.to_string(),
                ..PyTorchConfig::default()
            });
            let runtime = ctx.rocm_runtime();
            let actual_version = runtime.actual_version.as_deref().ok_or_else(|| anyhow::anyhow!(
                "Cannot select a ROCm PyTorch wheel: no verified ROCm runtime version was found at {}. Install/configure ROCm first or provide a valid ROCM_PATH.", runtime.prefix
            ))?;
            let target = ctx.target_version.as_deref().filter(|v| is_explicit_update_target(Some(v)));
            let amd = inst.amd_wheel_plan(actual_version, target).map_err(anyhow::Error::msg)?;

            // Keep all installations scoped to the selected venv and its own
            // pip. Ignore config/env that could inject extra indexes or targets.
            let mut pip_env = common_env.clone();
            pip_env.retain(|(key, _)| key != "PIP_CONFIG_FILE");
            pip_env.push(("PIP_CONFIG_FILE".into(), "/dev/null".into()));
            // Own the build pins before Torch resolves its dependencies.
            // In particular, the 7.14 AMD index only publishes setuptools 81,
            // while the venv must keep its centrally owned 79.0.1.
            let managed_install = crate::installers::common::managed_python_install_command(ctx.python_bin);
            execute_native_command(
                &NativeCommand::from_shell_cmd(&managed_install.program, &managed_install.args, &pip_env),
                None, sender, &component.name,
            )?;
            let wheel_constraints = pytorch_dependency_constraints(
                ctx.python_bin, true, amd.as_ref().map(|_| actual_version),
            )?;
            let run = |cmd: &crate::installers::components::pytorch::PipCommand,
                       constraints: &tempfile::NamedTempFile| {
                let mut args = cmd.args.clone();
                args.extend(["--constraint".into(), constraints.path().to_string_lossy().into_owned()]);
                execute_native_command(
                    &NativeCommand::from_shell_cmd(&cmd.program, &args, &pip_env),
                    None, sender, &component.name,
                )
            };
            let isolate_legacy = |args: &mut Vec<String>| {
                args.insert(0, "-I".into());
                args.splice(3..3, ["--isolated".into(), "--disable-pip-version-check".into(), "--require-virtualenv".into()]);
            };

            // Do not purge first. Pip must resolve and prepare compatible
            // wheels before it replaces anything in the managed environment.
            let torch_pin = if let Some(plan) = amd {
                run(&plan.install, &wheel_constraints)?;
                if force && target.is_none() {
                    run(&plan.refresh, &wheel_constraints)?;
                }
                plan.torch_pin
            } else {
                let (major, rest) = actual_version.split_once('.').context("ROCm version has no minor release")?;
                let minor = rest.split('.').next().context("ROCm version has no minor release")?;
                let rocm_mm = format!("{major}.{minor}");
                let mut cmd = inst.build_legacy_install_command(&rocm_mm, false, target);
                isolate_legacy(&mut cmd.args);
                cmd.args.extend(["--only-binary".into(), "torch,torchvision,torchaudio".into()]);
                run(&cmd, &wheel_constraints)?;

                // Preserve exact installed ROCm pins during the optional
                // refresh and the subsequent PyPI auxiliary-dependency step.
                let mut probe = Command::new(ctx.python_bin);
                probe.args(["-I", "-B", "-c",
                    r"from importlib.metadata import version; print(*(version(x) for x in ('torch','torchvision','torchaudio')), sep='\n')"
                ]).stdout(Stdio::piped()).stderr(Stdio::piped());
                let output = crate::proc_util::run_command_timeout(&mut probe, "read installed PyTorch wheel versions", Duration::from_secs(15))
                    .filter(|out| out.status.success())
                    .context("Could not read installed ROCm PyTorch wheel metadata")?;
                let versions = std::str::from_utf8(&output.stdout)?.lines().collect::<Vec<_>>();
                let pins = ["torch", "torchvision", "torchaudio"].iter().zip(versions.iter())
                    .map(|(name, version)| format!("{name}=={version}")).collect::<Vec<_>>();
                if versions.len() != 3
                    || versions.iter().any(|v| v.is_empty() || !v.bytes().all(|b| b.is_ascii_alphanumeric() || b".+-_!".contains(&b)))
                    || !versions[0].split_once('+').is_some_and(|(_, local)| local.starts_with("rocm"))
                {
                    bail!("Selected environment did not install ROCm PyTorch from {}", inst.legacy_index_url_for_rocm(&rocm_mm));
                }
                if force && target.is_none() {
                    cmd.args.retain(|arg| !matches!(arg.as_str(), "torch" | "torchvision" | "torchaudio"));
                    cmd.args.extend(pins.iter().cloned());
                    cmd.args.extend(["--force-reinstall".into(), "--no-deps".into()]);
                    run(&cmd, &wheel_constraints)?;
                }
                pins[0].clone()
            };

            // Install auxiliary packages only after ROCm torch is present.
            // Constraint prevents PyPI replacing the validated ROCm flavor if
            // dependency resolution needs torch for torchsde.
            let mut constraint = pytorch_dependency_constraints(ctx.python_bin, false, None)?;
            writeln!(constraint, "{torch_pin}").context("Write ROCm Torch constraint")?;
            let mut deps_cmd = inst.build_common_deps_command(false);
            isolate_legacy(&mut deps_cmd.args);
            deps_cmd.args.retain(|arg| arg != "--upgrade");
            deps_cmd.args.push("--only-binary=:all:".into());
            run(&deps_cmd, &constraint)?;

            let managed_verify =
                crate::installers::common::managed_python_verify_command(ctx.python_bin);
            execute_native_command(
                &NativeCommand::from_shell_cmd(&managed_verify.program, &managed_verify.args, &[]),
                None,
                sender,
                &component.name,
            )?;
        }

        // ── triton ────────────────────────────────────────────────────
        "triton" => {
            use crate::installers::components::triton::{TritonConfig, TritonInstaller};

            let target = ctx.target_version.as_deref()
                .filter(|v| is_explicit_update_target(Some(v))).unwrap_or_default().trim();
            let state = inspect_triton_install(ctx.python_bin, &["check", target])?;
            let managed = crate::installers::common::managed_python_verify_command(ctx.python_bin);
            execute_native_command(
                &NativeCommand::from_shell_cmd(&managed.program, &managed.args, &[]),
                None, sender, &component.name,
            )?;
            if state.starts_with("reuse ") {
                let _ = sender.send(InstallerEvent::Log(
                    "[native] Triton: reusing the verified ROCm provider and its exact dependency pins".into(),
                    false,
                ));
                return Ok(None);
            }
            let snapshot = state.strip_prefix("stage ")
                .filter(|digest| digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()))
                .context("Invalid Triton preflight result; no packages were changed")?;

            let inst = TritonInstaller::new(TritonConfig {
                python_bin: ctx.python_bin.to_string(),
                gpu_arch: require_install_gpu_arch(ctx.env_exports, "Triton")?,
                rocm_channel: ctx.rocm_runtime().effective_channel.clone()
                    .unwrap_or_else(|| ctx.rocm_runtime().desired_channel.clone()),
                ..Default::default()
            });

            // Never use a user's existing clone or mutate global git config.
            // Keep the build, wheelhouse, cache and Python build dependencies
            // in one disposable directory on the installation filesystem.
            let stack = Path::new(ctx.user_home).join(".mlstack");
            let scratch = if stack.is_dir() { stack } else { std::env::temp_dir() };
            let work = tempfile::Builder::new().prefix("rusty-triton-").tempdir_in(scratch)?;
            let checkout = work.path().join("source");
            let wheelhouse = work.path().join("wheels");
            let build_env_dir = work.path().join("build-env");
            let build_python = build_env_dir.join("bin/python");
            let build_home = work.path().join("home");
            let build_tmp = work.path().join("tmp");
            for directory in [&wheelhouse, &build_home, &build_tmp] {
                fs::create_dir(directory)?;
            }
            let private_env = vec![
                ("HOME".into(), build_home.to_string_lossy().into_owned()),
                ("TMPDIR".into(), build_tmp.to_string_lossy().into_owned()),
                ("XDG_CACHE_HOME".into(), work.path().join("cache").to_string_lossy().into_owned()),
                ("TRITON_HOME".into(), work.path().join("triton-cache").to_string_lossy().into_owned()),
                ("PIP_CONFIG_FILE".into(), "/dev/null".into()),
            ];
            let checkout_arg = checkout.to_string_lossy();
            let branch = inst.select_branch().to_string();
            let clone_args = ["clone", "--depth", "1", "--single-branch", "--no-tags",
                "--branch", &branch, inst.git_clone_url(), &checkout_arg].map(str::to_string);
            execute_native_command(
                &NativeCommand::from_shell_cmd("git", &clone_args, &private_env),
                None, sender, &component.name,
            ).context("Could not check out the selected ROCm Triton branch")?;
            let detach_args = ["-C", &checkout_arg, "checkout", "--detach", "HEAD"].map(str::to_string);
            execute_native_command(
                &NativeCommand::from_shell_cmd("git", &detach_args, &private_env),
                None, sender, &component.name,
            ).context("Could not detach the exact staged Triton source revision")?;

            let build_env_arg = build_env_dir.to_string_lossy();
            let create_args = ["-I", "-m", "venv", "--without-pip", &build_env_arg].map(str::to_string);
            execute_native_command(
                &NativeCommand::from_shell_cmd(ctx.python_bin, &create_args, &private_env),
                None, sender, &component.name,
            )?;
            let python_arg = build_python.to_string_lossy();
            let mut tools_args = ["-I", "-m", "pip", "--isolated", "--python", &python_arg, "install",
                "--no-cache-dir", "--only-binary=:all:", "pip", "packaging", "pybind11"]
                .map(str::to_string).to_vec();
            tools_args.extend(crate::installers::common::MANAGED_PYTHON_PACKAGES.iter()
                .filter(|(name, _)| matches!(*name, "setuptools" | "wheel" | "cmake" | "ninja" | "scikit-build-core" | "pathspec"))
                .map(|(name, version)| format!("{name}=={version}")));
            execute_native_command(
                &NativeCommand::from_shell_cmd(ctx.python_bin, &tools_args, &private_env),
                None, sender, &component.name,
            )?;

            let mut build = inst.build_wheel_command(&checkout, &wheelhouse);
            build.env.extend(private_env);
            build.env.extend([
                ("MLSTACK_PYTHON_BIN".into(), python_arg.to_string()),
                ("UV_PYTHON".into(), python_arg.to_string()),
                ("PATH".into(), format!("{}:{}", build_env_dir.join("bin").display(),
                    std::env::var("PATH").unwrap_or_default())),
            ]);
            let build_env = native_rocm_build_env(ctx, &build.env)?;
            execute_native_command(
                &NativeCommand::from_shell_cmd_with_dir(
                    &python_arg, &build.args, &build_env, build.working_dir,
                ),
                None, sender, &component.name,
            ).context("Triton wheel build failed; the selected Python environment was not changed")?;

            let wheels: Vec<_> = fs::read_dir(&wheelhouse)?.collect::<std::io::Result<Vec<_>>>()?;
            let [wheel] = wheels.as_slice() else {
                bail!("Triton build did not produce exactly one wheel; no packages were changed");
            };
            let artifact = wheel.path();
            if !wheel.file_type()?.is_file()
                || artifact.extension().and_then(|ext| ext.to_str()) != Some("whl") {
                bail!("Triton build did not produce a regular wheel artifact");
            }
            let wheel = artifact.to_str().context("Triton wheel path is not valid UTF-8")?;
            if inspect_triton_install(ctx.python_bin, &["wheel", wheel, target, snapshot])? != "wheel accepted" {
                bail!("Triton wheel validation did not authorize installation");
            }

            let args = ["-I", "-m", "pip", "--isolated", "--require-virtualenv", "install",
                "--no-index", "--no-deps", wheel].map(str::to_string);
            let pip_env = [("PIP_CONFIG_FILE".into(), "/dev/null".into())];
            // Prove the candidate imports before changing the selected venv.
            execute_native_command(
                &NativeCommand::from_shell_cmd(&python_arg, &args, &pip_env),
                None, sender, &component.name,
            )?;
            if !inspect_triton_with_env(&python_arg, &["check", target], &build_env)?.starts_with("reuse ") {
                bail!("The privately staged Triton wheel could not expose a usable AMD backend; selected environment was not changed");
            }
            // Revalidate selected-env ownership after staging. After pip starts,
            // rollback only the exact artifact just installed by this run.
            inspect_triton_install(ctx.python_bin, &["wheel", wheel, target, snapshot])?;
            let install = execute_native_command(
                &NativeCommand::from_shell_cmd(ctx.python_bin, &args, &pip_env),
                None, sender, &component.name,
            ).and_then(|()| {
                let target_env = native_rocm_build_env(ctx, &[])?;
                let installed = inspect_triton_with_env(ctx.python_bin, &["check", target], &target_env)?;
                anyhow::ensure!(installed.starts_with("reuse "), "The installed Triton wheel did not expose a usable AMD backend");
                Ok(())
            });
            if let Err(error) = install {
                match inspect_triton_install(ctx.python_bin, &["rollback", wheel]) {
                    Ok(_) => return Err(error.context("failed Triton installation was rolled back")),
                    Err(rollback) => bail!("{error:#}; Triton rollback refused: {rollback:#}"),
                }
            }
        }

        // ── mpi4py ────────────────────────────────────────────────────
        "mpi4py" => {
            use crate::installers::components::mpi4py::{Mpi4PyConfig, Mpi4PyInstaller};
            let force = is_force_reinstall();
            let inst = Mpi4PyInstaller::new(Mpi4PyConfig {
                python_bin: ctx.python_bin.to_string(),
                force_reinstall: force,
                ..Mpi4PyConfig::default()
            });
            let distro = crate::installers::common::DistroFacade::detect();

            // Step 1: Install system MPI
            let cmd = inst.build_system_mpi_install_command(&distro);
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Step 2: pip install mpi4py
            let mpi_path = std::path::PathBuf::from("/usr");
            let cmd = inst.build_pip_install_command(&mpi_path);
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;
        }

        // ── deepspeed ─────────────────────────────────────────────────
        "deepspeed" => {
            use crate::installers::components::deepspeed::{DeepSpeedConfig, DeepSpeedInstaller};
            let force = is_force_reinstall();
            let config = DeepSpeedConfig {
                python_bin: ctx.python_bin.to_string(),
                force_reinstall: force,
                ..DeepSpeedConfig::default()
            };
            let inst = DeepSpeedInstaller::new(config);

            // Step 1: Install dependencies
            let deps_cmd = inst.build_deps_install_command();
            execute_native_command(
                &NativeCommand::Pip {
                    program: deps_cmd.program.clone(),
                    args: deps_cmd.args.clone(),
                },
                None,
                sender,
                &component.name,
            )?;

            // Step 2: Install DeepSpeed
            let install_cmd = inst.build_install_command();
            let install_args = pin_pip_requirement(
                install_cmd.args.clone(),
                "deepspeed",
                ctx.target_version.as_deref(),
            );
            execute_native_command(
                &NativeCommand::Pip {
                    program: install_cmd.program.clone(),
                    args: install_args,
                },
                None,
                sender,
                &component.name,
            )?;
        }

        // ── ml-stack-core ─────────────────────────────────────────────
        "ml-stack-core" => {
            use crate::installers::components::ml_stack::{MlStackConfig, MlStackInstaller};
            let inst = MlStackInstaller::new(MlStackConfig {
                python_bin: ctx.python_bin.to_string(),
                ..Default::default()
            });
            let distro = crate::installers::common::DistroFacade::detect();

            // Step 1: Install system dependencies
            let migraphx_cmd = inst.build_migraphx_install_command(&distro);
            execute_native_command(
                &NativeCommand::System {
                    program: migraphx_cmd.program.clone(),
                    args: migraphx_cmd.args.clone(),
                },
                sudo_pw,
                sender,
                &component.name,
            )?;

            let rccl_cmd = inst.build_rccl_install_command(&distro);
            execute_native_command(
                &NativeCommand::System {
                    program: rccl_cmd.program.clone(),
                    args: rccl_cmd.args.clone(),
                },
                sudo_pw,
                sender,
                &component.name,
            )?;

            // The distro package stays authoritative. Only the exact ROCm#6074
            // two-GPU failure triggers a sealed, stack-owned RCCL overlay.
            run_rccl_remediation(ctx, &component.name)?;

            let mpi_cmd = inst.build_mpi_install_command(&distro);
            execute_native_command(
                &NativeCommand::System {
                    program: mpi_cmd.program.clone(),
                    args: mpi_cmd.args.clone(),
                },
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Step 2: Clone Megatron into a fixed dir, then `pip install -e .` FROM that
            // dir. Previously the clone had no destination (landed in the inherited CWD)
            // and the pip step had no working_dir, so `pip install -e .` would target
            // whatever dir rusty-stack was launched from — not Megatron-LM.
            let megatron_dir = format!("{}/.mlstack/src/Megatron-LM", ctx.user_home);
            let megatron_clone = inst.build_megatron_clone_command(&megatron_dir);
            execute_native_command(
                &NativeCommand::System {
                    program: megatron_clone.program.clone(),
                    args: megatron_clone.args.clone(),
                },
                sudo_pw,
                sender,
                &component.name,
            )?;

            let megatron_install = inst.build_megatron_install_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd_with_dir(
                    &megatron_install.program,
                    &megatron_install.args,
                    &[],
                    Some(PathBuf::from(&megatron_dir)),
                ),
                None,
                sender,
                &component.name,
            )?;
        }

        // ── flash-attn-triton / flash-attn-ck ─────────────────────────
        // Both backends build from the SAME official ROCm/flash-attention repo.
        // CK is the repo's default backend; Triton is enabled via
        // FLASH_ATTENTION_TRITON_AMD_ENABLE. They install the identical
        // `flash_attn` package → mutually exclusive; only the last-installed is
        // active (tracked by ~/.mlstack/flash-attention/.backend).
        //   - triton: full forward + backward (recommended for RDNA3)
        //   - ck:     forward-only on RDNA3 (backward unimplemented —
        //             ROCm/composable_kernel#1434)
        "flash-attn" | "flash-attn-triton" | "flash-attn-ck" => {
            let force = is_force_reinstall();
            // The generic "flash-attn" id (e.g. from migration/update) defaults to
            // the recommended Triton backend.
            let is_triton = matches!(component.id.as_str(), "flash-attn" | "flash-attn-triton");
            let backend_name = if is_triton { "triton" } else { "ck" };

            let gpu_arch = require_install_gpu_arch(ctx.env_exports, "Flash Attention")?;
            let hsa_version = ctx.env_exports.get("HSA_OVERRIDE_GFX_VERSION")
                .filter(|value| !value.trim().is_empty()).cloned();

            let target_dir = format!("{}/.mlstack/flash-attention", ctx.user_home);

            git_clone_or_pull(
                "https://github.com/ROCm/flash-attention.git",
                &target_dir,
                &[],
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Fix ownership if cloned with sudo
            fix_directory_ownership(&target_dir, sudo_pw, sender);

            // Add safe.directory for git operations
            let safe_dir_cmd = NativeCommand::from_shell_cmd(
                "git",
                &[
                    "config".to_string(),
                    "--global".to_string(),
                    "--add".to_string(),
                    "safe.directory".to_string(),
                    target_dir.clone(),
                ],
                &[],
            );
            let _ = execute_native_command(&safe_dir_cmd, None, sender, &component.name);

            // Flash Attention's real build/runtime deps — einops, ninja, packaging,
            // psutil — are NOT guaranteed by the dep graph (get_dependencies =
            // [pytorch, rocm]; no deepspeed), so install them explicitly first.
            // None are CUDA runtime packages, and the universal pip chokepoint still
            // blocks nvidia-*/cuda*. torch itself comes from the pytorch dependency.
            let fa_deps_args = vec![
                "-m".to_string(),
                "pip".to_string(),
                "install".to_string(),
                "--break-system-packages".to_string(),
                "einops".to_string(),
                "ninja".to_string(),
                "packaging".to_string(),
                "psutil".to_string(),
            ];
            execute_native_command(
                &NativeCommand::Shell {
                    program: ctx.python_bin.to_string(),
                    args: fa_deps_args,
                    env: vec![],
                    working_dir: None,
                },
                None, // pip runs as user, not sudo
                sender,
                &component.name,
            )?;

            // --no-deps on the FA package itself: with einops/ninja/packaging/psutil
            // now installed explicitly + torch from pytorch, --no-deps scopes this to
            // flash_attn and can NEVER pull a CUDA torch to satisfy a torch requirement.
            // -v surfaces ninja/compiler output (e.g. "[N/M] Compiling …") so the
            // build log is detailed AND parse_progress can drive the bar with real
            // per-TU progress instead of pip's opaque "still running…" heartbeat.
            let mut pip_args = vec![
                "-m".to_string(),
                "pip".to_string(),
                "install".to_string(),
                "-v".to_string(),
                "--no-build-isolation".to_string(),
                "--no-deps".to_string(),
                "--break-system-packages".to_string(),
                ".".to_string(),
            ];
            if force {
                pip_args.push("--force-reinstall".to_string());
            }

            let mut pip_env = vec![
                ("GPU_ARCH".to_string(), gpu_arch.clone()),
                ("PYTORCH_ROCM_ARCH".to_string(), gpu_arch),
                ("ROCM_PATH".into(), ctx.rocm_runtime().prefix.clone()),
            ];
            if let Some(value) = hsa_version {
                pip_env.push(("HSA_OVERRIDE_GFX_VERSION".to_string(), value));
            }
            if is_triton {
                // Triton backend opt-in (full forward + backward on RDNA3/4).
                pip_env.push((
                    "FLASH_ATTENTION_TRITON_AMD_ENABLE".to_string(),
                    "TRUE".to_string(),
                ));
            } else {
                // CK backend (repo default — Triton flag omitted). The
                // composable-kernel compile is RAM-heavy; cap parallel jobs so
                // builds don't OOM on boxes with <96 GB RAM.
                let jobs = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(8);
                pip_env.push(("MAX_JOBS".to_string(), jobs.to_string()));
            }

            execute_native_command(
                &NativeCommand::Shell {
                    // Managed interpreter (~/.mlstack/global) — same value the
                    // config was built with. NEVER bare system python3.
                    program: ctx.python_bin.to_string(),
                    args: pip_args,
                    env: native_rocm_build_env(ctx, &pip_env)?,
                    working_dir: Some(PathBuf::from(&target_dir)),
                },
                None, // pip must run as user, not sudo
                sender,
                &component.name,
            )?;

            // Record the active backend so detection is HONEST: "installed" requires
            // `flash_attn` importable AND a known-backend marker. Only the
            // last-installed backend reports installed (mutual exclusivity). The
            // marker is part of the detection contract, so a write failure MUST fail
            // the install — otherwise the package is installed but untrackable.
            let marker = PathBuf::from(&target_dir).join(".backend");
            std::fs::write(&marker, backend_name).map_err(|err| {
                anyhow::anyhow!(
                    "{}: failed to write Flash Attention backend marker {}: {} \
                     — package installed but untrackable; failing install",
                    component.name,
                    marker.display(),
                    err
                )
            })?;
        }

        // ── repair-stack ──────────────────────────────────────────────
        // VAL-INSTALL-051: Repair dispatches to native Rust installer
        // modules for each step, not bash scripts.
        "repair-stack" => {
            use crate::installers::components::repair::RepairInstaller;
            let repair_ids = RepairInstaller::native_component_ids();

            let _ = sender.send(InstallerEvent::Log(
                "[native] Starting ML Stack repair (8 steps via native installers)...".to_string(),
                false,
            ));

            for step_id in &repair_ids {
                // Build a synthetic Component for the sub-installer
                // and dispatch through run_native_installer recursively.
                let sub_component = Component {
                    id: (*step_id).to_string(),
                    name: (*step_id).to_string(),
                    description: String::new(),
                    script: String::new(),
                    category: Category::Core,
                    required: true,
                    selected: true,
                    installed: false,
                    progress: 0.0,
                    estimate: String::new(),
                    needs_sudo: component.needs_sudo,
                    experimental: false,
                    note: None,
                };

                let _ = sender.send(InstallerEvent::Progress {
                    component_id: component.id.clone(),
                    progress: 0.5,
                    message: format!("Repairing {}...", step_id),
                });

                if let Err(err) = run_native_installer(&sub_component, ctx) {
                    // Log but continue — repair tries all steps
                    let _ = sender.send(InstallerEvent::Log(
                        format!("[native] Repair step '{}' failed: {}", step_id, err),
                        false,
                    ));
                }
            }
        }

        "rccl-repair" => {
            run_rccl_remediation(ctx, &component.name)?;
        }

        // ── megatron ──────────────────────────────────────────────────
        "megatron" => {
            use crate::installers::components::megatron::{MegatronConfig, MegatronInstaller};
            let force = is_force_reinstall();
            let inst = MegatronInstaller::new(MegatronConfig {
                python_bin: ctx.python_bin.to_string(),
                force_reinstall: force,
                ..MegatronConfig::default()
            });

            // Step 1: Install dependencies
            for dep_pkg in &["ninja", "packaging", "wheel"] {
                let cmd = inst.build_dep_install_command(dep_pkg);
                execute_native_command(
                    &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                    None,
                    sender,
                    &component.name,
                )?;
            }

            // Step 2: git clone (idempotent — pulls if already exists)
            let clone_cmd = inst.build_git_clone_command();
            let clone_target_str = clone_cmd.args.last().cloned().unwrap_or_default();
            git_clone_or_pull(
                "https://github.com/NVIDIA/Megatron-LM.git",
                &clone_target_str,
                &[],
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Step 2b: Fix ownership — git_clone_or_pull runs with sudo, leaving
            // the tree root-owned. pip install -e . runs as the user and must
            // create megatron_core.egg-info in the clone dir; without chown it
            // fails "could not create 'megatron_core.egg-info': Permission denied".
            // (Mirrors the aiter installer's post-clone chown.)
            let run_user = std::env::var("SUDO_USER")
                .or_else(|_| std::env::var("USER"))
                .unwrap_or_default();
            if !run_user.is_empty() {
                let chown_cmd = NativeCommand::from_shell_cmd(
                    "chown",
                    &[
                        "-R".to_string(),
                        format!("{run_user}:{run_user}"),
                        clone_target_str.clone(),
                    ],
                    &[],
                );
                let _ = execute_native_command(&chown_cmd, sudo_pw, sender, &component.name);
            }

            // Step 3: Remove stale egg-info directories that may be root-owned
            // from a prior sudo install. Without this, `pip install -e .` fails with
            // "Cannot update time stamp of directory 'megatron_core.egg-info'".
            let clone_target_path = PathBuf::from(&clone_target_str);
            if let Ok(entries) = std::fs::read_dir(&clone_target_path) {
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let name_str = name.to_string_lossy();
                    if name_str.ends_with(".egg-info") {
                        let egg_path = entry.path();
                        // Try plain remove first
                        if std::fs::remove_dir_all(&egg_path).is_err() {
                            // Root-owned: try sudo rm -rf
                            let rm_cmd = NativeCommand::from_shell_cmd(
                                "rm",
                                &["-rf".to_string(), egg_path.to_string_lossy().to_string()],
                                &[],
                            );
                            let _ =
                                execute_native_command(&rm_cmd, sudo_pw, sender, &component.name);
                        }
                    }
                }
            }

            // Step 4: pip install (uses working_dir to run in the cloned Megatron-LM dir)
            let cmd = inst.build_pip_install_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd_with_dir(
                    &cmd.program,
                    &cmd.args,
                    &cmd.env,
                    cmd.working_dir.clone(),
                ),
                None,
                sender,
                &component.name,
            )?;

            // Step 5: Install filtered Megatron requirements without CUDA/NVIDIA deps.
            let requirements_candidates = [
                clone_target_path
                    .join("requirements")
                    .join("requirements.txt"),
                clone_target_path.join("requirements.txt"),
                clone_target_path
                    .join("requirements")
                    .join("requirements_amd.txt"),
            ];
            for req_path in requirements_candidates.iter().filter(|p| p.exists()) {
                let filtered = match filter_cuda_requirements(&req_path.to_string_lossy()) {
                    Ok(f) => f,
                    Err(e) => {
                        let _ = sender.send(InstallerEvent::Log(
                            format!(
                                "[native] WARN: could not read Megatron requirements {}: {e} — skipping requirements install",
                                req_path.display()
                            ),
                            true,
                        ));
                        anyhow::bail!(
                            "failed to read Megatron requirements {}: {e}",
                            req_path.display()
                        );
                    }
                };
                if filtered.is_empty() {
                    continue;
                }
                let tmp_dir = std::env::temp_dir().join("rusty-stack-megatron");
                let _ = std::fs::create_dir_all(&tmp_dir);
                let filtered_path = tmp_dir.join("requirements_filtered.txt");
                std::fs::write(&filtered_path, &filtered).with_context(|| {
                    format!(
                        "Failed to write filtered Megatron requirements to {:?}",
                        filtered_path
                    )
                })?;
                let filtered_path_str = filtered_path.to_string_lossy().to_string();
                let filtered_cmd = inst.build_requirements_install_command(&filtered_path_str);
                execute_native_command(
                    &NativeCommand::from_shell_cmd(
                        &filtered_cmd.program,
                        &filtered_cmd.args,
                        &filtered_cmd.env,
                    ),
                    None,
                    sender,
                    &component.name,
                )?;
                let _ = std::fs::remove_file(&filtered_path);
                break;
            }
        }

        // ── freetoken ─────────────────────────────────────────────────
        // MoE-offload serving engine in a DEDICATED venv: its pins
        // (transformers>=5.5, numpy<2.5) are ahead of the co-installed
        // vllm/megatron set in the global env, and a serving engine must not
        // perturb the training stack. venv python + torch come from the core
        // installers' managed base and ROCm wheel index.
        "freetoken" => {
            use crate::installers::components::freetoken::{FreetokenConfig, FreetokenInstaller};
            let force = is_force_reinstall();
            // A TempDir gives every attempt a distinct final path (venv
            // launchers embed it). Dropping it on any failure cleans only this
            // attempt; retain it only after activation succeeds.
            let generation = crate::installers::components::freetoken::FreetokenGenerationCandidate::new(
                Path::new(ctx.user_home),
            )
            .context("Failed to allocate unique FreeToken generation directory")?;
            let install_venv = generation.venv_dir.clone();
            let install_clone = generation.clone_dir.clone();
            let inst = FreetokenInstaller::new(FreetokenConfig {
                python_bin: ctx.python_bin.to_string(),
                venv_dir: Some(install_venv),
                clone_dir: Some(install_clone),
                force_reinstall: force,
                ..FreetokenConfig::default()
            });
            let venv_dir = inst.config.venv_dir();
            let venv_python = inst.config.venv_python();
            let clone_dir = inst.config.clone_dir();

            // Every install stages into a unique, versioned target. Never
            // modify a working generation before candidate verification. A
            // stale/colliding candidate from an interrupted run fails closed.
            if venv_dir.exists() || clone_dir.exists() {
                bail!("FreeToken candidate path unexpectedly exists; refusing destructive force reinstall");
            }

            // Step 1: create the dedicated venv (uv preferred: the managed
            // python is a uv build whose stdlib venv is broken)
            if !venv_python.exists() {
                let uv_available = crate::installers::common::command_exists("uv");
                let cmd = inst.build_venv_create_command(uv_available);
                execute_native_command(
                    &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                    None,
                    sender,
                    &component.name,
                )?;
            }

            // Step 2: ROCm torch FIRST so every later dep resolves against it
            let torch_cmd = inst.build_torch_install_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&torch_cmd.program, &torch_cmd.args, &torch_cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Step 3: curated runtime deps (no torch/triton — owned by step 2;
            // no NVIDIA extras — Triton fallbacks in-repo)
            let deps_cmd = inst.build_deps_install_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&deps_cmd.program, &deps_cmd.args, &deps_cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Step 3b: flashlib --no-deps (its CUDA-target metadata would
            // drag nvidia-cutlass-dsl -> cuda-python; the slot_cache path
            // FreeToken uses is pure Triton and lazily loaded)
            let flashlib_cmd = inst.build_flashlib_install_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(
                    &flashlib_cmd.program,
                    &flashlib_cmd.args,
                    &flashlib_cmd.env,
                ),
                None,
                sender,
                &component.name,
            )?;

            // Step 4: clone the ROCm fork on its configured branch (idempotent)
            let clone_target_str = clone_dir.to_string_lossy().to_string();
            // R42: the branch is not optional. A bare `git_clone_or_pull` clones
            // the remote default and, on reuse, updates whatever branch a prior
            // run left checked out — then the (ignored) checkout below could fail
            // on local changes and pip would build `main`, without the HIP code,
            // reporting success as the wrong artifact. Clone/pull the configured
            // branch explicitly and abort BEFORE pip when git cannot select it.
            git_clone_or_pull_branch(
                &inst.config.repo_url,
                &clone_target_str,
                &inst.config.branch,
                sudo_pw,
                sender,
                &component.name,
            )?;
            let run_user = std::env::var("SUDO_USER")
                .or_else(|_| std::env::var("USER"))
                .unwrap_or_default();
            if !run_user.is_empty() {
                let chown_cmd = NativeCommand::from_shell_cmd(
                    "chown",
                    &[
                        "-R".to_string(),
                        format!("{run_user}:{run_user}"),
                        clone_target_str.clone(),
                    ],
                    &[],
                );
                let _ = execute_native_command(&chown_cmd, sudo_pw, sender, &component.name);
            }

            // Step 5: build + install freetoken (--no-deps; extensions compile
            // through the fork's HIP shim) with GPU arch identity from the env
            let gpu_arch = require_install_gpu_arch(&ctx.env_exports, "freetoken")?;
            let hsa_version = ctx
                .env_exports
                .get("HSA_OVERRIDE_GFX_VERSION")
                .map(String::as_str)
                .filter(|version| !version.trim().is_empty());
            let rocm_prefix = ctx.rocm_runtime().prefix.clone();
            let pip_cmd = inst.build_pip_install_command_for_runtime(
                &gpu_arch,
                hsa_version,
                &rocm_prefix,
            );
            execute_native_command(
                &NativeCommand::from_shell_cmd_with_dir(
                    &pip_cmd.program,
                    &pip_cmd.args,
                    &pip_cmd.env,
                    pip_cmd.working_dir.clone(),
                ),
                None,
                sender,
                &component.name,
            )?;

            // Step 6: install-time HIP smoke test (import + backend resolution
            // + pinned identity + LRU slot cache), timeout-guarded
            let smoke_cmd = inst.build_smoke_test_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&smoke_cmd.program, &smoke_cmd.args, &smoke_cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Publish the launcher only after the installed venv passes its
            // smoke test. Stage beside the destination and rename atomically,
            // so a failed chmod/write keeps any prior working launcher intact.
            let bin_dir = PathBuf::from(ctx.user_home).join(".mlstack").join("bin");
            std::fs::create_dir_all(&bin_dir).with_context(|| {
                format!("Failed to create FreeToken launcher directory {bin_dir:?}")
            })?;
            let launcher_path = bin_dir.join("ft");
            if let Ok(meta) = std::fs::symlink_metadata(&launcher_path) {
                if !meta.is_file() {
                    bail!(
                        "refusing to replace non-file FreeToken launcher path {}",
                        launcher_path.display()
                    );
                }
                let current = std::fs::read_to_string(&launcher_path).with_context(|| {
                    format!(
                        "refusing to replace unreadable launcher {}",
                        launcher_path.display()
                    )
                })?;
                if !current.contains("rusty-stack freetoken launcher") {
                    bail!(
                        "refusing to replace unrelated FreeToken launcher {}",
                        launcher_path.display()
                    );
                }
            }
            let staging = bin_dir.join(format!(".ft.{}.tmp", std::process::id()));
            std::fs::write(&staging, inst.launcher_script())
                .with_context(|| format!("Failed to stage FreeToken launcher at {staging:?}"))?;
            if let Err(err) = make_launcher_executable(&staging, &component.name) {
                let _ = std::fs::remove_file(&staging);
                return Err(err);
            }
            let candidate_check = crate::installers::components::freetoken::freetoken_candidate_help_command(
                &venv_dir,
                Path::new(ctx.user_home),
            );
            if let Err(error) = execute_native_command(
                &NativeCommand::from_shell_cmd(
                    &candidate_check.program,
                    &candidate_check.args,
                    &candidate_check.env,
                ),
                None,
                sender,
                &component.name,
            ) {
                let _ = std::fs::remove_file(&staging);
                return Err(error).context(format!(
                    "FreeToken candidate entry point {:?} failed bounded --help verification",
                    inst.config.launcher_target()
                ));
            }
            // Adopt a working legacy install before replacing its direct shim
            // with the receipt dispatcher. Failed receipt creation leaves the
            // old launcher untouched; later publication failures keep a receipt
            // for the old pair, so the dispatcher still routes to it.
            let ft_home = Path::new(ctx.user_home);
            if crate::installers::components::freetoken::freetoken_active_generation(ft_home).is_none() {
                let legacy_venv = crate::installers::components::freetoken::freetoken_resolved_venv_dir(ft_home);
                if crate::installers::components::freetoken::launcher_receipt_present_at(ft_home, &legacy_venv) {
                    let legacy_clone = ft_home.join(".mlstack/freetoken");
                    crate::installers::components::freetoken::publish_freetoken_generation(
                        ft_home, &legacy_venv, &legacy_clone, &format!("{}-legacy", std::process::id()),
                    ).with_context(|| "Failed to preserve legacy FreeToken generation before dispatcher upgrade".to_string())?;
                }
            }
            std::fs::rename(&staging, &launcher_path).with_context(|| {
                format!("Failed to atomically publish FreeToken launcher to {launcher_path:?}")
            })?;
            // One atomic receipt is the generation switch. The stable launcher,
            // status probes, registry lookup and uninstall all resolve through
            // this same verified venv/clone pair. A failed receipt write leaves
            // the previous active generation intact.
            crate::installers::components::freetoken::publish_freetoken_generation(
                Path::new(ctx.user_home),
                &venv_dir,
                &clone_dir,
                &std::process::id().to_string(),
            )
            .with_context(|| {
                format!(
                    "Failed to activate verified FreeToken generation (venv {}, clone {})",
                    venv_dir.display(),
                    clone_dir.display()
                )
            })?;
            generation.retain();
        }

        // ── vllm ──────────────────────────────────────────────────────
        "vllm" => {
            use crate::installers::components::vllm_multi::{VllmConfig, VllmInstaller};
            let vllm_force = is_force_reinstall();
            let inst = VllmInstaller::new(VllmConfig {
                python_bin: ctx.python_bin.to_string(),
                ..Default::default()
            });

            // Step 0: build tools (cmake/ninja/wheel/setuptools/patchelf) for the
            // source compile of vLLM's C/HIP extensions.
            let cmd = inst.build_tools_install_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Resolve the vLLM version per the user's supply-chain gate (default:
            // skip the newest release = lag 1). Queries PyPI for releases + dates,
            // picks the newest satisfying the version-lag + age policy. Falls back
            // to a pinned constant if PyPI is unreachable.
            // An update apply installs exactly the planned (reviewed) version;
            // opaque targets (`latest`, `installed`) are not versions — the
            // policy resolver picks a real release instead.
            let vllm_version = match ctx.target_version.as_deref() {
                Some(v) if is_explicit_update_target(Some(v)) => v.trim().to_string(),
                _ => inst.resolve_version_with_policy(
                    ctx.vllm_version_lag,
                    ctx.vllm_version_min_age_days,
                ),
            };
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[native] vLLM: selected {vllm_version} (gate: lag={}, min_age_days={}) — \
                     building from source (ROCm, env torch)",
                    ctx.vllm_version_lag, ctx.vllm_version_min_age_days
                ),
                false,
            ));
            // Build vLLM FROM SOURCE against the env's torch (--no-deps so pip
            // never swaps torch; --no-build-isolation compiles against the
            // installed torch). Pinned + VLLM_VERSION_OVERRIDE so metadata matches
            // the sdist filename (no +rocmNNN cascade). Heavy compile.
            let mut cmd = inst.build_source_install_command(&vllm_version);
            if vllm_force {
                // The no-deps resolver must build the replacement before it
                // changes the existing installation; never remove it first.
                cmd.args.push("--force-reinstall".into());
            }
            let build_env = native_rocm_build_env(ctx, &cmd.env)?;
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &build_env),
                None,
                sender,
                &component.name,
            )?;

            // Step 2: versioned runtime deps (mistral-common, openai-harmony,
            // triton-kernels, outlines-core, xgrammar, llguidance) — none pin
            // torch, so the env torch stays intact.
            let cmd = inst.build_versioned_deps_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Step 3: core runtime deps (accelerate, fastapi, transformers, …).
            let cmd = inst.build_deps_install_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Step 4: fail loud if the explicit --no-deps closure is incomplete.
            // This is read-only: it prevents a false "vLLM completed" without
            // letting pip mutate torch/ROCm/NVIDIA/CUDA dependencies.
            let cmd = inst.build_integrity_check_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Step 5: managed launcher `~/.mlstack/bin/vllm-serve` — a raw
            // `vllm serve` in the operator shell dies in mp-spawn unpickling
            // under the RCCL overlay sitecustomize (2026-08-27 EngineCore).
            let python = Path::new(ctx.python_bin);
            let managed = crate::platform::environment::managed_venv_dir_for_python(python)
                .context("vLLM launcher requires a validated Rusty-managed target")?;
            let global = Path::new(ctx.user_home).canonicalize()?.join(".mlstack/global");
            let bin_dir = if managed == global {
                global.parent().expect("managed global env has parent").join("bin")
            } else {
                managed.join("bin")
            };
            std::fs::create_dir_all(&bin_dir)?;
            let launcher_path = bin_dir.join("vllm-serve");
            if let Ok(meta) = std::fs::symlink_metadata(&launcher_path) {
                anyhow::ensure!(meta.is_file()
                    && std::fs::read_to_string(&launcher_path)?.contains("rusty-stack vLLM launcher"),
                    "refusing to replace an unrelated launcher {}", launcher_path.display());
            }
            let v_inst = crate::installers::components::vllm_multi::VllmInstaller::new(
                crate::installers::components::vllm_multi::VllmConfig {
                    python_bin: ctx.python_bin.to_string(),
                    ..Default::default()
                },
            );
            use std::io::Write;
            let mut staged = tempfile::NamedTempFile::new_in(&bin_dir)?;
            staged.write_all(v_inst.launcher_script().as_bytes())?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                staged.as_file().set_permissions(std::fs::Permissions::from_mode(0o755))?;
            }
            staged.persist(&launcher_path)?;
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[native] vLLM managed launcher written to {}",
                    launcher_path.display()
                ),
                false,
            ));
        }

        // ── aiter ─────────────────────────────────────────────────────
        "aiter" => {
            use crate::installers::components::aiter::{AiterConfig, AiterInstaller};
            let detected_gpu_arch = require_install_gpu_arch(ctx.env_exports, "AITER")?;
            let inst = AiterInstaller::new(AiterConfig {
                python_bin: ctx.python_bin.to_string(),
                gpu_arch: detected_gpu_arch,
                rocm_version: ctx.rocm_runtime().actual_version.clone().unwrap_or_default(),
                ..Default::default()
            });
            // Verify managed pins before fetching source or beginning the AITER transaction.
            let verify = crate::installers::common::managed_python_verify_command(ctx.python_bin);
            execute_native_command(
                &NativeCommand::from_shell_cmd(&verify.program, &verify.args, &[]),
                None,
                sender,
                &component.name,
            )?;
            let expected = ctx.target_version.as_deref()
                .filter(|_| is_explicit_update_target(ctx.target_version.as_deref()))
                .unwrap_or_default();
            let stage = tempfile::Builder::new().prefix("rusty-aiter-").tempdir()?;
            let force = is_force_reinstall();
            let run_transaction = |mode: &str| -> Result<()> {
                let cmd = inst.build_wheel_transaction_command(mode, stage.path(), expected, force);
                let build_env = native_rocm_build_env(ctx, &cmd.env)?;
                execute_native_command(
                    &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &build_env),
                    None, sender, &component.name,
                )
            };
            // Check the selected environment before fetching any source. Clone
            // into this transaction's directory: never reset an existing fork.
            run_transaction("preflight")?;
            if !stage.path().join("reuse").is_file() {
                let mut clone = vec!["clone".into(), "--recursive".into()];
                if !expected.is_empty() {
                    let public = expected.split('+').next().unwrap_or(expected);
                    clone.extend(["--branch".into(), format!("v{public}")]);
                }
                clone.extend([
                    "--".into(),
                    inst.git_clone_url().into(),
                    stage.path().join("source").to_string_lossy().into_owned(),
                ]);
                execute_native_command(
                    &NativeCommand::from_shell_cmd("git", &clone, &[]),
                    None, sender, &component.name,
                )?;
                run_transaction("install")?;
            }
        }
        "vllm-studio" => {
            use crate::installers::components::vllm_studio::{
                VllmStudioConfig, VllmStudioInstaller,
            };
            let inst = VllmStudioInstaller::new(VllmStudioConfig {
                python_bin: ctx.python_bin.to_string(),
                ..Default::default()
            });

            // Step 1: git clone (idempotent — pulls if already exists)
            let clone_cmd = inst.build_git_clone_command();
            let target_dir = clone_cmd.args.last().cloned().unwrap_or_default();
            git_clone_or_pull(
                inst.repo_url(),
                &target_dir,
                &[],
                None,
                sender,
                &component.name,
            )?;

            // Step 2: Install packages
            let pkg_mgr = if crate::installers::common::utils::command_exists("npm") {
                "npm"
            } else {
                "yarn"
            };
            let cmd = inst.build_pkg_install_command(pkg_mgr);
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Step 3: Build frontend (non-fatal — build script may not exist yet)
            // Run from the frontend/ subdirectory where package.json with "build" script lives.
            let frontend_dir = PathBuf::from(&target_dir).join("frontend");
            let cmd = inst.build_frontend_build_command(pkg_mgr);
            let build_result = execute_native_command(
                &NativeCommand::from_shell_cmd_with_dir(
                    &cmd.program,
                    &cmd.args,
                    &cmd.env,
                    Some(frontend_dir),
                ),
                None,
                sender,
                &component.name,
            );
            if let Err(err) = build_result {
                let _ = sender.send(InstallerEvent::Log(
                    format!(
                        "[native] [WARN] {} frontend build failed (non-fatal): {}",
                        component.name, err
                    ),
                    false,
                ));
            }
        }

        // ── comfyui ───────────────────────────────────────────────────
        "comfyui" => {
            use crate::installers::components::comfyui::{ComfyuiConfig, ComfyuiInstaller};
            let comfy_python = ctx.python_bin.to_string();
            let inst = ComfyuiInstaller::new(ComfyuiConfig {
                python_bin: comfy_python.clone(),
                ..Default::default()
            });

            // Step 1: Check PyTorch
            let cmd = inst.build_pytorch_check_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Step 2: git clone (idempotent — pulls if already exists)
            let clone_cmd = inst.build_git_clone_command();
            let target_dir = clone_cmd.args.last().cloned().unwrap_or_default();
            git_clone_or_pull(
                inst.repo_url(),
                &target_dir,
                &[],
                None,
                sender,
                &component.name,
            )?;

            // Step 3: pip install — filter requirements to exclude CUDA deps.
            // (Stage 2 tenet: no nvidia deps EVER. ComfyUI previously installed
            // requirements.txt verbatim, which could pull xformers/flash-attn
            // CUDA wheels. The ROCm torch is already present, so torch lines are
            // stripped and reused, not reinstalled from a CUDA index.)
            let req_path = format!("{}/requirements.txt", target_dir);
            if std::path::Path::new(&req_path).exists() {
                let requirements_snapshot = std::fs::read(&req_path).with_context(|| {
                    format!("Failed to snapshot ComfyUI requirements {req_path}")
                })?;
                use sha2::Digest as _;
                let requirements_hash = sha2::Sha256::digest(&requirements_snapshot)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>();
                let snapshot_text = std::str::from_utf8(&requirements_snapshot)
                    .with_context(|| format!("ComfyUI requirements are not UTF-8: {req_path}"))?;
                // Filter and parse the immutable bytes already hashed above.
                // Never re-open the source to construct pip's effective input.
                let filtered =
                    crate::installers::common::nvidia_blocklist::filter_requirements(snapshot_text);
                // Rusty-owned extras (Node Manager) ride the same guarded
                // pipeline: resolver co-satisfies them with upstream's own
                // pins (comfy-kitchen etc.), reconcile restores any drift to
                // centrally owned packages afterwards.
                let combined_requirements =
                    crate::installers::components::comfyui::prepare_requirements(
                        &comfy_python,
                        &filtered,
                    )
                    .with_context(|| {
                        "ComfyUI requirements could not be parsed by target Python packaging"
                    })?;
                {
                    // Keep the immutable, validated requirements beside the
                    // source. The parser rejects pip directives, so no other
                    // mutable file can bypass the checked input.
                    let filtered_path = std::path::Path::new(&target_dir).join(format!(
                        ".mlstack-requirements-{}-{}.txt",
                        std::process::id(),
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_nanos()
                    ));
                    std::fs::write(&filtered_path, &combined_requirements).with_context(|| {
                        format!(
                            "Failed to write filtered requirements to {:?}",
                            filtered_path
                        )
                    })?;
                    let filtered_path_str = filtered_path.to_string_lossy().to_string();
                    let _ = sender.send(InstallerEvent::Log(
                        format!(
                            "[native] Installing filtered requirements + managed extras (CUDA deps excluded) from {}",
                            req_path
                        ),
                        false,
                    ));
                    // Close the check/install race: if the repo source moved
                    // since the bytes used for this exact pip input were read,
                    // refuse rather than install an already-obsolete snapshot.
                    if std::fs::read(&req_path)? != requirements_snapshot {
                        let _ = std::fs::remove_file(&filtered_path);
                        anyhow::bail!("ComfyUI requirements changed before dependency installation; retry the install");
                    }
                    let cmd = inst.build_pip_install_command(&filtered_path_str);
                    let install_result = execute_native_command(
                        &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                        None,
                        sender,
                        &component.name,
                    );
                    let _ = std::fs::remove_file(&filtered_path);
                    install_result?;

                    // Record requirements fingerprint so the launcher drift
                    // guard can refuse launches over un-synced source updates.
                    let current = std::fs::read(&req_path).with_context(|| {
                        format!("Failed to verify ComfyUI requirements {req_path}")
                    })?;
                    let current_hash = sha2::Sha256::digest(&current)
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect::<String>();
                    if current_hash != requirements_hash {
                        anyhow::bail!("ComfyUI requirements changed during dependency installation; preserving previous drift baseline");
                    }
                    crate::installers::components::comfyui::write_requirements_baseline(
                        std::path::Path::new(&target_dir),
                        &requirements_hash,
                    )
                    .with_context(|| {
                        "Failed to atomically publish ComfyUI requirements baseline"
                    })?;
                } // managed-extras block
            } else {
                let _ = sender.send(InstallerEvent::Log(
                    "[native] [WARN] ComfyUI requirements.txt not found, managed extras still installed below".to_string(),
                    false,
                ));
                // requirements.txt missing entirely: install ONLY the Rusty
                // extra so node-manager presence never depends on upstream.
                let combined_requirements =
                    crate::installers::components::comfyui::prepare_requirements(&comfy_python, "")
                        .with_context(|| {
                            "target Python packaging is unavailable for ComfyUI managed extras"
                        })?;
                let tmp_dir = std::env::temp_dir().join("rusty-stack-comfyui");
                std::fs::create_dir_all(&tmp_dir)?;
                let filtered_path =
                    tmp_dir.join(format!("requirements-{}-empty.txt", std::process::id()));
                std::fs::write(&filtered_path, &combined_requirements)?;
                let cmd = inst.build_pip_install_command(&filtered_path.to_string_lossy());
                execute_native_command(
                    &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                    None,
                    sender,
                    &component.name,
                )?;
            }

            // Step: (re)write the launcher shim + user unit on EVERY run so
            // existing boxes pick up the drift guard and shim-based ExecStart.
            let gpu_devices = match crate::gpu::runtime_device_mask(
                &crate::gpu::detect_discrete_amd_gpus(),
            ) {
                Ok(mask) => mask,
                Err(error) => {
                    let _ = sender.send(InstallerEvent::Log(format!("[native] WARN: ComfyUI launcher will not set a default GPU mask because selection could not be verified: {error}"), true));
                    String::new()
                }
            };
            let local_bin = std::path::Path::new(ctx.user_home).join(".local/bin");
            std::fs::create_dir_all(&local_bin)?;
            let launcher_path = local_bin.join("comfy");
            if let Ok(meta) = std::fs::symlink_metadata(&launcher_path) {
                if !meta.is_file() {
                    anyhow::bail!(
                        "refusing to replace non-file ComfyUI launcher {}",
                        launcher_path.display()
                    );
                }
                let existing = std::fs::read_to_string(&launcher_path)?;
                if !existing.contains("# ComfyUI launcher for Stan's ML Stack") {
                    anyhow::bail!(
                        "refusing to replace unrelated ComfyUI launcher {}",
                        launcher_path.display()
                    );
                }
            }
            let staged_launcher = local_bin.join(format!(".comfy.{}.tmp", std::process::id()));
            std::fs::write(&staged_launcher, inst.build_launcher_content(&gpu_devices))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&staged_launcher, std::fs::Permissions::from_mode(0o755))?;
            }
            #[cfg(not(unix))]
            {
                anyhow::bail!("ComfyUI launchers are unsupported on this platform");
            }
            std::fs::rename(&staged_launcher, &launcher_path)?;
            let unit_dir = std::path::Path::new(ctx.user_home).join(".config/systemd/user");
            std::fs::create_dir_all(&unit_dir)?;
            let unit_path = unit_dir.join("comfyui.service");
            if let Ok(meta) = std::fs::symlink_metadata(&unit_path) {
                if !meta.is_file() {
                    anyhow::bail!(
                        "refusing to replace non-file ComfyUI service unit {}",
                        unit_path.display()
                    );
                }
                let existing = std::fs::read_to_string(&unit_path)?;
                if !existing.contains("Description=ComfyUI - Node-based UI for Stable Diffusion") {
                    anyhow::bail!(
                        "refusing to replace unrelated ComfyUI service unit {}",
                        unit_path.display()
                    );
                }
            }
            let staged_unit = unit_dir.join(format!(".comfyui.{}.tmp", std::process::id()));
            std::fs::write(
                &staged_unit,
                inst.build_systemd_service(&gpu_devices, ctx.user_home),
            )?;
            std::fs::rename(&staged_unit, &unit_path)?;
            let _ = execute_native_command(
                &NativeCommand::from_shell_cmd(
                    "systemctl",
                    &["--user".to_string(), "daemon-reload".to_string()],
                    &[],
                ),
                None,
                sender,
                &component.name,
            );
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[native] ComfyUI launcher refreshed: {} (requirements drift-guard active; systemd unit routes through shim)",
                    launcher_path.display()
                ),
                false,
            ));

            // Self-recognition: if FastVideo is present, expose its node pack.
            // R47: hand the bridge the interpreter THIS arm installed into, so a
            // persisted interpreter that differs from the process default can
            // still satisfy the probe.
            bridge_fastvideo_comfy_custom_nodes(
                "comfyui",
                Some(&comfy_python),
                ctx.env_exports,
                sender,
            );
        }

        // ── textgen ───────────────────────────────────────────────────
        "textgen" => {
            use crate::installers::components::textgen::{TextgenConfig, TextgenInstaller};
            // Route through the canonical managed interpreter (~/.mlstack/global),
            // NOT bare system python3 — every installer must respect the created env.
            let textgen_python = ctx.python_bin.to_string();
            // textgen: always use python -m pip --break-system-packages.
            // uv pip install --system fails on uv-managed Pythons ("externally managed");
            // in the managed venv `python -m pip` works and --break-system-packages is a
            // harmless no-op.
            let inst = TextgenInstaller::new(TextgenConfig {
                python_bin: textgen_python.clone(),
                use_uv: false,
                break_system_packages: true,
                ..Default::default()
            });

            // Step 1: git clone (idempotent — pulls if already exists)
            let clone_cmd = inst.build_git_clone_command();
            let target_dir = clone_cmd.args.last().cloned().unwrap_or_default();
            git_clone_or_pull(
                inst.repo_url(),
                &target_dir,
                &[],
                None,
                sender,
                &component.name,
            )?;

            // Step 2: Install AMD requirements FIRST.
            // AMD requirements contain ROCm-specific wheels (e.g. llama-cpp+rocm7.2)
            // that must be installed before the filtered generic requirements.
            // This ensures ROCm wheels take precedence over any CUDA fallbacks.
            let amd_req_full = format!("{}/requirements/full/requirements_amd.txt", target_dir);
            let amd_req_subdir = format!("{}/requirements/requirements_amd.txt", target_dir);
            let amd_req_path = if std::path::Path::new(&amd_req_full).exists() {
                amd_req_full
            } else if std::path::Path::new(&amd_req_subdir).exists() {
                amd_req_subdir
            } else {
                String::new()
            };
            if !amd_req_path.is_empty() {
                let _ = sender.send(InstallerEvent::Log(
                    "[native] Installing AMD-specific requirements first (ROCm wheels)".to_string(),
                    false,
                ));
                let cmd = inst.build_amd_requirements_command(&amd_req_path);
                execute_native_command(
                    &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                    None,
                    sender,
                    &component.name,
                )?;
            }

            // Step 3: Install filtered main requirements.
            // The original script filters with grep -v to exclude CUDA/nvidia packages:
            //   grep -v -E '^(nvidia-|cuda|tensorrt|triton([=<>!\[]|$)|xformers|
            //                flash-attn|torch([=<>! ]|$)|torchvision|torchaudio)'
            // Additionally, we exclude any .whl URLs containing CUDA markers (+cu\d)
            // and any ik_llama lines (CUDA-only builds).
            let req_path_root = format!("{}/requirements.txt", target_dir);
            let req_path_full = format!("{}/requirements/full/requirements.txt", target_dir);
            let req_path_subdir = format!("{}/requirements/requirements.txt", target_dir);
            let raw_req_path = if std::path::Path::new(&req_path_full).exists() {
                req_path_full
            } else if std::path::Path::new(&req_path_root).exists() {
                req_path_root
            } else if std::path::Path::new(&req_path_subdir).exists() {
                req_path_subdir
            } else {
                String::new()
            };

            if !raw_req_path.is_empty() {
                // Read and filter the requirements file to exclude CUDA deps
                let filtered = match filter_cuda_requirements(&raw_req_path) {
                    Ok(f) => f,
                    Err(e) => {
                        let _ = sender.send(InstallerEvent::Log(
                            format!(
                                "[native] WARN: could not read textgen requirements {raw_req_path}: {e} — skipping requirements install"
                            ),
                            true,
                        ));
                        anyhow::bail!("failed to read textgen requirements {raw_req_path}: {e}");
                    }
                };
                if !filtered.is_empty() {
                    // Write filtered requirements to a temp file
                    let tmp_dir = std::env::temp_dir().join("rusty-stack-textgen");
                    let _ = std::fs::create_dir_all(&tmp_dir);
                    let filtered_path = tmp_dir.join("requirements_filtered.txt");
                    std::fs::write(&filtered_path, &filtered).with_context(|| {
                        format!(
                            "Failed to write filtered requirements to {:?}",
                            filtered_path
                        )
                    })?;
                    let filtered_path_str = filtered_path.to_string_lossy().to_string();
                    let _ = sender.send(InstallerEvent::Log(
                        format!(
                            "[native] Installing filtered requirements (CUDA deps excluded) from {}",
                            raw_req_path
                        ),
                        false,
                    ));
                    let cmd = inst.build_pip_install_command(&filtered_path_str);
                    execute_native_command(
                        &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                        None,
                        sender,
                        &component.name,
                    )?;
                    let _ = std::fs::remove_file(&filtered_path);
                } else {
                    let _ = sender.send(InstallerEvent::Log(
                        "[native] [WARN] All requirements were filtered out, nothing to install"
                            .to_string(),
                        false,
                    ));
                }
            } else {
                let _ = sender.send(InstallerEvent::Log(
                    "[native] [WARN] requirements.txt not found, skipping dependency installation"
                        .to_string(),
                    false,
                ));
            }
        }

        // ── onnx ──────────────────────────────────────────────────────
        "onnx" => {
            use crate::installers::components::onnxruntime::{
                install_method_from_env, prebuilt_version_from_env, validate_install_method,
                OnnxInstallMethod, OnnxRuntimeConfig, OnnxRuntimeInstaller,
            };

            let install_method = install_method_from_env();
            validate_install_method(install_method)?;

            let detected_rocm_version = ctx.rocm_runtime().actual_version.clone().unwrap_or_default();
            let detected_gpu_arch = require_install_gpu_arch(ctx.env_exports, "ONNX Runtime")?;

            // Install method + version are user-selectable (env vars today; the
            // TUI options screen will set these). Defaults: PyPI prebuilt
            // `onnxruntime-migraphx` at PREBUILT_MIGRAPHX_VERSION (1.27.1 — kept
            // in lock-step with the manifest `onnx` target + DEFAULT_ONNXRUNTIME_VERSION
            // so the post-install honesty guard verifies the version the default
            // wheel path actually installs).
            let prebuilt_version = prebuilt_version_from_env();
            let source_stage = (install_method == OnnxInstallMethod::SourceBuild)
                .then(|| tempfile::Builder::new().prefix("rusty-onnx-source-").tempdir())
                .transpose()
                .context("Create fresh ONNX Runtime source build directory")?;

            // Build config with detected hardware info
            let config = OnnxRuntimeConfig {
                rocm_version: Some(detected_rocm_version.clone()),
                rocm_release: Some({
                    // Derive release from version: keep full semver when available.
                    // If only major.minor is detected, default ROCm 7.2 to current 7.2.4.
                    let parts: Vec<&str> = detected_rocm_version.split('.').collect();
                    if parts.len() >= 3 {
                        detected_rocm_version.clone()
                    } else if parts.len() >= 2 && parts[0] == "7" && parts[1] == "2" {
                        "7.2.4".to_string()
                    } else if parts.len() >= 2 {
                        format!("{}.{}.3", parts[0], parts[1])
                    } else {
                        "7.2.4".to_string()
                    }
                }),
                gpu_arch: Some(detected_gpu_arch),
                python_bin: ctx.python_bin.to_string(),
                install_method,
                runtime_version: ctx.target_version.clone(),
                workdir: source_stage.as_ref().map(|dir| dir.path().to_path_buf()),
                prebuilt_version,
                ..Default::default()
            };
            let inst = OnnxRuntimeInstaller::new(config);

            let transaction = tempfile::Builder::new().prefix("rusty-onnx-transaction-").tempdir()
                .context("Create ONNX Runtime transaction directory")?;
            let token = transaction.path().join("artifact.json");
            let install_and_verify = || -> Result<OnnxInstallOutcome> {
                // Fail before download/build if another variant owns the same
                // import, or if updating would replace an existing distribution.
                if let Some(version) = inst.probe_selected_install()? {
                    let _ = sender.send(InstallerEvent::Log(
                        format!("[native] Reusing {}=={version}", inst.selected_distribution()),
                        false,
                    ));
                } else {
                    let commands = match install_method {
                        OnnxInstallMethod::PrebuiltWheel => unreachable!("legacy method was rejected before install"),
                        OnnxInstallMethod::MigraphxWheel => {
                            let _ = sender.send(InstallerEvent::Log(
                                format!(
                                    "[native] Staging {} for ROCm {}",
                                    inst.selected_distribution(), detected_rocm_version
                                ),
                                false,
                            ));
                            vec![inst.build_downloaded_wheel_command(&token)]
                        }
                        OnnxInstallMethod::SourceBuild => {
                            let _ = sender.send(InstallerEvent::Log(
                                format!(
                                    "[native] ONNX Runtime source build (target {}, ROCm {}). Heavy build.",
                                    inst.runtime_version(), detected_rocm_version
                                ),
                                false,
                            ));
                            let rocm_env = crate::installers::common::RocmEnv::from_known(
                                Some(PathBuf::from(ctx.rocm_runtime().prefix.as_str())),
                                detected_rocm_version.clone(),
                            );
                            vec![
                                inst.build_git_clone_command(),
                                inst.build_git_checkout_command(),
                                inst.build_git_submodule_command(),
                                inst.build_build_command(&rocm_env),
                                inst.build_wheel_install_command(&token),
                            ]
                        }
                    };
                    for cmd in commands {
                        execute_native_command(
                            &NativeCommand::from_shell_cmd_with_dir(
                                &cmd.program,
                                &cmd.args,
                                &cmd.env,
                                cmd.working_dir,
                            ),
                            None,
                            sender,
                            &component.name,
                        )?;
                    }
                }

                let before = inst.verified_wheel_identity(&token)?;
                // Step 3: Validate AMD execution provider availability before accepting install
                let cmd = inst.build_provider_validation_command();
                execute_native_command(
                    &NativeCommand::from_shell_cmd_with_dir(
                        &cmd.program,
                        &cmd.args,
                        &cmd.env,
                        cmd.working_dir.clone(),
                    ),
                    None,
                    sender,
                    &component.name,
                )?;

                // Run the selected-interpreter strict inference exactly once and
                // while rollback is still live. This also rejects provider-only
                // legacy copies, as the previous outer verification did.
                let verification = run_component_verification(
                    component, &[ctx.python_bin.to_string()], sender, ctx.user_home, ctx.rocm_runtime,
                );
                if !verification.success {
                    bail!("ONNX Runtime strict inference verification failed: {}",
                        verification.report_lines.join("\n"));
                }

                // Step 4: Run model optimizer on known .onnx model paths
                let model_dirs = [
                    dirs::home_dir().map(|h| h.join(".mlstack/models")),
                    dirs::home_dir().map(|h| h.join(".local/share/models")),
                ];
                for model_dir in model_dirs.iter().flatten() {
                    if model_dir.exists() {
                        if let Ok(entries) = std::fs::read_dir(model_dir) {
                            for entry in entries.flatten() {
                                let path = entry.path();
                                if path.extension().map(|e| e == "onnx").unwrap_or(false) {
                                    let model_path = path.to_string_lossy().to_string();
                                    // Skip already-optimized models
                                    if model_path.ends_with(".onnx.optimized") {
                                        continue;
                                    }
                                    let _ = sender.send(InstallerEvent::Log(
                                        format!(
                                            "[native] {} — optimizing model: {}",
                                            component.name, model_path
                                        ),
                                        false,
                                    ));
                                    let cmd = inst.build_model_optimizer_command(&model_path);
                                    let _ = execute_native_command(
                                        &NativeCommand::from_shell_cmd_with_dir(
                                            &cmd.program,
                                            &cmd.args,
                                            &cmd.env,
                                            cmd.working_dir.clone(),
                                        ),
                                        None,
                                        sender,
                                        &component.name,
                                    );
                                }
                            }
                        }
                    }
                }

                let identity = inst.verified_wheel_identity(&token)?;
                if identity != before {
                    bail!("ONNX Runtime identity changed during verification");
                }
                let version = &identity.version;
                let providers_output = std::process::Command::new(ctx.python_bin)
                    .args(["-I", "-c", "import json, onnxruntime; print(json.dumps(onnxruntime.get_available_providers()))"])
                    .output();
                if let Ok(output) = providers_output {
                    if output.status.success() {
                        if let Ok(providers) = serde_json::from_slice::<Vec<String>>(&output.stdout) {
                            let providers = providers.iter().map(String::as_str).collect::<Vec<_>>();
                            persist_onnx_install_status(version, &providers);
                        }
                    }
                }
                let _ = sender.send(InstallerEvent::Log(
                    format!("[native] {}=={version} passed AMD provider verification", inst.selected_distribution()),
                    false,
                ));
                Ok(OnnxInstallOutcome { identity, verification })
            };
            match install_and_verify() {
                Ok(outcome) => onnx_outcome = Some(outcome),
                Err(error) => {
                    if token.is_file() {
                        let cmd = inst.build_wheel_rollback_command(&token);
                        if let Err(rollback) = execute_native_command(
                            &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                            None,
                            sender,
                            &component.name,
                        ) {
                            return Err(error.context(format!(
                                "ONNX Runtime rollback did not safely complete; inspect the environment before retrying: {rollback:#}"
                            )));
                        }
                    }
                    return Err(error);
                }
            }
        }

        // ── bitsandbytes ──────────────────────────────────────────────
        "bitsandbytes" => {
            use crate::installers::components::bitsandbytes_multi::{
                BitsAndBytesConfig, BitsAndBytesInstaller,
            };
            let inst = BitsAndBytesInstaller::new(BitsAndBytesConfig {
                python_bin: ctx.python_bin.to_string(),
                ..Default::default()
            });
            let target_dir = format!("{}/.mlstack/bitsandbytes", ctx.user_home);

            // Step 1: git clone (idempotent — pulls if already exists)
            git_clone_or_pull(
                "https://github.com/ROCm/bitsandbytes.git",
                &target_dir,
                &["--recursive"],
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Step 2: Install from PyPI
            let cmd = inst.build_pypi_install_command();
            let mut cmd_args = pin_pip_requirement(
                cmd.args.clone(),
                "bitsandbytes",
                ctx.target_version.as_deref(),
            );
            if is_force_reinstall() {
                cmd_args.push("--force-reinstall".into());
            }
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd_args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;
        }

        // ── rocm-smi ──────────────────────────────────────────────────
        "rocm-smi" => {
            use crate::installers::components::rocm_smi::RocmSmiInstaller;
            let inst = RocmSmiInstaller::new();
            let distro = crate::installers::common::DistroFacade::detect();
            let target_dir = format!("{}/.mlstack/rocm_smi", ctx.user_home);

            // Step 1: git clone (idempotent — pulls if already exists)
            git_clone_or_pull(
                inst.git_clone_url(),
                &target_dir,
                &[],
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Step 2: package install (skip on Arch if rocm-smi already on PATH)
            if !(distro.family() == crate::platform::detection::DistroFamily::Arch
                && crate::installers::common::utils::command_exists("rocm-smi"))
            {
                let cmd = inst.build_package_install_command(&distro);
                execute_native_command(
                    &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                    sudo_pw,
                    sender,
                    &component.name,
                )?;
            } else {
                let _ = sender.send(InstallerEvent::Log(
                    format!(
                        "[native] {} — rocm-smi already on PATH, skipping package install",
                        component.name
                    ),
                    false,
                ));
            }
        }

        // ── migraphx ──────────────────────────────────────────────────
        "migraphx" => {
            use crate::installers::components::migraphx_multi::{
                MigraphxConfig, MigraphxInstaller,
            };
            let inst = MigraphxInstaller::new(MigraphxConfig {
                python_bin: ctx.python_bin.to_string(),
                ..Default::default()
            });
            let distro = crate::installers::common::DistroFacade::detect();
            let packages = inst.required_packages(&distro);

            // Step 1: system package install
            let cmd = inst.build_package_install_command(&distro, &packages);
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Step 2: pip install (skip on Arch — no pip wheel available)
            if inst.should_skip_pip_install(&distro) {
                if let Some(msg) = inst.build_limitation_message(&distro) {
                    let _ = sender.send(InstallerEvent::Log(
                        format!("[native] [INFO] {}", msg),
                        false,
                    ));
                }
            } else {
                let cmd = inst.build_pip_install_command();
                execute_native_command(
                    &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                    None,
                    sender,
                    &component.name,
                )?;
            }

            // Step 3: functional check — migraphx must actually LOAD. On Arch a
            // partial upgrade can leave migraphx installed but unrunnable (e.g.
            // libprotobuf.so.35.1.0 / libabsl SONAME desync). Surface the missing
            // libs + the fix instead of a vague "verification errors".
            match crate::installers::components::migraphx_multi::migraphx_driver_status() {
                Ok(()) => {}
                Err(missing) => {
                    let detail = if missing.is_empty() {
                        "migraphx-driver would not run".to_string()
                    } else {
                        format!("missing shared libraries: {}", missing.join(", "))
                    };
                    let _ = sender.send(InstallerEvent::Log(
                        format!(
                            "[native] [WARN] {} installed but NOT functional — {detail}. \
                             This is usually a library version desync from a partial upgrade. \
                             Run `sudo pacman -Syu` (Arch/CachyOS) or the equivalent system \
                             update to sync dependencies, then re-verify.",
                            component.name
                        ),
                        true,
                    ));
                }
            }
        }

        // ── pytorch-profiler ──────────────────────────────────────────
        "pytorch-profiler" => {
            use crate::installers::components::pytorch_profiler::{
                PytorchProfilerConfig, PytorchProfilerInstaller,
            };
            let inst = PytorchProfilerInstaller::new(PytorchProfilerConfig {
                python_bin: ctx.python_bin.to_string(),
                ..Default::default()
            });

            // Step 1: pip install
            let cmd = inst.build_install_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;
        }

        // ── wandb ─────────────────────────────────────────────────────
        "wandb" => {
            use crate::installers::components::wandb::{WandbConfig, WandbInstaller};
            let inst = WandbInstaller::new(WandbConfig {
                python_bin: ctx.python_bin.to_string(),
                ..Default::default()
            });

            // Step 1: pip install
            let cmd = inst.build_install_command();
            let cmd_args =
                pin_pip_requirement(cmd.args.clone(), "wandb", ctx.target_version.as_deref());
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd_args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;
        }

        // ── amdgpu-drivers ────────────────────────────────────────────
        "amdgpu-drivers" => {
            use crate::installers::components::amdgpu_drivers::{AmdgpuConfig, AmdgpuInstaller};
            let inst = AmdgpuInstaller::new(AmdgpuConfig::default());
            let distro = crate::installers::common::DistroFacade::detect();
            let packages = inst.required_packages(&distro);

            // Step 1: package install
            let cmd = inst.build_package_install_command(&distro, &packages);
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Step 2: env vars (HSA_OVERRIDE_GFX_VERSION / PYTORCH_ROCM_ARCH) are sourced
            // from the persistent env file (~/.mlstack_env via ensure_mlstack_env) — they
            // belong to ROCm RUNTIME, not driver install. The previous per-step `export X=Y`
            // was doubly broken: a bare `export` run as a subprocess is a no-op (it cannot
            // mutate the parent shell), and HSA_OVERRIDE was hardcoded to 11.0.0.

            // Step 3: verify
            let cmd = inst.build_verify_command();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                None,
                sender,
                &component.name,
            )?;

            // Driver access requires render/video group membership on distros that
            // mode /dev/kfd + render nodes 0660. Idempotent + system-aware.
            ensure_user_in_groups(&["render", "video"], sudo_pw, sender, &component.name);
        }

        // ── migraphx-python ───────────────────────────────────────────
        "migraphx-python" => {
            use crate::installers::components::migraphx_python::{
                build_python_source_requested, core_fix_requested, source_branch,
                MigraphxPythonConfig, MigraphxPythonInstaller,
            };
            let inst = MigraphxPythonInstaller::new(MigraphxPythonConfig {
                python_bin: ctx.python_bin.to_string(),
                ..Default::default()
            });

            // Library-level compile-hang fix (MLSTACK_MIGRAPHX_CORE_FIX=1):
            // build the PATCHED MIGraphX C++ core (AMDMIGraphX rocm-7.2.3 +
            // vendored PR #5106 find_concat_transpose backport) into
            // ~/.mlstack/migraphx. Heavy build (~30-90 min); the env
            // generator picks it up via LD_LIBRARY_PATH (RUNPATH-after-
            // LD_LIBRARY_PATH precedence — /opt/rocm untouched). Runs FIRST,
            // independent of the python bindings below.
            if core_fix_requested() {
                let _ = sender.send(InstallerEvent::Log(
                    "[native] MLSTACK_MIGRAPHX_CORE_FIX=1 — building patched MIGraphX \
                     core (rocm-7.2.3 + PR #5106 find_concat_transpose backport) into \
                     ~/.mlstack/migraphx. Heavy build (~30-90 min)."
                        .into(),
                    false,
                ));
                let gpu_arch = require_install_gpu_arch(ctx.env_exports, "MIGraphX core")?;
                let scratch = tempfile::Builder::new().prefix("rusty-migraphx-core-").tempdir()?;
                let workdir = scratch.path().join("source").to_string_lossy().into_owned();
                // R46: the vendored patch is EMBEDDED in the binary and
                // materialized next to the clone. `CARGO_MANIFEST_DIR` is baked
                // at compile time, so a release bundle that ships only
                // `bin/rusty-stack` had a patch path that does not exist on the
                // user's machine and the build died at `git apply`. Embedding is
                // the smallest fix that cannot desync from the source.
                let patch_path = materialize_migraphx_core_patch(&workdir).with_context(|| {
                    "MLSTACK_MIGRAPHX_CORE_FIX=1 — could not materialize the vendored \
                         MIGraphX PR #5106 patch"
                })?;
                let patch_path = patch_path.to_string_lossy().to_string();
                let cmds = inst.build_fixed_core_commands(
                    &workdir,
                    &ctx.rocm_runtime().prefix.clone(),
                    &gpu_arch,
                    &source_branch(),
                    &patch_path,
                    ctx.user_home,
                );
                for cmd in cmds {
                    execute_native_command(
                        &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                        None,
                        sender,
                        &component.name,
                    )?;
                }
                // Post-build: refresh ~/.mlstack_env so the persistent-env
                // generator emits the fixed-core LD_LIBRARY_PATH overlay.
                match ensure_mlstack_env(ctx.user_home, ctx.install_method, false) {
                    Ok(EnvUpdate::Created) | Ok(EnvUpdate::Updated) => {
                        let _ = sender.send(InstallerEvent::Log(
                            "[native] Refreshed ~/.mlstack_env with the patched \
                             MIGraphX core LD_LIBRARY_PATH overlay"
                                .into(),
                            false,
                        ));
                    }
                    _ => {}
                }
            }

            // Check distro availability — skip on Arch (no pip wheel)
            let distro = crate::installers::common::DistroFacade::detect();
            if !inst.is_available_on_distro(&distro) {
                if build_python_source_requested() {
                    // Opt-in source build (Arch): clone AMDMIGraphX + build the
                    // standalone python bindings against /opt/rocm. Heavy build.
                    let _ = sender.send(InstallerEvent::Log(
                        "[native] MLSTACK_MIGRAPHX_BUILD_PYTHON=1 — building Python \
                         bindings from source (AMDMIGraphX). Heavy build (~20-40 min)."
                            .into(),
                        false,
                    ));
                    let gpu_arch = require_install_gpu_arch(ctx.env_exports, "MIGraphX Python")?;
                    let scratch = tempfile::Builder::new().prefix("rusty-migraphx-python-").tempdir()?;
                    let workdir = scratch.path().join("source").to_string_lossy().into_owned();
                    let cmds = inst.build_source_commands(
                        &workdir,
                        &ctx.rocm_runtime().prefix.clone(),
                        &gpu_arch,
                        &source_branch(),
                    );
                    for cmd in cmds {
                        execute_native_command(
                            &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                            None,
                            sender,
                            &component.name,
                        )?;
                    }
                } else if let Some(msg) = inst.build_unavailable_message(&distro) {
                    let _ = sender.send(InstallerEvent::Log(
                        format!("[native] [SKIP] {}", msg),
                        false,
                    ));
                }
            } else {
                // Step 1: pip install
                let cmd = inst.build_install_command();
                execute_native_command(
                    &NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env),
                    None,
                    sender,
                    &component.name,
                )?;
            }
        }

        // ── enhanced-env ──────────────────────────────────────────────
        "enhanced-env" => {
            // Enhanced env setup is handled by ensure_mlstack_env() in
            // run_installation() above. This is a no-op placeholder for
            // the dispatch table to ensure complete coverage.
            let _ = sender.send(InstallerEvent::Log(
                "[native] Enhanced environment setup handled during pre-install phase".into(),
                false,
            ));
        }

        // ── Benchmark components ──────────────────────────────────────
        "mlperf-inference"
        | "rocm-benchmarks"
        | "gpu-memory-bandwidth"
        | "rocm-smi-bench"
        | "pytorch-performance"
        | "vllm-performance"
        | "deepspeed-performance"
        | "megatron-performance"
        | "onnx-performance"
        | "rusty-llama-performance"
        | "flash-attention-ck-performance"
        | "all-benchmarks" => {
            run_native_benchmark(&component.id, sender)?;
        }

        // ── FastVideo ──────────────────────────────────────────────────
        "fastvideo" => {
            use crate::installers::components::fastvideo::{
                fastvideo_build_warning, post_checkout_plan,
                resolve_install_gpu_archs_with_visibility, resolve_install_user, FastVideoConfig,
                FastVideoInstallStep, FastVideoInstaller,
            };
            // Only ROCr-enriched identity inventory may resolve a physical
            // selection. DRM card order is not a device-identity namespace.
            let gpu_inventory = crate::gpu::detect_amd_gpus();
            let [(_, rocr), (_, hip), (_, cuda)] = selected_gpu_visibility(ctx.env_exports);
            let gpu_archs = resolve_install_gpu_archs_with_visibility(
                &gpu_inventory,
                rocr.as_deref(),
                hip.as_deref(),
                cuda.as_deref(),
                ctx.env_exports.get("GPU_ARCHS").map(String::as_str),
                ctx.env_exports.get("GPU_ARCH").map(String::as_str),
                None,
            )
            .map_err(|reason| anyhow::anyhow!("{reason}"))?;
            let python_bin = ctx.python_bin.to_string();
            let inst = FastVideoInstaller::new(FastVideoConfig {
                gpu_archs: gpu_archs.clone(),
                python_bin: python_bin.clone(),
            });
            let build_dir = PathBuf::from("/tmp/FastVideo_ROCm_build");

            // Always start from a fresh directory. Reusing a failed build could
            // execute stale sitecustomize/build files or contaminate the wheel.
            let initial_cleanup = inst.cleanup();
            execute_native_command(
                &NativeCommand::from_shell_cmd(
                    &initial_cleanup.program,
                    &initial_cleanup.args,
                    &initial_cleanup.env,
                ),
                sudo_pw,
                sender,
                &component.name,
            )?;

            // mkdir -p build dir
            let mkdir_cmd = inst.mkdir_build_dir();
            execute_native_command(
                &NativeCommand::from_shell_cmd(&mkdir_cmd.program, &mkdir_cmd.args, &mkdir_cmd.env),
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Clone only into the freshly emptied directory.
            let clone_cmd = inst.git_clone();
            execute_native_command(
                &NativeCommand::from_shell_cmd_with_dir(
                    &clone_cmd.program,
                    &clone_cmd.args,
                    &clone_cmd.env,
                    clone_cmd.working_dir,
                ),
                sudo_pw,
                sender,
                &component.name,
            )?;

            // git checkout branch
            let checkout_cmd = inst.git_checkout();
            execute_native_command(
                &NativeCommand::from_shell_cmd_with_dir(
                    &checkout_cmd.program,
                    &checkout_cmd.args,
                    &checkout_cmd.env,
                    Some(build_dir.clone()),
                ),
                sudo_pw,
                sender,
                &component.name,
            )?;

            let sudo_user = std::env::var("SUDO_USER").ok();
            let user = std::env::var("USER").ok();
            let run_user = resolve_install_user(sudo_user.as_deref(), user.as_deref())
                .context("FastVideo install user unavailable from SUDO_USER or USER")?;

            for step in post_checkout_plan() {
                let step_sudo = if step.requires_sudo() { sudo_pw } else { None };
                if step == FastVideoInstallStep::KernelInstall {
                    let snapshot = inst.distribution_snapshot(
                        "before",
                        crate::installers::common::nvidia_blocklist::NVIDIA_RUNTIME_PREFIXES,
                    );
                    execute_native_command(
                        &NativeCommand::from_shell_cmd(
                            &snapshot.program,
                            &snapshot.args,
                            &snapshot.env,
                        ),
                        None,
                        sender,
                        &component.name,
                    )?;
                }

                let command = match step {
                    FastVideoInstallStep::Chown => {
                        let cmd = inst.chown_build_dir(&run_user);
                        NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &cmd.env)
                    }
                    FastVideoInstallStep::ManagedDependenciesPreflight => {
                        let cmd = inst.managed_dependencies_preflight();
                        NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &native_rocm_build_env(ctx, &cmd.env)?)
                    }
                    FastVideoInstallStep::FlashAttentionPreflight => {
                        let cmd = inst.flash_attention_preflight();
                        NativeCommand::from_shell_cmd(&cmd.program, &cmd.args, &native_rocm_build_env(ctx, &cmd.env)?)
                    }
                    FastVideoInstallStep::SourcePolicyPreflight => {
                        let cmd = inst.source_policy_preflight();
                        NativeCommand::from_shell_cmd_with_dir(
                            &cmd.program,
                            &cmd.args,
                            &native_rocm_build_env(ctx, &cmd.env)?,
                            cmd.working_dir,
                        )
                    }
                    FastVideoInstallStep::KernelInstall => {
                        let _ = sender.send(InstallerEvent::Log(
                            fastvideo_build_warning(&gpu_archs),
                            false,
                        ));
                        let cmd = inst.pip_install_kernel();
                        NativeCommand::from_shell_cmd_with_dir(
                            &cmd.program,
                            &cmd.args,
                            &native_rocm_build_env(ctx, &cmd.env)?,
                            cmd.working_dir,
                        )
                    }
                    FastVideoInstallStep::PackageInstall => {
                        let cmd = inst.pip_install_package();
                        NativeCommand::from_shell_cmd_with_dir(
                            &cmd.program,
                            &cmd.args,
                            &native_rocm_build_env(ctx, &cmd.env)?,
                            cmd.working_dir,
                        )
                    }
                };
                execute_native_command(&command, step_sudo, sender, &component.name)?;
            }

            let snapshot = inst.distribution_snapshot(
                "after",
                crate::installers::common::nvidia_blocklist::NVIDIA_RUNTIME_PREFIXES,
            );
            execute_native_command(
                &NativeCommand::from_shell_cmd(&snapshot.program, &snapshot.args, &snapshot.env),
                None,
                sender,
                &component.name,
            )?;

            // cleanup
            let cleanup_cmd = inst.cleanup();
            execute_native_command(
                &NativeCommand::from_shell_cmd(
                    &cleanup_cmd.program,
                    &cleanup_cmd.args,
                    &cleanup_cmd.env,
                ),
                sudo_pw,
                sender,
                &component.name,
            )?;

            // Self-recognition: if ComfyUI is present, expose this node pack.
            // R47: the pack landed in the interpreter this arm resolved (it may
            // be the persisted one, not the process default) — probe that first.
            bridge_fastvideo_comfy_custom_nodes(
                "fastvideo",
                Some(&python_bin),
                ctx.env_exports,
                sender,
            );
        }
        // ── llama-cpp ──────────────────────────────────────────────────
        "llama-cpp" => {
            use crate::installers::components::llama_cpp::{LlamaCppConfig, LlamaCppInstaller};
            // Resolve the same physical dGPU set that the launcher will expose.
            // A mixed-host subset is admitted only with a durable UUID upper
            // bound, so later invocations cannot accidentally widen it.
            let (gpu_arch, selected_gpu_arches, verified_rocr_visible_devices) =
                resolve_native_llama_selection(ctx.env_exports)?;
            let channel = ctx
                .env_exports
                .get("ROCM_CHANNEL")
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| "latest".to_string());
            let inst = LlamaCppInstaller::new(LlamaCppConfig {
                gpu_arch,
                channel,
                ..Default::default()
            })
            .with_verified_gpu_selection(selected_gpu_arches, verified_rocr_visible_devices);
            let (exposed, verification) = inst
                .install_generation(ctx.user_home, |message| {
                    let _ = sender.send(InstallerEvent::Log(message, false));
                })
                .map_err(|err| anyhow::anyhow!("llama-cpp install failed: {err}"))?;
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "llama-cpp verified and exposed on PATH: {}",
                    exposed.join(", ")
                ),
                false,
            ));

            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "llama-cpp post-install verification: {}",
                    verification.summary
                ),
                false,
            ));
            if verification.stronger_check_passed {
                let _ = sender.send(InstallerEvent::Log(
                    format!(
                        "llama-cpp llama-bench: prefill={:.0} t/s, decode={:.0} t/s",
                        verification.bench_prefill_tps.unwrap_or(0.0),
                        verification.bench_decode_tps.unwrap_or(0.0),
                    ),
                    false,
                ));
            }
            if verification.rdna3_is_valid.unwrap_or(false) {
                let _ = sender.send(InstallerEvent::Log(
                    format!(
                        "llama-cpp RDNA3 proof: device=RDNA3, WMMA={:.0} t/s",
                        verification.rdna3_wmma_tps.unwrap_or(0.0),
                    ),
                    false,
                ));
            }
        }

        // ── Unknown component ─────────────────────────────────────────
        _ => {
            bail!(
                "No native installer dispatch for component '{}'. \
                 This should not happen — is_native_component() should return false for this ID.",
                component.id
            );
        }
    }

    let _ = sender.send(InstallerEvent::Progress {
        component_id: component.id.clone(),
        progress: 0.9,
        message: format!("{} installation complete", component.name),
    });

    Ok(onnx_outcome)
}

fn run_script(
    component: &Component,
    script_path: &str,
    sudo_password: Option<String>,
    batch_mode: bool,
    install_method: &str,
    sender: &Sender<InstallerEvent>,
    input_rx: Arc<Mutex<Receiver<String>>>,
) -> Result<()> {
    let user_home = resolve_mlstack_user_home();
    let user_name = std::env::var("USER").unwrap_or_else(|_| "user".into());
    let preserve_env = "HOME,USER,LOGNAME,PATH,MLSTACK_USER_HOME,MLSTACK_SKIP_TORCH_INSTALL,MLSTACK_PYTHON_BIN,MLSTACK_ENV_NAME,MLSTACK_INSTALL_METHOD,INSTALL_METHOD,PYTHONPATH,LD_LIBRARY_PATH,ROCM_HOME,ROCM_PATH,ROCM_VERSION,ROCM_CHANNEL,GPU_ARCH,GPU_ARCHS,PYTORCH_ROCM_ARCH,HSA_OVERRIDE_GFX_VERSION,HIP_VISIBLE_DEVICES,CUDA_VISIBLE_DEVICES,ROCR_VISIBLE_DEVICES,AITER_JIT_DIR,HIP_PATH,HIP_ROOT_DIR,ROCM_ROOT,HIPCC_BIN_DIR,VLLM_TARGET_DEVICE,VLLM_USE_ROCM,USE_ROCM,VLLM_VERSION,UV_PYTHON,DS_ACCELERATOR,FORCE,PYTORCH_REINSTALL,MLSTACK_FORCE_REINSTALL,MLSTACK_SUDO_PASSWORD,MLSTACK_TARGET_UID,MLSTACK_TARGET_GID";

    let venv_bin = PathBuf::from(&user_home).join("rocm_venv").join("bin");
    let local_bin = PathBuf::from(&user_home).join(".local").join("bin");
    let mut path = std::env::var("PATH").unwrap_or_default();

    // Add .local/bin if missing
    if local_bin.exists() {
        let local_str = local_bin.to_string_lossy();
        if !path.split(':').any(|entry| entry == local_str) {
            if path.is_empty() {
                path = local_str.to_string();
            } else {
                path = format!("{}:{}", path, local_str);
            }
        }
    }

    if venv_bin.exists() {
        let venv_str = venv_bin.to_string_lossy();
        if !path.split(':').any(|entry| entry == venv_str) {
            if path.is_empty() {
                path = venv_str.to_string();
            } else {
                path = format!("{}:{}", venv_str, path);
            }
        }
    }

    let env_exports = load_mlstack_env_exports(&user_home);
    let runtime = resolve_active_rocm_runtime(&user_home, &env_exports);
    let rocm_prefix = &runtime.prefix;
    let rocm_bin = PathBuf::from(&rocm_prefix).join("bin");
    if rocm_bin.is_dir() {
        let rocm_bin = rocm_bin.to_string_lossy();
        if !path.split(':').any(|entry| entry == rocm_bin) {
            path = if path.is_empty() { rocm_bin.to_string() } else { format!("{rocm_bin}:{path}") };
        }
    }
    let persistent_python = env_exports
        .get("MLSTACK_PYTHON_BIN")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    // Tenet 1: MLSTACK_ENV_NAME (set by `rusty install --env <name>`) isolates
    // ALL components into ~/.mlstack/envs/<name>/. Falls back to the persisted
    // target, then discovery.
    let python_bin = std::env::var("MLSTACK_ENV_NAME")
        .ok()
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
        .map(|n| {
            crate::platform::environment::mlstack_env_dir(&n)
                .join("bin")
                .join("python")
                .to_string_lossy()
                .to_string()
        })
        .or(persistent_python)
        .unwrap_or_else(resolve_python_bin);
    let force_reinstall = is_force_reinstall();
    let force_env_value = if force_reinstall { "true" } else { "false" };
    let sudo_password_env = sudo_password.clone();
    let user_home_meta = fs::metadata(&user_home).ok();
    #[cfg(unix)]
    let (mlstack_target_uid, mlstack_target_gid) = {
        use std::os::unix::fs::MetadataExt;
        (
            user_home_meta.as_ref().map(|meta| meta.uid().to_string()),
            user_home_meta.as_ref().map(|meta| meta.gid().to_string()),
        )
    };
    #[cfg(not(unix))]
    let (mlstack_target_uid, mlstack_target_gid): (Option<String>, Option<String>) = (None, None);

    // Check if this specific component needs sudo
    let component_needs_sudo = component.needs_sudo && needs_sudo();

    let mut command = if component_needs_sudo {
        let mut cmd = Command::new("sudo");
        cmd.arg("-S")
            .arg("-p")
            .arg("")
            .arg(format!("--preserve-env={}", preserve_env))
            .arg("bash")
            .arg(script_path);
        cmd
    } else {
        let mut cmd = Command::new("bash");
        cmd.arg(script_path);
        cmd
    };

    let mut pythonpath = std::env::var("PYTHONPATH").unwrap_or_default();
    let rocm_lib = PathBuf::from(&rocm_prefix).join("lib").to_string_lossy().to_string();
    if !pythonpath.split(':').any(|entry| entry == rocm_lib) {
        if pythonpath.is_empty() {
            pythonpath = rocm_lib.to_string();
        } else {
            pythonpath = format!("{}:{}", rocm_lib, pythonpath);
        }
    }

    // Clean PYTHONPATH of any /tmp paths to avoid importing from build dirs
    pythonpath = pythonpath
        .split(':')
        .filter(|part| !part.starts_with("/tmp/"))
        .collect::<Vec<_>>()
        .join(":");

    let rocm_version = runtime.actual_version.as_deref().unwrap_or_default();
    let gpu_arch = env_exports
        .get("GPU_ARCH")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .or_else(|| {
            env_exports
                .get("PYTORCH_ROCM_ARCH")
                .map(|v| v.split(';').next().unwrap_or("").trim().to_string())
                .filter(|v| !v.is_empty())
        })
        .or_else(detect_gpu_arch)
        .unwrap_or_default();
    let py_rocm_arch = env_exports
        .get("PYTORCH_ROCM_ARCH")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| gpu_arch.clone());
    let mut gpu_archs = env_exports
        .get("GPU_ARCHS")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| gpu_arch.clone());
    let mut gpu_list = env_exports
        .get("HIP_VISIBLE_DEVICES")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .or_else(|| {
            env_exports
                .get("CUDA_VISIBLE_DEVICES")
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        })
        .unwrap_or_else(detect_gpu_list);
    let hsa_override = env_exports
        .get("HSA_OVERRIDE_GFX_VERSION")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    let aiter_jit_dir = PathBuf::from(&user_home)
        .join(".mlstack")
        .join("aiter")
        .join("jit");

    if component.id == "aiter" {
        gpu_archs = py_rocm_arch
            .split(';')
            .next()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| gpu_arch.clone());
        gpu_list = prioritize_gpu_list_for_arch(&gpu_list, &gpu_archs);
        let _ = fs::create_dir_all(&aiter_jit_dir);
    }

    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("HOME", &user_home)
        .env("USER", &user_name)
        .env("LOGNAME", &user_name)
        .env("PATH", &path)
        .env("PYTHONPATH", &pythonpath)
        .env("MLSTACK_USER_HOME", &user_home)
        .env("MLSTACK_PYTHON_BIN", &python_bin)
        .env("UV_PYTHON", &python_bin)
        .env("ROCM_HOME", &rocm_prefix)
        .env("ROCM_PATH", &rocm_prefix)
        .env("ROCM_VERSION", &rocm_version)
        .env("ROCM_CHANNEL", "latest")
        .env("GPU_ARCH", &gpu_arch)
        .env("GPU_ARCHS", &gpu_archs)
        .env("PYTORCH_ROCM_ARCH", &py_rocm_arch)
        .env("HIP_PATH", &rocm_prefix)
        .env("HIP_ROOT_DIR", &rocm_prefix)
        .env("ROCM_ROOT", &rocm_prefix)
        .env("HIPCC_BIN_DIR", PathBuf::from(&rocm_prefix).join("bin"))
        .env("HIP_VISIBLE_DEVICES", &gpu_list)
        .env("CUDA_VISIBLE_DEVICES", &gpu_list)
        .env("ROCR_VISIBLE_DEVICES", &gpu_list)
        .env("MLSTACK_BATCH_MODE", if batch_mode { "1" } else { "0" })
        .env("MLSTACK_INSTALL_METHOD", install_method)
        .env("INSTALL_METHOD", install_method)
        .env("FORCE", force_env_value)
        .env("PYTORCH_REINSTALL", force_env_value)
        .env("MLSTACK_FORCE_REINSTALL", force_env_value)
        .env(
            "MLSTACK_SKIP_TORCH_INSTALL",
            if component.id == "pytorch" { "0" } else { "1" },
        )
        .env("RUSTY_STACK", "true");

    if let Some(uid) = mlstack_target_uid.as_deref() {
        command.env("MLSTACK_TARGET_UID", uid);
    }
    if let Some(gid) = mlstack_target_gid.as_deref() {
        command.env("MLSTACK_TARGET_GID", gid);
    }

    if let Some(password) = sudo_password_env {
        command.env("MLSTACK_SUDO_PASSWORD", password);
    }

    if force_reinstall {
        if let Ok(script_contents) = fs::read_to_string(script_path) {
            let supports_force_flag = script_contents.contains("--force)")
                || script_contents.contains("--force ")
                || script_contents.contains("\"--force\"")
                || script_contents.contains("'--force'");
            if supports_force_flag {
                command.arg("--force");
            }
        }
    }

    if let Some(value) = hsa_override {
        command.env("HSA_OVERRIDE_GFX_VERSION", value);
    }
    strip_hsa_override_for_therock(&mut command, &runtime);
    if component.id == "aiter" {
        command.env("AITER_JIT_DIR", aiter_jit_dir);
    }

    let mut child = command.spawn().with_context(|| {
        format!(
            "Failed to spawn installer script '{}' for {}. \
                 Ensure bash is installed and the script file is accessible.",
            script_path, component.name
        )
    })?;

    let mut child_stdin = child.stdin.take().with_context(|| {
        format!(
            "Failed to open stdin for script '{}' — \
             this usually indicates a system resource issue.",
            script_path
        )
    })?;
    if let Some(password) = sudo_password {
        let _ = child_stdin.write_all(password.as_bytes());
        let _ = child_stdin.write_all(b"\n");
        let _ = child_stdin.flush();
    }

    // Send default input if any
    if let Some(default_input) = default_component_input(&component.id) {
        let _ = child_stdin.write_all(default_input.as_bytes());
        let _ = child_stdin.flush();
    }

    let stop_input = Arc::new(AtomicBool::new(false));

    // Handle input forwarding
    let stop_input_clone = Arc::clone(&stop_input);
    let input_thread = thread::spawn(move || {
        while !stop_input_clone.load(Ordering::Relaxed) {
            let rx = match input_rx.lock() {
                Ok(guard) => guard,
                Err(_) => break, // Mutex poisoned, stop trying
            };
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(input) => {
                    let _ = child_stdin.write_all(input.as_bytes());
                    let _ = child_stdin.flush();
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });

    let sender_stdout = sender.clone();
    let component_id = component.id.clone();
    let component_name = component_name(component);
    let stdout_stream = match child.stdout.take() {
        Some(s) => s,
        None => {
            stop_input.store(true, Ordering::Relaxed);
            let _ = input_thread.join();
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[ERROR] {} — failed to capture stdout from script process",
                    component.name
                ),
                false,
            ));
            bail!(
                "{} — failed to capture stdout from script process. \
                 This usually indicates a system resource issue.",
                component.name
            );
        }
    };
    let stdout_handle = thread::spawn(move || {
        let mut reader = BufReader::new(stdout_stream);
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 1024];

        while let Ok(n) = reader.read(&mut chunk) {
            if n == 0 {
                break;
            }
            for &b in chunk.iter().take(n) {
                if b == b'\n' || b == b'\r' {
                    let is_transient = b == b'\r';
                    if !buffer.is_empty() {
                        let line = String::from_utf8_lossy(&buffer).to_string();
                        let clean_line = strip_ansi_codes(&line);
                        if !clean_line.trim().is_empty() {
                            let _ = sender_stdout
                                .send(InstallerEvent::Log(clean_line.clone(), is_transient));
                            if let Some(progress) = parse_progress(&clean_line) {
                                let _ = sender_stdout.send(InstallerEvent::Progress {
                                    component_id: component_id.clone(),
                                    progress,
                                    message: format!(
                                        "{}: {}%",
                                        component_name,
                                        (progress * 100.0) as i32
                                    ),
                                });
                            }
                        }
                        buffer.clear();
                    }
                } else {
                    buffer.push(b);
                    if buffer.len() > 8192 {
                        buffer.clear();
                    }
                }
            }
        }
    });

    let sender_stderr = sender.clone();
    let stderr_stream = match child.stderr.take() {
        Some(s) => s,
        None => {
            stop_input.store(true, Ordering::Relaxed);
            let _ = input_thread.join();
            let _ = stdout_handle.join();
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[ERROR] {} — failed to capture stderr from script process",
                    component.name
                ),
                false,
            ));
            bail!(
                "{} — failed to capture stderr from script process. \
                 This usually indicates a system resource issue.",
                component.name
            );
        }
    };
    let stderr_handle = thread::spawn(move || {
        let mut reader = BufReader::new(stderr_stream);
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 1024];

        while let Ok(n) = reader.read(&mut chunk) {
            if n == 0 {
                break;
            }
            for &b in chunk.iter().take(n) {
                if b == b'\n' || b == b'\r' {
                    let is_transient = b == b'\r';
                    if !buffer.is_empty() {
                        let line = String::from_utf8_lossy(&buffer).to_string();
                        let clean_line = strip_ansi_codes(&line);
                        if !clean_line.trim().is_empty() {
                            let _ =
                                sender_stderr.send(InstallerEvent::Log(clean_line, is_transient));
                        }
                        buffer.clear();
                    }
                } else {
                    buffer.push(b);
                    if buffer.len() > 8192 {
                        buffer.clear();
                    }
                }
            }
        }
    });

    let status = child.wait().with_context(|| {
        format!(
            "{} — script process wait failed. \
             The process may have been killed or the system is under heavy load.",
            component.name
        )
    })?;
    stop_input.store(true, Ordering::Relaxed);
    let _ = input_thread.join();
    let _ = stdout_handle.join();
    let _ = stderr_handle.join();

    if !status.success() {
        let code = status.code().unwrap_or(-1);
        let error_detail = match code {
            1 => "General error — check the script output above for details".to_string(),
            2 => "Misuse of shell builtins — check script arguments".to_string(),
            126 => "Script not executable — check file permissions (chmod +x)".to_string(),
            127 => "Command not found in script — ensure required tools are installed".to_string(),
            130 => "Script terminated by Ctrl+C (SIGINT)".to_string(),
            137 => "Script killed (SIGKILL) — possibly out of memory".to_string(),
            139 => "Segmentation fault in script subprocess".to_string(),
            n if n > 128 => format!(
                "Script process terminated by signal {} — check system logs",
                n - 128
            ),
            _ => format!(
                "Script exited with code {} — check the output above for details",
                code
            ),
        };
        let _ = sender.send(InstallerEvent::Log(
            format!(
                "[ERROR] {} failed: {} (exit code {} at {})",
                component.name,
                error_detail,
                code,
                Local::now().format("%H:%M:%S")
            ),
            false,
        ));
        bail!(
            "{} failed: {} (exit code {})",
            component.name,
            error_detail,
            code
        );
    }

    Ok(())
}

fn star_repo(config: &InstallerConfig, sender: &Sender<InstallerEvent>) -> Result<()> {
    if !config.star_repos {
        return Ok(());
    }

    let repo_url = "https://github.com/scooter-lacroix/Stan-s-ML-Stack";

    // Check if gh cli is available and authenticated
    let gh_check = Command::new("gh")
        .arg("auth")
        .arg("status")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();

    if let Ok(status) = gh_check {
        if status.success() {
            let _ = sender.send(InstallerEvent::Log(
                "Starring ML Stack repository on GitHub...".into(),
                false,
            ));
            let star_status = Command::new("gh")
                .arg("repo")
                .arg("star")
                .arg(repo_url)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();

            if let Ok(s) = star_status {
                if s.success() {
                    let _ = sender.send(InstallerEvent::Log(
                        "Thank you for starring the repo! ✦".into(),
                        false,
                    ));
                }
            }
        }
    }

    Ok(())
}

fn component_name(comp: &Component) -> String {
    comp.name.clone()
}

/// Format a user-friendly error message with actionable guidance based on
/// the component ID and the raw error chain.
///
/// This function translates cryptic error messages into helpful guidance
/// similar to what the original shell scripts provided with `set -e` and
/// explicit error handling.
///
/// Order of checks: component-specific → error-type-specific → generic fallback
fn format_user_friendly_error(component_id: &str, raw_error: &str) -> String {
    let error_lower = raw_error.to_lowercase();

    // ── Component-specific guidance (highest priority) ──────────────

    match component_id {
        "permanent-env" => {
            if error_lower.contains("rocminfo") {
                return format!(
                    "{}: Failed to detect GPU — rocminfo command failed. \
                     Ensure ROCm is properly installed and /opt/rocm/bin is in your PATH. \
                     Original error: {}",
                    component_id, raw_error
                );
            }
            return format!(
                "{}: Environment setup failed. \
                 Ensure ROCm is installed and GPU is accessible. \
                 Original error: {}",
                component_id, raw_error
            );
        }
        "rocm" if error_lower.contains("no such file") || error_lower.contains("not found") => {
            return format!(
                "{}: ROCm installation failed — required packages or repositories not found. \
                 Ensure your system's package manager is configured correctly and ROCm repositories are added. \
                 Original error: {}",
                component_id, raw_error
            );
        }
        "pytorch" => {
            if error_lower.contains("no such file") || error_lower.contains("not found") {
                return format!(
                    "{}: PyTorch installation failed — required packages not found. \
                     Ensure ROCm is installed first and Python 3.10+ is available. \
                     Original error: {}",
                    component_id, raw_error
                );
            }
            return format!(
                "{}: PyTorch installation failed. \
                 Ensure ROCm is installed first, Python 3.10-3.13 is available, \
                 and pip/uv can reach the PyTorch package index. \
                 Original error: {}",
                component_id, raw_error
            );
        }
        "triton" | "flash-attn" | "flash-attn-triton" | "flash-attn-ck" | "vllm" | "aiter" => {
            return format!(
                "{}: Installation failed. \
                 Ensure PyTorch and ROCm are properly installed first \
                 (these are required dependencies). \
                 Original error: {}",
                component_id, raw_error
            );
        }
        "megatron" => {
            return format!(
                "{}: Megatron-LM installation failed. \
                 Ensure PyTorch and MPI4Py are installed first (required dependencies). \
                 Original error: {}",
                component_id, raw_error
            );
        }
        "deepspeed" => {
            return format!(
                "{}: DeepSpeed installation failed. \
                 Ensure PyTorch is installed first (required dependency). \
                 Original error: {}",
                component_id, raw_error
            );
        }
        _ => {}
    }

    // ── Error-type-specific guidance ────────────────────────────────

    if error_lower.contains("permission denied") || error_lower.contains("sudo") {
        return format!(
            "{}: Permission denied. Try running with elevated privileges or check file/directory permissions. \
             Original error: {}",
            component_id, raw_error
        );
    }

    if error_lower.contains("network")
        || error_lower.contains("connection")
        || error_lower.contains("timeout")
        || error_lower.contains("resolve")
    {
        return format!(
            "{}: Network error — failed to download packages or clone repositories. \
             Check your internet connection and try again. \
             Original error: {}",
            component_id, raw_error
        );
    }

    if error_lower.contains("out of memory")
        || error_lower.contains("cannot allocate")
        || error_lower.contains("killed")
    {
        return format!(
            "{}: Out of memory — the build process was killed due to insufficient memory. \
             Try closing other applications or increasing swap space. \
             Original error: {}",
            component_id, raw_error
        );
    }

    if error_lower.contains("exit code") {
        // Already has exit code context from our execute_native_command improvements
        return raw_error.to_string();
    }

    if error_lower.contains("no such file") || error_lower.contains("not found") {
        return format!(
            "{}: Required file or command not found. \
             Ensure all dependencies are installed before this component. \
             Original error: {}",
            component_id, raw_error
        );
    }

    // ── Generic fallback ────────────────────────────────────────────

    format!(
        "{}: Installation failed. Check the log output above for details. \
         Original error: {}",
        component_id, raw_error
    )
}

/// Resolve a build architecture without silently targeting a different GPU.
fn require_install_gpu_arch(exports: &HashMap<String, String>, component: &str) -> Result<String> {
    let normalize = |value: &str| {
        let value = value.trim().to_ascii_lowercase();
        let valid = value.strip_prefix("gfx").is_some_and(|suffix| {
            (3..=4).contains(&suffix.len())
                && suffix.as_bytes()[0].is_ascii_digit()
                && suffix.bytes().all(|b| b.is_ascii_hexdigit())
        });
        valid.then_some(value)
    };
    if let Some(configured) = exports.get("GPU_ARCH").filter(|value| !value.trim().is_empty()) {
        return normalize(configured).with_context(|| {
            format!("{component} GPU_ARCH is not a concrete AMD GPU target: {configured:?}")
        });
    }
    detect_gpu_arch()
        .and_then(|arch| normalize(&arch))
        .with_context(|| format!("{component} requires a detected AMD GPU architecture; refusing to guess"))
}

/// Detect GPU architecture via sysfs (NO rocminfo).
///
/// Returns `None` if no discrete AMD GPU is detected or gfx arch cannot be resolved.
/// Callers MUST handle the Option — NEVER silently default to gfx000.
pub(crate) fn detect_gpu_arch() -> Option<String> {
    crate::gpu::detect_discrete_amd_gpus()
        .into_iter()
        .find_map(|gpu| gpu.gfx_arch)
}

// NOTE (v0.3.0): iGPU classification is unified in `crate::gpu`. The former
// local `IGPU_PATTERNS` + `is_igpu_name` lived here and diverged from the
// copies in `bootstrap/env_setup`, `hardware`, and `platform/linux`. All call
// sites now route through `crate::gpu::is_integrated_gpu_name` /
// `crate::gpu::is_integrated_by_pci_id` / `crate::gpu::device_is_integrated`.

/// Detects the list of discrete AMD GPUs, filtering out integrated GPUs.
/// Returns a comma-separated string of GPU indices (e.g., "0,1" for first and second GPUs).
///
/// This is the SINGLE entry point every consumer should use for the
/// `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` device mask (Stage 1).
/// Detects the list of discrete AMD GPUs, filtering out integrated GPUs.
/// Returns a comma-separated string of GPU indices (e.g., "0,1" for first and second GPUs).
///
/// This is the SINGLE entry point every consumer should use for the
/// `HIP_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` device mask (Stage 1).
///
/// Returns `"0"` only as the legacy default when NO discrete GPU is detected —
/// preserving backward-compatible visibility for env-var defaulting. Consumers
/// that must distinguish "no dGPU" from "device 0" should call
/// [`detect_discrete_gpus`] instead, which returns an empty `Vec` when none is
/// found.
pub(crate) fn detect_gpu_list() -> String {
    let gpus = detect_discrete_gpus();
    if gpus.is_empty() {
        "0".to_string()
    } else {
        gpus.join(",")
    }
}

/// Detect the discrete AMD GPU indices, **without** the legacy `"0"` fallback.
///
/// Returns an empty `Vec` when no discrete GPU is confirmed by any detector
/// (rocminfo → rocm-smi → lspci → sysfs). This is the canonical "how many real
/// dGPUs are present" answer — use it for `gpu_count` and for emitting device
/// masks only when a dGPU is actually proven (never leak a default `"0"` onto an
/// iGPU-only host). The resolution order mirrors [`detect_gpu_list`].
pub(crate) fn detect_discrete_gpus() -> Vec<String> {
    crate::gpu::detect_discrete_amd_gpus()
        .iter()
        .enumerate()
        .map(|(i, _)| i.to_string())
        .collect()
}

/// Builds a map of ROCm GPU ID -> gfx architecture (e.g., "1" -> "gfx1100").
fn detect_gpu_arch_by_id() -> HashMap<String, String> {
    let mut mapping: HashMap<String, String> = HashMap::new();

    let rocminfo_path = crate::installers::common::utils::resolve_rocminfo_path();
    let Ok(output) = Command::new(&rocminfo_path).output() else {
        return mapping;
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut current_gpu_id: Option<String> = None;

    for line in stdout.lines() {
        let line = line.trim();
        if line.contains("GPU ID:") {
            if let Some(id_part) = line.split(':').nth(1) {
                let id: String = id_part.chars().filter(|c| c.is_ascii_digit()).collect();
                if !id.is_empty() {
                    current_gpu_id = Some(id);
                }
            }
            continue;
        }

        if !line.contains("Name:") || !line.contains("gfx") {
            continue;
        }

        if let Some(id) = current_gpu_id.clone() {
            for token in line.split_whitespace() {
                let cleaned = token.trim_matches(|c: char| !c.is_alphanumeric());
                if cleaned.starts_with("gfx") {
                    mapping.entry(id).or_insert_with(|| cleaned.to_string());
                    break;
                }
            }
        }
    }

    mapping
}

/// Reorders a comma-separated GPU list so the first GPU matches the requested arch when possible.
/// It preserves all original indices and only changes ordering.
///
/// R36: the ordering rule lives in ONE place —
/// [`crate::installers::components::rccl::prioritize_visibility_for_arch`] — because
/// the tokens are not always rocminfo `GPU ID:` digits. In UUID mode they are
/// `GPU-<uuid>` identity tokens, which no ordinals-keyed map can resolve, so a
/// local digit-only implementation silently returned the list untouched and
/// AITER ran against a device of the wrong architecture. That helper maps a UUID
/// token to the same device identity and returns the ORIGINAL tokens reordered.
fn prioritize_gpu_list_for_arch(gpu_list: &str, target_arch: &str) -> String {
    let target_arch = target_arch.trim();
    if target_arch.is_empty() {
        return gpu_list.to_string();
    }

    let tokens: Vec<String> = gpu_list
        .split(',')
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .collect();
    if tokens.len() < 2 {
        return gpu_list.to_string();
    }

    // Ordinal tokens resolve through the rocminfo `GPU ID:` → gfx map; UUID
    // tokens resolve through the detected GPUs. Both are passed so the helper can
    // decide per token, and the original token text is what comes back.
    let arch_by_id = detect_gpu_arch_by_id();
    let gpus = crate::gpu::detect_discrete_amd_gpus();
    let ordered = crate::installers::components::rccl::prioritize_visibility_for_arch(
        &tokens,
        target_arch,
        &arch_by_id,
        &gpus,
    );
    ordered.join(",")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerificationResult {
    Verified,
    Failed,
    Missing,
}

impl VerificationResult {
    fn label(&self) -> &'static str {
        match self {
            VerificationResult::Verified => "Verified",
            VerificationResult::Failed => "Failed",
            VerificationResult::Missing => "Missing",
        }
    }
}

fn resolve_python_bin() -> String {
    if let Ok(value) = std::env::var("MLSTACK_PYTHON_BIN") {
        let value = value.trim();
        if !value.is_empty() {
            return value.to_string();
        }
    }

    if let Ok(value) = std::env::var("UV_PYTHON") {
        let value = value.trim();
        if !value.is_empty() {
            return value.to_string();
        }
    }

    // Tenet 1: prefer the managed global env (~/.mlstack/global) — the SINGLE
    // default env — over discovered interpreters, so the bare `rusty` TUI
    // anchors to it once it has been created (by run_installation / `rusty
    // install`). Explicit MLSTACK_PYTHON_BIN/UV_PYTHON above still win.
    let global_py = crate::platform::environment::mlstack_global_python();
    if global_py.exists() {
        return global_py.to_string_lossy().to_string();
    }

    let home = std::env::var("HOME").unwrap_or_default();

    // uv-managed Pythons — PREFERRED over system Pythons for ML workloads.
    // uv installs to ~/.local/share/uv/python/cpython-3.12.*/bin/python3
    // and symlinks to ~/.local/bin/python3
    // Priority order: 3.12 > 3.13 > 3.11 > 3.10 > everything else (3.14+ is fallback)
    let uv_python_dir = PathBuf::from(&home).join(".local/share/uv/python");
    if let Ok(entries) = std::fs::read_dir(&uv_python_dir) {
        let mut uv_pythons: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let bin = e.path().join("bin/python3");
                if bin.exists() {
                    Some(bin)
                } else {
                    None
                }
            })
            .collect();
        // Sort: 3.12 first, then 3.13, then 3.11, then 3.10, then others
        uv_pythons.sort_by(|a, b| {
            let va = python_version_tuple(a);
            let vb = python_version_tuple(b);
            python_ml_priority(&va).cmp(&python_ml_priority(&vb))
        });
        // First try: find one with ROCm torch
        for python in &uv_pythons {
            if python_has_rocm_torch(&python.to_string_lossy()) {
                return python.to_string_lossy().to_string();
            }
        }
        // Fallback: use first uv python (any will do)
        if let Some(first) = uv_pythons.first() {
            return first.to_string_lossy().to_string();
        }
    }

    // ~/.local/bin/python3 — the uv symlink
    let local_bin_python = format!("{home}/.local/bin/python3");
    if Path::new(&local_bin_python).exists() {
        if python_has_rocm_torch(&local_bin_python) {
            return local_bin_python;
        }
        return local_bin_python;
    }

    // Legacy candidates (component venvs, system pythons)
    let candidates = [
        Path::new(&home)
            .join("rocm_venv")
            .join("bin")
            .join("python"),
        PathBuf::from("/usr/local/bin/python3"),
        PathBuf::from("/usr/bin/python3"),
        PathBuf::from("python3"),
        PathBuf::from("python"),
    ];

    for candidate in &candidates {
        let candidate_str = candidate.to_string_lossy();
        if candidate_str.is_empty() {
            continue;
        }
        if candidate.is_absolute() && !candidate.exists() {
            continue;
        }
        if python_has_rocm_torch(&candidate_str) {
            return candidate_str.to_string();
        }
    }

    for candidate in &candidates {
        let candidate_str = candidate.to_string_lossy();
        if candidate.is_absolute() && !candidate.exists() {
            continue;
        }
        return candidate_str.to_string();
    }

    "python3".to_string()
}

/// Extract (major, minor) from a python binary path.
fn python_version_tuple(path: &Path) -> (u32, u32) {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    // Walk up to parent dir name like "cpython-3.12.12-linux-x86_64-gnu"
    let parent = path
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("");
    // Try parent dir first (more reliable for uv installs)
    if let Some(v) = parse_cpython_version(parent) {
        return v;
    }
    // Fallback to binary name
    if let Some(rest) = name.strip_prefix("python") {
        let parts: Vec<&str> = rest.split('.').collect();
        if parts.len() >= 2 {
            if let (Ok(major), Ok(minor)) = (parts[0].parse::<u32>(), parts[1].parse::<u32>()) {
                return (major, minor);
            }
        }
    }
    (0, 0)
}

/// Parse version from uv cpython dir name like "cpython-3.12.12-linux-x86_64-gnu".
fn parse_cpython_version(dir_name: &str) -> Option<(u32, u32)> {
    let rest = dir_name.strip_prefix("cpython-")?;
    let parts: Vec<&str> = rest.split('.').collect();
    if parts.len() >= 2 {
        let major = parts[0].parse::<u32>().ok()?;
        let minor = parts[1].parse::<u32>().ok()?;
        return Some((major, minor));
    }
    None
}

/// Priority ordering for ML workloads: 3.12 > 3.13 > 3.11 > 3.10 > everything else.
fn python_ml_priority(version: &(u32, u32)) -> (i32, u32) {
    match version {
        (3, 12) => (0, version.1), // highest — ML stable target
        (3, 13) => (1, version.1),
        (3, 11) => (2, version.1),
        (3, 10) => (3, version.1),
        _ => (4, version.1), // 3.14+ is lowest priority
    }
}

fn python_has_rocm_torch(python: &str) -> bool {
    Command::new(python)
        .arg("-c")
        .arg(
            "import torch, sys; ok=hasattr(torch,'__version__') and hasattr(torch,'version') and getattr(torch.version,'hip', None); sys.exit(0 if ok else 1)",
        )
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn default_component_input(component_id: &str) -> Option<&'static str> {
    match component_id {
        "ml-stack-core" => Some("9\n0\n"),
        _ => None,
    }
}

fn parse_progress(line: &str) -> Option<f32> {
    let lower = line.to_lowercase();
    if let Some(percent_idx) = lower.find('%') {
        let prefix = &lower[..percent_idx];
        let digits: String = prefix
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if !digits.is_empty() {
            let value: String = digits.chars().rev().collect();
            if let Ok(percent) = value.parse::<f32>() {
                return Some((percent / 100.0).min(1.0));
            }
        }
    }
    if lower.contains("progress") && lower.contains("100") {
        return Some(1.0);
    }
    // ninja/make build progress: "[N/M] action" -> N/M. Surfaced to the bar so
    // long native compiles (e.g. Flash Attention CK's ~2800 translation units)
    // show real per-TU progress instead of a frozen wheel-build spinner.
    if let Some(bracket) = line.find('[') {
        if let Some(close) = line[bracket..].find(']') {
            let inside = &line[bracket + 1..bracket + close];
            if let Some(slash) = inside.find('/') {
                let (n_str, m_str) = inside.split_at(slash);
                if let (Ok(n), Ok(m)) = (
                    n_str.trim().parse::<f32>(),
                    m_str[1..].trim().parse::<f32>(),
                ) {
                    if m > 0.0 && n <= m {
                        return Some((n / m).min(1.0));
                    }
                }
            }
        }
    }
    None
}

fn needs_sudo() -> bool {
    #[cfg(unix)]
    {
        !crate::installers::common::utils::is_effective_root()
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn strip_ansi_codes(s: &str) -> String {
    let mut clean = String::with_capacity(s.len());
    let mut in_escape = false;
    for c in s.chars() {
        if c == '\x1b' {
            in_escape = true;
        } else if in_escape {
            if ('@'..='~').contains(&c) || c == 'm' {
                in_escape = false;
            }
        } else {
            clean.push(c);
        }
    }
    clean
}

fn sanitize_output_line(line: &str) -> String {
    let stripped = strip_ansi_codes(line);
    let mut clean = String::with_capacity(stripped.len());
    for c in stripped.chars() {
        if c == '\t' {
            clean.push(' ');
        } else if !c.is_control() {
            clean.push(c);
        }
    }
    clean
}

fn should_suppress_verification_line(line: &str, target_id: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return true;
    }

    let lower = trimmed.to_lowercase();
    if is_exception_or_traceback_line(&lower) {
        return false;
    }

    if lower.contains("amdgpu.ids")
        || lower.contains("tool-lib")
        || lower.contains("cannot load tool")
        || lower.contains("libdrm/amdgpu.ids: no such file or directory")
    {
        return true;
    }

    if (target_id == "rocm" || target_id == "rocm-smi")
        && (lower.starts_with("======")
            || lower.starts_with("====")
            || lower.starts_with("---")
            || lower.contains("the info is not accurate")
            || lower.contains("================================")
            || lower.starts_with('{')
            || lower.starts_with('[')
            || lower.starts_with(']')
            || lower.starts_with('}')
            || lower.starts_with("\"card")
            || lower.starts_with("device ")
            || lower.starts_with("*****"))
    {
        return true;
    }

    false
}

fn is_exception_or_traceback_line(lowercase_line: &str) -> bool {
    lowercase_line.contains("traceback")
        || lowercase_line.contains("exception")
        || lowercase_line.contains("segmentation fault")
        || lowercase_line.contains("fatal:")
        || lowercase_line.contains("error:")
        || lowercase_line.starts_with("error ")
}

/// Run a benchmark component natively via the `benchmark_runners` module.
///
/// Maps component IDs to benchmark names and dispatches through the
/// native Rust benchmark runner instead of spawning bash scripts.
fn run_native_benchmark(component_id: &str, sender: &Sender<InstallerEvent>) -> Result<()> {
    use crate::benchmark_runners;

    let bench_name = match component_id {
        "mlperf-inference" => "all",
        "rocm-benchmarks" => "gpu-capability",
        "gpu-memory-bandwidth" => "memory-bandwidth",
        "rocm-smi-bench" => "gpu-capability",
        "pytorch-performance" => "pytorch",
        "vllm-performance" => "vllm",
        "deepspeed-performance" => "deepspeed",
        "megatron-performance" => "megatron",
        "onnx-performance" => "onnx",
        "rusty-llama-performance" => "llama-cpp",
        "flash-attention-ck-performance" => "flash-attention-ck",
        "all-benchmarks" => "all",
        _ => bail!("Unknown benchmark component: {}", component_id),
    };

    let _ = sender.send(InstallerEvent::Log(
        format!("[native] Running {} benchmark...", component_id),
        false,
    ));

    let _ = sender.send(InstallerEvent::Progress {
        component_id: component_id.to_string(),
        progress: 0.3,
        message: format!("Running {} benchmark", component_id),
    });

    match benchmark_runners::run_benchmark(bench_name) {
        Ok(output) => {
            let _ = sender.send(InstallerEvent::Log(
                format!(
                    "[native] {} benchmark completed: {} ({} ms)",
                    component_id,
                    if output.success { "SUCCESS" } else { "FAILED" },
                    output.execution_time_ms
                ),
                false,
            ));
            // Persist the result as JSON to the benchmark log dir so the
            // Benchmarks page + HTML export pick it up (otherwise the summary
            // shows "No Data available"). Reshapes metrics into the top-level
            // "results" object that parse_benchmark_json expects.
            persist_benchmark_result(bench_name, &output);
            if !output.errors.is_empty() {
                for err in &output.errors {
                    let _ = sender.send(InstallerEvent::Log(
                        format!("[native] {} error: {}", component_id, err),
                        false,
                    ));
                }
            }
            if !output.success {
                let error_details = output.errors.join("; ");
                bail!(
                    "{} benchmark failed: {}",
                    component_id,
                    if error_details.is_empty() {
                        "unknown error".to_string()
                    } else {
                        error_details
                    }
                );
            }
            Ok(())
        }
        Err(err) => {
            let _ = sender.send(InstallerEvent::Log(
                format!("[native] {} benchmark error: {}", component_id, err),
                false,
            ));
            bail!("{} benchmark error: {}", component_id, err)
        }
    }
}

/// Persist a benchmark result as JSON to the benchmark log dir so the Benchmarks
/// page (`load_benchmark_results`) and HTML export pick it up.
///
/// `convert_result` nests the metrics under `results.metrics`, but
/// `parse_benchmark_json` looks for the `prefill_*_tps_gpu*` / `decode_*_tps_gpu*`
/// keys at the `results` level (it does not recurse into `metrics`), so the
/// payload is reshaped to `{"results": <metrics>, ...}`.
///
/// Tries each scanned log dir in turn and writes to the first that succeeds —
/// `~/.rusty-stack/logs` can be root-owned (from a prior sudo run), so we fall
/// back through `$TMPDIR/rusty-stack/logs` (also scanned) rather than silently
/// dropping the result.
fn persist_onnx_install_status(version: &str, providers: &[&str]) {
    let provider = providers
        .iter()
        .find(|p| matches!(**p, "MIGraphXExecutionProvider" | "ROCMExecutionProvider"))
        .copied()
        .unwrap_or("none");
    persist_benchmark_result(
        "onnx",
        &crate::benchmark_runners::BenchmarkOutput {
            name: "onnx".to_string(),
            success: true,
            execution_time_ms: 0,
            results: serde_json::json!({
                "ort_version": version,
                "provider": provider,
                "providers_available": providers,
                "provider_priority": ["MIGraphXExecutionProvider", "ROCMExecutionProvider"],
                "install_status": "provider_ready",
                "benchmark_status": "not_run",
                "graph_opt_level": "ORT_ENABLE_ALL",
                "session_create_ms": 0.0,
                "inference_latency_p50_ms": 0.0,
                "inference_latency_p95_ms": 0.0,
                "inference_latency_p99_ms": 0.0,
                "throughput_inf_per_sec": 0.0,
                "peak_rss_mb": 0.0,
                "quantized_supported": false,
                "inference_samples": []
            }),
            errors: Vec::new(),
        },
    );
}

fn persist_benchmark_result(bench_name: &str, output: &crate::benchmark_runners::BenchmarkOutput) {
    let metrics = output
        .results
        .get("metrics")
        .cloned()
        .unwrap_or_else(|| output.results.clone());
    let payload = serde_json::json!({
        "name": output.name.clone(),
        "success": output.success,
        "execution_time_ms": output.execution_time_ms as u64,
        "results": metrics,
        "errors": serde_json::to_value(&output.errors).unwrap_or_default(),
    });
    let body = match serde_json::to_string_pretty(&payload) {
        Ok(s) => s,
        Err(_) => return,
    };
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let fname = format!("{bench_name}_benchmarks_{ts}.json");

    let mut candidates: Vec<std::path::PathBuf> =
        crate::benchmark_logs::benchmark_log_directories();
    if let Some(home) = std::env::var("HOME").ok().filter(|s| !s.is_empty()) {
        candidates.push(
            std::path::Path::new(&home)
                .join(".rusty-stack")
                .join("logs"),
        );
    }
    let tmp = std::env::var("TMPDIR").unwrap_or_else(|_| "/tmp".to_string());
    candidates.push(std::path::Path::new(&tmp).join("rusty-stack").join("logs"));

    for dir in candidates {
        let _ = std::fs::create_dir_all(&dir);
        if std::fs::write(dir.join(&fname), &body).is_ok() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn package_purge_is_bound_to_selected_python_interpreter() {
        let selected = "/managed/project-venv/bin/python";
        let command = super::build_pip_uninstall(selected, &["torch", "torchvision"]);
        match command {
            super::NativeCommand::Pip { program, args } => {
                assert_eq!(program, selected);
                let expected: Vec<String> =
                    ["-I", "-m", "pip", "--isolated", "uninstall", "-y", "torch", "torchvision"]
                        .iter()
                        .map(|arg| arg.to_string())
                        .collect();
                assert_eq!(args, expected);
                assert!(!args.iter().any(|arg| arg == "uv" || arg == "pip3"));
            }
            _ => panic!("purge must use selected Python's pip module"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn verification_interpreter_is_identified_by_venv_prefix_not_python_symlink() {
        let home = tempfile::tempdir().unwrap();
        let selected = home.path().join(".mlstack/envs/selected");
        let other = home.path().join(".mlstack/envs/other");
        for env_dir in [&selected, &other] {
            let output = std::process::Command::new("python3")
                .args(["-m", "venv", "--without-pip"])
                .arg(env_dir)
                .output()
                .expect("python3 must be available to create venv verification fixtures");
            assert!(
                output.status.success(),
                "venv fixture creation failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let selected_python = selected.join("bin/python");
        let other_python = other.join("bin/python");
        assert_eq!(
            std::fs::canonicalize(&selected_python).unwrap(),
            std::fs::canonicalize(&other_python).unwrap(),
            "independent venv executables normally resolve to the same base Python"
        );
        assert!(super::python_has_expected_prefix(
            selected_python.to_str().unwrap(),
            &selected
        ));
        assert!(
            !super::python_has_expected_prefix(other_python.to_str().unwrap(), &selected),
            "another venv using the same base interpreter must not pass selected-scope verification"
        );
    }

    #[test]
    fn named_scope_skips_only_shared_shell_environment_actions() {
        for id in ["permanent-env", "basic-env", "enhanced-env"] {
            assert!(is_shared_environment_action(id));
        }
        for id in ["rocm", "pytorch", "aiter", "verify-basic"] {
            assert!(!is_shared_environment_action(id));
        }
    }

    #[test]
    fn process_gpu_masks_are_not_combined_with_stale_shared_masks() {
        let shared = HashMap::from([
            ("ROCR_VISIBLE_DEVICES".into(), "2".into()),
            ("HIP_VISIBLE_DEVICES".into(), "0".into()),
        ]);
        let configured = gpu_visibility_with(&shared, |_| None);
        assert_eq!(configured[0].1.as_deref(), Some("2"));
        assert_eq!(configured[1].1.as_deref(), Some("0"));
        let process = gpu_visibility_with(&shared, |key|
            (key == "HIP_VISIBLE_DEVICES").then(|| "1".into()));
        assert_eq!(process[0].1, None, "never invent a physical ROCr mask from HIP position");
        assert_eq!(process[1].1.as_deref(), Some("1"));
        let explicit_clear = gpu_visibility_with(&shared, |key|
            (key == "ROCR_VISIBLE_DEVICES").then(String::new));
        assert_eq!(explicit_clear[0].1.as_deref(), Some(""));
        assert_eq!(explicit_clear[1].1, None);
    }

    #[test]
    fn native_python_env_is_bound_to_selected_install_target() {
        let (sender, _receiver) = std::sync::mpsc::channel();
        let exports = std::collections::HashMap::from([
            ("MLSTACK_PYTHON_BIN".to_string(), "/foreign/global/bin/python".to_string()),
            ("UV_PYTHON".to_string(), "/foreign/global/bin/python".to_string()),
        ]);
        let ctx = super::NativeInstallerContext {
            sudo_password: None,
            batch_mode: true,
            install_method: "venv",
            sender: &sender,
            user_home: "/tmp/mlstack-test-home",
            env_exports: &exports,
            vllm_version_lag: 0,
            vllm_version_min_age_days: 0,
            target_version: None,
            python_bin: "/managed/named/bin/python",
            rocm_runtime: &std::cell::OnceCell::new(),
        };
        let env = super::build_common_env(&ctx);
        for key in ["MLSTACK_PYTHON_BIN", "UV_PYTHON"] {
            assert_eq!(env.iter().filter(|(name, _)| name.as_str() == key).count(), 1);
            assert_eq!(
                env.iter().rev().find(|(candidate, _)| candidate.as_str() == key).map(|(_, value)| value.as_str()),
                Some("/managed/named/bin/python"),
                "native command env must override stale shared exports for {key}"
            );
        }
        assert_eq!(ctx.python_bin, "/managed/named/bin/python");
    }

    #[test]
    fn rejected_global_environment_cannot_fall_back_to_foreign_python() {
        let result = super::require_global_python(Err(anyhow::anyhow!("untrusted global path")));
        assert!(result.is_err(), "global setup errors must reach the fail-closed branch");
    }

    #[test]
    fn named_env_does_not_rewrite_shared_mlstack_env() {
        let _env = crate::test_support::lock_env();
        let previous = std::env::var("MLSTACK_ENV_NAME").ok();
        std::env::set_var("MLSTACK_ENV_NAME", "isolated-test");
        let home = tempfile::tempdir().unwrap();
        let shared = home.path().join(".mlstack_env");
        std::fs::write(&shared, "# preserve shared user state\nexport KEEP_ME=1\n").unwrap();
        let before = std::fs::read(&shared).unwrap();
        let result = super::ensure_mlstack_env(home.path().to_str().unwrap(), "venv", true).unwrap();
        assert!(matches!(result, super::EnvUpdate::Unchanged));
        assert_eq!(std::fs::read(&shared).unwrap(), before);
        match previous {
            Some(value) => std::env::set_var("MLSTACK_ENV_NAME", value),
            None => std::env::remove_var("MLSTACK_ENV_NAME"),
        }
    }

    #[test]
    fn pin_pip_requirement_pins_target_and_drops_upgrade() {
        let a: Vec<String> = ["-m", "pip", "install", "--upgrade", "deepspeed", "einops"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let out = super::pin_pip_requirement(a.clone(), "deepspeed", Some(" 0.19.7 "));
        assert_eq!(out, ["-m", "pip", "install", "deepspeed==0.19.7", "einops"]);
        assert_eq!(super::pin_pip_requirement(a.clone(), "deepspeed", None), a);
        assert_eq!(
            super::pin_pip_requirement(a.clone(), "deepspeed", Some("")),
            a
        );
    }

    #[test]
    fn pin_pip_requirement_overrides_existing_specifier() {
        // A planned pin replaces any specifier already on the requirement
        // token instead of coexisting with it (e.g. `name>=old name==new`).
        let a: Vec<String> = ["-m", "pip", "install", "deepspeed>=0.18", "einops"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let out = super::pin_pip_requirement(a, "deepspeed", Some("0.19.7"));
        assert_eq!(out, ["-m", "pip", "install", "deepspeed==0.19.7", "einops"]);
        // Extras and sibling packages sharing the prefix are left alone.
        let b: Vec<String> = [
            "-m",
            "pip",
            "install",
            "deepspeed[extra]==0.18",
            "deepspeed-tools",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let out = super::pin_pip_requirement(b, "deepspeed", Some("0.19.7"));
        assert_eq!(
            out,
            [
                "-m",
                "pip",
                "install",
                "deepspeed==0.19.7",
                "deepspeed-tools"
            ]
        );
        // Opaque targets are not versions: the unversioned upgrade command
        // stays intact instead of becoming an invalid `name==latest` pin.
        let c: Vec<String> = ["-m", "pip", "install", "--upgrade", "deepspeed"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            super::pin_pip_requirement(c.clone(), "deepspeed", Some("latest")),
            c
        );
        assert_eq!(
            super::pin_pip_requirement(c.clone(), "deepspeed", Some("installed")),
            c
        );
        assert_eq!(
            super::pin_pip_requirement(c.clone(), "deepspeed", Some(" Latest ")),
            c
        );
    }

    #[test]
    fn explicit_update_target_predicate_and_gate_stay_paired() {
        let _guard = crate::test_support::lock_env();
        std::env::remove_var("MLSTACK_UNSEAL_CORE");
        // Only a concrete, confirmed version target counts as explicit.
        assert!(!super::is_explicit_update_target(None));
        assert!(!super::is_explicit_update_target(Some("")));
        assert!(!super::is_explicit_update_target(Some("   ")));
        assert!(!super::is_explicit_update_target(Some("latest")));
        assert!(!super::is_explicit_update_target(Some("Installed")));
        assert!(super::is_explicit_update_target(Some("7.14.1")));
        assert!(super::is_explicit_update_target(Some(" 0.19.7 ")));
        // With no explicit target (and no user-set unseal), the sealed-core
        // gate stays shut — plain installs must keep the reuse semantics.
        assert!(!super::unseal_core_requested());
    }

    #[test]
    fn update_rocm_channel_maps_planned_target_and_matches_planner_precedence() {
        use crate::installers::components::rocm::RocmChannel;
        let _guard = crate::test_support::lock_env();
        // Concrete planned target → its own channel, regardless of env vars.
        std::env::set_var("ROCM_CHANNEL", "bogus");
        assert_eq!(
            super::update_rocm_channel(Some("7.14.1")),
            RocmChannel::Latest
        );
        assert_eq!(
            super::update_rocm_channel(Some("7.2.4")),
            RocmChannel::Legacy
        );
        // Without a concrete target the planner's shared resolver applies —
        // including the invalid-value-is-authoritative precedence (Latest,
        // never the env file's channel).
        assert_eq!(super::update_rocm_channel(None), RocmChannel::Latest);
        assert_eq!(
            super::update_rocm_channel(Some("latest")),
            RocmChannel::Latest
        );
        std::env::remove_var("ROCM_CHANNEL");
    }

    #[test]
    fn scoped_env_override_restores_previous_values_on_drop() {
        let _guard = crate::test_support::lock_env();
        std::env::set_var("MLSTACK_FORCE_REINSTALL", "user-set");
        std::env::remove_var("MLSTACK_UNSEAL_CORE");
        {
            let _scope = super::ScopedEnvOverride::setting(&[
                ("MLSTACK_FORCE_REINSTALL", "1"),
                ("MLSTACK_UNSEAL_CORE", "1"),
            ]);
            assert_eq!(std::env::var("MLSTACK_FORCE_REINSTALL").as_deref(), Ok("1"));
            assert_eq!(std::env::var("MLSTACK_UNSEAL_CORE").as_deref(), Ok("1"));
        }
        // Drop restored the user-set value and removed the previously-absent
        // var — a sequential apply cannot inherit this invocation's consent.
        assert_eq!(
            std::env::var("MLSTACK_FORCE_REINSTALL").as_deref(),
            Ok("user-set")
        );
        assert!(std::env::var("MLSTACK_UNSEAL_CORE").is_err());
        std::env::remove_var("MLSTACK_FORCE_REINSTALL");
    }

    use super::*;

    // ── safe_rocm_path: real ROCm CLI tools must win over pip shims ────
    // Regression: rocm-sdk-core's rocminfo shim in ~/.mlstack/global/bin exits
    // 8 (HSA out of resources) but precedes /opt/rocm/bin on PATH, breaking
    // aiter's chip_info. safe_rocm_path must put /opt/rocm/bin first.

    #[test]
    fn process_rocm_channel_overrides_shared_latest() {
        let mut exports = HashMap::new();
        exports.insert("ROCM_CHANNEL".into(), "latest".into());
        let _lock = crate::test_support::lock_env();
        let old_channel = std::env::var("ROCM_CHANNEL").ok();
        let old_version = std::env::var("ROCM_VERSION").ok();
        std::env::set_var("ROCM_CHANNEL", "stable");
        std::env::remove_var("ROCM_VERSION");
        assert_eq!(effective_rocm_selector(&exports), ("7.14.0".into(), "stable".into()));
        restore_test_env("ROCM_CHANNEL", old_channel);
        restore_test_env("ROCM_VERSION", old_version);
    }

    #[test]
    fn no_file_selector_defaults_to_latest() {
        let _lock = crate::test_support::lock_env();
        let old_channel = std::env::var("ROCM_CHANNEL").ok();
        let old_version = std::env::var("ROCM_VERSION").ok();
        std::env::remove_var("ROCM_CHANNEL");
        std::env::remove_var("ROCM_VERSION");
        assert_eq!(effective_rocm_selector(&HashMap::new()), ("7.14.1".into(), "latest".into()));
        restore_test_env("ROCM_CHANNEL", old_channel);
        restore_test_env("ROCM_VERSION", old_version);
    }

    #[test]
    fn native_fallback_reports_version_from_selected_prefix_not_requested_target() {
        let _lock = crate::test_support::lock_env();
        let old_channel = std::env::var("ROCM_CHANNEL").ok();
        let old_version = std::env::var("ROCM_VERSION").ok();
        let old_path = std::env::var("ROCM_PATH").ok();
        std::env::set_var("ROCM_CHANNEL", "latest");
        std::env::remove_var("ROCM_VERSION");
        let home = tempfile::tempdir().unwrap();
        let native = home.path().join("native-rocm");
        std::fs::create_dir_all(native.join(".info")).unwrap();
        std::fs::write(native.join(".info/version"), "7.2.4\n").unwrap();
        std::env::set_var("ROCM_PATH", &native);
        let active = resolve_active_rocm_runtime(home.path().to_str().unwrap(), &HashMap::new());
        assert_eq!(active.prefix, native.to_string_lossy());
        assert_eq!(active.actual_version.as_deref(), Some("7.2.4"));
        assert_eq!(active.desired_version, "7.14.1");
        assert_eq!(active.desired_channel, "latest");
        assert_eq!(active.effective_channel.as_deref(), Some("legacy"));
        assert_eq!(
            crate::installers::components::rccl::RcclInstaller::repair_profile_id_for_runtime(
                active.actual_version.as_deref().unwrap(),
                active.effective_channel.as_deref().unwrap(),
            )
            .unwrap(),
            "rocm-7.2.x",
            "the selected native 7.2.4 runtime must resolve the same pinned RCCL profile as production dispatch"
        );
        for (version, channel) in [
            ("7.2.3", "legacy"),
            ("7.2.5", "legacy"),
            ("7.2.4", "latest"),
            ("7.2.4", "stable"),
            ("7.14.1", "latest"),
        ] {
            assert!(
                crate::installers::components::rccl::RcclInstaller::repair_profile_id_for_runtime(version, channel).is_err(),
                "unsupported RCCL repair profile for {version}/{channel}"
            );
        }
        restore_test_env("ROCM_CHANNEL", old_channel);
        restore_test_env("ROCM_VERSION", old_version);
        restore_test_env("ROCM_PATH", old_path);
    }

    #[test]
    fn native_prefix_without_proven_version_does_not_claim_default_selector() {
        let _lock = crate::test_support::lock_env();
        let old_channel = std::env::var("ROCM_CHANNEL").ok();
        let old_version = std::env::var("ROCM_VERSION").ok();
        let old_path = std::env::var("ROCM_PATH").ok();
        std::env::set_var("ROCM_CHANNEL", "latest");
        std::env::remove_var("ROCM_VERSION");
        let home = tempfile::tempdir().unwrap();
        let native = home.path().join("native-rocm");
        std::fs::create_dir_all(&native).unwrap();
        std::env::set_var("ROCM_PATH", &native);
        let active = resolve_active_rocm_runtime(home.path().to_str().unwrap(), &HashMap::new());
        assert_eq!(active.actual_version, None);
        assert_eq!(active.desired_version, "7.14.1");
        restore_test_env("ROCM_CHANNEL", old_channel);
        restore_test_env("ROCM_VERSION", old_version);
        restore_test_env("ROCM_PATH", old_path);
    }

    #[cfg(unix)]
    #[test]
    fn no_file_selector_resolves_installed_default_wheel() {
        use std::os::unix::fs::PermissionsExt;
        let _lock = crate::test_support::lock_env();
        let old_channel = std::env::var("ROCM_CHANNEL").ok();
        let old_version = std::env::var("ROCM_VERSION").ok();
        std::env::remove_var("ROCM_CHANNEL");
        std::env::remove_var("ROCM_VERSION");
        let home = tempfile::tempdir().unwrap();
        let venv = home.path().join(".mlstack/rocm/7.14.1");
        let site = venv.join("lib/python3.12/site-packages");
        let sdk = site.join("_rocm_sdk_core");
        std::fs::create_dir_all(venv.join("bin")).unwrap();
        std::fs::write(venv.join("bin/python"), "python").unwrap();
        std::fs::create_dir_all(site.join("rocm_sdk_core-7.14.1.dist-info")).unwrap();
        std::fs::create_dir_all(sdk.join(".info")).unwrap();
        std::fs::write(sdk.join(".info/version"), "7.14.1\n").unwrap();
        std::fs::create_dir_all(sdk.join("bin")).unwrap();
        let hipcc = sdk.join("bin/hipcc");
        std::fs::write(&hipcc, "#!/bin/sh\necho 'HIP version: 7.14.60850-0000000'\n").unwrap();
        std::fs::set_permissions(&hipcc, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::create_dir_all(sdk.join("lib")).unwrap();
        std::fs::write(sdk.join("lib/libamdhip64.so"), "library").unwrap();
        let runtime = resolve_active_rocm_runtime(home.path().to_str().unwrap(), &HashMap::new());
        assert_eq!(runtime.prefix, sdk.to_string_lossy());
        assert_eq!(runtime.actual_version.as_deref(), Some("7.14.1"));
        assert!(runtime.rocminfo().is_err(), "must not fall through to an ambient rocminfo");
        let selected_info = sdk.join("bin/rocminfo");
        std::fs::write(&selected_info, "#!/bin/sh\nexit 0\n").unwrap();
        assert_eq!(runtime.rocminfo().unwrap(), selected_info);
        restore_test_env("ROCM_CHANNEL", old_channel);
        restore_test_env("ROCM_VERSION", old_version);
    }

    fn restore_test_env(key: &str, value: Option<String>) {
        if let Some(value) = value { std::env::set_var(key, value); } else { std::env::remove_var(key); }
    }

    #[test]
    fn safe_path_preserves_selected_command_path_order() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("sdk");
        std::fs::create_dir_all(prefix.join("bin")).unwrap();
        std::fs::create_dir_all(prefix.join("hip/bin")).unwrap();
        let inherited = "/custom/cmd/bin:/usr/bin";
        let result = safe_rocm_path_for_command(inherited, prefix.to_str().unwrap(), false).unwrap();
        assert!(result.starts_with(&format!("{}:{}:", prefix.join("bin").display(), prefix.join("hip/bin").display())));
        assert!(result.ends_with(inherited));
        assert!(safe_rocm_path_for_command(inherited, prefix.to_str().unwrap(), true).is_none(),
            "privileged commands must not receive user-managed ROCm bins in PATH");
    }

    #[test]
    fn test_safe_rocm_path_prepends_rocm_bin() {
        // safe_rocm_path returns the inherited PATH unchanged when
        // /opt/rocm/bin is absent, so these prepend/dedup assertions only hold
        // on a host with ROCm installed. Guard like the pass-through test does
        // to avoid panicking on standard CI runners.
        if !Path::new("/opt/rocm/bin").exists() {
            eprintln!("skip: /opt/rocm/bin absent (CI host) — prepend behavior is pass-through");
            return;
        }
        let p = safe_rocm_path("/home/scooter/.mlstack/global/bin:/usr/bin:/bin");
        let rocm = p.find("/opt/rocm/bin").unwrap();
        let shim = p.find("/home/scooter/.mlstack/global/bin").unwrap();
        assert!(
            rocm < shim,
            "/opt/rocm/bin must precede the venv bin: got {p}"
        );
        // hip/bin too, and all original entries preserved.
        assert!(p.contains("/opt/rocm/hip/bin"));
        assert!(p.contains("/usr/bin") && p.contains("/bin"));
    }

    #[test]
    fn test_safe_rocm_path_dedupes_rocm_entries() {
        // Dedup of literal /opt/rocm/bin substrings holds regardless of whether
        // ROCm is installed (the input carries the literals), but guard anyway
        // for consistency with the other two safe_rocm_path tests.
        if !Path::new("/opt/rocm/bin").exists() {
            eprintln!("skip: /opt/rocm/bin absent (CI host)");
            return;
        }
        let p = safe_rocm_path("/opt/rocm/bin:/usr/bin:/opt/rocm/hip/bin");
        assert_eq!(
            p.matches("/opt/rocm/bin").count(),
            1,
            "rocm/bin must appear exactly once: got {p}"
        );
        assert_eq!(p.matches("/opt/rocm/hip/bin").count(), 1);
    }

    #[test]
    fn test_safe_rocm_path_passes_through_when_rocm_absent() {
        // When /opt/rocm/bin doesn't exist the function must not prepend a
        // non-existent dir (it would shadow nothing and mislead). It returns
        // the inherited PATH unchanged. We can't remove /opt/rocm in a test,
        // so assert the pure property: if rocm/bin IS present it's first,
        // otherwise identity. Guarded by existence on the host.
        let inherited = "/usr/local/bin:/usr/bin";
        if Path::new("/opt/rocm/bin").exists() {
            assert!(safe_rocm_path(inherited).starts_with("/opt/rocm/bin"));
        } else {
            assert_eq!(safe_rocm_path(inherited), inherited);
        }
    }

    // ── iGPU filtering: parse_rocminfo_for_discrete_gpus (tenet 3) ─────
    // Target topology: 2 dGPU (gfx1100 RX 7900 XTX, gfx1101 RX 7800 XT) +
    // 1 iGPU (gfx1036 Raphael). The iGPU must NEVER appear; dGPUs never missed.

    // -------------------------------------------------------------------
    // Error handling tests (fix-installation-silent-failures)
    // -------------------------------------------------------------------

    #[test]
    fn test_format_user_friendly_error_permission_denied() {
        let msg = format_user_friendly_error("rocm", "Permission denied: /opt/rocm");
        assert!(
            msg.contains("Permission denied"),
            "Should mention permission issue"
        );
        assert!(
            msg.contains("elevated privileges"),
            "Should suggest running with sudo"
        );
    }

    #[test]
    fn test_native_maintenance_actions_use_native_verdict() {
        let repair = Component {
            id: "rccl-repair".into(),
            name: "Repair RCCL Multi-GPU".into(),
            description: String::new(),
            script: String::new(),
            category: Category::Maintenance,
            required: false,
            selected: true,
            installed: false,
            progress: 0.0,
            estimate: String::new(),
            needs_sudo: false,
            experimental: false,
            note: None,
        };
        let verify = Component {
            id: "verify-basic".into(),
            name: "Verify Installation".into(),
            description: String::new(),
            script: String::new(),
            category: Category::Maintenance,
            required: false,
            selected: true,
            installed: false,
            progress: 0.0,
            estimate: String::new(),
            needs_sudo: false,
            experimental: false,
            note: None,
        };
        let normal = Component {
            id: "pytorch".into(),
            name: "PyTorch with ROCm".into(),
            description: String::new(),
            script: String::new(),
            category: Category::Foundation,
            required: true,
            selected: true,
            installed: false,
            progress: 0.0,
            estimate: String::new(),
            needs_sudo: false,
            experimental: false,
            note: None,
        };

        assert!(is_native_maintenance_action(&repair));
        assert!(!is_native_maintenance_action(&verify));
        assert!(!is_native_maintenance_action(&normal));

        let success = native_maintenance_action_outcome(&repair, true);
        assert!(success.success);
        assert!(success.report_lines[0].contains("reported success"));

        let failure = native_maintenance_action_outcome(&repair, false);
        assert!(!failure.success);
        assert!(failure.report_lines[0].contains("reported failure"));
    }

    #[test]
    fn test_benchmark_patterns_match_native_output_filenames() {
        assert_eq!(
            benchmark_pattern_for_target("rocm-benchmarks"),
            Some("gpu-capability_benchmarks")
        );
        assert_eq!(
            benchmark_pattern_for_target("gpu-memory-bandwidth"),
            Some("memory-bandwidth_benchmarks")
        );
        assert_eq!(
            benchmark_pattern_for_target("all-benchmarks"),
            Some("all_benchmarks")
        );
        assert_eq!(
            benchmark_pattern_for_target("onnx-performance"),
            Some("onnx_benchmarks")
        );
    }

    #[test]
    fn test_single_benchmark_results_render_metrics_and_errors() {
        let lines = benchmark_result_lines_from_json(&serde_json::json!({
            "name": "vllm",
            "success": false,
            "execution_time_ms": 248842,
            "results": {
                "mode": "degraded",
                "reason": "model timed out",
                "throughput_tokens_per_sec": 0.0,
                "visible_devices": "0,1"
            },
            "errors": ["model timed out after 240 seconds"]
        }));
        let joined = lines.join("\n");

        assert!(joined.contains("MODE: degraded"));
        assert!(joined.contains("REASON: model timed out"));
        assert!(joined.contains("THROUGHPUT TOKENS PER SEC: 0"));
        assert!(joined.contains("ERROR: model timed out after 240 seconds"));
    }

    #[test]
    fn test_persist_onnx_install_status_writes_clean_status_artifact() {
        let _global_env = crate::test_support::lock_env();
        let old_home = std::env::var("HOME").ok();
        let old_tmpdir = std::env::var("TMPDIR").ok();
        let old_log_dir = std::env::var("MLSTACK_LOG_DIR").ok();
        let root = std::env::temp_dir().join(format!(
            "rusty-stack-persist-onnx-status-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let logs = root.join("logs");
        let tmp = root.join("tmp");
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::create_dir_all(&tmp).unwrap();
        std::env::set_var("HOME", &root);
        std::env::set_var("TMPDIR", &tmp);
        std::env::set_var("MLSTACK_LOG_DIR", &logs);

        persist_onnx_install_status(
            "1.27.1",
            &["MIGraphXExecutionProvider", "CPUExecutionProvider"],
        );

        let written = std::fs::read_dir(&logs)
            .unwrap()
            .find_map(|entry| {
                let path = entry.ok()?.path();
                (path
                    .file_name()?
                    .to_string_lossy()
                    .starts_with("onnx_benchmarks_"))
                .then_some(path)
            })
            .expect("onnx status log should be written");
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(written).unwrap()).unwrap();

        if let Some(home) = old_home {
            std::env::set_var("HOME", home);
        } else {
            std::env::remove_var("HOME");
        }
        if let Some(tmpdir) = old_tmpdir {
            std::env::set_var("TMPDIR", tmpdir);
        } else {
            std::env::remove_var("TMPDIR");
        }
        if let Some(log_dir) = old_log_dir {
            std::env::set_var("MLSTACK_LOG_DIR", log_dir);
        } else {
            std::env::remove_var("MLSTACK_LOG_DIR");
        }
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(json["success"], true);
        assert_eq!(json["errors"].as_array().unwrap().len(), 0);
        assert_eq!(json["results"]["provider"], "MIGraphXExecutionProvider");
        assert_eq!(json["results"]["benchmark_status"], "not_run");
    }

    #[test]
    fn test_persist_full_suite_keeps_nested_results() {
        let _global_env = crate::test_support::lock_env();
        let old_home = std::env::var("HOME").ok();
        let old_tmpdir = std::env::var("TMPDIR").ok();
        let old_log_dir = std::env::var("MLSTACK_LOG_DIR").ok();
        let root = std::env::temp_dir().join(format!(
            "rusty-stack-persist-full-suite-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let logs = root.join("logs");
        let tmp = root.join("tmp");
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::create_dir_all(&tmp).unwrap();
        std::env::set_var("HOME", &root);
        std::env::set_var("TMPDIR", &tmp);
        std::env::set_var("MLSTACK_LOG_DIR", &logs);

        let output = crate::benchmark_runners::BenchmarkOutput {
            name: "all".into(),
            success: true,
            execution_time_ms: 1,
            results: serde_json::json!({
                "memory_bandwidth": {
                    "success": true,
                    "execution_time_ms": 1,
                    "metrics": {"hbm_peak_gb_s": 123.0}
                }
            }),
            errors: Vec::new(),
        };
        persist_benchmark_result("all", &output);

        let written = std::fs::read_dir(&logs)
            .unwrap()
            .find_map(|entry| {
                let path = entry.ok()?.path();
                (path
                    .file_name()?
                    .to_string_lossy()
                    .starts_with("all_benchmarks_"))
                .then_some(path)
            })
            .expect("all benchmark log should be written");
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(written).unwrap()).unwrap();

        if let Some(home) = old_home {
            std::env::set_var("HOME", home);
        } else {
            std::env::remove_var("HOME");
        }
        if let Some(tmpdir) = old_tmpdir {
            std::env::set_var("TMPDIR", tmpdir);
        } else {
            std::env::remove_var("TMPDIR");
        }
        if let Some(log_dir) = old_log_dir {
            std::env::set_var("MLSTACK_LOG_DIR", log_dir);
        } else {
            std::env::remove_var("MLSTACK_LOG_DIR");
        }
        let _ = std::fs::remove_dir_all(&root);

        assert_eq!(
            json["results"]["memory_bandwidth"]["metrics"]["hbm_peak_gb_s"],
            123.0
        );
    }

    #[test]
    fn test_format_user_friendly_error_not_found() {
        let msg = format_user_friendly_error("pytorch", "No such file or directory: python3");
        assert!(msg.contains("not found"), "Should mention file not found");
        assert!(
            msg.contains("ROCm") || msg.contains("Python"),
            "Should mention ROCm or Python dependency, got: {}",
            msg
        );
    }

    #[test]
    fn test_format_user_friendly_error_network() {
        // Use a generic component to test network error detection
        let msg = format_user_friendly_error(
            "onnxruntime",
            "network error: Could not resolve host: github.com",
        );
        assert!(
            msg.contains("Network error"),
            "Should mention network issue, got: {}",
            msg
        );
        assert!(
            msg.contains("internet connection"),
            "Should suggest checking internet, got: {}",
            msg
        );
    }

    #[test]
    fn test_format_user_friendly_error_out_of_memory() {
        // Use a generic component to test OOM error detection
        let msg = format_user_friendly_error("onnxruntime", "out of memory during build");
        assert!(
            msg.contains("Out of memory"),
            "Should mention memory issue, got: {}",
            msg
        );
        assert!(
            msg.contains("swap space"),
            "Should suggest increasing swap, got: {}",
            msg
        );
    }

    #[test]
    fn test_format_user_friendly_error_permanent_env_rocminfo() {
        let msg = format_user_friendly_error("permanent-env", "rocminfo command not found");
        assert!(
            msg.contains("rocminfo"),
            "Should mention rocminfo specifically"
        );
        assert!(
            msg.contains("ROCm is properly installed"),
            "Should suggest ROCm installation"
        );
    }

    #[test]
    fn test_format_user_friendly_error_pytorch_specific() {
        // Use a generic error (not "not found") to hit the general pytorch handler
        let msg = format_user_friendly_error("pytorch", "pip install failed: build error");
        assert!(msg.contains("PyTorch"), "Should mention PyTorch by name");
        assert!(
            msg.contains("ROCm is installed first"),
            "Should mention ROCm dependency"
        );
        assert!(
            msg.contains("Python 3.10-3.13"),
            "Should mention Python version, got: {}",
            msg
        );
    }

    #[test]
    fn test_format_user_friendly_error_triton_dependency() {
        let msg = format_user_friendly_error("triton", "git clone failed");
        assert!(
            msg.contains("PyTorch and ROCm"),
            "Should mention required dependencies"
        );
    }

    #[test]
    fn test_format_user_friendly_error_megatron_dependency() {
        let msg = format_user_friendly_error("megatron", "pip install failed");
        assert!(
            msg.contains("PyTorch and MPI4Py"),
            "Should mention Megatron's specific dependencies"
        );
    }

    #[test]
    fn test_format_user_friendly_error_deepspeed_dependency() {
        let msg = format_user_friendly_error("deepspeed", "build failed");
        assert!(
            msg.contains("PyTorch"),
            "Should mention DeepSpeed's dependency on PyTorch"
        );
    }

    #[test]
    fn test_format_user_friendly_error_exit_code_passthrough() {
        let msg = format_user_friendly_error("rocm", "ROCm failed: General error (exit code 1)");
        // Exit code errors should be passed through as-is
        assert!(
            msg.contains("exit code 1"),
            "Should preserve exit code context"
        );
    }

    #[test]
    fn test_format_user_friendly_error_unknown_component() {
        let msg = format_user_friendly_error("some-unknown-component", "something went wrong");
        assert!(
            msg.contains("Installation failed"),
            "Should have generic failure message"
        );
        assert!(
            msg.contains("something went wrong"),
            "Should include original error"
        );
    }

    #[test]
    fn test_format_user_friendly_error_rocm_not_found() {
        let msg = format_user_friendly_error("rocm", "package not found: amdgpu-dkms");
        assert!(msg.contains("ROCm"), "Should mention ROCm specifically");
        assert!(msg.contains("repositories"), "Should mention repositories");
    }

    #[test]
    fn already_sudo_password_is_configured_for_stdin() {
        let args = vec!["apt-get".to_string(), "install".to_string(), "-y".to_string(), "rocm".to_string()];
        assert_eq!(already_sudo_password_args(&args), vec![
            "-S", "-p", "", "apt-get", "install", "-y", "rocm"
        ]);
        let sudo_flags = vec!["-E".to_string(), "-u".to_string(), "builder".to_string(), "apt-get".to_string()];
        assert_eq!(already_sudo_password_args(&sudo_flags), vec!["-S", "-p", "", "-E", "-u", "builder", "apt-get"]);
    }

    #[test]
    fn native_therock_preflight_requires_detected_gpu_arch() {
        use crate::installers::components::rocm::RocmChannel;
        assert!(requires_native_therock_gpu_arch(RocmChannel::Latest, false));
        assert!(requires_native_therock_gpu_arch(RocmChannel::Stable, false));
        assert!(!requires_native_therock_gpu_arch(RocmChannel::Latest, true));
        assert!(!requires_native_therock_gpu_arch(RocmChannel::Preview, false));
        assert!(!requires_native_therock_gpu_arch(RocmChannel::Legacy, false));
    }

    #[test]
    fn test_execute_native_command_nonexistent_program() {
        // Verify that executing a non-existent command returns a proper error
        // (not a panic) and includes context about the failure
        let (tx, rx) = std::sync::mpsc::channel();
        let cmd = NativeCommand::Shell {
            program: "/nonexistent/program/that/does/not/exist".to_string(),
            args: vec![],
            env: vec![],
            working_dir: None,
        };
        let result = execute_native_command(&cmd, None, &tx, "test-component");
        assert!(result.is_err(), "Should fail for non-existent program");
        let err_msg = result.unwrap_err().to_string();
        assert!(!err_msg.is_empty(), "Error message should not be empty");

        // Verify events were sent (no silent failure)
        drop(tx);
        let events: Vec<_> = rx.try_iter().collect();
        assert!(
            !events.is_empty(),
            "Should have sent at least one event before failing"
        );
    }

    #[test]
    fn test_execute_native_command_captures_exit_code() {
        // Verify that a failing command sends error events with context
        let (tx, rx) = std::sync::mpsc::channel();
        let cmd = NativeCommand::Shell {
            program: "bash".to_string(),
            args: vec!["-c".to_string(), "echo test_output; exit 42".to_string()],
            env: vec![],
            working_dir: None,
        };
        let result = execute_native_command(&cmd, None, &tx, "test-component");
        assert!(
            result.is_err(),
            "Should fail for non-zero exit code, got: {:?}",
            result
        );

        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("42"),
            "Error should include exit code 42, got: {}",
            err_msg
        );

        // Collect events to verify output was captured
        drop(tx);
        let events: Vec<_> = rx.try_iter().collect();
        let log_messages: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                InstallerEvent::Log(msg, _) => Some(msg.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            log_messages.iter().any(|m| m.contains("test_output")),
            "Should have captured stdout output before failure"
        );
        assert!(
            log_messages
                .iter()
                .any(|m| m.contains("[ERROR]") || m.contains("exit code")),
            "Should have logged error with exit code"
        );
    }

    #[test]
    fn test_execute_native_command_success_sends_events() {
        // Verify that a successful command sends log events
        let (tx, rx) = std::sync::mpsc::channel();
        let cmd = NativeCommand::Shell {
            program: "bash".to_string(),
            args: vec![
                "-c".to_string(),
                "echo 'hello world'; echo 'second line'".to_string(),
            ],
            env: vec![],
            working_dir: None,
        };
        let result = execute_native_command(&cmd, None, &tx, "test-component");
        assert!(result.is_ok(), "Should succeed for zero exit code");

        drop(tx);
        let events: Vec<_> = rx.try_iter().collect();
        let log_messages: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                InstallerEvent::Log(msg, _) => Some(msg.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            log_messages.iter().any(|m| m.contains("hello world")),
            "Should have captured first line of output"
        );
        assert!(
            log_messages.iter().any(|m| m.contains("second line")),
            "Should have captured second line of output"
        );
    }

    // -----------------------------------------------------------------------
    // fix-textgen-git-clone-args: sudo wrapping only when sudo_pw is Some
    // -----------------------------------------------------------------------

    #[test]
    fn test_no_sudo_wrap_when_password_is_none() {
        // Verify that when sudo_pw is None, the command is NOT wrapped with sudo.
        // This is the core fix for the textgen git clone failure where git received
        // empty arguments due to the sudo wrapper inserting "--" separator.
        let (tx, rx) = std::sync::mpsc::channel();
        let cmd = NativeCommand::Shell {
            program: "echo".to_string(),
            args: vec!["hello".to_string()],
            env: vec![],
            working_dir: None,
        };
        let result = execute_native_command(&cmd, None, &tx, "test-component");
        assert!(result.is_ok(), "Should succeed without sudo: {:?}", result);

        drop(tx);
        let events: Vec<_> = rx.try_iter().collect();
        let log_messages: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                InstallerEvent::Log(msg, _) => Some(msg.clone()),
                _ => None,
            })
            .collect();

        // The logged command should NOT contain "sudo" since we passed None
        let cmd_log = log_messages.iter().find(|m| m.contains("[native] $"));
        assert!(cmd_log.is_some(), "Should have logged the command");
        let cmd_log = cmd_log.unwrap();
        assert!(
            !cmd_log.contains("sudo"),
            "Command should NOT be wrapped with sudo when sudo_pw is None, got: {}",
            cmd_log
        );
        assert!(
            cmd_log.contains("echo hello"),
            "Command should be 'echo hello', got: {}",
            cmd_log
        );
    }

    #[test]
    fn test_sudo_wrap_when_password_is_some() {
        // Verify that when sudo_pw is Some, the command IS wrapped with sudo.
        // We use a password value but run a command that doesn't actually need sudo
        // (echo) to avoid actual privilege escalation in tests.
        let (tx, rx) = std::sync::mpsc::channel();
        let cmd = NativeCommand::Shell {
            program: "echo".to_string(),
            args: vec!["hello".to_string()],
            env: vec![],
            working_dir: None,
        };
        // Pass a dummy password — echo doesn't need sudo but we test the wrapping
        let _result = execute_native_command(&cmd, Some("dummy_pw"), &tx, "test-component");
        // This may fail since sudo -S with a dummy password won't work, but we
        // just want to verify the command was constructed with sudo
        drop(tx);
        let events: Vec<_> = rx.try_iter().collect();
        let log_messages: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                InstallerEvent::Log(msg, _) => Some(msg.clone()),
                _ => None,
            })
            .collect();

        // The logged command SHOULD contain "sudo" since we passed Some
        let has_sudo_log = log_messages.iter().any(|m| m.contains("Running with sudo"));
        assert!(
            has_sudo_log,
            "Should have logged 'Running with sudo' when sudo_pw is Some"
        );
    }

    #[test]
    fn test_git_clone_without_sudo_works() {
        // Simulate the exact textgen git clone scenario:
        // git clone <URL> <dir> with sudo_pw = None
        // This should execute "git --version" successfully (we use --version
        // instead of clone to avoid actually cloning)
        let (tx, rx) = std::sync::mpsc::channel();
        let cmd = NativeCommand::Shell {
            program: "git".to_string(),
            args: vec!["--version".to_string()],
            env: vec![],
            working_dir: None,
        };
        let result = execute_native_command(&cmd, None, &tx, "textgen");
        assert!(
            result.is_ok(),
            "git --version should succeed without sudo wrapping: {:?}",
            result
        );

        drop(tx);
        let events: Vec<_> = rx.try_iter().collect();
        let log_messages: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                InstallerEvent::Log(msg, _) => Some(msg.clone()),
                _ => None,
            })
            .collect();

        // Verify git version output was captured
        assert!(
            log_messages.iter().any(|m| m.contains("git version")),
            "Should have captured 'git version' output, got: {:?}",
            log_messages
        );

        // Verify no sudo wrapping in the command log
        let cmd_log = log_messages.iter().find(|m| m.contains("[native] $"));
        assert!(cmd_log.is_some(), "Should have logged the command");
        assert!(
            !cmd_log.unwrap().contains("sudo"),
            "git command should NOT be wrapped with sudo"
        );
    }

    #[test]
    fn test_textgen_git_clone_args_not_empty() {
        // Verify that the textgen git clone command has proper args
        // (not empty strings that would cause git to print usage)
        use crate::installers::components::textgen::{TextgenConfig, TextgenInstaller};
        let inst = TextgenInstaller::new(TextgenConfig {
            install_dir: "/tmp/test-textgen".to_string(),
            python_bin: "python3".to_string(),
            use_uv: false,
            break_system_packages: true,
            dry_run: false,
        });
        let cmd = inst.build_git_clone_command();

        // Verify no empty arguments
        for (i, arg) in cmd.args.iter().enumerate() {
            assert!(
                !arg.is_empty(),
                "Argument {} should not be empty in git clone command",
                i
            );
        }

        // Verify the command structure
        assert_eq!(cmd.program, "git");
        assert_eq!(
            cmd.args.len(),
            3,
            "git clone should have 3 args: clone, URL, dir"
        );
        assert_eq!(cmd.args[0], "clone");
        assert_eq!(
            cmd.args[1],
            "https://github.com/oobabooga/text-generation-webui.git"
        );
        assert_eq!(cmd.args[2], "/tmp/test-textgen");

        // Verify no "--" separator in args (which would be from sudo wrapping)
        assert!(
            !cmd.args.contains(&"--".to_string()),
            "git clone args should not contain '--' separator (from sudo wrapping)"
        );
    }

    // -------------------------------------------------------------------
    // fix-pytorch-strict-validation: verification result tests
    // -------------------------------------------------------------------

    #[test]
    fn test_verification_result_labels() {
        assert_eq!(VerificationResult::Verified.label(), "Verified");
        assert_eq!(VerificationResult::Failed.label(), "Failed");
        assert_eq!(VerificationResult::Missing.label(), "Missing");
    }

    /// LIVE-BOX ONLY (`#[ignore]`): regenerate `~/.mlstack_env` (+ fish mirror)
    /// from real system state via the canonical `ensure_mlstack_env` path, then
    /// assert the emitted device mask is enumeration-robust (UUID tokens when
    /// the stack exposes `unique_id`). Run explicitly on the target machine:
    ///
    /// ```text
    /// cargo test --lib live_refresh_mlstack_env -- --ignored --nocapture
    /// ```
    ///
    /// This is the operator "refresh env after topology change" entry point —
    /// run it after enabling an iGPU or vfio-pinning a dGPU; the mask re-derives
    /// from live detection instead of drifting stale.
    #[test]
    #[ignore = "writes the real ~/.mlstack_env; run explicitly on the live box"]
    fn live_refresh_mlstack_env() {
        let home = resolve_mlstack_user_home();
        // Preserve the PERSISTED install method: a hardcoded "auto" would flip
        // MLSTACK_INSTALL_METHOD/INSTALL_METHOD in the real file on venv/global
        // installs (the merge path normalizes both keys to this argument).
        let env_path = std::path::Path::new(&home).join(".mlstack_env");
        let persisted = fs::read_to_string(&env_path).unwrap_or_default();
        let method = persisted
            .lines()
            .find_map(|l| l.strip_prefix("export MLSTACK_INSTALL_METHOD="))
            .map(|v| v.trim().trim_matches('"').to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "auto".to_string());
        let update = ensure_mlstack_env(&home, &method, false).expect("ensure_mlstack_env");
        println!("ensure_mlstack_env -> {update:?}");

        let dgpus = crate::gpu::detect_discrete_amd_gpus();
        assert!(
            !dgpus.is_empty(),
            "no discrete AMD GPUs detected — cannot validate a mask"
        );
        let expected = crate::gpu::runtime_device_mask(&dgpus).expect("runtime_device_mask");
        println!("expected mask: {expected}");
        assert!(!expected.is_empty());

        let env_path = std::path::Path::new(&home).join(".mlstack_env");
        let env = std::fs::read_to_string(&env_path).expect("read ~/.mlstack_env");
        let mask_line = env
            .lines()
            .find(|l| l.starts_with("export ROCR_VISIBLE_DEVICES="))
            .expect("ROCR_VISIBLE_DEVICES export in ~/.mlstack_env");
        assert_eq!(
            mask_line
                .trim_start_matches("export ROCR_VISIBLE_DEVICES=")
                .trim(),
            expected,
            "~/.mlstack_env mask must equal the runtime-derived mask"
        );

        let fish_path = std::path::Path::new(&home).join(".config/fish/conf.d/mlstack_env.fish");
        let fish = std::fs::read_to_string(&fish_path).expect("read fish mirror");
        // R45: compare the mask LINE EXACTLY (see `fish_mask_line_matches`) — a
        // substring check with expected = "0" also matched a stale
        // `ROCR_VISIBLE_DEVICES 0,1`, approving the divergence it guards against.
        assert!(
            fish_mask_line_matches(&fish, &expected),
            "fish mirror must carry the same mask as bash (divergence = the bug this guards); \
             expected the line \"set -gx ROCR_VISIBLE_DEVICES {expected}\""
        );
    }

    // ── R45: the fish mask comparison is EXACT, not a substring ──────────

    #[test]
    fn test_fish_mask_line_comparison_is_exact_not_substring() {
        // A stale multi-device mask must NOT satisfy a single-device expectation:
        // `contains("set -gx ROCR_VISIBLE_DEVICES 0")` matched this line, which is
        // precisely the bash/fish divergence the live test exists to catch.
        let stale = "# header\nset -gx ROCR_VISIBLE_DEVICES 0,1\nset -gx HIP_VISIBLE_DEVICES 0,1\n";
        assert!(
            !fish_mask_line_matches(stale, "0"),
            "a stale `0,1` mask must not satisfy an expected `0`"
        );
        assert!(fish_mask_line_matches(stale, "0,1"));

        // Formatting tolerance is line-relative only: leading whitespace and a
        // trailing comment-free line still compares by the trimmed value, but a
        // suffix glued onto the mask does not.
        let indented = "  set -gx ROCR_VISIBLE_DEVICES 1  \n";
        assert!(fish_mask_line_matches(indented, "1"));
        assert!(!fish_mask_line_matches(
            "set -gx ROCR_VISIBLE_DEVICES 1,2\n",
            "1"
        ));
        // The HIP/CUDA lines never stand in for the ROCR line.
        assert!(!fish_mask_line_matches(
            "set -gx HIP_VISIBLE_DEVICES 0\n",
            "0"
        ));
    }

    // ── R44: `Updated` when EITHER env file changed ─────────────────────

    #[test]
    fn test_env_update_reports_either_file_changing() {
        assert_eq!(env_update_for(false, false), EnvUpdate::Unchanged);
        // The bug: a fish-only write reported `Unchanged`, hiding the refresh.
        assert_eq!(env_update_for(false, true), EnvUpdate::Updated);
        assert_eq!(env_update_for(true, false), EnvUpdate::Updated);
        assert_eq!(env_update_for(true, true), EnvUpdate::Updated);
    }

    // ── R41: reconciliation gate ────────────────────────────────────────

    #[test]
    fn test_reconciliation_gate_excludes_own_interpreter_components() {
        let component = |id: &str, category: Category| Component {
            id: id.into(),
            name: id.into(),
            description: String::new(),
            script: String::new(),
            category,
            required: false,
            selected: true,
            installed: false,
            progress: 0.0,
            estimate: String::new(),
            needs_sudo: false,
            experimental: false,
            note: None,
        };

        // Excluded: rccl-repair (maintenance, owns no env) and freetoken (its own
        // venv). Probing the shared interpreter for either reads a healthy env as
        // drifted and re-runs pip with --break-system-packages.
        assert!(!reconciles_managed_python_packages(&component(
            "rccl-repair",
            Category::Maintenance
        )));
        assert!(!reconciles_managed_python_packages(&component(
            "freetoken",
            Category::Extension
        )));
        // pytorch provisions the managed registry rather than drifting it.
        assert!(!reconciles_managed_python_packages(&component(
            "pytorch",
            Category::Core
        )));
        // Performance arms are benchmarks — read-only.
        assert!(!reconciles_managed_python_packages(&component(
            "vllm-performance",
            Category::Performance
        )));

        // A managed-env package arm still reconciles.
        for id in ["vllm", "triton", "deepspeed", "aiter", "flash-attn"] {
            assert!(
                reconciles_managed_python_packages(&component(id, Category::Extension)),
                "{id} installs into the managed env and must still reconcile"
            );
        }
    }

    // ── R36: UUID-aware arch prioritisation (delegation to rccl) ────────

    #[test]
    fn test_prioritize_gpu_list_for_arch_handles_uuid_tokens() {
        use crate::gpu::AmdGpu;
        use std::collections::HashMap;

        // The helper is what `prioritize_gpu_list_for_arch` delegates to; the
        // wrapper's only added behaviour is split/join plus the fast paths, so
        // exercising both keeps the wrapper honest without rocminfo on the host.
        let gpu = |uuid: &str, arch: &str| AmdGpu {
            pci_slot: "03:00.0".into(),
            pci_device_id: "0x744c".into(),
            marketing_name: None,
            gfx_arch: Some(arch.to_string()),
            vram_bytes: None,
            is_integrated: false,
            uuid: Some(uuid.to_string()),
            runtime_gpu_ordinal: None,
        };
        let gpus = vec![gpu("GPU-aaaa", "gfx1100"), gpu("GPU-bbbb", "gfx1201")];

        // UUID mask: the target-arch device moves to the front, tokens verbatim.
        let tokens = vec!["GPU-aaaa".to_string(), "GPU-bbbb".to_string()];
        let ordered = crate::installers::components::rccl::prioritize_visibility_for_arch(
            &tokens,
            "gfx1201",
            &HashMap::new(),
            &gpus,
        );
        assert_eq!(
            ordered,
            vec!["GPU-bbbb".to_string(), "GPU-aaaa".to_string()]
        );
        assert!(
            ordered.iter().all(|t| tokens.contains(t)),
            "tokens must be returned verbatim, only reordered"
        );

        // Ordinal mask still resolves through the rocminfo GPU-ID map.
        let mut arch_by_id = HashMap::new();
        arch_by_id.insert("0".to_string(), "gfx1100".to_string());
        arch_by_id.insert("1".to_string(), "gfx1201".to_string());
        let ordinals = vec!["0".to_string(), "1".to_string()];
        assert_eq!(
            crate::installers::components::rccl::prioritize_visibility_for_arch(
                &ordinals,
                "gfx1201",
                &arch_by_id,
                &[],
            ),
            vec!["1".to_string(), "0".to_string()]
        );

        // No match leaves the order untouched; so does a single token — and the
        // wrapper's fast paths reproduce that without touching the map at all.
        assert_eq!(
            crate::installers::components::rccl::prioritize_visibility_for_arch(
                &ordinals,
                "gfx1030",
                &arch_by_id,
                &[],
            ),
            ordinals
        );
        assert_eq!(prioritize_gpu_list_for_arch("0", "gfx1201"), "0");
        assert_eq!(prioritize_gpu_list_for_arch("0,1", "  "), "0,1");
    }

    // ── R46: the MIGraphX patch is embedded, not read from the source tree ──

    fn visibility_fixture_gpu(slot: &str, uuid: &str, ordinal: u32, arch: &str) -> crate::gpu::AmdGpu {
        crate::gpu::AmdGpu {
            pci_slot: slot.to_string(),
            pci_device_id: "0x744c".to_string(),
            marketing_name: None,
            gfx_arch: Some(arch.to_string()),
            vram_bytes: None,
            is_integrated: false,
            uuid: Some(uuid.to_string()),
            runtime_gpu_ordinal: Some(ordinal),
        }
    }

    #[test]
    fn native_llama_apu_install_pins_the_uuid_discrete_selection_with_generated_aliases() {
        let mut igpu = visibility_fixture_gpu("00:02.0", "GPU-igpu", 0, "gfx1030");
        igpu.is_integrated = true;
        let dgpu = visibility_fixture_gpu("16:00.0", "GPU-dgpu", 1, "gfx1100");
        let exports = HashMap::from([
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-dgpu".into()),
            ("HIP_VISIBLE_DEVICES".into(), "GPU-dgpu".into()),
            ("CUDA_VISIBLE_DEVICES".into(), "GPU-dgpu".into()),
        ]);
        let (arch, selected, pinned) =
            super::resolve_native_llama_selection_from_inventory(&exports, &[igpu, dgpu])
                .unwrap();
        assert_eq!(arch, "gfx1100");
        assert_eq!(selected, vec![Some("gfx1100".into())]);
        assert_eq!(pinned.as_deref(), Some("GPU-dgpu"));
    }

    #[test]
    fn native_llama_arch_uses_masked_selection_not_unselected_primary() {
        let gpus = vec![
            visibility_fixture_gpu("03:00.0", "GPU-aaaa", 0, "gfx1101"),
            visibility_fixture_gpu("16:00.0", "GPU-bbbb", 1, "gfx1100"),
        ];
        let exports = HashMap::from([
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-bbbb".into()),
            ("GPU_ARCH".into(), "gfx1101".into()),
        ]);
        let (arch, selected, pinned) = super::resolve_native_llama_selection_from_inventory(&exports, &gpus).unwrap();
        assert_eq!(arch, "gfx1100");
        assert_eq!(selected, vec![Some("gfx1100".into())]);
        assert_eq!(pinned, None); // fully covered host does not need restricted-host pinning
    }

    #[test]
    fn native_llama_arch_rejects_unknown_or_unrelated_explicit_target() {
        let gpus = vec![
            visibility_fixture_gpu("03:00.0", "GPU-aaaa", 0, "gfx1201"),
            visibility_fixture_gpu("16:00.0", "GPU-bbbb", 1, "gfx1100"),
        ];
        for target in ["not-an-arch", "gfx942"] {
            let exports = HashMap::from([
                ("ROCR_VISIBLE_DEVICES".into(), "GPU-bbbb".into()),
                ("GPU_ARCH".into(), target.into()),
            ]);
            assert!(super::resolve_native_llama_selection_from_inventory(&exports, &gpus).is_err(), "accepted {target}");
        }
    }

    #[test]
    fn native_llama_apu_rejects_a_conflicting_inherited_losing_alias() {
        let mut igpu = visibility_fixture_gpu("00:02.0", "GPU-aaaa", 0, "gfx1030");
        igpu.is_integrated = true;
        let dgpu = visibility_fixture_gpu("16:00.0", "GPU-bbbb", 1, "gfx1100");
        let process = HashMap::from([
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-bbbb".into()),
            ("HIP_VISIBLE_DEVICES".into(), "GPU-bbbb".into()),
            ("CUDA_VISIBLE_DEVICES".into(), "0".into()),
        ]);
        let error = super::resolve_native_llama_selection_from_inventory_with_process_environment(
            &HashMap::new(),
            &[igpu, dgpu],
            &process,
        )
        .unwrap_err();
        assert!(error.to_string().contains("CUDA_VISIBLE_DEVICES"));
    }

    #[test]
    fn native_llama_relative_subset_can_use_a_full_coverage_source_route() {
        let gpus = vec![
            visibility_fixture_gpu("03:00.0", "GPU-aaaa", 0, "gfx1030"),
            visibility_fixture_gpu("16:00.0", "GPU-bbbb", 1, "gfx1100"),
        ];
        let exports = HashMap::from([
            ("ROCM_CHANNEL".into(), "stable".into()),
            ("HIP_VISIBLE_DEVICES".into(), "1".into()),
        ]);
        let (arch, coverage, pinned) =
            super::resolve_native_llama_selection_from_inventory(&exports, &gpus).unwrap();
        assert_eq!(arch, "gfx1100");
        assert_eq!(coverage, vec![Some("gfx1030".into()), Some("gfx1100".into())]);
        assert_eq!(pinned, None);
    }

    #[test]
    fn native_llama_source_fallback_pins_subset_when_channel_does_not_cover_hidden_gpu() {
        let gpus = vec![
            visibility_fixture_gpu("03:00.0", "GPU-aaaa", 0, "gfx1030"),
            visibility_fixture_gpu("16:00.0", "GPU-bbbb", 1, "gfx1100"),
        ];
        // gfx1030 is not in the anonymous public archive. Its source target
        // union is only gfx1030, so a later widened launcher would be unsafe
        // unless the selected UUID scope persists with the generation.
        let exports = HashMap::from([
            ("ROCM_CHANNEL".into(), "latest".into()),
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-aaaa".into()),
        ]);
        let (arch, selected, pinned) =
            super::resolve_native_llama_selection_from_inventory(&exports, &gpus).unwrap();
        assert_eq!(arch, "gfx1030");
        assert_eq!(selected, vec![Some("gfx1030".into())]);
        assert_eq!(pinned.as_deref(), Some("GPU-aaaa"));

        let relative = HashMap::from([
            ("ROCM_CHANNEL".into(), "latest".into()),
            ("HIP_VISIBLE_DEVICES".into(), "0".into()),
        ]);
        let error =
            super::resolve_native_llama_selection_from_inventory(&relative, &gpus).unwrap_err();
        assert!(error.to_string().contains("explicit ROCR_VISIBLE_DEVICES UUID selection"));

        // By contrast, a latest-channel source build for gfx1200 includes
        // gfx1100/1101 too, so widening this later remains code-object safe.
        let source_covers_all = vec![
            visibility_fixture_gpu("03:00.0", "GPU-aaaa", 0, "gfx1200"),
            visibility_fixture_gpu("16:00.0", "GPU-bbbb", 1, "gfx1100"),
        ];
        let supported_source = HashMap::from([
            ("ROCM_CHANNEL".into(), "latest".into()),
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-aaaa".into()),
        ]);
        let (arch, selected, pinned) =
            super::resolve_native_llama_selection_from_inventory(&supported_source, &source_covers_all).unwrap();
        assert_eq!(arch, "gfx1200");
        assert_eq!(selected, vec![Some("gfx1200".into())]);
        assert_eq!(pinned, None);

        // A homogeneous RDNA2 source subset remains usable without a UUID
        // contract because every physical card has the same source target.
        let homogeneous = vec![
            visibility_fixture_gpu("03:00.0", "GPU-cccc", 0, "gfx1030"),
            visibility_fixture_gpu("16:00.0", "GPU-dddd", 1, "gfx1030"),
        ];
        let rdna2_subset = HashMap::from([
            ("ROCM_CHANNEL".into(), "latest".into()),
            ("HIP_VISIBLE_DEVICES".into(), "0".into()),
        ]);
        let (arch, selected, pinned) =
            super::resolve_native_llama_selection_from_inventory(&rdna2_subset, &homogeneous).unwrap();
        assert_eq!(arch, "gfx1030");
        assert_eq!(selected, vec![Some("gfx1030".into())]);
        assert_eq!(pinned, None);

        // Legacy cannot source-build RDNA3 at all, so only the compatible
        // public prebuilt route matters; gfx1101 is in its code-object set.
        let rdna3_pair = vec![
            visibility_fixture_gpu("03:00.0", "GPU-eeee", 0, "gfx1100"),
            visibility_fixture_gpu("16:00.0", "GPU-ffff", 1, "gfx1101"),
        ];
        let legacy_subset = HashMap::from([
            ("ROCM_CHANNEL".into(), "legacy".into()),
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-eeee".into()),
        ]);
        let (arch, selected, pinned) =
            super::resolve_native_llama_selection_from_inventory(&legacy_subset, &rdna3_pair).unwrap();
        assert_eq!(arch, "gfx1100");
        assert_eq!(selected, vec![Some("gfx1100".into())]);
        assert_eq!(pinned, None);
    }

    #[test]
    fn native_llama_mixed_host_requires_exact_uuid_selection_and_refuses_relative_subset() {
        let gpus = vec![
            visibility_fixture_gpu("03:00.0", "GPU-aaaa", 0, "gfx1100"),
            visibility_fixture_gpu("16:00.0", "GPU-bbbb", 1, "gfx1201"),
        ];
        let exports = HashMap::from([
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-aaaa".into()),
        ]);
        let (arch, selected, pinned) = super::resolve_native_llama_selection_from_inventory(&exports, &gpus).unwrap();
        assert_eq!(arch, "gfx1100");
        assert_eq!(selected, vec![Some("gfx1100".into())]);
        assert_eq!(pinned.as_deref(), Some("GPU-aaaa"));

        let relative = HashMap::from([("HIP_VISIBLE_DEVICES".into(), "0".into())]);
        assert!(super::resolve_native_llama_selection_from_inventory(&relative, &gpus).is_err());
    }

    #[test]
    fn native_llama_absent_masks_with_an_igpu_do_not_assume_runtime_hides_it() {
        let mut igpu = visibility_fixture_gpu("00:02.0", "GPU-aaaa", 0, "gfx1030");
        igpu.is_integrated = true;
        let dgpu = visibility_fixture_gpu("16:00.0", "GPU-bbbb", 1, "gfx1100");
        let error = super::resolve_native_llama_selection_from_inventory(
            &HashMap::new(),
            &[igpu, dgpu],
        )
        .unwrap_err();
        assert!(error.to_string().contains("no effective GPU visibility mask"));
    }

    #[test]
    fn native_llama_process_hip_only_does_not_retain_persisted_rocr_mask() {
        let mut igpu = visibility_fixture_gpu("00:02.0", "GPU-igpu", 0, "gfx1030");
        igpu.is_integrated = true;
        let dgpu = visibility_fixture_gpu("16:00.0", "GPU-dgpu", 1, "gfx1100");
        let gpus = vec![igpu, dgpu];
        let exports = HashMap::from([
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-dgpu".into()),
            ("GPU_ARCH".into(), "gfx1100".into()),
        ]);
        let process = HashMap::from([("HIP_VISIBLE_DEVICES".into(), "0".into())]);

        // The launcher's inherited HIP-only override discards the persisted
        // ROCr mask. HIP ordinal zero therefore selects the iGPU and must be
        // refused; merging the persisted ROCr mask would incorrectly select
        // the dGPU instead.
        let error = super::resolve_native_llama_selection_from_inventory_with_process_environment(
            &exports,
            &gpus,
            &process,
        )
        .unwrap_err();
        assert!(error.to_string().contains("integrated AMD GPU"), "{error}");
    }

    #[test]
    fn native_llama_explicit_rocr_ignores_stale_persisted_hip_mask() {
        let gpus = vec![
            visibility_fixture_gpu("03:00.0", "GPU-aaaa", 0, "gfx1100"),
            visibility_fixture_gpu("16:00.0", "GPU-bbbb", 1, "gfx1101"),
            visibility_fixture_gpu("17:00.0", "GPU-cccc", 2, "gfx1201"),
        ];
        let exports = HashMap::from([
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-aaaa,GPU-bbbb".into()),
            // A stale managed relative mask must be discarded when an
            // explicit process ROCr mask is present.
            ("HIP_VISIBLE_DEVICES".into(), "0".into()),
            ("GPU_ARCH".into(), "gfx1100".into()),
        ]);
        let process = HashMap::from([(
            "ROCR_VISIBLE_DEVICES".into(),
            "GPU-aaaa,GPU-bbbb".into(),
        )]);

        let (arch, selected, pinned) =
            super::resolve_native_llama_selection_from_inventory_with_process_environment(
                &exports,
                &gpus,
                &process,
            )
            .unwrap();
        assert_eq!(arch, "gfx1100");
        assert_eq!(selected, vec![Some("gfx1100".into()), Some("gfx1101".into())]);
        assert_eq!(pinned.as_deref(), Some("GPU-aaaa,GPU-bbbb"));
    }

    #[test]
    fn native_llama_explicit_empty_process_mask_discards_persisted_devices() {
        let gpus = vec![visibility_fixture_gpu("03:00.0", "GPU-aaaa", 0, "gfx1100")];
        let exports = HashMap::from([
            ("ROCR_VISIBLE_DEVICES".into(), "GPU-aaaa".into()),
            ("GPU_ARCH".into(), "gfx1100".into()),
        ]);
        let process = HashMap::from([("HIP_VISIBLE_DEVICES".into(), String::new())]);

        assert!(super::resolve_native_llama_selection_from_inventory_with_process_environment(
            &exports,
            &gpus,
            &process,
        )
        .is_err());
    }

    #[test]
    fn rejects_invalid_arch_override_and_preserves_exact_gfx_targets() {
        let mut exports = HashMap::from([("GPU_ARCH".to_string(), " GFX90A ".to_string())]);
        assert_eq!(require_install_gpu_arch(&exports, "fixture").unwrap(), "gfx90a");
        exports.insert("GPU_ARCH".into(), "gfx1201".into());
        assert_eq!(require_install_gpu_arch(&exports, "fixture").unwrap(), "gfx1201");
        exports.insert("GPU_ARCH".into(), "unknown".into());
        assert!(require_install_gpu_arch(&exports, "fixture").is_err());
    }

    #[test]
    fn test_embedded_migraphx_patch_is_a_real_diff() {
        assert!(
            !MIGRAPHX_CORE_PATCH.is_empty(),
            "the vendored patch must be compiled in — a release bundle has no patches/ dir"
        );
        assert!(
            MIGRAPHX_CORE_PATCH.starts_with("diff --git "),
            "embedded bytes must be a unified git diff, got: {:?}",
            &MIGRAPHX_CORE_PATCH[..MIGRAPHX_CORE_PATCH.len().min(40)]
        );
        assert!(
            MIGRAPHX_CORE_PATCH.contains("--- a/"),
            "must carry a diff header"
        );
        assert!(MIGRAPHX_CORE_PATCH.contains("+++ b/"));
        assert!(
            MIGRAPHX_CORE_PATCH.contains("@@ "),
            "must carry at least one hunk"
        );

        // Materializing writes the exact embedded bytes and is re-runnable, so a
        // resumed build after a partial `git apply` sees the same patch.
        let dir = tempfile::tempdir().expect("tempdir");
        let workdir = dir.path().join("work").to_string_lossy().to_string();
        let first = materialize_migraphx_core_patch(&workdir).expect("materialize");
        let bytes = std::fs::read_to_string(&first).expect("read back");
        assert_eq!(bytes, MIGRAPHX_CORE_PATCH);
        let second = materialize_migraphx_core_patch(&workdir).expect("re-materialize");
        assert_eq!(first, second);
        assert_eq!(
            std::fs::read_to_string(&second).unwrap(),
            MIGRAPHX_CORE_PATCH
        );
    }

    // ── R49/R48: purge + permission failures are not swallowed ──────────

    #[test]
    fn test_remove_managed_dir_absent_is_ok_and_failure_is_an_error() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let dir = tempfile::tempdir().expect("tempdir");

        // Absent is the desired state, not a failure.
        let missing = dir.path().join("nope");
        assert!(remove_managed_dir(&missing, None, &tx, "freetoken").is_ok());

        // A real directory is removed.
        let real = dir.path().join("venv");
        std::fs::create_dir_all(real.join("bin")).unwrap();
        assert!(remove_managed_dir(&real, None, &tx, "freetoken").is_ok());
        assert!(!real.exists());

        // A path that cannot be removed propagates instead of being ignored. A
        // non-empty HOME-shaped path with an immutable/root-owned parent is not
        // constructible in a unit test without sudo, so drive the error branch
        // through a plain FILE standing where a directory must be: `dir.exists()`
        // is true, `remove_dir_all` fails (ENOTDIR), and `rm -rf` is not run for
        // sudo_pw=None on a file it cannot treat as a dir — the error surfaces.
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, b"x").unwrap();
        // A file IS removable via remove_dir_all? No — but `rm -rf` handles it, so
        // the net result is "gone", which is the contract. Assert the contract:
        // either it is gone, or the call errored loudly. Never a silent skip.
        match remove_managed_dir(&blocker, None, &tx, "freetoken") {
            Ok(()) => assert!(!blocker.exists(), "Ok means the path is gone"),
            Err(e) => assert!(
                e.to_string().contains("could not remove")
                    || e.to_string().contains("still exists"),
                "an error must say why the purge failed: {e}"
            ),
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_make_launcher_executable_sets_the_bit_and_fails_on_a_missing_file() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let launcher = dir.path().join("ft");
        std::fs::write(&launcher, b"#!/bin/sh\nexec python \"$@\"\n").unwrap();
        std::fs::set_permissions(&launcher, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(
            std::fs::metadata(&launcher).unwrap().permissions().mode() & 0o111,
            0,
            "fixture must start non-executable"
        );

        make_launcher_executable(&launcher, "freetoken").expect("chmod path");
        let mode = std::fs::metadata(&launcher).unwrap().permissions().mode();
        assert_ne!(mode & 0o111, 0, "launcher must be executable");
        // Only the execute bits are added — the writer's umask-chosen read/write
        // bits survive (no blanket 0o755).
        assert_eq!(mode & 0o777, 0o755);

        // A missing launcher is an error, not a silent pass.
        let err = make_launcher_executable(&dir.path().join("absent"), "freetoken")
            .expect_err("a missing launcher must fail the install");
        assert!(
            err.to_string().contains("cannot stat launcher"),
            "error must name the failure: {err}"
        );
    }

    // ── R43: fish conf.d creation failure propagates ────────────────────

    #[test]
    fn test_ensure_fish_conf_dir_creates_and_reports_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fish_dir = dir.path().join(".config/fish/conf.d");
        ensure_fish_conf_dir(&fish_dir).expect("create nested conf.d");
        assert!(fish_dir.is_dir());

        // A FILE standing where the directory must go makes create_dir_all fail;
        // the old `if fs::create_dir_all(..).is_ok()` skipped the mirror silently.
        let blocked_home = dir.path().join("blocked");
        std::fs::create_dir_all(&blocked_home).unwrap();
        std::fs::write(blocked_home.join(".config"), b"not a dir").unwrap();
        let err = ensure_fish_conf_dir(&blocked_home.join(".config/fish/conf.d"))
            .expect_err("a blocked conf.d must surface");
        assert!(
            err.to_string()
                .contains("Failed to create fish conf.d directory"),
            "error must be actionable: {err}"
        );
    }

    // ── R47: the bridge probes the persisted interpreter, not just the env ──

    #[test]
    fn test_node_pack_candidates_prefer_install_then_persisted_then_default() {
        // The split-interpreter case: the process default LACKS the pack while
        // the FastVideo install interpreter has it. The candidate list must try
        // the install interpreter first.
        let candidates = node_pack_interpreter_candidates(
            Some("/fastvideo/venv/bin/python"),
            Some("/managed/bin/python"),
            "/usr/bin/python3",
        );
        assert_eq!(
            candidates,
            vec![
                "/fastvideo/venv/bin/python".to_string(),
                "/managed/bin/python".to_string(),
                "/usr/bin/python3".to_string(),
            ]
        );

        // Duplicates collapse (the common case where all three agree).
        assert_eq!(
            node_pack_interpreter_candidates(Some("/p"), Some("/p"), "/p"),
            vec!["/p".to_string()]
        );
        // Blank entries are skipped rather than probed as an empty program name.
        assert_eq!(
            node_pack_interpreter_candidates(None, Some("  "), "/usr/bin/python3"),
            vec!["/usr/bin/python3".to_string()]
        );

        // The probe walks the list in order: only the persisted interpreter has
        // the pack, so the bridge links THAT one instead of giving up.
        let only_persisted_has_it = |python: &str| -> Option<String> {
            (python == "/managed/bin/python").then(|| "/managed/lib/python3/comfyui".to_string())
        };
        let found = locate_node_pack_with(&candidates, only_persisted_has_it)
            .expect("the persisted interpreter must satisfy the probe");
        assert_eq!(
            found,
            (
                "/managed/bin/python".to_string(),
                "/managed/lib/python3/comfyui".to_string()
            )
        );

        // Genuinely absent everywhere still resolves to None — and the bridge
        // LOGS that rather than returning silently (see the `else` arm).
        assert!(locate_node_pack_with(&candidates, |_| None).is_none());
    }

    // ── R24: FreeToken records its own venv, shared packages the env ────

    #[test]
    fn test_registry_location_records_freetoken_dedicated_venv() {
        let _env = crate::test_support::lock_env();
        let home = tempfile::tempdir().expect("tempdir");
        let home_str = home.path().to_string_lossy().to_string();

        // No receipt means no verified install location. Once activated, the
        // exact path from the receipt is authoritative (not a reconstructed
        // default or a per-process candidate guess).
        assert_eq!(registry_location_for("freetoken", &home_str, None, None), None);
        let active_venv = home.path().join(".mlstack/generations/ft-v2/venv");
        let active_clone = home.path().join(".mlstack/generations/ft-v2/clone");
        crate::installers::components::freetoken::publish_freetoken_generation(
            home.path(), &active_venv, &active_clone, "registry-location",
        )
        .unwrap();
        let ft = registry_location_for("freetoken", &home_str, None, None).expect("active receipt");
        assert_eq!(
            ft,
            crate::installers::components::freetoken::freetoken_install_location(home.path()),
            "must go through the FreeToken module's single-source helper"
        );
        assert_eq!(ft, active_venv.to_string_lossy());

        // Every other component keeps the shared answer (named/global env, or the
        // pinned interpreter) — the gate is `id == "freetoken"` and nothing else.
        assert_eq!(
            registry_location_for("vllm", &home_str, None, None),
            install_target_location(),
            "shared packages must keep install_target_location()"
        );
        assert_eq!(
            registry_location_for("pytorch", &home_str, None, None),
            install_target_location()
        );
    }

    #[cfg(unix)]
    #[test]
    fn receipt_location_tracks_explicit_managed_venv_not_existing_global() {
        let _env = crate::test_support::lock_env();
        let previous = ["MLSTACK_USER_HOME", "MLSTACK_PYTHON_BIN", "MLSTACK_ENV_NAME"]
            .map(|key| (key, std::env::var(key).ok()));
        let home = tempfile::tempdir().unwrap();
        let global = home.path().join(".mlstack/global");
        let explicit = home.path().join(".mlstack/envs/explicit");
        std::fs::create_dir_all(global.parent().unwrap()).unwrap();
        std::fs::create_dir_all(explicit.parent().unwrap()).unwrap();
        for directory in [&global, &explicit] {
            let status = std::process::Command::new("python3")
                .args(["-m", "venv"])
                .arg(directory)
                .status();
            if !matches!(status, Ok(status) if status.success()) {
                for (key, value) in previous {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
                return;
            }
        }
        std::env::set_var("MLSTACK_USER_HOME", home.path());
        std::env::set_var("MLSTACK_PYTHON_BIN", explicit.join("bin/python"));
        std::env::remove_var("MLSTACK_ENV_NAME");
        assert_eq!(
            super::install_target_location().as_deref(),
            Some(explicit.to_string_lossy().as_ref()),
            "an existing default global venv must not capture seals for an explicit target"
        );
        for (key, value) in previous {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    // ── R09 wiring: the merge must not strip ~/.mlstack/bin from PATH ────

    #[test]
    fn test_sanitize_preserves_the_launcher_bin_dir_on_path() {
        // The merge path normalizes `export PATH=` to a fixed value. The old
        // value had no `$HOME/.mlstack/bin`, so every refresh of an existing env
        // removed the launchers dir (`ft`, `vllm-serve`, `llama-serve`) and every
        // managed command became "command not found" — while the GENERATOR
        // emitted it. The merge and the generator must agree.
        let (sanitized, changed) = sanitize_mlstack_env(
            "export PATH=\"/usr/bin:$PATH\"\n",
            &[],
            "0",
            "0",
            "/opt/rocm",
            "/usr/bin/python3",
            "global",
            "11.0.0",
        );
        assert!(changed, "the PATH line must be normalized");
        assert!(
            sanitized.contains("$HOME/.mlstack/bin"),
            "the merge must not strip the managed launchers dir: {sanitized}"
        );
        assert!(
            sanitized.contains("/opt/rocm/bin") && sanitized.contains("/opt/rocm/hip/bin"),
            "the ROCm dirs must still be present: {sanitized}"
        );

        // The generated body carries the same dir behind its own dedup guard, so
        // a merged file and a freshly generated one agree on the launcher path.
        let generated = crate::bootstrap::env_setup::generate_env_file_content(
            "0",
            "/opt/rocm",
            "7.2.0",
            "latest",
            "gfx1100",
            "11.0.0",
            "/usr/bin/python3",
        );
        assert!(
            generated.contains("$HOME/.mlstack/bin"),
            "the generator must emit the launchers dir too"
        );
    }

    // ── R50/R09: merge defaults carry visible positions, ROCr the mask ──

    #[test]
    fn test_merge_defaults_mirror_the_r09_hip_layer_rule() {
        // `ensure_mlstack_env`'s merge defaults take HIP/CUDA from
        // `hip_visible_devices_for` (the single DeviceMask rule) while ROCR keeps
        // the physical mask. Ordinal mask "1" (APU at 0, one dGPU at 1) must reach
        // HIP as position "0"; a UUID mask must pass through verbatim.
        assert_eq!(
            hip_visible_devices_for("1"),
            "0",
            "a physical ordinal at the HIP layer filters out the only visible GPU"
        );
        assert_eq!(hip_visible_devices_for("1,3"), "0,1");
        // Mixed masks are treated as ordinal: only ROCR may carry them.
        assert_eq!(hip_visible_devices_for("GPU-aaaa,1"), "0,1");
        let uuid_mask = "GPU-aaaa,GPU-bbbb";
        assert_eq!(
            hip_visible_devices_for(uuid_mask),
            uuid_mask,
            "UUID tokens are valid at every layer — byte-identical passthrough"
        );

        // And a merge refresh must not write the physical ordinal back into HIP:
        // this is the shape the merge path feeds `sanitize_mlstack_env`.
        let (sanitized, _) = sanitize_mlstack_env(
            "export ROCR_VISIBLE_DEVICES=0\nexport HIP_VISIBLE_DEVICES=0\n\
             export CUDA_VISIBLE_DEVICES=0\n",
            &[],
            "1",
            "0",
            "/opt/rocm",
            "/usr/bin/python3",
            "global",
            "11.0.0",
        );
        assert!(
            sanitized.contains("export ROCR_VISIBLE_DEVICES=1"),
            "{sanitized}"
        );
        assert!(
            sanitized.contains("export HIP_VISIBLE_DEVICES=0"),
            "{sanitized}"
        );
        assert!(
            sanitized.contains("export CUDA_VISIBLE_DEVICES=0"),
            "{sanitized}"
        );
        assert!(
            !sanitized.contains("export HIP_VISIBLE_DEVICES=1"),
            "the refresh must not re-apply the physical ordinal at the HIP layer: {sanitized}"
        );
    }

    // ── R40: the merge path keeps the managed MIGraphX overlay ───────────

    /// A HOME with the patched MIGraphX core installed (the R40 precondition).
    fn migraphx_core_home() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        let lib = dir.path().join(".mlstack/migraphx/lib/migraphx/lib");
        std::fs::create_dir_all(&lib).unwrap();
        std::fs::write(lib.join("libmigraphx.so.2015000"), b"").unwrap();
        std::fs::create_dir_all(dir.path().join(".mlstack/migraphx/lib")).unwrap();
        dir
    }

    #[test]
    fn test_merge_path_keeps_the_managed_migraphx_overlay_and_is_idempotent() {
        // Mirrors the merge branch of `ensure_mlstack_env`: sanitize (which
        // rewrites LD_LIBRARY_PATH and cannot preserve the overlay), then the
        // managed merge, then the write-if-changed decision.
        let home_dir = migraphx_core_home();
        let home = home_dir.path().to_string_lossy().to_string();

        // The body a previous run wrote WITHOUT the overlay.
        let existing = "export ROCR_VISIBLE_DEVICES=0\nexport HIP_VISIBLE_DEVICES=0\n";
        let (sanitized, _) = sanitize_mlstack_env(
            existing,
            &[],
            "0",
            "0",
            "/opt/rocm",
            "/usr/bin/python3",
            "global",
            "11.0.0",
        );
        let merged = crate::bootstrap::env_setup::merge_managed_migraphx_overlay(&sanitized, &home);
        assert!(
            merged.starts_with(&sanitized),
            "the existing body must be preserved, not replaced"
        );
        assert!(
            merged.contains("libmigraphx.so.2015000"),
            "the patched-core overlay must be present after a merge-only refresh: {merged}"
        );
        assert!(merged.contains("$HOME/.mlstack/migraphx/lib/migraphx/lib"));

        // A second refresh is byte-identical: the block is not duplicated.
        let (sanitized_again, _) = sanitize_mlstack_env(
            &merged,
            &[],
            "0",
            "0",
            "/opt/rocm",
            "/usr/bin/python3",
            "global",
            "11.0.0",
        );
        let merged_again =
            crate::bootstrap::env_setup::merge_managed_migraphx_overlay(&sanitized_again, &home);
        assert_eq!(
            merged_again, merged,
            "a second merge must be a byte-for-byte no-op"
        );
        assert_eq!(
            merged_again.matches("libmigraphx.so.2015000").count(),
            merged.matches("libmigraphx.so.2015000").count(),
            "the overlay block must not accumulate"
        );
    }

    #[test]
    fn test_merge_path_without_a_patched_core_is_unchanged() {
        // R40's no-regression half: with no patched core the merge is a no-op, so
        // the merge path's output is exactly what sanitize produced before.
        let home_dir = tempfile::tempdir().expect("tempdir");
        let home = home_dir.path().to_string_lossy().to_string();
        let existing = "export ROCR_VISIBLE_DEVICES=0\n";

        let (sanitized, _) = sanitize_mlstack_env(
            existing,
            &[],
            "0",
            "0",
            "/opt/rocm",
            "/usr/bin/python3",
            "global",
            "11.0.0",
        );
        let merged = crate::bootstrap::env_setup::merge_managed_migraphx_overlay(&sanitized, &home);
        assert_eq!(
            merged, sanitized,
            "no patched core ⇒ the overlay merge must not grow or alter the body"
        );
        assert!(!merged.contains("libmigraphx.so"), "{merged}");
    }

    /// The bash/fish divergence the RCCL overlay merge exists to close.
    ///
    /// Fish is REGENERATED on every refresh, so it always picks up a
    /// newly-installed overlay. Bash is only MERGED, and the sanitize pass
    /// preserves an existing overlay block but never emits one — so before this
    /// fix an overlay installed after `~/.mlstack_env` already existed reached
    /// fish and never reached bash, silently downgrading multi-GPU collectives
    /// to the stock librccl on bash while fish worked.
    #[cfg(unix)]
    #[test]
    fn test_merge_path_keeps_the_managed_rccl_overlay_and_is_idempotent() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_string_lossy().to_string();
        // A layout where the overlay EXISTS: only `lib/librccl.so.1.0` is
        // probed, so the manifest is optional (the sha line degrades to a
        // comment). Create the shared lib to arm the emitted guard.
        let lib = dir
            .path()
            .join(".mlstack/components/rccl/active/lib/librccl.so.1.0");
        fs::create_dir_all(lib.parent().unwrap()).expect("rccl lib dir");
        fs::write(&lib, b"\x7fELF").expect("touch librccl");
        fs::set_permissions(&lib, fs::Permissions::from_mode(0o644)).expect("chmod");

        // An existing env body with no overlay block — the exact state a box is
        // in when the overlay is installed after the env file was first written.
        let existing = "# ML Stack Environment File\nexport ROCR_VISIBLE_DEVICES=0\n";
        // Drive the SAME composition the merge path applies. Calling the RCCL
        // merge helper directly would make this test pass even with the wiring
        // removed — it must exercise `reassert_managed_env_overlays` or it
        // proves nothing about the bug.
        let merged = reassert_managed_env_overlays(existing, &home);

        for anchor in [
            "MLSTACK_RCCL_OVERLAY_LIB=",
            "components/rccl/active/lib/librccl.so.1.0",
            "NCCL_P2P_DISABLE=1",
            "RCCL_P2P_DISABLE=1",
            "components/rccl/active/python",
        ] {
            assert!(
                merged.contains(anchor),
                "overlay merge dropped {anchor}: {merged}"
            );
        }
        // The original body must survive intact.
        assert!(merged.contains("export ROCR_VISIBLE_DEVICES=0"));
        // Idempotent: a second refresh must be byte-identical, not accumulate.
        assert_eq!(
            crate::bootstrap::env_setup::merge_managed_rccl_overlay(&merged, &home),
            merged,
            "second overlay merge must not grow the body"
        );
    }

    /// With no overlay installed the merge must not grow or alter the body.
    #[test]
    fn test_merge_path_without_an_rccl_overlay_is_unchanged() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_string_lossy().to_string();
        let existing = "# ML Stack Environment File\nexport ROCR_VISIBLE_DEVICES=0\n";
        assert_eq!(
            crate::bootstrap::env_setup::merge_managed_rccl_overlay(existing, &home),
            existing,
            "no overlay ⇒ the merge must be a no-op"
        );
    }

    /// The pre-existing block must survive a sanitize pass, which is what makes
    /// "preserve" true and "emit" the only missing half.
    #[test]
    fn test_sanitize_preserves_an_existing_rccl_overlay_block() {
        let body = concat!(
            "export ROCR_VISIBLE_DEVICES=0\n",
            "if [ -r \"$HOME/.mlstack/components/rccl/active/lib/librccl.so.1.0\" ]; then\n",
            "  export MLSTACK_RCCL_OVERLAY_LIB=\"$HOME/.mlstack/components/rccl/active/lib/librccl.so.1.0\"\n",
            "  export NCCL_P2P_DISABLE=1\n",
            "  export RCCL_P2P_DISABLE=1\n",
            "  if ! echo \"${PYTHONPATH:-}\" | grep -qF \"$HOME/.mlstack/components/rccl/active/python\"; then\n",
            "    export PYTHONPATH=\"$HOME/.mlstack/components/rccl/active/python:${PYTHONPATH:-}\"\n",
            "  fi\n",
            "fi\n",
        );
        let (sanitized, _) = sanitize_mlstack_env(
            body,
            &[],
            "0",
            "0",
            "/opt/rocm",
            "/usr/bin/python3",
            "global",
            "11.0.0",
        );
        for anchor in [
            "MLSTACK_RCCL_OVERLAY_LIB=",
            "librccl.so.1.0",
            "NCCL_P2P_DISABLE",
            "RCCL_P2P_DISABLE",
            "components/rccl/active/python",
        ] {
            assert!(
                sanitized.contains(anchor),
                "sanitize dropped {anchor}: {sanitized}"
            );
        }
        // The indented PYTHONPATH prepend is NOT the managed top-level export,
        // so it must not be rewritten into a bare `export PYTHONPATH=/opt/rocm/lib`.
        assert!(
            !sanitized.contains("export PYTHONPATH=/opt/rocm/lib"),
            "the overlay's guarded prepend must not be flattened: {sanitized}"
        );
    }
}
