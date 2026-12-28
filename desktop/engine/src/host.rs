use super::{
    install_options::InstallSchema,
    process::{self, Report},
    workstation_plan::{
        describe_host_action, Disposition, HostActionPlan, HostActionRequest, HostActionTarget,
        HostCheckRequest,
    },
};
use serde::{Deserialize, Serialize};
use std::{future::Future, path::Path, process::Stdio, time::Duration};
use tokio::{process::Command, sync::watch};
const HOST: &str = include_str!("host.sh");
const PROBE_LIMIT: Duration = Duration::from_secs(8);
const CHECK_LIMIT: Duration = Duration::from_secs(180);

mod benchmark_receipt;
pub use benchmark_receipt::{
    BenchmarkNotebook, HostBenchmarkObservation, NotebookPage, NotebookRecord, NotebookRequest,
    NotebookStorage,
};
pub(crate) mod wsl_approval;
use wsl_approval::WslApproval;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Host {
    Linux,
    Flatpak,
    Windows,
}
impl Host {
    pub fn current() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else if Path::new("/.flatpak-info").is_file() {
            Self::Flatpak
        } else {
            Self::Linux
        }
    }
    pub fn platform(self) -> &'static str {
        if self == Self::Windows {
            "windows"
        } else {
            "linux"
        }
    }
    pub fn sandbox(self) -> &'static str {
        if self == Self::Flatpak {
            "flatpak"
        } else {
            "native"
        }
    }
    async fn action_target(
        self,
        reviewed_wsl: Option<&WslApproval>,
    ) -> Result<HostActionTarget, String> {
        match self {
            Self::Linux => Ok(HostActionTarget::Linux {}),
            Self::Flatpak => Ok(HostActionTarget::FlatpakHost {}),
            Self::Windows => {
                let approved = require_wsl_approval(reviewed_wsl)?;
                #[cfg(windows)]
                return match observed_wsl_target().await {
                    Ok(current) => approved.check_target(current),
                    Err(error) => {
                        approved.revoke();
                        Err(error)
                    }
                };
                #[cfg(not(windows))]
                {
                    let _ = approved;
                    Err("Windows host requested on a non-Windows machine.".into())
                }
            }
        }
    }
    fn bound_command(target: &HostActionTarget, visible: bool) -> Result<Command, String> {
        let mut cmd = match target {
            HostActionTarget::Linux {} => {
                let mut c = Command::new("/bin/sh");
                c.current_dir("/");
                #[cfg(unix)]
                super::host_env::clean_appimage_environment(&mut c);
                c
            }
            HostActionTarget::FlatpakHost {} => {
                let mut c = Command::new("/usr/bin/flatpak-spawn");
                c.args(["--host", "--directory=/"]);
                if !visible {
                    c.arg("--watch-bus");
                }
                c.arg("/bin/sh");
                c
            }
            HostActionTarget::Wsl2 { distribution } => {
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    let mut c = std::process::Command::new(wsl_executable()?);
                    // NEW_CONSOLE is for explicitly confirmed terminal handoffs only.
                    c.creation_flags(if visible { 0x10 } else { 0x08000000 });
                    let mut c = Command::from(c);
                    c.env("WSL_UTF8", "1");
                    c.args(wsl_guest_arguments(distribution));
                    c
                }
                #[cfg(not(windows))]
                {
                    let _ = distribution;
                    return Err("Windows host requested on a non-Windows machine.".into());
                }
            }
        };
        cmd.args(["-c", HOST, "rusty-stack-desktop"]);
        Ok(cmd)
    }
}

#[cfg(any(windows, all(test, target_os = "linux")))]
fn wsl_guest_arguments(distribution: &str) -> [&str; 6] {
    [
        "--distribution",
        distribution,
        "--cd",
        "/",
        "--exec",
        "/bin/sh",
    ]
}

const WSL_REVIEW_REQUIRED: &str =
    "Review the connection to the default WSL 2 distribution before starting a command.";

fn require_wsl_approval(approval: Option<&WslApproval>) -> Result<&WslApproval, String> {
    let approval = approval.ok_or(WSL_REVIEW_REQUIRED)?;
    approval.ensure_live()?;
    Ok(approval)
}

#[cfg(windows)]
async fn observed_wsl_target() -> Result<HostActionTarget, String> {
    Ok(HostActionTarget::Wsl2 {
        distribution: super::wsl::default_distribution(&wsl_executable()?).await?,
    })
}

/// Show an owned Windows consent prompt for the one Windows-observed default.
/// Listing does not request a guest process. Every later operation independently
/// compares that default and dispatches only the exact matching target.
#[cfg(windows)]
pub async fn review_windows_wsl(
    window_owner: usize,
    open_view: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<Option<WslApproval>, String> {
    let target = observed_wsl_target().await?;
    let HostActionTarget::Wsl2 { distribution } = target else {
        return Err(WSL_REVIEW_REQUIRED.into());
    };
    let name = distribution.clone();
    let accepted = tokio::task::spawn_blocking(move || {
        if !open_view.load(std::sync::atomic::Ordering::Acquire) {
            return Err(
                "The workbench changed before the WSL connection could be reviewed.".into(),
            );
        }
        super::wsl::confirm_connection(window_owner, &name)
    })
    .await
    .map_err(|_| "Windows could not finish the WSL connection review.")??;
    Ok(accepted.then(|| WslApproval::new(distribution)))
}

#[cfg(windows)]
fn wsl_executable() -> Result<std::path::PathBuf, String> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt, path::PathBuf};
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;
    let mut path = vec![0u16; 260];
    // Get the actual system directory rather than searching a GUI working directory or PATH.
    loop {
        let n = unsafe { GetSystemDirectoryW(path.as_mut_ptr(), path.len() as u32) } as usize;
        if n == 0 {
            return Err("Windows could not locate its system directory.".into());
        }
        if n < path.len() {
            path.truncate(n);
            return Ok(PathBuf::from(OsString::from_wide(&path)).join("wsl.exe"));
        }
        path.resize(n.saturating_add(1), 0);
    }
}

#[derive(Debug, Serialize)]
pub struct Runtime {
    pub available: Option<bool>,
    pub detail: String,
}
#[derive(Default, Debug, Serialize)]
pub struct Capabilities {
    pub terminal: bool,
    pub cargo: bool,
}
#[derive(Debug, Serialize)]
pub struct Probe {
    pub target: Option<HostActionTarget>,
    pub runtime: Runtime,
    pub capabilities: Capabilities,
}
impl Probe {
    fn missing(target: Option<HostActionTarget>, reason: String) -> Self {
        Self {
            target,
            runtime: Runtime {
                available: Some(false),
                detail: reason,
            },
            capabilities: Capabilities::default(),
        }
    }
}
pub async fn probe(host: Host, reviewed_wsl: Option<&WslApproval>) -> Probe {
    probe_using(
        host,
        host.action_target(reviewed_wsl),
        |target| Host::bound_command(target, false),
        PROBE_LIMIT,
        reviewed_wsl,
    )
    .await
}

async fn probe_using(
    host: Host,
    resolve: impl Future<Output = Result<HostActionTarget, String>>,
    bind: impl FnOnce(&HostActionTarget) -> Result<Command, String>,
    deadline: Duration,
    reviewed_wsl: Option<&WslApproval>,
) -> Probe {
    let target = match resolve.await {
        Ok(target) => target,
        Err(error) => return Probe::missing(None, error),
    };
    let mut cmd = match bind(&target) {
        Ok(command) => command,
        Err(error) => {
            return Probe::missing(Some(target), format!("{} {error}", probe_hint(host)));
        }
    };
    cmd.args(["probe", host.platform()]);
    let (_tx, rx) = watch::channel(false);
    let result = match process::run(cmd, deadline, rx, reviewed_wsl).await {
        Ok(r) if r.ok && !r.output_truncated => r.output,
        Ok(r) if !r.ok => {
            return Probe::missing(
                Some(target),
                format!("{} {}", probe_hint(host), r.diagnostics.trim()),
            );
        }
        Ok(_) => {
            return Probe::missing(
                Some(target),
                format!(
                    "The runtime probe output was too large. {}",
                    probe_hint(host)
                ),
            );
        }
        Err(e) => return Probe::missing(Some(target), format!("{} {e}", probe_hint(host))),
    };
    let mut words = result.split_whitespace();
    let (
        Some("RUSTY_DESKTOP/1"),
        Some(cli @ ("yes" | "no")),
        Some(cargo @ ("yes" | "no")),
        Some(term @ ("yes" | "no")),
        None,
    ) = (
        words.next(),
        words.next(),
        words.next(),
        words.next(),
        words.next(),
    )
    else {
        return Probe::missing(
            Some(target),
            format!(
                "The runtime probe returned an unexpected response. {}",
                probe_hint(host)
            ),
        );
    };
    let available = cli == "yes";
    Probe {
        target: Some(target),
        runtime: Runtime {
            available: Some(available),
            detail: match (available, host) {
                (true, Host::Windows) => {
                    "Rusty Stack is available in the checked WSL 2 distribution."
                }
                (true, _) => "Rusty Stack is available on your Linux host.",
                (false, Host::Windows) => {
                    "No Rusty Stack CLI found in the checked WSL 2 distribution. Open Guided setup."
                }
                (false, _) => "No Rusty Stack CLI found on the Linux host. Open Guided setup.",
            }
            .into(),
        },
        capabilities: Capabilities {
            terminal: term == "yes",
            cargo: cargo == "yes",
        },
    }
}
fn probe_hint(host: Host) -> &'static str {
    match host {
        Host::Windows => {
            "Open your default WSL Linux distribution and finish its first-time setup, then retry."
        }
        Host::Flatpak => {
            "Check that the Rusty Stack Flatpak has its host-service permission, then retry."
        }
        Host::Linux => "The Linux host could not be checked.",
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Check {
    Scan,
    Verify,
    Benchmarks,
}
/// The process output belongs to the dispatch target captured before launch,
/// not to the runtime probe or whatever happens to be the WSL default now.
#[derive(Debug, Serialize)]
pub struct HostCheckReport {
    pub target: HostActionTarget,
    #[serde(flatten)]
    pub report: Report,
    #[serde(
        rename = "benchmarkObservation",
        skip_serializing_if = "Option::is_none"
    )]
    pub benchmark_observation: Option<HostBenchmarkObservation>,
}

impl HostCheckReport {
    fn with_benchmark_observation(mut self, request: &HostCheckRequest) -> Self {
        if let HostCheckRequest::Benchmark { name } = request {
            self.benchmark_observation = Some(HostBenchmarkObservation::project(
                *name,
                &self.target,
                &self.report,
            ));
        }
        self
    }
}

#[derive(Debug, Serialize)]
pub struct HostCheckError {
    pub target: Option<HostActionTarget>,
    #[serde(flatten)]
    pub error: process::RunError,
}

impl std::fmt::Display for HostCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(f)
    }
}
impl std::error::Error for HostCheckError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

impl From<process::RunError> for HostCheckError {
    fn from(error: process::RunError) -> Self {
        Self {
            target: None,
            error,
        }
    }
}

pub async fn check(
    host: Host,
    reviewed_wsl: Option<&WslApproval>,
    kind: Check,
    cancel: watch::Receiver<bool>,
) -> Result<HostCheckReport, HostCheckError> {
    let verb = match kind {
        Check::Scan => "scan",
        Check::Verify => "verify",
        Check::Benchmarks => "benchmarks",
    };
    run_host_check(host, reviewed_wsl, &[verb], cancel).await
}

pub async fn check_host(
    host: Host,
    reviewed_wsl: Option<&WslApproval>,
    request: HostCheckRequest,
    cancel: watch::Receiver<bool>,
) -> Result<HostCheckReport, HostCheckError> {
    run_host_check(
        host,
        reviewed_wsl,
        &request.arguments().map_err(process::RunError::from)?,
        cancel,
    )
    .await
    .map(|report| report.with_benchmark_observation(&request))
}

async fn run_host_check(
    host: Host,
    reviewed_wsl: Option<&WslApproval>,
    arguments: &[&str],
    cancel: watch::Receiver<bool>,
) -> Result<HostCheckReport, HostCheckError> {
    check_using(
        host.action_target(reviewed_wsl),
        |target| Host::bound_command(target, false),
        arguments,
        cancel,
        CHECK_LIMIT,
        reviewed_wsl,
    )
    .await
}

async fn check_using(
    resolve: impl Future<Output = Result<HostActionTarget, String>>,
    bind: impl FnOnce(&HostActionTarget) -> Result<Command, String>,
    arguments: &[&str],
    mut cancel: watch::Receiver<bool>,
    deadline: Duration,
    reviewed_wsl: Option<&WslApproval>,
) -> Result<HostCheckReport, HostCheckError> {
    let target = tokio::select! {
        biased;
        Ok(_) = cancel.wait_for(|flag| *flag) => {
            return Err(process::RunError::Canceled("Check canceled before starting the host operation.".into()).into());
        }
        result = resolve => result.map_err(process::RunError::from)?,
    };
    let result = match bind(&target) {
        Ok(mut command) => {
            command.args(arguments);
            process::run(command, deadline, cancel, reviewed_wsl).await
        }
        Err(error) => Err(error.into()),
    };
    match result {
        Ok(report) => Ok(HostCheckReport {
            target,
            report,
            benchmark_observation: None,
        }),
        Err(error) => Err(HostCheckError {
            target: Some(target),
            error,
        }),
    }
}

enum ContractFailure {
    Missing(InstallSchema),
    Target(String),
}
async fn verify_install_contracts(
    host: Host,
    target: &HostActionTarget,
    request: &HostActionRequest,
    reviewed_wsl: Option<&WslApproval>,
) -> Result<(), ContractFailure> {
    for schema in request.install_contracts() {
        let mut command =
            Host::bound_command(target, false).map_err(|_| ContractFailure::Missing(schema))?;
        command.arg(schema.verb());
        let (_lease, cancel) = watch::channel(false);
        let supported = process::run(command, Duration::from_secs(8), cancel, reviewed_wsl)
            .await
            .is_ok_and(|report| {
                report.ok && !report.output_truncated && report.output == schema.marker()
            });
        // The first read of the default was before this await. Check again
        // before a second schema process or the interactive terminal. Always
        // use the exact approved name in argv; there is no OS atomic list+exec.
        if reviewed_wsl.is_some() {
            host.action_target(reviewed_wsl)
                .await
                .map_err(ContractFailure::Target)?;
        }
        if !supported {
            return Err(ContractFailure::Missing(schema));
        }
    }
    Ok(())
}

// The native GUI and the CLI intentionally share this prefix. The legacy bulk
// updater can select a different release/source build, so don't hand the exact
// Desktop owner runtime to it even if the earlier review was stale or bypassed.
fn preserve_owner_runtime(host: Host, request: &HostActionRequest) -> Result<(), String> {
    if cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && host == Host::Linux
        && matches!(request, HostActionRequest::Update{components} if components.iter().any(|id| id=="llama-cpp"))
    {
        return Err("Review Rusty Llama in its component inspector. Deselect it before reviewing other bulk updates; no selection was dropped or launched.".into());
    }
    Ok(())
}

pub async fn preview_host_action(
    host: Host,
    reviewed_wsl: Option<&WslApproval>,
    request: &HostActionRequest,
) -> Result<HostActionPlan, String> {
    preserve_owner_runtime(host, request)?;
    let mut plan = describe_host_action(request)?;
    if matches!(plan.disposition, Disposition::Terminal) {
        let target = host.action_target(reviewed_wsl).await?;
        match verify_install_contracts(host, &target, request, reviewed_wsl).await {
            Ok(()) => {}
            Err(ContractFailure::Missing(missing)) => {
                return request
                    .manual_install(missing, &target)
                    .ok_or_else(|| missing.explanation().into());
            }
            Err(ContractFailure::Target(error)) => return Err(error),
        }
        plan.target = Some(target);
    }
    Ok(plan)
}

pub async fn open_host_terminal(
    host: Host,
    reviewed_wsl: Option<&WslApproval>,
    request: HostActionRequest,
    confirmed: bool,
    reviewed: HostActionTarget,
) -> Result<crate::terminal::Terminal, String> {
    preserve_owner_runtime(host, &request)?;
    let arguments = request.terminal_arguments(confirmed)?;
    let current = host.action_target(reviewed_wsl).await?;
    current.confirm(Some(&reviewed))?;
    // The original preview is not authority after a CLI upgrade or target
    // change. Check the same concrete host without opening a terminal.
    verify_install_contracts(host, &current, &request, reviewed_wsl)
        .await
        .map_err(|error| match error {
            ContractFailure::Missing(schema) => schema.explanation().into(),
            ContractFailure::Target(error) => error,
        })?;
    let mut command = Host::bound_command(&current, true)?;
    command.args(["launch", host.platform()]).args(arguments);
    // Leave the new Windows console and all of its interactive streams intact.
    let capture_diagnostics = host != Host::Windows;
    if capture_diagnostics {
        command.stdin(Stdio::null()).stdout(Stdio::null());
    }
    wsl_approval::with_launch(reviewed_wsl, || {
        crate::terminal::Terminal::start(command, capture_diagnostics)
    })
    .map(|(terminal, _)| terminal)
}
