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
    async fn action_target(self) -> Result<HostActionTarget, String> {
        match self {
            Self::Linux => Ok(HostActionTarget::Linux {}),
            Self::Flatpak => Ok(HostActionTarget::FlatpakHost {}),
            Self::Windows => {
                #[cfg(windows)]
                return Ok(HostActionTarget::Wsl2 {
                    distribution: super::wsl::default_distribution(&wsl_executable()?).await?,
                });
                #[cfg(not(windows))]
                Err("Windows host requested on a non-Windows machine.".into())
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
pub async fn probe(host: Host) -> Probe {
    probe_using(
        host,
        host.action_target(),
        |target| Host::bound_command(target, false),
        PROBE_LIMIT,
    )
    .await
}

async fn probe_using(
    host: Host,
    resolve: impl Future<Output = Result<HostActionTarget, String>>,
    bind: impl FnOnce(&HostActionTarget) -> Result<Command, String>,
    deadline: Duration,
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
    let result = match process::run(cmd, deadline, rx).await {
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
    kind: Check,
    cancel: watch::Receiver<bool>,
) -> Result<HostCheckReport, HostCheckError> {
    let verb = match kind {
        Check::Scan => "scan",
        Check::Verify => "verify",
        Check::Benchmarks => "benchmarks",
    };
    run_host_check(host, &[verb], cancel).await
}

pub async fn check_host(
    host: Host,
    request: HostCheckRequest,
    cancel: watch::Receiver<bool>,
) -> Result<HostCheckReport, HostCheckError> {
    run_host_check(
        host,
        &request.arguments().map_err(process::RunError::from)?,
        cancel,
    )
    .await
}

async fn run_host_check(
    host: Host,
    arguments: &[&str],
    cancel: watch::Receiver<bool>,
) -> Result<HostCheckReport, HostCheckError> {
    check_using(
        host.action_target(),
        |target| Host::bound_command(target, false),
        arguments,
        cancel,
        CHECK_LIMIT,
    )
    .await
}

async fn check_using(
    resolve: impl Future<Output = Result<HostActionTarget, String>>,
    bind: impl FnOnce(&HostActionTarget) -> Result<Command, String>,
    arguments: &[&str],
    mut cancel: watch::Receiver<bool>,
    deadline: Duration,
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
            process::run(command, deadline, cancel).await
        }
        Err(error) => Err(error.into()),
    };
    match result {
        Ok(report) => Ok(HostCheckReport { target, report }),
        Err(error) => Err(HostCheckError {
            target: Some(target),
            error,
        }),
    }
}

async fn verify_install_contracts(
    target: &HostActionTarget,
    request: &HostActionRequest,
) -> Result<(), InstallSchema> {
    for schema in request.install_contracts() {
        let mut command = Host::bound_command(target, false).map_err(|_| schema)?;
        command.arg(schema.verb());
        let (_lease, cancel) = watch::channel(false);
        let supported = process::run(command, Duration::from_secs(8), cancel)
            .await
            .is_ok_and(|report| {
                report.ok && !report.output_truncated && report.output == schema.marker()
            });
        if !supported {
            return Err(schema);
        }
    }
    Ok(())
}

pub async fn preview_host_action(
    host: Host,
    request: &HostActionRequest,
) -> Result<HostActionPlan, String> {
    let mut plan = describe_host_action(request)?;
    if matches!(plan.disposition, Disposition::Terminal) {
        let target = host.action_target().await?;
        if let Err(missing) = verify_install_contracts(&target, request).await {
            return request
                .manual_install(missing, &target)
                .ok_or_else(|| missing.explanation().into());
        }
        plan.target = Some(target);
    }
    Ok(plan)
}

pub async fn open_host_terminal(
    host: Host,
    request: HostActionRequest,
    confirmed: bool,
    reviewed: HostActionTarget,
) -> Result<crate::terminal::Terminal, String> {
    let arguments = request.terminal_arguments(confirmed)?;
    let current = host.action_target().await?;
    current.confirm(Some(&reviewed))?;
    // The original preview is not authority after a CLI upgrade or target
    // change. Check the same concrete host without opening a terminal.
    verify_install_contracts(&current, &request)
        .await
        .map_err(|schema| schema.explanation())?;
    let mut command = Host::bound_command(&current, true)?;
    command.args(["launch", host.platform()]).args(arguments);
    // Leave the new Windows console and all of its interactive streams intact.
    let capture_diagnostics = host != Host::Windows;
    if capture_diagnostics {
        command.stdin(Stdio::null()).stdout(Stdio::null());
    }
    crate::terminal::Terminal::start(command, capture_diagnostics)
}
