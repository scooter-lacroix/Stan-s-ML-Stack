use super::{
    checked_selection,
    process::{self, Report},
};
use serde::{Deserialize, Serialize};
use std::{path::Path, process::Stdio, time::Duration};
use tokio::{process::Command, sync::watch};
const HOST: &str = include_str!("host.sh");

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
    async fn command(self, visible: bool) -> Result<Command, String> {
        let mut cmd = match self {
            Self::Linux => {
                let mut c = Command::new("/bin/sh");
                c.current_dir("/");
                #[cfg(unix)]
                super::host_env::clean_appimage_environment(&mut c);
                c
            }
            Self::Flatpak => {
                let mut c = Command::new("/usr/bin/flatpak-spawn");
                c.args(["--host", "--directory=/"]);
                if !visible {
                    c.arg("--watch-bus");
                }
                c.arg("/bin/sh");
                c
            }
            Self::Windows => {
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    let wsl = wsl_executable()?;
                    let distro = super::wsl::default_distribution(&wsl).await?;
                    let mut c = std::process::Command::new(wsl);
                    // NEW_CONSOLE is for explicitly confirmed terminal handoffs only.
                    c.creation_flags(if visible { 0x10 } else { 0x08000000 });
                    let mut c = Command::from(c);
                    c.env("WSL_UTF8", "1");
                    c.args(["--distribution", &distro, "--cd", "/", "--exec", "/bin/sh"]);
                    c
                }
                #[cfg(not(windows))]
                return Err("Windows host requested on a non-Windows machine.".into());
            }
        };
        cmd.args(["-c", HOST, "rusty-stack-desktop"]);
        Ok(cmd)
    }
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
    pub runtime: Runtime,
    pub capabilities: Capabilities,
}
impl Probe {
    fn missing(reason: String) -> Self {
        Self {
            runtime: Runtime {
                available: Some(false),
                detail: reason,
            },
            capabilities: Capabilities::default(),
        }
    }
}
pub async fn probe(host: Host) -> Probe {
    let mut cmd = match host.command(false).await {
        Ok(c) => c,
        Err(e) => return Probe::missing(e),
    };
    cmd.args(["probe", host.platform()]);
    let (_tx, rx) = watch::channel(false);
    let result = match process::run(cmd, Duration::from_secs(8), rx).await {
        Ok(r) if r.ok => r.output,
        Ok(r) => return Probe::missing(format!("{} {}", probe_hint(host), r.diagnostics.trim())),
        Err(e) => return Probe::missing(format!("{} {e}", probe_hint(host))),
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
        return Probe::missing(format!(
            "The runtime probe returned an unexpected response. {}",
            probe_hint(host)
        ));
    };
    let available = cli == "yes";
    Probe {
        runtime: Runtime {
            available: Some(available),
            detail: match (available, host) {
                (true, Host::Windows) => {
                    "Rusty Stack is available in your default WSL 2 distribution."
                }
                (true, _) => "Rusty Stack is available on your Linux host.",
                (false, Host::Windows) => {
                    "No Rusty Stack CLI found in the default WSL 2 distribution. Open Guided setup."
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
pub async fn check(
    host: Host,
    kind: Check,
    mut cancel: watch::Receiver<bool>,
) -> Result<Report, process::RunError> {
    let mut c = tokio::select! {
        biased;
        Ok(_) = cancel.wait_for(|flag| *flag) => {
            return Err(process::RunError::Canceled("Check canceled before starting the host operation.".into()));
        }
        result = host.command(false) => result?,
    };
    c.arg(match kind {
        Check::Scan => "scan",
        Check::Verify => "verify",
        Check::Benchmarks => "benchmarks",
    });
    process::run(c, Duration::from_secs(180), cancel).await
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Setup,
    Install,
    Update,
}
pub async fn open_terminal(
    host: Host,
    action: Action,
    components: Vec<String>,
) -> Result<crate::terminal::Terminal, String> {
    let verb = match action {
        Action::Update => {
            checked_selection(&components)?;
            "update"
        }
        _ if !components.is_empty() => {
            return Err("This action does not take component IDs.".into())
        }
        Action::Setup => "setup",
        Action::Install => "install",
    };
    let mut command = host.command(true).await?;
    command
        .args(["launch", host.platform(), verb])
        .args(components);
    // Leave the new Windows console and all of its interactive streams intact.
    let capture_diagnostics = host != Host::Windows;
    if capture_diagnostics {
        command.stdin(Stdio::null()).stdout(Stdio::null());
    }
    crate::terminal::Terminal::start(command, capture_diagnostics)
}
