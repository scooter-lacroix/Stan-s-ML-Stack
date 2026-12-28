//! Consult the documented WSL listing, not the Windows default for NEW installs
//! or a kernel name that users can override in .wslconfig.
#[cfg(windows)]
use std::{path::Path, process::Stdio, time::Duration};
#[cfg(windows)]
use tokio::{io::AsyncReadExt, process::Command};

const MISSING: &str = "No default WSL Linux distribution is ready. Run wsl --list --verbose in PowerShell, then install or open a WSL 2 distribution and make it the default.";
const UNEXPECTED: &str = "Could not identify the default WSL distribution. Run wsl --list --verbose in PowerShell, then retry.";
const WSL_ONE: &str = "Your default Linux distribution uses WSL 1. Choose a WSL 2 distribution as the default, or convert the current one, then refresh.";

fn decode_listing(raw: &[u8]) -> Result<String, String> {
    // Current WSL honors WSL_UTF8=1; older inbox WSL can still emit UTF-16LE
    // when stdout is piped, with or without a BOM. Its table begins with spaces.
    if raw.starts_with(&[0xff, 0xfe]) || raw.get(1) == Some(&0) {
        let raw = raw.strip_prefix(&[0xff, 0xfe]).unwrap_or(raw);
        let (pairs, remainder) = raw.as_chunks::<2>();
        if !remainder.is_empty() {
            return Err(UNEXPECTED.into());
        }
        let code_units = pairs.iter().copied().map(u16::from_le_bytes);
        char::decode_utf16(code_units)
            .collect::<Result<String, _>>()
            .map_err(|_| UNEXPECTED.into())
    } else {
        std::str::from_utf8(raw)
            .map(|text| text.trim_start_matches('\u{feff}').to_owned())
            .map_err(|_| UNEXPECTED.into())
    }
}

pub(super) fn default_wsl2(raw: &[u8]) -> Result<String, String> {
    let text = decode_listing(raw)?;
    let mut marked = text
        .lines()
        .filter_map(|line| line.trim_start().strip_prefix("* "));
    let row = marked.next().ok_or(MISSING)?;
    if marked.next().is_some() {
        return Err(UNEXPECTED.into());
    }

    // WSL marks the current default with "*" and left-aligns STATE in at
    // least 16 columns. Read VERSION from the end rather than matching any
    // column headers or a "Running" message (they are presentation text).
    let malformed = || UNEXPECTED.to_owned();
    let (columns, version) = row
        .trim_end()
        .rsplit_once(char::is_whitespace)
        .ok_or_else(malformed)?;
    let (name, state) = columns.trim_end().rsplit_once("  ").ok_or_else(malformed)?;
    let name = name.trim();
    // The selected name becomes an IPC identity and a single argv element.
    // Refuse an unreasonable listing without truncating or changing its name.
    if name.is_empty()
        || name.len() > 1024
        || name.chars().any(char::is_control)
        || state.trim().is_empty()
    {
        return Err(malformed());
    }
    match version {
        "2" => Ok(name.to_owned()),
        "1" => Err(WSL_ONE.into()),
        _ => Err(malformed()),
    }
}

#[cfg(windows)]
pub(crate) async fn default_distribution(wsl: &Path) -> Result<String, String> {
    use std::os::windows::process::CommandExt;

    const LIST_LIMIT: u64 = 128 * 1024;
    let mut command = std::process::Command::new(wsl);
    command
        .args(["--list", "--verbose"])
        .env("WSL_UTF8", "1")
        .creation_flags(0x08000000); // CREATE_NO_WINDOW for status, not installs.
    let mut child = Command::from(command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|error| format!("Could not start Windows Subsystem for Linux: {error}. Open Guided setup and check that WSL is installed."))?;
    let stdout = child.stdout.take().ok_or(UNEXPECTED)?;
    let listing = async {
        let mut bytes = Vec::new();
        stdout
            .take(LIST_LIMIT + 1)
            .read_to_end(&mut bytes)
            .await
            .map_err(|_| UNEXPECTED)?;
        if bytes.len() as u64 > LIST_LIMIT {
            return Err(UNEXPECTED);
        }
        if !child.wait().await.map_err(|_| UNEXPECTED)?.success() {
            return Err(MISSING);
        }
        Ok(bytes)
    };
    let bytes = tokio::time::timeout(Duration::from_secs(6), listing)
        .await
        .map_err(|_| {
            "WSL did not respond in time. Open your Linux distribution in Windows, then retry."
        })??;
    default_wsl2(&bytes)
}

/// A renderer request can ask to show this fixed, owner-bound OS prompt; it
/// cannot claim that it was accepted, choose a distribution, or supply the text.
#[cfg(windows)]
pub(crate) fn confirm_connection(owner: usize, distribution: &str) -> Result<bool, String> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId, MessageBoxW, IDCANCEL, IDOK, MB_DEFBUTTON2,
        MB_ICONINFORMATION, MB_OKCANCEL,
    };
    if owner == 0 {
        return Err("The Windows workbench is not available for a connection review.".into());
    }
    let owner = owner as windows_sys::Win32::Foundation::HWND;
    let mut process = 0;
    // SAFETY: GetWindowThreadProcessId writes one initialized local u32. The
    // HWND comes from the native main window, not IPC arguments. Both queries
    // tolerate a window that has closed or lost foreground in the meantime.
    if unsafe { GetWindowThreadProcessId(owner, &mut process) } == 0
        || process != std::process::id()
        || unsafe { GetForegroundWindow() } != owner
    {
        return Err("Focus the Rusty Stack window to review the WSL connection.".into());
    }
    let body = format!(
        "Connect to the existing WSL 2 distribution {distribution:?}?\n\n         Rusty Stack may start this distribution to check its local CLI.          This does not enable WSL, install anything, or share a service or port.          A default change requires a new review."
    );
    let body: Vec<_> = body.encode_utf16().chain([0]).collect();
    let title: Vec<_> = "Rusty Stack: review WSL connection"
        .encode_utf16()
        .chain([0])
        .collect();
    // SAFETY: both UTF-16 buffers remain live and nul-terminated for the call.
    // The existing listing decoder refuses embedded control characters.
    match unsafe {
        MessageBoxW(
            owner,
            body.as_ptr(),
            title.as_ptr(),
            MB_OKCANCEL | MB_ICONINFORMATION | MB_DEFBUTTON2,
        )
    } {
        IDOK => Ok(true),
        IDCANCEL => Ok(false),
        _ => Err("Windows could not show the WSL connection review.".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_actual_default_from_another_wsl2_and_accepts_default_change() {
        let one = b"  DISTRIBUTION     STATE           VERSION\r\n* Work Ubuntu      Eteint         1\r\n  Fedora          En cours       2\r\n";
        let two = b"  NAME             STATE           VERSION\r\n  Work Ubuntu      Running        1\r\n* Fedora           Stopped        2\r\n";
        assert_eq!(default_wsl2(one), Err(WSL_ONE.into()));
        assert_eq!(default_wsl2(two).unwrap(), "Fedora");
    }

    #[test]
    fn accepts_native_utf8_and_older_utf16le_with_or_without_bom() {
        let row = "  NAME              STATE           VERSION\r\n* 日本語  Test #2    Running         2\r\n";
        let expected = "日本語  Test #2";
        assert_eq!(default_wsl2(row.as_bytes()).unwrap(), expected);
        let encoded: Vec<u8> = row.encode_utf16().flat_map(u16::to_le_bytes).collect();
        assert_eq!(default_wsl2(&encoded).unwrap(), expected);
        assert_eq!(
            default_wsl2(&[&[0xff, 0xfe][..], &encoded].concat()).unwrap(),
            expected
        );
    }

    #[test]
    fn rejects_oversize_and_non_displayable_distro_identity_without_truncation() {
        for name in ["🦀".repeat(257), "Ubuntu\u{7f}work".into()] {
            let listing = format!("* {name}    Running         2");
            assert_eq!(default_wsl2(listing.as_bytes()), Err(UNEXPECTED.into()));
        }
        let exact_limit = "🦀".repeat(256);
        let listing = format!("* {exact_limit}    Running         2");
        assert_eq!(default_wsl2(listing.as_bytes()).unwrap(), exact_limit);
    }

    #[test]
    fn refuses_missing_ambiguous_or_malformed_defaults() {
        for raw in [b"".as_slice(), b"  Fedora  Running  2"] {
            assert_eq!(default_wsl2(raw), Err(MISSING.into()));
        }
        for raw in [
            b"* Fedora  Running  2\n* Ubuntu  Running  2".as_slice(),
            b"* Fedora",
            b"* Fedora  Running  3",
        ] {
            assert_eq!(default_wsl2(raw), Err(UNEXPECTED.into()));
        }
    }
}
