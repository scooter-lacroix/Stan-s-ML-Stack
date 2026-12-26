//! Reviewed acquisition of the fixed training cache. This prepares verified
//! wheel/model bodies only; interpreter and fresh offline venv are separate gates.
use super::{
    child_dir, create_child, digest, exact_roster, hex, new_file, open_dir, private_dir,
    read_bounded, regular, runtime_lock, stream, write_new, BASE, E, LOCK_BYTES, LOCK_SHA256,
    RECIPE,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    os::{
        fd::AsRawFd,
        unix::fs::{MetadataExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use ureq::{
    http::{Response, Uri},
    Agent, Body,
};

const CACHE: &str = "runtime-v1";
const MAX_REDIRECTS: usize = 4;
const DEADLINE: Duration = Duration::from_secs(3600);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SetupState {
    CanPrepare,
    VerifiedCache,
    ExistingInvalid,
}
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupReview {
    pub state: SetupState,
    pub recipe: &'static str,
    pub base: &'static str,
    pub runtime_lock_sha256: &'static str,
    pub transfer_bytes: u64,
    pub expanded_wheel_bytes: u64,
    pub file_count: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SetupPhase {
    Downloading,
    Verifying,
    Publishing,
}
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupProgress {
    pub phase: SetupPhase,
    pub transferred_bytes: u64,
    pub total_bytes: u64,
    pub completed_files: u32,
    pub total_files: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SetupOutcome {
    Prepared,
    Stopped,
    PublishedUnverified,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SetupError {
    Canceled,
    InvalidLock,
    UnsafePath,
    Unavailable,
    Changed,
    NotReviewable,
    Network,
    Integrity,
    DestinationExists,
    CleanupUncertain,
}
impl std::fmt::Display for SetupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Canceled => "Training cache preparation canceled.",
            Self::InvalidLock => "The pinned training recipe could not be read.",
            Self::UnsafePath => "The native training cache location is unsafe.",
            Self::Unavailable => "The private training cache could not be created or read.",
            Self::Changed => "The reviewed training location changed.",
            Self::NotReviewable => "This training cache cannot be prepared from this review.",
            Self::Network => "A pinned training asset could not be downloaded.",
            Self::Integrity => "A training asset failed its pinned length or digest check.",
            Self::DestinationExists => {
                "A training cache already occupies the reviewed destination."
            }
            Self::CleanupUncertain => "The private training stage could not be completely cleaned.",
        })
    }
}
impl std::error::Error for SetupError {}
impl From<E> for SetupError {
    fn from(e: E) -> Self {
        match e {
            E::Canceled => Self::Canceled,
            E::InvalidLock => Self::InvalidLock,
            E::UnsafePath => Self::UnsafePath,
            E::Changed => Self::Changed,
            _ => Self::Unavailable,
        }
    }
}
type Error = SetupError;
struct Asset<'a> {
    group: &'static str,
    name: &'a str,
    url: &'a str,
    size: u64,
    sha: &'a str,
}
fn roster(lock: &super::RuntimeLock) -> Vec<Asset<'_>> {
    lock.wheels
        .iter()
        .map(|w| Asset {
            group: "wheels",
            name: &w.name,
            url: &w.url,
            size: w.size,
            sha: &w.sha256,
        })
        .chain(lock.model_assets.iter().map(|m| Asset {
            group: "model",
            name: &m.name,
            url: &m.url,
            size: m.size,
            sha: &m.sha256,
        }))
        .collect()
}
fn verify_cache(
    cache: &File,
    lock: &super::RuntimeLock,
    canceled: &mut impl FnMut() -> bool,
) -> Result<(), Error> {
    private_dir(cache)?;
    exact_roster(cache, &["wheels", "model", "runtime-lock.json"])?;
    if digest(&read_bounded(cache, "runtime-lock.json", 128 * 1024)?) != LOCK_SHA256 {
        return Err(Error::Integrity);
    }
    let wheels = child_dir(cache, "wheels")?;
    let model = child_dir(cache, "model")?;
    private_dir(&wheels)?;
    private_dir(&model)?;
    let wheel_names: Vec<_> = lock.wheels.iter().map(|w| w.name.as_str()).collect();
    let model_names: Vec<_> = lock.model_assets.iter().map(|m| m.name.as_str()).collect();
    exact_roster(&wheels, &wheel_names)?;
    exact_roster(&model, &model_names)?;
    for asset in roster(lock) {
        let dir = if asset.group == "wheels" {
            &wheels
        } else {
            &model
        };
        if stream(regular(dir, asset.name)?, asset.size, None, canceled)? != asset.sha {
            return Err(Error::Integrity);
        }
    }
    Ok(())
}
fn absent(root: &File) -> Result<bool, Error> {
    let mut raw = std::mem::MaybeUninit::<libc::stat>::uninit();
    // lstat relative to the exact held parent. A symlink is occupied, not absent.
    let status = unsafe {
        libc::fstatat(
            root.as_raw_fd(),
            c"runtime-v1".as_ptr(),
            raw.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if status == 0 {
        return Ok(false);
    }
    if std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOENT) {
        Ok(true)
    } else {
        Err(Error::Unavailable)
    }
}
pub struct ReviewedSetup {
    root: File,
    path: PathBuf,
    facts: SetupReview,
}
/// Review is filesystem-only and rehashes existing data. No managed cache is
/// installed or replaced until native controller consumes this review once.
pub fn review_setup(
    training_root: &Path,
    mut canceled: impl FnMut() -> bool,
) -> Result<ReviewedSetup, Error> {
    let root = open_dir(training_root)?;
    private_dir(&root)?;
    let lock = runtime_lock()?;
    if canceled() {
        return Err(Error::Canceled);
    }
    let state = if absent(&root)? {
        SetupState::CanPrepare
    } else {
        match child_dir(&root, CACHE)
            .map_err(Error::from)
            .and_then(|cache| verify_cache(&cache, &lock, &mut canceled))
        {
            Ok(()) => SetupState::VerifiedCache,
            Err(Error::Canceled) => return Err(Error::Canceled),
            Err(_) => SetupState::ExistingInvalid,
        }
    };
    let facts = SetupReview {
        state,
        recipe: RECIPE,
        base: BASE,
        runtime_lock_sha256: LOCK_SHA256,
        transfer_bytes: roster(&lock).iter().map(|a| a.size).sum(),
        expanded_wheel_bytes: lock.wheels.iter().map(|w| w.expanded_bytes).sum(),
        file_count: (lock.wheels.len() + lock.model_assets.len()) as u32,
    };
    Ok(ReviewedSetup {
        root,
        path: training_root.to_owned(),
        facts,
    })
}
fn singleton_header<'a>(
    response: &'a Response<Body>,
    name: &str,
) -> Result<Option<&'a str>, Error> {
    let mut values = response.headers().get_all(name).iter();
    let value = values
        .next()
        .map(|v| v.to_str().map_err(|_| Error::Network))
        .transpose()?;
    if values.next().is_some() {
        return Err(Error::Network);
    }
    Ok(value)
}
fn valid_initial(raw: &str) -> Option<Uri> {
    if raw.len() > 8192 || raw.contains(['\\', '#']) || raw.bytes().any(|b| b.is_ascii_control()) {
        return None;
    }
    let u: Uri = raw.parse().ok()?;
    if u.scheme_str() != Some("https") || u.query().is_some() {
        return None;
    }
    match u.authority()?.as_str() {
        "files.pythonhosted.org"
            if u.path().starts_with("/packages/") && u.path().ends_with(".whl") =>
        {
            Some(u)
        }
        "download-r2.pytorch.org"
            if u.path().starts_with("/whl/cpu/") && u.path().ends_with(".whl") =>
        {
            Some(u)
        }
        "huggingface.co" if u.path().starts_with("/HuggingFaceTB/SmolLM2-135M/") => Some(u),
        _ => None,
    }
}
fn redirect(raw: &str, initial: &Uri) -> Option<String> {
    // Only the pinned Hugging Face request may redirect, through the same
    // bounded official data hosts/paths used by ModelStore. No credentials.
    if initial.authority()?.as_str() != "huggingface.co"
        || raw.len() > 8192
        || raw.contains(['\\', '#'])
        || raw.bytes().any(|b| b.is_ascii_control())
    {
        return None;
    }
    let normalized = if raw.starts_with('/') && !raw.starts_with("//") {
        format!("https://huggingface.co{raw}")
    } else {
        raw.to_owned()
    };
    let u: Uri = normalized.parse().ok()?;
    if u.scheme_str() != Some("https") {
        return None;
    }
    let authority = u.authority()?.as_str();
    if authority == "huggingface.co" {
        return (u.path() == initial.path() && u.query().is_none()).then_some(normalized);
    }
    let segments: Vec<_> = u.path().strip_prefix('/')?.split('/').collect();
    let bridge = matches!(
        authority,
        "cas-bridge.xethub.hf.co"
            | "cas-bridge.xethub-eu.hf.co"
            | "us.aws.cdn.hf.co"
            | "us.gcp.cdn.hf.co"
    );
    let edge = matches!(authority, "cdn-lfs-us-1.hf.co" | "cdn-lfs-eu-1.hf.co");
    let permitted = matches!(segments.as_slice(),[prefix,repo,object] if
        (bridge&&matches!(*prefix,"xet-bridge-us"|"xet-bridge-eu")||edge&&*prefix=="repos")
        &&hex(repo,24)&&hex(object,64));
    (permitted && u.query().is_some_and(|q| !q.is_empty())).then_some(normalized)
}
fn time_check(start: Instant, canceled: &mut impl FnMut() -> bool) -> Result<(), Error> {
    if canceled() {
        Err(Error::Canceled)
    } else if start.elapsed() > DEADLINE {
        Err(Error::Network)
    } else {
        Ok(())
    }
}
fn pinned_agent() -> Agent {
    Agent::new_with_config(
        Agent::config_builder()
            .https_only(true)
            .proxy(None)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_recv_response(Some(Duration::from_secs(15)))
            .timeout_recv_body(Some(Duration::from_secs(15)))
            .timeout_global(Some(Duration::from_secs(1200)))
            .build(),
    )
}
fn fetch(
    agent: &Agent,
    asset: &Asset<'_>,
    start: Instant,
    canceled: &mut impl FnMut() -> bool,
) -> Result<Response<Body>, Error> {
    let initial = valid_initial(asset.url).ok_or(Error::InvalidLock)?;
    let mut uri = asset.url.to_owned();
    for _ in 0..=MAX_REDIRECTS {
        time_check(start, canceled)?;
        let response = agent
            .get(&uri)
            .header("Accept-Encoding", "identity")
            .call()
            .map_err(|_| Error::Network)?;
        match response.status().as_u16() {
            301 | 302 | 303 | 307 | 308 => {
                uri = redirect(
                    singleton_header(&response, "location")?.ok_or(Error::Network)?,
                    &initial,
                )
                .ok_or(Error::Network)?;
            }
            200 => {
                if singleton_header(&response, "content-encoding")?.is_some_and(|v| v != "identity")
                    || singleton_header(&response, "content-range")?.is_some()
                {
                    return Err(Error::Integrity);
                }
                if let Some(value) = singleton_header(&response, "content-length")? {
                    if value.parse::<u64>().ok() != Some(asset.size) {
                        return Err(Error::Integrity);
                    }
                }
                return Ok(response);
            }
            _ => return Err(Error::Network),
        }
    }
    Err(Error::Network)
}
fn receive(
    mut reader: impl Read,
    asset: &Asset<'_>,
    output: &mut File,
    progress: &mut SetupProgress,
    start: Instant,
    canceled: &mut impl FnMut() -> bool,
    report: &mut impl FnMut(SetupProgress),
) -> Result<(), Error> {
    let mut buffer = [0u8; 64 * 1024];
    let mut hasher = Sha256::new();
    let mut received = 0u64;
    let mut last = Instant::now();
    loop {
        time_check(start, canceled)?;
        let cap = ((asset.size - received).min((buffer.len() - 1) as u64) + 1) as usize;
        let n = reader
            .read(&mut buffer[..cap])
            .map_err(|_| Error::Network)?;
        if n == 0 {
            break;
        }
        received = received.checked_add(n as u64).ok_or(Error::Integrity)?;
        if received > asset.size {
            return Err(Error::Integrity);
        }
        hasher.update(&buffer[..n]);
        output
            .write_all(&buffer[..n])
            .map_err(|_| Error::Unavailable)?;
        progress.transferred_bytes += n as u64;
        if last.elapsed() >= Duration::from_millis(100) {
            report(*progress);
            last = Instant::now();
        }
    }
    if received != asset.size
        || hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            != asset.sha
    {
        return Err(Error::Integrity);
    }
    output.sync_all().map_err(|_| Error::Unavailable)?;
    progress.completed_files += 1;
    report(*progress);
    Ok(())
}
impl ReviewedSetup {
    pub fn facts(&self) -> &SetupReview {
        &self.facts
    }
    pub fn cache_path(&self) -> PathBuf {
        self.path.join(CACHE)
    }
    fn same_root(&self) -> Result<(), Error> {
        let current = open_dir(&self.path)?;
        private_dir(&current)?;
        let a = current.metadata().map_err(|_| Error::Unavailable)?;
        let b = self.root.metadata().map_err(|_| Error::Unavailable)?;
        if a.dev() != b.dev() || a.ino() != b.ino() {
            return Err(Error::Changed);
        }
        Ok(())
    }
    // The atomic rename is the commit point. Rehash the exact published
    // descriptor (all 49 bodies plus lock) even if cancellation was requested
    // afterward; failure is an uncertain publication rather than deletion.
    fn verify_published(
        &self,
        staged: &std::fs::Metadata,
        lock: &super::RuntimeLock,
    ) -> Result<(), Error> {
        self.same_root()?;
        let published = child_dir(&self.root, CACHE)?;
        let m = published.metadata().map_err(|_| Error::Unavailable)?;
        if m.dev() != staged.dev() || m.ino() != staged.ino() {
            return Err(Error::Changed);
        }
        verify_cache(&published, lock, &mut || false)?;
        self.same_root()?;
        let current = child_dir(&self.root, CACHE)?
            .metadata()
            .map_err(|_| Error::Unavailable)?;
        if current.dev() != staged.dev() || current.ino() != staged.ino() {
            return Err(Error::Changed);
        }
        Ok(())
    }
    /// Native retained one-shot review, exact network sources, bounded staging.
    /// No existing destination is deleted/replaced even on failure.
    pub fn prepare<C: FnMut() -> bool, P: FnMut(SetupProgress)>(
        self,
        canceled: C,
        report: P,
    ) -> Result<SetupOutcome, Error> {
        let agent = pinned_agent();
        self.prepare_with(
            canceled,
            report,
            move |asset, output, progress, start, canceled, report| {
                let response = fetch(&agent, asset, start, canceled)?;
                receive(
                    response.into_body().into_reader(),
                    asset,
                    output,
                    progress,
                    start,
                    canceled,
                    report,
                )
            },
        )
    }
    // Private seam used only by native synthetic/real local-byte tests. Production
    // prepare always creates the fixed HTTPS agent, never accepts a transport.
    fn prepare_with<C: FnMut() -> bool, P: FnMut(SetupProgress)>(
        self,
        mut canceled: C,
        mut report: P,
        mut transfer: impl FnMut(
            &Asset<'_>,
            &mut File,
            &mut SetupProgress,
            Instant,
            &mut C,
            &mut P,
        ) -> Result<(), Error>,
    ) -> Result<SetupOutcome, Error> {
        if self.facts.state != SetupState::CanPrepare {
            return Err(Error::NotReviewable);
        }
        if canceled() {
            return Ok(SetupOutcome::Stopped);
        }
        self.same_root()?;
        if !absent(&self.root)? {
            return Err(Error::DestinationExists);
        }
        let lock = runtime_lock()?;
        // Disarm TempDir's pathname-based automatic recursive deletion. Retain
        // the exact held directory and only clean a still-matching owned name.
        let stage_path = tempfile::Builder::new()
            .prefix(".training-cache-")
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir_in(format!("/proc/self/fd/{}", self.root.as_raw_fd()))
            .map_err(|_| Error::Unavailable)?
            .keep();
        let stage_name = stage_path
            .file_name()
            .and_then(|p| p.to_str())
            .ok_or(Error::CleanupUncertain)?
            .to_owned();
        let stage_dir = child_dir(&self.root, &stage_name).map_err(|_| Error::CleanupUncertain)?;
        private_dir(&stage_dir).map_err(|_| Error::CleanupUncertain)?;
        let staged = stage_dir.metadata().map_err(|_| Error::CleanupUncertain)?;
        let same_stage = || -> Result<(), Error> {
            self.same_root()?;
            let current = child_dir(&self.root, &stage_name)?;
            private_dir(&current)?;
            let current = current.metadata().map_err(|_| Error::Unavailable)?;
            if current.dev() != staged.dev() || current.ino() != staged.ino() {
                return Err(Error::Changed);
            }
            Ok(())
        };
        let operation = (|| {
            let wheels = create_child(&stage_dir, "wheels")?;
            let model = create_child(&stage_dir, "model")?;
            let start = Instant::now();
            let mut progress = SetupProgress {
                phase: SetupPhase::Downloading,
                transferred_bytes: 0,
                total_bytes: self.facts.transfer_bytes,
                completed_files: 0,
                total_files: self.facts.file_count,
            };
            report(progress);
            for asset in roster(&lock) {
                time_check(start, &mut canceled)?;
                let dir = if asset.group == "wheels" {
                    &wheels
                } else {
                    &model
                };
                let mut output = new_file(dir, asset.name)?;
                transfer(
                    &asset,
                    &mut output,
                    &mut progress,
                    start,
                    &mut canceled,
                    &mut report,
                )?;
            }
            write_new(&stage_dir, "runtime-lock.json", LOCK_BYTES)?;
            progress.phase = SetupPhase::Verifying;
            report(progress);
            verify_cache(&stage_dir, &lock, &mut canceled)?;
            wheels.sync_all().map_err(|_| Error::Unavailable)?;
            model.sync_all().map_err(|_| Error::Unavailable)?;
            stage_dir.sync_all().map_err(|_| Error::Unavailable)?;
            time_check(start, &mut canceled)?;
            progress.phase = SetupPhase::Publishing;
            report(progress);
            // The last progress callback can trigger cancellation or other native
            // activity. Reprove exact staging bytes and directory after it;
            // the final stage-name check follows every cancellation callback.
            time_check(start, &mut canceled)?;
            same_stage()?;
            verify_cache(&stage_dir, &lock, &mut canceled)?;
            time_check(start, &mut canceled)?;
            same_stage()?;
            let name = super::cstr(stage_name.as_ref())?;
            let status = unsafe {
                libc::renameat2(
                    self.root.as_raw_fd(),
                    name.as_ptr(),
                    self.root.as_raw_fd(),
                    c"runtime-v1".as_ptr(),
                    libc::RENAME_NOREPLACE,
                )
            };
            if status != 0 {
                return if std::io::Error::last_os_error().raw_os_error() == Some(libc::EEXIST) {
                    Err(Error::DestinationExists)
                } else {
                    Err(Error::Unavailable)
                };
            }
            // After the single publication commit point cancellation must not undo output.
            let verified =
                self.root.sync_all().is_ok() && self.verify_published(&staged, &lock).is_ok();
            Ok(if verified {
                SetupOutcome::Prepared
            } else {
                SetupOutcome::PublishedUnverified
            })
        })();
        match operation {
            Ok(outcome) => Ok(outcome),
            Err(error) => {
                // Do not recursively remove an unrelated directory occupying
                // the old stage name. Preserve everything if identity changed.
                if same_stage().is_err() || std::fs::remove_dir_all(&stage_path).is_err() {
                    return Err(Error::CleanupUncertain);
                }
                if error == Error::Canceled {
                    Ok(SetupOutcome::Stopped)
                } else {
                    Err(error)
                }
            }
        }
    }
}
#[cfg(test)]
mod tests;
