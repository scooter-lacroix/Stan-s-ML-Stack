//! Local Linux observations, not GPU allocation or model-fit promises. Do not
//! query another process, use sudo, or read any user file or service here.
use super::Unavailable;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read},
    path::Path,
};

pub(super) struct Scope {
    pub hardware: String,
    pub device: String,
    pub logical_cpus: u32,
}

fn bounded(path: impl AsRef<Path>, cap: usize) -> io::Result<String> {
    let mut text = String::new();
    fs::File::open(path)?
        .take((cap + 1) as u64)
        .read_to_string(&mut text)?;
    if text.len() > cap {
        return Err(io::Error::other("kernel observation too large"));
    }
    Ok(text)
}

fn value<'a>(field: &str, data: &'a str) -> Option<&'a str> {
    data.lines()
        .find_map(|line| line.strip_prefix(field))
        .map(str::trim)
}

fn hash_items<'a>(items: impl IntoIterator<Item = &'a [u8]>) -> String {
    let mut hash = Sha256::new();
    for item in items {
        hash.update(item.len().to_le_bytes());
        hash.update(item);
    }
    super::lower_hex(&hash.finalize())
}

fn readable_scope() -> Option<Scope> {
    let release = bounded("/proc/sys/kernel/osrelease", 256).ok()?;
    let status = bounded("/proc/self/status", 16 * 1024).ok()?;
    let cpus = value("Cpus_allowed_list:", &status)?;
    let numa = value("Mems_allowed_list:", &status)?;
    let logical_cpus = u32::try_from(std::thread::available_parallelism().ok()?.get()).ok()?;
    let mut render = Vec::new();
    for entry in fs::read_dir("/sys/class/drm").ok()? {
        let entry = entry.ok()?;
        let file = entry.file_name();
        let name = file.to_str()?;
        let digits = match name.strip_prefix("renderD") {
            Some(digits) if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) => {
                digits
            }
            _ => continue,
        };
        if render.len() == 64 {
            return None;
        }
        let device = entry.path().join("device");
        let fields = ["vendor", "device", "revision"].map(|key| bounded(device.join(key), 64).ok());
        let [Some(vendor), Some(product), Some(revision)] = fields else {
            return None;
        };
        let link = fs::read_link(device.join("driver")).ok()?;
        let driver = link.file_name()?.to_str()?;
        render.push(format!(
            "{digits}/{}/{}/{}/{driver}",
            vendor.trim(),
            product.trim(),
            revision.trim()
        ));
    }
    render.sort_unstable();
    let hardware = hash_items(
        [release.as_bytes(), cpus.as_bytes(), numa.as_bytes()]
            .into_iter()
            .chain(render.iter().map(String::as_bytes)),
    );
    // This is topology visible to the desktop, not selected GPU proof.
    let device=format!("Linux host · {logical_cpus} available CPU threads · {} DRM render nodes (runtime GPU not independently identified)",render.len());
    Some(Scope {
        hardware,
        device,
        logical_cpus,
    })
}

pub(super) async fn current() -> Result<Scope, Unavailable> {
    tokio::task::spawn_blocking(readable_scope)
        .await
        .ok()
        .flatten()
        .ok_or(Unavailable::IdentityChanged)
}
