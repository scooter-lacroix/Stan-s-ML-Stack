//! Local Linux observations, not GPU allocation or model-fit promises. Do not
//! query another process, use sudo, or read any user file or service here.
use super::Unavailable;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read},
    path::{Component, Path, PathBuf},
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

fn memory_in_kib(data: &str) -> Option<u64> {
    let mut fields = value("MemAvailable:", data)?.split_whitespace();
    let value = fields.next()?.parse::<u64>().ok()?;
    if fields.next() != Some("kB") || fields.next().is_some() {
        return None;
    }
    value.checked_mul(1024)
}

fn cgroup_path(report: &str) -> Option<PathBuf> {
    let mut lines = report.lines();
    let path = Path::new(lines.next()?.strip_prefix("0::")?);
    if lines.next().is_some() || !path.is_absolute() {
        return None;
    }
    let mut result = PathBuf::from("/sys/fs/cgroup");
    let mut depth = 0;
    for element in path.components() {
        match element {
            Component::RootDir => {}
            Component::Normal(part) if depth < 16 => {
                result.push(part);
                depth += 1;
            }
            _ => return None,
        }
    }
    Some(result)
}

fn limit(maximum: &str, used: &str) -> Option<Option<u64>> {
    if maximum.trim() == "max" {
        return Some(None);
    }
    Some(Some(
        maximum
            .trim()
            .parse::<u64>()
            .ok()?
            .saturating_sub(used.trim().parse::<u64>().ok()?),
    ))
}

fn readable_memory() -> Option<u64> {
    let procfs = bounded("/proc/meminfo", 8 * 1024).ok()?;
    let mut available = memory_in_kib(&procfs)?;
    let report = bounded("/proc/self/cgroup", 4096).ok()?;
    let directory = cgroup_path(&report)?;
    let root = Path::new("/sys/fs/cgroup");
    // Observe all visible ancestors so the tighter enclosing memory.max
    // cannot be lost. Cgroup v1, fabricated paths and incomplete evidence
    // are deliberately unavailable on this diagnostic, not unlimited RAM.
    for group in directory
        .ancestors()
        .take_while(|path| path.starts_with(root))
    {
        match bounded(group.join("memory.max"), 64) {
            Ok(maximum) => {
                let current = bounded(group.join("memory.current"), 64).ok()?;
                if let Some(headroom) = limit(&maximum, &current)? {
                    available = available.min(headroom);
                }
            }
            Err(e) if group == root && e.kind() == io::ErrorKind::NotFound => {
                bounded(root.join("cgroup.controllers"), 512).ok()?;
            }
            Err(_) => return None,
        }
    }
    Some(available)
}

pub(super) async fn ram_headroom() -> Result<u64, Unavailable> {
    tokio::task::spawn_blocking(readable_memory)
        .await
        .ok()
        .flatten()
        .ok_or(Unavailable::MemoryNotVerified)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uses_reported_units_and_denies_bad_hierarchy() {
        assert_eq!(
            memory_in_kib("MemAvailable: 1024 kB\nMemFree: 64 kB"),
            Some(1 << 20)
        );
        assert_eq!(memory_in_kib("MemAvailable: 1024 MB"), None);
        assert_eq!(
            cgroup_path("0::/user.slice/user-1.scope\n").unwrap(),
            Path::new("/sys/fs/cgroup/user.slice/user-1.scope")
        );
        assert!(cgroup_path("0::/../../other\n").is_none());
        assert!(cgroup_path("9:memory:/\n0::/\n").is_none());
        assert_eq!(limit("max", "12"), Some(None));
        assert_eq!(limit("20", "7"), Some(Some(13)));
        assert_eq!(limit("20", "30"), Some(Some(0)));
        assert!(limit("20", "?").is_none());
    }
}
