//! Observed byte counts, not required resident memory. The exact owner fork
//! may map some or all of a GGUF, reclaim file pages, or offload to a discrete
//! or shared-memory device. KV cache and allocator peaks aren't measured.
use super::ServiceError;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum CgroupState {
    Limited,
    NoVisibleLimit,
    Unavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryReview {
    pub model_file_bytes: u64,
    pub host_available_bytes: Option<u64>,
    pub cgroup_headroom_bytes: Option<u64>,
    pub cgroup_state: CgroupState,
    pub requires_acknowledgement: bool,
}

#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Signal {
    NoPressureObserved,
    FileExceedsReading,
    Unknown,
}

#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
impl Signal {
    fn for_reading(file_bytes: u64, reading: Option<u64>) -> Self {
        match reading {
            Some(n) if n < file_bytes => Self::FileExceedsReading,
            Some(_) => Self::NoPressureObserved,
            None => Self::Unknown,
        }
    }
}

impl MemoryReview {
    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
    fn new(file_bytes: u64, host: Option<u64>, group: GroupReading) -> Self {
        let (cgroup_state, cgroup_headroom_bytes) = match group {
            GroupReading::Limited(remaining) => (CgroupState::Limited, Some(remaining)),
            GroupReading::NoVisibleLimit => (CgroupState::NoVisibleLimit, None),
            GroupReading::Unavailable => (CgroupState::Unavailable, None),
        };
        let mut review = Self {
            model_file_bytes: file_bytes,
            host_available_bytes: host,
            cgroup_headroom_bytes,
            cgroup_state,
            requires_acknowledgement: false,
        };
        review.requires_acknowledgement = review
            .signals()
            .into_iter()
            .any(|signal| signal != Signal::NoPressureObserved);
        review
    }

    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
    fn signals(self) -> [Signal; 2] {
        [
            Signal::for_reading(self.model_file_bytes, self.host_available_bytes),
            if self.cgroup_state == CgroupState::NoVisibleLimit {
                Signal::NoPressureObserved
            } else {
                Signal::for_reading(self.model_file_bytes, self.cgroup_headroom_bytes)
            },
        ]
    }

    /// A single off-main-thread observation from kernel-owned sources. The
    /// byte count at review is from the owned receipt (no full model read).
    pub async fn observe(model_file_bytes: u64) -> Self {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Ok(observed) = tokio::task::spawn_blocking(move || read(model_file_bytes)).await {
            return observed;
        }
        Self {
            model_file_bytes,
            host_available_bytes: None,
            cgroup_headroom_bytes: None,
            cgroup_state: CgroupState::Unavailable,
            requires_acknowledgement: true,
        }
    }

    pub fn approve(self, acknowledged: bool) -> Result<MemoryApproval, ServiceError> {
        if self.requires_acknowledgement && !acknowledged {
            return Err(ServiceError::Invalid(
                "Acknowledge the memory advisory or change the launch options and review again."
                    .into(),
            ));
        }
        Ok(MemoryApproval {
            #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
            reviewed: self,
        })
    }
}

/// Native-only proof from a reviewed, one-use app plan. This is not a claim
/// that the model fits, or permission to bypass validation of the model.
#[derive(Clone, Copy)]
pub struct MemoryApproval {
    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
    reviewed: MemoryReview,
}

impl MemoryApproval {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn recheck(self, verified_model_bytes: u64) -> Result<(), ServiceError> {
        // Called on the existing verification worker immediately before
        // returning spawn inputs, not continuously or on the UI thread.
        self.accept_current(read(verified_model_bytes))
    }

    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
    fn accept_current(self, current: MemoryReview) -> Result<(), ServiceError> {
        if self.reviewed.model_file_bytes != current.model_file_bytes {
            return Err(ServiceError::Stale(
                "The verified model size changed after review. Review this launch again.".into(),
            ));
        }
        if self
            .reviewed
            .signals()
            .into_iter()
            .zip(current.signals())
            .any(|(old, new)| old != new && new != Signal::NoPressureObserved)
        {
            return Err(ServiceError::Stale(
                "Memory conditions changed before launch. Nothing was started. Review the new readings, or choose a smaller model or context."
                    .into(),
            ));
        }
        Ok(())
    }
}

#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), test))]
#[derive(Clone, Copy)]
enum GroupReading {
    Limited(u64),
    NoVisibleLimit,
    Unavailable,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn read(model_file_bytes: u64) -> MemoryReview {
    linux::read(model_file_bytes)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod linux {
    use super::{GroupReading, MemoryReview};
    use std::{
        fs::File,
        io::{self, Read},
        path::Path,
    };

    fn bounded(path: &Path, cap: usize) -> io::Result<String> {
        let mut text = String::new();
        File::open(path)?
            .take((cap + 1) as u64)
            .read_to_string(&mut text)?;
        if text.len() > cap {
            return Err(io::Error::other("oversized kernel resource counter"));
        }
        Ok(text)
    }

    fn number(s: &str) -> Option<u64> {
        let s = s.trim();
        if s.is_empty() || !s.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        s.parse().ok()
    }

    pub(super) fn host_available(s: &str) -> Option<u64> {
        let mut entries = s
            .lines()
            .filter_map(|line| line.strip_prefix("MemAvailable:"));
        let mut fields = entries.next()?.split_ascii_whitespace();
        let kib = number(fields.next()?)?;
        if fields.next()? != "kB" || fields.next().is_some() || entries.next().is_some() {
            return None;
        }
        kib.checked_mul(1024)
    }

    fn membership(report: &str) -> Option<&str> {
        let mut lines = report.lines();
        let absolute = lines.next()?.strip_prefix("0::")?;
        let relative = absolute.strip_prefix('/')?;
        if lines.next().is_some()
            || (!relative.is_empty()
                && (relative.split('/').count() > 32
                    || relative
                        .split('/')
                        .any(|s| s.is_empty() || s == "." || s == "..")
                    || relative.chars().any(char::is_control)))
        {
            return None;
        }
        Some(relative)
    }

    pub(super) fn cgroup_at(
        root: &Path,
        report: &str,
        mut read: impl FnMut(&Path, usize) -> io::Result<String>,
    ) -> Option<GroupReading> {
        let relative = membership(report)?;
        // A verified controller root is required even if there is currently
        // no memory.max at that root. Cgroup v1/hybrid/unreadable is unknown.
        if !read(&root.join("cgroup.controllers"), 512)
            .ok()?
            .split_ascii_whitespace()
            .any(|controller| controller == "memory")
        {
            return None;
        }
        let leaf = root.join(relative);
        let mut tightest: Option<u64> = None;
        for path in leaf.ancestors().take_while(|path| path.starts_with(root)) {
            let maximum = match read(&path.join("memory.max"), 64) {
                Ok(value) => value,
                Err(error) if path == root && error.kind() == io::ErrorKind::NotFound => continue,
                Err(_) => return None,
            };
            if maximum.trim() == "max" {
                continue; // Don't read current usage for an unlimited group.
            }
            let max = number(&maximum)?;
            let current = number(&read(&path.join("memory.current"), 64).ok()?)?;
            let raw_headroom = max.saturating_sub(current);
            tightest = Some(tightest.map_or(raw_headroom, |prior| prior.min(raw_headroom)));
        }
        Some(tightest.map_or(GroupReading::NoVisibleLimit, GroupReading::Limited))
    }

    pub(super) fn read(file_bytes: u64) -> MemoryReview {
        let host = bounded(Path::new("/proc/meminfo"), 8192)
            .ok()
            .and_then(|s| host_available(&s));
        let membership_path = Path::new("/proc/self/cgroup");
        let group = bounded(membership_path, 4096)
            .ok()
            .and_then(|before| {
                let reading = cgroup_at(Path::new("/sys/fs/cgroup"), &before, bounded)?;
                // Reject a concurrent desktop migration between cgroups.
                (bounded(membership_path, 4096).ok()? == before).then_some(reading)
            })
            .unwrap_or(GroupReading::Unavailable);
        MemoryReview::new(file_bytes, host, group)
    }

    // Prevent inference from silently treating an unmounted membership
    // path, an older controller or a partial ancestor chain as unlimited.
    #[cfg(test)]
    #[test]
    fn reports_tightest_visible_ancestor_and_does_not_mask_invalid_readings() {
        use std::cell::RefCell;
        let root = std::path::PathBuf::from("/sys/fs/cgroup");
        let reads = RefCell::new(Vec::new());
        let data = |path: &Path, _| {
            let leaf = path.strip_prefix(&root).unwrap().to_str().unwrap();
            reads.borrow_mut().push(leaf.to_owned());
            match leaf {
                "cgroup.controllers" => Ok("cpu memory\n".into()),
                "user/scope/memory.max" => Ok("10240\n".into()),
                "user/scope/memory.current" => Ok("30\n".into()),
                "user/memory.max" => Ok("700\n".into()),
                "user/memory.current" => Ok("760\n".into()),
                "memory.max" => Err(io::ErrorKind::NotFound.into()),
                _ => panic!("unexpected path: {leaf}"),
            }
        };
        assert!(matches!(
            cgroup_at(&root, "0::/user/scope\n", data),
            Some(GroupReading::Limited(0))
        ));
        assert_eq!(reads.borrow().len(), 6);
        reads.borrow_mut().clear();
        for invalid in [
            "0::/a/../b\n",
            "0:://b\n",
            "0::/./b\n",
            "5:memory:/\n0::/\n",
        ] {
            assert!(cgroup_at(&root, invalid, data).is_none());
        }
        assert!(reads.borrow().is_empty());
        assert!(cgroup_at(&root, "0::/user\n", |_path, _| Err(
            io::ErrorKind::NotFound.into()
        ))
        .is_none());
        assert!(matches!(
            cgroup_at(&root, "0::/\n", |path, _| Ok(
                if path.ends_with("cgroup.controllers") {
                    "cpu memory\n"
                } else {
                    "max\n"
                }
                .into()
            )),
            Some(GroupReading::NoVisibleLimit)
        ));
        assert!(cgroup_at(&root, "0::/\n", |_, _| Ok("cpu io\n".into())).is_none());
    }

    #[cfg(test)]
    #[test]
    fn checks_memavailable_units_uniqueness_and_integer_bounds() {
        assert_eq!(
            host_available("MemFree: 39 kB\nMemAvailable: 1024 kB\n"),
            Some(1 << 20)
        );
        for bad in [
            "MemAvailable: 123 MB",
            "MemFree: 100 kB",
            "MemAvailable: +9 kB",
            "MemAvailable: 18446744073709551615 kB",
            "MemAvailable: 1 kB\nMemAvailable: 2 kB",
        ] {
            assert_eq!(host_available(bad), None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncertain_or_pressured_initial_observation_needs_ack_but_is_not_a_hard_limit() {
        let unlimited = MemoryReview::new(8192, Some(8192), GroupReading::NoVisibleLimit);
        assert_eq!(unlimited.cgroup_state, CgroupState::NoVisibleLimit);
        assert_eq!(unlimited.cgroup_headroom_bytes, None);
        assert!(unlimited
            .approve(false)
            .unwrap()
            .accept_current(unlimited)
            .is_ok());
        let pressure = MemoryReview::new(8192, Some(1), GroupReading::Limited(0));
        assert!(pressure.approve(false).is_err());
        assert!(pressure
            .approve(true)
            .unwrap()
            .accept_current(pressure)
            .is_ok());
        let unknown = MemoryReview::new(8192, None, GroupReading::Unavailable);
        assert!(unknown.approve(false).is_err());
        assert!(unknown
            .approve(true)
            .unwrap()
            .accept_current(unknown)
            .is_ok());
    }

    #[test]
    fn fresh_new_pressure_unknown_and_changed_model_return_to_review() {
        let normal = MemoryReview::new(100, Some(500), GroupReading::Limited(200));
        let prior = normal.approve(false).unwrap();
        assert!(prior.accept_current(normal).is_ok());
        for changed in [
            MemoryReview::new(101, Some(500), GroupReading::Limited(200)),
            MemoryReview::new(100, Some(10), GroupReading::Limited(200)),
            MemoryReview::new(100, Some(500), GroupReading::Limited(10)),
            MemoryReview::new(100, None, GroupReading::Limited(200)),
            MemoryReview::new(100, Some(500), GroupReading::Unavailable),
        ] {
            assert!(matches!(
                prior.accept_current(changed),
                Err(ServiceError::Stale(_))
            ));
        }
        let initially_pressured = MemoryReview::new(100, Some(30), GroupReading::Limited(200));
        let accepted = initially_pressured.approve(true).unwrap();
        // Another constraint changed category; existing acknowledgement isn't a blank check.
        assert!(accepted
            .accept_current(MemoryReview::new(100, Some(25), GroupReading::Limited(10)))
            .is_err());
        assert!(accepted.accept_current(normal).is_ok());
    }
}
