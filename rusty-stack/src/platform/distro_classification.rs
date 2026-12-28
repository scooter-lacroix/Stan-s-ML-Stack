//! Pure distro-family classification and CLI repository-directory hints.
//!
//! Shared by the command-line installer and the desktop engine. These functions
//! never observe the host, environment, package manager, runtime or credentials.
//! A repository directory hint is not proof of a supported install recipe,
//! publisher availability, compatible runtime, or permission to execute.
use serde::{Deserialize, Serialize};

// Exact CLI TheRock user-space releases. Desktop uses these only to name
// fixed inventory directories, never as an installation or loader grant.
pub const THEROCK_STABLE_RELEASE: &str = "7.14.0";
pub const THEROCK_LATEST_RELEASE: &str = "7.14.1";
pub const THEROCK_PREVIEW_RELEASE: &str = "10.1.0";

/// Linux distribution family classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DistroFamily {
    Debian,
    Arch,
    Rhel,
    Suse,
    Unknown,
}

impl DistroFamily {
    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            DistroFamily::Debian => "debian",
            DistroFamily::Arch => "arch",
            DistroFamily::Rhel => "rhel",
            DistroFamily::Suse => "suse",
            DistroFamily::Unknown => "unknown",
        }
    }
}

/// Known package managers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PackageManager {
    Apt,
    Pacman,
    Dnf,
    Yum,
    Zypper,
    Unknown,
}

impl PackageManager {
    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            PackageManager::Apt => "apt",
            PackageManager::Pacman => "pacman",
            PackageManager::Dnf => "dnf",
            PackageManager::Yum => "yum",
            PackageManager::Zypper => "zypper",
            PackageManager::Unknown => "unknown",
        }
    }
}

/// Determine the distro family from the distro ID and ID_LIKE fields.
pub fn classify_distro_family(id: &str, id_like: &str) -> DistroFamily {
    let id_lower = id.to_lowercase();
    let id_like_lower = id_like.to_lowercase();

    // Direct ID matches
    match id_lower.as_str() {
        "debian" | "ubuntu" | "linuxmint" | "pop" | "elementary" | "kali" | "mx" | "devuan"
        | "raspbian" => return DistroFamily::Debian,
        "arch" | "manjaro" | "cachyos" | "endeavouros" | "garuda" | "arco" | "artix"
        | "rebornos" => return DistroFamily::Arch,
        "fedora" | "rhel" | "centos" | "rocky" | "almalinux" | "ol" | "oracle" | "scientific"
        | "centos-stream" => return DistroFamily::Rhel,
        "opensuse-leap" | "opensuse-tumbleweed" | "opensuse" | "sles" | "suse" | "sle" => {
            return DistroFamily::Suse
        }
        _ => {}
    }

    // ID_LIKE matches
    if id_like_lower.contains("debian") || id_like_lower.contains("ubuntu") {
        return DistroFamily::Debian;
    }
    if id_like_lower.contains("arch") {
        return DistroFamily::Arch;
    }
    if id_like_lower.contains("fedora")
        || id_like_lower.contains("rhel")
        || id_like_lower.contains("centos")
    {
        return DistroFamily::Rhel;
    }
    if id_like_lower.contains("suse") {
        return DistroFamily::Suse;
    }

    DistroFamily::Unknown
}

/// The CLI's default manager for a classified family. Its explicit existing
/// environment override is applied separately by CLI detection only.
pub fn default_package_manager(family: DistroFamily) -> PackageManager {
    match family {
        DistroFamily::Debian => PackageManager::Apt,
        DistroFamily::Arch => PackageManager::Pacman,
        DistroFamily::Rhel => PackageManager::Dnf,
        DistroFamily::Suse => PackageManager::Zypper,
        DistroFamily::Unknown => PackageManager::Unknown,
    }
}

/// Existing TheRock repository-directory names. These are source mapping
/// hints, not evidence that a repository, package or desktop recipe works.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TheRockRepositoryDirectory {
    Debian12,
    Debian13,
    Ubuntu2204,
    Ubuntu2404,
    Ubuntu2604,
    Rhel8,
    Rhel9,
    Rhel10,
    Sles15,
    Sles16,
}
impl TheRockRepositoryDirectory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Debian12 => "debian12",
            Self::Debian13 => "debian13",
            Self::Ubuntu2204 => "ubuntu2204",
            Self::Ubuntu2404 => "ubuntu2404",
            Self::Ubuntu2604 => "ubuntu2604",
            Self::Rhel8 => "rhel8",
            Self::Rhel9 => "rhel9",
            Self::Rhel10 => "rhel10",
            Self::Sles15 => "sles15",
            Self::Sles16 => "sles16",
        }
    }
}

/// Preserve the existing CLI source-directory mapping, including derivative
/// codename fallback, version handling and explicitly selected manager.
pub fn therock_repository_directory(
    manager: PackageManager,
    id: &str,
    version: &str,
    codename: &str,
) -> Option<TheRockRepositoryDirectory> {
    use TheRockRepositoryDirectory::*;
    let major = version.split('.').next().unwrap_or("");
    match manager {
        PackageManager::Apt if id == "debian" => match major {
            "12" => Some(Debian12),
            "13" => Some(Debian13),
            _ => None,
        },
        PackageManager::Apt => {
            let compact = version.replace('.', "");
            match compact.as_str() {
                "2204" => Some(Ubuntu2204),
                "2404" => Some(Ubuntu2404),
                "2604" => Some(Ubuntu2604),
                _ => match codename {
                    "jammy" => Some(Ubuntu2204),
                    "noble" => Some(Ubuntu2404),
                    _ => None,
                },
            }
        }
        PackageManager::Dnf | PackageManager::Yum => match major {
            "8" => Some(Rhel8),
            "9" => Some(Rhel9),
            "10" => Some(Rhel10),
            _ => None,
        },
        PackageManager::Zypper => match major {
            "15" => Some(Sles15),
            "16" => Some(Sles16),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Frozen behavior of the pre-extraction CLI source directory mapping.
    // This independent string-valued witness is test-only; product code
    // has a single typed mapping used by both consumers.
    fn previous_mapping(
        manager: PackageManager,
        id: &str,
        version: &str,
        codename: &str,
    ) -> Option<String> {
        let major = version.split('.').next().unwrap_or("");
        if manager == PackageManager::Apt {
            if id == "debian" {
                return match major {
                    "12" | "13" => Some(format!("debian{major}")),
                    _ => None,
                };
            }
            let compact = version.replace('.', "");
            match compact.as_str() {
                "2204" | "2404" | "2604" => Some(format!("ubuntu{compact}")),
                _ => match codename {
                    "jammy" => Some("ubuntu2204".into()),
                    "noble" => Some("ubuntu2404".into()),
                    _ => None,
                },
            }
        } else if manager == PackageManager::Dnf || manager == PackageManager::Yum {
            match major {
                "8" | "9" | "10" => Some(format!("rhel{major}")),
                _ => None,
            }
        } else if manager == PackageManager::Zypper {
            match major {
                "15" => Some("sles15".into()),
                "16" => Some("sles16".into()),
                _ => None,
            }
        } else {
            None
        }
    }

    #[test]
    fn shared_mapping_matches_old_cli_with_effective_manager_and_version_edge_cases() {
        let mut cases = 0;
        for manager in [
            PackageManager::Apt,
            PackageManager::Pacman,
            PackageManager::Dnf,
            PackageManager::Yum,
            PackageManager::Zypper,
            PackageManager::Unknown,
        ] {
            for id in [
                "ubuntu",
                "debian",
                "Debian",
                "linuxmint",
                "pop",
                "arch",
                "fedora",
                "rhel",
                "rocky",
                "sles",
                "opensuse-tumbleweed",
                "unknown",
                "",
            ] {
                for version in [
                    "", "rolling", "unknown", "11", "12", "12.9", "13", "14", "2204", "22.04",
                    "24.04", "26.04", "24.04.1", "8", "8.9", "9.5", "10", "42", "43", "15.6", "16",
                    "17", ".12", " 12", "12.", "2.4.0.4",
                ] {
                    for codename in ["", "noble", "jammy", "Noble", "trixie", "unknown"] {
                        assert_eq!(
                            therock_repository_directory(manager, id, version, codename)
                                .map(|d| d.as_str().to_owned()),
                            previous_mapping(manager, id, version, codename),
                            "{manager:?} {id} {version} {codename}"
                        );
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 12168);
    }

    #[test]
    fn existing_family_precedence_and_manager_defaults() {
        use DistroFamily as F;
        use PackageManager as P;
        for (id, like, family, manager) in [
            ("arch", "debian", F::Arch, P::Pacman),
            ("UBUNTU", "arch rhel", F::Debian, P::Apt),
            ("fedora", "debian", F::Rhel, P::Dnf),
            ("sles", "arch", F::Suse, P::Zypper),
            ("derivative", "suse rhel arch debian", F::Debian, P::Apt),
            ("derivative", "suse rhel arch", F::Arch, P::Pacman),
            ("derivative", "suse rhel", F::Rhel, P::Dnf),
            ("derivative", "suse", F::Suse, P::Zypper),
            ("derivative", "", F::Unknown, P::Unknown),
        ] {
            assert_eq!(classify_distro_family(id, like), family);
            assert_eq!(default_package_manager(family), manager);
        }
    }
}
