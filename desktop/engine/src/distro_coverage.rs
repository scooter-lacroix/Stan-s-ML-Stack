//! Pure descriptive adapter for already-observed Linux distribution facts.
//!
//! This is groundwork for future native component preparation. The inferred
//! manager is not observed availability, and the CLI's source-directory hint
//! does not qualify any Desktop recipe, OS, package, runtime or device. No
//! host read, process, IPC command or installer is added here.
use crate::distro_classification::{
    classify_distro_family, default_package_manager, therock_repository_directory,
};
pub use crate::distro_classification::{DistroFamily, PackageManager, TheRockRepositoryDirectory};
/// CLI release labels for fixed metadata locations, not a Desktop recipe or
/// runtime compatibility claim. Exposed on every target as descriptive facts.
pub use crate::distro_classification::{
    THEROCK_LATEST_RELEASE, THEROCK_PREVIEW_RELEASE, THEROCK_STABLE_RELEASE,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DistroCoverage {
    pub family: DistroFamily,
    pub inferred_manager: PackageManager,
    pub cli_therock_repository_hint: Option<TheRockRepositoryDirectory>,
}

/// Apply the canonical CLI mapping to supplied observed facts. No implicit
/// MLSTACK_PKG_MANAGER override in Desktop, and no inferred manager or repo
/// hint may be used as permission to execute. Unknown identity is not a
/// statement about package availability or unsupported hardware.
pub fn classify_observed(
    id: &str,
    id_like: &str,
    version: &str,
    codename: &str,
) -> Option<DistroCoverage> {
    // Bound the descriptive inputs; the existing CLI observer is unchanged.
    if id.is_empty()
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        || [id, id_like, version, codename]
            .iter()
            .any(|value| value.len() > 1024 || value.chars().any(char::is_control))
    {
        return None;
    }
    let id = id.to_ascii_lowercase();
    let family = classify_distro_family(&id, id_like);
    let inferred_manager = default_package_manager(family);
    Some(DistroCoverage {
        family,
        inferred_manager,
        cli_therock_repository_hint: therock_repository_directory(
            inferred_manager,
            &id,
            version,
            codename,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_existing_cli_source_mapping_not_native_support() {
        use DistroFamily as F;
        use PackageManager as P;
        use TheRockRepositoryDirectory as R;
        for (id, like, version, codename, family, manager, expected) in [
            (
                "ubuntu",
                "debian",
                "22.04",
                "jammy",
                F::Debian,
                P::Apt,
                Some(R::Ubuntu2204),
            ),
            (
                "ubuntu",
                "debian",
                "24.04",
                "noble",
                F::Debian,
                P::Apt,
                Some(R::Ubuntu2404),
            ),
            (
                "ubuntu",
                "debian",
                "26.04",
                "",
                F::Debian,
                P::Apt,
                Some(R::Ubuntu2604),
            ),
            (
                "debian",
                "",
                "12.9",
                "bookworm",
                F::Debian,
                P::Apt,
                Some(R::Debian12),
            ),
            (
                "debian",
                "",
                "13",
                "trixie",
                F::Debian,
                P::Apt,
                Some(R::Debian13),
            ),
            (
                "linuxmint",
                "ubuntu debian",
                "22",
                "noble",
                F::Debian,
                P::Apt,
                Some(R::Ubuntu2404),
            ),
            (
                "pop",
                "ubuntu debian",
                "22.04",
                "jammy",
                F::Debian,
                P::Apt,
                Some(R::Ubuntu2204),
            ),
            ("debian", "", "11", "noble", F::Debian, P::Apt, None),
            ("arch", "", "rolling", "", F::Arch, P::Pacman, None),
            ("cachyos", "arch", "rolling", "", F::Arch, P::Pacman, None),
            ("manjaro", "arch", "rolling", "", F::Arch, P::Pacman, None),
            ("fedora", "", "43", "", F::Rhel, P::Dnf, None),
            ("rhel", "fedora", "8.9", "", F::Rhel, P::Dnf, Some(R::Rhel8)),
            (
                "rocky",
                "rhel fedora",
                "9.5",
                "",
                F::Rhel,
                P::Dnf,
                Some(R::Rhel9),
            ),
            (
                "almalinux",
                "rhel",
                "10",
                "",
                F::Rhel,
                P::Dnf,
                Some(R::Rhel10),
            ),
            (
                "opensuse-leap",
                "suse",
                "15.6",
                "",
                F::Suse,
                P::Zypper,
                Some(R::Sles15),
            ),
            (
                "sles",
                "suse",
                "16",
                "",
                F::Suse,
                P::Zypper,
                Some(R::Sles16),
            ),
            (
                "opensuse-tumbleweed",
                "suse",
                "rolling",
                "",
                F::Suse,
                P::Zypper,
                None,
            ),
            ("alpine", "", "3.26", "", F::Unknown, P::Unknown, None),
            ("derived", "arch", "rolling", "", F::Arch, P::Pacman, None),
            (
                "DEBIAN",
                "",
                "13",
                "trixie",
                F::Debian,
                P::Apt,
                Some(R::Debian13),
            ),
        ] {
            assert_eq!(
                classify_observed(id, like, version, codename),
                Some(DistroCoverage {
                    family,
                    inferred_manager: manager,
                    cli_therock_repository_hint: expected
                }),
                "{id} {version}"
            );
            if let Some(directory) = expected {
                assert!(!directory.as_str().is_empty());
            }
        }
    }
    #[test]
    fn invalid_observed_facts_are_not_a_mapping() {
        for (id, like, version, codename) in [
            ("", "arch", "rolling", ""),
            ("../ubuntu", "", "24.04", "noble"),
            (" Ubuntu", "", "24.04", "noble"),
            ("ubuntu", "debian\n", "24.04", "noble"),
            ("ubuntu", "", "24.04\0", "noble"),
            ("ubuntu", "", "24.04", "noble\n"),
        ] {
            assert_eq!(classify_observed(id, like, version, codename), None);
        }
        assert_eq!(
            classify_observed("ubuntu", "", "24.04", &"x".repeat(1025)),
            None
        );
    }
}
