//! Evidence-only review of separately selected AMD PyTorch generations.
//! These are not install recipes. Never turn a publisher index listing into
//! download permission, a runtime/driver verdict, or a change to the CLI pin.
use serde::Serialize;

use crate::Host;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
enum VendorSupport {
    ArchitectureListed,
    OutsideWindowsFrameworkTable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
enum Admission {
    UnsealedWheelhouse,
    VendorFrameworkMismatch,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct Candidate {
    id: String,
    gpu_arch: &'static str,
    python_abi: &'static str,
    rocm: &'static str,
    torch: &'static str,
    torchvision: &'static str,
    torchaudio: &'static str,
    vendor_support: VendorSupport,
    admission: Admission,
    artifact_names: Vec<String>,
    // A listing alone does not establish an immutable package identity.
    // Do not advertise these partial sets as complete wheel closures.
    artifact_evidence: &'static str,
    install_available: bool,
    runtime_verified: bool,
    hardware_verified: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreFrameworkReview {
    schema: u8,
    platform: &'static str,
    reviewed_on: &'static str,
    catalog_rocm: &'static str,
    catalog_torch: &'static str,
    catalog_triton: &'static str,
    observed_index: &'static str,
    vendor_framework_table: &'static str,
    vendor_setup_guide: &'static str,
    selector_source: &'static str,
    candidates: Vec<Candidate>,
}

// Source snapshots and exact package index names are recorded in
// desktop/packaging/components-qualification-matrix.md. Only these two
// architectures and the local Python ABIs below were inspected; other
// architectures are unreviewed, not refused by a hardware support verdict.
fn candidate(platform: Host, gpu: &'static str, abi: &'static str) -> Candidate {
    let linux = platform == Host::Linux;
    let (host, tag, rocm, torch, vision, audio) = if linux {
        (
            "linux",
            "linux_x86_64",
            "7.14.1",
            "2.12.0",
            "0.27.0",
            "2.11.0",
        )
    } else {
        (
            "windows",
            "win_amd64",
            "10.2.0",
            "2.15.0",
            "0.29.2",
            "2.11.1",
        )
    };
    let abi_tag = format!("{abi}-{abi}");
    // AMD's 10.2 vision and audio distributions (including its vision
    // device overlay) use py3-none-win_amd64, not a fictitious cp313 wheel.
    let vision_tag = if linux { abi_tag.as_str() } else { "py3-none" };
    let wheel = |name: &str, version: &str, python: &str| {
        format!("{name}-{version}+rocm{rocm}-{python}-{tag}.whl")
    };
    let vendor_support = if !linux && gpu == "gfx1030" {
        // Published gfx1030 overlays are not an AMD Windows PyTorch
        // framework-table entry. No RDNA2 blanket support or install offer.
        VendorSupport::OutsideWindowsFrameworkTable
    } else {
        VendorSupport::ArchitectureListed
    };
    Candidate {
        id: format!("{host}-{gpu}-{abi}"),
        gpu_arch: gpu,
        python_abi: abi,
        rocm,
        torch,
        torchvision: vision,
        torchaudio: audio,
        admission: if vendor_support == VendorSupport::ArchitectureListed {
            Admission::UnsealedWheelhouse
        } else {
            Admission::VendorFrameworkMismatch
        },
        vendor_support,
        artifact_names: vec![
            wheel("torch", torch, &abi_tag),
            wheel("torchvision", vision, vision_tag),
            wheel("torchaudio", audio, vision_tag),
            wheel(&format!("amd_torch_device_{gpu}"), torch, &abi_tag),
            wheel(&format!("amd_torchvision_device_{gpu}"), vision, vision_tag),
        ],
        artifact_evidence: "listedUnsealed",
        install_available: false,
        runtime_verified: false,
        hardware_verified: false,
    }
}

/// A reviewed alternative must not silently redefine the bundled CLI pin.
/// If that pin changes, do not reuse the present review as current evidence.
pub fn framework_review(platform: Host) -> Option<CoreFrameworkReview> {
    let catalog = super::catalog().ok()?;
    let version = |id: &str| {
        catalog
            .iter()
            .find(|component| component.id == id)
            .map(|component| component.version.as_str())
    };
    if version("rocm") != Some("7.14.1")
        || version("pytorch") != Some("2.13.0")
        || version("triton") != Some("3.7.0")
    {
        return None;
    }
    let (host, index, table, selector, abis): (_, _, _, _, &[&'static str]) = match platform {
        Host::Linux => (
            "linux",
            "https://repo.amd.com/rocm/whl-multi-arch/",
            "https://rocm.docs.amd.com/en/docs-7.14.1/about/release-notes.html#ai-ecosystem-support",
            "rocm-7.14.1.tar.gz",
            &["cp312", "cp313"],
        ),
        Host::Windows => (
            "windows",
            "https://stable.repo.amd.com/rocm/pytorch/whl-next/",
            "https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html#ai-ecosystem-support",
            "rocm-10.2.0.tar.gz",
            &["cp313"],
        ),
        Host::Flatpak => return None,
    };
    let mut candidates = Vec::new();
    for gpu in ["gfx1100", "gfx1030"] {
        for &abi in abis {
            candidates.push(candidate(platform, gpu, abi));
        }
    }
    Some(CoreFrameworkReview {
        schema: 1,
        platform: host,
        reviewed_on: "2026-12-27",
        catalog_rocm: "7.14.1",
        catalog_torch: "2.13.0",
        catalog_triton: "3.7.0",
        observed_index: index,
        vendor_framework_table: table,
        vendor_setup_guide: "https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html",
        selector_source: selector,
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_linux_routes_are_explicit_but_cannot_install() {
        let r = framework_review(Host::Linux).unwrap();
        assert_eq!(r.candidates.len(), 4);
        for c in &r.candidates {
            assert_eq!(c.rocm, "7.14.1");
            assert_eq!(
                (c.torch, c.torchvision, c.torchaudio),
                ("2.12.0", "0.27.0", "2.11.0")
            );
            assert_eq!(c.vendor_support, VendorSupport::ArchitectureListed);
            assert_eq!(c.admission, Admission::UnsealedWheelhouse);
            assert_eq!(c.artifact_names.len(), 5);
            assert!(c.artifact_names.iter().all(|f| f.ends_with(&format!(
                "-{}-{}-linux_x86_64.whl",
                c.python_abi, c.python_abi
            ))));
            assert!(c.artifact_names[3].contains(c.gpu_arch));
            assert!(c.artifact_names[4].contains(c.gpu_arch));
            assert!(!c.install_available && !c.runtime_verified && !c.hardware_verified);
        }
        let wire = serde_json::to_value(r).unwrap();
        assert_eq!(wire["catalogTorch"], "2.13.0");
        assert_eq!(wire["catalogTriton"], "3.7.0");
        assert_eq!(
            wire["candidates"][0]["artifactNames"][0],
            "torch-2.12.0+rocm7.14.1-cp312-cp312-linux_x86_64.whl"
        );
        assert_eq!(
            wire["candidates"][3]["artifactNames"][4],
            "amd_torchvision_device_gfx1030-0.27.0+rocm7.14.1-cp313-cp313-linux_x86_64.whl"
        );
    }

    #[test]
    fn windows_artifact_is_not_framework_support_or_runtime_readiness() {
        let r = framework_review(Host::Windows).unwrap();
        assert_eq!(r.candidates.len(), 2);
        let listed = &r.candidates[0];
        let omitted = &r.candidates[1];
        assert_eq!(listed.gpu_arch, "gfx1100");
        assert_eq!(listed.vendor_support, VendorSupport::ArchitectureListed);
        assert_eq!(listed.admission, Admission::UnsealedWheelhouse);
        assert_eq!(omitted.gpu_arch, "gfx1030");
        assert_eq!(
            omitted.vendor_support,
            VendorSupport::OutsideWindowsFrameworkTable
        );
        assert_eq!(omitted.admission, Admission::VendorFrameworkMismatch);
        for c in &r.candidates {
            assert_eq!(
                (c.rocm, c.torch, c.torchvision, c.torchaudio),
                ("10.2.0", "2.15.0", "0.29.2", "2.11.1")
            );
            assert_eq!(c.python_abi, "cp313");
            assert_eq!(
                c.artifact_names[0],
                "torch-2.15.0+rocm10.2.0-cp313-cp313-win_amd64.whl"
            );
            assert_eq!(
                c.artifact_names[1],
                "torchvision-0.29.2+rocm10.2.0-py3-none-win_amd64.whl"
            );
            assert_eq!(
                c.artifact_names[2],
                "torchaudio-2.11.1+rocm10.2.0-py3-none-win_amd64.whl"
            );
            assert!(
                c.artifact_names[3].contains(c.gpu_arch)
                    && c.artifact_names[4].contains(c.gpu_arch)
            );
            assert!(!c.install_available && !c.runtime_verified && !c.hardware_verified);
        }
    }
}
