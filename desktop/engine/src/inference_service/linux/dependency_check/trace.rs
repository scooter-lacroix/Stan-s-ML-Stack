//! Candidate exact-owner glibc --list interpretation, no I/O or process creation.
//! This is deliberately not a launch receipt. Integration must authorize every
//! mapped backing file using the original relationship to the loader aliases.
use super::RocmDependency;
use std::{collections::HashSet, path::Path};

const OWNER: &[&str] = &[
    "libllama-server-impl.so",
    "libllama-common.so.0",
    "libmtmd.so.0",
    "libllama.so.0",
    "libggml.so.0",
    "libggml-base.so.0",
    "libggml-hip.so.0",
    "libggml-cpu.so.0",
    "libggml-rpc.so.0",
];
pub(super) const ROCM: &[(&str, RocmDependency)] = &[
    ("libhipblas.so.3", RocmDependency::Hipblas),
    ("librocblas.so.5", RocmDependency::Rocblas),
    ("libamdhip64.so.7", RocmDependency::Amdhip64),
    ("librocsolver.so.0", RocmDependency::Rocsolver),
    ("libhipblaslt.so.1", RocmDependency::Hipblaslt),
    (
        "librocprofiler-register.so.0",
        RocmDependency::RocprofilerRegister,
    ),
    ("libhsa-runtime64.so.1", RocmDependency::HsaRuntime64),
    ("libroctx64.so.4", RocmDependency::Roctx64),
    ("librocroller.so.1", RocmDependency::Rocroller),
    ("libamd_comgr.so.3", RocmDependency::AmdComgr),
];

fn amd(name: &str) -> Option<RocmDependency> {
    ROCM.iter()
        .find_map(|&(soname, kind)| (name == soname).then_some(kind))
}

const CORE: &[&str] = &[
    "libc.so.6",
    "libstdc++.so.6",
    "libssl.so.3",
    "libcrypto.so.3",
];
pub(crate) const INTERPRETER: &str = "/lib64/ld-linux-x86-64.so.2";
pub(crate) const MAX_TRACE: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Health {
    ResolvedAtCheck,
    KnownRocmDependencyMissing(RocmDependency),
    AbiVersionRejected,
    Unverified,
}

/// Authorization applies to the *actual mapped identity*, not just the name.
/// System includes distro-specific system dependencies, including interpreter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    OwnedAlias,
    ApprovedRocm,
    System,
}

fn is_soname(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_+.-".contains(&b))
}

fn is_usable_path(path: &str) -> bool {
    path.starts_with('/') && path.len() <= 4096 && !path.bytes().any(|b| b.is_ascii_control())
}

fn row(line: &str) -> Option<&str> {
    let (item, address) = line.trim().rsplit_once(" (0x")?;
    let address = address.strip_suffix(')')?;
    (!item.is_empty()
        && !address.is_empty()
        && address.len() <= 16
        && address.bytes().all(|c| c.is_ascii_hexdigit()))
    .then_some(item)
}

fn failure(stdout: &str, stderr: &str, executable: &str) -> Health {
    let mut lines = stderr.lines();
    let Some(first) = lines.next() else {
        return Health::Unverified;
    };
    if lines.next().is_some() {
        return Health::Unverified;
    }
    let Some(after_exe) = first
        .strip_prefix(executable)
        .and_then(|rest| rest.strip_prefix(": "))
    else {
        return Health::Unverified;
    };
    if stdout.is_empty() {
        if let Some(name) = after_exe
            .strip_prefix("error while loading shared libraries: ")
            .and_then(|tail| {
                tail.strip_suffix(": cannot open shared object file: No such file or directory")
            })
        {
            if let Some(kind) = amd(name) {
                return Health::KnownRocmDependencyMissing(kind);
            }
        }
    }
    // A version rejection is diagnostic only. --list may print partial maps
    // even when version resolution exits nonzero; never authorize that output.
    if let Some((provider, tail)) = after_exe.split_once(": version `") {
        if let Some((version, requestor)) = tail.split_once("' not found (required by ") {
            if is_usable_path(provider)
                && is_soname(version)
                && requestor.strip_suffix(')').is_some_and(is_usable_path)
            {
                return Health::AbiVersionRejected;
            }
        }
    }
    Health::Unverified
}

pub(crate) fn interpret(
    status: Option<i32>,
    stdout: &[u8],
    stderr: &[u8],
    executable: &str,
    mut authorize: impl FnMut(Source, &str, &Path) -> bool,
) -> Health {
    if stdout.len() > MAX_TRACE || stderr.len() > MAX_TRACE || !is_usable_path(executable) {
        return Health::Unverified;
    }
    let (Ok(stdout), Ok(stderr)) = (str::from_utf8(stdout), str::from_utf8(stderr)) else {
        return Health::Unverified;
    };
    if status != Some(0) {
        return match status {
            Some(1 | 127) => failure(stdout, stderr, executable),
            _ => Health::Unverified,
        };
    }
    if !stderr.is_empty() || !stdout.ends_with('\n') {
        return Health::Unverified;
    }
    let mut seen = HashSet::new();
    for line in stdout.lines() {
        let Some(item) = row(line) else {
            return Health::Unverified;
        };
        if item == "linux-vdso.so.1" {
            if !seen.insert(item) {
                return Health::Unverified;
            }
            continue;
        }
        let (name, path, source) = match item.split_once(" => ") {
            Some((name, path))
                if is_soname(name)
                    && !matches!(name, "linux-vdso.so.1" | "ld-linux-x86-64.so.2") =>
            {
                let group = if OWNER.contains(&name) {
                    Source::OwnedAlias
                } else if amd(name).is_some() {
                    Source::ApprovedRocm
                } else {
                    Source::System
                };
                (name, path, group)
            }
            None if item == INTERPRETER => ("ld-linux-x86-64.so.2", INTERPRETER, Source::System),
            _ => return Health::Unverified,
        };
        if !is_usable_path(path) || !seen.insert(name) || !authorize(source, name, Path::new(path))
        {
            return Health::Unverified;
        }
    }
    if seen.contains("linux-vdso.so.1")
        && seen.contains("ld-linux-x86-64.so.2")
        && OWNER
            .iter()
            .chain(CORE)
            .copied()
            .chain(ROCM.iter().map(|&(name, _)| name))
            .all(|name| seen.contains(name))
    {
        Health::ResolvedAtCheck
    } else {
        Health::Unverified
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const EXE: &str = "/private/bin/llama-server";

    fn trace() -> String {
        let mut rows =
            String::from("  linux-vdso.so.1 (0x00)\n  /lib64/ld-linux-x86-64.so.2 (0x01)\n");
        for (names, directory) in [(OWNER, "/private/lib/"), (CORE, "/lib/x86_64-linux-gnu/")] {
            for name in names {
                rows.push_str(&format!("   {name} => {directory}{name} (0x020F1)\n"));
            }
        }
        for &(name, _) in ROCM {
            rows.push_str(&format!(
                "   {name} => /opt/rocm-7.2.1/lib/{name} (0x020F1)\n"
            ));
        }
        rows
    }

    fn check(status: Option<i32>, stdout: &str, stderr: &str) -> Health {
        interpret(
            status,
            stdout.as_bytes(),
            stderr.as_bytes(),
            EXE,
            |kind, name, path| {
                let prefix = match kind {
                    Source::OwnedAlias => "/private/lib/",
                    Source::ApprovedRocm => "/opt/rocm-7.2.1/lib/",
                    Source::System if path == Path::new(INTERPRETER) => return true,
                    Source::System => "/lib/x86_64-linux-gnu/",
                };
                path == Path::new(prefix).join(name)
            },
        )
    }

    #[test]
    fn complete_checked_mapping_only() {
        assert_eq!(check(Some(0), &trace(), ""), Health::ResolvedAtCheck);
    }

    #[test]
    fn missing_transitive_even_if_direct_present_is_not_ready() {
        let s = trace().replace(
            "   libamd_comgr.so.3 => /opt/rocm-7.2.1/lib/libamd_comgr.so.3 (0x020F1)\n",
            "",
        );
        assert_eq!(check(Some(0), &s, ""), Health::Unverified);
    }

    #[test]
    fn malformed_trailing_clipping_and_relative_mapping_are_not_ready() {
        for s in [
            trace() + " invalid",
            trace().replace(" (0x020F1)", " (0x020F"),
            trace().replace("/opt/rocm-7.2.1/lib/libhipblas.so.3", "./libhipblas.so.3"),
            trace().replace("/opt/rocm-7.2.1/lib/libhipblas.so.3", "not found"),
            "x".repeat(MAX_TRACE + 1),
        ] {
            assert_eq!(check(Some(0), &s, ""), Health::Unverified);
        }
    }

    #[test]
    fn nonqualified_gpu_provider_and_substitute_owner_alias_not_ready() {
        for s in [
            trace().replace("/opt/rocm-7.2.1/", "/opt/rocm-7.1.0/"),
            trace().replace("/private/lib/", "/home/other/lib/"),
        ] {
            assert_eq!(check(Some(0), &s, ""), Health::Unverified);
        }
    }

    #[test]
    fn distinct_inode_rejected_even_with_valid_name() {
        assert_eq!(
            interpret(
                Some(0),
                trace().as_bytes(),
                b"",
                EXE,
                |source, name, _| source != Source::OwnedAlias || name != "libggml.so.0"
            ),
            Health::Unverified
        );
    }

    #[test]
    fn duplicates_unknown_mapped_path_and_stdout_warning_are_not_ready() {
        for s in [
            trace() + "libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x02)\n",
            trace() + "arbitrary.so => /tmp/foreign/arbitrary.so (0x02)\n",
            trace() + "warning (0x02)\n",
        ] {
            assert_eq!(check(Some(0), &s, ""), Health::Unverified);
        }
    }

    #[test]
    fn exact_missing_dependency_diagnostic_never_implies_whole_closure() {
        let known = format!(
            "{EXE}: error while loading shared libraries: libhipblas.so.3: cannot open shared object file: No such file or directory\n"
        );
        assert_eq!(
            check(Some(127), "", &known),
            Health::KnownRocmDependencyMissing(RocmDependency::Hipblas)
        );
        assert_eq!(
            check(
                Some(127),
                "",
                &known.replace("libhipblas.so.3", "libamd_comgr.so.3")
            ),
            Health::KnownRocmDependencyMissing(RocmDependency::AmdComgr)
        );
        assert_eq!(
            check(
                Some(127),
                "",
                &known.replace("libhipblas.so.3", "arbitrary.so")
            ),
            Health::Unverified
        );
        assert_eq!(
            check(
                Some(127),
                "",
                &known.replace("No such file or directory", "Permission denied")
            ),
            Health::Unverified
        );
        assert_eq!(check(Some(127), "previous\n", &known), Health::Unverified);
        assert_eq!(check(Some(0), &trace(), &known), Health::Unverified);
        assert_eq!(
            check(Some(127), "", &(known + "late warning\n")),
            Health::Unverified
        );
    }

    #[test]
    fn symbol_version_failure_is_not_a_missing_file_nor_ready() {
        let stderr = format!(
            "{EXE}: /lib/libc.so.6: version `GLIBC_2.38' not found (required by /private/lib/libggml-hip.so.0)\n"
        );
        assert_eq!(
            check(Some(1), &trace(), &stderr),
            Health::AbiVersionRejected
        );
        assert_eq!(check(None, &trace(), &stderr), Health::Unverified);
    }

    #[test]
    fn no_positive_after_interruption_or_replacement_result_loss() {
        assert_eq!(check(None, &trace(), ""), Health::Unverified);
        assert_eq!(check(Some(137), &trace(), ""), Health::Unverified);
        assert_eq!(check(Some(0), "", ""), Health::Unverified);
        assert_eq!(
            interpret(Some(0), b"\xff", b"", EXE, |_, _, _| true),
            Health::Unverified
        );
    }
}
