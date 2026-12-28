//! Offline component inventory, not an import, driver check or install plan.
//! Open only fixed metadata paths. Never enter an environment or run its code.
use super::{
    owned_link, preparation_record, read_scoped_text, Directory, Recipe, ENVS, STACK, STORE,
};
use crate::distro_coverage::{
    THEROCK_LATEST_RELEASE, THEROCK_PREVIEW_RELEASE, THEROCK_STABLE_RELEASE,
};
use serde::Serialize;
use std::{
    fs, io,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

const MAX_DIRECTORY_ENTRIES: usize = 4096;
const MAX_METADATA: u64 = 128 * 1024;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
enum SdkSlot {
    Stable,
    Latest,
    Preview,
}
const SDK_RELEASES: [(SdkSlot, &str); 3] = [
    (SdkSlot::Stable, THEROCK_STABLE_RELEASE),
    (SdkSlot::Latest, THEROCK_LATEST_RELEASE),
    (SdkSlot::Preview, THEROCK_PREVIEW_RELEASE),
];
const SDK_PACKAGES: [(&str, &[&str]); 1] = [("rocm", &["rocm"])];
const PACKAGES: [(&str, &[&str]); 5] = [
    ("pytorch", &["torch"]),
    ("triton", &["triton", "pytorch-triton-rocm", "triton-rocm"]),
    ("mpi4py", &["mpi4py"]),
    ("deepspeed", &["deepspeed"]),
    (
        "onnx",
        &["onnxruntime", "onnxruntime-rocm", "onnxruntime-migraphx"],
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
enum State {
    Observed,
    NotObserved,
    Unverified,
}

#[derive(Debug, Serialize)]
struct Evidence {
    state: State,
    version: Option<String>,
}

impl Evidence {
    fn state(state: State) -> Self {
        Self {
            state,
            version: None,
        }
    }

    fn observed(version: &str) -> Self {
        Self {
            state: State::Observed,
            version: Some(version.to_owned()),
        }
    }
}

#[derive(Debug, Serialize)]
struct Package {
    id: &'static str,
    #[serde(flatten)]
    evidence: Evidence,
}

#[derive(Debug, Serialize)]
struct Environment {
    state: State,
    packages: Vec<Package>,
}

impl Environment {
    fn state(state: State) -> Self {
        Self {
            state,
            packages: Vec::new(),
        }
    }
}

#[derive(Debug, Serialize)]
struct UserSpaceSdk {
    slot: SdkSlot,
    release: &'static str,
    #[serde(flatten)]
    evidence: Evidence,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CoreInventory {
    rocm_default: Evidence,
    rocm_pinned: Evidence,
    rocm_user_space: [UserSpaceSdk; SDK_RELEASES.len()],
    managed_default: Environment,
    desktop_workspace: Environment,
    mpi_workspace: Environment,
    framework_review: Option<crate::catalog::core_framework::CoreFrameworkReview>,
}

/// Scope matches the canonical CLI global and the app's named workspace.
/// Unknown, unlisted and unreadable environments aren't reported absent.
pub fn scan_core_components(home: &Path) -> CoreInventory {
    let (managed_default, desktop_workspace, mpi_workspace, rocm_user_space) =
        python_environments_for_all(home);
    let opt = Path::new("/opt");
    let (rocm_default, rocm_pinned) = match Directory::open_as(opt, opt.to_owned(), 0) {
        Ok(dir) => (rocm(&dir, "rocm", true), rocm(&dir, "rocm-7.2.1", false)),
        Err(e) => (
            Evidence::state(error_state(&e)),
            Evidence::state(error_state(&e)),
        ),
    };
    CoreInventory {
        rocm_default,
        rocm_pinned,
        rocm_user_space,
        managed_default,
        desktop_workspace,
        mpi_workspace,
        framework_review: crate::catalog::core_framework::framework_review(crate::Host::Linux),
    }
}

fn error_state(error: &io::Error) -> State {
    if error.kind() == io::ErrorKind::NotFound {
        State::NotObserved
    } else {
        State::Unverified
    }
}

#[cfg(test)]
fn python_environments(home: &Path) -> (Environment, Environment) {
    let (global, workspace, _, _) = python_environments_for_all(home);
    (global, workspace)
}

type LocalInventory = (
    Environment,
    Environment,
    Environment,
    [UserSpaceSdk; SDK_RELEASES.len()],
);

fn python_environments_for_all(home: &Path) -> LocalInventory {
    let Ok(home) = Directory::open(home, home.to_owned()) else {
        return empty_local_inventory(State::Unverified);
    };
    let stack = match home.open_child(STACK) {
        Ok(stack) => stack,
        Err(e) => return empty_local_inventory(error_state(&e)),
    };
    let global = read_env(stack.open_child("global"));
    let inspect = |recipe: Recipe| match stack.open_child(ENVS) {
        Ok(envs) => {
            let result = match envs.open_child(recipe.name()) {
                Ok(dir) => read_env(Ok(dir)),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    Environment::state(State::NotObserved)
                }
                Err(_) => read_owned_workspace(&stack, &envs, recipe)
                    .unwrap_or_else(|| Environment::state(State::Unverified)),
            };
            if envs.check().is_err() {
                Environment::state(State::Unverified)
            } else {
                result
            }
        }
        Err(e) => Environment::state(error_state(&e)),
    };
    let workspace = inspect(Recipe::Workspace);
    let mpi = inspect(Recipe::Mpi4py);
    let sdk = scan_user_space_sdk(&stack);
    if home.check().is_err() || stack.check().is_err() {
        empty_local_inventory(State::Unverified)
    } else {
        (global, workspace, mpi, sdk)
    }
}

fn sdk_rows(state: State) -> [UserSpaceSdk; SDK_RELEASES.len()] {
    SDK_RELEASES.map(|(slot, release)| UserSpaceSdk {
        slot,
        release,
        evidence: Evidence::state(state),
    })
}

// The existing CLI's exact per-release SDK venv layout. No directory
// search under ~/.mlstack/rocm, no interpreter or environment code, no
// use of user-supplied paths or discovery of unlisted releases.
fn scan_user_space_sdk(stack: &Directory) -> [UserSpaceSdk; SDK_RELEASES.len()] {
    let sdk = match stack.open_child("rocm") {
        Ok(sdk) => sdk,
        Err(error) => return sdk_rows(error_state(&error)),
    };
    let rows = SDK_RELEASES.map(|(slot, release)| {
        let evidence = match sdk.open_child(release) {
            Ok(env) => match scan_package_records(&env, &SDK_PACKAGES) {
                // Report the distribution's actual record separately from
                // its directory label. Local build suffixes and a different
                // recorded version never prove the named release or ABI.
                Ok(mut records) => records.remove(0).evidence,
                Err(_) => Evidence::state(State::Unverified),
            },
            Err(error) => Evidence::state(error_state(&error)),
        };
        UserSpaceSdk {
            slot,
            release,
            evidence,
        }
    });
    if sdk.check().is_err() {
        sdk_rows(State::Unverified)
    } else {
        rows
    }
}

fn empty_local_inventory(state: State) -> LocalInventory {
    (
        Environment::state(state),
        Environment::state(state),
        Environment::state(state),
        sdk_rows(state),
    )
}

fn read_owned_workspace(
    stack: &Directory,
    envs: &Directory,
    recipe: Recipe,
) -> Option<Environment> {
    let (link, name) = owned_link(envs, recipe)?;
    let store = stack.open_child(STORE).ok()?;
    let dir = store.open_child(&name).ok()?;
    if !preparation_record(&dir, recipe).1 {
        return None;
    }
    let result = read_env(Ok(dir));
    (store.check().is_ok() && fs::read_link(envs.names(recipe.name())).ok().as_ref() == Some(&link))
        .then_some(result)
}

fn read_env(dir: io::Result<Directory>) -> Environment {
    let env = match dir {
        Ok(dir) => dir,
        Err(e) => return Environment::state(error_state(&e)),
    };
    scan_package_records(&env, &PACKAGES)
        .map(|packages| Environment {
            state: State::Observed,
            packages,
        })
        .unwrap_or_else(|_| Environment::state(State::Unverified))
}

fn scan_package_records<const N: usize>(
    env: &Directory,
    packages: &[(&'static str, &[&str]); N],
) -> io::Result<Vec<Package>> {
    let owner = env.file.metadata()?.uid();
    let cfg = read_scoped_text(env, "pyvenv.cfg", owner, 0o022, 8192, false)?;
    let minor = python_minor(&cfg).ok_or(io::ErrorKind::InvalidData)?;
    let lib = env.open_child("lib")?;
    let version = lib.open_child(&format!("python3.{minor}"))?;
    let sites = version.open_child("site-packages")?;
    let mut rows: [Option<Evidence>; N] = std::array::from_fn(|_| None);
    for (i, entry) in fs::read_dir(sites.names(""))?.enumerate() {
        if i >= MAX_DIRECTORY_ENTRIES {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let entry = entry?;
        let name = entry.file_name();
        let Some((name, distribution, version)) = name.to_str().and_then(|name| {
            let (distribution, version) = name.strip_suffix(".dist-info")?.rsplit_once('-')?;
            Some((name, distribution, version))
        }) else {
            continue;
        };
        let normalized = distribution_key(distribution);
        let Some(idx) = packages
            .iter()
            .position(|(_, aliases)| aliases.contains(&normalized.as_str()))
        else {
            continue;
        };
        // Multiple records are ambiguous even if one looks valid. No arbitrary
        // choice between e.g. CPU and MIGraphX distributions of ONNX Runtime.
        let evidence = if rows[idx].is_some() {
            Evidence::state(State::Unverified)
        } else {
            let found = sites.open_child(name).ok().and_then(|record| {
                let text = read_scoped_text(&record, "METADATA", owner, 0o022, MAX_METADATA, false)
                    .ok()?;
                let matching = metadata_version(&text, &normalized, version)?;
                record.check().ok()?;
                Some(Evidence::observed(matching))
            });
            found.unwrap_or_else(|| Evidence::state(State::Unverified))
        };
        rows[idx] = Some(evidence);
    }
    // A path replaced during the bounded walk is not current evidence.
    for dir in [env, &lib, &version, &sites] {
        dir.check().map_err(|_| io::ErrorKind::InvalidData)?;
    }
    Ok(packages
        .iter()
        .zip(rows)
        .map(|((id, _), row)| Package {
            id,
            evidence: row.unwrap_or_else(|| Evidence::state(State::NotObserved)),
        })
        .collect())
}

fn python_minor(config: &str) -> Option<u8> {
    // CPython venv emits "version"; uv emits "version_info". Require
    // consistent CPython 3.x layout; no path from the configuration is used.
    let mut detected = None;
    for line in config.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("implementation")
            && !value.trim().eq_ignore_ascii_case("cpython")
        {
            return None;
        }
        if !matches!(key.trim(), "version" | "version_info") {
            continue;
        }
        let mut parts = value.trim().split('.');
        if parts.next()? != "3" {
            return None;
        }
        let minor = parts.next()?.parse::<u8>().ok()?;
        if !(8..=30).contains(&minor) || detected.is_some_and(|seen| seen != minor) {
            return None;
        }
        detected = Some(minor);
    }
    detected
}

fn distribution_key(name: &str) -> String {
    let mut key = String::with_capacity(name.len());
    for byte in name.bytes() {
        if matches!(byte, b'-' | b'_' | b'.') {
            if !key.ends_with('-') {
                key.push('-');
            }
        } else if byte.is_ascii_alphanumeric() {
            key.push(char::from(byte.to_ascii_lowercase()));
        } else {
            return String::new();
        }
    }
    key
}

// Only package-name and version headers are ever returned to the scanner;
// descriptions, URLs, paths and installer command history are not exposed.
fn metadata_version<'a>(text: &'a str, distribution: &str, filename: &str) -> Option<&'a str> {
    let (mut name, mut version) = (None, None);
    for line in text.lines().take_while(|line| !line.is_empty()) {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        if key.eq_ignore_ascii_case("name") && name.replace(value).is_some() {
            return None;
        }
        if key.eq_ignore_ascii_case("version") && version.replace(value).is_some() {
            return None;
        }
    }
    let value = version?;
    (distribution_key(name?) == distribution
        && value.eq_ignore_ascii_case(filename)
        && version_text(value))
    .then_some(value)
}

fn version_text(value: &str) -> bool {
    (1..=64).contains(&value.len())
        && value.as_bytes()[0].is_ascii_digit()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".+_-!".contains(&b))
}

fn system_child(parent: &Directory, name: &str) -> io::Result<Directory> {
    Directory::open_as(&parent.names(name), parent.path.join(name), 0)
}

fn rocm_alias(link: &Path) -> Option<&str> {
    let name = link.file_name()?.to_str()?;
    let version = name.strip_prefix("rocm-")?;
    if version_text(version) && (link == Path::new(name) || link == Path::new("/opt").join(name)) {
        Some(name)
    } else {
        None
    }
}

fn rocm(opt: &Directory, name: &str, allow_alias: bool) -> Evidence {
    let (dir, link): (Directory, Option<PathBuf>) = match system_child(opt, name) {
        Ok(dir) => (dir, None),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Evidence::state(State::NotObserved)
        }
        Err(_) if allow_alias => {
            let result = fs::symlink_metadata(opt.names(name))
                .ok()
                .filter(|meta| meta.is_symlink() && meta.uid() == 0)
                .and_then(|_| fs::read_link(opt.names(name)).ok())
                .and_then(|link| {
                    let child = rocm_alias(&link)?;
                    Some((system_child(opt, child).ok()?, Some(link)))
                });
            let Some(result) = result else {
                return Evidence::state(State::Unverified);
            };
            result
        }
        Err(_) => return Evidence::state(State::Unverified),
    };
    let observed = system_child(&dir, ".info")
        .and_then(|info| read_scoped_text(&info, "version", 0, 0o022, 1024, false))
        .ok()
        .filter(|_| {
            link.as_ref()
                .is_none_or(|target| fs::read_link(opt.names(name)).ok().as_ref() == Some(target))
        })
        .filter(|_| {
            Directory::open_as(&dir.path, dir.path.clone(), 0)
                .is_ok_and(|now| now.identity == dir.identity)
        });
    match observed
        .as_deref()
        .map(str::trim)
        .filter(|v| version_text(v))
    {
        Some(version) => Evidence::observed(version),
        None => Evidence::state(State::Unverified),
    }
}

#[cfg(test)]
mod tests;
