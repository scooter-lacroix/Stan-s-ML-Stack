//! Read-only preparation for the pinned owner Rusty Llama native ABI.
//! No package installation, privileged helper, renderer-provided paths or service start.
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Read},
    os::unix::fs::MetadataExt,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
mod broker_catalog;
mod install_contract;
pub use broker_catalog::BrokerCatalog;
#[cfg(test)]
pub(crate) use install_contract::acquisition_fixture_plan;
mod probe;
pub use install_contract::{
    AdmittedBodySet, BodyWitness, CommitGate, ConstraintError, ExpectedInstallPlan, HeldBody,
    HeldBodySet, InstallPreparation, ProtocolError, ProtocolSignal, ReviewFrameDecoder,
    StopDisposition, MAX_REVIEW_BYTES,
};

const MANIFEST: &str = include_str!("../../packaging/qa/owner-cpu-manifest.json");
const MANIFEST_SHA: &str = "1a02bc5960a8074d77e2037e76888682ded942a83b801c60bdf2e67f7b921138";
const KEY_URL: &str = "https://repo.radeon.com/rocm/rocm.gpg.key";
const RELEASE_URL: &str = "https://repo.radeon.com/rocm/apt/7.2.1/dists/noble/InRelease";
const INDEX_URL: &str =
    "https://repo.radeon.com/rocm/apt/7.2.1/dists/noble/main/binary-amd64/Packages.gz";
const INDEX_PATH: &str = "main/binary-amd64/Packages.gz";
const LIBRARY_ROOT: &str = "/opt/rocm-7.2.1/lib";
const META_MAX: usize = 16 * 1024;
const INDEX_LIMIT: usize = 512 * 1024;
const DPKG_LIMIT: usize = 2 * 1024 * 1024;
const APT_LIMIT: usize = 256 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ReviewState {
    UnsupportedHost,
    HostEvidenceUnavailable,
    Canceled,
    CatalogUnavailable,
    CatalogRejected,
    InventoryUnavailable,
    ExistingConflict,
    ExistingTreeNeedsReview,
    SnapshotChanged,
    InsufficientDisk,
    ResolverUnavailable,
    LocalCatalogMismatch,
    AdditionalPackagesNeedReview,
    TransactionObserved,
    PresentNeedsLoaderCheck,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PinnedPackage {
    pub name: String,
    pub version: String,
    pub architecture: &'static str,
    pub download_bytes: u64,
    pub installed_kib: u64,
    pub sha256: String,
    pub filename: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ExistingState {
    Missing,
    ExactPackage,
    Conflict,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PackageReview {
    pub pin: PinnedPackage,
    pub existing: ExistingState,
    pub observed: Vec<ObservedPackage>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ObservedPackage {
    pub name: String,
    pub architecture: String,
    pub version: String,
    pub configured: bool,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnreviewedAddition {
    pub name: String,
    pub version: String,
    pub architecture: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Review {
    pub state: ReviewState,
    pub scope: &'static str,
    pub owner_manifest_sha256: &'static str,
    pub required_library_root: &'static str,
    pub signed_catalog_verified: bool,
    pub native_resolver_observed: bool,
    /// Fixed at false: this slice never authorizes an actual transaction.
    pub installation_authorized: bool,
    pub packages: Vec<PackageReview>,
    pub legacy_packages_needing_review: Vec<ObservedPackage>,
    pub proposed_amd_download_bytes: u64,
    pub proposed_amd_installed_kib: u64,
    pub additional_packages_needing_review: Vec<UnreviewedAddition>,
    pub target_free_bytes: Option<u64>,
    pub package_cache_free_bytes: Option<u64>,
    pub shared_volume: Option<bool>,
}

impl Review {
    fn new() -> Self {
        Self {
            state: ReviewState::HostEvidenceUnavailable,
            scope: "localUbuntuNobleAmd64OsNamespaceOwnerRocm721DependenciesOnly",
            owner_manifest_sha256: MANIFEST_SHA,
            required_library_root: LIBRARY_ROOT,
            signed_catalog_verified: false,
            native_resolver_observed: false,
            installation_authorized: false,
            packages: Vec::new(),
            legacy_packages_needing_review: Vec::new(),
            proposed_amd_download_bytes: 0,
            proposed_amd_installed_kib: 0,
            additional_packages_needing_review: Vec::new(),
            target_free_bytes: None,
            package_cache_free_bytes: None,
            shared_volume: None,
        }
    }
}

type Result<T> = std::result::Result<T, ReviewState>;
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Pins {
    suite: String,
    rocm_release: String,
    amd_key_fingerprint: String,
    amd_key_sha256: String,
    amd_index_bytes: usize,
    amd_index_sha256: String,
    minimum_free_bytes: u64,
    packages: Vec<(String, String, u64, u64, String)>,
}
fn digest(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 15) as usize] as char);
    }
    out
}
fn hex(text: &str, digits: usize) -> bool {
    text.len() == digits && text.bytes().all(|b| b.is_ascii_hexdigit())
}
fn package_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && (s.as_bytes()[0].is_ascii_lowercase() || s.as_bytes()[0].is_ascii_digit())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"+.-".contains(&b))
}
fn version(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".+~:-".contains(&b))
}
fn canceled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err(ReviewState::Canceled)
    } else {
        Ok(())
    }
}
fn pins() -> Result<Pins> {
    if digest(MANIFEST.as_bytes()) != MANIFEST_SHA {
        return Err(ReviewState::CatalogRejected);
    }
    let p: Pins = serde_json::from_str(MANIFEST).map_err(|_| ReviewState::CatalogRejected)?;
    if p.suite != "noble"
        || p.rocm_release != "7.2.1"
        || p.packages.len() != 11
        || p.minimum_free_bytes < 10 * 1024 * 1024 * 1024
        || p.amd_index_bytes > INDEX_LIMIT
        || !hex(&p.amd_key_fingerprint, 40)
        || !hex(&p.amd_key_sha256, 64)
        || !hex(&p.amd_index_sha256, 64)
    {
        return Err(ReviewState::CatalogRejected);
    }
    Ok(p)
}
fn expected(p: &Pins) -> Result<Vec<PinnedPackage>> {
    let mut seen = BTreeSet::new();
    p.packages
        .iter()
        .map(|(base, v, bytes, kib, sha)| {
            if !package_name(base)
                || !version(v)
                || *bytes == 0
                || *kib == 0
                || !hex(sha, 64)
                || !seen.insert(base.clone())
            {
                return Err(ReviewState::CatalogRejected);
            }
            let name = format!("{base}-rpath7.2.1");
            let version = format!("{v}.70201-81~24.04");
            let filename = format!("pool/main/{}/{name}/{name}_{version}_amd64.deb", &base[..1]);
            Ok(PinnedPackage {
                name,
                version,
                architecture: "amd64",
                download_bytes: *bytes,
                installed_kib: *kib,
                sha256: sha.clone(),
                filename,
            })
        })
        .collect()
}

fn fetch_small(url: &'static str, bound: usize, cancel: &AtomicBool) -> Result<Vec<u8>> {
    canceled(cancel)?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_resolve(Some(Duration::from_secs(5)))
        .timeout_connect(Some(Duration::from_secs(5)))
        .timeout_recv_response(Some(Duration::from_secs(8)))
        .timeout_global(Some(Duration::from_secs(20)))
        .build()
        .into();
    let response = agent
        .get(url)
        .header("Accept-Encoding", "identity")
        .call()
        .map_err(|_| ReviewState::CatalogUnavailable)?;
    canceled(cancel)?;
    if response.status() != 200 || response.headers().contains_key("content-range") {
        return Err(ReviewState::CatalogRejected);
    }
    let enc = response.headers().get_all("content-encoding");
    let mut enc = enc.iter();
    if enc
        .next()
        .is_some_and(|s| s.to_str().ok().map(|v| v.eq_ignore_ascii_case("identity")) != Some(true))
        || enc.next().is_some()
    {
        return Err(ReviewState::CatalogRejected);
    }
    let mut data = Vec::new();
    response
        .into_body()
        .into_reader()
        .take((bound + 1) as u64)
        .read_to_end(&mut data)
        .map_err(|_| ReviewState::CatalogUnavailable)?;
    canceled(cancel)?;
    if data.is_empty() || data.len() > bound {
        return Err(ReviewState::CatalogRejected);
    }
    Ok(data)
}

/// Strict Debian control input. Continuations cannot create a second field.
fn records(data: &str) -> Result<Vec<BTreeMap<String, String>>> {
    let mut result = Vec::new();
    let mut cur = BTreeMap::<String, String>::new();
    let mut last: Option<String> = None;
    for line in data.lines().chain(std::iter::once("")) {
        if line.is_empty() {
            if !cur.is_empty() {
                result.push(std::mem::take(&mut cur));
            }
            last = None;
        } else if line.starts_with([' ', '\t']) {
            let previous = last
                .as_ref()
                .and_then(|f| cur.get_mut(f))
                .ok_or(ReviewState::CatalogRejected)?;
            previous.push('\n');
            previous.push_str(line.trim_start());
        } else {
            let (name, value) = line.split_once(':').ok_or(ReviewState::CatalogRejected)?;
            if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                return Err(ReviewState::CatalogRejected);
            }
            let name = name.to_ascii_lowercase();
            if cur
                .insert(name.clone(), value.trim_start().to_owned())
                .is_some()
            {
                return Err(ReviewState::CatalogRejected);
            }
            last = Some(name);
        }
    }
    if result.is_empty() {
        return Err(ReviewState::CatalogRejected);
    }
    Ok(result)
}
fn field<'a>(row: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str> {
    row.get(key)
        .map(String::as_str)
        .ok_or(ReviewState::CatalogRejected)
}
fn validate_release(clear: &[u8], p: &Pins) -> Result<()> {
    let text = std::str::from_utf8(clear).map_err(|_| ReviewState::CatalogRejected)?;
    let rows = records(text)?;
    if rows.len() != 1 {
        return Err(ReviewState::CatalogRejected);
    }
    let r = &rows[0];
    for (k, v) in [
        ("origin", "repo.radeon.com"),
        ("suite", "noble"),
        ("codename", "noble"),
        ("version", "7.2.1"),
    ] {
        if field(r, k)? != v {
            return Err(ReviewState::CatalogRejected);
        }
    }
    let matches: Vec<_> = field(r, "sha256")?
        .lines()
        .filter_map(|l| {
            let r: Vec<_> = l.split_ascii_whitespace().collect();
            (r.last().copied() == Some(INDEX_PATH)).then_some(r)
        })
        .collect();
    if matches.len() != 1
        || matches[0].as_slice()
            != [
                p.amd_index_sha256.as_str(),
                &p.amd_index_bytes.to_string(),
                INDEX_PATH,
            ]
    {
        return Err(ReviewState::CatalogRejected);
    }
    Ok(())
}
fn matching_row(r: &BTreeMap<String, String>, p: &PinnedPackage) -> bool {
    [
        ("package", p.name.as_str()),
        ("version", p.version.as_str()),
        ("architecture", p.architecture),
        ("filename", p.filename.as_str()),
        ("sha256", p.sha256.as_str()),
    ]
    .iter()
    .all(|(k, v)| field(r, k).ok() == Some(*v))
        && field(r, "size").ok().and_then(|s| s.parse().ok()) == Some(p.download_bytes)
        && field(r, "installed-size").ok().and_then(|s| s.parse().ok()) == Some(p.installed_kib)
}
#[derive(Debug, PartialEq, Eq)]
struct VerifiedCatalog {
    pins: Vec<PinnedPackage>,
    vendor_names: BTreeSet<String>,
    signed_rows: BTreeMap<String, BTreeMap<String, String>>,
}
fn validate_index(index: &[u8], p: &Pins) -> Result<VerifiedCatalog> {
    if index.len() != p.amd_index_bytes || digest(index) != p.amd_index_sha256 {
        return Err(ReviewState::CatalogRejected);
    }
    let mut clear = Vec::new();
    GzDecoder::new(index)
        .take((INDEX_LIMIT + 1) as u64)
        .read_to_end(&mut clear)
        .map_err(|_| ReviewState::CatalogRejected)?;
    if clear.len() > INDEX_LIMIT {
        return Err(ReviewState::CatalogRejected);
    }
    let rows = records(std::str::from_utf8(&clear).map_err(|_| ReviewState::CatalogRejected)?)?;
    let pins = expected(p)?;
    let names: BTreeSet<_> = pins.iter().map(|p| p.name.as_str()).collect();
    let mut signed_rows = BTreeMap::new();
    for pin in &pins {
        let m: Vec<_> = rows
            .iter()
            .filter(|r| r.get("package") == Some(&pin.name))
            .collect();
        if m.len() != 1 || !matching_row(m[0], pin) {
            return Err(ReviewState::CatalogRejected);
        }
        signed_rows.insert(pin.name.clone(), m[0].clone());
        for f in ["depends", "pre-depends"] {
            if let Some(deps) = m[0].get(f) {
                // Only the AMD/versioned part is closed here. Ordinary distro dependencies
                // still require apt resolution and separate review.
                for tok in deps.split(|b: char| {
                    !(b.is_ascii_lowercase() || b.is_ascii_digit() || "+.-".contains(b))
                }) {
                    if tok.contains("-rpath") && !names.contains(tok) {
                        return Err(ReviewState::CatalogRejected);
                    }
                }
            }
        }
    }
    let vendor_names = rows
        .iter()
        .map(|r| field(r, "package").map(str::to_owned))
        .collect::<Result<BTreeSet<_>>>()?;
    Ok(VerifiedCatalog {
        pins,
        vendor_names,
        signed_rows,
    })
}

fn authenticate_with(
    p: &Pins,
    key: &[u8],
    signed: &[u8],
    index: &[u8],
    verify: impl FnOnce(&[u8], &[u8], &str) -> Result<Vec<u8>>,
) -> Result<VerifiedCatalog> {
    if key.len() > META_MAX
        || signed.is_empty()
        || signed.len() > META_MAX
        || digest(key) != p.amd_key_sha256
        || digest(index) != p.amd_index_sha256
        || index.len() != p.amd_index_bytes
    {
        return Err(ReviewState::CatalogRejected);
    }
    let clear = verify(key, signed, &p.amd_key_fingerprint)?;
    validate_release(&clear, p)?;
    validate_index(index, p)
}

#[derive(Debug, PartialEq, Eq)]
struct Installed {
    name: String,
    arch: String,
    version: String,
    exact_state: bool,
    current: u8,
}
fn inventory(text: &str) -> Result<Vec<Installed>> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for row in text.lines() {
        let cols: Vec<_> = row.split('\t').collect();
        if cols.len() != 4 {
            return Err(ReviewState::InventoryUnavailable);
        }
        let (qualified, arch, v, status) = (cols[0], cols[1], cols[2], cols[3]);
        let name = qualified
            .strip_suffix(&format!(":{arch}"))
            .unwrap_or(qualified);
        if !package_name(name)
            || !package_name(arch)
            || !version(v)
            || status.len() != 3
            || !status.bytes().all(|b| b.is_ascii_alphabetic() || b == b' ')
            || !seen.insert((name.to_owned(), arch.to_owned()))
        {
            return Err(ReviewState::InventoryUnavailable);
        }
        out.push(Installed {
            name: name.into(),
            arch: arch.into(),
            version: v.into(),
            exact_state: status == "ii ",
            current: status.as_bytes()[1],
        });
    }
    if out.is_empty() {
        return Err(ReviewState::InventoryUnavailable);
    }
    out.sort_by(|a, b| (&a.name, &a.arch).cmp(&(&b.name, &b.arch)));
    Ok(out)
}
fn observed(i: &Installed) -> ObservedPackage {
    ObservedPackage {
        name: i.name.clone(),
        architecture: i.arch.clone(),
        version: i.version.clone(),
        configured: i.exact_state,
    }
}
fn compare(
    pins: &[PinnedPackage],
    all: &[Installed],
) -> (Vec<PackageReview>, Vec<ObservedPackage>) {
    let mut legacy = Vec::new();
    for i in all {
        if !matches!(i.current, b'n' | b'c')
            && pins
                .iter()
                .any(|p| p.name.strip_suffix("-rpath7.2.1") == Some(i.name.as_str()))
        {
            legacy.push(observed(i)); // AMD's documented single-version/multi-version conflict.
        }
    }
    let rows = pins
        .iter()
        .map(|p| {
            let mut found = all.iter().filter(|i| i.name == p.name);
            let existing = match (found.next(), found.next()) {
                (None, None) => ExistingState::Missing,
                (Some(i), None) if i.arch == "amd64" && i.version == p.version && i.exact_state => {
                    ExistingState::ExactPackage
                }
                _ => ExistingState::Conflict,
            };
            PackageReview {
                pin: p.clone(),
                existing,
                observed: all
                    .iter()
                    .filter(|i| i.name == p.name)
                    .map(observed)
                    .collect(),
            }
        })
        .collect();
    (rows, legacy)
}
#[derive(Debug, PartialEq, Eq)]
struct Changes {
    amd: BTreeSet<String>,
    additional: Vec<UnreviewedAddition>,
}
fn parse_action(line: &str) -> Result<(String, String, String)> {
    // apt-get --simulate, LC_ALL=C: Inst/Conf name (version origin [arch])
    let (_verb, rest) = line
        .split_once(' ')
        .ok_or(ReviewState::ResolverUnavailable)?;
    let (name, tail) = rest
        .split_once(' ')
        .ok_or(ReviewState::ResolverUnavailable)?;
    if !tail.starts_with('(') || !tail.ends_with(')') {
        return Err(ReviewState::ExistingConflict);
    }
    let inner = &tail[1..tail.len() - 1];
    let (v, _) = inner
        .split_once(' ')
        .ok_or(ReviewState::ResolverUnavailable)?;
    let arch = inner
        .rsplit_once(" [")
        .and_then(|(_, v)| v.strip_suffix(']'))
        .ok_or(ReviewState::ResolverUnavailable)?;
    let name = name.strip_suffix(&format!(":{arch}")).unwrap_or(name);
    if !package_name(name) || !version(v) || !matches!(arch, "amd64" | "all") {
        return Err(ReviewState::ResolverUnavailable);
    }
    Ok((name.into(), v.into(), arch.into()))
}
fn transaction(
    text: &str,
    rows: &[PackageReview],
    all: &[Installed],
    vendor_names: &BTreeSet<String>,
) -> Result<Changes> {
    let mut inst = BTreeMap::new();
    let mut conf = BTreeMap::new();
    let mut summary = None;
    for line in text.lines() {
        let word = line.split_ascii_whitespace().next();
        if matches!(word, Some("Remv" | "Purg")) {
            return Err(ReviewState::ExistingConflict);
        }
        if matches!(word, Some("Inst" | "Conf")) {
            if !line.starts_with("Inst ") && !line.starts_with("Conf ") {
                return Err(ReviewState::ResolverUnavailable);
            }
            let (n, v, a) = parse_action(line)?;
            let map = if line.starts_with("Inst ") {
                &mut inst
            } else {
                &mut conf
            };
            if map.insert(n, (v, a)).is_some() {
                return Err(ReviewState::ResolverUnavailable);
            }
        } else if line.contains(" upgraded,")
            || line.contains(" newly installed,")
            || line.contains(" to remove")
            || line.contains(" not upgraded.")
        {
            let c: Vec<_> = line.split_ascii_whitespace().collect();
            if c.len() != 12
                || c[0] != "0"
                || c[1] != "upgraded,"
                || c[3..5] != ["newly", "installed,"]
                || c[5] != "0"
                || c[6..9] != ["to", "remove", "and"]
                || c[10..12] != ["not", "upgraded."]
                || summary.is_some()
            {
                return Err(ReviewState::ExistingConflict);
            }
            let number = |value: &str| {
                if value.is_empty()
                    || !value.bytes().all(|b| b.is_ascii_digit())
                    || (value.len() > 1 && value.starts_with('0'))
                {
                    return Err(ReviewState::ResolverUnavailable);
                }
                value
                    .parse::<usize>()
                    .map_err(|_| ReviewState::ResolverUnavailable)
            };
            number(c[9])?; // no malformed trailing count/words even if add count is right
            summary = Some(number(c[2])?);
        }
    }
    if summary != Some(inst.len()) || inst != conf {
        return Err(ReviewState::ResolverUnavailable);
    }
    let mut changes = Changes {
        amd: BTreeSet::new(),
        additional: Vec::new(),
    };
    for (name, (v, a)) in inst {
        if all.iter().any(|x| x.name == name) {
            return Err(ReviewState::ExistingConflict);
        }
        if let Some(row) = rows.iter().find(|r| r.pin.name == name) {
            if row.existing != ExistingState::Missing || v != row.pin.version || a != "amd64" {
                return Err(ReviewState::LocalCatalogMismatch);
            }
            changes.amd.insert(name);
        } else {
            if vendor_names.contains(&name)
                || name.contains("-rpath")
                || name.starts_with("rocm")
                || name.starts_with("amdgpu")
                || name.starts_with("hipblas")
                || name.starts_with("rocblas")
                || name.starts_with("rocsolver")
                || name.starts_with("libdrm-amdgpu-amdgpu")
                || name.starts_with("linux-image")
                || name.starts_with("linux-headers")
                || name.starts_with("linux-modules")
                || name == "dkms"
            {
                return Err(ReviewState::LocalCatalogMismatch);
            }
            changes.additional.push(UnreviewedAddition {
                name,
                version: v,
                architecture: a,
            });
        }
    }
    if rows
        .iter()
        .filter(|r| r.existing == ExistingState::Missing)
        .any(|r| !changes.amd.contains(&r.pin.name))
    {
        return Err(ReviewState::ResolverUnavailable);
    }
    Ok(changes)
}
fn signed_solver_stanza(row: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    // apt-cache may translate descriptions or add Description-md5. Neither
    // is used for resolution. Require *all* other signed fields with identical
    // presence and value, including future/unknown fields, not just body SHA.
    row.iter()
        .filter(|(k, _)| !matches!(k.as_str(), "description" | "description-md5"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}
fn local_metadata(text: &str, p: &PinnedPackage, signed: &BTreeMap<String, String>) -> Result<()> {
    let rows = records(text).map_err(|_| ReviewState::LocalCatalogMismatch)?;
    let expected = signed_solver_stanza(signed);
    if matching_row(signed, p)
        && rows
            .iter()
            .all(|r| matching_row(r, p) && signed_solver_stanza(r) == expected)
    {
        Ok(())
    } else {
        Err(ReviewState::LocalCatalogMismatch)
    }
}

fn noble(os: &str, kernel: &str) -> bool {
    if kernel.to_ascii_lowercase().contains("microsoft") {
        return false;
    }
    let mut id = None;
    let mut version = None;
    for line in os.lines() {
        if let Some((key, v)) = line.split_once('=') {
            let v = v
                .strip_prefix('"')
                .and_then(|x| x.strip_suffix('"'))
                .unwrap_or(v);
            match key {
                "ID" if id.is_none() => id = Some(v),
                "VERSION_ID" if version.is_none() => version = Some(v),
                "ID" | "VERSION_ID" => return false,
                _ => {}
            }
        }
    }
    id == Some("ubuntu") && version == Some("24.04")
}
fn read_system(path: &str, bound: u64) -> io::Result<String> {
    let mut data = String::new();
    fs::File::open(path)?
        .take(bound + 1)
        .read_to_string(&mut data)?;
    if data.len() as u64 > bound {
        return Err(io::Error::other("host evidence limit"));
    }
    Ok(data)
}
fn container_cgroup(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    [
        "docker",
        "kubepods",
        "containerd",
        "libpod",
        "lxc",
        "machine.slice",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}
fn recognized_local_container() -> bool {
    let marked = [
        "/.dockerenv",
        "/run/.containerenv",
        "/run/systemd/container",
        "/run/host/container-manager",
    ]
    .iter()
    .any(|p| fs::symlink_metadata(p).is_ok());
    let cgroup = read_system("/proc/self/cgroup", 8192).is_ok_and(|s| container_cgroup(&s));
    // Accessible identity difference detects a chroot; access failure or equal
    // identity does NOT prove a physical host (nor absence of namespaces).
    let chroot = match (fs::metadata("/"), fs::metadata("/proc/1/root")) {
        (Ok(root), Ok(init)) => root.dev() != init.dev() || root.ino() != init.ino(),
        _ => false,
    };
    marked || cgroup || chroot
}
fn host_admitted() -> Result<()> {
    if unsafe { libc::geteuid() } == 0 || unsafe { libc::getuid() != libc::geteuid() } {
        return Err(ReviewState::UnsupportedHost);
    }
    host_os_admitted()
}
fn host_os_admitted() -> Result<()> {
    if Path::new("/.flatpak-info").exists() || recognized_local_container() {
        return Err(ReviewState::UnsupportedHost);
    }
    let os =
        read_system("/etc/os-release", 8192).map_err(|_| ReviewState::HostEvidenceUnavailable)?;
    let rel = read_system("/proc/sys/kernel/osrelease", 1024)
        .map_err(|_| ReviewState::HostEvidenceUnavailable)?;
    if !noble(&os, &rel) {
        return Err(ReviewState::UnsupportedHost);
    }
    let canonical =
        fs::canonicalize("/etc/os-release").map_err(|_| ReviewState::HostEvidenceUnavailable)?;
    let m = fs::metadata(&canonical).map_err(|_| ReviewState::HostEvidenceUnavailable)?;
    if !(canonical == Path::new("/usr/lib/os-release") || canonical == Path::new("/etc/os-release"))
        || !m.is_file()
        || m.uid() != 0
        || m.mode() & 0o022 != 0
    {
        return Err(ReviewState::HostEvidenceUnavailable);
    }
    Ok(())
}

fn disk_info(path: &'static str) -> Result<(u64, u64)> {
    let blocked = ReviewState::HostEvidenceUnavailable;
    let native = Path::new(path);
    if fs::canonicalize(native).map_err(|_| blocked)? != native {
        return Err(blocked);
    }
    for dir in native.ancestors() {
        let m = fs::symlink_metadata(dir).map_err(|_| blocked)?;
        if !m.is_dir() || m.uid() != 0 || m.mode() & 0o022 != 0 {
            return Err(blocked);
        }
    }
    let id = fs::metadata(native).map_err(|_| blocked)?.dev();
    let cpath = std::ffi::CString::new(path).map_err(|_| blocked)?;
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    if unsafe { libc::statvfs(cpath.as_ptr(), stats.as_mut_ptr()) } != 0 {
        return Err(blocked);
    }
    let stats = unsafe { stats.assume_init() };
    let avail = stats.f_bavail.checked_mul(stats.f_frsize).ok_or(blocked)?;
    Ok((id, avail))
}
fn disk_enough(
    shared: bool,
    target: u64,
    cache: u64,
    download: u64,
    installed_kib: u64,
    floor: u64,
) -> bool {
    let Some(installed) = installed_kib.checked_mul(1024) else {
        return false;
    };
    if shared {
        let Some(required) = installed.checked_add(download) else {
            return false;
        };
        target.min(cache) >= required.max(floor)
    } else {
        target >= installed && cache >= download
    }
}
fn read_only_review(
    cancel: &AtomicBool,
    out: &mut Review,
    constraint: Option<&mut Option<ExpectedInstallPlan>>,
) -> Result<ReviewState> {
    canceled(cancel)?;
    host_admitted()?;
    let p = pins()?;
    let key = fetch_small(KEY_URL, META_MAX, cancel)?;
    let sig = fetch_small(RELEASE_URL, META_MAX, cancel)?;
    let index = fetch_small(INDEX_URL, p.amd_index_bytes, cancel)?;
    let catalog = authenticate_with(&p, &key, &sig, &index, |key, signed, fpr| {
        probe::official_signature(key, signed, fpr, cancel)
    })?;
    let pins = &catalog.pins;
    out.signed_catalog_verified = true;
    let db = probe::status_identity()?;
    // Immutable review brackets inventory/resolver with actual held content
    // digests rather than inode/timestamps alone (which may coalesce).
    let initial_digest = if constraint.is_some() {
        Some(probe::status_digest(&db, cancel)?)
    } else {
        None
    };
    let extended = if constraint.is_some() {
        let identity = probe::extended_state_identity()?;
        let checksum = probe::extended_state_digest(&identity, cancel)?;
        Some((identity, checksum))
    } else {
        None
    };

    let all = probe::dpkg_inventory(cancel).and_then(|v| inventory(&v))?;
    if probe::status_identity()? != db {
        return Err(ReviewState::SnapshotChanged);
    }
    let (rows, legacy) = compare(pins, &all);
    out.proposed_amd_download_bytes = rows
        .iter()
        .filter(|r| r.existing == ExistingState::Missing)
        .map(|r| r.pin.download_bytes)
        .sum();
    out.proposed_amd_installed_kib = rows
        .iter()
        .filter(|r| r.existing == ExistingState::Missing)
        .map(|r| r.pin.installed_kib)
        .sum();
    out.packages = rows;
    out.legacy_packages_needing_review = legacy;
    if !out.legacy_packages_needing_review.is_empty()
        || out
            .packages
            .iter()
            .any(|r| r.existing == ExistingState::Conflict)
    {
        return Ok(ReviewState::ExistingConflict);
    }
    if out
        .packages
        .iter()
        .all(|r| r.existing == ExistingState::ExactPackage)
    {
        return Ok(ReviewState::PresentNeedsLoaderCheck);
    }
    // A partially present library tree is not permission to overwrite files.
    // Existing exact complete packages can be sent to the unchanged loader check.
    match fs::symlink_metadata("/opt/rocm-7.2.1") {
        Ok(_) => return Ok(ReviewState::ExistingTreeNeedsReview),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(_) => return Err(ReviewState::HostEvidenceUnavailable),
    }
    let (target_dev, target_free) = disk_info("/opt")?;
    let (cache_dev, cache_free) = disk_info("/var/cache/apt/archives")?;
    let shared = target_dev == cache_dev;
    out.target_free_bytes = Some(target_free);
    out.package_cache_free_bytes = Some(cache_free);
    out.shared_volume = Some(shared);
    // Conservative lower bound only; stock dependencies/staging overhead must
    // be included in a subsequent authorized native transaction review.
    if !disk_enough(
        shared,
        target_free,
        cache_free,
        out.proposed_amd_download_bytes,
        out.proposed_amd_installed_kib,
        p.minimum_free_bytes,
    ) {
        return Ok(ReviewState::InsufficientDisk);
    }
    // Local configured apt candidate is only an observed transaction. Do not
    // enroll repos here, mutate apt state, or infer a complete signed closure.
    let observed = probe::apt_simulate(pins, cancel)?;
    let changes = transaction(&observed, &out.packages, &all, &catalog.vendor_names)?;
    for pin in pins.iter().filter(|p| changes.amd.contains(&p.name)) {
        let signed = catalog
            .signed_rows
            .get(&pin.name)
            .ok_or(ReviewState::CatalogRejected)?;
        local_metadata(&probe::apt_show(pin, cancel)?, pin, signed)?;
    }
    // This is a read-only observation, but do not return an already-invalidated
    // inventory as a consistent plan. A later install must also recapture apt
    // metadata and review the exact transaction before any system change.
    probe::check_apt_config(cancel)?;
    if probe::dpkg_inventory(cancel).and_then(|v| inventory(&v))? != all
        || probe::status_identity()? != db
    {
        return Err(ReviewState::SnapshotChanged);
    }
    if let Some(slot) = constraint {
        if changes.additional.is_empty() {
            let status = probe::status_digest(&db, cancel)?;
            probe::require_same_status_digest(
                initial_digest
                    .as_deref()
                    .ok_or(ReviewState::SnapshotChanged)?,
                &status,
            )?;
            let (extended_id, initial_extended) =
                extended.as_ref().ok_or(ReviewState::SnapshotChanged)?;
            let extended_sha = probe::extended_state_digest(extended_id, cancel)?;
            if &extended_sha != initial_extended {
                return Err(ReviewState::SnapshotChanged);
            }
            let plan = install_contract::prepare(
                &p,
                &catalog,
                &out.packages,
                &changes,
                &digest(&sig),
                &status,
                &extended_sha,
            )
            .map_err(|_| ReviewState::ResolverUnavailable)?;
            canceled(cancel)?;
            *slot = Some(plan);
        }
    }
    canceled(cancel)?;
    out.native_resolver_observed = true;
    out.additional_packages_needing_review = changes.additional;
    Ok(if out.additional_packages_needing_review.is_empty() {
        ReviewState::TransactionObserved
    } else {
        ReviewState::AdditionalPackagesNeedReview
    })
}
/// Only native callers, on a blocking worker after explicit read-check, may
/// request this bounded metadata and installed-state review. No install API.
pub fn review_native(cancel: &AtomicBool) -> Review {
    let mut out = Review::new();
    out.state = match read_only_review(cancel, &mut out, None) {
        Ok(s) | Err(s) => s,
    };
    if canceled(cancel).is_err() {
        let mut discarded = Review::new();
        discarded.state = ReviewState::Canceled;
        return discarded;
    }
    out
}
/// Optional native-only preparation for comparing an exact future locked
/// broker transaction. No actual broker, lock or authorization is created.
/// Additional distro package additions are not qualified for this constraint.
pub fn review_install_constraint(cancel: &AtomicBool) -> InstallPreparation {
    let mut review = Review::new();
    let mut constraint = None;
    review.state = match read_only_review(cancel, &mut review, Some(&mut constraint)) {
        Ok(s) | Err(s) => s,
    };
    if canceled(cancel).is_err() {
        review = Review::new();
        review.state = ReviewState::Canceled;
    }
    if review.state != ReviewState::TransactionObserved {
        constraint = None;
    }
    InstallPreparation { review, constraint }
}
#[cfg(test)]
mod tests;
