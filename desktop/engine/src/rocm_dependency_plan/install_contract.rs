//! Immutable constraint for a future *separately authorized*, lock-bound
//! system installer. The renderer cannot construct it and it grants no
//! privilege. Never interpret matching receipts as permission to mutate APT.
use super::*;
use std::io::ErrorKind;

mod body_custody;
mod broker_protocol;
#[cfg(test)]
pub(super) use body_custody::actual_body_custody_fixture;
pub use body_custody::{AdmittedBodySet, CommitGate, HeldBody, HeldBodySet, StopDisposition};
pub use broker_protocol::{ProtocolError, ProtocolSignal, ReviewFrameDecoder, MAX_REVIEW_BYTES};

const MAX_CONSTRAINT: usize = 16 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintError {
    ChangedOrMalformed,
    IncompleteClosure,
    BodyMismatch,
    NotApprovedAddition,
    Canceled,
    Unverified,
    InsufficientCapacity,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
enum Disposition {
    Install,
    AlreadyRecorded,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Seal {
    name: String,
    version: String,
    architecture: String,
    body_bytes: u64,
    body_sha256: String,
    installed_kib: u64,
    signed_stanza_sha256: String,
    disposition: Disposition,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Wire {
    schema: u8,
    scope: String,
    owner_manifest_sha256: String,
    publisher_key_sha256: String,
    publisher_fingerprint: String,
    signed_release_sha256: String,
    package_index_sha256: String,
    package_index_bytes: usize,
    dpkg_status_sha256: String,
    apt_extended_states_sha256: Option<String>,
    packages: Vec<Seal>,
}

/// Native-only immutable expectation derived from an authenticated catalog
/// and exact observed transaction. It is NOT an OS privilege or lock receipt.
#[derive(Debug)]
pub struct ExpectedInstallPlan(Wire);

/// Completion of an unprivileged preparation; the installer must separately
/// reacquire an exact system lock, reconstruct this expectation and obtain
/// ordinary OS administrator authorization before any package mutation.
#[derive(Debug)]
pub struct InstallPreparation {
    pub review: Review,
    pub constraint: Option<ExpectedInstallPlan>,
}

fn encode(wire: &Wire) -> std::result::Result<Vec<u8>, ConstraintError> {
    let mut data = serde_json::to_vec(wire).map_err(|_| ConstraintError::ChangedOrMalformed)?;
    data.push(b'\n');
    if data.len() > MAX_CONSTRAINT {
        return Err(ConstraintError::ChangedOrMalformed);
    }
    Ok(data)
}
impl ExpectedInstallPlan {
    /// Bounded canonical bytes for native review custody or as input to an
    /// independently authenticating privileged helper. Never a bearer token.
    pub fn canonical_bytes(&self) -> std::result::Result<Vec<u8>, ConstraintError> {
        encode(&self.0)
    }
    pub fn sha256(&self) -> std::result::Result<String, ConstraintError> {
        Ok(digest(&self.canonical_bytes()?))
    }
    /// A future helper must apply this only to a freshly resolved expectation
    /// from its own authenticated publisher and real locked package state.
    /// The comparison itself proves neither locking nor Polkit authorization.
    pub fn matches_fresh_constraint(
        &self,
        reviewed: &[u8],
    ) -> std::result::Result<(), ConstraintError> {
        if reviewed.is_empty() || reviewed.len() > MAX_CONSTRAINT {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        let wire: Wire =
            serde_json::from_slice(reviewed).map_err(|_| ConstraintError::ChangedOrMalformed)?;
        if encode(&wire)? != reviewed || wire != self.0 {
            return Err(ConstraintError::ChangedOrMalformed);
        }
        Ok(())
    }

    /// Exact immutable missing-body identities, in the signed review order.
    pub fn approved_install_names(&self) -> impl Iterator<Item = &str> {
        self.0
            .packages
            .iter()
            .filter(|s| s.disposition == Disposition::Install)
            .map(|s| s.name.as_str())
    }

    /// Verify bytes of one exact approved NEW package, never reinstall or
    /// follow a caller path. The future privileged adapter passes a held file
    /// descriptor from its root-owned stage, retaining it through install.
    /// This stream witness alone grants no authority to execute package code.
    pub fn verify_package_body(
        &self,
        name: &str,
        reader: impl Read,
        cancel: &AtomicBool,
    ) -> std::result::Result<BodyWitness, ConstraintError> {
        let seal = self
            .0
            .packages
            .iter()
            .find(|row| row.name == name && row.disposition == Disposition::Install)
            .ok_or(ConstraintError::NotApprovedAddition)?;
        let actual = hash_exact(reader, seal.body_bytes, cancel)?;
        if actual != seal.body_sha256 {
            return Err(ConstraintError::BodyMismatch);
        }
        Ok(BodyWitness {
            name: seal.name.clone(),
            body_bytes: seal.body_bytes,
            sha256: actual,
        })
    }
}
/// Process-local evidence of a stream read, not a serializable install ticket
/// and not custody of a staged file path. A real helper retains its own FD.
#[derive(Debug, PartialEq, Eq)]
pub struct BodyWitness {
    name: String,
    body_bytes: u64,
    sha256: String,
}
impl BodyWitness {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn bytes(&self) -> u64 {
        self.body_bytes
    }
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

pub(super) fn hash_exact(
    mut reader: impl Read,
    expected: u64,
    cancel: &AtomicBool,
) -> std::result::Result<String, ConstraintError> {
    let mut digest = Sha256::new();
    let mut remaining = expected;
    let mut buf = [0u8; 64 * 1024];
    loop {
        if cancel.load(Ordering::Acquire) {
            return Err(ConstraintError::Canceled);
        }
        let bound = if remaining == 0 {
            1
        } else {
            remaining.min(buf.len() as u64) as usize
        };
        match reader.read(&mut buf[..bound]) {
            Ok(0) if remaining == 0 => break,
            Ok(0) => return Err(ConstraintError::BodyMismatch),
            Ok(n) if remaining > 0 && n <= bound => {
                remaining -= n as u64;
                digest.update(&buf[..n]);
            }
            Ok(_) => return Err(ConstraintError::BodyMismatch),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(_) => return Err(ConstraintError::Unverified),
        }
    }
    if cancel.load(Ordering::Acquire) {
        return Err(ConstraintError::Canceled);
    }
    let mut hex = String::with_capacity(64);
    const H: &[u8; 16] = b"0123456789abcdef";
    for byte in digest.finalize() {
        hex.push(H[(byte >> 4) as usize] as char);
        hex.push(H[(byte & 15) as usize] as char);
    }
    Ok(hex)
}

/// Internal construction from the already authenticated exact catalog and
/// native resolver output. Stock package additions remain unqualified in this
/// slice; no "skip deps", implicit trusted repo, or fake install readiness.
pub(super) fn prepare(
    pins: &Pins,
    catalog: &VerifiedCatalog,
    rows: &[PackageReview],
    changes: &Changes,
    release_sha: &str,
    db_sha: &str,
    extended_sha: &Option<String>,
) -> std::result::Result<ExpectedInstallPlan, ConstraintError> {
    if !hex(release_sha, 64)
        || !hex(db_sha, 64)
        || extended_sha.as_ref().is_some_and(|s| !hex(s, 64))
        || rows.len() != catalog.pins.len()
        || changes.amd.is_empty()
        || !changes.additional.is_empty()
    {
        return Err(ConstraintError::IncompleteClosure);
    }
    let mut roster = BTreeMap::new();
    for row in rows {
        if roster.insert(row.pin.name.as_str(), row).is_some() {
            return Err(ConstraintError::IncompleteClosure);
        }
    }
    if roster.len() != catalog.pins.len() {
        return Err(ConstraintError::IncompleteClosure);
    }
    let mut packages = Vec::with_capacity(catalog.pins.len());
    let mut expected = BTreeSet::new();
    for pin in &catalog.pins {
        let row = roster
            .get(pin.name.as_str())
            .ok_or(ConstraintError::IncompleteClosure)?;
        if row.pin != *pin {
            return Err(ConstraintError::IncompleteClosure);
        }
        let disposition = match row.existing {
            ExistingState::Missing if row.observed.is_empty() => {
                expected.insert(pin.name.clone());
                Disposition::Install
            }
            ExistingState::ExactPackage
                if row.observed.len() == 1
                    && row.observed[0].name == pin.name
                    && row.observed[0].architecture == pin.architecture
                    && row.observed[0].version == pin.version
                    && row.observed[0].configured =>
            {
                Disposition::AlreadyRecorded
            }
            _ => return Err(ConstraintError::IncompleteClosure),
        };
        let record = catalog
            .signed_rows
            .get(&pin.name)
            .ok_or(ConstraintError::IncompleteClosure)?;
        if !matching_row(record, pin) {
            return Err(ConstraintError::IncompleteClosure);
        }
        let canonical = serde_json::to_vec(&signed_solver_stanza(record))
            .map_err(|_| ConstraintError::Unverified)?;
        packages.push(Seal {
            name: pin.name.clone(),
            version: pin.version.clone(),
            architecture: pin.architecture.into(),
            body_bytes: pin.download_bytes,
            body_sha256: pin.sha256.clone(),
            installed_kib: pin.installed_kib,
            signed_stanza_sha256: digest(&canonical),
            disposition,
        });
    }
    if expected != changes.amd {
        return Err(ConstraintError::IncompleteClosure);
    }
    packages.sort_by(|a, b| a.name.cmp(&b.name));
    let result = ExpectedInstallPlan(Wire {
        schema: 2,
        scope: "localUbuntuNobleAmd64OsNamespaceOwnerRocm721DependenciesOnly".into(),
        owner_manifest_sha256: MANIFEST_SHA.into(),
        publisher_key_sha256: pins.amd_key_sha256.clone(),
        publisher_fingerprint: pins.amd_key_fingerprint.clone(),
        signed_release_sha256: release_sha.into(),
        package_index_sha256: pins.amd_index_sha256.clone(),
        package_index_bytes: pins.amd_index_bytes,
        dpkg_status_sha256: db_sha.into(),
        apt_extended_states_sha256: extended_sha.clone(),
        packages,
    });
    result.canonical_bytes()?;
    Ok(result)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) fn acquisition_fixture_plan() -> ExpectedInstallPlan {
    tests::prepare_fixture()
}
