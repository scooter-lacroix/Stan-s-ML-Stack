//! Component manifest schema and authenticated update metadata resolution.
//!
//! External metadata requires a pinned Ed25519 publisher key, a bounded
//! validity interval, and a sequence above the bundled baseline. A verified
//! cached copy preserves the highest accepted sequence even after it expires.

use crate::core::types::{Category, ValidationTier};
use chrono::{DateTime, Utc};
use ring::signature;
use serde::{Deserialize, Serialize};

/// Current schema version produced/consumed by this binary.
pub const CURRENT_SCHEMA_VERSION: u32 = 2;

/// Minimum supported schema version. Manifests with a lower version are rejected.
pub const MIN_SCHEMA_VERSION: u32 = 1;

const MAX_VALIDITY_DAYS: i64 = 14;
const SIGNATURE_CONTEXT: &[u8] = b"rusty-stack-manifest-ed25519-v1\0";

fn decode_hex<const N: usize>(encoded: &str) -> Option<[u8; N]> {
    if encoded.len() != 2 * N || !encoded.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let mut bytes = [0; N];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&encoded[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(bytes)
}

pub fn publisher_key() -> Option<[u8; 32]> {
    decode_hex(option_env!("RUSTY_STACK_MANIFEST_PUBLIC_KEY")?)
}

// ---------------------------------------------------------------------------
// Manifest component entry
// ---------------------------------------------------------------------------

/// A single component entry within a manifest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ManifestComponent {
    pub id: String,
    pub version: String,
    pub script: String,
    pub category: Category,
    #[serde(default = "default_validation_tier")]
    pub validation_tier: ValidationTier,
    /// Minimum ROCm version required for this component (empty = any).
    #[serde(default)]
    pub min_rocm_version: String,
    /// ROCm channels this component is compatible with (empty = all).
    #[serde(default)]
    pub compatible_channels: Vec<String>,
    /// Component dependencies (empty = none).
    #[serde(default)]
    pub dependencies: Vec<String>,
    /// Mutual-exclusion group (empty = none). Components sharing the same
    /// non-empty `exclusive_group` install conflicting/overlapping artifacts
    /// (e.g. Flash Attention's Triton vs CK backends both install the identical
    /// `flash_attn` package, so only the last-installed remains active). The
    /// planner keeps AT MOST ONE component per group — the first listed in the
    /// manifest (the recommended default) unless a later one is an explicit
    /// update target — so a blanket `--all-safe` can never schedule redundant,
    /// order-dependent builds of mutually exclusive backends.
    #[serde(default)]
    pub exclusive_group: String,
}

fn default_validation_tier() -> ValidationTier {
    ValidationTier::Candidate
}

// ---------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------

/// The top-level manifest structure.
///
/// Contains metadata (schema version, sequence, timestamps) and a list of
/// component entries.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Manifest {
    pub schema_version: u32,
    /// Monotonically increasing sequence number for anti-rollback.
    #[serde(default)]
    pub sequence: u64,
    /// ISO 8601 timestamp of when the manifest was generated.
    #[serde(default)]
    pub generated_at: String,
    /// ISO 8601 timestamp after which the manifest is considered stale.
    /// Required for published manifests. The bundled manifest has no expiry.
    #[serde(default)]
    pub expires_at: Option<String>,
    /// Minimum runtime version required to process this manifest.
    #[serde(default)]
    pub min_runtime_version: String,
    /// The component entries.
    pub components: Vec<ManifestComponent>,
    /// Hex-encoded Ed25519 signature over the manifest signing bytes.
    #[serde(default)]
    pub signature: Option<String>,
}

impl Manifest {
    /// Parse a manifest from a JSON string.
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let manifest: Manifest = serde_json::from_str(json)?;
        Ok(manifest)
    }

    /// Serialize the manifest to a canonical JSON string.
    pub fn to_json(&self) -> anyhow::Result<String> {
        let json = serde_json::to_string(self)?;
        Ok(json)
    }

    /// Load the bundled baseline manifest compiled into the binary.
    pub fn load_baseline() -> anyhow::Result<Self> {
        let json = include_str!("fixtures/baseline_manifest.json");
        Self::from_json(json)
    }

    /// Verify against the publisher key compiled into this build.
    pub fn verify_signature(&self) -> Result<(), ManifestTrustError> {
        let key = publisher_key().ok_or_else(|| {
            ManifestTrustError::SignatureVerificationError("publisher key unavailable".into())
        })?;
        self.verify_signature_with_key(&key)
    }

    pub fn verify_signature_with_key(&self, key: &[u8; 32]) -> Result<(), ManifestTrustError> {
        let signature = self
            .signature
            .as_deref()
            .and_then(decode_hex::<64>)
            .ok_or_else(|| {
                ManifestTrustError::SignatureVerificationError(
                    "missing or malformed signature".into(),
                )
            })?;
        signature::UnparsedPublicKey::new(&signature::ED25519, key)
            .verify(&self.signing_bytes(), &signature)
            .map_err(|_| {
                ManifestTrustError::SignatureVerificationError("signature mismatch".into())
            })
    }

    /// Check the schema version against the minimum supported version.
    ///
    /// Returns `Ok(())` if `schema_version >= MIN_SCHEMA_VERSION`.
    pub fn verify_schema_version(&self) -> Result<(), ManifestTrustError> {
        if self.schema_version < MIN_SCHEMA_VERSION {
            Err(ManifestTrustError::SchemaVersionError {
                version: self.schema_version,
                minimum: MIN_SCHEMA_VERSION,
            })
        } else {
            Ok(())
        }
    }

    /// Check the mandatory publication and expiration timestamps.
    pub fn verify_expiry(&self) -> Result<(), ManifestTrustError> {
        let reject = |reason: &str| ManifestTrustError::ManifestExpiredError {
            expires_at: self.expires_at.clone().unwrap_or_default(),
            reason: reason.to_owned(),
        };
        let generated: DateTime<Utc> = self
            .generated_at
            .parse()
            .map_err(|_| reject("invalid publication timestamp"))?;
        let expires: DateTime<Utc> = self
            .expires_at
            .as_deref()
            .ok_or_else(|| reject("missing expiry"))?
            .parse()
            .map_err(|_| reject("invalid expiry timestamp"))?;
        let now = Utc::now();
        if generated > now + chrono::Duration::minutes(5) {
            return Err(reject("publication timestamp is in the future"));
        }
        if expires <= now
            || expires <= generated
            || expires - generated > chrono::Duration::days(MAX_VALIDITY_DAYS)
        {
            return Err(reject(
                "manifest has expired or exceeds its allowed lifetime",
            ));
        }
        Ok(())
    }

    pub fn verify_trust(&self) -> Result<(), ManifestTrustError> {
        self.verify_signature()?;
        self.verify_schema_version()?;
        self.verify_expiry()
    }

    /// Domain-separated compact JSON in struct field order with signature set to null.
    pub fn signing_bytes(&self) -> Vec<u8> {
        let mut copy = self.clone();
        copy.signature = None;
        let mut bytes = SIGNATURE_CONTEXT.to_vec();
        serde_json::to_writer(&mut bytes, &copy).expect("manifest serialization cannot fail");
        bytes
    }
}

// ---------------------------------------------------------------------------
// Manifest Overlay
// ---------------------------------------------------------------------------

/// A remote overlay that merges onto a baseline manifest.
///
/// The overlay contains a subset of components. For any component `id` present
/// in both baseline and overlay, the overlay's fields replace the baseline's.
/// For any component `id` present only in the overlay, it is appended.
/// Baseline-only entries remain unchanged.
///
/// The merge is deterministic: the result depends only on the content of
/// baseline and overlay, not on ordering.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ManifestOverlay {
    /// Overlay components to merge.
    pub components: Vec<ManifestComponent>,
}

impl ManifestOverlay {
    /// Parse an overlay from a JSON string.
    pub fn from_json(json: &str) -> anyhow::Result<Self> {
        let overlay: ManifestOverlay = serde_json::from_str(json)?;
        Ok(overlay)
    }

    /// Merge this overlay onto a baseline manifest.
    ///
    /// Returns a new [`Manifest`] with the merged component list.
    /// The baseline's metadata (schema_version, sequence, etc.) is preserved.
    pub fn merge_onto(&self, baseline: &Manifest) -> Manifest {
        let mut merged = baseline.clone();

        for overlay_comp in &self.components {
            if let Some(existing) = merged
                .components
                .iter_mut()
                .find(|c| c.id == overlay_comp.id)
            {
                // Replace fields of the existing component with overlay values
                *existing = overlay_comp.clone();
            } else {
                // Append new component
                merged.components.push(overlay_comp.clone());
            }
        }

        merged
    }
}

// ---------------------------------------------------------------------------
// Trust Errors
// ---------------------------------------------------------------------------

/// Errors that can occur during manifest trust verification.
#[derive(Debug, Clone, PartialEq)]
pub enum ManifestTrustError {
    /// The manifest signature is missing or does not match.
    SignatureVerificationError(String),
    /// The schema version is below the minimum supported version.
    SchemaVersionError { version: u32, minimum: u32 },
    /// The manifest has expired.
    ManifestExpiredError { expires_at: String, reason: String },
}

impl std::fmt::Display for ManifestTrustError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ManifestTrustError::SignatureVerificationError(msg) => {
                write!(f, "signature verification failed: {msg}")
            }
            ManifestTrustError::SchemaVersionError { version, minimum } => {
                write!(
                    f,
                    "schema version {version} is below minimum supported version {minimum}"
                )
            }
            ManifestTrustError::ManifestExpiredError { expires_at, reason } => {
                write!(f, "manifest expired at {expires_at}: {reason}")
            }
        }
    }
}

impl std::error::Error for ManifestTrustError {}

// ---------------------------------------------------------------------------
// Fallback Chain
// ---------------------------------------------------------------------------

/// Source of the manifest after fallback resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestSource {
    /// Freshly fetched from remote URL.
    FreshRemote,
    /// Loaded from local cache (remote was unreachable).
    CachedRemote,
    /// Bundled with the binary (last resort).
    Baseline,
}

/// Result of manifest fallback resolution.
#[derive(Debug, Clone)]
pub struct ResolvedManifest {
    pub manifest: Manifest,
    pub source: ManifestSource,
}

/// Published metadata storage. Callers serialize resolution and persistence.
pub trait ManifestFetcher {
    fn fetch_remote(&self) -> Option<Manifest>;
    fn load_cached(&self) -> Option<Manifest>;

    fn verification_key(&self) -> Option<[u8; 32]> {
        publisher_key()
    }

    /// Durably record the accepted manifest before exposing its contents.
    fn store_verified(&self, _manifest: &Manifest) -> bool {
        false
    }
}

/// An expired authenticated cache still sets the rollback floor. Only fresh
/// manifests may be used for planning. Unavailable metadata falls back to the
/// built-in catalog instead of accepting an older remote sequence.
pub fn resolve_manifest(fetcher: &dyn ManifestFetcher) -> ResolvedManifest {
    let baseline = Manifest::load_baseline().expect("bundled baseline must be valid");
    if let Some(key) = fetcher.verification_key() {
        let is_authentic = |manifest: &Manifest| manifest.verify_signature_with_key(&key).is_ok();
        let cached = fetcher.load_cached().filter(is_authentic);
        let floor = cached.as_ref().map_or(baseline.sequence, |manifest| {
            manifest.sequence.max(baseline.sequence)
        });
        let usable = |manifest: &Manifest| {
            let mut ids = std::collections::HashSet::new();
            let known = |id: &str| baseline.components.iter().any(|entry| entry.id == id);
            manifest.schema_version == CURRENT_SCHEMA_VERSION
                && manifest.verify_expiry().is_ok()
                && !manifest.components.is_empty()
                && manifest.components.iter().all(|component| {
                    baseline.components.iter().any(|entry| {
                        entry.id == component.id
                            && entry.category == component.category
                            && entry.script == component.script
                    }) && ids.insert(&component.id)
                        && !component.version.is_empty()
                        && component.version.len() <= 64
                        && component.version.as_bytes()[0].is_ascii_alphanumeric()
                        && component
                            .version
                            .bytes()
                            .all(|byte| byte.is_ascii_alphanumeric() || b".+-_".contains(&byte))
                        && component.dependencies.iter().all(|id| known(id))
                })
        };

        if let Some(remote) = fetcher.fetch_remote().filter(|manifest| {
            manifest.sequence > floor && is_authentic(manifest) && usable(manifest)
        }) {
            if fetcher.store_verified(&remote) {
                return ResolvedManifest {
                    manifest: remote,
                    source: ManifestSource::FreshRemote,
                };
            }
        }
        if let Some(manifest) =
            cached.filter(|manifest| manifest.sequence > baseline.sequence && usable(manifest))
        {
            return ResolvedManifest {
                manifest,
                source: ManifestSource::CachedRemote,
            };
        }
    }

    ResolvedManifest {
        manifest: baseline,
        source: ManifestSource::Baseline,
    }
}

/// Resolve the update catalog from the configured publisher and local watermark.
pub fn resolve_update_manifest() -> ResolvedManifest {
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::Duration;

    const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;

    struct Publisher {
        url: &'static str,
        cache: PathBuf,
    }

    impl ManifestFetcher for Publisher {
        fn fetch_remote(&self) -> Option<Manifest> {
            let agent: ureq::Agent = ureq::Agent::config_builder()
                .https_only(true)
                .max_redirects(0)
                .timeout_global(Some(Duration::from_secs(10)))
                .build()
                .into();
            let mut body = agent
                .get(self.url)
                .header("Accept", "application/json")
                .call()
                .ok()?
                .into_body();
            let json = body
                .with_config()
                .limit(MAX_MANIFEST_BYTES)
                .read_to_string()
                .ok()?;
            Manifest::from_json(&json).ok()
        }

        fn load_cached(&self) -> Option<Manifest> {
            let metadata = fs::symlink_metadata(&self.cache).ok()?;
            if !metadata.is_file() || metadata.len() > MAX_MANIFEST_BYTES {
                return None;
            }
            let json = fs::read_to_string(&self.cache).ok()?;
            Manifest::from_json(&json).ok()
        }

        fn store_verified(&self, manifest: &Manifest) -> bool {
            let store = || -> anyhow::Result<()> {
                let parent = self.cache.parent().expect("metadata cache has a parent");
                let mut staged = tempfile::NamedTempFile::new_in(parent)?;
                staged.write_all(manifest.to_json()?.as_bytes())?;
                staged.as_file().sync_all()?;
                staged.persist(&self.cache)?;
                #[cfg(unix)]
                fs::File::open(parent)?.sync_all()?;
                Ok(())
            };
            store().is_ok()
        }
    }

    let open_publisher = || -> anyhow::Result<(Publisher, fs::File)> {
        use anyhow::{bail, Context};

        let url = option_env!("RUSTY_STACK_MANIFEST_URL")
            .filter(|url| url.starts_with("https://"))
            .context("no HTTPS manifest publisher")?;
        let key = publisher_key().context("no manifest publisher key")?;
        let directory = dirs::state_dir()
            .or_else(dirs::data_local_dir)
            .context("no local state directory")?
            .join("rusty-stack")
            .join("update-metadata");
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&directory)?;
        let metadata = fs::symlink_metadata(&directory)?;
        if !metadata.is_dir() {
            bail!("invalid manifest state directory");
        }
        #[cfg(all(unix, feature = "unix-deps"))]
        {
            use std::os::unix::fs::MetadataExt;
            if metadata.uid() != unsafe { libc::geteuid() } || metadata.mode() & 0o077 != 0 {
                bail!("manifest state directory is not private");
            }
        }
        let mut options = fs::OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(all(unix, feature = "unix-deps"))]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        let lock = options.open(directory.join("manifest.lock"))?;
        if !lock.metadata()?.is_file() {
            bail!("invalid manifest lock");
        }
        lock.lock()?;

        let publisher = Publisher {
            url,
            cache: directory.join("accepted.json"),
        };
        // Corrupt or unreadable state cannot safely establish a rollback floor.
        match fs::symlink_metadata(&publisher.cache) {
            Ok(_)
                if !publisher
                    .load_cached()
                    .is_some_and(|manifest| manifest.verify_signature_with_key(&key).is_ok()) =>
            {
                bail!("could not authenticate the local manifest watermark")
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        Ok((publisher, lock))
    };
    match open_publisher() {
        Ok((publisher, _lock)) => resolve_manifest(&publisher),
        Err(_) => ResolvedManifest {
            manifest: Manifest::load_baseline().expect("bundled baseline must be valid"),
            source: ManifestSource::Baseline,
        },
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to create a simple manifest component for testing.
    fn make_component(id: &str, version: &str) -> ManifestComponent {
        ManifestComponent {
            id: id.to_string(),
            version: version.to_string(),
            script: format!("scripts/install_{id}.sh"),
            category: Category::Core,
            validation_tier: ValidationTier::Validated,
            min_rocm_version: String::new(),
            compatible_channels: vec![],
            dependencies: vec![],
            exclusive_group: String::new(),
        }
    }

    // ---- VAL-CORE-005: Baseline loading ----

    #[test]
    fn test_manifest_baseline_loads_with_non_empty_components() {
        let baseline = Manifest::load_baseline().expect("baseline should load");
        assert!(
            !baseline.components.is_empty(),
            "baseline must have non-empty components"
        );
        assert_eq!(baseline.schema_version, CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn test_manifest_baseline_every_component_has_valid_fields() {
        let baseline = Manifest::load_baseline().expect("baseline should load");
        for comp in &baseline.components {
            assert!(
                !comp.id.is_empty(),
                "component id must be non-empty, got empty"
            );
            assert!(
                !comp.script.is_empty(),
                "component script must be non-empty for id '{}'",
                comp.id
            );
            // Category should be a valid variant (serde already ensured this)
            assert!(
                Category::from_label(&comp.category.to_string()).is_some(),
                "component '{}' has invalid category",
                comp.id
            );
            // Verify dependencies field exists and is a Vec<String>
            assert!(
                comp.dependencies.iter().all(|s| !s.is_empty()),
                "component '{}' has empty dependency string",
                comp.id
            );
        }
    }

    #[test]
    fn test_manifest_baseline_schema_version_matches_constant() {
        let baseline = Manifest::load_baseline().expect("baseline should load");
        assert_eq!(baseline.schema_version, CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn test_manifest_baseline_sequence_is_positive() {
        let baseline = Manifest::load_baseline().expect("baseline should load");
        assert!(baseline.sequence > 0, "baseline sequence must be positive");
    }

    // ---- VAL-CORE-006: Remote overlay merge ----

    #[test]
    fn test_manifest_overlay_merges_onto_baseline_deterministically() {
        let baseline = Manifest {
            schema_version: 2,
            sequence: 1,
            generated_at: "2026-01-01T00:00:00Z".to_string(),
            expires_at: None,
            min_runtime_version: String::new(),
            components: vec![
                make_component("rocm", "7.2.1"),
                make_component("pytorch", "2.6.0"),
                make_component("triton", "3.2.0"),
            ],
            signature: None,
        };

        let overlay = ManifestOverlay {
            components: vec![
                // Overlapping: update pytorch version
                ManifestComponent {
                    id: "pytorch".to_string(),
                    version: "2.7.0".to_string(),
                    script: "scripts/install_pytorch_rocm.sh".to_string(),
                    category: Category::Core,
                    validation_tier: ValidationTier::Validated,
                    min_rocm_version: String::new(),
                    compatible_channels: vec![],
                    dependencies: vec![],
                    exclusive_group: String::new(),
                },
                // New component
                ManifestComponent {
                    id: "vllm".to_string(),
                    version: "0.9.0".to_string(),
                    script: "scripts/install_vllm.sh".to_string(),
                    category: Category::Extension,
                    validation_tier: ValidationTier::Candidate,
                    min_rocm_version: String::new(),
                    compatible_channels: vec![],
                    dependencies: vec![],
                    exclusive_group: String::new(),
                },
            ],
        };

        let merged = overlay.merge_onto(&baseline);

        // Should have 4 components: rocm, pytorch (updated), triton, vllm (new)
        assert_eq!(merged.components.len(), 4);

        // rocm unchanged
        let rocm = merged.components.iter().find(|c| c.id == "rocm").unwrap();
        assert_eq!(rocm.version, "7.2.1");

        // pytorch updated
        let pytorch = merged
            .components
            .iter()
            .find(|c| c.id == "pytorch")
            .unwrap();
        assert_eq!(pytorch.version, "2.7.0");

        // triton unchanged
        let triton = merged.components.iter().find(|c| c.id == "triton").unwrap();
        assert_eq!(triton.version, "3.2.0");

        // vllm appended
        let vllm = merged.components.iter().find(|c| c.id == "vllm").unwrap();
        assert_eq!(vllm.version, "0.9.0");
        assert_eq!(vllm.category, Category::Extension);
    }

    #[test]
    fn test_manifest_overlay_empty_overlay_preserves_baseline() {
        let baseline = Manifest {
            schema_version: 2,
            sequence: 1,
            generated_at: String::new(),
            expires_at: None,
            min_runtime_version: String::new(),
            components: vec![make_component("rocm", "7.2.1")],
            signature: None,
        };

        let overlay = ManifestOverlay { components: vec![] };

        let merged = overlay.merge_onto(&baseline);
        assert_eq!(merged.components.len(), 1);
        assert_eq!(merged.components[0].id, "rocm");
    }

    #[test]
    fn test_manifest_overlay_preserves_baseline_metadata() {
        let baseline = Manifest {
            schema_version: 2,
            sequence: 42,
            generated_at: "2026-01-01T00:00:00Z".to_string(),
            expires_at: Some("2027-01-01T00:00:00Z".to_string()),
            min_runtime_version: String::new(),
            components: vec![make_component("rocm", "7.2.1")],
            signature: None,
        };

        let overlay = ManifestOverlay {
            components: vec![make_component("pytorch", "2.7.0")],
        };

        let merged = overlay.merge_onto(&baseline);
        assert_eq!(merged.schema_version, 2);
        assert_eq!(merged.sequence, 42);
        assert_eq!(merged.generated_at, "2026-01-01T00:00:00Z");
        assert_eq!(merged.expires_at, Some("2027-01-01T00:00:00Z".to_string()));
    }

    // ---- VAL-CORE-007: Signature verification ----

    fn create_signed_manifest(
        schema_version: u32,
        sequence: u64,
        expires_at: Option<String>,
        components: Vec<ManifestComponent>,
    ) -> Manifest {
        let key = signature::Ed25519KeyPair::from_seed_unchecked(&[7; 32]).unwrap();
        let mut manifest = Manifest {
            schema_version,
            sequence,
            generated_at: Utc::now().to_rfc3339(),
            expires_at,
            min_runtime_version: String::new(),
            components,
            signature: None,
        };
        manifest.signature = Some(
            key.sign(&manifest.signing_bytes())
                .as_ref()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect(),
        );
        manifest
    }

    fn test_key() -> [u8; 32] {
        use ring::signature::KeyPair;
        signature::Ed25519KeyPair::from_seed_unchecked(&[7; 32])
            .unwrap()
            .public_key()
            .as_ref()
            .try_into()
            .unwrap()
    }

    #[test]
    fn authenticates_metadata_and_rejects_changes() {
        let mut manifest = create_signed_manifest(CURRENT_SCHEMA_VERSION, 5, None, vec![]);
        assert!(manifest.verify_signature_with_key(&test_key()).is_ok());
        manifest.sequence += 1;
        assert!(manifest.verify_signature_with_key(&test_key()).is_err());
        manifest.signature = Some("00".repeat(32));
        assert!(manifest.verify_signature_with_key(&test_key()).is_err());
    }

    #[test]
    fn test_manifest_schema_version_rejects_old_version() {
        let manifest = create_signed_manifest(0, 1, None, vec![make_component("rocm", "7.2.1")]);

        let result = manifest.verify_schema_version();
        assert!(result.is_err(), "schema version 0 should be rejected");
        match result {
            Err(ManifestTrustError::SchemaVersionError { version, minimum }) => {
                assert_eq!(version, 0);
                assert_eq!(minimum, MIN_SCHEMA_VERSION);
            }
            other => panic!("expected SchemaVersionError, got {:?}", other),
        }
    }

    #[test]
    fn test_manifest_schema_version_accepts_current_version() {
        let manifest = create_signed_manifest(
            CURRENT_SCHEMA_VERSION,
            1,
            None,
            vec![make_component("rocm", "7.2.1")],
        );
        assert!(
            manifest.verify_schema_version().is_ok(),
            "current schema version should be accepted"
        );
    }

    #[test]
    fn test_manifest_schema_version_accepts_minimum_version() {
        let manifest = create_signed_manifest(
            MIN_SCHEMA_VERSION,
            1,
            None,
            vec![make_component("rocm", "7.2.1")],
        );
        assert!(
            manifest.verify_schema_version().is_ok(),
            "minimum schema version should be accepted"
        );
    }

    #[test]
    fn test_manifest_schema_version_accepts_future_version() {
        let manifest = create_signed_manifest(
            CURRENT_SCHEMA_VERSION + 10,
            1,
            None,
            vec![make_component("rocm", "7.2.1")],
        );
        assert!(
            manifest.verify_schema_version().is_ok(),
            "future schema version should be accepted"
        );
    }

    // ---- VAL-CORE-009: Expiry rejection ----

    #[test]
    fn enforces_publication_lifetime() {
        let mut manifest = create_signed_manifest(CURRENT_SCHEMA_VERSION, 5, None, vec![]);
        assert!(manifest.verify_expiry().is_err());
        manifest.expires_at = Some((Utc::now() + chrono::Duration::days(15)).to_rfc3339());
        assert!(manifest.verify_expiry().is_err());
        manifest.expires_at = Some((Utc::now() + chrono::Duration::days(1)).to_rfc3339());
        assert!(manifest.verify_expiry().is_ok());
    }

    struct MockFetcher {
        remote: Option<Manifest>,
        cached: Option<Manifest>,
        can_store: bool,
    }

    impl ManifestFetcher for MockFetcher {
        fn fetch_remote(&self) -> Option<Manifest> {
            self.remote.clone()
        }
        fn load_cached(&self) -> Option<Manifest> {
            self.cached.clone()
        }
        fn verification_key(&self) -> Option<[u8; 32]> {
            Some(test_key())
        }
        fn store_verified(&self, _: &Manifest) -> bool {
            self.can_store
        }
    }

    #[test]
    fn expired_cache_still_blocks_replay_and_new_metadata_must_be_persisted() {
        let mut rocm = Manifest::load_baseline().unwrap().components.remove(0);
        assert_eq!(rocm.id, "rocm");
        rocm.version = "7.2.1".into();
        let older = create_signed_manifest(
            CURRENT_SCHEMA_VERSION,
            9,
            Some((Utc::now() + chrono::Duration::days(1)).to_rfc3339()),
            vec![rocm.clone()],
        );
        let expired = create_signed_manifest(
            CURRENT_SCHEMA_VERSION,
            10,
            Some((Utc::now() - chrono::Duration::days(1)).to_rfc3339()),
            vec![],
        );
        let newer = create_signed_manifest(
            CURRENT_SCHEMA_VERSION,
            11,
            Some((Utc::now() + chrono::Duration::days(1)).to_rfc3339()),
            vec![rocm.clone()],
        );
        let mut fetcher = MockFetcher {
            remote: Some(older),
            cached: Some(expired),
            can_store: true,
        };
        assert_eq!(resolve_manifest(&fetcher).source, ManifestSource::Baseline);
        fetcher.remote = Some(newer);
        fetcher.can_store = false;
        assert_eq!(resolve_manifest(&fetcher).source, ManifestSource::Baseline);
        fetcher.can_store = true;
        assert_eq!(
            resolve_manifest(&fetcher).source,
            ManifestSource::FreshRemote
        );
        fetcher.cached = fetcher.remote.clone();
        assert_eq!(
            resolve_manifest(&fetcher).source,
            ManifestSource::CachedRemote
        );

        let mut different = fetcher.remote.take().unwrap();
        different.components[0].version = "7.3.0".into();
        let conflicting = create_signed_manifest(
            different.schema_version,
            different.sequence,
            different.expires_at,
            different.components,
        );
        fetcher.remote = Some(conflicting);
        assert_eq!(
            resolve_manifest(&fetcher).manifest.components[0].version,
            "7.2.1"
        );
    }

    #[test]
    fn test_manifest_serde_roundtrip() {
        let manifest = create_signed_manifest(
            CURRENT_SCHEMA_VERSION,
            42,
            Some("2027-01-01T00:00:00Z".to_string()),
            vec![
                make_component("rocm", "7.2.1"),
                ManifestComponent {
                    id: "pytorch".to_string(),
                    version: "2.6.0".to_string(),
                    script: "scripts/install_pytorch_rocm.sh".to_string(),
                    category: Category::Core,
                    validation_tier: ValidationTier::Validated,
                    min_rocm_version: String::new(),
                    compatible_channels: vec![],
                    dependencies: vec![],
                    exclusive_group: String::new(),
                },
            ],
        );

        let json = manifest.to_json().unwrap();
        let back: Manifest = Manifest::from_json(&json).unwrap();
        assert_eq!(manifest, back);
    }

    #[test]
    fn test_manifest_overlay_serde_roundtrip() {
        let overlay = ManifestOverlay {
            components: vec![
                make_component("rocm", "7.3.0"),
                ManifestComponent {
                    id: "new-comp".to_string(),
                    version: "1.0.0".to_string(),
                    script: "scripts/install_new.sh".to_string(),
                    category: Category::Extension,
                    validation_tier: ValidationTier::Candidate,
                    min_rocm_version: String::new(),
                    compatible_channels: vec![],
                    dependencies: vec![],
                    exclusive_group: String::new(),
                },
            ],
        };

        let json = serde_json::to_string(&overlay).unwrap();
        let back: ManifestOverlay = serde_json::from_str(&json).unwrap();
        assert_eq!(overlay, back);
    }

    #[test]
    fn test_manifest_error_display() {
        let err = ManifestTrustError::SignatureVerificationError("test".to_string());
        assert!(err.to_string().contains("test"));

        let err = ManifestTrustError::SchemaVersionError {
            version: 0,
            minimum: 1,
        };
        assert!(err.to_string().contains("0"));
        assert!(err.to_string().contains("1"));

        let err = ManifestTrustError::ManifestExpiredError {
            expires_at: "2026-01-01T00:00:00Z".to_string(),
            reason: "expired".to_string(),
        };
        assert!(err.to_string().contains("2026-01-01"));
    }
}
