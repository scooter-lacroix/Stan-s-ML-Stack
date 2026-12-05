//! Validate the fixed subprocess wire contract before displaying backend
//! evidence or using dimensions to inspect the staged output.
use super::{files::PfmShape, ImageBackend, ImageKind, ImageSettings};
use serde::{Deserialize, Deserializer};
use std::{fmt, str::FromStr};

const SELF_TEST_SAMPLES: u64 = 282;
const WARP_VENDOR: u32 = 0x1414;
// Corresponds to stale_adapter_exit in the fixed helper's stage.hpp.
const STALE_ADAPTER_EXIT: i32 = 3;

pub(super) fn revoked_adapter(
    report: &crate::Report,
    requested: Option<AdapterIdentity>,
) -> Option<AdapterIdentity> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct Failure {
        schema_version: u32,
        status: Status,
        #[serde(rename = "detail")]
        _detail: String,
    }
    #[derive(Deserialize)]
    #[serde(rename_all = "kebab-case")]
    enum Status {
        StaleAdapter,
    }
    let requested = requested?;
    if report.ok
        || report.exit_code != Some(STALE_ADAPTER_EXIT)
        || !report.output.is_empty()
        || report.output_truncated
        || report.diagnostics_truncated
    {
        return None;
    }
    let failure: Failure = serde_json::from_str(&report.diagnostics).ok()?;
    (failure.schema_version == 1 && matches!(failure.status, Status::StaleAdapter))
        .then_some(requested)
}

// An adapter LUID is meaningful only in this Windows session. This value is
// never serialized into UI IPC, an install receipt, or a qualification report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct AdapterIdentity {
    vendor: u32,
    high: u32,
    low: u32,
}

impl FromStr for AdapterIdentity {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        const BAD: &str = "Invalid private Direct3D adapter identity.";
        if value.len() != 24
            || !value
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(BAD);
        }
        let word =
            |start: usize| u32::from_str_radix(&value[start..start + 8], 16).map_err(|_| BAD);
        let identity = Self {
            vendor: word(0)?,
            high: word(8)?,
            low: word(16)?,
        };
        if !(1..=0xffff).contains(&identity.vendor) || (identity.high == 0 && identity.low == 0) {
            return Err(BAD);
        }
        Ok(identity)
    }
}

impl fmt::Display for AdapterIdentity {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            output,
            "{:08x}{:08x}{:08x}",
            self.vendor, self.high, self.low
        )
    }
}

pub(super) fn private_adapter<'de, D: Deserializer<'de>>(
    input: D,
) -> Result<Option<AdapterIdentity>, D::Error> {
    let value = <&str>::deserialize(input)?;
    value.parse().map(Some).map_err(serde::de::Error::custom)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BackendProof {
    Warp,
    Hardware(AdapterIdentity),
}

impl BackendProof {
    pub(super) fn backend(self) -> ImageBackend {
        match self {
            Self::Warp => ImageBackend::Warp,
            Self::Hardware(_) => ImageBackend::Hardware,
        }
    }
    pub(super) fn dispatched_adapter(self, dispatch: bool) -> Option<AdapterIdentity> {
        match (self, dispatch) {
            (Self::Hardware(adapter), true) => Some(adapter),
            _ => None,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelfTest {
    schema_version: u32,
    operation: String,
    backend: String,
    available: bool,
    vendor_id: u32,
    verified_samples: u64,
    #[serde(default, deserialize_with = "private_adapter")]
    adapter_identity: Option<AdapterIdentity>,
}

pub(super) struct VerifiedSelfTest {
    pub(super) samples: u64,
    pub(super) vendor_id: u32,
    pub(super) proof: BackendProof,
}

pub(super) fn self_test(
    result: crate::Report,
    backend: ImageBackend,
) -> Result<VerifiedSelfTest, String> {
    let observed: SelfTest = read_report(result)?;
    let invalid =
        || "The graphics stage did not return the exact requested backend proof.".to_owned();
    let proof = match (backend, observed.adapter_identity) {
        (ImageBackend::Warp, None) if observed.vendor_id == WARP_VENDOR => BackendProof::Warp,
        (ImageBackend::Hardware, Some(adapter)) if observed.vendor_id == adapter.vendor => {
            BackendProof::Hardware(adapter)
        }
        _ => return Err(invalid()),
    };
    if observed.schema_version != 1
        || observed.operation != "self-test"
        || observed.backend != backend.flag()
        || !observed.available
        || observed.verified_samples != SELF_TEST_SAMPLES
    {
        return Err(invalid());
    }
    Ok(VerifiedSelfTest {
        samples: observed.verified_samples,
        vendor_id: observed.vendor_id,
        proof,
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct ImageResult {
    schema_version: u32,
    status: String,
    operation: String,
    backend: String,
    dispatched: bool,
    width: u32,
    height: u32,
    pixels: u64,
    #[serde(default, deserialize_with = "private_adapter")]
    adapter_identity: Option<AdapterIdentity>,
}
pub(super) struct CompletedImage {
    pub(super) shape: PfmShape,
    pub(super) dispatched: bool,
}

impl ImageResult {
    pub(super) fn parse(result: crate::Report) -> Result<Self, String> {
        read_report(result)
    }

    pub(super) fn check(
        self,
        kind: ImageKind,
        proof: BackendProof,
        settings: ImageSettings,
    ) -> Result<CompletedImage, String> {
        let inconsistent = || {
            "Graphics completion evidence is inconsistent with the requested image operation."
                .to_owned()
        };
        if self.schema_version != 1
            || self.status != "completed"
            || self.operation != kind.operation()
            || self.backend != proof.backend().flag()
            || self.dispatched != settings.dispatched()
        {
            return Err(inconsistent());
        }
        if self.adapter_identity != proof.dispatched_adapter(self.dispatched) {
            return Err(
                "The image result did not match the verified adapter. Verify it again.".into(),
            );
        }
        let shape = PfmShape::from_receipt(self.width, self.height, self.pixels)
            .ok_or_else(inconsistent)?;
        Ok(CompletedImage {
            shape,
            dispatched: self.dispatched,
        })
    }
}

pub(super) fn read_report<T: serde::de::DeserializeOwned>(
    result: crate::Report,
) -> Result<T, String> {
    if result.output_truncated || result.diagnostics_truncated {
        return Err("The graphics stage did not supply bounded completion evidence.".into());
    }
    if !result.ok {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase", deny_unknown_fields)]
        struct Failure {
            schema_version: u32,
            status: String,
            detail: String,
        }
        if let Ok(failure) = serde_json::from_str::<Failure>(&result.diagnostics) {
            if failure.schema_version == 1
                && matches!(&*failure.status, "failed" | "invalid-arguments")
                && failure.detail.len() <= 240
                && !failure.detail.chars().any(char::is_control)
            {
                return Err(failure.detail);
            }
        }
        return Err(
            "The installed graphics stage did not complete; no output was published.".into(),
        );
    }
    serde_json::from_str(&result.output)
        .map_err(|_| "The graphics stage result did not match its fixed interface.".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(json: serde_json::Value) -> crate::Report {
        crate::Report {
            ok: true,
            exit_code: Some(0),
            output: json.to_string(),
            diagnostics: String::new(),
            output_truncated: false,
            diagnostics_truncated: false,
        }
    }

    #[test]
    fn self_test_requires_exact_backend_and_full_sample_count() {
        let mut wire = serde_json::json!({
            "schemaVersion": 1, "operation": "self-test", "backend": "warp", "available": true,
            "vendorId": 5140, "verifiedSamples": 282
        });
        let checked = self_test(outcome(wire.clone()), ImageBackend::Warp).unwrap();
        assert_eq!((checked.samples, checked.vendor_id), (282, 5140));
        assert!(self_test(outcome(wire.clone()), ImageBackend::Hardware).is_err());
        wire["verifiedSamples"] = 281.into();
        assert!(self_test(outcome(wire), ImageBackend::Warp).is_err());
    }

    #[test]
    fn completed_image_requires_real_dispatch_semantics_and_bounded_dimensions() {
        let mut wire = serde_json::json!({
            "schemaVersion": 1, "status": "completed", "operation": "mix", "backend": "warp",
            "dispatched": false, "width": 2, "height": 1, "pixels": 2
        });
        let passthrough = ImageSettings::Mix {
            detail: 1.0,
            colour: 1.0,
        };
        let mix = ImageSettings::Mix {
            detail: 0.65,
            colour: 0.25,
        };
        let checked = check_image(wire.clone(), BackendProof::Warp, passthrough).unwrap();
        assert!(!checked.dispatched);
        assert_eq!(checked.shape.dimensions(), (2, 1));
        assert!(check_image(wire.clone(), hardware(), passthrough).is_err());
        wire["dispatched"] = true.into();
        assert!(check_image(wire.clone(), BackendProof::Warp, passthrough).is_err());
        assert!(check_image(wire.clone(), BackendProof::Warp, mix).is_ok());
        wire["pixels"] = 67_108_865.into();
        assert!(check_image(wire, BackendProof::Warp, mix).is_err());
    }

    fn check_image(
        wire: serde_json::Value,
        proof: BackendProof,
        settings: ImageSettings,
    ) -> Result<CompletedImage, String> {
        ImageResult::parse(outcome(wire))?.check(ImageKind::Mix, proof, settings)
    }

    const TEST_ID: &str = "00001002fedcba9800000001";

    fn hardware() -> BackendProof {
        BackendProof::Hardware(TEST_ID.parse().unwrap())
    }

    #[test]
    fn hardware_proof_requires_private_canonical_full_identity() {
        assert_eq!(
            TEST_ID.parse::<AdapterIdentity>().unwrap().to_string(),
            TEST_ID
        );
        let mut wire = serde_json::json!({
            "schemaVersion":1, "operation":"self-test", "backend":"hardware", "available":true,
            "vendorId":4098, "verifiedSamples":282
        });
        assert!(self_test(outcome(wire.clone()), ImageBackend::Hardware).is_err());
        for rejected in [
            "00001002FEDCBA9800000001",
            "000010020000000000000000",
            "00000000fedcba9800000001",
            "00011002fedcba9800000001",
            "00001002fedcba980000000",
            "00001002fedcba9800000001 ",
        ] {
            wire["adapterIdentity"] = rejected.into();
            let error = self_test(outcome(wire.clone()), ImageBackend::Hardware)
                .err()
                .unwrap();
            assert!(!error.contains(rejected));
        }
        wire["adapterIdentity"] = TEST_ID.into();
        assert_eq!(
            self_test(outcome(wire.clone()), ImageBackend::Hardware)
                .unwrap()
                .proof,
            hardware()
        );
        wire["vendorId"] = 4318.into();
        assert!(self_test(outcome(wire.clone()), ImageBackend::Hardware).is_err());
        wire["backend"] = "warp".into();
        wire["vendorId"] = WARP_VENDOR.into();
        assert!(self_test(outcome(wire), ImageBackend::Warp).is_err());
    }

    #[test]
    fn stale_same_vendor_and_cross_vendor_receipts_cannot_publish_hardware_output() {
        let mut wire = serde_json::json!({
            "schemaVersion":1, "status":"completed", "operation":"mix", "backend":"hardware",
            "dispatched":true, "width":1, "height":1, "pixels":1
        });
        let mix = ImageSettings::Mix {
            detail: 0.5,
            colour: 0.5,
        };
        assert!(check_image(wire.clone(), hardware(), mix).is_err());
        for different in [
            "00001002fedcba9800000002",
            "000010020000000000000001",
            "000010defedcba9800000001",
        ] {
            wire["adapterIdentity"] = different.into();
            assert!(check_image(wire.clone(), hardware(), mix).is_err());
        }
        wire["adapterIdentity"] = TEST_ID.into();
        assert!(check_image(wire.clone(), hardware(), mix).is_ok());
        let passthrough = ImageSettings::Mix {
            detail: 1.0,
            colour: 1.0,
        };
        assert!(hardware().dispatched_adapter(false).is_none());
        wire["dispatched"] = false.into();
        assert!(check_image(wire.clone(), hardware(), passthrough).is_err());
        wire.as_object_mut().unwrap().remove("adapterIdentity");
        assert!(
            !check_image(wire, hardware(), passthrough)
                .unwrap()
                .dispatched
        );
    }

    #[test]
    fn adapter_revocation_requires_exact_attempt_and_typed_exit_not_error_copy() {
        let mut result = outcome(serde_json::json!({}));
        result.ok = false;
        result.output.clear();
        let adapter = TEST_ID.parse().ok();
        result.diagnostics = serde_json::json!({
            "schemaVersion":1,"status":"stale-adapter","detail":"arbitrary text is not matched"
        })
        .to_string();
        result.exit_code = Some(1);
        assert!(revoked_adapter(&result, adapter).is_none());
        result.exit_code = Some(STALE_ADAPTER_EXIT);
        assert!(revoked_adapter(&result, None).is_none());
        assert_eq!(revoked_adapter(&result, adapter), adapter);
        result.diagnostics_truncated = true;
        assert!(revoked_adapter(&result, adapter).is_none());
        result.diagnostics_truncated = false;
        result.diagnostics = serde_json::json!({
            "schemaVersion":1,"status":"failed","detail":"The verified Direct3D adapter is unavailable or changed. Verify it again."
        }).to_string();
        assert!(revoked_adapter(&result, adapter).is_none());
    }

    #[test]
    fn malformed_truncated_and_unknown_failure_evidence_never_counts_as_completion() {
        let mut bounded = outcome(serde_json::json!({}));
        bounded.diagnostics_truncated = true;
        assert!(read_report::<serde_json::Value>(bounded).is_err());
        let mut failed = outcome(serde_json::json!({}));
        failed.ok = false;
        failed.diagnostics =
            serde_json::json!({"schemaVersion":1,"status":"failed","detail":"unsafe\ntext"})
                .to_string();
        assert!(read_report::<serde_json::Value>(failed)
            .err()
            .unwrap()
            .contains("no output was published"));
        let mut unexpected = outcome(serde_json::json!({"answer": 1}));
        unexpected.output.push_str(" {}");
        assert!(read_report::<serde_json::Value>(unexpected).is_err());
    }
}
