//! Validate the fixed subprocess wire contract before displaying backend
//! evidence or using dimensions to inspect the staged output.
use super::{files::PfmShape, ImageBackend, ImageKind, ImageSettings};
use serde::Deserialize;

const SELF_TEST_SAMPLES: u64 = 282;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct SelfTest {
    schema_version: u32,
    operation: String,
    backend: String,
    available: bool,
    vendor_id: u32,
    verified_samples: u64,
}

pub(super) struct VerifiedSelfTest {
    pub(super) samples: u64,
    pub(super) vendor_id: u32,
}

pub(super) fn self_test(
    result: crate::Report,
    backend: ImageBackend,
) -> Result<VerifiedSelfTest, String> {
    let observed: SelfTest = read_report(result)?;
    if observed.schema_version != 1
        || observed.operation != "self-test"
        || observed.backend != backend.flag()
        || !observed.available
        || observed.verified_samples != SELF_TEST_SAMPLES
        || !(1..=0xffff).contains(&observed.vendor_id)
    {
        return Err("The graphics stage did not return the exact requested backend proof.".into());
    }
    Ok(VerifiedSelfTest {
        samples: observed.verified_samples,
        vendor_id: observed.vendor_id,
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
        backend: ImageBackend,
        settings: ImageSettings,
    ) -> Result<CompletedImage, String> {
        let inconsistent = || {
            "Graphics completion evidence is inconsistent with the requested image operation."
                .to_owned()
        };
        if self.schema_version != 1
            || self.status != "completed"
            || self.operation != kind.operation()
            || self.backend != backend.flag()
            || self.dispatched != settings.dispatched()
        {
            return Err(inconsistent());
        }
        let shape = PfmShape::from_receipt(self.width, self.height, self.pixels)
            .ok_or_else(inconsistent)?;
        Ok(CompletedImage {
            shape,
            dispatched: self.dispatched,
        })
    }
}

fn read_report<T: serde::de::DeserializeOwned>(result: crate::Report) -> Result<T, String> {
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
        let checked = check_image(wire.clone(), ImageBackend::Warp, passthrough).unwrap();
        assert!(!checked.dispatched);
        assert_eq!(checked.shape.dimensions(), (2, 1));
        assert!(check_image(wire.clone(), ImageBackend::Hardware, passthrough).is_err());
        wire["dispatched"] = true.into();
        assert!(check_image(wire.clone(), ImageBackend::Warp, passthrough).is_err());
        assert!(check_image(wire.clone(), ImageBackend::Warp, mix).is_ok());
        wire["pixels"] = 67_108_865.into();
        assert!(check_image(wire, ImageBackend::Warp, mix).is_err());
    }

    fn check_image(
        wire: serde_json::Value,
        backend: ImageBackend,
        settings: ImageSettings,
    ) -> Result<CompletedImage, String> {
        ImageResult::parse(outcome(wire))?.check(ImageKind::Mix, backend, settings)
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
