use super::{profile_error, Unavailable};
use crate::{
    inference_service::{
        ServiceError, ServiceFingerprint, ServiceSettings, StoppedServiceEvidence,
        RUSTY_LLAMA_ARCHIVE_SHA256, RUSTY_LLAMA_SOURCE_REVISION,
    },
    inference_tuning::{
        host_scope, Backend, Fingerprint, Parameter, Profile, Setting, SupportedParameter, Target,
    },
    model_store::OwnedModel,
};
use sha2::{Digest, Sha256};

pub(super) fn pinned(fp: &ServiceFingerprint) -> bool {
    fp.source_revision == RUSTY_LLAMA_SOURCE_REVISION
        && fp.artifact_sha256 == RUSTY_LLAMA_ARCHIVE_SHA256
}
pub(super) fn selection_id(stopped: &StoppedServiceEvidence) -> Result<String, ServiceError> {
    let id = stopped
        .fingerprint
        .model_id
        .strip_prefix("gguf-")
        .filter(|value| {
            value.len() == 64
                && value
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
        .ok_or_else(|| profile_error(Unavailable::InvalidEvidence))?;
    let mut hash = Sha256::new();
    hash.update(b"rusty-tuning-model-generation-v1\0");
    hash.update(id.as_bytes());
    hash.update(stopped.service_id.as_bytes());
    Ok(format!(
        "native-{}",
        crate::inference_tuning::lower_hex(&hash.finalize())
    ))
}

pub(super) fn verify_benchmark_context(
    evidence: &StoppedServiceEvidence,
) -> Result<(), Unavailable> {
    if evidence.fingerprint.model_training_context_unverified {
        return Err(Unavailable::ModelTrainingContextUnverified);
    }
    crate::inference_tuning::check_slot_context(
        evidence.observed_slot_context_tokens,
        evidence.fingerprint.model_training_context_tokens,
    )
}

pub(super) fn target(
    evidence: &StoppedServiceEvidence,
    model: &OwnedModel,
    scope: host_scope::Scope,
    context: u32,
) -> Result<Target, Unavailable> {
    let fp = &evidence.fingerprint;
    if !pinned(fp) || fp.model_id != model.handle.as_str() {
        return Err(Unavailable::IdentityChanged);
    }
    let id = selection_id(evidence).map_err(|_| Unavailable::InvalidEvidence)?;
    // The handle suffix is the versioned model manifest digest. The
    // verified per-file weight digests are individual fields in that manifest.
    let model_receipt_sha256 = model
        .handle
        .as_str()
        .strip_prefix("gguf-")
        .ok_or(Unavailable::InvalidEvidence)?
        .to_owned();
    let baseline = Profile {
        settings: [
            (Parameter::CpuThreads, fp.settings.cpu_threads),
            (Parameter::GpuLayers, fp.settings.gpu_layers),
        ]
        .into_iter()
        .filter_map(|(parameter, value)| {
            Some(Setting {
                parameter,
                value: value?,
            })
        })
        .collect(),
    };
    let parameters = thread_choices(fp.settings, scope.logical_cpus);
    // Repository title is remote data: never render it as markup; prefer the
    // actual stable handle if the human-readable field cannot fit.
    let name = [&model.repo, &model.variant.label]
        .into_iter()
        .find(|s| {
            !s.is_empty() && s.len() <= 160 && s.trim() == *s && !s.chars().any(char::is_control)
        })
        .cloned()
        .unwrap_or_else(|| fp.model_id.clone());
    let target = Target {
        id,
        model: name,
        backend: Backend::LlamaCpp,
        runtime: format!(
            "Rusty Llama · owner build 8317454b · ROCm 7.2.1 · {}",
            fp.prompt_format.format().label()
        ),
        device: scope.device,
        fingerprint: Fingerprint {
            model_receipt_sha256,
            runtime_sha256: fp.artifact_sha256.to_owned(),
            hardware_sha256: scope.hardware,
            environment_sha256: fp.gpu_scope_sha256.clone(),
        },
        max_context_tokens: context,
        observed_slot_context_tokens: evidence.observed_slot_context_tokens,
        model_training_context_tokens: fp.model_training_context_tokens,
        model_file_bytes: model.variant.bytes,
        baseline,
        parameters,
    };
    target
        .verified()
        .then_some(target)
        .ok_or(Unavailable::InvalidEvidence)
}

fn thread_choices(settings: ServiceSettings, logical_cpus: u32) -> Vec<SupportedParameter> {
    let Some(threads) = settings
        .cpu_threads
        .filter(|threads| *threads > 1 && *threads <= logical_cpus)
    else {
        return Vec::new();
    };
    let mut values = vec![1];
    if threads / 2 > 1 {
        values.push(threads / 2);
    }
    values.push(threads);
    vec![SupportedParameter {
        parameter: Parameter::CpuThreads,
        values,
    }]
}

pub(super) fn admitted_settings(
    target: &Target,
    baseline: ServiceSettings,
    profile: &Profile,
) -> Result<ServiceSettings, Unavailable> {
    if profile == &target.baseline {
        return Ok(baseline);
    }
    let threads = profile
        .value(Parameter::CpuThreads)
        .ok_or(Unavailable::InvalidEvidence)?;
    let previous = baseline.cpu_threads.ok_or(Unavailable::InvalidEvidence)?;
    if threads >= previous
        || !target.parameters.iter().any(|setting| {
            setting.parameter == Parameter::CpuThreads && setting.values.contains(&threads)
        })
        || profile != &target.baseline.switched(Parameter::CpuThreads, threads)
    {
        return Err(Unavailable::InvalidEvidence);
    }
    Ok(ServiceSettings {
        cpu_threads: Some(threads),
        ..baseline
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_do_not_invent_threads_or_offload_settings() {
        let settings = ServiceSettings {
            context_size: Some(4096),
            gpu_layers: Some(12),
            cpu_threads: Some(8),
        };
        assert_eq!(thread_choices(settings, 8)[0].values, [1, 4, 8]);
        assert!(thread_choices(settings, 7).is_empty());
        assert!(thread_choices(ServiceSettings::default(), 8).is_empty());
        assert_eq!(
            thread_choices(
                ServiceSettings {
                    cpu_threads: Some(2),
                    ..settings
                },
                8
            )[0]
            .values,
            [1, 2]
        );
    }

    #[test]
    fn change_selection_derives_from_stopped_generation_and_admits_only_its_cpu_axis() {
        let settings = ServiceSettings {
            context_size: Some(4096),
            gpu_layers: Some(12),
            cpu_threads: Some(8),
        };
        let service = StoppedServiceEvidence {
            service_id: "fixture-old".into(),
            observed_slot_context_tokens: Some(2048),
            fingerprint: ServiceFingerprint {
                source_revision: RUSTY_LLAMA_SOURCE_REVISION,
                artifact_sha256: RUSTY_LLAMA_ARCHIVE_SHA256,
                model_id: format!("gguf-{}", "ab".repeat(32)),
                model_training_context_tokens: None,
                model_training_context_unverified: false,
                settings,
                prompt_format: crate::inference_service::PromptFormatProof::explicit_fixture(
                    crate::inference_service::BuiltInPromptFormat::ChatMl,
                ),
                gpu_scope_sha256: "cd".repeat(32),
            },
        };
        let model: OwnedModel = serde_json::from_value(serde_json::json!({
            "handle": service.fingerprint.model_id,
            "repo": "fixture/known-model",
            "revision": "a".repeat(40),
            "license": "mit",
            "variant": {
                "id": format!("variant-{}", "ab".repeat(32)),
                "label": "fixture",
                "format": "gguf",
                "bytes": 32,
                "files": [{"name": "fixture.gguf", "bytes": 32, "sha256": "01".repeat(32)}],
                "downloadable": true
            },
            "integrity": "verified",
            "storageScope": "appUserData"
        }))
        .unwrap();
        let scope = || host_scope::Scope {
            hardware: "ef".repeat(32),
            device: "fixture host".into(),
            logical_cpus: 8,
        };
        use super::super::ContextReview;
        let mut scoped = service.clone();
        scoped.fingerprint.model_training_context_tokens = Some(8192);
        assert_eq!(verify_benchmark_context(&scoped), Ok(()));
        scoped.fingerprint.model_training_context_unverified = true;
        assert_eq!(
            verify_benchmark_context(&scoped),
            Err(Unavailable::ModelTrainingContextUnverified)
        );
        assert_eq!(
            ContextReview::ModelEvaluation.accept_context(&scoped),
            Ok(())
        );
        assert_eq!(
            ContextReview::Benchmark.accept_context(&scoped),
            Err(Unavailable::ModelTrainingContextUnverified)
        );
        scoped.fingerprint.model_training_context_unverified = false;
        scoped.fingerprint.model_training_context_tokens = Some(1024);
        assert_eq!(
            verify_benchmark_context(&scoped),
            Err(Unavailable::SlotContextInconsistent)
        );
        assert_eq!(
            ContextReview::Benchmark.accept_context(&scoped),
            Err(Unavailable::SlotContextInconsistent)
        );
        assert_eq!(
            ContextReview::ModelEvaluation.accept_context(&scoped),
            Ok(())
        );
        scoped.fingerprint.model_training_context_tokens = Some(8192);
        let current = target(&scoped, &model, scope(), 4096).unwrap();
        assert_eq!(current.max_context_tokens, 4096);
        assert_eq!(current.observed_slot_context_tokens, Some(2048));
        assert_eq!(current.model_training_context_tokens, Some(8192));
        assert_eq!(current.benchmark_total_tokens(), 2047);
        let fingerprint = serde_json::to_value(&current.fingerprint).unwrap();
        assert_eq!(fingerprint["modelReceiptSha256"], "ab".repeat(32));
        assert_ne!(
            fingerprint["modelReceiptSha256"],
            model.variant.files[0].sha256
        );
        assert!(fingerprint.get("modelSha256").is_none());
        let mut different = model.clone();
        different.handle =
            crate::model_store::ModelHandle::parse(&format!("gguf-{}", "de".repeat(32))).unwrap();
        assert_eq!(
            target(&service, &different, scope(), 4096),
            Err(Unavailable::IdentityChanged),
        );
        assert!(current.verified());
        let next = StoppedServiceEvidence {
            service_id: "fixture-new".into(),
            ..service
        };
        assert_ne!(current.id, selection_id(&next).unwrap());
        assert_eq!(
            admitted_settings(&current, settings, &current.baseline),
            Ok(settings)
        );
        let candidate = current.baseline.switched(Parameter::CpuThreads, 4);
        assert_eq!(
            ContextReview::ModelEvaluation.accept_profile(&current.baseline, &current.baseline),
            Ok(())
        );
        assert_eq!(
            ContextReview::ModelEvaluation.accept_profile(&current.baseline, &candidate),
            Err(Unavailable::InvalidEvidence)
        );
        assert_eq!(
            admitted_settings(&current, settings, &candidate),
            Ok(ServiceSettings {
                cpu_threads: Some(4),
                ..settings
            })
        );
        assert_eq!(
            admitted_settings(
                &current,
                settings,
                &candidate.switched(Parameter::GpuLayers, 0)
            ),
            Err(Unavailable::InvalidEvidence)
        );
        assert_eq!(
            admitted_settings(
                &current,
                settings,
                &candidate.switched(Parameter::CpuThreads, 9)
            ),
            Err(Unavailable::InvalidEvidence)
        );
        assert_eq!(
            admitted_settings(
                &current,
                settings,
                &candidate.switched(Parameter::CpuThreads, 7)
            ),
            Err(Unavailable::InvalidEvidence)
        );
    }
}
