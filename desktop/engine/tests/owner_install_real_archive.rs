#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

//! Run explicitly with the real authenticated 8317454b owner archive and a
//! disposable private TMPDIR. No network, programs, deployment or model execution.
use rusty_stack_desktop_engine::{
    inference_service::{
        owner_install::{self as install, Published},
        Availability, Backend, InferenceServices, Verification,
    },
    Host,
};
use std::{env, fs, io::ErrorKind, os::unix::fs::PermissionsExt, path::PathBuf};
use tokio::sync::watch;

#[tokio::test]
#[ignore = "requires locally held exact owner release archive"]
async fn owner_archive_install_advances_real_inventory_and_verification() {
    let source = PathBuf::from(
        env::var_os("RUSTY_LOCAL_OWNER_INSTALL_ARCHIVE").expect("absolute immutable fixture path"),
    );
    assert!(source.is_absolute());
    assert_eq!(fs::metadata(&source).unwrap().len(), install::ARCHIVE_BYTES);

    let home = tempfile::tempdir().unwrap();
    let home_path = home.path().to_owned();
    let managed = home_path.join(".mlstack/components/llama-cpp");
    let services = InferenceServices::new(Host::Linux, home_path.clone());
    assert_eq!(
        services.inventory().await.backends[0].state,
        Availability::Missing
    );
    let review = install::review(&home_path).unwrap();
    assert_eq!(review.destination, managed);
    assert!(!review.existing && !managed.exists());

    let stopped = install::install::<fs::File>(
        &home_path,
        || panic!("early stop opened source"),
        || true,
        |_| {},
    );
    assert_eq!(stopped.unwrap_err().kind(), ErrorKind::Interrupted);
    assert_eq!(
        services.inventory().await.backends[0].state,
        Availability::Missing
    );
    let outcome = tokio::task::spawn_blocking({
        let home_path = home_path.clone();
        move || {
            let target = install::review_target(&home_path)?;
            install::install_reviewed(
                &home_path,
                target,
                || fs::File::open(source),
                || false,
                |_| {},
            )
        }
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(outcome, Published::Complete);
    let scan = services.inventory().await;
    assert_eq!(scan.backends[0].backend, Backend::RustyLlama);
    assert_eq!(scan.backends[0].state, Availability::Detected);

    let stopped = watch::channel(false);
    let verified = services.verify_runtime(stopped.1).await.unwrap();
    assert_eq!(verified.state, Availability::Available);
    let provenance = verified.provenance.unwrap();
    assert_eq!(provenance.verification, Verification::PinnedArtifact);
    assert_eq!(
        provenance.artifact_sha256,
        "2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7"
    );
    assert!(!services.has_active_worker());
    for name in ["llama-cli", "llama-bench", "llama-server"] {
        assert_eq!(
            fs::metadata(managed.join("bin").join(name))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
    }
    assert_eq!(fs::read(managed.join("LICENSE")).unwrap().len(), 1078);
    assert_eq!(
        fs::read(managed.join("THIRD_PARTY_NOTICES")).unwrap().len(),
        2204
    );
}

/// The operator supplies the independently expected host observation, not the
/// result itself. A remapped/unknown host must never count as a positive.
/// Unlike the Chromium IPC fixture or raw loader harness this exercises the
/// public production engine method, but it is not an installed GUI journey.
#[tokio::test]
#[ignore = "requires exact owner archive and an independently classified disposable QA host"]
async fn actual_archive_file_verification_does_not_imply_loader_readiness() {
    use rusty_stack_desktop_engine::inference_service::RuntimeDependencyState;

    let expected = match env::var("RUSTY_QA_EXPECT_OWNER_DEPENDENCIES").as_deref() {
        Ok("unverified") => RuntimeDependencyState::Unverified,
        Ok("missingRocmDependency") => RuntimeDependencyState::MissingRocmDependency,
        Ok("abiVersionRejected") => RuntimeDependencyState::AbiVersionRejected,
        Ok("resolvedAtCheck") => RuntimeDependencyState::ResolvedAtCheck,
        _ => panic!("set the independently expected local-host dependency result"),
    };
    let source = PathBuf::from(
        env::var_os("RUSTY_LOCAL_OWNER_INSTALL_ARCHIVE").expect("held owner archive"),
    );
    assert!(source.is_absolute());
    let home = tempfile::tempdir().unwrap();
    let target_home = home.path().to_owned();
    let native = InferenceServices::new(Host::Linux, target_home.clone());
    let (_hold, stay) = watch::channel(false);
    assert_eq!(
        native
            .check_runtime_dependencies(stay.clone())
            .await
            .unwrap()
            .state,
        RuntimeDependencyState::MissingPinnedRuntime
    );
    let published = tokio::task::spawn_blocking(move || {
        let reviewed = install::review_target(&target_home)?;
        install::install_reviewed(
            &target_home,
            reviewed,
            || fs::File::open(source),
            || false,
            |_| {},
        )
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(published, Published::Complete);
    let files = native.verify_runtime(stay.clone()).await.unwrap();
    assert_eq!(files.state, Availability::Available);
    assert_eq!(
        files.provenance.unwrap().verification,
        Verification::PinnedArtifact
    );
    let actual = native.check_runtime_dependencies(stay).await.unwrap();
    println!(
        "Verified pinned files; separate native loader receipt: {:?} / {:?}",
        actual.state, actual.missing_dependency
    );
    assert_eq!(
        actual.state, expected,
        "an unexpected host result is not a qualified receipt"
    );
    assert!(!native.has_active_worker());
}
