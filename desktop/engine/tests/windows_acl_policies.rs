//! Exercise the shared production policies on Linux, and the actual model
//! store boundary under the native runner's Windows token.
//!
//! Windows unit tests already compile these policies with their real module
//! parents, and separately run the real graphics OutputStage tests. Avoid
//! running a second copy of the portable byte fixtures on Windows.

#[cfg(target_os = "linux")]
#[path = "../src/windows_acl/record.rs"]
pub(crate) mod record;

#[cfg(target_os = "linux")]
mod windows_acl {
    pub(crate) use super::record;
}

#[cfg(target_os = "linux")]
#[path = "../src/model_store/win_storage/acl_policy.rs"]
mod model_acl;

#[cfg(target_os = "linux")]
#[path = "../src/windows_native/graphics/files/output_stage/owner_acl.rs"]
mod graphics_acl;

#[cfg(windows)]
#[tokio::test]
async fn windows_runner_token_checks_fresh_local_app_data_and_rejects_non_directory() {
    use rusty_stack_desktop_engine::model_store::{ModelStore, OwnedModelsRequest};
    use std::{env, fs, path::PathBuf};

    // Environment is only a fixture location: production ModelStore::new
    // itself verifies the parent against the native Windows Known Folder.
    let local_app_data = PathBuf::from(env::var_os("LOCALAPPDATA").expect("runner LocalAppData"));
    let temporary = tempfile::Builder::new()
        .prefix(".rusty-model-acl-qa-")
        .tempdir_in(&local_app_data)
        .expect("unique Windows runner fixture under LocalAppData");
    let app_data = temporary.path().to_owned();
    let store = ModelStore::new(&app_data).expect("native LocalAppData device and parent");
    let root = app_data.join("models-v1");
    let owned = root.join("owned");
    let list = || store.list_owned(OwnedModelsRequest::default());

    assert!(list().await.unwrap().items.is_empty());
    assert!(!root.exists(), "an unopened model library must remain lazy");

    // Inherit the actual runner's existing per-user folder policy. No test
    // ACL, privilege changes or environment overrides manufacture acceptance.
    fs::create_dir_all(&owned).expect("ordinary fixture directory creation");
    assert!(list()
        .await
        .expect("validate the real app, root and owned ACLs")
        .items
        .is_empty());
    assert!(
        !root.join("store.lock").exists(),
        "offline listing did not write a transaction"
    );
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);

    fs::remove_dir(&owned).unwrap();
    fs::write(&owned, b"test fixture: not a directory").unwrap();
    assert_eq!(
        list()
            .await
            .expect_err("store must reject an owned root that isn't a directory")
            .code,
        "storage",
    );
    assert_eq!(fs::read(&owned).unwrap(), b"test fixture: not a directory");
    drop(store);
    temporary
        .close()
        .expect("remove only the fixture owned by this test");
    assert!(!app_data.exists());
}
