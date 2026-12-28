use super::*;
use crate::model_store::{hub, storage::Storage, ModelStore, OwnedModelsRequest};
use std::{fs, path::PathBuf, ptr::null_mut};
use windows_sys::Win32::Security::{
    CreateWellKnownSid,
    Cryptography::{BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG},
    WinWorldSid,
};

/// Unique nonexistent application child of the *real* Windows known folder.
/// Production code creates the fixture application and store trees. The owned
/// test directory is removed after handles close, never a production path.
pub(in crate::model_store) struct FixtureRoot(PathBuf);

impl FixtureRoot {
    fn new() -> Self {
        let known = crate::windows_native::os::local_app_data()
            .expect("Windows must expose the actual Local AppData known folder");
        let mut nonce = [0u8; 16];
        // SAFETY: the system RNG writes exactly the specified live buffer.
        let status = unsafe {
            BCryptGenRandom(
                null_mut(),
                nonce.as_mut_ptr(),
                nonce.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        assert_eq!(status, 0, "generate independent model test directory name");
        let path = known.join(format!("RustyStack-ModelQA-{}", hub::lower_hex(&nonce)));
        assert_eq!(
            fs::symlink_metadata(&path).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        Self(path)
    }
}

impl Drop for FixtureRoot {
    fn drop(&mut self) {
        if private_acl(&self.0).is_ok() {
            fs::remove_dir_all(&self.0).expect("remove the private model test fixture");
        }
    }
}

pub(in crate::model_store) fn fixture_storage() -> (FixtureRoot, Storage) {
    let root = FixtureRoot::new();
    let storage =
        Storage::new(&root.0).expect("the model store must accept a genuine Local AppData child");
    (root, storage)
}

#[test]
fn creates_real_known_folder_store_under_current_account_and_never_clobbers() {
    let (fixture, storage) = fixture_storage();
    let lease = storage.lease().unwrap();
    assert!(matches!(storage.lease(), Err(e) if e.code == "busy"));

    let user = CurrentUser::query().unwrap();
    for directory in [
        fixture.0.clone(),
        storage.root.clone(),
        storage.root.join("owned"),
        storage.root.join("partial"),
    ] {
        verify_directory(&directory, &user).unwrap();
        let opened = OpenOptions::new()
            .access_mode(READ_CONTROL)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .open(directory)
            .unwrap();
        let mut security = DescriptorBuffer::<4096>::new();
        let record =
            crate::windows_acl::record::Dacl::read(security.read(&opened).unwrap()).unwrap();
        assert!(
            record.owner == user.sid_bytes(),
            "record owner differs from the token user"
        );
        assert!(record.protected);
        assert_eq!(record.count, 1);
        assert!(record.all(|entry| entry.trustee == user.sid_bytes()
            && entry.kind == crate::windows_acl::record::AceKind::Allow
            && u32::from(entry.flags) == OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE
            && entry.mask == FILE_ALL_ACCESS));
    }

    let source = storage.root.join("partial").join("source.bin");
    let destination = storage.root.join("owned").join("selected.bin");
    fs::write(&source, b"new").unwrap();
    fs::write(&destination, b"existing").unwrap();
    assert!(super::super::storage::no_replace(&source, &destination).is_err());
    assert_eq!(fs::read(destination).unwrap(), b"existing");
    assert_eq!(fs::read(source).unwrap(), b"new");
    drop(lease);
    assert!(storage.lease().is_ok());
}

#[test]
fn refuse_an_existing_directory_even_when_everyone_has_only_metadata_read() {
    let (fixture, storage) = fixture_storage();
    let user = CurrentUser::query().unwrap();
    create_directory(&fixture.0, &user, |acl| {
        let mut world = [0u32; 17];
        let mut capacity = size_of::<[u32; 17]>() as u32;
        let sid = world.as_mut_ptr().cast();
        // SAFETY: this fixture adds a metadata-read-only grant to Everyone on
        // an empty randomly named test folder. The API copies the live SID.
        unsafe {
            if CreateWellKnownSid(WinWorldSid, null_mut(), sid, &mut capacity) == 0
                || AddAccessAllowedAceEx(acl, ACL_REVISION, 0, FILE_READ_ATTRIBUTES, sid) == 0
            {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    })
    .unwrap();
    // Preflight does not reinterpret or repair an existing shell ACL.
    ModelStore::prepare_windows_shell_directory(&fixture.0).unwrap();
    let result = storage.lease();
    assert!(
        matches!(result, Err(e) if e.code == "storage" && e.message.contains("grants access outside"))
    );
    assert!(!storage.root.exists());
    assert!(
        matches!(private_acl(&fixture.0), Err(e) if e.message.contains("grants access outside"))
    );
    fs::remove_dir(&fixture.0).expect("remove only the deliberately broad empty fixture");
}

#[test]
fn classify_legacy_inherited_temp_fixture_without_identifiers() {
    fn disposition(path: &Path) -> &'static str {
        match private_acl(path) {
            Ok(()) => "private",
            Err(e) if e.message.contains("not owned") => "different-owner",
            Err(e) if e.message.contains("grants access outside") => "outside-grant",
            Err(e) if e.message.contains("not a directory") => "redirected",
            Err(_) => "acl-unverified",
        }
    }

    let temp = tempfile::tempdir().unwrap();
    let in_profile = FixtureRoot::new();
    fs::create_dir(&in_profile.0).unwrap();
    let under_profile = disposition(&in_profile.0);
    fs::remove_dir(&in_profile.0).unwrap();
    // This only compares ordinary inherited test creation, not the secure
    // production create path. Run with --nocapture to collect the receipt.
    eprintln!(
        "legacy-model-fixture-acl={} default-local-appdata-child-acl={under_profile}",
        disposition(temp.path())
    );
}

#[tokio::test]
async fn windows_known_folder_library_stays_lazy_and_rejects_non_directory() {
    let fixture = FixtureRoot::new();
    let store = ModelStore::new(&fixture.0).expect("use the real Local AppData scope");
    let root = fixture.0.join("models-v1");
    let owned = root.join("owned");
    let list = || store.list_owned(OwnedModelsRequest::default());

    assert!(list().await.unwrap().items.is_empty());
    assert!(
        !fixture.0.exists(),
        "an unopened model library must remain lazy"
    );

    // The app directory itself is a distinct boundary. Do not return an
    // empty library merely because a file has no models-v1 child.
    let marker = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&fixture.0)
        .unwrap();
    let blocked = list().await.map(|page| page.items);
    drop(marker);
    fs::remove_file(&fixture.0).unwrap();
    assert_eq!(blocked.unwrap_err().code, "storage");
    assert!(list().await.unwrap().items.is_empty());
    assert!(!fixture.0.exists());

    // Let the real writer establish the permissions then confirm that the
    // read-only API does not open a write transaction in the resulting store.
    drop(store.inner.storage.lease().unwrap());
    fs::remove_file(root.join("store.lock")).unwrap();
    assert!(list().await.unwrap().items.is_empty());
    assert!(!root.join("store.lock").exists());

    fs::remove_dir(&owned).unwrap();
    fs::write(&owned, b"not a directory").unwrap();
    assert_eq!(list().await.unwrap_err().code, "storage");
    assert_eq!(fs::read(&owned).unwrap(), b"not a directory");
    drop(store);
    let path = fixture.0.clone();
    drop(fixture);
    assert!(
        !path.exists(),
        "remove only the actual Windows model test fixture"
    );
}

#[tokio::test]
async fn first_shell_preparation_leaves_models_lazy_and_existing_descriptor_unchanged() {
    let fixture = FixtureRoot::new();
    let root = fixture.0.join("models-v1");
    assert!(!fixture.0.exists());

    ModelStore::prepare_windows_shell_directory(&fixture.0).unwrap();
    verify_directory(&fixture.0, &CurrentUser::query().unwrap()).unwrap();
    let descriptor = || {
        let directory = open_directory(&fixture.0).unwrap();
        let mut bytes = DescriptorBuffer::<4096>::new();
        bytes.read(&directory).unwrap().to_vec()
    };
    let initial = descriptor();
    let record = crate::windows_acl::record::Dacl::read(&initial).unwrap();
    assert!(record.protected);
    assert!(
        record.owner == CurrentUser::query().unwrap().sid_bytes(),
        "shell directory owner differs from the current account"
    );
    assert_eq!(record.count, 1);

    let store = ModelStore::new(&fixture.0).unwrap();
    assert!(store
        .list_owned(OwnedModelsRequest::default())
        .await
        .unwrap()
        .items
        .is_empty());
    ModelStore::prepare_windows_shell_directory(&fixture.0).unwrap();
    assert!(
        initial == descriptor(),
        "existing shell descriptor was changed"
    );
    assert!(
        !root.exists(),
        "shell preparation and listing must not create model storage"
    );

    // Existing legitimate model namespaces keep their original location and
    // contents; rerunning shell bootstrap neither reinitializes nor migrates them.
    drop(store.inner.storage.lease().unwrap());
    let partial_marker = root.join("partial").join("shell-fixture-marker");
    fs::write(&partial_marker, b"existing owned fixture").unwrap();
    ModelStore::prepare_windows_shell_directory(&fixture.0).unwrap();
    assert!(
        initial == descriptor(),
        "existing shell descriptor was changed"
    );
    assert_eq!(fs::read(partial_marker).unwrap(), b"existing owned fixture");
}

#[test]
fn shell_preparation_never_replaces_a_wrong_type_existing_leaf() {
    let fixture = FixtureRoot::new();
    fs::write(&fixture.0, b"occupied fixture").unwrap();
    assert_eq!(
        ModelStore::prepare_windows_shell_directory(&fixture.0)
            .unwrap_err()
            .code,
        "storage"
    );
    assert_eq!(fs::read(&fixture.0).unwrap(), b"occupied fixture");
    fs::remove_file(&fixture.0).unwrap();
}

#[test]
fn absent_shell_is_not_an_empty_library_under_invalid_windows_ancestors() {
    let fixture = FixtureRoot::new();
    ModelStore::prepare_windows_shell_directory(&fixture.0).unwrap();

    // Exercise handle_page's parent checks under an owned synthetic tree,
    // not by changing the account's known folder or any system setting.
    let parent = fixture.0.join("test-parent");
    let store = Storage {
        root: parent.join("shell").join("models-v1"),
    };
    assert_eq!(store.list(None).unwrap_err().code, "storage");
    assert!(!parent.exists());

    fs::write(&parent, b"wrong type owned fixture").unwrap();
    assert_eq!(store.list(None).unwrap_err().code, "storage");
    assert_eq!(fs::read(&parent).unwrap(), b"wrong type owned fixture");

    fs::remove_file(&parent).unwrap();
    ensure_private_dir(&parent).unwrap();
    let page = store.list(None).unwrap();
    assert!(page.items.is_empty() && page.next_cursor.is_none());
    assert!(!parent.join("shell").exists());
}
