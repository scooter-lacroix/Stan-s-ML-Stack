#[cfg(target_os = "linux")]
use super::storage::Storage;
#[cfg(windows)]
use super::win_storage::tests::fixture_storage;
use super::{
    download::{self, ArtifactSource},
    hub, storage, *,
};
use std::{cell::RefCell, fs::File, io::Write, sync::atomic::AtomicBool};
use ureq::{http::Response, Body};

fn metadata_string(out: &mut Vec<u8>, data: &[u8]) {
    out.extend((data.len() as u64).to_le_bytes());
    out.extend(data);
}
fn g(model: &[u8], index: usize, shards: usize) -> Vec<u8> {
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend(1u64.to_le_bytes());
    data.extend(if shards == 1 { 1u64 } else { 3u64 }.to_le_bytes());
    metadata_string(&mut data, b"general.architecture");
    data.extend(8u32.to_le_bytes());
    metadata_string(&mut data, model);
    if shards > 1 {
        for (key, n) in [(b"split.no".as_slice(), index), (b"split.count", shards)] {
            metadata_string(&mut data, key);
            data.extend(2u32.to_le_bytes());
            data.extend((n as u16).to_le_bytes());
        }
    }
    data.extend(b"synthetic data only, not loadable tensors");
    data
}
fn plan(data: &[Vec<u8>]) -> DownloadPlan {
    let count = data.len();
    let files = data
        .iter()
        .enumerate()
        .map(|(i, chunk)| ModelFile {
            name: if count == 1 {
                "fixture.gguf".into()
            } else {
                format!("test/fixture-{:05}-of-{count:05}.gguf", i + 1)
            },
            bytes: chunk.len() as u64,
            sha256: hub::digest(chunk),
        })
        .collect::<Vec<_>>();
    let repo = "unsloth/test".to_owned();
    let revision = "a".repeat(40);
    let license = "apache-2.0".to_owned();
    let architecture = Some("llama".into());
    let variant = ModelVariant {
        id: hub::variant_id(&repo, &revision, Some(&license), &architecture, &files),
        label: "Fixture".into(),
        format: Format::Gguf,
        quantization: None,
        bytes: files.iter().map(|f| f.bytes).sum(),
        files,
        downloadable: true,
        reason: None,
        architecture,
        context_length: Some(4096),
        parameters: None,
    };
    DownloadPlan {
        review_id: ReviewId::from_digest(&"b".repeat(64)),
        repo,
        revision,
        license,
        publisher: Publisher::Unsloth,
        variant,
        free_bytes: u64::MAX,
        required_bytes: 0,
        resumable_bytes: 0,
        owned: false,
        storage_scope: StorageScope::current(),
    }
}
struct Fixture {
    bytes: Vec<Vec<u8>>,
    requests: RefCell<Vec<(u64, bool)>>,
    tag: &'static str,
    override_byte: bool,
}
impl ArtifactSource for Fixture {
    fn fetch(
        &self,
        model: &OwnedModel,
        file: &ModelFile,
        begin: u64,
        end: u64,
        tag: Option<&str>,
    ) -> Result<Response<Body>> {
        self.requests
            .borrow_mut()
            .push((begin, tag == Some(self.tag)));
        let n = model.variant.files.iter().position(|f| f == file).unwrap();
        let mut bytes = self.bytes[n][begin as usize..=end as usize].to_vec();
        if self.override_byte {
            *bytes.last_mut().unwrap() ^= 1;
        }
        let body = Body::builder().data(bytes);
        Ok(Response::builder()
            .status(206)
            .header("etag", self.tag)
            .header("content-length", end - begin + 1)
            .header(
                "content-range",
                format!("bytes {begin}-{end}/{}", file.bytes),
            )
            .body(body)
            .unwrap())
    }
}
#[cfg(target_os = "linux")]
fn fixture_storage() -> (tempfile::TempDir, Storage) {
    let tmp = tempfile::tempdir().unwrap();
    let store = Storage::new(tmp.path()).unwrap();
    (tmp, store)
}
const TAG: &str = "\"exact-object-tag\"";

#[test]
fn synthetic_split_is_not_listed_until_all_shards_are_rehashed_and_published() {
    let (_fixture, storage) = fixture_storage();
    let local_data = [g(b"llama", 0, 2), g(b"llama", 1, 2)];
    let review = plan(&local_data);
    let handle = review.variant.id.handle();
    let source = Fixture {
        bytes: local_data.into(),
        requests: RefCell::default(),
        tag: TAG,
        override_byte: false,
    };
    assert!(storage.list(None).unwrap().items.is_empty());
    let events = RefCell::new(Vec::new());
    let committed = download::execute(
        &storage,
        &source,
        review.clone(),
        &AtomicBool::new(false),
        &|p| {
            events.borrow_mut().push(p);
            true
        },
    )
    .unwrap();
    assert_eq!(committed.integrity, Integrity::Verified);
    assert_eq!(
        storage.list(None).unwrap().items[0].integrity,
        Integrity::NotChecked
    );
    let canceled = storage.resolve_cancelable(&handle, || true);
    assert!(matches!(canceled,Err(error) if error.code=="verifyCancelled"));
    let reads = std::cell::Cell::new(0);
    let interrupted = storage.resolve_cancelable(&handle, || {
        reads.set(reads.get() + 1);
        reads.get() >= 3
    });
    assert!(matches!(interrupted,Err(error) if error.code=="verifyCancelled"));
    let resolved = storage.resolve(&handle).unwrap();
    assert_eq!(
        resolved.entrypoint().file_name().unwrap(),
        "fixture-00001-of-00002.gguf"
    );
    assert_eq!(events.borrow().last().unwrap().bytes, review.variant.bytes);
    let before = source.requests.borrow().len();
    let repeat = download::execute(&storage, &source, review, &AtomicBool::new(false), &|_| {
        true
    })
    .unwrap();
    assert_eq!(repeat.handle, handle);
    assert_eq!(
        source.requests.borrow().len(),
        before,
        "verified existing model does not get overwritten"
    );
    assert_eq!(
        storage.owned_metadata(&handle).unwrap().integrity,
        Integrity::NotChecked
    );
    let path = resolved.entrypoint().to_owned();
    drop(resolved);
    File::options()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(b"x")
        .unwrap();
    assert!(storage.resolve(&handle).is_err());
}

#[test]
fn resumes_only_matching_staged_range_then_rehashes_whole_file() {
    let (_fixture, storage) = fixture_storage();
    let data = g(b"llama", 0, 1);
    let review = plan(std::slice::from_ref(&data));
    let handle = review.variant.id.handle();
    {
        let _lease = storage.lease().unwrap();
        let stage = storage.stage(&handle);
        storage::owned_dir(&stage).unwrap();
        storage::regular_open(&stage.join(storage::part_name(0)), false, true)
            .unwrap()
            .write_all(&data[..17])
            .unwrap();
        storage::write_resume(&stage, 0, Some(TAG)).unwrap();
    }
    let wrong = Fixture {
        bytes: vec![data.clone()],
        requests: RefCell::default(),
        tag: "\"wrong-object-tag\"",
        override_byte: false,
    };
    assert_eq!(
        download::execute(
            &storage,
            &wrong,
            review.clone(),
            &AtomicBool::new(false),
            &|_| true
        )
        .unwrap_err()
        .code,
        "rangeNotVerified"
    );
    assert!(storage.list(None).unwrap().items.is_empty());
    let correct = Fixture {
        bytes: vec![data],
        requests: RefCell::default(),
        tag: TAG,
        override_byte: false,
    };
    download::execute(&storage, &correct, review, &AtomicBool::new(false), &|p| {
        assert_eq!(p.resumed_bytes, 17);
        true
    })
    .unwrap();
    assert_eq!(*correct.requests.borrow(), [(17, true)]);
    assert!(storage.resolve(&handle).is_ok());
}

#[test]
fn exact_owned_generation_reuse_is_cancellable_without_fetch_or_mutation() {
    let (_fixture, storage) = fixture_storage();
    let mut data = g(b"llama", 0, 1);
    data.resize(data.len() + 192 * 1024, 0x52);
    let review = plan(std::slice::from_ref(&data));
    let source = Fixture {
        bytes: vec![data.clone()],
        requests: RefCell::default(),
        tag: TAG,
        override_byte: false,
    };

    // This review's original plan did not contain the model. A cooperating
    // instance can publish the same exact generation before it is applied.
    let initial = download::execute(
        &storage,
        &source,
        review.clone(),
        &AtomicBool::new(false),
        &|_| true,
    )
    .unwrap();
    let leaf = storage
        .resolve(&initial.handle)
        .unwrap()
        .entrypoint()
        .to_owned();
    let fetched = source.requests.borrow().len();
    assert!(!storage.stage(&initial.handle).exists());
    let cancel = AtomicBool::new(false);
    let progress = RefCell::new(Vec::new());

    storage::READ_BYTES.set(0);
    let stopped = download::execute(&storage, &source, review.clone(), &cancel, &|tick| {
        progress.borrow_mut().push(tick);
        // Accept cancellation as soon as the real worker announces this
        // phase, without racing a wall-clock timer or scheduling a network.
        cancel.store(true, Ordering::Release);
        true
    });
    assert_eq!(
        stopped
            .as_ref()
            .map(|receipt| receipt.integrity)
            .map_err(|e| e.code),
        Err("cancelled"),
        "a cancellation accepted during the existing-file check must not become verified"
    );
    assert_eq!(
        storage::READ_BYTES.get(),
        0,
        "stop before reading weight bytes"
    );
    let events = progress.take();
    assert_eq!(events.len(), 1);
    assert!(matches!(events[0].stage, DownloadStage::Verifying));
    assert_eq!(events[0].review_id, review.review_id);
    assert_eq!(events[0].total_bytes, review.variant.bytes);
    assert_eq!((events[0].bytes, events[0].resumed_bytes), (0, 0));
    assert_eq!(source.requests.borrow().len(), fetched);
    assert_eq!(std::fs::read(&leaf).unwrap(), data);
    assert!(!storage.stage(&initial.handle).exists());

    assert!(matches!(
        download::execute(&storage, &source, review.clone(), &AtomicBool::new(false), &|_| false),
        Err(e) if e.code == "cancelled"
    ));
    assert_eq!(
        storage::READ_BYTES.get(),
        0,
        "an abandoned view cannot start the rehash"
    );

    // An explicit caller with a good channel still gets a fresh integrity
    // result from real stored bytes, without issuing another artifact request.
    storage::READ_BYTES.set(0);
    let retried = download::execute(
        &storage,
        &source,
        review.clone(),
        &AtomicBool::new(false),
        &|tick| {
            assert!(matches!(tick.stage, DownloadStage::Verifying));
            true
        },
    )
    .unwrap();
    let verified_bytes = storage::READ_BYTES.get();
    assert_eq!(retried.handle, initial.handle);
    assert_eq!(retried.integrity, Integrity::Verified);
    assert_eq!(verified_bytes, data.len());
    assert_eq!(source.requests.borrow().len(), fetched);
    assert_eq!(
        storage.owned_metadata(&initial.handle).unwrap().integrity,
        Integrity::NotChecked
    );

    // The same count with changed bytes must still fail the actual checksum.
    let mut changed = data;
    *changed.last_mut().unwrap() ^= 1;
    std::fs::write(&leaf, &changed).unwrap();
    assert!(matches!(
        download::execute(&storage, &source, review, &AtomicBool::new(false), &|_| true),
        Err(e) if e.code == "integrity"
    ));
    assert_eq!(std::fs::read(&leaf).unwrap(), changed);
    assert_eq!(source.requests.borrow().len(), fetched);
    assert!(!storage.stage(&initial.handle).exists());
}

#[test]
fn refuses_wrong_format_wrong_shard_wrong_checksum_and_abandoned_job_without_publishing() {
    let (_fixture, storage) = fixture_storage();
    for (data, wrong, expected) in [
        (vec![g(b"qwen2", 0, 1)], false, "format"),
        (vec![g(b"llama", 0, 2), g(b"llama", 0, 2)], false, "format"),
        (vec![g(b"llama", 0, 1)], true, "integrity"),
    ] {
        let review = plan(&data);
        let f = Fixture {
            bytes: data,
            requests: RefCell::default(),
            tag: TAG,
            override_byte: wrong,
        };
        assert_eq!(
            download::execute(&storage, &f, review, &AtomicBool::new(false), &|_| true)
                .unwrap_err()
                .code,
            expected
        );
        assert!(storage.list(None).unwrap().items.is_empty());
    }
    let data = vec![g(b"llama", 0, 1)];
    let review = plan(&data);
    let f = Fixture {
        bytes: data,
        requests: RefCell::default(),
        tag: TAG,
        override_byte: false,
    };
    assert_eq!(
        download::execute(&storage, &f, review, &AtomicBool::new(false), &|_| false)
            .unwrap_err()
            .code,
        "cancelled"
    );
    assert!(storage.list(None).unwrap().items.is_empty());
}

#[cfg(target_os = "linux")]
#[test]
fn never_uses_redirected_store_or_replaces_an_occupied_leaf() {
    use std::os::unix::fs::symlink;
    let tmp = tempfile::tempdir().unwrap();
    let storage = Storage::new(tmp.path()).unwrap();
    let root = &storage.root;
    let outside = tmp.path().join("outside");
    std::fs::create_dir(&outside).unwrap();
    symlink(&outside, root).unwrap();
    assert!(storage.lease().is_err());
    assert_eq!(std::fs::read_dir(outside).unwrap().count(), 0);
    let source = tmp.path().join("a");
    let dest = tmp.path().join("b");
    std::fs::write(&source, b"new").unwrap();
    std::fs::write(&dest, b"keep").unwrap();
    assert!(storage::no_replace(&source, &dest).is_err());
    assert_eq!(std::fs::read(&dest).unwrap(), b"keep");
    assert_eq!(std::fs::read(&source).unwrap(), b"new");
}

#[test]
fn serde_never_admits_paths_or_unknown_fields() {
    let valid = format!("gguf-{}", "a".repeat(64));
    assert_eq!(ModelHandle::parse(&valid).unwrap().as_str(), valid);
    assert!(ModelHandle::parse("../outside/blob.gguf").is_err());
    assert!(serde_json::from_str::<ModelHandle>(r#" "../outside/blob.gguf" "#).is_err());
    assert!(serde_json::from_str::<DownloadRequest>(
        r#"{"reviewId":"none","confirmed":true,"path":"/somewhere"}"#
    )
    .is_err());
    assert!(
        serde_json::from_str::<SearchRequest>(r#"{"query":"smol","publisher":"other"}"#).is_err()
    );
}

#[cfg(target_os = "linux")]
async fn private_download_review(store: &ModelStore) -> DownloadPlan {
    let p = plan(&[g(b"llama", 0, 1)]);
    let details = ModelDetails {
        repo: p.repo.clone(),
        revision: p.revision.clone(),
        publisher: Publisher::Unsloth,
        license: Some(p.license.clone()),
        access: Access::Public,
        format: Format::Gguf,
        base_model: None,
        variants: vec![p.variant.clone()],
        truncated: false,
    };
    store.inner.session().unwrap().details.push_front(details);
    let request = DownloadReviewRequest {
        repo: p.repo,
        revision: p.revision,
        variant_id: p.variant.id.clone(),
    };
    let review = store.review_download(request).await.unwrap();
    assert_eq!(review.variant, p.variant);
    review
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn review_is_exact_expiring_and_never_downloads_without_explicit_consent() {
    let temporary = tempfile::tempdir().unwrap();
    let desktop = ModelStore::new(temporary.path()).unwrap();
    assert!(
        desktop.inner.hub.get().is_none(),
        "managed library startup does not initialize HTTP"
    );
    assert!(!temporary.path().join("models-v1").exists());
    let review = private_download_review(&desktop).await;
    let no_transport = desktop.inner.storage.lease().unwrap();
    let unconfirmed = DownloadRequest {
        review_id: review.review_id.clone(),
        confirmed: false,
    };
    assert_eq!(
        desktop
            .download(unconfirmed, |_| true)
            .await
            .unwrap_err()
            .code,
        "consent"
    );
    let unknown = DownloadRequest {
        review_id: ReviewId::from_digest(&"0".repeat(64)),
        confirmed: true,
    };
    assert!(!desktop.cancel_download(&unknown.review_id).unwrap());
    assert_eq!(
        desktop.download(unknown, |_| true).await.unwrap_err().code,
        "reviewRequired"
    );
    {
        let mut session = desktop.inner.session().unwrap();
        session.review.as_mut().unwrap().created = Instant::now() - REVIEW_VALID;
    }
    assert!(!desktop.cancel_download(&review.review_id).unwrap());
    assert_eq!(
        desktop
            .download(
                DownloadRequest {
                    review_id: review.review_id,
                    confirmed: true
                },
                |_| true
            )
            .await
            .unwrap_err()
            .code,
        "reviewRequired"
    );
    drop(no_transport);
    assert!(desktop
        .list_owned(OwnedModelsRequest::default())
        .await
        .unwrap()
        .items
        .is_empty());
    let advice = desktop
        .recommend(
            RecommendRequest {
                variant_id: review.variant.id,
                context_tokens: 8192,
            },
            RuntimeFacts {
                available_ram_bytes: Some(16),
                dedicated_vram_bytes: None,
                rusty_llama_verified: false,
            },
        )
        .await
        .unwrap();
    assert!(
        desktop.inner.hub.get().is_none(),
        "review, local metadata and recommendations remain offline"
    );
    assert_eq!(advice.ram, "belowEstimate");
    assert_eq!(advice.vram, "unverified");
    assert_eq!(advice.runtime, "rustyLlamaNotVerified");
    assert!(advice.notes.last().unwrap().contains("exceeds"));
}

#[cfg(target_os = "linux")]
#[test]
fn refuses_an_app_data_parent_that_grants_group_write() {
    use std::os::unix::fs::PermissionsExt;
    let temporary = tempfile::tempdir().unwrap();
    std::fs::set_permissions(temporary.path(), std::fs::Permissions::from_mode(0o770)).unwrap();
    let model = Storage::new(temporary.path()).unwrap();
    assert!(model.lease().is_err());
    assert!(!temporary.path().join("models-v1").exists());
}

#[cfg(target_os = "linux")]
#[test]
fn absent_and_wrong_type_app_roots_are_distinct_without_writing() {
    let temporary = tempfile::tempdir().unwrap();
    let app = temporary.path().join("workbench");
    let storage = Storage::new(&app).unwrap();
    assert!(storage.list(None).unwrap().items.is_empty());
    assert!(!app.exists());
    std::fs::write(&app, b"not an app directory").unwrap();
    assert_eq!(storage.list(None).unwrap_err().code, "storage");
    assert_eq!(std::fs::read(&app).unwrap(), b"not an app directory");
    std::fs::remove_file(&app).unwrap();
    assert!(storage.list(None).unwrap().items.is_empty());
    assert!(!app.exists());
}

// Data-only fixtures shared with native launch ownership tests.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn verified_fd_fixture(root: &std::path::Path, shards: usize) -> VerifiedModel {
    let data: Vec<_> = (0..shards)
        .map(|index| {
            let mut bytes = g(b"llama", index, shards);
            bytes.push(index as u8);
            bytes
        })
        .collect();
    let storage = Storage::new(&root.join("verified-fd-models")).unwrap();
    let review = plan(&data);
    let handle = review.variant.id.handle();
    let source = Fixture {
        bytes: data,
        requests: RefCell::default(),
        tag: TAG,
        override_byte: false,
    };
    download::execute(&storage, &source, review, &AtomicBool::new(false), &|_| {
        true
    })
    .unwrap();
    storage.resolve(&handle).unwrap()
}

// Keep manufacturer/model-card context separate from what actually passed the
// current SHA and GGUF checks. No model kernels or templates run in these tests.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn only_hashed_primary_gguf_declaration_can_bound_a_worker() {
    fn shard(index: usize, shards: usize, declarations: &[(u32, u32)]) -> Vec<u8> {
        let mut base = g(b"llama", index, shards);
        let tensor =
            base.split_off(base.len() - b"synthetic data only, not loadable tensors".len());
        let old_pairs = u64::from_le_bytes(base[16..24].try_into().unwrap());
        base[16..24].copy_from_slice(&(old_pairs + declarations.len() as u64).to_le_bytes());
        for &(kind, value) in declarations {
            metadata_string(&mut base, b"llama.context_length");
            base.extend(kind.to_le_bytes());
            base.extend(value.to_le_bytes());
        }
        base.extend(tensor);
        base
    }
    type Entries = &'static [(u32, u32)];
    type Facts = (Option<u32>, bool);
    let cases: &[(Entries, Entries, Facts)] = &[
        (&[(4, 2048)], &[], (Some(2048), false)),
        (&[(4, 2048)], &[(4, 2048)], (Some(2048), false)),
        (&[], &[], (None, false)),
        (&[], &[(4, 2048)], (None, true)),
        (&[(4, 2048)], &[(4, 4096)], (None, true)),
        (&[(4, 2048), (4, 2048)], &[], (None, true)),
        (&[(4, 0)], &[], (None, true)),
        (&[(5, 2048)], &[], (None, true)),
        (&[(4, i32::MAX as u32)], &[], (Some(i32::MAX as u32), false)),
        (&[(4, i32::MAX as u32 + 1)], &[], (None, true)),
    ];
    for (primary, secondary, expected) in cases {
        let (_root, storage) = fixture_storage();
        let bytes = vec![shard(0, 2, primary), shard(1, 2, secondary)];
        let reviewed = plan(&bytes);
        assert_eq!(reviewed.variant.context_length, Some(4096));
        let handle = reviewed.variant.id.handle();
        let fixture = Fixture {
            bytes,
            requests: RefCell::default(),
            tag: TAG,
            override_byte: false,
        };
        download::execute(
            &storage,
            &fixture,
            reviewed,
            &AtomicBool::new(false),
            &|_| true,
        )
        .unwrap();
        let verified = storage.resolve(&handle).unwrap();
        assert_eq!(verified.training_context.facts(), *expected);
        let dir = verified.entrypoint().to_owned();
        let view = verified.into_launch_view().unwrap();
        assert_eq!(view.model_training_context(), *expected);
        // A change to the same length after a successful observation cannot
        // obtain a fresh file-backed declaration unless the full SHA still matches.
        let mut f = std::fs::OpenOptions::new().write(true).open(dir).unwrap();
        use std::io::{Seek, SeekFrom};
        f.seek(SeekFrom::End(-1)).unwrap();
        f.write_all(&[0xFF]).unwrap();
        assert_eq!(storage.resolve(&handle).err().unwrap().code, "integrity");
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn local_context_planning_uses_verified_uniform_geometry_and_exact_shards() {
    type Field = (&'static [u8], u32, u32);
    fn shard(index: usize, total: usize, fields: &[Field]) -> Vec<u8> {
        let mut bytes = g(b"llama", index, total);
        let tensor =
            bytes.split_off(bytes.len() - b"synthetic data only, not loadable tensors".len());
        let count = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) + fields.len() as u64;
        bytes[16..24].copy_from_slice(&count.to_le_bytes());
        for &(key, kind, value) in fields {
            metadata_string(&mut bytes, key);
            bytes.extend(kind.to_le_bytes());
            if kind == 9 {
                bytes.extend(4u32.to_le_bytes());
                bytes.extend(2u64.to_le_bytes());
                bytes.extend(value.to_le_bytes());
                bytes.extend(value.to_le_bytes());
            } else {
                bytes.extend(value.to_le_bytes());
            }
        }
        bytes.extend(tensor);
        bytes
    }
    let uniform: Vec<Field> = vec![
        (b"llama.context_length", 4, 8192),
        (b"llama.block_count", 4, 32),
        (b"llama.embedding_length", 4, 4096),
        (b"llama.attention.head_count", 4, 32),
        (b"llama.attention.head_count_kv", 4, 8),
    ];
    let mut explicit = uniform.clone();
    explicit.extend([
        (b"llama.attention.key_length".as_slice(), 4, 64),
        (b"llama.attention.value_length".as_slice(), 4, 128),
    ]);
    let mut duplicate = uniform.clone();
    duplicate.push((b"llama.block_count", 4, 32));
    let mut array = uniform.clone();
    array[3].1 = 9;
    let mut missing = uniform.clone();
    missing.pop();
    let mut wrong_type = uniform.clone();
    wrong_type[2].1 = 5;
    let mut zero = uniform.clone();
    zero[4].2 = 0;
    let mut nonuniform = uniform.clone();
    nonuniform[4].2 = 3;
    let mut unsupported = uniform.clone();
    unsupported.push((b"llama.attention.sliding_window", 4, 256));
    let mut malformed_optional = uniform.clone();
    malformed_optional.push((b"llama.attention.key_length", 5, 128));
    let mut nondivisible = uniform.clone();
    nondivisible[2].2 = 4097;
    let cases: Vec<(Vec<Field>, Vec<Field>, Option<u64>)> = vec![
        (uniform.clone(), vec![], Some(131_072)),
        (uniform.clone(), uniform.clone(), Some(131_072)),
        (explicit, vec![], Some(98_304)),
        (duplicate, vec![], None),
        (array, vec![], None),
        (missing.clone(), vec![], None),
        (wrong_type, vec![], None),
        (zero, vec![], None),
        (nonuniform, vec![], None),
        (unsupported, vec![], None),
        (malformed_optional, vec![], None),
        (nondivisible, vec![], None),
        (uniform.clone(), vec![(b"llama.block_count", 4, 33)], None),
        (
            missing,
            vec![(b"llama.attention.head_count_kv", 4, 8)],
            None,
        ),
        (
            uniform.clone(),
            vec![(b"llama.attention.key_length", 4, 128)],
            None,
        ),
        (
            uniform,
            vec![(b"llama.attention.sliding_window", 4, 256)],
            None,
        ),
    ];
    for (primary, secondary, wanted) in cases {
        let (home, storage) = fixture_storage();
        let data = vec![shard(0, 2, &primary), shard(1, 2, &secondary)];
        let reviewed = plan(&data);
        let handle = reviewed.variant.id.handle();
        let fixture = Fixture {
            bytes: data,
            requests: RefCell::default(),
            tag: TAG,
            override_byte: false,
        };
        download::execute(
            &storage,
            &fixture,
            reviewed,
            &AtomicBool::new(false),
            &|_| true,
        )
        .unwrap();
        let store = ModelStore::new(home.path()).unwrap();
        let (_keep, stop) = tokio::sync::watch::channel(false);
        let result = store
            .verify_with_planning_cancelable(handle.clone(), stop)
            .await
            .unwrap();
        assert_eq!(result.model.integrity, Integrity::Verified);
        assert_eq!(result.model.variant.context_length, Some(4096)); // card vs actual bytes
        let planning = result.local_planning.as_ref().unwrap();
        assert_eq!(planning.declared_context_tokens, Some(8192));
        assert_eq!(planning.logical_fp16_kv_bytes_per_token, wanted);
        assert_eq!(planning.choices.len(), if wanted.is_some() { 5 } else { 0 });
        if let Some(kv) = wanted {
            assert_eq!(planning.choices[4].context_tokens, 8192);
            assert_eq!(planning.choices[4].logical_fp16_kv_bytes, kv * 8192);
        }
        let json = serde_json::to_value(&result).unwrap();
        assert_eq!(json["handle"], serde_json::to_value(&handle).unwrap());
        assert!(json["localPlanning"].is_object());
        assert_eq!(
            store
                .owned_metadata(handle.clone())
                .await
                .unwrap()
                .integrity,
            Integrity::NotChecked
        );
        let verified = storage.resolve(&handle).unwrap();
        let path = verified.entrypoint().to_owned();
        drop(verified);
        use std::io::{Seek, SeekFrom};
        let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        file.seek(SeekFrom::End(-1)).unwrap();
        file.write_all(&[0xff]).unwrap();
        let (_keep, stop) = tokio::sync::watch::channel(false);
        assert_eq!(
            store
                .verify_with_planning_cancelable(handle, stop)
                .await
                .unwrap_err()
                .code,
            "integrity"
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
#[ignore = "requires the exact separately held, 105454144-byte pinned SmolLM2 GGUF"]
fn exact_smollm2_file_declares_8192_tokens_in_the_verified_stream() {
    let path =
        std::env::var_os("RUSTY_QA_SMOLLM2_CONTEXT_GGUF").expect("provide the pinned QA file");
    let file = File::open(path).unwrap();
    let planned = ModelFile {
        name: "SmolLM2-135M-Instruct-Q4_K_M.gguf".into(),
        bytes: 105_454_144,
        sha256: "ed5fa30c487b282ec156c29062f1222e5c20875a944ac98289dbd242e947f747".into(),
    };
    let (_, context) = storage::verify_open_file(&file, &planned, 0, 1, || false, true).unwrap();
    assert_eq!(context.facts(), (Some(8192), false));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[tokio::test]
async fn saved_model_identity_requires_the_exact_owned_variant_and_revision_offline() {
    let home = tempfile::tempdir().unwrap();
    let verified = verified_fd_fixture(home.path(), 1);
    let store = ModelStore::new(&home.path().join("verified-fd-models")).unwrap();
    let model = verified.receipt();
    let make = |repo: String, revision: String, variant_id: VariantId| OwnedVariantIdentity {
        repo,
        revision,
        variant_id,
    };
    let fresh = store
        .owned_variant_metadata(make(
            model.repo.clone(),
            model.revision.clone(),
            model.variant.id.clone(),
        ))
        .await
        .unwrap();
    assert_eq!(fresh.handle, model.handle);
    assert_eq!(fresh.integrity, Integrity::NotChecked);
    for invalid in [
        make(
            "unsloth/not-owned".into(),
            model.revision.clone(),
            model.variant.id.clone(),
        ),
        make(
            "../test".into(),
            model.revision.clone(),
            model.variant.id.clone(),
        ),
        make(model.repo.clone(), "f".repeat(40), model.variant.id.clone()),
        make(
            model.repo.clone(),
            model.revision.clone(),
            VariantId::from_digest(&"b".repeat(64)),
        ),
    ] {
        assert!(store.owned_variant_metadata(invalid).await.is_err());
    }
    assert!(
        store.inner.hub.get().is_none(),
        "exact model lookup must not initialize the network"
    );
    assert!(serde_json::from_value::<OwnedVariantIdentity>(serde_json::json!({
        "repo": model.repo, "revision": model.revision, "variantId": model.variant.id, "handle": model.handle,
    })).is_err(), "a stale launch handle is not an input to saved identity lookup");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn owned_model_reads_share_one_slot_and_join_real_interrupted_hashes() {
    use std::sync::mpsc as thread_channel;
    use tokio::{sync::oneshot, time};

    let home = tempfile::tempdir().unwrap();
    let store = ModelStore::new(home.path()).unwrap();
    let mut data = g(b"llama", 0, 1);
    data.resize(512 * 1024, 0x45);
    let plan = plan(std::slice::from_ref(&data));
    let handle = plan.variant.id.handle();
    let source = Fixture {
        bytes: vec![data],
        requests: RefCell::default(),
        tag: TAG,
        override_byte: false,
    };
    download::execute(
        &store.inner.storage,
        &source,
        plan,
        &AtomicBool::new(false),
        &|_| true,
    )
    .unwrap();
    assert_eq!(
        store
            .owned_metadata(handle.clone())
            .await
            .unwrap()
            .integrity,
        Integrity::NotChecked
    );

    for force_deadline in [false, true] {
        let owned = store.clone();
        let found = handle.clone();
        let permit = store.hash_permit().unwrap();
        let (working, at_read) = oneshot::channel();
        let (release_read, hold) = thread_channel::channel();
        let (report_bytes, read_bytes) = oneshot::channel();
        let (cancel, stop) = watch::channel(false);
        let deadline = time::Instant::now()
            + if force_deadline {
                Duration::from_secs(2)
            } else {
                Duration::from_secs(30)
            };
        let mut task = tokio::spawn(async move {
            verification::run(stop, deadline, permit, move |interrupted| {
                let initial = storage::READ_BYTES.get();
                let ready = RefCell::new(Some(working));
                let result = owned.inner.storage.resolve_cancelable(&found, || {
                    if storage::READ_BYTES.get() - initial >= 64 * 1024 {
                        if let Some(ready) = ready.borrow_mut().take() {
                            let _ = ready.send(());
                            let _ = hold.recv();
                        }
                    }
                    interrupted()
                });
                let _ = report_bytes.send(storage::READ_BYTES.get() - initial);
                result.map(drop)
            })
            .await
        });

        time::timeout(Duration::from_secs(5), at_read)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(store.verify(handle.clone()).await.unwrap_err().code, "busy");
        assert!(matches!(
            store.resolve_for_runtime_cancelable(&handle, || false),
            Err(error) if error.code == "busy"
        ));
        assert_eq!(
            store
                .owned_metadata(handle.clone())
                .await
                .unwrap()
                .integrity,
            Integrity::NotChecked
        );
        if force_deadline {
            time::sleep_until(deadline).await;
        } else {
            cancel.send_replace(true);
        }
        // Give the already-triggered stop/deadline branch a chance to run
        // while holding the exact read gate. An abandoned join would finish.
        assert!(
            time::timeout(Duration::from_millis(150), &mut task)
                .await
                .is_err(),
            "no terminal receipt while the real reader owns its slot"
        );
        assert_eq!(store.verify(handle.clone()).await.unwrap_err().code, "busy");
        release_read.send(()).unwrap();
        let result = time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            result.unwrap_err().code,
            if force_deadline {
                "verifyDeadline"
            } else {
                "verifyCancelled"
            }
        );
        let read = read_bytes.await.unwrap();
        assert!(
            (64 * 1024..512 * 1024).contains(&read),
            "an interrupted model read must not finish every chunk"
        );
        assert!(
            store.hash_permit().is_ok(),
            "cleanup released the actual read slot"
        );
    }
    assert_eq!(
        store.verify(handle.clone()).await.unwrap().integrity,
        Integrity::Verified
    );
    assert_eq!(
        store.owned_metadata(handle).await.unwrap().integrity,
        Integrity::NotChecked
    );
    assert!(
        store.inner.hub.get().is_none(),
        "owned integrity checks are offline"
    );
}

#[test]
fn model_verify_budget_scales_with_local_bytes_not_interactive_workload() {
    assert_eq!(model_verify_budget(1), Duration::from_secs(91));
    assert_eq!(
        model_verify_budget(512 * 1024 * 1024 * 1024),
        Duration::from_secs(32_858)
    );
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn comparison_uses_only_the_cached_revision_and_never_creates_a_store_or_ticket() {
    let tmp = tempfile::tempdir().unwrap();
    let p = plan(&[g(b"llama", 0, 1)]);
    let app = ModelStore::new(tmp.path()).unwrap();
    let request = || CompareRequest {
        variant_id: p.variant.id.clone(),
    };
    assert_eq!(
        app.compare_variants(request()).await.unwrap_err().code,
        "reviewRequired"
    );
    let mut other = p.variant.clone();
    other.id = VariantId::from_digest(&"2".repeat(64));
    other.bytes = p.variant.bytes + 8;
    other.downloadable = false;
    let inspected = ModelDetails {
        repo: p.repo.clone(),
        revision: p.revision.clone(),
        publisher: Publisher::Unsloth,
        license: Some("apache-2.0".to_owned()),
        access: Access::Public,
        format: Format::Gguf,
        base_model: None,
        variants: vec![p.variant.clone(), other],
        truncated: false,
    };
    app.inner.session().unwrap().details.push_back(inspected);
    let observed = app.compare_variants(request()).await.unwrap();
    assert_eq!(observed.repo, p.repo);
    assert_eq!(observed.revision, p.revision);
    assert_eq!(observed.variants.len(), 2);
    assert!(observed.variants[0].downloadable);
    assert!(!observed.variants[1].downloadable);
    assert_eq!(
        observed.variants[0].ram_floor_bytes,
        compare::planning_floor(p.variant.bytes)
    );
    let unknown = || compare::ComparisonCapacity {
        basis: compare::PlanningBasis::Unavailable,
        planning_bytes: None,
    };
    // Simulate a new inspection of the SAME content SHA during the one OS
    // snapshot. Hub permissions are not content-addressed.
    let change = app.clone();
    let changed = app
        .compare_snapshot(request(), move || {
            let mut session = change.inner.session().unwrap();
            session.details.front_mut().unwrap().access = Access::Gated;
            unknown()
        })
        .await
        .unwrap();
    assert!(changed.variants.iter().all(|v| !v.downloadable));
    let (entered, started) = tokio::sync::oneshot::channel();
    let (finish, release) = std::sync::mpsc::channel();
    let held = app.clone();
    let anchor = p.variant.id.clone();
    let waiter = tokio::spawn(async move {
        held.capacity_snapshot(&anchor, move || {
            entered.send(()).unwrap();
            release.recv().unwrap();
            unknown()
        })
        .await
    });
    started.await.unwrap();
    waiter.abort(); // Unmount/call abandonment must not release the OS worker.
    assert!(waiter.await.unwrap_err().is_cancelled());
    assert_eq!(
        app.compare_variants(request()).await.unwrap_err().code,
        "busy"
    );
    let individual = RecommendRequest {
        variant_id: p.variant.id.clone(),
        context_tokens: 4096,
    };
    assert_eq!(
        app.recommend(individual, RuntimeFacts::default())
            .await
            .unwrap_err()
            .code,
        "busy"
    );
    finish.send(()).unwrap();
    drop(
        app.inner
            .capacity_slot
            .clone()
            .acquire_owned()
            .await
            .unwrap(),
    );
    let retire = app.clone();
    let retired = app
        .compare_snapshot(request(), move || {
            retire.inner.session().unwrap().details.clear();
            unknown()
        })
        .await
        .unwrap_err();
    assert_eq!(retired.code, "reviewRequired");
    assert!(app.inner.hub.get().is_none());
    assert!(app.inner.session().unwrap().review.is_none());
    assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn cancel_download_revokes_a_fresh_review_before_the_worker_is_polled() {
    use std::sync::atomic::AtomicUsize;

    let directory = tempfile::tempdir().unwrap();
    let store = ModelStore::new(directory.path()).unwrap();
    let review = private_download_review(&store).await;
    // A benign second store lease prevents accidental transport/staging
    // even on the unfixed implementation; it encounters "busy" downstream.
    let other_store_lease = store.inner.storage.lease().unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    let worker_count = count.clone();
    let download = store.download(
        DownloadRequest {
            review_id: review.review_id.clone(),
            confirmed: true,
        },
        move |_| {
            worker_count.fetch_add(1, Ordering::Relaxed);
            false
        },
    );
    let accepted = store.cancel_download(&review.review_id).unwrap();
    let duplicate = store.cancel_download(&review.review_id).unwrap();
    let outcome = download.await.unwrap_err();
    assert_eq!(
        (
            accepted,
            duplicate,
            outcome.code,
            store.inner.hub.get().is_some()
        ),
        (true, true, "cancelled", false)
    );
    assert_eq!(count.load(Ordering::Relaxed), 0);
    assert!(!store
        .inner
        .storage
        .stage(&review.variant.id.handle())
        .exists());
    assert!(!store.cancel_download(&review.review_id).unwrap());
    assert_eq!(
        store
            .download(
                DownloadRequest {
                    review_id: review.review_id,
                    confirmed: true
                },
                |_| false
            )
            .await
            .unwrap_err()
            .code,
        "reviewRequired"
    );
    drop(other_store_lease);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn revoking_a_review_never_stops_an_unrelated_active_worker_or_a_newer_review() {
    let directory = tempfile::tempdir().unwrap();
    let store = ModelStore::new(directory.path()).unwrap();
    let prior = private_download_review(&store).await;
    let no_transport = store.inner.storage.lease().unwrap();
    let active_id = ReviewId::from_digest(&"1".repeat(64));
    let active_flag = Arc::new(AtomicBool::new(false));
    // The session has another exact active ticket; no worker or socket is
    // created. A cancellation of the pending review cannot borrow that flag.
    store.inner.session().unwrap().active = Some((active_id.clone(), active_flag.clone()));
    assert!(store.cancel_download(&prior.review_id).unwrap());
    assert!(!active_flag.load(Ordering::Acquire));
    assert_eq!(
        store
            .download(
                DownloadRequest {
                    review_id: prior.review_id.clone(),
                    confirmed: true
                },
                |_| false
            )
            .await
            .unwrap_err()
            .code,
        "cancelled"
    );
    {
        let state = store.inner.session().unwrap();
        assert_eq!(state.active.as_ref().unwrap().0, active_id);
    }
    assert!(store.cancel_download(&active_id).unwrap());
    assert!(active_flag.load(Ordering::Acquire));
    store.inner.session().unwrap().active = None;
    drop(no_transport);
    let superseded = private_download_review(&store).await;
    assert!(store.cancel_download(&superseded.review_id).unwrap());
    let newer = private_download_review(&store).await;
    let _no_transport = store.inner.storage.lease().unwrap();
    assert_ne!(prior.review_id, newer.review_id);
    assert_ne!(superseded.review_id, newer.review_id);
    assert!(!store.cancel_download(&prior.review_id).unwrap());
    assert!(!store.cancel_download(&superseded.review_id).unwrap());
    assert_eq!(
        store
            .download(
                DownloadRequest {
                    review_id: superseded.review_id,
                    confirmed: true
                },
                |_| false
            )
            .await
            .unwrap_err()
            .code,
        "reviewRequired"
    );
    assert!(
        !store
            .inner
            .session()
            .unwrap()
            .review
            .as_ref()
            .unwrap()
            .revoked
    );
    assert!(store.inner.hub.get().is_none());
    assert!(!store
        .inner
        .storage
        .stage(&newer.variant.id.handle())
        .exists());
}

/// Same production descriptor scanner as the actual owned-model launch.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
#[ignore = "requires the independently held exact trained First Answer starter GGUF"]
fn exact_trained_first_answer_starter_has_digest_bound_chat_metadata() {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../packaging/qa/trained-first-answer-model.json"
    ))
    .expect("compiled trained model pin");
    let path = std::path::PathBuf::from(
        std::env::var_os("RUSTY_QA_TRAINED_FIRST_ANSWER_GGUF").expect("held exact fixture file"),
    );
    assert!(path.is_absolute());
    assert_eq!(path.canonicalize().ok().as_ref(), Some(&path));
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
        .open(path)
        .expect("ordinary held fixture");
    let before = file.metadata().unwrap();
    assert!(before.is_file() && before.nlink() == 1 && before.mode() & 0o022 == 0);
    assert_eq!(before.uid(), unsafe { libc::getuid() });
    let planned = ModelFile {
        name: pin["name"].as_str().unwrap().into(),
        bytes: pin["bytes"].as_u64().unwrap(),
        sha256: pin["sha256"].as_str().unwrap().into(),
    };
    let (metadata, context) =
        storage::verify_open_file(&file, &planned, 0, 1, || false, true).unwrap();
    let after = file.metadata().unwrap();
    assert_eq!(
        (
            before.len(),
            before.ino(),
            before.dev(),
            before.mtime(),
            before.mtime_nsec(),
            before.ctime(),
            before.ctime_nsec()
        ),
        (
            after.len(),
            after.ino(),
            after.dev(),
            after.mtime(),
            after.mtime_nsec(),
            after.ctime(),
            after.ctime_nsec()
        )
    );
    assert_eq!(
        context.facts(),
        (
            Some(u32::try_from(pin["trainingContext"].as_u64().unwrap()).unwrap()),
            false
        )
    );
    match metadata {
        super::chat_metadata::ChatMetadata::Declared {
            sha256,
            smol_framing,
        } => {
            assert!(smol_framing);
            assert_eq!(
                hub::lower_hex(&sha256),
                pin["templateSha256"].as_str().unwrap()
            );
        }
        _ => panic!("the exact trained fixture lacks recognized ChatML declarations"),
    }
    let mut wrong = planned;
    wrong.sha256 = "0".repeat(64);
    assert_eq!(
        storage::verify_open_file(&file, &wrong, 0, 1, || false, true)
            .unwrap_err()
            .code,
        "integrity"
    );
    println!("TRAINED_FIRST_ANSWER_GGUF_VERIFIED");
}
