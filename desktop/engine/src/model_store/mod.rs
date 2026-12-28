//! Public Hugging Face model metadata and opt-in app-owned model data.
//! No renderer-provided filesystem paths, network endpoints, tokens, or code.
pub(crate) mod chat_metadata;
mod compare;
pub use compare::{CompareRequest, ComparisonPackaging, PlanningBasis, VariantComparison};
pub(crate) use hub::ModelVariantProvenance;
mod download;
mod gguf;
mod hub;
mod local_planning;
pub use local_planning::{LocalPlanning, ModelVerification};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod launch_view;
pub(crate) mod storage;
mod verification;
#[cfg(windows)]
mod win_storage;
mod wire;
use std::{
    collections::VecDeque,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard, OnceLock,
    },
    time::{Duration, Instant},
};
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};
pub use wire::*;

const REVIEW_VALID: Duration = Duration::from_secs(10 * 60);
const CACHE_ENTRIES: usize = 8;
const MODEL_VERIFY_BASE: Duration = Duration::from_secs(90);
const MODEL_VERIFY_BUDGET_BPS: u64 = 16 * 1024 * 1024;

struct PendingReview {
    plan: DownloadPlan,
    created: Instant,
    revoked: bool,
}

impl PendingReview {
    fn matches(&self, id: &ReviewId) -> bool {
        self.plan.review_id == *id && self.created.elapsed() < REVIEW_VALID
    }
}

#[derive(Default)]
struct Session {
    details: VecDeque<ModelDetails>,
    review: Option<PendingReview>,
    active: Option<(ReviewId, Arc<AtomicBool>)>,
}
struct Inner {
    storage: storage::Storage,
    hub: OnceLock<hub::Hub>,
    session: Mutex<Session>,
    metadata_active: AtomicBool,
    hash_slot: Arc<Semaphore>,
    capacity_slot: Arc<Semaphore>,
}
impl Inner {
    fn hub(&self) -> &hub::Hub {
        self.hub.get_or_init(hub::Hub::new)
    }

    fn session(&self) -> Result<MutexGuard<'_, Session>> {
        self.session.lock().map_err(|_| {
            err(
                "state",
                "The managed model session could not be safely read.",
            )
        })
    }
}

#[derive(Clone)]
pub struct ModelStore {
    inner: Arc<Inner>,
}

impl ModelStore {
    /// Pass only the native application’s Local App Data or XDG data location,
    /// never an IPC field. App-owned model subdirectories are created lazily.
    pub fn new(app_local_data: &Path) -> Result<Self> {
        Ok(Self {
            inner: Arc::new(Inner {
                storage: storage::Storage::new(app_local_data)?,
                hub: OnceLock::new(),
                session: Mutex::default(),
                metadata_active: AtomicBool::new(false),
                hash_slot: Arc::new(Semaphore::new(1)),
                capacity_slot: Arc::new(Semaphore::new(1)),
            }),
        })
    }

    /// Secure the Windows shell's not-yet-created Local AppData leaf before
    /// Tauri's default WebView bootstrap creates it with ambient ownership.
    /// Does not create a model namespace or check/rewrite an existing ACL.
    #[cfg(windows)]
    pub fn prepare_windows_shell_directory(app_local_data: &Path) -> Result<()> {
        storage::Storage::new(app_local_data)?.prepare_windows_shell_directory()
    }

    pub async fn search(&self, request: SearchRequest) -> Result<SearchResults> {
        self.with_metadata(move |inner| inner.hub().search(request))
            .await
    }

    pub async fn inspect(&self, request: InspectRequest) -> Result<ModelDetails> {
        self.with_metadata(move |inner| {
            let model = inner.hub().inspect(&request.repo)?;
            let mut session = inner.session()?;
            session.details.retain(|entry| entry.repo != model.repo);
            session.details.push_front(model.clone());
            session.details.truncate(CACHE_ENTRIES);
            Ok(model)
        })
        .await
    }

    async fn with_metadata<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&Inner) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        permit_network()?;
        let inner = self.inner.clone();
        if inner.metadata_active.swap(true, Ordering::AcqRel) {
            return Err(busy());
        }
        run_blocking(move || {
            struct Clear<'a>(&'a AtomicBool);
            impl Drop for Clear<'_> {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _reset = Clear(&inner.metadata_active);
            operation(&inner)
        })
        .await
    }

    pub async fn review_download(&self, request: DownloadReviewRequest) -> Result<DownloadPlan> {
        permit_network()?;
        let inner = self.inner.clone();
        run_blocking(move || {
            let (model, license, variant) = {
                let session = inner.session()?;
                let model = session
                    .details
                    .iter()
                    .find(|m| m.repo == request.repo && m.revision == request.revision)
                    .ok_or_else(stale)?;
                let variant = model
                    .variants
                    .iter()
                    .find(|v| v.id == request.variant_id)
                    .ok_or_else(stale)?;
                if model.access != Access::Public || !variant.downloadable {
                    return Err(err(
                        "browseOnly",
                        "This model variant cannot be managed from its current public metadata.",
                    ));
                }
                let license = model
                    .license
                    .as_ref()
                    .filter(|s| hub::downloadable_license(s))
                    .ok_or_else(stale)?;
                (model.clone(), license.clone(), variant.clone())
            };
            let _lease = inner.storage.lease()?;
            let owned_model = OwnedModel {
                handle: variant.id.handle(),
                repo: model.repo.clone(),
                revision: model.revision.clone(),
                license: license.clone(),
                variant: variant.clone(),
                integrity: Integrity::NotChecked,
                storage_scope: StorageScope::current(),
            };
            let (free_bytes, required_bytes, resumable_bytes, owned) =
                inner.storage.prepare(&owned_model)?;
            // CSPRNG-backed filename generated only in an already verified private directory.
            // Do not depend on it being written or persist a ticket across app sessions.
            let nonce = tempfile::Builder::new()
                .prefix(".model-review-")
                .rand_bytes(24)
                .tempfile_in(&inner.storage.root)
                .map_err(|_| storage::storage_err())?;
            let review_id = ReviewId::from_digest(&hub::digest(
                nonce
                    .path()
                    .file_name()
                    .ok_or_else(storage::storage_err)?
                    .as_encoded_bytes(),
            ));
            let plan = DownloadPlan {
                review_id,
                repo: model.repo,
                revision: model.revision,
                license,
                publisher: model.publisher,
                variant,
                free_bytes,
                required_bytes,
                resumable_bytes,
                owned,
                storage_scope: StorageScope::current(),
            };
            inner.session()?.review = Some(PendingReview {
                plan: plan.clone(),
                created: Instant::now(),
                revoked: false,
            });
            Ok(plan)
        })
        .await
    }

    pub async fn download(
        &self,
        request: DownloadRequest,
        progress: impl Fn(DownloadProgress) -> bool + Send + 'static,
    ) -> Result<OwnedModel> {
        permit_network()?;
        if !request.confirmed {
            return Err(err(
                "consent",
                "Review the exact files and confirm before downloading.",
            ));
        }
        let inner = self.inner.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let plan = {
            let mut session = inner.session()?;
            let matching = session
                .review
                .as_ref()
                .filter(|review| review.matches(&request.review_id));
            // Cancel and admission share this lock. An accepted cancellation
            // of the unspent review must stop even a later-arriving invocation
            // before constructing an HTTP client, staging or acquiring a lease.
            if matching.is_some_and(|review| review.revoked) {
                session.review = None;
                return Err(download::canceled());
            }
            if session.active.is_some() {
                return Err(busy());
            }
            if matching.is_none() {
                return Err(stale());
            }
            let plan = session.review.take().ok_or_else(stale)?.plan;
            if plan.free_bytes < plan.required_bytes {
                return Err(err(
                    "diskSpace",
                    "The reviewed download does not fit in the available managed disk space.",
                ));
            }
            session.active = Some((plan.review_id.clone(), cancel.clone()));
            plan
        };
        struct Abandoned(Arc<AtomicBool>);
        impl Drop for Abandoned {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _on_abandon = Abandoned(cancel.clone());
        run_blocking(move || {
            struct Finish<'a>(&'a Inner);
            impl Drop for Finish<'_> {
                fn drop(&mut self) {
                    if let Ok(mut session) = self.0.session() {
                        session.active = None;
                    }
                }
            }
            let _finish = Finish(&inner);
            download::execute(&inner.storage, inner.hub(), plan, &cancel, &progress)
        })
        .await
    }

    pub fn cancel_download(&self, review_id: &ReviewId) -> Result<bool> {
        let mut state = self.inner.session()?;
        if let Some((id, cancel)) = &state.active {
            if id == review_id {
                cancel.store(true, Ordering::Release);
                return Ok(true);
            }
        }
        if let Some(review) = state
            .review
            .as_mut()
            .filter(|review| review.matches(review_id))
        {
            // Keep only the current, expiring review. A newer review cannot
            // inherit this decision, even when it covers the same model.
            review.revoked = true;
            return Ok(true);
        }
        Ok(false)
    }

    pub async fn list_owned(&self, request: OwnedModelsRequest) -> Result<OwnedModelsPage> {
        let inner = self.inner.clone();
        run_blocking(move || inner.storage.list(request.cursor.as_ref())).await
    }

    /// Read metadata for exactly one owned handle; no paging or weight bytes.
    /// Resolve the exact stable variant against a fresh owned local receipt.
    /// No directory sweep, remote API call, or reading model weight bytes.
    pub async fn owned_variant_metadata(
        &self,
        request: OwnedVariantIdentity,
    ) -> Result<OwnedModel> {
        if !hub::repo_ok(&request.repo) || !wire::hex(&request.revision, 40) {
            return Err(err(
                "modelIdentity",
                "The preset does not identify an exact model revision.",
            ));
        }
        let model = self.owned_metadata(request.variant_id.handle()).await?;
        if model.repo != request.repo
            || model.revision != request.revision
            || model.variant.id != request.variant_id
        {
            return Err(err(
                "modelIdentity",
                "This preset no longer matches an owned model revision and variant.",
            ));
        }
        Ok(model)
    }

    pub async fn owned_metadata(&self, handle: ModelHandle) -> Result<OwnedModel> {
        let inner = self.inner.clone();
        run_blocking(move || inner.storage.owned_metadata(&handle)).await
    }

    pub async fn verify(&self, handle: ModelHandle) -> Result<OwnedModel> {
        let (_keep, stop) = watch::channel(false);
        self.verify_cancelable(handle, stop).await
    }

    /// An explicit local library verification. It never starts a process,
    /// persists a trust bit, or contacts the model's publisher.
    pub async fn verify_cancelable(
        &self,
        handle: ModelHandle,
        stop: watch::Receiver<bool>,
    ) -> Result<OwnedModel> {
        Ok(self.verify_checked(handle, stop, false).await?.model)
    }

    /// Planning uses the exact verified stream and one bounded host reading,
    /// and is returned only to this file-check invocation, never persisted.
    pub async fn verify_with_planning_cancelable(
        &self,
        handle: ModelHandle,
        stop: watch::Receiver<bool>,
    ) -> Result<ModelVerification> {
        self.verify_checked(handle, stop, true).await
    }

    async fn verify_checked(
        &self,
        handle: ModelHandle,
        stop: watch::Receiver<bool>,
        planning: bool,
    ) -> Result<ModelVerification> {
        if *stop.borrow() || stop.has_changed().is_err() {
            return Err(verification::canceled());
        }
        let permit = self.hash_permit()?;
        // Metadata-only: an authorized large model must not inherit the
        // interactive startup budget. This allows slow local storage and
        // is not a promised read speed. The exact handle still gets a full
        // SHA check with the same pinning as a launch.
        let declared_bytes = self.owned_metadata(handle.clone()).await?.variant.bytes;
        let inner = self.inner.clone();
        verification::run(
            stop,
            tokio::time::Instant::now() + model_verify_budget(declared_bytes),
            permit,
            move |canceled| {
                let verified = inner.storage.resolve_cancelable(&handle, canceled)?;
                let local_planning = if planning && !canceled() {
                    local_planning::observe(&verified)
                } else {
                    None
                };
                Ok(ModelVerification {
                    model: verified.receipt().clone(),
                    local_planning,
                })
            },
        )
        .await
    }

    fn hash_permit(&self) -> Result<OwnedSemaphorePermit> {
        self.inner.hash_slot.clone().try_acquire_owned().map_err(|_| {
            err("busy", "The owned model files are already being checked. Try again after the check finishes.")
        })
    }

    /// Runtime-side only: call at launch, not in the UI renderer. Retain the
    /// returned lease while the trusted runtime may read the immutable files.
    pub fn resolve_for_runtime(&self, handle: &ModelHandle) -> Result<VerifiedModel> {
        self.resolve_for_runtime_cancelable(handle, || false)
    }

    /// Cancellable variant for bounded offline tuning/preflight. The caller
    /// evaluates a process-local cancellation flag, never renderer code.
    pub fn resolve_for_runtime_cancelable(
        &self,
        handle: &ModelHandle,
        canceled: impl Fn() -> bool,
    ) -> Result<VerifiedModel> {
        let _permit = self.hash_permit()?;
        self.inner.storage.resolve_cancelable(handle, canceled)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn check_sweep_current(&self, model: &VerifiedModel) -> Result<()> {
        self.inner.storage.check_sweep_current(model)
    }

    pub async fn recommend(
        &self,
        request: RecommendRequest,
        facts: RuntimeFacts,
    ) -> Result<Recommendation> {
        if ![512, 1024, 2048, 4096, 8192, 16384, 32768].contains(&request.context_tokens) {
            return Err(err("context", "Choose one of the listed context sizes."));
        }
        let capacity = match facts.available_ram_bytes {
            Some(bytes) => compare::ComparisonCapacity {
                basis: compare::PlanningBasis::HostAvailable,
                planning_bytes: Some(bytes),
            },
            None => {
                self.capacity_snapshot(
                    &request.variant_id,
                    compare::ComparisonCapacity::on_blocking_worker,
                )
                .await?
            }
        };
        let state = self.inner.session()?;
        let variant = state
            .details
            .iter()
            .flat_map(|m| &m.variants)
            .find(|v| v.id == request.variant_id)
            .ok_or_else(stale)?;
        let weights = variant.bytes;
        let floor = compare::planning_floor(weights);
        let compare = |bytes: Option<u64>| match bytes {
            None => "unverified",
            Some(n) if n < floor => "belowEstimate",
            Some(_) => "aboveEstimate",
        };
        let runtime = if !variant.downloadable {
            "unverifiedFormat"
        } else if facts.rusty_llama_verified {
            "rustyLlamaCandidate"
        } else {
            "rustyLlamaNotVerified"
        };
        let mut notes=vec!["Estimates use the pinned quantized file bytes, plus 20% and 512 MiB for provisional runtime headroom. This is a planning floor, not a fit guarantee.",
            "KV cache and context memory depend on model architecture, cache precision and actual runtime settings; neither GPU offload nor successful generation was tested.",
            "A locally reported amount can change, and RAM and VRAM are not interchangeable."];
        if variant
            .context_length
            .is_some_and(|limit| request.context_tokens > limit)
        {
            notes.push("The requested context exceeds the model card’s reported training context.");
        } else if request.context_tokens > 4096 {
            notes.push("Start with a smaller context to limit unknown KV-cache memory.");
        }
        Ok(Recommendation {
            context_tokens: request.context_tokens,
            model_context_limit: variant.context_length,
            weights_bytes: weights,
            estimated_ram_floor_bytes: floor,
            estimated_full_offload_vram_floor_bytes: floor,
            planning_basis: capacity.basis,
            available_ram_bytes: capacity.planning_bytes,
            dedicated_vram_bytes: facts.dedicated_vram_bytes,
            ram: compare(capacity.planning_bytes),
            vram: compare(facts.dedicated_vram_bytes),
            runtime,
            notes,
        })
    }
}

fn permit_network() -> Result<()> {
    #[cfg(target_os = "linux")]
    if Path::new("/.flatpak-info").is_file() {
        return Err(err("offlineSandbox", "This Flatpak has no model networking. Use the native package for public Hub discovery and downloads."));
    }
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        // Linux MemAvailable includes reclaimable memory, unlike MemFree.
        // Read only this fixed system counter file, never its neighbours.
        let mem = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = mem.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?;
        let mut fields = line.split_ascii_whitespace();
        let kb = fields.next()?.parse::<u64>().ok()?;
        if fields.next()? != "kB" {
            return None;
        }
        kb.checked_mul(1024)
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut stats = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        // SAFETY: correctly sized, initialized OS output structure.
        (unsafe { GlobalMemoryStatusEx(&mut stats) } != 0).then_some(stats.ullAvailPhys)
    }
}
fn model_verify_budget(bytes: u64) -> Duration {
    MODEL_VERIFY_BASE + Duration::from_secs(bytes.div_ceil(MODEL_VERIFY_BUDGET_BPS))
}

fn stale() -> ModelError {
    err(
        "reviewRequired",
        "Reopen the exact model variant and review it again before proceeding.",
    )
}
fn busy() -> ModelError {
    err("busy", "Another model request of this kind is active.")
}
async fn run_blocking<T: Send + 'static>(
    task: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(task)
        .await
        .map_err(|_| err("worker", "The restricted model worker did not complete."))?
}

#[cfg(test)]
mod tests;

#[cfg(all(test, target_os = "linux"))]
mod transport_qa;

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
pub(crate) use tests::verified_fd_fixture;
