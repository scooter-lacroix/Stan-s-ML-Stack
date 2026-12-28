//! Opt-in one-shot public Hub metadata QA, not part of the installed app.
//! Builds offline; run explicitly on an ordinary, approved online host.
//! No review/download API or runtime launch is used.
use rusty_stack_desktop_engine::model_store::{
    Access, CompareRequest, ComparisonPackaging, Format, InspectRequest, ModelError, ModelStore,
    OwnedModelsRequest, PlanningBasis, Publisher, PublisherFilter, SearchRequest,
};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    process::ExitCode,
};

const REPO: &str = "bartowski/Qwen2.5-0.5B-Instruct-GGUF";
const QUERY: &str = "Qwen2.5-0.5B-Instruct-GGUF";
const REVISION: &str = "41ba88dbac95fed2528c92514c131d73eb5a174b";
const POINTERS: [(&str, u64, &str); 2] = [
    (
        "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        397_808_192,
        "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653",
    ),
    (
        "Qwen2.5-0.5B-Instruct-Q8_0.gguf",
        531_068_480,
        "25130a98aa782284a7dabea0c23245b2fd371ed47244e79d78b8ec23245fdf96",
    ),
];

fn blocked(stage: &'static str, code: &'static str) -> Value {
    json!({"stage":stage,"status":"unverified","reason":code})
}

fn api_error(stage: &'static str, error: ModelError) -> Value {
    // A transport error does not by itself prove firewall, DNS, or TLS cause.
    let code = match error.code {
        "network" => "hub-transport-unavailable",
        "rateLimit" => "hub-rate-limited",
        "access" | "gated" => "hub-public-access-unavailable",
        "offlineSandbox" => "flatpak-offline",
        "repo" | "revision" => "hub-identity-unverified",
        _ => "production-api-unverified",
    };
    blocked(stage, code)
}

async fn qualify(data: &Path) -> Result<Value, Value> {
    let store = ModelStore::new(data).map_err(|error| api_error("private-model-store", error))?;
    let search = store
        .search(SearchRequest {
            query: QUERY.into(),
            publisher: PublisherFilter::Bartowski,
        })
        .await
        .map_err(|error| api_error("search", error))?;
    if search
        .items
        .iter()
        .filter(|item| {
            item.repo == REPO
                && item.publisher == Publisher::Bartowski
                && item.access == Access::Public
                && item.format == Format::Gguf
        })
        .count()
        != 1
    {
        return Err(blocked("search", "exact-public-listing-not-witnessed"));
    }

    let details = store
        .inspect(InspectRequest { repo: REPO.into() })
        .await
        .map_err(|error| api_error("inspect", error))?;
    if details.repo != REPO
        || details.revision != REVISION
        || details.publisher != Publisher::Bartowski
        || details.license.as_deref() != Some("apache-2.0")
        || details.access != Access::Public
        || details.format != Format::Gguf
        || details.truncated
    {
        return Err(blocked(
            "inspect",
            "reviewed-repository-revision-changed-or-incomplete",
        ));
    }
    let tested: Vec<_> = POINTERS
        .iter()
        .filter_map(|(name, bytes, sha)| {
            details.variants.iter().find(|variant| {
                variant.bytes == *bytes
                    && variant.files.len() == 1
                    && variant.files[0].name == *name
                    && variant.files[0].bytes == *bytes
                    && variant.files[0].sha256 == *sha
                    && !variant.downloadable
            })
        })
        .collect();
    if tested.len() != POINTERS.len() {
        return Err(blocked(
            "inspect",
            "reviewed-browse-only-pointers-not-witnessed",
        ));
    }

    let comparison = store
        .compare_variants(CompareRequest {
            variant_id: tested[0].id.clone(),
        })
        .await
        .map_err(|error| api_error("compare", error))?;
    if comparison.repo != REPO
        || comparison.revision != REVISION
        || comparison.packaging != ComparisonPackaging::NativeLinux
        || comparison.variants.len() != details.variants.len()
        || !tested.iter().all(|expected| {
            comparison.variants.iter().any(|seen| {
                seen.variant_id == expected.id
                    && seen.weight_bytes == expected.bytes
                    && seen.ram_floor_bytes
                        == expected.bytes + expected.bytes / 5 + 512 * 1024 * 1024
                    && !seen.downloadable
            })
        })
    {
        return Err(blocked(
            "compare",
            "wrong-comparison-or-browse-only-decision",
        ));
    }
    let capacity = comparison.capacity;
    let coherent = match capacity.basis {
        PlanningBasis::HostAvailable | PlanningBasis::SystemAndProcessLimit => {
            capacity.planning_bytes.is_some()
        }
        PlanningBasis::Unavailable => capacity.planning_bytes.is_none(),
    };
    if !coherent {
        return Err(blocked("compare", "capacity-provenance-unverified"));
    }
    let local = store
        .list_owned(OwnedModelsRequest::default())
        .await
        .map_err(|error| api_error("private-model-list", error))?;
    if !local.items.is_empty() || local.next_cursor.is_some() {
        return Err(blocked(
            "private-model-list",
            "unexpected-owned-model-record",
        ));
    }
    Ok(json!({
        "status":"verified","stage":"complete","repo":REPO,"revision":REVISION,
        "searchedUsingProductionApi":true,"pinnedBrowseOnlyVariants":POINTERS.len(),
        "comparedCount":comparison.variants.len(),"capacity":capacity,
    }))
}

// A readonly qualification worker can use an already allocated private temp
// parent without asking for write/network escalation. Its model path must
// not exist; the parent is never written or removed by this fixture.
#[cfg(unix)]
fn private_existing_parent(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let Ok(meta) = path.symlink_metadata() else {
        return false;
    };
    let uid = unsafe { libc::geteuid() }; // Immediate process effective owner only.
    meta.is_dir()
        && meta.uid() == uid
        && meta.mode() & 0o777 == 0o700
        && path.canonicalize().ok().as_deref() == Some(path)
}
#[cfg(not(unix))]
fn private_existing_parent(_: &Path) -> bool {
    false
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let scratch;
    let parent = match args.as_slice() {
        [] => {
            scratch = tempfile::tempdir().ok();
            scratch.as_ref().map(|temp| temp.path().to_owned())
        }
        [flag, path] if flag == "--read-only-scratch" => {
            let path = PathBuf::from(path);
            private_existing_parent(&path).then_some(path)
        }
        _ => None,
    };
    let Some(parent) = parent else {
        println!("{}", blocked("scratch", "private-temp-unavailable"));
        return ExitCode::FAILURE;
    };
    let data = parent.join("never-created");
    if !matches!(data.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound) {
        println!(
            "{}",
            blocked("scratch", "private-model-path-already-exists")
        );
        return ExitCode::FAILURE;
    }
    let result = qualify(&data).await;
    let no_store_writes =
        matches!(data.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound);
    let mut report = result.unwrap_or_else(|receipt| receipt);
    if !no_store_writes {
        report = blocked("private-model-store", "unexpected-local-storage-write");
    }
    report["schemaVersion"] = 1.into();
    report["modelStoreUntouched"] = no_store_writes.into();
    report["modelPayloadRequests"] = 0.into();
    report["serviceStarted"] = false.into();
    println!("{report}");
    if report["status"] == "verified" {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
