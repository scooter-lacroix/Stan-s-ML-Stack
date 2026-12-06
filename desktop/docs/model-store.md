# Managed public models

Models and Marketplace query the public Hugging Face Hub. Search terms are
sent to Hugging Face; the filter recognizes the exact
[Unsloth organization](https://huggingface.co/unsloth) and
[Bartowski account](https://huggingface.co/bartowski) namespaces. An uploader
is not necessarily the original model developer. The app records publisher,
card-declared license, base model when disclosed, public/gated status, the
immutable Git commit and the exact Git LFS SHA-256 and size of each reviewed
artifact. This is provenance, not independent verification of licensing.
Read the model card and any base-model terms before downloading. Unknown
licenses and authenticated, private, or gated artifacts are browse-only.
There is no login, token discovery, purchase, or option to approve access terms
through the app.

The bounded [public metadata API](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api)
feeds model details and the pinned repository tree. Downloads follow explicit
HTTPS artifact redirects within the narrow
[Hub storage/CDN contract](https://huggingface.co/docs/hub/models-downloading);
no renderer-supplied path or URL is accepted. The direct TLS client is
initialized only for network operations. It sends no Hugging Face
credentials or cookies and is configured not to apply any ambient proxy or
proxy credentials. If direct routing is unavailable or a CDN changes, the
operation can fail rather than widening the destination policy. Search and
enumeration do not silently follow broader destination aliases. The standard Flatpak remains
network-disabled, and reports that before model discovery or downloading.
No host broker or network override is used.

The first managed format is text-generation llama-family
[GGUF v2/v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md),
single or a complete, ordered
[canonical split](https://github.com/ggml-org/llama.cpp/blob/master/tools/gguf-split/README.md).
The app checks the actual local header architecture and shard identities, as
well as every size and hash. It does not execute downloaded code, Jinja
templates, Python, pickle, or remote runtime configuration. Other
architectures, multimodal companions, and SafeTensors are discovery-only
until a real compatible local loader and configuration are qualified. A
verified download attests the reviewed bytes, not successful inference,
hardware support, or compatibility with every architecture variant.

Each confirmed download has a short-lived, single-use review and a fixed
private destination under this app's user-data directory. On Windows the
native app directory must be a direct child of the actual Windows
LocalAppData Known Folder, and owned model directories must only grant
access to the current user, SYSTEM or local administrators. The immediate
app-data parent must also deny modification by unrelated principals, so its
permissions cannot undermine the protected model directories. Receipts record
the platform storage scope, not private filesystem paths. One app instance
per store may write at a time. Disk preflight checks actual available bytes
plus a staging reserve, not the expected allocation. While downloading,
the app asks for bounded ranges. Only an exact content-range and matching
strong ETag may append to the same partial. Ignored ranges or mismatched
validators are never silently appended. A small server response that legally
restarts at byte zero is treated as a new transfer, not reported as resumed.
A cancellation is a request until the worker reports back. A provable
partial remains private and can be considered in a fresh review of the same
variant. Incomplete data never appears as an owned model. A completed set
is hashed and then moved together without replacing another file or model.
The owned list shows recorded metadata, not a freshly run integrity check.
Verify, or the Rust-only resolution at launch, rereads every file. The
library loads at most 24 receipts per page, ordered by immutable model
handle; there is no collection size cap. Pages are not a frozen snapshot.
Refresh from the beginning after new models are added.

Recommendations use exact quantized artifact bytes and a provisional planning
floor for runtime headroom, not an advertised RAM/VRAM fit. Actual available
system memory is a snapshot and a reported GPU figure is only used when
supplied by a trusted host observation. Context and KV-cache overhead depend on
the runtime and model; higher context requires separate testing. Nothing
in this feature changes the user's GPU selection or runs a model for a
recommendation.

For endpoint evidence, the public ggml-org fixture
`ggml-org/models-moved@499bc8821c6b12b4e53c5bffcb21ec206f212d81`, file
`tinyllamas/stories260K.gguf`, was read in two exact HTTPS ranges through a
configured OS proxy. Both 206 responses agreed on a strong ETag, the 1,185,376
bytes matched LFS SHA-256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`, and
the GGUF v3 magic matched. No model bytes are included here. This fixture
is for transport evidence only, not a managed recommendation; its repository
does not declare a license. Production direct TLS was unavailable in the
test sandbox, so that receipt is not an installed app end-to-end download.

## Installed surface and scoped evidence

Menu: **Inference → Model library** or **Model marketplace**. Opening the workbench or marketplace does not contact the Hub; an explicit search does. Sources, filenames and digests are expandable. The selected quant, artifact storage, provisional CPU/full-offload estimates and runtime qualification precede download consent. Estimates are not benchmarks, GPU certifications, or download gates. This slice does not claim to start an inference service. Local data, known free space, exact revision/set of files and explicit consent are checked before a transfer. Native Windows stores files for this application, not in the WSL guest; Flatpak retains its offline/no-network permission and can report/verify its own prior local files.

The two Linux-only loopback TLS tests exercise the normal HTTP client, metadata and staged files, native list and re-verification. The disposable local CA and server key are freshly generated by Linux OpenSSL 3 in a private temporary directory for each test process; no key or certificate is committed or uploaded. The deterministic GGUF bytes are generated in memory. The default production trust store rejects that certificate. This is end-to-end native model-store data flow, **not** proof of public Hub access from an installed application or working model inference. In the controlled case, 32,769 bytes of a 147,616-byte file reached disk before cancellation; a changed validator could not advance it, the matching range resumed it, and same-size bytes with a wrong digest never published. The separate production-entry browser suite uses the bundled renderer and exact CSP but typed fixture IPC. Native package execution/actual remote downloads remain separate qualification lanes.


**Refresh library** re-reads the current cursor page by request; there is no
idle filesystem polling. A genuinely absent app data directory is empty, but
a wrong-type, replaced or non-private app directory is not reported as empty.
On Windows, fresh storage directories are created with this account as owner
and with a protected, inheritable owner-only DACL in a single creation call.
Existing directories are validated without rewriting their ACLs. See
[Windows native qualification](../tests/windows-acl-native-coverage.md) and
[installed GUI receipts](../packaging/qa/models-installed.md) for what each
test can and cannot establish.

### Comparing variants for this system

The runtime-format selector filters the Hub results already displayed. A GGUF tag selects listings to inspect, not verified executable models. SafeTensors listings remain browse-only. The filter does not search again, run a backend, or change which download operations are permitted.

On an inspected multi-variant revision, **Compare variants for this system**
reads one local capacity snapshot for the variants shown. Native Linux uses
estimated available host RAM and, when accessible, visible cgroup headroom. This
is neither free physical RAM nor a complete limit for the inference process.
Unknown or inconsistent readings produce no capacity recommendation. An
observed host RAM value on another package does not qualify an inference
adapter or measure VRAM. The planning floor matches the individual file view:
quantized file bytes plus 20% and 512 MiB, excluding context and offload costs.
The optional filter shows managed candidates within that estimate; it does not
block above-estimate files from inspection or a separately consented download.

The Hub tree listing uses the first metadata page, up to 2,000 entries, and
shows up to 128 lexical file groups. The UI reports when the listing was
partial. “Smallest listed file size” compares complete listed file sizes only,
not the bytes still to download after local files or resumable data. It applies
only to shown managed candidates within the estimate on eligible native Linux
packages; ties do not name a preferred file. It does not rank quality, speed,
or likelihood of successful execution.

**Inspect** selects a variant and returns focus to it. It does not prepare or
confirm a download, start a service, accept license terms, or change the
execution target. The comparison module and first snapshot load only after
an explicit request.
