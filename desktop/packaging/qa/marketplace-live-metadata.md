# Opt-in installed Marketplace: public metadata only

This is **external** qualification. Neither a timeout nor an upstream catalog
change should weaken or fail the deterministic installed gate. Never run it in
Flatpak, add a network permission, substitute a mirror or override TLS/proxy.
Use it only by explicit approval in the already planned ordinary Ubuntu 26.04
AppImage session. It doesn't schedule another run or retry requests.

## Reviewed public snapshot

- [Hugging Face Hub API reference](https://huggingface.co/docs/hub/en/api)
- [Bartowski public, Apache-2.0 model card](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF)
- [Immutable tree `41ba88dbac95fed2528c92514c131d73eb5a174b`](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/tree/41ba88dbac95fed2528c92514c131d73eb5a174b)
- [Q4_K_M Git LFS pointer only](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/raw/41ba88dbac95fed2528c92514c131d73eb5a174b/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf): 397,808,192 bytes, SHA-256 `6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653`.
- [Q8_0 Git LFS pointer only](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/raw/41ba88dbac95fed2528c92514c131d73eb5a174b/Qwen2.5-0.5B-Instruct-Q8_0.gguf): 531,068,480 bytes, SHA-256 `25130a98aa782284a7dabea0c23245b2fd371ed47244e79d78b8ec23245fdf96`.

The filenames above were read as the three-line **pointer** metadata; the
weights were not fetched. The repository can be searched, inspected and
compared while the variants remain **Browse only**. The current model-store
policy manages only GGUFs whose supported architecture is attested to be
`llama`; public file metadata does not imply a compatible inference runtime.
Neither a usable output nor a GPU, performance, fit, purchase, review or
download is evidenced by this exercise.

## One-shot procedure

Requires the Marketplace comparison product changes. In the already planned
ordinary Ubuntu 26.04 job, with the exact reviewed
AppImage and source-built same-source CLI (ordinary installed prerequisite),
add the exact source opt-in to the existing command:

```sh
python3 -B desktop/packaging/qa/host-installed-operations.py \
  appimage "$APPIMAGE" "$SOURCE_BUILT_CLI" "$CLI_SHA256" "$NEW_RECEIPT" \
  --package-source "$EXACT_SOURCE_SHA" --qualify-marketplace-at "$EXACT_SOURCE_SHA"
```

Keep any existing deterministic flags. Read `externalMarketplace.status` as
a **separate** result: `verified`, `unverified`, or `notRun` when the baseline
didn't complete. No workflow/permissions are changed. An opted-in run
opens a fresh owned instance only after the existing installed operations.
It enters exactly one query through owned XTest input, opens only that exact
repo result, expands the pinned source, explicitly compares variants, checks
two `Browse only` rows and their listed sizes (not estimated RAM), matches
each full pinned filename, size and digest inside the same file row, and
returns to the empty library without a download-review control.
Comparison uses a local OS capacity sample, not a second Hub operation.
Selector contract v2 recognizes either the reported host-only basis (cgroup
headroom not included), the lower of observed host RAM and cgroup headroom,
or explicit unknown with its comparison filter disabled. Observed amounts
are shown rounded, not hardware, VRAM or fit measurements. An unrecognized
statement fails closed rather than treating unknown as observed.

Output contains fixed stage/reason codes, public pinned metadata and the
bounded capacity result; no accessibility dump, paths or raw provider data.
An inotify watch on the exact private app-local parent covers even
create-and-remove of the model-store root during the supplement; an absent
root before/after without a reliable watch is not sufficient. No IPC
injection, review consent, model transfer, or host launch is performed.

## Local QA

```sh
cargo build --offline --locked --manifest-path desktop/Cargo.toml \
  -p rusty-stack-desktop-engine --example marketplace_metadata_probe
# Run only for an approved single ordinary online metadata check.
# The optional argument is for a pre-existing, empty, owned 0700 fixture
# directory; the probe never creates or writes its model-data child.
./desktop/target/debug/examples/marketplace_metadata_probe \
  --read-only-scratch "$PRIVATE_EXISTING_0700_PARENT"
python3 -B desktop/packaging/qa/marketplace_installed.test.py
node desktop/packaging/qa/marketplace-selector-contract.mjs
```

The selector fixture exercises the actual checked-out renderer with the
reviewed public pointer facts and only simulated typed IPC. It blocks all
outside requests, verifies exact repository/file identity and all three
capacity states with the same Python matcher as installed QA, and separately
covers the renderer's exact-byte disambiguation for similar rounded sizes.
It is not an installed accessibility or live Hub signoff.

The exact shipped transport was invoked locally, first with normal execution
restrictions, then once with approval for the same metadata-only binary.
Both attempts reported `unverified/search/hub-transport-unavailable`.
Both kept the model store absent and made no payload request. The sanitized
production result cannot distinguish DNS, TLS, transport policy or upstream
availability; it is not proof of a Hugging Face outage. No proxy/CA override,
authentication or emulator was used. No retries followed the one approved
ordinary-network attempt. The installed external lane has not run yet.
