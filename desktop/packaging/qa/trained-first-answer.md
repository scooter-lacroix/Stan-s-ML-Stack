# Trained First Answer backend acceptance witness

This is a **separate test-only** acceptance lane, not the existing random-weight
owner CPU fixture or authorization to enable an owner opt-in. The production
package graph and existing owner CPU manifest/workflow remain byte-identical.
No runtime, model body, vendor package, OCI image, raw prompt output, or secret
is committed or uploaded.

## Immutable fixture

- [Pinned public quantized model card](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/README.md)
  identifies the trained HuggingFaceTB/SmolLM2-135M-Instruct model, Apache-2.0,
  quantized by bartowski. Its card bytes are separately pinned in
  `trained-first-answer-model.json`.
- The exact revision's public API file metadata is
  `SmolLM2-135M-Instruct-Q4_K_M.gguf`, 105,454,432 bytes, SHA-256
  `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`.
  This is not the historical, differently sized context-verification model.
- The actual production same-descriptor scanner must rehash every byte and
  verify declared 8,192-token model context and recognized ChatML framing with
  the exact template SHA. A shape-only or unrelated fixture does not qualify.
- The existing pinned owner archive is still
  `8317454b64456fd372b21f6218f435376578b49c`, 44,403,219 bytes, SHA-256
  `2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7`.
  The full authentic Noble ROCm 7.2.1 dependency roster remains the unchanged
  `owner-cpu-manifest.json` at SHA-256
  `1a02bc5960a8074d77e2037e76888682ded942a83b801c60bdf2e67f7b921138`.
  The new pin does not authorize acquiring that 2.598 GB closure.

## Cheap local controls

On a regular non-root Linux x86-64 QA workspace, the ordinary test target runs
only the pin, semantic receipt, bounds, identity and mapping controls.
Neither opt-in stage executes. The actual body scanner may explicitly run
against an already-held, independently verified ordinary fixture file:

```sh
cargo test --locked --offline --manifest-path desktop/Cargo.toml \
  -p rusty-stack-desktop-engine --test trained_first_answer
RUSTY_QA_TRAINED_FIRST_ANSWER_GGUF=/absolute/held/SmolLM2-135M-Instruct-Q4_K_M.gguf \
  cargo test --locked --offline --manifest-path desktop/Cargo.toml \
  -p rusty-stack-desktop-engine --lib \
  model_store::tests::exact_trained_first_answer_starter_has_digest_bound_chat_metadata \
  -- --ignored --exact --nocapture
```

The ordinary negative controls are not inference. The scanner also rejects a
wrong full digest and does not run any model process.

## Prepared ordinary host: two explicit stages, no auto opt-in

Only a separately authorized disposable stock Ubuntu 24.04 x86-64 host with
two available CPU threads, no GPU devices, normal private AF_UNIX support,
trusted stock ELF files and the already-qualified exact read-only 7.2.1
dependency tree can attempt this acceptance. Do not install drivers or system
packages for this lane, use a different backend, forge a namespace, disable a
sandbox, or retry a refused preflight. The existing
[owner CPU harness](owner-cpu.md) describes the signed acquisition and stock
restricted OCI construction; its separate gate is not moved or re-used.

Pin the independently reviewed full source SHA before building the test
binary with its locked toolchain. Obtain the exact single executable path
from Cargo's compiler-artifact JSON for `trained_first_answer` and retain its
digest with the source, pin and prepared-host receipts. The following are
prepared-host operator commands, not a CI or owner authorization:

```sh
cargo test --locked --release --manifest-path desktop/Cargo.toml \
  -p rusty-stack-desktop-engine --test trained_first_answer --no-run \
  --message-format=json-render-diagnostics > "$PRIVATE_QA/build.json"
# TEST must be the exact compiler-artifact executable; verify it independently.
# ARCHIVE must be the already-held independently hashed exact owner archive.
umask 077
HOME_DIR=$(mktemp -d "$PRIVATE_QA/trained-home.XXXXXXXX")
printf 'trained-first-answer-v1\n' > "$HOME_DIR/.trained-first-answer-qa"
chmod 600 "$HOME_DIR/.trained-first-answer-qa"
sha256sum "$TEST" "$ARCHIVE"
env -i PATH=/usr/bin:/bin LANG=C.UTF-8 HOME="$HOME_DIR" \
  RUSTY_TRAINED_FIRST_ANSWER_STAGE=prepare \
  RUSTY_TRAINED_FIRST_ANSWER_OWNER_ARCHIVE="$ARCHIVE" \
  /usr/bin/timeout -k 5s 300s "$TEST" --ignored --exact \
  trained_first_answer_prepare --nocapture
```

The native owner installer imports only the exact supplied release into the
fresh isolated home. The actual ModelStore inspects the current exact public
revision and license, fails if it has drifted, requires explicit exact
review/download, and hashes the downloaded trained model independently.
Never point this stage at an existing user home or pre-populated model store.
A prepared marker alone is not proof of the model or runtime.

From that independently verified fresh home, run the exact compiled Rust
test binary as PID 1 in the already-approved private stock OCI venue. Use
only the test's private writable home and tmpfs, exact read-only AMD tree
and read-only binary. The stock trusted root image is existing, local and
independently qualified; no image pull or new registration is authorized by
this example. Have the qualified host operator create a unique run name and
use the existing owned-container cleanup procedure; verify that container,
temporary files, private home, and externally owned image leases are
settled. Never remove an unidentified or unrelated image.

```sh
docker --host unix:///var/run/docker.sock run --rm --pull=never \
  --name "$EXACT_FRESH_RUN_NAME" --network=none --cap-drop=ALL \
  --security-opt=no-new-privileges --read-only \
  --tmpfs=/tmp:rw,nosuid,nodev,mode=1777,size=64m \
  --pids-limit=128 --user "$(id -u):$(id -g)" \
  --env HOME=/qa/home --env LANG=C.UTF-8 \
  --env RUSTY_TRAINED_FIRST_ANSWER_STAGE=stream --workdir /qa/home \
  --mount "type=bind,src=$HOME_DIR,dst=/qa/home" \
  --mount "type=bind,src=$EXACT_SIGNED_ROCM_TREE,dst=/opt/rocm-7.2.1,readonly" \
  --mount "type=bind,src=$TEST,dst=/qa/qualification,readonly" \
  "$EXACT_PREPARED_STOCK_IMAGE" /qa/qualification --ignored --exact \
  trained_first_answer_stream --nocapture
```

The outer operator must also bound the container run to 330 seconds and
independently confirm cleanup if it times out. The test itself requires
ordinary restricted PID/network/capability/mount policy and proves private
Unix socket create/connect/accept/removal **before** opening the real
worker. It re-verifies the exact model and owner runtime, checks the native
loader, starts the real engine with GPU layers 0, device none, two CPU
threads and automatic recognized ChatML. The owned child flags, mapped AMD
library device/inode, exact Ready fingerprint and process generation are
independently checked.

Two different simple synthetic questions require the actual authenticated
model stream's complete, bounded, semantically appropriate answers (blue /
yellow), not merely nonempty output or a random fixture. This intentionally
does not measure general model quality or performance. Failed or truncated
answers fail qualification. Whether generation succeeds or fails, the test
requests Stop and confirms exit/reap, revoked grant, private socket/alias
removal, and exact Ready/Stopped fingerprint before emitting the single
bounded result marker. The two counts are visible text deltas, not tokens.
The operator must preserve the source and model/runtime fingerprints,
stage/exit/cleanup observations, and only bounded result/counts as the
artifact, not raw answer or logs.

This is an engine-owned **trained CPU** qualification only. It does not
certify a packaged graphical download journey, GPU execution, Serve
endpoints, or Linux frame pacing. Those gates remain separate.
