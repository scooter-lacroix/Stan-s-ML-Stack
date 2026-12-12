# One-shot native Rusty Llama CPU backend qualification

This is **not** an installed desktop, AppImage, Flatpak, physical GPU, model
quality, or benchmark qualification. The ordinary installed packages do not
yet establish these prerequisites. It is a separate, manually approved
CPU-only smoke test through the actual desktop engine on a disposable stock
Ubuntu 24.04 x64 host. Do not schedule it, loop it, retry it, or launch it on
a user's environment. If a prerequisite is unavailable, stop unverified.
No runtime/vendor payload, output text, raw process logs, screenshots, or
local paths are intended for artifact upload.

## Approval and invocation

The reviewer must pin **both** the complete clean checkout commit and the
manifest bytes in workflow wiring outside this harness. Do not derive approval
automatically from files in the requested run. Reviewed manifest digest:

```
1a02bc5960a8074d77e2037e76888682ded942a83b801c60bdf2e67f7b921138
```

Use a free, no-AMD-device `ubuntu-24.04` hosted runner with its already
available local Docker daemon, Rust toolchain, stock system libs and ordinary
non-root token. The gate requires an independently reviewed **from** commit in the workflow and the exact **to** commit in the draft approval, on the same-repository PR’s first qualifying synchronize event. All three build/quality dependencies must have passed. Approval for one transition never carries forward, even if a prerequisite prevents runner assignment. Later pushes, reopens, dispatches and retries do not qualify.

The [original qualification](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47049765265/job/144061103304) and the [separately approved transition](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47052944416/job/144072351611) both skipped before a runner or any step. The [next ordinary draft run](https://github.com/scooter-lacroix/Stan-s-ML-Stack/actions/runs/47061075046/job/144099670841) also skipped by design. These are **not** model, runtime, or inference results. Do not move the gate to a new SHA or initiate a download without fresh approval.

For an approved invocation, pass a fresh evidence name outside the checkout:

```sh
python3 desktop/packaging/qa/owner-cpu-run.py \
  --approval 1a02bc5960a8074d77e2037e76888682ded942a83b801c60bdf2e67f7b921138 \
  --head "$INDEPENDENTLY_APPROVED_EXACT_HEAD" --checkout "$GITHUB_WORKSPACE" \
  --work-parent "$RUNNER_TEMP" --evidence "$RUNNER_TEMP/owner-cpu-result.json"
```

Only upload the bounded `owner-cpu-result.json` if created. Its stage and
bounded code report why the job didn't qualify; no raw debugging output is
emitted. The harness fails with a nonzero status on any uncovered check,
cleanup uncertainty, insufficient disk, incompatible ABI, blocked socket,
unexpected source drift, or no real completion. It does not switch to another
backend or change system configuration.

## Proven boundaries

- Requires 10 GiB genuinely available after test build and staging, and
  rechecks after the standard restricted OCI probe, before AMD downloads. The
  exact 11-deb Noble ROCm 7.2.1 runtime closure consumes 2,598,492,624 network
  bytes and about 8,093,697,024 unpacked bytes (not counting tiny supporting
  assets). Extract authenticated packages largest first with one compressed
  archive at a time. No dkms, driver install, package scripts, sudo, packages
  installed on the host, host environment changes, or paid runners.
- Checks the [AMD-published GPG key and exact 7.2.1 suite](https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.1/install/install-methods/multi-version-install/multi-version-install-ubuntu.html),
  exact signed Noble `Packages.gz`, reviewed package set and SHA/bytes before
  extracting each. Uses the [owner's unchanged pinned fork](https://github.com/scooter-lacroix/Stan-s-ML-Stack/releases/tag/llama-hip-8317454b64456fd372b21f6218f435376578b49c).
  No upstream fork substitute, private source, or stubs.
- Imports an ephemeral local OCI root with only individually checked standard
  ELF files from the running stock distro's existing dpkg inventory (its
  checksums and new SHA-256 inventory digest). This requires those OS files
  to be present and trusted already; no distro package install or remote OCI
  image pull is performed. The staged, verified AMD tree is a read-only
  bind at its documented OCI-local `/opt/rocm-7.2.1`, with host untouched.
  Uses normal Docker confinement, no-new-privileges, zero effective/bounding
  capabilities, same ordinary numeric UID/GID, private PID namespace and
  loopback only, read-only root and private /tmp. A genuine owned pathname
  Unix socket is checked before the bulk download. Unexpected device nodes
  or process/security policy evidence fail closed.
- The actual ModelStore performs public inspect, explicit exact consent,
  download and independent rehash for the [Apache-2.0 fixture](https://huggingface.co/julienkay/tiny-random-LlamaForCausalLM-GGUF).
  Requires its exact commit, size and full SHA from the reviewed manifest
  and uses the app’s recognized built-in ChatML based on verified GGUF bytes;
  it never executes model-provided templates. The published weights are
  randomly initialized; genuine inference says nothing about answer quality.
- The stock loader checks the full owner linkage for unresolved or unexpected
  paths. The engine attests the exact runtime using its usual managed
  location, and the actual owned service child maps the genuine AMD ABI
  closure. Uses two CPU threads, zero GPU layers, a short synthetic input,
  and the standard Unix peer's authenticated readiness and chat stream. A
  positive number of nonempty text deltas and successful terminal finish are
  required, not a claimed token total. The same product lifecycle must stop
  and reap the worker, revoke its grant, and remove private sockets/aliases.
  The OCI cleanup independently verifies the generated containers/image
  names no longer exist before success; mutable QA scratch is disposable.
  No system-level changes, blanket GPU support claims, or elapsed-time claims.

Cheaper local checks, which never fetch AMD or start any runtime:

```sh
python3 desktop/packaging/qa/owner-cpu-test.py
cargo test --locked --offline --manifest-path desktop/Cargo.toml \
  -p rusty-stack-desktop-engine --test owner_cpu_qualification --no-run
```
