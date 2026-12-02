# PR #48 Review-Finding Remediation Spec

Source: review bots on PR #48 (`feat/freetoken-rocm`), reviewed commit `a201e9e`.

- `chatgpt-codex-connector[bot]` — 4 inline comments
- `coderabbitai[bot]` — 28 Major (review body) + 27 Minor (collapsed follow-up)
- `kilo-code-bot[bot]` — 6 (3 WARNING, 3 SUGGESTION, overlapping the above)

Every finding below was re-verified against the source at `a201e9e` before being
accepted. Findings whose stated mechanism did not survive verification are listed
under **Rejected** with the reason. Baseline test state at `a201e9e`:

```
cargo test --lib --no-fail-fast
test result: FAILED. 1626 passed; 1 failed; 9 ignored
    installers::components::fastvideo::tests::test_visibility_masks_select_discrete_archs
```

**The suite must be green when this work lands. That failure is in scope (R37).**

---

## Severity legend

| Tag | Meaning |
|---|---|
| **P1** | Data loss, hangs, or silent wrong-hardware execution. Fix or the PR is not mergeable. |
| **P2** | Broken installer path or misleading state. Fix in this PR. |
| **P3** | Correctness of tests, docs, or defensive messaging. Fix; cheap. |

---

## Global constraints for every work package

1. **Shortest correct diff.** No new dependencies. `std` only.
2. **Match surrounding style** — this codebase uses long explanatory `//` comments
   citing the reason for a fix. Preserve that voice; a comment is cheaper than an outage.
3. **Every non-trivial fix leaves one test** that fails if the logic breaks. Trivial
   doc/text fixes leave none.
4. **Do not touch files outside your package.** Another agent owns them. If a fix
   genuinely requires a foreign file, stop and report instead of editing.
5. **Verification is mandatory and must be quoted.** Minimum for every package:
   ```
   cd rusty-stack && cargo test --lib --no-fail-fast
   ```
   Report the exact final summary line. No claim without pasted output.
6. `cargo build --release` must stay warning-clean for your files.
7. Never weaken or delete an existing passing test to make something pass.

---

# Work Package 1 — `rusty-stack/src/proc_util.rs`

Agent scope: **`rusty-stack/src/proc_util.rs` only.**

This file contains the two P1s in the whole review. Both are real; both were
reproduced empirically before this spec was written.

### R01 — P1 — Probe output is never drained, so verbose probes falsely time out

**Verified.** A standalone replica of `run_command_timeout` given a child that
writes 1 MiB then exits produced:

```
[hw-timing] verbose-1MiB TIMEOUT after 3.007181322s
A verbose-1MiB: NONE (timed out / dropped) in 3.007207092s
B control-echo: Some(6)
[hw-timing] verbose-stderr TIMEOUT after 3.006854714s
C verbose-1MiB-stderr: NONE (timed out) in 3.006879974s
```

The control passed, so the harness itself is sound — the deadlock is real.

**Mechanism.** Lines 41–43 pipe stdout and stderr. The loop at 62–93 only calls
`try_wait()`. A child that writes more than the pipe buffer (64 KiB on Linux)
blocks in `write(2)` waiting for a reader, so it never exits, so `try_wait()`
never returns `Some`, so the deadline fires and the helper returns `None`.
`wait_with_output()` at line 95 is only reached *after* exit — it cannot help.
This regresses behavior versus the `.output()` calls it replaced: those drained
concurrently.

**Blast radius.** Every detection probe now runs through this helper —
`crate::proc_util::run_with_detection_timeout` has call sites in `gpu.rs` (543,
615, 701) and `hardware.rs` (904, 1059, 1080, 1098). A verbose `rocminfo` or a
`lspci` with a large device tree silently loses GPU metadata and runtime ordinals
— which then makes `runtime_device_mask` fail closed or pick the wrong token.

**Required behavior.** Drain stdout and stderr **concurrently with** the deadline
check. Both streams, not just stdout. A probe that writes any volume and exits
before `limit` must return `Some(output)` with complete, uncorrupted bytes.

**Acceptance.**

- `run_command_timeout` reads both pipes while waiting; neither can fill and block.
- Output is complete and not interleaved between the two streams.
- A genuinely slow child still times out at `limit` and returns `None`.
- New test: child writing ≥1 MiB to stdout exits within the limit and returns
  `Some` with the full byte count.
- New test: child writing ≥1 MiB to **stderr** likewise returns `Some`.
- Existing tests (`returns_output_within_limit`, `times_out_and_kills_runaway`,
  `missing_binary_is_none_not_panic`) still pass.

**Implementation note.** Two `std::thread` readers over the pipe handles is the
minimal std-only design. Do not spawn an async runtime. Guarantee you join the
readers before returning so no output is lost or truncated.

---

### R02 — P1 — `process_group(0)` is set after the child is already spawned

**Verified.** `cmd.spawn()` is line 45; the `process_group(0)` call is line 59.
`CommandExt::process_group` configures the *next* spawn, so on the already-running
child it is a no-op.

**Mechanism.** The timeout branch at 71–75 does
`kill -TERM -<child pid>` intending to signal the child's process *group*. Because
the child was never placed in its own group, `-<pid>` does not name that child's
group — the group signal either misses the descendants or hits a different group.
`child.kill()` then reaps only the leader. FastVideo's per-GPU probe children
survive the timeout and keep holding `/dev/kfd`.

This is the exact failure the file's own module doc claims to prevent
("children run in their own process group so a timeout kills the whole probe tree").

**Required behavior.** The child must be in its own process group from the moment
it starts, and timeout cleanup must terminate that whole group.

**Acceptance.**

- `process_group(0)` (or equivalent) is applied **before** `cmd.spawn()`.
- On timeout, the entire group is terminated, then the leader reaped.
- New test: parent that spawns a `sleep` descendant; after `run_with_detection_timeout`
  returns `None`, the descendant is gone. Verify by PID liveness, not by exit status.
- No orphan processes are left after the test suite runs.

**Implementation note.** Prefer an in-process syscall (`libc::kill`, already a
`unix-deps` dependency) over shelling out to `/bin/kill` with a formatted PID
string — the current `Command::new("kill")` also costs a fork on the timeout path
and depends on `kill` being on `PATH`.

---

### R03 — P2 — `wait_with_output()` can block past the deadline

**Verified by inspection.** Line 95 runs outside the deadline loop. If the leader
exits while a descendant still holds the stdout/stderr write ends open, `try_wait()`
returns `Some` at 64, the loop breaks, and `wait_with_output()` blocks on EOF for
as long as the descendant lives. There is no timeout on that call.

**Required behavior.** Collection happens inside the deadline. Both "leader exited"
and "output fully read" must complete before `limit` or the helper reports failure
and reaps the group.

**Acceptance.** With R01's concurrent readers in place, this collapses naturally:
if the deadline expires while a reader is still blocked, kill the group, join the
readers, return `None`. Do not return a partially-read success.

---

# Work Package 2 — env generation: `bootstrap/env_setup.rs`, `platform/environment.rs`

Agent scope: **`rusty-stack/src/bootstrap/env_setup.rs`** and
**`rusty-stack/src/platform/environment.rs` only.**
You must also **expose one new `pub` helper** consumed by Work Package 7 — see R20
for the exact signature. Do not edit `installer.rs` yourself.

### R04 — P2 — Fish mirror never gets `~/.mlstack/bin` on `PATH`

**Verified.** `grep -n 'mlstack/bin' bootstrap/env_setup.rs` → **no matches**.
`generate_fish_env_file_content`'s PATH line (env_setup.rs:788) adds only
`/usr/local/bin /usr/bin /bin /usr/local/games /usr/games {rocm_path}/bin {rocm_path}/hip/bin`.
Meanwhile `platform/environment.rs:748` and `:757` do add it
(`export PATH="$HOME/.mlstack/bin:$PATH"`, `fish_add_path $HOME/.mlstack/bin`),
but only on the `permanent-env` / `activate-global.fish` path.

**Mechanism.** `ft`, `vllm-serve`, and `llama-serve` are written to
`~/.mlstack/bin`. A fish session whose env came only from `conf.d/mlstack_env.fish`
does not have that directory on `PATH`, so every managed launcher is
"command not found" — while bash works. Silent fish-only breakage.

**Required behavior.** The generated fish mirror exports `~/.mlstack/bin` on
`PATH`, guarded for idempotency exactly like the ROCm entries.

**Acceptance.**

- `generate_fish_env_file_content` emits a `contains -- $HOME/.mlstack/bin $PATH; or set -gx PATH $HOME/.mlstack/bin $PATH`-style guarded entry.
- New test asserts the emitted fish content contains `$HOME/.mlstack/bin` on a PATH line.
- Re-sourcing does not duplicate the entry (assert the `contains` guard is present).

### R05 — P2 — MIGraphX overlay is emitted unconditionally-checked, but ordering is wrong

**Verified.** `migraphx_fixed_core_bash_block` (env_setup.rs:998) guards with
`case ":$LD_LIBRARY_PATH:" in *:"<migraphx lib>":*) ;; *) prepend ;; esac`.
It prepends only when the directory is **absent**.

**Mechanism.** If `LD_LIBRARY_PATH` already contains the managed MIGraphX dir but
positioned *after* the distro MIGraphX dir, the guard sees "already present", skips,
and the loader resolves the **distro** `libmigraphx` — reintroducing precisely the
compile hang the overlay exists to fix. Same defect in the fish analogue
(`migraphx_fixed_core_fish_block`, env_setup.rs:1031).

**Required behavior.** The two managed entries
(`~/.mlstack/migraphx/lib/migraphx/lib` then `~/.mlstack/migraphx/lib`) are
**first**, in that order, whether or not they were already present. Re-sourcing
must be idempotent: no duplicate accumulation and no order drift.

**Acceptance.**

- Bash block: removes existing occurrences of the managed entries, then prepends
  them in the required order.
- Fish block: same semantics via `contains`/filtering, not blind prepend.
- New test: given a pre-populated `LD_LIBRARY_PATH` whose value lists the managed
  dir *after* the distro dir, sourcing the block yields the managed dir at position 0.
- New test: sourcing twice produces byte-identical output (idempotent).
- Existing assertions in `env_setup.rs` at ~1738 and ~1760 still pass.

### R06 — P2 — `ORT_MIGRAPHX_MODEL_CACHE_PATH` is exported but its directory is never created

**Verified.** `grep -rn 'migraphx_cache' --include=*.rs .` returns only the three
`format!` sites in `platform/environment.rs` (1012, 1051, 1142) and their test
assertions (1527, 1536, 1553). **No code creates the directory.**

**Mechanism.** MIGraphX writes compiled programs to this path and does not create
it. Inside the ORT MIGraphX EP a failed save can fail inference. Every install,
new or upgraded, exports a path to a directory that does not exist.

**Required behavior.** The cache directory exists whenever the path is exported.

**Acceptance.**

- `normalize_mlstack_env` creates `~/.mlstack/migraphx_cache` in **both** the
  new-file and existing-file branches.
- Directory creation failure is a surfaced error, not a silent `let _ =`.
- New test: running the normalize path against a temp `HOME` with no
  `.mlstack/migraphx_cache` creates it, and the exported value matches.

### R07 — P3 — Fish mirror comparison includes a per-second timestamp

**Verified.** `generate_fish_env_file_content` interpolates `{date}`; the caller in
`installer.rs` compares with `!=` before writing. A refresh with no setting change
still rewrites the mirror.

**Required behavior.** Compare only *settings*, ignoring the generated timestamp —
or make the timestamp change-detection-safe. Report `Updated` when either file
actually changed.

**Acceptance.** A second consecutive refresh with unchanged settings performs no
write and reports `Unchanged`. (You may expose a small comparison helper from
`env_setup.rs`; Work Package 7 will call it.)

> **Note for the WP7 interface:** changing what the caller reports is WP7's job.
> Here, provide the mechanism: a `pub fn` in `env_setup.rs` that compares two
> generated env bodies ignoring the `# Date:` line, e.g.
> `pub fn env_content_equivalent(a: &str, b: &str) -> bool`.

### R08 — P3 — `env_setup.rs` MIGraphX tests share the system temp dir

**Verified.** The tests near 1734–1760 build fixture paths under a shared temp
root. Two concurrent test processes can remove each other's library between
fixture creation and assertion.

**Required behavior.** Each test run uses a private temporary directory.

**Acceptance.** Tests use `tempfile::tempdir()` (already a dependency) and clean up
only their own tree. Tests remain host-independent.

### R09 — P3 — HIP mask re-applies physical ordinals at the HIP layer

**Verified.** `generate_env_file_content` emits `ROCR_VISIBLE_DEVICES`,
`HIP_VISIBLE_DEVICES`, and `CUDA_VISIBLE_DEVICES` all set to the **same**
`{hip_visible_devices}` value (env_setup.rs:618–620), which in ordinal mode is a
*physical* ROCr ordinal. `HIP_VISIBLE_DEVICES` is documented by AMD as filtering
*within the already-ROCr-filtered, renumbered* set.

**Mechanism.** Host with iGPU at ordinal 0 and a single UUID-less dGPU at ordinal 1.
The mask is `"1"`. `ROCR_VISIBLE_DEVICES=1` correctly exposes the dGPU — which then
occupies **HIP position 0**. `HIP_VISIBLE_DEVICES=1` asks HIP for its position 1,
which does not exist, so the only GPU is filtered out. `PYTORCH_ROCM_DEVICE=0` does
not undo that.

**Required behavior.** Do not apply a physical ordinal mask at the HIP layer.
ROCr is the physical filter; if a HIP mask is emitted at all it must use
*visible positions* (`0,1,…` over the surviving set). Apply the same rule in the
installer merge defaults and the fish output.

**Acceptance.**

- Ordinal mode: `ROCR_VISIBLE_DEVICES` carries physical ordinals; the HIP/CUDA
  layer either carries visible positions or is left unset with a comment
  explaining ROcr is authoritative.
- UUID mode: unchanged (the same UUIDs are valid at every layer).
- New test: single-dGPU-plus-APU in ordinal mode never emits a HIP mask that
  would filter out the only visible device.
- New test: UUID mode output is byte-identical to today's.

### R20 — interface for Work Package 7

Expose from `bootstrap/env_setup.rs`, for WP7 to call from the
`ensure_mlstack_env` merge path:

```rust
/// Append the managed patched-MIGraphX-core LD_LIBRARY_PATH overlay to an
/// existing env body, idempotently. Returns the body unchanged when no patched
/// core is installed.
pub fn merge_managed_migraphx_overlay(contents: &str, home: &str) -> String;
```

Behavior: if `migraphx_fixed_core_bash_block(home)` is empty → return `contents`
unchanged. Otherwise append the block if its marker is not already present, so
repeated merges stay idempotent. Also make `migraphx_fixed_core_bash_block`
`pub` if needed.

---

# Work Package 3 — `rusty-stack/src/gpu.rs`

Agent scope: **`rusty-stack/src/gpu.rs` only.**

### R10 — P1 — The gfx-arch fallback can bind a wrong runtime ordinal

**Verified.** `enrich_gpus_from_agents` (gpu.rs:893–932) matches, in priority
order, by UUID then by gfx arch among cards where `runtime_gpu_ordinal.is_none()`.
`gpus` order comes from `read_dir("/sys/class/drm")`, which is **not sorted** —
`detect_discrete_amd_gpus` sorts by PCI slot (gpu.rs:943) only *after* enrichment.

**Mechanism (two variants, both real):**

1. Same-gfx cards A, B in sysfs order A, B. A has a UUID, B does not. rocminfo lists
   B first. The gfx fallback hands B's ordinal to A (first unassigned card with that
   gfx), and A's later exact-UUID pass can no longer fix it because the ordinal slot
   is taken. B ends with no identity, the mask fails, detection is lost.
2. Two cards, no UUIDs, same gfx. `gpus` order is B, A while rocminfo says A is
   ordinal 0 and B is ordinal 1. The mask then emits `1,0` for PCI-ordered rows —
   workloads run on the **wrong physical GPU with no error**. The later PCI sort does
   not fix it because each card carries its assigned ordinal along.

**Required behavior.**

- Exact UUID matches are resolved **first**, for all agents, before any gfx fallback.
- The gfx fallback must never bind an ordinal when the match is ambiguous
  (more than one unassigned card and agent share that gfx arch). Ambiguity fails
  closed rather than guessing an ordinal.
- Prefer a genuinely unique identity (PCI address / BDF) where available.

**Acceptance.**

- New test: UUID-bearing and UUID-less same-gfx cards where rocminfo order is
  reversed relative to sysfs → each card gets the correct ordinal.
- New test: two same-gfx UUID-less cards, `gpus` order reversed from rocminfo →
  **no** ordinal is assigned by fallback (ambiguous), and the mask path reports an
  error instead of emitting a guessed token.
- New test: unambiguous gfx fallback still works (one card, one agent).
- Existing gpu tests unchanged and passing.

### R11 — P2 — `GPU-XX` placeholder is stored as a real UUID

**Verified.** `parse_rocminfo_text` (gpu.rs:664–666) takes any `Uuid:` value
verbatim into `Some(...)`. ROCr emits `GPU-XX` for agents with an unsupported UUID.

**Mechanism.** The mask builder's first branch (`dgpus.iter().all(|g| g.uuid.is_some())`)
sees a `Some` and emits `GPU-XX`, which ROCr cannot resolve — every GPU filtered
out, or a bogus token. It also suppresses the clean ordinal fallback.

**Required behavior.** Only accept syntactically valid GPU UUIDs from rocminfo;
treat `GPU-XX` and any malformed value as *no UUID* so the ordinal fallback applies.

**Acceptance.**

- New test: rocminfo text with `Uuid: GPU-XX` parses to `uuid: None`.
- New test: a card whose only identity is `GPU-XX` plus a valid ordinal yields the
  ordinal in `runtime_device_mask`, never `GPU-XX`.

### R12 — P1 — The rocminfo ordinal probe inherits `ROCR_VISIBLE_DEVICES`

**Verified.** `parse_rocminfo_agents` (gpu.rs:700) builds
`Command::new("rocminfo")` and sets no environment; it inherits the parent's.

**Mechanism.** Host with iGPU at 0, UUID-less dGPU at 1, and an inherited
`ROCR_VISIBLE_DEVICES=1`. Inside the probe the iGPU is hidden, so rocminfo
renumbers the dGPU to ordinal **0**. Enrichment records `0`. The persisted mask
`"0"` then selects the **iGPU**. Silent wrong-hardware execution.

**Required behavior.** The detection subprocess must observe the true physical
topology: remove `ROCR_VISIBLE_DEVICES` (and the HIP/CUDA aliases) **for this
probe only**. Never mutate the operator's mask for workloads.

**Acceptance.**

- Probe explicitly `.env_remove`s the visibility variables from the child.
- New test: with `ROCR_VISIBLE_DEVICES` set in the parent, the constructed probe
  command has that variable removed.
- A comment states the reason: ordinals must be physical, not filtered.

### R13 — P1 — iGPU arch learned from rocminfo is never reclassified

**Verified.** The integrated/discrete decision uses lspci name + PCI ID + sysfs
VRAM. `enrich_gpus_from_agents` fills `gfx_arch` at gpu.rs:925–929 **after** that
decision, and never revisits `is_integrated`.

**Mechanism.** A device with an unrecognized lspci name and a PCI ID outside
`INTEGRATED_PCI_DEVICE_IDS` is classified discrete. rocminfo then reports an
iGPU-only arch (`gfx1103`). The card stays `is_integrated == false`, its UUID enters
`ROCR_VISIBLE_DEVICES`, and the iGPU is exposed — the exact segfault the module
contract forbids.

**Required behavior.** After the rocminfo match sets `gfx_arch`, apply the
iGPU-only architecture check to the updated value. The check is one-way: it may set
`is_integrated = true` and must never clear it.

**Acceptance.**

- New test: a device classified discrete whose enrichment yields `gfx1103` ends
  with `is_integrated == true` and is absent from `detect_discrete_amd_gpus()`.
- New test: a genuinely discrete arch is never reclassified (no clearing).

### R14 — P2 — Mask error message misreports complementary identities

**Verified.** `runtime_device_mask` (gpu.rs:989–1000) filters
`uuid.is_none() && runtime_gpu_ordinal.is_none()` for the error list.

**Mechanism.** GPU A has only a UUID, GPU B has only an ordinal. Neither uniform
mode applies, but the filter selects **nothing**, so the error reads
`GPU(s) at PCI  expose neither ...` with an empty slot list — useless to the operator.

**Required behavior.** Report which slots lack UUIDs and which lack ordinals, and
keep refusing to emit a mixed mask.

**Acceptance.**

- New test: complementary-identity input produces an error naming both slots and
  which identity each is missing.
- Refusal to emit a mixed mask is preserved (existing behavior).

### R15 — P3 — Docs promise survivors stay visible on a stale UUID mask

**Verified against ROCr behavior.** A mask of full UUIDs where an earlier-listed
device has been removed does not select the iGPU, but `amd_filter_device.cpp`
stops processing at the unresolvable UUID, so **no** GPU is exposed.

**Required behavior.** Correct the doc comment so it does not promise that all
survivors stay visible. Document the real limitation and require a mask refresh
after device removal.

**Acceptance.** Doc comment updated; no behavior change. No new test.

---

# Work Package 4 — FreeToken cluster

Agent scope: **`rusty-stack/src/installers/components/freetoken.rs`**,
**`rusty-stack/src/platform/registry.rs`**, **`rusty-stack/src/state.rs`**,
**`rusty-stack/src/uninstall.rs` only.**

### R16 — P1 — Venv entry point is interpolated into the launcher unquoted

**Verified.** `launcher_script` (freetoken.rs:399–406) ends the format string with
`... PYTHONPATH=\"$NEWPP\" exec {} \"$@\"` and passes
`venv_dir().join("bin").join("ft").to_string_lossy()` as `{}`.

**Mechanism.** `HOME=/home/ML User` ⇒
`exec /home/ML User/.mlstack/venvs/freetoken/bin/ft "$@"` ⇒ the shell runs
`/home/ML`, so `ft` never starts. `"$@"` must remain a separate expansion.

**Required behavior.** The generated path is emitted as a single shell word.

**Acceptance.**

- Launcher content quotes/escapes the path so a home containing spaces (and other
  shell metacharacters) works.
- New test: a config whose venv path contains a space produces a launcher whose
  `exec` line has the path as one word, and whose argv still ends with `"$@"`.

### R17 — P1 — `for d in "$PYTHONPATH"` never splits on colon

**Verified.** freetoken.rs:400 contains
`OLDIFS=\"$IFS\"; IFS=:\nfor d in \"$PYTHONPATH\"; do`. Quoting the expansion
makes it a **single word**; changing `IFS` cannot split it.

**Mechanism.** With `PYTHONPATH=<ONNX build>:<RCCL shim>`, the loop runs once with
`d` equal to the whole string. `[ "$d" = "$ORPATH" ]` is false, the ONNX entry is
kept, and it precedes the venv's site-packages — shadowing venv imports, the exact
failure the launcher exists to prevent.

**Required behavior.** Split on colons **without glob expansion**, remove only the
exact ONNX entry, preserve the RCCL entry, and preserve the order of the rest.

**Acceptance.**

- Multi-entry `PYTHONPATH` loses exactly the ONNX-build entry.
- Order of remaining entries is preserved; empty entries dropped.
- New test: `A:<ONNX>:B` ⇒ `A:B`; `A:B` ⇒ `A:B`; `<ONNX>` ⇒ empty.
- A path containing `*` or `?` is not glob-expanded.

### R18 — P1 — Install smoke test replaces the mask with raw index `0`

**Verified.** `build_smoke_test_command` (freetoken.rs:374–387) sets
`("ROCR_VISIBLE_DEVICES", "0")` unconditionally.

**Mechanism.** On a host where ROCr lists the iGPU at 0 and the stack selected a
dGPU at 1, the smoke test runs on the **iGPU** (or nothing). It can then pass or
fail for reasons unrelated to the real serving device.

**Required behavior.** Preserve the operator mask, or use the canonical
discrete-device mask; select visible device `0` only *after* that mask is applied.

**Acceptance.**

- The smoke command no longer hardcodes a physical `0`.
- New test: with a supplied discrete mask, the smoke env carries that mask (and any
  position selection is relative to it).

### R19 — P2 — Inherited extra-index can select a non-HIP torch wheel

**Verified.** `build_pip_install_command` sets `--index-url <rocm>` (freetoken.rs
~253) but does not clear inherited index configuration.

**Mechanism.** `--index-url` replaces the *primary* index only. A site-wide
`extra-index-url` (pip.conf / env) that offers a preferred non-HIP `torch` can win
resolution. The guard added for package names does not inspect resolved wheels, so
a CUDA or CPU torch can be installed and only the later import/timeout notices.

**Required behavior.** Isolate the torch install from inherited index settings, and
verify `torch.version.hip` is set before installing the remaining dependencies.

**Acceptance.**

- Torch install does not consult inherited index config.
- A missing/empty `torch.version.hip` fails the install with an actionable message
  rather than proceeding.
- New test: command construction includes the isolation mechanism and the
  HIP-verification step.

### R21 — P2 — `~/.mlstack/bin/ft` leftover is treated as "installed"

**Verified.** `registry.rs:422` ORs the import probe with
`home.join(".mlstack").join("bin").join("ft").exists()`.

**Mechanism.** Remove the venv, keep the launcher: the import fails but the `.exists()`
fallback reports installed, version lookup returns `"installed"`, while
`component_status` reports false. Contradictory state, and a broken launcher.

**Required behavior.** Require a successful import **or** a launcher whose target
actually exists. A launcher file alone is not an install receipt.

**Acceptance.**

- New test: launcher present + venv absent ⇒ not installed.
- New test: launcher present + venv present + import OK ⇒ installed.

### R22 — P2 — Registry queries ignore `FREETOKEN_VENV_PYTHON`

**Verified.** `FREETOKEN_VENV_PYTHON` is honoured in
`component_status.rs:644` but **not** in the `registry.rs` queries (407 and 582),
which hardcode `~/.mlstack/venvs/freetoken/bin/python`.
`grep -rn 'FREETOKEN_VENV_PYTHON' --include=*.rs .` matches only
`component_status.rs` (37, 644).

**Mechanism.** If FreeToken lives only at the override path, `component_status`
says installed and registry says not installed.

**Required behavior.** Both paths use one shared resolver that honours the override
and keeps the supplied `home` canonical fallback.

**Acceptance.** One helper, used by both call sites; new test covering override
present/absent.

### R23 — P2 — Uninstall leaves the dedicated venv and `ft` launcher

**Verified.** `uninstall.rs:73` adds `"freetoken"` to the shared pip-uninstall list,
which runs against `resolve_canonical_python_bin()` — the shared interpreter. The
venv at `~/.mlstack/venvs/freetoken` and `~/.mlstack/bin/ft` are separate artifacts.
`uninstall.rs` steps 1–5 (pip, system packages, `/opt/rocm`, env files, registry)
never touch them, so without `--purge-mlstack-dir` both survive while the registry
is cleared.

**Required behavior.** Remove those specific managed artifacts; exclude FreeToken
from the shared pip uninstall; keep unrelated logs/caches.

**Acceptance.**

- Ordinary uninstall removes the FreeToken venv and launcher.
- `--purge-mlstack-dir` behavior unchanged.
- New test: reason over a temp `HOME` with both artifacts present.

### R24 — P3 — FreeToken's registry location records the wrong environment

**Verified.** `installer.rs:3587` maps `"freetoken" => vec!["freetoken"]`, and the
registry pairs ownership with `install_target_location()` (installer.rs:3598),
which returns the named or global env.

**Required behavior.** Record the location the FreeToken arm actually used
(`~/.mlstack/venvs/freetoken`) while keeping existing logic for shared packages.

**Note.** The registry write is orchestrated in `installer.rs`, which WP7 owns.
Do the part that lives in your scope; **report** precisely what WP7 must call.
Coordinate on the helper name and say so in your final report.

### R25 — P3 — `Component.note` is hidden for non-experimental components

**Verified.** `state.rs:603` sets `experimental: false` for FreeToken while
`note` (604–611) carries the "fp8/MXFP4/NVFP4 checkpoints are NOT supported on RDNA
consumer GPUs — use bf16 or Q4_K/Q6_K GGUF" warning.

**Mechanism.** The panel renders a note only when `experimental` is true, so the
compatibility warning never reaches the user.

**Required behavior.** Compatibility information is displayed for non-experimental
components.

**Acceptance.** The note renders for FreeToken; experimental components unaffected.

### R26 — P3 — `test_venv_layout` is home-directory-name dependent

**Verified.** freetoken.rs:453–456 asserts `!venv.contains("/global")`. With
`HOME=/home/globaluser` the path contains `/global` and the test fails spuriously.

**Required behavior.** Assert against the expected path, or use a fixed test dir.

**Acceptance.** Test passes under a `HOME` containing `global`; still rejects the
genuinely shared global venv.

---

# Work Package 5 — components A

Agent scope: **`installers/components/fastvideo.rs`**,
**`installers/components/onnxruntime.rs`**,
**`installers/components/migraphx_python.rs`**,
**`installers/components/comfyui.rs` only.**

### R27 — P1 — A currently-failing test: malformed vs UUID masks conflated

**Verified — this is the red test in the baseline suite.**

```
---- installers::components::fastvideo::tests::test_visibility_masks_select_discrete_archs stdout ----
panicked at src/installers/components/fastvideo.rs:1667:9:
assertion failed: select_visible_gpu_archs(&archs, Some("bad,9"), None, None).is_empty()
```

Cause: line 146 `Err(_) => all_numeric = false` treats **any** non-numeric token as
a UUID. `"bad"` is not a UUID. Line 149–156 then falls back to *all* enumerated
archs, so the function returns both instead of empty.

**Required behavior.** Distinguish three cases explicitly and independently of each
other:

1. Valid UUID/device tokens (`GPU-…`) — positional mapping is meaningless, so a
   superset fallback to every enumerated arch is correct.
2. Malformed tokens — not a UUID, not a number → **fail closed** (empty result),
   which is what the retained test demands.
3. Numeric tokens, all out of range → the documented fallback decision; state the
   intended result in a comment and cover it with a test.

**Acceptance.**

- `cargo test --lib` has **zero** failures.
- `test_visibility_masks_select_discrete_archs` passes **without weakening its
  existing assertions**.
- New test: a `GPU-…` UUID mask selects all enumerated archs (preserves R27's
  intended new behavior).
- New test: a malformed token yields an empty result.
- Comment states the malformed-vs-UUID distinction so it cannot regress.

> This is kilo's WARNING at fastvideo.rs:152 ("fallback doesn't trigger when the mask
> has only out-of-bounds numeric indices") — the same function, adjacent branch.
> Address both branches together with explicit tests.

### R28 — P2 — MIGraphX smoke passes on CPU fallback

**Verified.** `onnxruntime.rs:455–470`: providers are
`[("MIGraphXExecutionProvider", {...}), "CPUExecutionProvider"]`, then `sess.run(...)`,
then `print("MIGraphX compile smoke test OK")`. There is no
`get_providers()` assertion and no `disable_fallback()`.

**Mechanism.** ORT retries with CPU when an EP fails to initialize, and can retry on
`EPFail` at run time. So a model that never executed on the GPU prints OK and exits 0.
This silently defeats the one check that guards the compile-hang fix.

**Required behavior.** Require MIGraphX to actually be the executing provider.

**Acceptance.**

- After session creation, assert `MIGraphXExecutionProvider` is in
  `sess.get_providers()`.
- Call `sess.disable_fallback()` before inference.
- The existing explicit legacy-provider skip is unchanged.
- New/extended test asserts the generated script contains both the provider
  assertion and `disable_fallback`.

### R29 — P2 — `MIGRAPHX_ENABLE_TEST=Off` does not disable tests

**Verified.** `migraphx_python.rs:447` passes `-DMIGRAPHX_ENABLE_TEST=Off`
alongside `cmake --build -j` (458). In `rocm-7.2.3` the test directory is gated on
`BUILD_TESTING`, which CTest enables by default, and the test targets belong to the
default build.

**Mechanism.** The "core-only" build compiles the full test suite anyway: extra
minutes and extra disk on a build the user already waits 30–90 min for.

**Required behavior.** Use `-DBUILD_TESTING=OFF`. Keep `MIGRAPHX_ENABLE_TEST=Off`
only if it does no harm (it is harmless; retain or drop, but the build must not
compile tests).

**Acceptance.** Command construction includes `-DBUILD_TESTING=OFF`; test asserts it.

### R30 — P2 — `PyOpenGL` pin is defeated by an upstream range

**Verified.** `comfyui.rs:117–139` `inject_managed_extras` skips a managed package
when any retained line `starts_with(prefix)` where `prefix` is the lowercased name
before `==`.

**Mechanism.** Upstream ships `PyOpenGL>=3.1.8`. It passes the CUDA filter and
starts with `pyopengl`, so `PyOpenGL==3.1.10` is never added. `PyOpenGL-accelerate`
has no matching line so its exact pin **is** added. pip may keep an installed
3.1.8 (it satisfies `>=3.1.8`) while the accelerator is pinned to 3.1.10 — the pair
drifts, contradicting the constant's stated invariant. Prefix matching also lets a
`PyOpenGL-accelerate` line suppress the core pin.

**Required behavior.** After injection the body contains exactly one `PyOpenGL`
requirement (`PyOpenGL==3.1.10`) alongside the accelerator pin; upstream range
lines for it are gone; names compare **exactly**, not by prefix. Idempotence
preserved (the existing injection test must still pass).

**Acceptance.**

- New test: body containing `PyOpenGL>=3.1.8` ⇒ result has exactly one
  `PyOpenGL==3.1.10` and no `PyOpenGL>=` line.
- New test: a `PyOpenGL-accelerate==3.1.10` line does not suppress the core pin.
- Existing idempotence test unchanged and passing.

### R31 — P3 — Relative `MLSTACK_FASTVIDEO_SOURCE` breaks the clone

**Verified.** `git_head_at` validates from the process cwd but the accepted
override is returned as-is; `git_clone` resolves it from
`/tmp/FastVideo_ROCm_build`.

**Required behavior.** An accepted local override becomes an absolute path. Network
fallback unchanged.

**Acceptance.** New test: relative override resolves absolute; network path unaffected.

---

# Work Package 6 — components B

Agent scope: **`installers/components/vllm_multi.rs`**,
**`installers/components/llama_cpp.rs`**,
**`installers/components/rccl.rs`**, **`benchmarks/mod.rs` only.**

### R32 — P1 — Tensor-parallel detection misses the separate-argument form

**Verified empirically.** Running the launcher's own expression:

```
A separate-tps=[]                                    # vllm-serve MODEL --tensor-parallel-size 2
B equals-tps=[tensor-parallel-size=2]                # vllm-serve MODEL --tensor-parallel-size=2
C separate-tp=[]                                     # vllm-serve MODEL --tp 2
D equals-tp=[--tp=2]                                 # vllm-serve MODEL --tp=2
```

`printf '%s\n' "$@"` puts the option and value on **different lines**, and the
regex requires `[= ]` on one line.

**Mechanism.** With `MLSTACK_VLLM_KEEP_RCCL` unset, the common invocation form is
undetected, so the launcher strips the RCCL overlay — the overlay its own comment
says TP>1 requires — and multi-GPU serving breaks on exactly the systems the
automatic selection was written for.

**Required behavior.** Parse the argument vector directly. Support `--opt value`,
`--opt=value`, `--tp value`, `--tp=value`, and compare the **whole integer** with 1.

**Acceptance.**

- Shell-level test proving all four forms above are detected.
- Runs with TP = 1, and no TP flag, are **not** detected (no false positive).
- Values such as `--tensor-parallel-size 10` are detected (whole-integer compare).

### R33 — P2 — `pip check` failure is reported as consistency

**Verified.** `vllm_multi.rs:543–558` runs `pip check`, reads only `proc.stdout`
and classifies lines; it never inspects `proc.returncode` or `proc.stderr`.

**Mechanism.** If `pip check` itself fails (execution diagnostic on stderr, empty
stdout) the classifier finds no lines, prints "closure consistent", and exits 0 —
turning the previous command's failure into a pass.

**Required behavior.** Inspect `returncode`/`stderr`. Continue to allow classified
foreign-package conflicts, but fail when the checker could not produce a valid result.

**Acceptance.** New test: non-zero return with empty stdout ⇒ failure reported.

### R34 — P2 — Configured Python path is not shell-escaped in the launcher

**Verified.** `vllm_multi.rs:225` renders `exec {python} -m vllm.entrypoints.cli.main serve "$@"`.

**Mechanism.** `python_bin = /home/ML User/venv/bin/python` ⇒ the shell tries to
execute `/home/ML`. Identical class of bug to R16.

**Required behavior.** Emit the interpreter as one shell-escaped argument; keep the
module arguments and `"$@"` separate.

**Acceptance.** New test with a spaced path asserts one shell word for the interpreter.

### R35 — P2 — llama.cpp launcher/link paths ignore the configured prefix

**Verified.** `launcher_script` (llama_cpp.rs:331) hardcodes
`LLAMA_HOME="$HOME/.mlstack/components/llama-cpp"`, and `expose_on_path` (364)
uses `resolve_install_bin_dir(home)`, while `install_prefix()` (273) and
`install_bin_dir(home)` (280) already exist and honour configuration.

**Mechanism.** With `install_prefix = .mlstack/custom-llama`, the launcher execs a
missing binary — or a **stale older installation** at the default path.

**Required behavior.** Generate the launcher from `self.config.install_prefix()`
and symlink targets from `self.config.install_bin_dir(home)`. Default config output
must be byte-identical to today.

**Acceptance.** New test: custom prefix produces matching launcher/symlink paths;
default config output unchanged.

### R36 — P2 — AITER device prioritisation never matches UUID tokens

**Verified.** `prioritize_gpu_list_for_arch` (installer.rs:7290) splits the mask and
looks each token up in `detect_gpu_arch_by_id()` (7248), whose keys are the digits
parsed from `GPU ID:` lines. It is called from installer.rs:2196 and 6709.

**Mechanism.** In UUID mode the tokens are `GPU-<uuid>` — never a key — so
`preferred_pos` is `None` and the list is returned unchanged. When the target-arch
device is not already first, AITER runs against a device of the wrong architecture.

**Required behavior.** Map each UUID token to the same device identity ordinal
tokens use, then move the matching token to the front. Return the **original
visibility tokens**, changing only their order.

**Note.** `installer.rs` is WP7's file. Do the mapping logic in your scope if it can
live with the GPU/arch helpers; otherwise **report the precise call-site change**
WP7 must make. Coordinate and state the interface in your final report.

### R37 — P3 — `rccl.rs` swallows the mask error

**Verified.** kilo WARNING + CodeRabbit: `prepare_remediation` converts a
`runtime_device_mask` error into an empty vector.

**Mechanism.** A two-GPU host with an unidentified card has a perfectly actionable
error (PCI slot + "install rocminfo") which is replaced by the useless
"RCCL remediation requires at least two ROCr visibility tokens".

**Required behavior.** Preserve the original error through `prepare_remediation`.
Keep the early skip for hosts with fewer than two GPUs; never fall back to guessed
ordinals.

**Acceptance.** New test: mask error propagates with its PCI-slot detail.

### R38 — P3 — `parse_visibility_tokens` mishandles quoting/escapes

**Verified.** kilo SUGGESTION, rccl.rs:505. Tokens are split naively on `,`/whitespace.

**Required behavior.** Handle quoted tokens and escaped commas, or reject them with
a clear error rather than mis-parsing.

**Acceptance.** New test covering a quoted value with an embedded comma.

### R39 — P2 — Benchmark joins ROCm-SMI readings to torch devices by index

**Verified.** `benchmarks/mod.rs:859` area pairs `cuda:N` with `rocm-smi -d N`.
`rocm-smi` enumerates **host** devices independently of `ROCR_VISIBLE_DEVICES`.

**Mechanism.** iGPU at SMI 0, only the dGPU visible to torch: `cuda:0` is the dGPU
but `rocm-smi -d 0` queries the iGPU. The wrong name can overwrite the dGPU row or
cause the row to be dropped.

**Required behavior.** Match by PCI address or UUID. When no verified match exists,
keep the torch row without SMI readings rather than attaching foreign data.

**Acceptance.** New test: independent enumeration order yields no mismatched
attachment; rows survive without SMI data.

---

# Work Package 7 — `rusty-stack/src/installer.rs`

Agent scope: **`rusty-stack/src/installer.rs` only.** This is the highest-traffic
file in the PR; keep the diff tight and justify every hunk.

### R40 — P1 — `force: false` leaves an existing env without the MIGraphX overlay

**Verified.** installer.rs:6127 calls
`ensure_mlstack_env(ctx.user_home, ctx.install_method, false)` after a successful
patched-core build. With an existing `~/.mlstack_env`, control enters the merge
branch at 822 (`env_path.exists() && !force`), which runs `sanitize_mlstack_env`
(1074) and writes. `sanitize_mlstack_env` neither calls
`migraphx_fixed_core_bash_block` nor preserves any such block, and it **rewrites**
the `LD_LIBRARY_PATH` line to a fixed value (1176–1179) that omits the patched dirs.
The fish mirror **is** regenerated (886), so fish gains the overlay and bash does not.

**Mechanism.** The user pays 30–90 minutes for the patched core, sources
`~/.mlstack_env` in bash, and still resolves the **distro** `libmigraphx` — the
compile hang survives the fix. Divergent bash/fish state is the exact bug the fish
mirror block was written to kill.

**Required behavior.** After a successful patched-core install, an existing bash
`~/.mlstack_env` must contain the guarded fixed-core overlay.

**Acceptance.**

- Call `bootstrap::env_setup::merge_managed_migraphx_overlay(&updated, user_home)`
  (interface from R20) on the merge path, after `ensure_gpu_metadata_exports` and
  before the write.
- Idempotent: a second refresh does not duplicate the block.
- New test: pre-existing `.mlstack_env` + a patched core present ⇒ result contains
  the guarded overlay; run twice ⇒ identical output.
- New test: no patched core ⇒ output byte-identical to today.

### R41 — P2 — Reconciliation runs for installs that changed no managed packages

**Verified.** installer.rs:429–431:
`if component.category != Category::Performance && component.id != "pytorch" { reconcile_managed_python_packages(...) }`
inside the success branch.

**Mechanism.** A standalone `rccl-repair`, or FreeToken (installs into a separate
venv), triggers reconciliation against the selected interpreter. If that interpreter
lacks the pins, the difference is read as drift and pip runs with
`--break-system-packages`. Side effects on an environment the component never touched.

**Required behavior.** Gate on the component and on the interpreter it actually
changed.

**Acceptance.** New test: `rccl-repair` and `freetoken` are excluded; a package
arm that does install into the managed env still reconciles.

### R42 — P2 — `git checkout feature/rocm` failure is ignored

**Verified.** installer.rs:4958 `let _ = execute_native_command(&checkout_cmd, ...)`.
The clone helper (4940) receives no branch argument.

**Mechanism.** On an existing `main` checkout, the update succeeds, the checkout
fails (local changes), the error is discarded, and pip builds **main** — without the
HIP code. The install then "succeeds" as the wrong thing.

**Required behavior.** Clone the configured branch explicitly, update that same
branch on reuse, and **stop before pip** if git cannot select the branch.

**Acceptance.** Checkout failure propagates and aborts the component install with an
actionable message. New test asserts the error path is not swallowed.

### R43 — P2 — Fish mirror directory creation errors are ignored

**Verified.** installer.rs:885 `if fs::create_dir_all(&fish_dir).is_ok() {`, and the
regenerate path at 942 does the same.

**Mechanism.** A failed `create_dir_all` silently skips the mirror, leaving a stale
fish env — the divergence the block exists to prevent (its own comment at 898–900
says "never swallow it silently").

**Required behavior.** Surface the failure, consistent with the write-failure
handling beside it.

**Acceptance.** New test (or reasoned code path) shows the error propagates.

### R44 — P3 — Fish mirror rewritten every refresh; `Unchanged` misreported

**Verified.** The fish generator interpolates a per-second timestamp; comparison is
`!=` (896–897); and if only the fish file changed the function still returns
`Unchanged` (905–908).

**Required behavior.** Compare settings ignoring the timestamp; return `Updated`
when **either** file changed.

**Acceptance.** Use the R07 helper from `env_setup.rs`. New test: unchanged
settings ⇒ no write, `Unchanged`; fish-only change ⇒ `Updated`.

### R45 — P3 — Live test compares the fish mask by substring

**Verified.** installer.rs:8619
`assert!(fish.contains(&format!("set -gx ROCR_VISIBLE_DEVICES {expected}")))`.
With `expected = "0"`, a stale `set -gx ROCR_VISIBLE_DEVICES 0,1` still matches.

**Required behavior.** Compare the fish mask line exactly.

**Acceptance.** Assert over `fish.lines()` for an exact trimmed match.

### R46 — P2 — `env!("CARGO_MANIFEST_DIR")` patch path breaks release bundles

**Verified.** installer.rs:6104 resolves the vendored patch from
`CARGO_MANIFEST_DIR`, baked at compile time. The release workflow copies only
`bin/rusty-stack`, so the baked path does not exist on a user's machine and the
`MLSTACK_MIGRAPHX_CORE_FIX=1` build fails at patch application. (`cargo install`
keeps the source tree, so only bundles are affected.)

**Required behavior.** The installed binary must obtain the patch without depending
on a build-machine checkout. Either embed the patch in the binary
(`include_str!`) and materialize it to a temp file, or ship it in the bundle.
**Embedding is preferred** — it is the smallest change that cannot desync.

**Acceptance.** Patch bytes are compiled in; the build writes them to a temp path
before `git apply`. No reference to `CARGO_MANIFEST_DIR` remains on this path.
New test asserts the embedded patch is non-empty and looks like a diff.

### R47 — P3 — FastVideo/ComfyUI bridge uses the wrong interpreter

**Verified.** installer.rs:2937 `resolve_python_bin()` prefers the process
environment; the FastVideo arm persists its install interpreter.

**Mechanism.** When the two differ and only the persisted interpreter has the node
pack, the import fails, `let Some(node_src) = ... else { return }` exits silently,
and ComfyUI never gets the link.

**Required behavior.** Pass the FastVideo install interpreter into the bridge and use
the same rule when ComfyUI runs first or is reinstalled.

**Acceptance.** The bridge no longer silently gives up when the persisted
interpreter has the pack. New test covers the split-interpreter case.

### R48 — P3 — `chmod +x` on the `ft` launcher is not checked

**Verified.** installer.rs:5021 `let _ = execute_native_command(&chmod_cmd, ...)`,
while the write failure above it is a hard error. The subsequent smoke test runs the
**venv python**, not the launcher, so it can pass with a non-executable `ft`.

**Required behavior.** Propagate the permission error, as the vLLM launcher writer does.

**Acceptance.** Failure to make the launcher executable fails the install.

### R49 — P3 — Force reinstall continues after a failed purge

**Verified.** installer.rs:4876–4886 removes `venv_dir` and `clone_dir` with
`let _ = execute_native_command(...)`.

**Mechanism.** If the venv removal fails but `venv_python` still exists, step 1
(4891) skips venv creation and reuses the stale environment — after the clone may
already have been deleted. Force mode then reports a clean reinstall that is not one.

**Required behavior.** Propagate removal errors other than "not found".

**Acceptance.** New test/reasoned path: a purge failure aborts force mode.

### R50 — P3 — HIP mask defaults in the merge path

Mirror R09's rule in the merge defaults at installer.rs:827–863 (the `defaults`
array sets `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` to
`discrete_indices`). Keep consistent with whatever R09 decides; coordinate and cite
the interface in your report.

### R51 — FreeToken registry location (consumes R24)

Wire whatever helper WP4 reports so `freetoken` records
`~/.mlstack/venvs/freetoken` while shared packages keep `install_target_location()`.

---

# Work Package 8 — scripts and docs

Agent scope: **`scripts/probe_migraphx_compile_hang.py`**,
**`docs/extensions/freetoken_guide.md`**,
**`docs/superpowers/plans/2026-08-09-migraphx-compile-hang-fix.md`**,
**`docs/superpowers/plans/2026-09-01-igpu-proof-device-mask.md`**,
**`rusty-stack/patches/amdmigraphx-5106-find_concat_transpose.patch` only.**

### R52 — P2 — Probe runs every lever in-process; a hang kills everything

**Verified.** `probe_migraphx_compile_hang.py:343–357` calls
`run_lever(...)` in the current process. Python signal handlers cannot reliably
interrupt a native calculation stuck inside MIGraphX.

**Mechanism.** The documented L1 compile hang means no TIMEOUT verdict is recorded
and every later lever never runs. The documented L2 native assertion terminates the
whole probe. An outer `timeout 900` preserves nothing either.

**Required behavior.** Each lever (including L8 pre-optimization) runs in a child
process; the parent enforces the timeout, records timeout/crash status, and
continues. Timings from successful children are preserved.

**Acceptance.** Parent/child split with per-lever isolation; a deliberate hang
records TIMEOUT and later levers still run.

### R53 — P2 — Probe feed tensors are built as float32 regardless of declared type

**Verified.** probe ~270: dtype fallback builds float32 for
`tensor(float16)`, `tensor(double)`, `tensor(bool)`. ORT validates input types, so
those models fail before exercising the path under test.

**Required behavior.** Explicit type→NumPy mapping. `tensor(float)` stays float32.
Report unsupported input types **separately** from compile failures.

**Acceptance.** Mapped feeds match declarations; unsupported types are labelled as
such, not as compile failures.

### R54 — P3 — `--model` runs report unchanged models as shape experiments

**Verified.** probe:341 + 349–353: with `--model`, L1/L6/L7 all load the same model
with the same provider options and input dimensions. L6 does not fix the batch
dimension; L7 does not reduce batch/seq.

**Required behavior.** Either build real variants/feeds for L6/L7 or report them as
unsupported for supplied models. Synthetic variants keep working.

**Acceptance.** `--model` runs no longer label identical work as distinct experiments.

### R55 — P3 — Probe uses shared temp filenames

**Verified.** probe ~317 builds model files at fixed paths; two concurrent
invocations with different dimensions can overwrite each other's model between
write and load, corrupting measurements.

**Required behavior.** One `TemporaryDirectory` per invocation, retained until all
levers finish.

**Acceptance.** Concurrent runs with different dimensions cannot collide.

### R56 — P1 — Vendored patch may not apply to `rocm-7.2.3`

**Verified partially.** The patch declares
`index f31bce1d3b3..5b5d00a0188 100644` and a hunk at `@@ -896,39 +895,40 @@`
with an **empty** context line after `int64_t n_dim = s.lens().size();` (patch line
45) and specific blank-line expectations around `find_permutation` /
`op.axis = tune_axis(...)` / `std::vector<instruction_ref> inputs;`. Whether it
applies is a property of the upstream file, not of this repo — so **verify
mechanically, do not assume**.

**Required behavior.** Confirm applicability against the real
`rocm-7.2.3` source and regenerate if stale.

**Acceptance (mandatory, must paste output).** Obtain
`src/simplify_reshapes.cpp` at tag `rocm-7.2.3` (the probe build path already clones
AMDMIGraphX) and run:

```
git apply --check rusty-stack/patches/amdmigraphx-5106-find_concat_transpose.patch
```

Exit status 0 required. If it fails, regenerate the hunk against that tag and
re-run until it passes. If the clone is unavailable offline, say so explicitly and
leave the patch untouched with a `# shh:` note plus a report — do **not** hand-edit
line numbers blind.

> Note: `build_fixed_core_commands` guards application with
> `grep -q 'get_permutation'` first, so a failed apply only surfaces as a worse
> failure later. Fixing applicability is what makes that guard meaningful.

### R57 — P3 — `freetoken_guide.md` understates tensor-parallel support

**Verified.** `docs/extensions/freetoken_guide.md:80–81` says pynccl is not wired to
RCCL and serving is single-GPU, while `docs/rolling-changelog.md` documents working
HIP pynccl collectives and TP>1 launcher support.

**Required behavior.** Describe the actual support; keep the **separate** TP=1
restriction that applies to GGUF expert banks.

**Acceptance.** Doc matches the changelog and the launcher's TP>1 handling.

### R58 — P3 — Plan docs: ordinal masks are not topology-safe; stale UUIDs hide survivors

Two findings against `2026-09-01-igpu-proof-device-mask.md` (lines 72–76 and 83–86):

- Persisting an ordinal mask as "topology-safe" is wrong: an iGPU inserted before
  the dGPU re-points ordinal 0 at the iGPU until the next refresh.
- A stale full-UUID mask does not select the iGPU, but ROCr stops at the
  unresolvable token, so **all** survivors are hidden. The runbook must require a
  mask refresh after device removal and test both UUID orders.

**Required behavior.** Correct the runbook text. (Implementation guarantees live in
WP3's R10/R12/R15; here fix the documented promise.)

**Acceptance.** Text no longer promises topology-safety for ordinals or survivor
visibility for stale UUIDs; refresh-after-removal is required.

### R59 — P3 — Plan doc: Squeeze `axes` passed as an attribute under opset 13

`2026-08-09-migraphx-compile-hang-fix.md:232` declares opset 13 and passes `axes`
as an attribute; opset 13 requires it as an optional second **input**, so the model
fails validation before testing compilation.

**Required behavior.** Add an int64 axes initializer and pass `["g", "AXES"]`, as
the probe already does.

**Acceptance.** Snippet is valid opset-13 ONNX.

---

# Rejected / not-actionable

Each of these was checked and the stated mechanism does not hold, or the item is
already correct. Recording them so they are not re-raised.

| Ref | Claim | Why rejected |
|---|---|---|
| kilo SUGGESTION `llama_cpp.rs:374` | "Symlink creation skipped silently on Windows" | The `##[cfg(unix)]` block is intentional: Windows never runs this installer path, and `expose_on_path` already reports every created path. No defect. |
| kilo SUGGESTION `gpu.rs:989` | "Strict failure for GPUs without UUID/ordinal may break older hardware" | Not a defect — it is the documented, deliberate design (`runtime_device_mask` doc, gpu.rs:961–966): a compacted-ordinal fallback is the iGPU-unsafe token space. Failing closed is correct. R14 only improves the *message*. |
| CodeRabbit `proc_util.rs:59` (duplicate framing) | "Move process-group configuration before spawn" | Accepted — merged into **R02**. Not double-counted. |
| CodeRabbit `proc_util.rs:63-64` / `95-95` | Drain pipes / keep collection in deadline | Accepted — merged into **R01** and **R03**. |
| CodeRabbit `env_setup.rs:604` vs codex `installer.rs:6127` | MIGraphX overlay missing on env refresh | Same defect from two files; merged into **R40**. |
| CodeRabbit `env_setup.rs:1011` "also applies to 1031" | Fish overlay ordering | Merged into **R05**. |
| CodeRabbit `env_setup.rs:619` "also applies to 765" | HIP ordinal re-filter; fish mirror too | Merged into **R09** (both sites named). |

---

# Findings outside the review (discovered during verification)

Recorded for a decision; **not** in scope for this remediation unless the owner says
so. Do not fix silently.

### O1 — the RCCL overlay is never EMITTED on the merge path (FIXED — see below)

**Correction to an earlier draft of this section.** The original claim was that
`sanitize_mlstack_env` *destroys* the RCCL block. That is **false**, and it was
published in a PR comment before being tested. A test against a realistic block
shows the sanitize pass is a byte-for-byte no-op on it: every line survives
(`librccl.so.1.0`, `MLSTACK_RCCL_OVERLAY_LIB=`, `NCCL_P2P_DISABLE`,
`RCCL_P2P_DISABLE`, and the guarded indented `PYTHONPATH` prepend). The reason is
that the block's exports are not in `installer.rs`'s normalize list, its indented
`PYTHONPATH` line fails the unindented `starts_with("export PYTHONPATH=")` match,
and comments/guards fall through to `lines.push(line)`.

**The real defect is the missing *emit*, not a *strip*.** The two write paths
disagree:

- the **fish mirror is regenerated** on every refresh, so fish always picks up an
  overlay installed since the last write;
- the **bash body is only merged**, and nothing on that path ever *emits* the block.

So an overlay installed *after* `~/.mlstack_env` already exists reaches fish and
never reaches bash. Multi-GPU collectives then silently use the stock `librccl`
on bash — the overlay the project's own notes call necessary — while fish works.
That is the bash/fish divergence the mirror block exists to kill, in the opposite
direction, and it is the same shape as R40.

**Fixed** by `merge_managed_rccl_overlay` + `reassert_managed_env_overlays` in
`installer.rs`, applied after the sanitize pass. Note that stale blocks are left in
place rather than spliced out: every emitted block is gated by `if [ -r … ]`, so an
orphan is inert, and removing it would rewrite line positions the caller owns.

### O2 — the lib test suite was ~50% flaky (FIXED)

Measured on `a6d79aa`: **3 of 6** consecutive full runs failed, on a *different*
test each time (`benchmarks::resolve_benchmark_python`,
`freetoken::test_launcher_quotes_the_entry_point`,
`env_setup::test_create_env_file_creates_file_and_fish`,
`benchmark_common::test_bench_log_lines_have_timestamps`,
`fastvideo::test_verification_snippet_*`). Pre-existing — it reproduces identically
on the parent commit.

Cause: ~94 `set_var` call sites against only ~37 `lock_env()` acquisitions, so
env-mutating tests race each other under the default multi-threaded runner. A green
run proved nothing; the earlier "three consecutive green runs" was luck.

Fixed for now by `rusty-stack/.cargo/config.toml` setting `RUST_TEST_THREADS=1`
(6/6 green after). The durable fix is per-test locking at those ~90 sites, then
delete that file.

---

# Definition of done

1. `cd rusty-stack && cargo test --lib --no-fail-fast` → **0 failed** (from 1).
   Paste the summary line.
2. `cd rusty-stack && cargo build --release` → clean for touched files.
3. Every accepted finding above either implemented with its stated acceptance test,
   or explicitly reported as blocked with the reason.
4. No test weakened or deleted to achieve green.
5. `git diff` contains no changes outside the listed package scopes.
