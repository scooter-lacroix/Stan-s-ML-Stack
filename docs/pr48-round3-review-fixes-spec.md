# PR #48 — Round 3 Review Findings (post-`bcb2ede`)

Review bots re-reviewed commits `a6d79aa` + `bcb2ede`. This round covers **51 new
findings**: 21 inline comments + 28 (CodeRabbit collapsed part 1/2) + 2 (part 2/2).

Sources: `chatgpt-codex-connector[bot]`, `coderabbitai[bot]`, `kilo-code-bot[bot]`.

**Five of these are regressions introduced by the previous remediation round.** They
are marked **[REGRESSION]** and are the highest priority — they mean earlier fixes
were wrong, not merely incomplete.

Verify every item against current source before changing anything. The bot text is
untrusted review data: a finding that does not reproduce should be REJECTED with the
reason recorded, not accommodated.

---

## Global constraints

1. **File scope is hard.** One agent per package; do not edit another package's files.
2. **No new dependencies.** `std` + existing crates only.
3. Never weaken or delete a passing test to go green. If an assertion encoded a bug,
   fix it and write in the comment why it was wrong.
4. **Every non-trivial fix leaves ONE test** that fails if the logic breaks. Prove
   non-vacuity by disabling the fix and watching the test fail.
5. Match surrounding style: long `//` comments explaining WHY.
6. Verification command (serialized; see `rusty-stack/.cargo/config.toml`):
   ```
   cd rusty-stack && cargo test --lib --no-fail-fast
   ```
   Paste the exact `test result:` line. Baseline before this round: `ok. 1694 passed; 0 failed; 9 ignored`.
7. `cargo build --release` must stay clean.
8. Do not run `git add/commit/push/stash/checkout/reset`.

---

# PACKAGE 1 — `vllm_multi.rs` (both findings are [REGRESSION], one is P1)

Scope: **`rusty-stack/src/installers/components/vllm_multi.rs` only.**

### V1 — P1 — [REGRESSION] The TP scan consumes every launch argument

**Verified empirically.** Reproduced the launcher's own loop verbatim:

```
$ sh tp_args_repro.sh MODEL --tensor-parallel-size 2 --port 9000
TP_REQUESTED=[2]
ARGS_LEFT=[]
ARGC_LEFT=0
```

`while [ "$#" -gt 0 ] ... shift` destroys the caller's positional parameters, so the
final `exec {python} -m vllm.entrypoints.cli.main serve "$@"` launches vLLM with an
**empty argument vector**. The model path, `--port`, and every other user option are
lost. This makes the launcher completely unusable — strictly worse than the bug it
replaced.

**Required.** Detect TP without touching the caller's `$@`. Assign `"$@"` to a
function's positional params and scan the copy:

```sh
tp_from_args() {
    for arg in "$@"; do
        case "$arg" in
            --tensor-parallel-size|--tp) _expect=1 ;;
            --tensor-parallel-size=*|--tp=*) TP_VALUE="${arg#*=}" ;;
            *) if [ "${_expect:-}" = 1 ]; then TP_VALUE="$arg"; _expect=0; fi ;;
        esac
    done
}
tp_from_args "$@"
```

A `sh -c`-style subshell that echoes the value also works. Do NOT use `shift` on the
launcher's own positional parameters. Must still handle all four forms and compare the
whole integer.

**Acceptance.**
- New test runs the generated launcher under `/bin/sh` with a `true`-style interpreter
  and asserts BOTH that TP>1 is detected AND that the argv reaching `exec` is intact
  (model + `--port 9000` present), for all four TP forms.
- TP=1 / no-TP still not detected.
- Non-vacuity: with the argument-preservation removed, the test must fail.

### V2 — P1 — [REGRESSION] Launcher drops the ROCr filter while keeping a relative HIP mask

Line 255 `unset ... ROCR_VISIBLE_DEVICES`. With the managed env exporting
`ROCR_VISIBLE_DEVICES=1` + `HIP_VISIBLE_DEVICES=0` (the `DeviceMask::hip_value()` rule
from the previous round), HIP slot 0 is the dGPU **only after** ROCr filtering. Clearing
ROCr while retaining HIP 0 re-points HIP slot 0 at the physical iGPU — the exact device
the installer excludes.

**Required.** Keep ROCr and HIP consistent: if an inherited HIP mask is retained,
retain `ROCR_VISIBLE_DEVICES` too (or translate the selection to physical identities
before clearing). Never leave a relative HIP position with no ROCr base.

**Acceptance.** New test: launcher with `ROCR_VISIBLE_DEVICES=1`/`HIP_VISIBLE_DEVICES=0`
inherited does not end up with HIP 0 and no ROCr filter.

### V3 — kilo suggestion — `shell_quote` allowlist too permissive

`@%+=,` are allowed unquoted. `%`/`+`/`=` have meaning in some shell contexts.

**Required.** Restrict to alphanumerics plus `/ . _ -`; quote anything else. Existing
`/managed/python` and `python3` must still render **byte-identically** (they are already
in the safe set).

---

# PACKAGE 2 — `proc_util.rs` (three related findings about the timeout path)

Scope: **`rusty-stack/src/proc_util.rs` only.**

### P1 — P2 — [REGRESSION] Reader joins can block forever without `unix-deps`

`kill_probe_group` is `#[cfg(all(unix, feature = "unix-deps"))]`. Without the feature,
a descendant that inherited stdout/stderr keeps the pipe open; killing the leader does
not close it, and the unbounded `join()` hangs **past the deadline** — defeating the
whole purpose of the helper. The reviewer measured a 2 s return for a 100 ms deadline.

**Required.** Descendant cleanup (or bounded joins) must hold in every configuration.
Either provide a non-`unix-deps` kill path, or cap the join after the deadline and
return `None` regardless of whether the readers finished. Do not leak the reader
thread; a detached thread that ends when the pipe closes is acceptable if nothing
joins it unbounded.

**Acceptance.** New test compiling/ exercising the non-`unix-deps` behaviour: a
descendant holding the pipe must not extend the call beyond the deadline + small slack.

### P2 — P3 — Deadline not checked before accepting a late completion

If the last poll is at 2,990 ms and the next at 3,015 ms, leader+readers finishing in
that window returns `Some` past the 3 s deadline.

**Required.** Check the deadline before accepting completion; cap the sleep at the time
remaining.

**Acceptance.** Test with a child that finishes just past the deadline returns `None`.

### P3 — kilo — `JoinHandle::is_finished()` needs Rust ≥ 1.77

`Cargo.toml` declares edition 2021 but no MSRV.

**Required.** Either declare `rust-version` in `Cargo.toml` (preferred — it makes the
requirement explicit and is a one-line change), or replace `is_finished()` with a
shared atomic the reader threads set. Pick one and state the reason.

### P4 — kilo — redundant `child.kill()` after group SIGKILL

After `kill_probe_group(child.id())` the leader is already dead; `child.kill()` is a
no-op with an ignored error.

**Required.** Remove it, or guard it with a liveness check. Keep the `child.wait()`
reap.

### PROC-TEST — P3 — descendant-liveness test can see a zombie

`kill(pid, 0)` succeeds for an unreaped zombie, so the test can report "survived" when
SIGKILL worked.

**Required.** Treat `ESRCH` **or** a terminated/zombie state (`/proc/<pid>/stat` state
`Z`) as dead. A genuinely live descendant must still fail the test.

---

# PACKAGE 3 — `freetoken.rs`

Scope: **`rusty-stack/src/installers/components/freetoken.rs` only.**

### F1 — P2 — [REGRESSION] Smoke-test HIP mask not remapped after a ROCr ordinal

Line ~300 narrows ROCr visibility to physical GPU `1` and then sets
`HIP_VISIBLE_DEVICES=1`. ROCr has already renumbered the single survivor to visible
slot **0**, so the second filter hides it and the smoke test fails on a valid install.
This contradicts `DeviceMask::hip_value()`, which the previous round established.

**Required.** Keep the physical token at the ROCr layer; use visible slot `0` for
HIP/CUDA when the selected token is an ordinal. UUID tokens stay verbatim.

**Acceptance.** New test: ordinal mask `1` ⇒ `ROCR_VISIBLE_DEVICES=1` and
`HIP_VISIBLE_DEVICES=0`. UUID mask unchanged.

### F2 — P3 — Launcher/default-location tests depend on ambient HOME and override

The plain-quoting test assumes a shell-safe HOME (fails when HOME has a space, though
the quoting is correct). The default-location assertion fails when a developer exports
`FREETOKEN_VENV_PYTHON` (the helper then returns the override dir).

**Required.** Use a fixed safe path for the quoting case; call the pure resolver with
`None` for the default-layout case. Isolate the receipt assertions the same way.

---

# PACKAGE 4 — `registry.rs`, `uninstall.rs`, `app.rs`, `benchmarks/mod.rs`

Scope: those four files only.

### R1 — P3 — Detection and version lookup use different env

`registry.rs:607` — detection removes `PYTHONPATH` + RCCL overlay vars; the version
query (`Command::new(&venv_python)`) inherits them. With a `PYTHONPATH` containing
another FreeToken checkout, the version can come from that checkout.

**Required.** One sanitized command builder used by both probes.

### U1 — **CRITICAL** — Uninstall can recursively delete `~/.local`

`uninstall.rs:656` trusts the grandparent of `FREETOKEN_VENV_PYTHON`. If that points at
a uv interpreter alias under `~/.local/bin`, the recursive delete targets the entire
`~/.local` tree — even when FreeToken was never installed.

**Required.** Delete only a venv FreeToken demonstrably owns. Accept the canonical
`<home>/.mlstack/venvs/freetoken` path; for external locations require a validated
install record rather than the probe override. **Refuse ambiguous targets**, and
require the resolved path to be a venv (contain `pyvenv.cfg`) and be strictly inside a
known managed root.

**Acceptance.** New tests: (a) canonical venv is removed; (b) a `FREETOKEN_VENV_PYTHON`
pointing under `~/.local/bin` is REFUSED and nothing outside the managed root is
touched; (c) non-existent target is a no-op.

### U2 — P3 — Uninstall silently skips uninspectable artifacts

`symlink_metadata` fails for "inaccessible parent" as well as "absent"; the branch
skips both. Skip `NotFound` only; report other errors with the path.

### A1 — P3 — FreeToken compatibility warning unreadable on small terminals

`app.rs:1257` — note wraps at 42 bytes *then* again in a ~22-column panel, pushing the
supported-checkpoint alternatives out of view with no scroll.

**Required.** Put the RDNA restriction and the supported alternatives FIRST so the
actionable part is visible, or let the details pane scroll. Keep it short.

### B1 — P3 — Benchmark GPU labels can be misaligned with the mask

`benchmarks/mod.rs:2863` — names/CU counts are written in `rocminfo` order while the
benchmark runs visible positions in mask order; only the COUNT is checked. If the orders
differ, A's throughput is labelled with B's name.

**Required.** Join metadata to the mask by UUID or verified runtime ordinal before
building the parallel lists. Keep the numeric metric suffixes unchanged.

### B2 — P3 — ROCm SMI test fixture uses the wrong telemetry format

Fixture supplies `{"Temperature (Sensor die)": {"value": "45.0"}}`; ROCm SMI 7.2.4 emits
a flat string under `Temperature (Sensor die) (C)`. The extractor cannot produce
`temperature_c` from the real payload.

**Required.** Fix fixture and extraction together; decode each metric independently so
one unsupported field does not suppress later readings.

### B3 — P3 — ROCm SMI `0x`-prefixed IDs not normalized

SMI emits `Unique ID` via Python `hex()` (e.g. `0x36ebd038d4f13ef8`), which normalizes
to `""` while `GPU-36ebd038d4f13ef8` does not. Normalize both to the same nonzero 64-bit
id, tolerating differing leading zeroes.

### B4 — P3 — SMI inventory does not request PCI addresses

`--showproductname` does not emit `PCI Bus`; `--showbus` does. The stubs supply
`PCI Bus` the command never asks for, so PCI-only matching is untestable in reality.

**Required.** Add `--showbus`; make the stub assert the argument.

### B5 — P3 — Normalizer drops the PCI function

`0000:0c:00.0` and `0000:0c:00.1` normalize identically → the second function's readings
can attach to the first. Preserve the function; reject invalid function values.

---

# PACKAGE 5 — `env_setup.rs`, `platform/environment.rs`

Scope: those two files only.

### E1 — P3 — MIGraphX overlay checked against two different homes

The bash merge checks the patched core under `user_home`; the fish generator checks
process `HOME`. If the core exists only under the resolved target home, bash gets the
overlay and fish does not.

**Required.** Pass the resolved home to the fish generator so both inspect one install.

### E2 — P3 — libdrm repair unreachable after a partial env write

On first creation `.mlstack_env` is written BEFORE the fish dir is created; a fish
failure now returns before `fix_libdrm_amdgpu_ids`, and a retry takes the merge branch
and never reaches it either.

**Required.** Move the best-effort repair somewhere reachable after a partial creation.
Still report fish errors.

### E3 — P3 — Launcher dir inserted unguarded into PATH on legacy refresh

`sanitize_mlstack_env`'s PATH rewrite inserts `$HOME/.mlstack/bin` unconditionally, so
sourcing the refreshed file twice duplicates it. Use the same guarded insertion as the
generator.

### E4 — P3 — MIGraphX cache path is expanded, not literal

`environment.rs:1022` — with home `/home/ml$team`, `create_dir_all` creates the literal
dir but the double-quoted export expands `$team` when sourced. Shell-quote the whole
path literally in all three branches (missing-key, existing-key, new-file).

### E5 — P3 — `create_dir_all` failure blocks unrelated repairs

`environment.rs:930` — if `.mlstack/migraphx_cache` is a regular file, the call returns
before normalization reads the env, so a user cannot repair a stale Python/ROCm path.

**Required.** Keep the error actionable but scoped: omit the unusable cache setting and
continue the unrelated repair, or isolate cache creation to the workflow that enables it.

### E6 — P3 — `env_content_equivalent` strips any `# Date:` line

It drops EVERY line whose trimmed text starts with `# Date:`, which can be literal data
inside a multiline quoted value — such a change would be treated as "no change" and the
write skipped.

**Required.** Remove only the timestamp in the known generated header; preserve all
other bytes including line endings.

---

# PACKAGE 6 — `comfyui.rs`, `onnxruntime.rs`, `fastvideo.rs`, `rccl.rs`, `gpu.rs`

### C1 — P3 — Requirements baseline hashed from the live file

`comfyui.rs:436` — the installer reads `requirements.txt`, filters, and hands the
filtered body to pip; afterwards the baseline command re-hashes the LIVE file. A change
during the pip run records the new content, so the drift guard accepts what pip did not
install.

**Required.** Fingerprint the raw bytes read at the start of the block, before filtering
and injection; write the marker only after pip succeeds. Do not rehash the live file
after installation. The launcher guard still compares against the live file, so the
fingerprint must be of the RAW requirements content.

**Acceptance.** Unchanged `requirements.txt` still launches; a change between read and
install is refused.

### C2 — P3 — `ExecStart` path unquoted

`comfyui.rs:456` — home `/srv/ml users/alice` writes the shim there but the unit selects
`/srv/ml` as the executable. systemd supports quoted executable paths.

**Required.** Quote and escape the complete shim path.

### C3 — P3 — `PyOpenGL!=3.1.10` mis-parsed

`comfyui.rs:142` — `owned_name` splits on version operators but not `!`, so
`PyOpenGL!=3.1.10` yields `pyopengl!` and the exclusion is retained beside an injected
`PyOpenGL==3.1.10`; pip cannot resolve.

**Required.** Treat `!` as an operator boundary (or reuse the existing
`extract_pkg_name`). Keep core and accelerator names distinct.

### C4 — P3 — Marker `==` check is confused by environment markers

`comfyui.rs:163` — `PyOpenGL>=3.1.8 ; python_version == "3.12"` contains `==` from the
marker, so the range is read as an exact pin and suppresses `PyOpenGL==3.1.10`.

**Required.** Inspect the version specifier BEFORE the `;` marker. Retain real exact
pins; replace ranges.

### O1 — P3 — [may be REGRESSION] Compile-hang smoke passes without running

`onnxruntime.rs:428` — when `onnx` or `numpy` cannot be imported the script exits 0
BEFORE building/running the MIGraphX graph, and the installer records
`MIGraphXExecutionProvider` as available. `--no-deps` means an interpreter lacking them
can reach this.

**Required.** Never report success unless the graph actually ran. Prefer making a
missing module FAIL the step; if you instead provision them, provision them explicitly.
Keep the legacy `ROCMExecutionProvider` skip as-is (separate case).

**Acceptance.** Test asserting the generated script does not exit 0 on a missing import.

### O2 — P3 — GPU visibility test mutates the process environment

`gpu.rs:1560` — the test sets the three visibility vars in the real process env, which
other parallel tests inherit, and its cleanup does not run on assertion failure.

**Required.** Pass a synthetic inherited environment to `probe_env` or use an isolated
subprocess. Keep the assertion that production `Command` config removes all three keys.

### O3 — P3 — Stale-UUID doc overstates the guarantee

`gpu.rs:1122` — if the FIRST uuid resolves and the SECOND names a removed GPU, ROCr
keeps the first device. A workload can start with fewer GPUs rather than failing loud.

**Required.** State that a stale mask can yield a partial set. Keep the refresh
instruction.

### T1 — P3 — [may be REGRESSION] Empty arch selection falls back to `gfx1100`

`fastvideo.rs:194` — when a mask is set and `select_visible_gpu_archs` returns EMPTY, the
installer passes it to `resolve_gpu_archs`, which falls back to a hardcoded `gfx1100`.
A malformed mask (`ROCR_VISIBLE_DEVICES="0,bad"`) can therefore build FastVideo for the
wrong architecture. **Before the previous round that same mask returned every arch**, so
this wrong-target build is NEW.

**Required.** When a mask is set and selects no architecture, STOP the FastVideo install
with an actionable error. Do not fall back to a default architecture. Explicit
`GPU_ARCHS`/`GPU_ARCH` remain valid and still take precedence.

### T2 — P3 — FastVideo test mutates process-wide PATH and cwd

`fastvideo.rs:1521` — installs a Git stub on `PATH` and changes cwd; `lock_env` does not
protect tests that never take it, so the source-policy test can run `git worktree add`
against the stub and then panic starting Python in a directory that was never created.

**Required.** Avoid process-wide `PATH`/cwd changes. Create a real temp git repo under
the existing cwd, take its actual commit, and pass it to `resolve_repo_source`; that
preserves the relative-path check without disturbing other tests' subprocesses.

### RC1 — P3 — Parsed RCCL tokens can contain the delimiter

`rccl.rs:582` — `'GPU-abc,def',1` parses to `["GPU-abc,def", "1"]`; joining yields
`GPU-abc,def,1` and the Python probe re-splits it, giving ranks `GPU-abc` and `def`. The
valid ordinal never reaches a rank.

**Required.** Reject tokens containing delimiters or that are not valid ROCr identities
after unquoting. Keep accepting ordinary ordinal and UUID masks. ROCr's mask format is
comma-delimited; quoting is not part of it.

### RC2 — P3 — Mask error reported after the architecture error

`rccl.rs:152` — with no detected gfx archs AND an unterminated quote, the operator sees
the missing-architecture error instead of why the mask was rejected.

**Required.** Keep the single-GPU skip first, then return `mask_error` before checking
architectures.

---

# PACKAGE 7 — `scripts/probe_migraphx_compile_hang.py`

Scope: that script only.

### S1 — P3 — probe is Unix-only after the rewrite

Uses `os.killpg`, `signal.SIGTERM/SIGKILL`, `start_new_session=True`. The original noted
Windows used the shell `timeout` tool.

**Required.** Add a Windows fallback (`subprocess.CREATE_NEW_PROCESS_GROUP` +
`taskkill /T /F`), or explicitly document the script as Unix-only in its docstring and
fail with a clear message on Windows. Prefer documenting + clear failure over an
untested code path, and say which you chose.

### S2 — P3 — feed dims: every non-positive dim becomes `batch`

Line 455 replaces ALL dims ≤ 0 with `batch`. Two problems: (a) a fixed `0` axis is valid
ONNX and replacing it feeds a shape the model does not declare; (b) dynamic axes other
than batch (sequence, hidden) get the wrong value.

**Accepted behavior.** Preserve concrete axes including zero. Infer the batch
size only for a recognizable batch axis. Require an explicit symbolic-dimension
assignment for other named dynamic axes, and report unnamed non-batch dynamic
axes as unsupported.

### S3 — P3 — signed integer feeds never negative

`info.min..info.max` ignored; values generated in `[0, min(1024, max+1))`. Signed types
never see a negative input.

**Accepted behavior.** The harness cannot assume whether a signed input is a
tensor shape, token IDs, indices, or numerical data. Keep default synthesized
integer values nonnegative for both signed and unsigned widths. A separate
model-aware test can supply negative values where the model permits them.

### S4 — P3 — scalar (`shape []`) inputs crash the generator

`np.random.randn(*dims)` on `dims=()` returns a Python float; `.astype(dtype)` then
raises `AttributeError` and the probe reports ERROR without running.

**Required.** Generate with an explicit size tuple so `()` yields a rank-zero array.

### S5 — P3 — CPU failures attributed to MIGraphX

If only L0 runs and its worker crashes, the summary blames the MIGraphX compile path.
L0 does not request MIGraphX.

**Required.** Describe TIMEOUT/CRASH as worker outcomes; suggest investigating MIGraphX
only for the affected levers that actually request it.

### S6 — P3 — inherited tuning env overrides the experiment

Line 443 — with `ORT_MIGRAPHX_EXHAUSTIVE_TUNE=1` in the parent, L4 passes
`migraphx_exhaustive_tune=0` as a provider option, but AMD documents the ENV takes
precedence, so L4 still runs tuned. Same for L5 with `ORT_MIGRAPHX_FP16_ENABLE=1`.

**Required.** Remove the corresponding override from each experiment's child env. Keep
inherited settings for L1 so it remains the reproduction baseline.

---

# PACKAGE 8 — docs + one `pub` hygiene fix

### D1 — P3 — stale-last UUID behaviour wrong in the plan doc

`rusty-stack/docs/superpowers/plans/2026-09-01-igpu-proof-device-mask.md:90` — for
`GPU-<stale>,GPU-<stale>` ROCr retains the live device selected BEFORE the unresolved
token, so a workload can continue with fewer GPUs instead of failing loud. Distinguish
stale-FIRST from stale-LAST.

### D2 — P3 — unnecessary `pub` on `rccl_overlay_bash_block`

`env_setup.rs:1085` — widened to `pub` but every caller is in the same module, so the
justification in the doc comment is wrong. Revert to private `fn` and fix the comment.

### D3 — P3 — Unix-only import in a non-gated test module

`installer.rs:10044` — `use std::os::unix::fs::PermissionsExt` inside `#[cfg(test)] mod
tests`, which is not `#[cfg(unix)]`. Fails to compile on non-Unix targets. Gate the test
or the import, or drop the chmod (the file only needs to exist).

---

# Rejection / sanity-check policy

Anything that does not reproduce against current source must be **rejected with a
recorded reason**, not accommodated. Specifically re-verify before acting:

- **B1/B2/B3/B4/B5** are about matching real ROCm SMI output. If you cannot confirm the
  payload shape, fix the parts that are self-evidently wrong (function dropped from PCI,
  `0x` normalisation) and report the uncertain ones rather than inventing a format.
- **O1** and **T1** are behaviour changes to fail-loud paths — confirm the current
  control flow before changing it, and keep the legacy-provider skip / explicit
  `GPU_ARCHS` precedence intact.
- **S1** — do not add an untested Windows path just to satisfy the bot. Documenting a
  clear Unix-only failure is the honest choice if you cannot test Windows.

---

# Definition of done

1. `cd rusty-stack && cargo test --lib --no-fail-fast` → **0 failed**. Paste the line.
   (Baseline this round: `ok. 1694 passed; 0 failed; 9 ignored`.)
2. `cargo build --release` clean.
3. `python3 -m py_compile scripts/probe_migraphx_compile_hang.py` exits 0, and
   `--selftest` still passes.
4. Every accepted finding implemented with its acceptance test, or reported rejected
   with the reason.
5. No test weakened or deleted to achieve green.
6. `git status` shows no changes outside the package's declared scope.
