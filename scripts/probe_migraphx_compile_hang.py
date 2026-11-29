#!/usr/bin/env python3
"""
probe_migraphx_compile_hang.py
==============================

Bisect the MIGraphXExecutionProvider lazy-compile hang
(program::compile -> repeat_while_changes pass loop never converging).

Every configuration runs in its OWN CHILD PROCESS and the parent enforces a
hard timeout, so neither a hang nor a native crash can stall the probe: a
hanging lever is recorded as TIMEOUT, a child that dies without a verdict as
CRASH, and the next lever still runs. In-process enforcement is not enough — a
Python signal handler cannot preempt a native calculation stuck inside MIGraphX
(the documented L1 compile hang), and the documented L2 native assertion
aborted the whole probe, throwing away every result already collected.

Usage
-----
    # Against the REAL model that hangs (recommended):
    timeout 900 python3 scripts/probe_migraphx_compile_hang.py --model model.onnx

    # Sanity-check the harness with a small synthetic model:
    python3 scripts/probe_migraphx_compile_hang.py

    # Tune per-run timeout / skip slow levers:
    python3 scripts/probe_migraphx_compile_hang.py --model model.onnx --timeout 180 --skip L8

    # Guard the harness itself (no GPU, no model; ~2s):
    python3 scripts/probe_migraphx_compile_hang.py --selftest

    # Prove the per-lever isolation holds end to end (L1 records TIMEOUT, L2..L8 run):
    PROBE_HANG_LEVER=L1 python3 scripts/probe_migraphx_compile_hang.py --timeout 5

The script builds ONE InferenceSession per lever and forces the first
sess.run() (the point where MIGraphX EP compiles lazily). Session build time
is reported separately so you can see the 6s-build / hang-on-run split.

Output: a summary table plus a recommended working configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

import numpy as np

REQUIRED_MODULES = ("onnxruntime", "onnx", "numpy")
for _m in REQUIRED_MODULES:
    try:
        __import__(_m)
    except ImportError:
        sys.exit(f"missing module: {_m} (run: python3 -m pip install {_m})")

import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402

# ---------------------------------------------------------------------------
# Per-lever isolation: one CHILD process per lever, deadline owned by the parent
# ---------------------------------------------------------------------------
#
# Why the split exists, concretely:
#   * The documented L1 hang is a native MIGraphX pass loop (program::compile ->
#     repeat_while_changes). A Python signal handler only runs between
#     bytecodes, so an in-process SIGALRM never fires while the interpreter sits
#     inside that call — the old harness could neither record TIMEOUT nor move
#     on, and an outer `timeout 900` preserved nothing because it kills the
#     whole probe.
#   * The documented L2 failure is a native assertion inside MIGraphX, which
#     aborts the interpreter outright and used to discard every result already
#     collected.
# With the split, a lever that hangs is killed (TIMEOUT) or dies (CRASH), and the
# parent starts the next lever regardless. Timings come back from the child,
# because only the child can see the session-build / first-run boundary.
#
# Output protocol: the child streams its progress to stdout, then writes ONE
# self-describing result line as its last output. The parent reads the last such
# line, so a verbose child can never be mistaken for a timeout — and a child that
# writes no line died mid-lever, which is exactly the native-abort case.


@dataclass
class RunResult:
    # PASS | TIMEOUT | CRASH | ERROR | UNSUPPORTED
    status: str
    build_s: float
    run_s: float
    detail: str


RESULT_PREFIX = "PROBE_LEVER_RESULT "


def _kill_group(proc: subprocess.Popen, sig: int) -> None:
    # The child is a session leader, so its pid is also its process group: the
    # signal must reach any helper the EP spawned, not just python.
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _last_line(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else "<no output>"


def _parse_result_line(output: str) -> RunResult | None:
    for line in reversed(output.splitlines()):
        if line.startswith(RESULT_PREFIX):
            payload = json.loads(line[len(RESULT_PREFIX) :])
            return RunResult(payload["status"], payload["build_s"], payload["run_s"], payload["detail"])
    return None


def _spawn_lever_child(lever: Lever, model_path: str, work_dir: str, base_dims: tuple) -> subprocess.Popen:
    """Start the child that owns one lever. Split out so the selftest can drive it."""
    return subprocess.Popen(
        [
            sys.executable,
            os.path.abspath(__file__),
            "--lever-worker",
            lever.id,
            "--model-path",
            model_path,
            "--work-dir",
            work_dir,
            # The child rebuilds the same lever table, so it needs the same base
            # dims the parent used.
            "--batch",
            str(base_dims[0]),
            "--seq",
            str(base_dims[1]),
            "--hidden",
            str(base_dims[2]),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        cwd=work_dir,
        start_new_session=True,
    )


def run_lever_isolated(
    lever: Lever, model_path: str, timeout: float, work_dir: str, base_dims: tuple
) -> RunResult:
    """Run ONE lever in a child process; enforce `timeout` here, in the parent."""
    proc = _spawn_lever_child(lever, model_path, work_dir, base_dims)
    try:
        output, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # SIGTERM lets a healthy child clean up; a wedged native compile ignores
        # it, so escalate to SIGKILL rather than leaving a spinning process.
        _kill_group(proc, signal.SIGTERM)
        try:
            output, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            _kill_group(proc, signal.SIGKILL)
            output, _ = proc.communicate()
        print(output or "", end="", flush=True)
        return RunResult("TIMEOUT", 0.0, 0.0, f"hung > {timeout:.0f}s; killed, continuing with the next lever")

    print(output or "", end="", flush=True)
    result = _parse_result_line(output or "")
    if result is not None:
        return result
    if proc.returncode != 0:
        # No verdict line + non-zero exit = the process died mid-lever: native
        # assertion, segfault, or OOM kill. NOT a failed configuration.
        return RunResult(
            "CRASH",
            0.0,
            0.0,
            f"child died without a verdict (exit {proc.returncode}); last line: {_last_line(output or '')}",
        )
    return RunResult("ERROR", 0.0, 0.0, f"child exited without a verdict; last line: {_last_line(output or '')}")


# ---------------------------------------------------------------------------
# Synthetic model (used only when --model is not given): dynamic-batch graph
# with reshape/gather/slice patterns of the kind that stress MIGraphX's
# reshape-simplification passes. Real-world repro should use --model.
# ---------------------------------------------------------------------------


def build_synthetic_model(batch: int, seq: int, hidden: int, dynamic_batch: bool) -> bytes:
    X = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [None if dynamic_batch else batch, seq, hidden]
    )
    Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None if dynamic_batch else batch, hidden])

    # Cast -> Gather(axis=1, indices=[0]) -> Squeeze -> MatMul(W) -> Add(b) -> Relu
    w = helper.make_tensor("W", TensorProto.FLOAT, [hidden, hidden], np.random.randn(hidden, hidden).astype(np.float32).flatten())
    b = helper.make_tensor("B", TensorProto.FLOAT, [hidden], np.random.randn(hidden).astype(np.float32).flatten())
    idx = helper.make_tensor("IDX", TensorProto.INT64, [1], [0])
    # Opset 13 removed Squeeze's `axes` attribute; it is now an optional
    # second INPUT tensor (emitting `axes=[1]` as an attribute fails ORT
    # model load with INVALID_GRAPH).
    axes = helper.make_tensor("AXES", TensorProto.INT64, [1], [1])

    nodes = [
        helper.make_node("Gather", ["input", "IDX"], ["gathered"], axis=1),
        helper.make_node("Squeeze", ["gathered", "AXES"], ["squeezed"]),
        helper.make_node("MatMul", ["squeezed", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "B"], ["out"]),
        helper.make_node("Relu", ["out"], ["output"]),
    ]
    graph = helper.make_graph(nodes, "synthetic_dynamic", [X], [Y], initializer=[w, b, idx, axes])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    return model.SerializeToString()


# ---------------------------------------------------------------------------
# Lever definitions
# ---------------------------------------------------------------------------


@dataclass
class Lever:
    id: str
    desc: str
    providers: list
    graph_opt: object
    provider_opts: dict
    optimize_first: bool = False
    note: str = ""
    # Input dimensions this lever builds its feed tensors from. L6 (static shape)
    # and L7 (small shape) exist to change the SHAPES the EP compiles, so the
    # shape has to be a property of the lever — when it was a property of the
    # process, every lever fed the same dimensions and `--model` runs reported
    # identical work as distinct shape experiments.
    dims: tuple | None = None


def make_levers(batch: int, seq: int, hidden: int) -> list[Lever]:
    migx = "MIGraphXExecutionProvider"
    cpu = "CPUExecutionProvider"

    levers = [
        Lever(
            id="L0",
            desc="CPU-only (baseline unblock)",
            providers=[cpu],
            graph_opt=ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            provider_opts={},
            note="No MIGraphX compile at all — always works, slowest.",
        ),
        Lever(
            id="L1",
            desc="MIGraphX + ORT_ENABLE_ALL (REPRO)",
            providers=[migx, cpu],
            graph_opt=ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            provider_opts={},
            note="Expected to hang on the dynamic graph — this is the bug.",
        ),
        Lever(
            id="L2",
            desc="MIGraphX + ORT_DISABLE_ALL",
            providers=[migx, cpu],
            graph_opt=ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            provider_opts={},
            note="ORT hands the EP an unoptimized subgraph — different reshape pattern.",
        ),
        Lever(
            id="L3",
            desc="MIGraphX + ORT_ENABLE_BASIC",
            providers=[migx, cpu],
            graph_opt=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            provider_opts={},
        ),
        Lever(
            id="L4",
            desc="MIGraphX + exhaustive_tune=0",
            providers=[migx, cpu],
            graph_opt=ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            provider_opts={"migraphx_exhaustive_tune": "0"},
            note="Env equivalent: export ORT_MIGRAPHX_EXHAUSTIVE_TUNE=0",
        ),
        Lever(
            id="L5",
            desc="MIGraphX + fp16_enable=0",
            providers=[migx, cpu],
            graph_opt=ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            provider_opts={"migraphx_fp16_enable": "0"},
            note="Env equivalent: export ORT_MIGRAPHX_FP16_ENABLE=0 (rusty-stack already sets this)",
        ),
        Lever(
            id="L6",
            desc="MIGraphX + STATIC batch shape",
            providers=[migx, cpu],
            graph_opt=ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            provider_opts={},
            note="Fixed dims remove the dynamic-dimension pass work.",
            dims=(batch, seq, hidden),
        ),
        Lever(
            id="L7",
            desc="MIGraphX + SMALL batch/seq",
            providers=[migx, cpu],
            graph_opt=ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            provider_opts={},
            note="Smaller shapes change which reshape patterns appear.",
            dims=(1, 8, 32),
        ),
        Lever(
            id="L8",
            desc="ORT pre-optimized model -> MIGraphX",
            providers=[migx, cpu],
            graph_opt=ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
            provider_opts={},
            optimize_first=True,
            note="Offline ORT_ENABLE_ALL transform, then EP compiles the optimized graph.",
        ),
    ]
    # Every lever owns its feed dims; only L6/L7 override them, and those are the
    # levers the --model identity check below exists to catch.
    for _lv in levers:
        if _lv.dims is None:
            _lv.dims = (batch, seq, hidden)
    return levers


# ---- shape experiments ----------------------------------------------------
# L6/L7 are SHAPE experiments: they are only real experiments when the model
# they load can actually take a different shape. A supplied `--model` carries
# its own concrete dimensions, so L6/L7 would re-run the identical model with the
# identical feed as L1 and be reported as distinct findings. That is worse than
# skipping them — a fabricated "shape lever does not help" conclusion.

SHAPE_LEVERS = ("L6", "L7")


def unsupported_for_supplied_model(lever: Lever, supplied_model: bool) -> str | None:
    """Reason this lever cannot be a real experiment on a --model run, else None."""
    if supplied_model and lever.id in SHAPE_LEVERS:
        return (
            f"--model runs load one fixed model, so {list(lever.dims)} would be ignored and this "
            f"lever would repeat L1; re-run without --model for real shape variants"
        )
    return None


def lever_model_path(lever: Lever, models: dict[str, str]) -> str:
    # L6 exercises a STATIC-batch model, L7 a SMALL static model; every other
    # lever shares the dynamic-batch repro model.
    if lever.id == "L6":
        return models["static"]
    if lever.id == "L7":
        return models["small"]
    return models["dynamic"]


# ---------------------------------------------------------------------------
# Feed tensors: declared ONNX type -> NumPy dtype
# ---------------------------------------------------------------------------
#
# ORT validates every feed against the declared input type, so guessing the
# dtype rejects a valid model before the path under test is ever exercised:
# tensor(float16)/tensor(double)/tensor(bool) all fail on a float32 feed. The
# mapping is explicit, and a type we cannot synthesize is reported as
# UNSUPPORTED (an input/harness limitation) rather than ERROR (a compile
# failure) — otherwise "the probe cannot build this tensor" reads as "MIGraphX
# failed to compile the graph".

# Every float type ORT could declare, so an unsupported one is a real oddity
# (string/bfloat16) and not a hole in this table.
NUMPY_DTYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(bool)": np.bool_,
    "tensor(int8)": np.int8,
    "tensor(int16)": np.int16,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(uint8)": np.uint8,
    "tensor(uint16)": np.uint16,
    "tensor(uint32)": np.uint32,
    "tensor(uint64)": np.uint64,
}


def build_feed_array(onnx_type: str, dims: list):
    """Random tensor of `dims` matching the declared `onnx_type`."""
    dtype = NUMPY_DTYPES.get(onnx_type)
    if dtype is None:
        # bfloat16/string inputs have no NumPy equivalent ORT accepts verbatim.
        raise ValueError(f"unsupported input type {onnx_type}")
    if dtype is np.bool_:
        return np.random.randint(0, 2, size=dims).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        return np.random.randn(*dims).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        # 0..1023 fits every signed width and is a valid index/attention value.
        info = np.iinfo(dtype)
        return np.random.randint(0, min(1024, int(info.max) + 1), size=dims).astype(dtype)
    raise ValueError(f"unsupported input type {onnx_type}")


# ---------------------------------------------------------------------------
# Per-lever run — runs inside the CHILD process (see "Per-lever isolation")
# ---------------------------------------------------------------------------


def run_lever(model_path: str, lever: Lever, work_dir: str) -> RunResult:
    """Execute one lever to completion and return its verdict.

    There is deliberately no timeout here: the deadline belongs to the parent,
    which is the only party guaranteed to survive a native hang.
    """
    model_to_load = model_path
    if lever.optimize_first:
        # Inside the per-invocation TemporaryDirectory, and unique per lever, so
        # nothing is shared with another probe process or with another lever.
        model_to_load = os.path.join(work_dir, f"preoptimized_{lever.id}.onnx")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.optimized_model_filepath = model_to_load
        try:
            # CPU-only: an EP must NOT run during pre-opt or the optimized
            # graph bakes in EP-compiled nodes that cannot be re-serialized.
            ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        except Exception as exc:  # noqa: BLE001
            return RunResult("ERROR", 0.0, 0.0, f"pre-optimize failed: {exc}")

    try:
        build_t0 = time.monotonic()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = lever.graph_opt
        opts.log_severity_level = 3
        providers = [
            (p, lever.provider_opts) if p != "CPUExecutionProvider" else p for p in lever.providers
        ]
        session = ort.InferenceSession(model_to_load, sess_options=opts, providers=providers)
        build_s = time.monotonic() - build_t0
        print(f"    [{lever.id}] session built in {build_s:.1f}s; providers={session.get_providers()}", flush=True)

        # Feed EVERY model input. Multi-input models (e.g. input_ids +
        # attention_mask) fail with "required inputs missing" if only the first
        # input is fed, and a mismatched dtype fails ORT validation outright.
        batch = lever.dims[0]
        feed = {}
        for inp in session.get_inputs():
            dims = [d if isinstance(d, int) and d > 0 else batch for d in inp.shape]
            feed[inp.name] = build_feed_array(inp.type, dims)

        run_t0 = time.monotonic()
        session.run(None, feed)
        run_s = time.monotonic() - run_t0
        return RunResult("PASS", build_s, run_s, f"first run ok ({run_s:.1f}s)")

    except ValueError as exc:
        # Raised only by build_feed_array: the model is fine, our feed cannot be
        # built. Keep this OUT of the compile-failure bucket.
        return RunResult("UNSUPPORTED", 0.0, 0.0, str(exc))
    except Exception as exc:  # noqa: BLE001
        return RunResult("ERROR", 0.0, 0.0, f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Child-process entry point (`--lever-worker`, internal)
# ---------------------------------------------------------------------------


def lever_worker_main(argv: list[str]) -> int:
    """Run one lever, stream progress, emit the verdict line the parent reads."""
    ap = argparse.ArgumentParser(prog="probe --lever-worker")
    ap.add_argument("--lever-worker", required=True, help="lever id to execute")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    args = ap.parse_args(argv)

    levers = make_levers(args.batch, args.seq, args.hidden)
    lever = next((lv for lv in levers if lv.id == args.lever_worker), None)
    if lever is None:
        print(f"unknown lever {args.lever_worker}", flush=True)
        return 2

    # Verification hook, no CLI surface: with PROBE_HANG_LEVER=<id> this lever
    # blocks far past any deadline, so the PARENT's timeout is proven to be what
    # ends it and the later levers still run. time.sleep (not a signal) because
    # it must behave like the native block it stands in for: uninterruptible
    # from Python, only killable from outside.
    if os.environ.get("PROBE_HANG_LEVER") == lever.id:
        print(f"    [{lever.id}] PROBE_HANG_LEVER={lever.id}: blocking indefinitely", flush=True)
        time.sleep(1e6)

    # Same idea for the OTHER documented failure mode: os.abort() dies like a
    # native assertion — no verdict line, no chance to clean up — which is what
    # must surface as CRASH rather than ERROR.
    if os.environ.get("PROBE_CRASH_LEVER") == lever.id:
        print(f"    [{lever.id}] PROBE_CRASH_LEVER={lever.id}: aborting without a verdict", flush=True)
        os.abort()

    result = run_lever(args.model_path, lever, args.work_dir)
    payload = json.dumps(
        {"lever": lever.id, "status": result.status, "build_s": result.build_s,
         "run_s": result.run_s, "detail": result.detail}
    )
    print(RESULT_PREFIX + payload, flush=True)
    return 0


# ---------------------------------------------------------------------------
# Selftest (`--selftest`) — the check that fails if the isolation logic breaks
# ---------------------------------------------------------------------------
#
# These assertions guard the three properties that are invisible in a normal run
# on a healthy box: a hang must land in TIMEOUT (not vanish), a dead child must
# land in CRASH (not ERROR), and a declared input type must produce a feed of
# that exact dtype. They run child processes for real — mocking the split would
# test the mock, not the deadline.


def _assert(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def _selftest_dtype_mapping() -> None:
    # tensor(float) must stay float32: it is the type the synthetic model and
    # every dynamic-shape repro use, and silently widening it would change what
    # the EP compiles.
    expected = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(bool)": np.bool_,
        "tensor(int64)": np.int64,
        "tensor(int32)": np.int32,
        "tensor(uint8)": np.uint8,
    }
    for onnx_type, dtype in expected.items():
        got = build_feed_array(onnx_type, [2, 3]).dtype
        _assert(got == np.dtype(dtype), f"{onnx_type}: got {got}, want {np.dtype(dtype)}")
    # No NumPy equivalent ORT accepts verbatim -> ValueError, which run_lever
    # turns into UNSUPPORTED rather than a compile failure.
    try:
        build_feed_array("tensor(bfloat16)", [1])
    except ValueError:
        pass
    else:
        raise AssertionError("tensor(bfloat16) should raise ValueError")


def _selftest_shape_lever_gating() -> None:
    levers = {lv.id: lv for lv in make_levers(2, 64, 64)}
    for lid in SHAPE_LEVERS:
        _assert(
            unsupported_for_supplied_model(levers[lid], supplied_model=True) is not None,
            f"{lid} must be unsupported on a --model run",
        )
        # ... but a synthetic run builds a real static/small variant for it.
        _assert(
            unsupported_for_supplied_model(levers[lid], supplied_model=False) is None,
            f"{lid} must stay supported on a synthetic run",
        )
    _assert(
        unsupported_for_supplied_model(levers["L1"], supplied_model=True) is None,
        "L1 must never be gated off",
    )
    _assert(levers["L7"].dims != levers["L1"].dims, "L7 must not reuse L1's dims")


def _selftest_timeout_and_crash() -> None:
    """Drive REAL children: one hangs, one aborts, one succeeds after both."""
    dims = (1, 8, 8)
    # L0 is CPU-only, so this needs no GPU: it gives the selftest a lever that
    # genuinely PASSes, which is what makes the "still runs" assertion mean
    # something (a missing-model ERROR would pass a status-only check).
    cpu_lever = next(lv for lv in make_levers(*dims) if lv.id == "L0")
    with tempfile.TemporaryDirectory(prefix="migraphx_selftest_") as work_dir:
        model = os.path.join(work_dir, "selftest.onnx")
        onnx.save(
            onnx.load_model_from_string(build_synthetic_model(*dims, dynamic_batch=False)), model
        )

        # (a) hang -> TIMEOUT. 2s keeps the selftest fast; the child blocks only
        # because PROBE_HANG_LEVER says so, exactly like the manual proof.
        os.environ["PROBE_HANG_LEVER"] = cpu_lever.id
        try:
            hung = run_lever_isolated(cpu_lever, model, 2.0, work_dir, dims)
        finally:
            del os.environ["PROBE_HANG_LEVER"]
        _assert(hung.status == "TIMEOUT", f"a hanging lever must record TIMEOUT, got {hung.status}")

        # (b) dead child with no verdict line -> CRASH, not ERROR. This is the
        # documented L2 native-assertion shape.
        os.environ["PROBE_CRASH_LEVER"] = cpu_lever.id
        try:
            crashed = run_lever_isolated(cpu_lever, model, 30.0, work_dir, dims)
        finally:
            del os.environ["PROBE_CRASH_LEVER"]
        _assert(crashed.status == "CRASH", f"a child dying without a verdict must be CRASH, got {crashed.status}")

        # (c) THE point of the split: after a TIMEOUT and a CRASH the next lever
        # still runs to a real verdict, with its timings intact.
        after = run_lever_isolated(cpu_lever, model, 120.0, work_dir, dims)
        _assert(after.status == "PASS", f"the lever after timeout+crash must still run, got {after.status}: {after.detail}")
        _assert(after.build_s > 0.0, "timings must survive the child-process boundary")


def run_selftest() -> int:
    checks = (
        ("R53 dtype mapping", _selftest_dtype_mapping),
        ("R54 shape-lever gating", _selftest_shape_lever_gating),
        ("R52 timeout/crash isolation", _selftest_timeout_and_crash),
    )
    failures = 0
    for name, fn in checks:
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {name}: {exc}", flush=True)
        else:
            print(f"ok   {name}", flush=True)
    print(("SELFTEST FAILED" if failures else "SELFTEST PASSED") + f" ({len(checks) - failures}/{len(checks)})")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Bisect MIGraphX lazy-compile hangs")
    ap.add_argument("--model", default=None, help="Path to the ONNX model that hangs (default: synthetic)")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-lever compile timeout in seconds (default 120)")
    ap.add_argument("--skip", action="append", default=[], help="Lever id(s) to skip (repeatable)")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    args = ap.parse_args()

    print("=" * 72)
    print("Environment")
    print("=" * 72)
    print(f"onnxruntime     : {ort.__version__}")
    print(f"providers       : {ort.get_available_providers()}")
    try:
        with open("/opt/rocm/.info/version") as fh:
            print(f"rocm            : {fh.read().strip()}")
    except OSError:
        print("rocm            : <not found at /opt/rocm>")
    for var in ("ORT_MIGRAPHX_FP16_ENABLE", "ORT_MIGRAPHX_EXHAUSTIVE_TUNE", "ORT_MIGRAPHX_MODEL_CACHE_PATH"):
        print(f"{var:<28}: {os.environ.get(var, '<unset>')}")

    dims = (args.batch, args.seq, args.hidden)
    levers = make_levers(*dims)
    results = []

    # ONE TemporaryDirectory per invocation, alive until every lever has run.
    # The old harness wrote its models to fixed /tmp paths, so two concurrent
    # probes with different dimensions could overwrite each other's model
    # between write and load and silently corrupt both sets of measurements.
    with tempfile.TemporaryDirectory(prefix="migraphx_probe_") as work_dir:
        if args.model is None:
            # Build the three synthetic variants up front: the dynamic-batch
            # repro (default for all levers), a STATIC-shape twin (L6), and a
            # SMALL static model (L7). Each is saved once and reused across runs.
            models = {
                "dynamic": os.path.join(work_dir, "dynamic.onnx"),
                "static": os.path.join(work_dir, "static.onnx"),
                "small": os.path.join(work_dir, "small.onnx"),
            }
            onnx.save(
                onnx.load_model_from_string(build_synthetic_model(args.batch, args.seq, args.hidden, dynamic_batch=True)),
                models["dynamic"],
            )
            onnx.save(
                onnx.load_model_from_string(build_synthetic_model(args.batch, args.seq, args.hidden, dynamic_batch=False)),
                models["static"],
            )
            onnx.save(
                onnx.load_model_from_string(build_synthetic_model(1, 8, 32, dynamic_batch=False)),
                models["small"],
            )
            print(f"Using synthetic models in {work_dir}: {sorted(models)}")
        else:
            models = {"dynamic": args.model, "static": args.model, "small": args.model}
            print(f"Using model     : {args.model}")

        for lever in levers:
            if lever.id in args.skip:
                print(f"\n[{lever.id}] SKIPPED ({lever.desc})")
                continue
            lever_model = lever_model_path(lever, models)
            reason = unsupported_for_supplied_model(lever, supplied_model=args.model is not None)
            if reason is not None:
                print(f"\n[{lever.id}] {lever.desc}")
                print(f"    -> UNSUPPORTED: {reason}")
                results.append((lever.id, lever.desc, "UNSUPPORTED", 0.0, 0.0))
                continue
            print(f"\n[{lever.id}] {lever.desc} (model={lever_model}, dims={list(lever.dims)})")
            # A hang or a native crash stops only the child; the loop continues,
            # which is the whole point of the split — the levers after the
            # documented L1 hang used to be unreachable.
            result = run_lever_isolated(lever, lever_model, args.timeout, work_dir, dims)
            print(f"    -> {result.status}: {result.detail}")
            results.append((lever.id, lever.desc, result.status, result.build_s, result.run_s))

    print("\n" + "=" * 72)
    print("Summary")
    print("=" * 72)
    print(f"{'Lever':<5} {'Status':<9} {'Build(s)':<9} {'Run(s)':<9} Description")
    for lid, desc, status, build_s, run_s in results:
        print(f"{lid:<5} {status:<9} {build_s:<9.1f} {run_s:<9.1f} {desc}")

    passes = [r for r in results if r[2] == "PASS"]
    if passes:
        print("\nWORKING CONFIGURATIONS: " + ", ".join(r[0] for r in passes))
        print("Recommended: pick the fastest PASSING lever that keeps MIGraphX, "
              "then harden it (env var in ~/.mlstack_env, provider options in code).")
    else:
        print("\nNO LEVER PASSED. Read the per-lever status, they are different failures:")
        print("  TIMEOUT/CRASH -> MIGraphX compile path (the defect this probe hunts)")
        print("  ERROR         -> ORT/session/feed failure")
        print("  UNSUPPORTED   -> this probe cannot build the comparison (input type, or a")
        print("                   shape experiment on a fixed-shape --model); NOT a compile failure")
        print("Next step if the compile path is implicated: MIGraphX library-level fix")
        print("(upgrade/patch MIGraphX 2.15.0, or use CPU-only in the interim).")
    return 0


if __name__ == "__main__":
    # Two internal entry points, dispatched before the public CLI:
    #   --lever-worker : the child process that owns exactly one lever
    #   --selftest     : the guard for the isolation logic above (no GPU needed)
    if "--lever-worker" in sys.argv:
        raise SystemExit(lever_worker_main(sys.argv[1:]))
    if "--selftest" in sys.argv:
        raise SystemExit(run_selftest())
    raise SystemExit(main())
