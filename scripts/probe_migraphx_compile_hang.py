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

This diagnostic is Linux-only and uses process-group isolation. For a
supplied model, specify non-batch dynamic axes with --symbolic-dim NAME=SIZE.
Integer inputs remain nonnegative by default (shapes, indices, and token IDs).

Output: a summary table plus a recommended working configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

if __name__ == "__main__" and not sys.platform.startswith("linux"):
    raise SystemExit("The MIGraphX compile diagnostic requires Linux process-group isolation; "
                     "run it on Linux or a ROCm-capable WSL2 instance.")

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
    # PASS | TIMEOUT | CRASH | ERROR | UNSUPPORTED | UNVERIFIED
    status: str
    build_s: float
    run_s: float
    detail: str


RESULT_PREFIX = "PROBE_LEVER_RESULT "
_SYMBOLIC_DIMS: dict[str, int] = {}


def _profile_has_migraphx_graph_partition(profile: object, graph_name: str) -> bool:
    """Require ORT's profiler to show this graph's fused MIGraphX MetaDef.

    ORT MIGraphX creates a MetaDef named
    ``MGXKernel_graph_<graph-name>_<model-hash>_<partition-id>``. ORT uses it
    as the kernel op and adds a provider prefix and index to the fused node
    name. The profiler emits ``<node-name>_kernel_time`` with the op/provider
    in ``args``. A short ``MGXKernel`` op label still needs the named event.
    """
    if not isinstance(profile, list):
        return False
    name_pattern = re.compile(
        r"(?:MIGraphXExecutionProvider_)?(MGXKernel_graph_" + re.escape(graph_name)
        + r"_[0-9]+_[0-9]+)(?:_[0-9]+)?_kernel_time"
    )
    for event in profile:
        if not isinstance(event, dict) or event.get("cat") != "Node":
            continue
        args, name = event.get("args"), event.get("name")
        if (not isinstance(args, dict) or args.get("provider") != "MIGraphXExecutionProvider"
                or not isinstance(name, str)):
            continue
        match = name_pattern.fullmatch(name)
        if match and args.get("op_name") in ("MGXKernel", match[1]):
            return True
    return False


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
            result = RunResult(payload["status"], payload["build_s"], payload["run_s"], payload["detail"])
            if (result.status not in {"PASS", "TIMEOUT", "CRASH", "ERROR", "UNSUPPORTED", "UNVERIFIED"}
                    or not isinstance(result.detail, str)
                    or any(not isinstance(t, (int, float)) or not np.isfinite(t) or t < 0
                           for t in (result.build_s, result.run_s))):
                raise ValueError("child verdict fields are invalid")
            return result
    return None


def _spawn_lever_child(lever: Lever, model_path: str, work_dir: str, base_dims: tuple,
                       symbolic_dims: dict[str, int] | None = None) -> subprocess.Popen:
    """Start the child that owns one lever. Split out so the selftest can drive it."""
    argv = [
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
        ]
    for name, size in (symbolic_dims or {}).items():
        argv.extend(["--symbolic-dim", f"{name}={size}"])
    return subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        cwd=work_dir,
        start_new_session=True,
    )


def run_lever_isolated(
    lever: Lever, model_path: str, timeout: float, work_dir: str, base_dims: tuple,
    symbolic_dims: dict[str, int] | None = None
) -> RunResult:
    """Run ONE lever in a child process; enforce `timeout` here, in the parent."""
    proc = _spawn_lever_child(lever, model_path, work_dir, base_dims, symbolic_dims)
    try:
        output, _ = proc.communicate(timeout=timeout)
    except KeyboardInterrupt:
        _kill_group(proc, signal.SIGTERM)
        try:
            proc.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            _kill_group(proc, signal.SIGKILL)
            try:
                proc.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
        raise
    except subprocess.TimeoutExpired:
        # SIGTERM lets a healthy child clean up; a wedged native compile ignores
        # it, so escalate to SIGKILL rather than leaving a spinning process.
        _kill_group(proc, signal.SIGTERM)
        try:
            output, _ = proc.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            _kill_group(proc, signal.SIGKILL)
            try:
                output, _ = proc.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                # Fall back to direct-child kill if group signaling failed.
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    output, _ = proc.communicate(timeout=1)
                except subprocess.TimeoutExpired:
                    output = "<child did not close captured pipes after kill>"
        print(output or "", end="", flush=True)
        return RunResult("TIMEOUT", 0.0, 0.0, f"hung > {timeout:.0f}s; killed, continuing with the next lever")

    print(output or "", end="", flush=True)
    try:
        result = _parse_result_line(output or "")
    except (ValueError, KeyError, TypeError) as exc:
        return RunResult("ERROR", 0.0, 0.0, f"invalid child verdict: {exc}")
    if result is not None and proc.returncode == 0 and result.status in {"PASS", "TIMEOUT", "CRASH", "ERROR", "UNSUPPORTED", "UNVERIFIED"}:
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
    """Deterministic tensor of `dims` matching the declared `onnx_type`."""
    if any(not isinstance(d, int) or d < 0 or d > 4096 for d in dims):
        raise ValueError(f"invalid or excessive feed dimensions {dims!r}")
    element_count = math.prod(dims) if dims else 1
    if element_count > 16_000_000:
        raise ValueError(f"feed has too many elements ({element_count}); cap is 16000000")
    dtype = NUMPY_DTYPES.get(onnx_type)
    if dtype is None:
        # bfloat16/string inputs have no NumPy equivalent ORT accepts verbatim.
        raise ValueError(f"unsupported input type {onnx_type}")
    # Construct by element count then reshape: NumPy's random.randn(*()) returns
    # a Python float for a scalar shape, which has no .astype(). This also makes
    # probe inputs repeatable across levers/runs and preserves rank-0/zero axes.
    if dtype is np.bool_:
        values = np.arange(element_count, dtype=np.uint8).reshape(tuple(dims))
        return values % 2 == 0
    if np.issubdtype(dtype, np.floating):
        # Normalize before casting so a large float16 feed never overflows.
        values = np.arange(element_count, dtype=np.float64) / max(1, element_count)
        return values.astype(dtype).reshape(tuple(dims))
    if np.issubdtype(dtype, np.integer):
        # Modular arithmetic must happen before casting to a narrow dtype:
        # int8 arange wraps after 127, corrupting otherwise shape-safe inputs.
        limit = min(1024, int(np.iinfo(dtype).max) + 1)
        values = np.arange(element_count, dtype=np.int32) % limit
        return values.astype(dtype).reshape(tuple(dims))
    raise ValueError(f"unsupported input type {onnx_type}")


def resolve_feed_dims(shape: list, batch: int, symbolic_dims: dict[str, int]) -> list[int]:
    """Preserve concrete axes; never invent values for non-batch dynamic axes."""
    dims = []
    for axis, d in enumerate(shape):
        if isinstance(d, int) and d >= 0:
            dims.append(d)
        elif isinstance(d, str) and d in symbolic_dims:
            dims.append(symbolic_dims[d])
        elif axis == 0 and (d is None or isinstance(d, int)
                            or (isinstance(d, str) and d.lower() in {"batch", "batch_size"})):
            dims.append(batch)
        elif isinstance(d, str) and d:
            raise ValueError(f"dynamic axis {axis} ({d!r}) needs --symbolic-dim {d}=SIZE")
        else:
            raise ValueError(f"unnamed dynamic axis {axis}; give the axis a name in the model "
                             "and pass --symbolic-dim NAME=SIZE")
    return dims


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
        if "MIGraphXExecutionProvider" in lever.providers:
            opts.enable_profiling = True
        providers = [
            (p, lever.provider_opts) if p != "CPUExecutionProvider" else p for p in lever.providers
        ]
        session = ort.InferenceSession(model_to_load, sess_options=opts, providers=providers)
        build_s = time.monotonic() - build_t0
        active_providers = session.get_providers()
        print(f"    [{lever.id}] session built in {build_s:.1f}s; providers={active_providers}", flush=True)
        if "MIGraphXExecutionProvider" in lever.providers:
            if "MIGraphXExecutionProvider" not in active_providers:
                return RunResult("ERROR", build_s, 0.0,
                                 f"MIGraphX was requested but not assigned; active providers={active_providers}")
            # CPU control (L0) is deliberately separate evidence. For a GPU
            # lever, disable ORT's silent retry before making any pass claim.
            session.disable_fallback()

        # Feed EVERY model input. Multi-input models (e.g. input_ids +
        # attention_mask) fail with "required inputs missing" if only the first
        # input is fed, and a mismatched dtype fails ORT validation outright.
        batch = lever.dims[0]
        feed = {}
        for inp in session.get_inputs():
            try:
                dims = resolve_feed_dims(inp.shape, batch, _SYMBOLIC_DIMS)
                feed[inp.name] = build_feed_array(inp.type, dims)
            except ValueError as exc:
                raise ValueError(f"input {inp.name!r}: {exc}") from exc

        run_t0 = time.monotonic()
        session.run(None, feed)
        run_s = time.monotonic() - run_t0
        if "MIGraphXExecutionProvider" in lever.providers:
            profile_path = session.end_profiling()
            try:
                with open(profile_path, encoding="utf-8") as profile_file:
                    profile = json.load(profile_file)
            except (OSError, ValueError) as exc:
                return RunResult("UNVERIFIED", build_s, run_s,
                                 f"inference returned but ORT profile could not be read: {exc}")
            finally:
                try:
                    os.remove(profile_path)
                except OSError:
                    pass
            graph_name = session.get_modelmeta().graph_name
            if not _profile_has_migraphx_graph_partition(profile, graph_name):
                return RunResult(
                    "UNVERIFIED", build_s, run_s,
                    "inference returned but ORT profiler did not show this graph's "
                    "MGXKernel partition on MIGraphXExecutionProvider; no GPU pass claimed",
                )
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
    ap.add_argument("--symbolic-dim", action="append", default=[], metavar="NAME=SIZE")
    args = ap.parse_args(argv)

    for item in args.symbolic_dim:
        name, sep, raw = item.partition("=")
        if not sep or not name or not raw or not raw.isdecimal():
            ap.error(f"invalid --symbolic-dim {item!r}; expected NAME=nonnegative integer")
        _SYMBOLIC_DIMS[name] = int(raw)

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
    _assert(build_feed_array("tensor(float)", []).shape == (), "rank-zero tensor must remain scalar")
    scalar = build_feed_array("tensor(float)", [])
    _assert(scalar.dtype == np.dtype(np.float32), "rank-zero tensor must retain float32 dtype")
    _assert(scalar.item() == 0.0, "rank-zero feed must have deterministic value")
    _assert(build_feed_array("tensor(float)", [0, 2]).shape == (0, 2), "static zero axis must be preserved")
    _assert(build_feed_array("tensor(float)", [0, 2]).dtype == np.dtype(np.float32),
            "zero-element feed must retain float32 dtype")
    _assert(np.array_equal(build_feed_array("tensor(int64)", [2, 2]),
                           np.array([[0, 1], [2, 3]], dtype=np.int64)),
            "integer feed must be deterministic")
    _assert(resolve_feed_dims(["batch", 0, 7], 3, {"batch": 5}) == [5, 0, 7],
            "symbolic and static dimensions must be handled per-axis")
    _assert(resolve_feed_dims(["batch", "sequence"], 2, {"sequence": 7}) == [2, 7],
            "explicit non-batch shape must override the old batch guess")
    try:
        resolve_feed_dims(["batch", "sequence"], 2, {})
    except ValueError as exc:
        _assert("--symbolic-dim sequence=SIZE" in str(exc), "missing axis should be actionable")
    else:
        raise AssertionError("unmapped sequence must not use the batch size")
    _assert(np.isfinite(build_feed_array("tensor(float16)", [400, 400])).all(),
            "large half-precision feeds must remain finite")
    _assert((build_feed_array("tensor(int8)", [300]) >= 0).all(),
            "shape-safe integer values must stay nonnegative after wrap")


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


def _selftest_migraphx_profile_attribution() -> None:
    graph = "selftest_graph"
    op = "MGXKernel_graph_selftest_graph_12345_0"
    name = f"MIGraphXExecutionProvider_{op}_1_kernel_time"
    valid = [{
        "cat": "Node",
        "name": name,
        "args": {"provider": "MIGraphXExecutionProvider", "op_name": op},
    }]
    _assert(_profile_has_migraphx_graph_partition(valid, graph), "real-shaped fused MIGraphX node must verify")
    valid[0]["args"]["op_name"] = "MGXKernel"
    _assert(_profile_has_migraphx_graph_partition(valid, graph), "short op label with real-shaped node must verify")
    controls = [
        [{"cat": "Node", "name": "MatMul_0_kernel_time",
          "args": {"provider": "CPUExecutionProvider", "op_name": "MatMul"}}],
        [{"cat": "Node", "name": "MGXKernel_graph_other_12345_0_kernel_time",
          "args": {"provider": "MIGraphXExecutionProvider", "op_name": "MGXKernel_graph_other_12345_0"}}],
        [{"cat": "Node", "name": "MemcpyToHost_0_kernel_time",
          "args": {"provider": "MIGraphXExecutionProvider", "op_name": "MemcpyToHost"}}],
        [{"cat": "Node", "name": "MGXKernel_graph_selftest_graph_12345_0_kernel_time",
          "args": {"provider": "MIGraphXExecutionProvider", "op_name": "MatMul"}}],
        [{"cat": "Node", "name": "MGXKernel_graph_selftest_graph_12345_0_kernel_time",
          "args": {"provider": "CPUExecutionProvider", "op_name": "MGXKernel"}}],
        [{"cat": "Node", "name": name,
          "args": {"provider": "MIGraphXExecutionProvider", "op_name": "MGXKernel_graph_selftest_graph_12345_9"}}],
        [{"cat": "Node", "name": f"MIGraphXExecutionProvider_{op}_1",
          "args": {"provider": "MIGraphXExecutionProvider", "op_name": op}}],
        [{"cat": "Session", "name": name,
          "args": {"provider": "MIGraphXExecutionProvider", "op_name": op}}],
    ]
    for profile in controls:
        _assert(not _profile_has_migraphx_graph_partition(profile, graph), f"unrelated profile must not verify: {profile}")
    _assert(not _profile_has_migraphx_graph_partition({}, graph), "malformed profile must not verify")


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
        ("R55 MIGraphX profiler attribution", _selftest_migraphx_profile_attribution),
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
    ap.add_argument("--symbolic-dim", action="append", default=[], metavar="NAME=SIZE",
                    help="feed value for an ONNX symbolic dimension (repeatable)")
    args = ap.parse_args()

    if not (np.isfinite(args.timeout) and args.timeout > 0):
        ap.error("--timeout must be finite and greater than zero")
    if any(d <= 0 for d in (args.batch, args.seq, args.hidden)):
        ap.error("--batch, --seq, and --hidden must be positive integers")
    symbolic_dims = {}
    for item in args.symbolic_dim:
        name, sep, raw = item.partition("=")
        if not sep or not name or not raw:
            ap.error(f"invalid --symbolic-dim {item!r}; expected NAME=SIZE")
        try:
            size = int(raw)
        except ValueError:
            ap.error(f"invalid symbolic dimension size in {item!r}")
        if size < 0 or size > 4096:
            ap.error("symbolic dimension sizes must be between 0 and 4096")
        symbolic_dims[name] = size

    if args.model is not None:
        args.model = os.path.abspath(os.path.expanduser(args.model))
        if not os.path.isfile(args.model):
            ap.error(f"model file does not exist: {args.model}")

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
            # Feed generation uses the supplied per-axis symbolic assignments.
            result = run_lever_isolated(lever, lever_model, args.timeout, work_dir, dims, symbolic_dims)
            print(f"    -> {result.status}: {result.detail}")
            results.append((lever.id, lever.desc, result.status, result.build_s, result.run_s))

    print("\n" + "=" * 72)
    print("Summary")
    print("=" * 72)
    print(f"{'Lever':<5} {'Status':<9} {'Build(s)':<9} {'Run(s)':<9} Description")
    for lid, desc, status, build_s, run_s in results:
        print(f"{lid:<5} {status:<9} {build_s:<9.1f} {run_s:<9.1f} {desc}")

    if any(r[0] == "L0" and r[2] == "PASS" for r in results):
        print("\nCPU CONTROL PASSED (L0); this does not verify MIGraphX.")
    gpu_passes = [r for r in results if r[0] != "L0" and r[2] == "PASS"]
    if gpu_passes:
        print("\nVERIFIED MIGRAPHX CONFIGURATIONS: " + ", ".join(r[0] for r in gpu_passes))
        print("Recommended: pick the fastest PASSING lever that keeps MIGraphX, "
              "then harden it (env var in ~/.mlstack_env, provider options in code).")
    else:
        print("\nNO MIGRAPHX LEVER VERIFIED. Read the per-lever status:")
        print("  TIMEOUT/CRASH -> MIGraphX compile path (the defect this probe hunts)")
        print("  ERROR         -> ORT/session/feed failure")
        print("  UNSUPPORTED   -> this probe cannot build the comparison (input type, or a")
        print("                   shape experiment on a fixed-shape --model); NOT a compile failure")
        print("  UNVERIFIED    -> inference returned, but profiler did not prove this graph ran on MIGraphX")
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
