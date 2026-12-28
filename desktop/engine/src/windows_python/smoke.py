"""Built-in offline smoke. No terminal input or renderer-provided code."""
import importlib.metadata
import json
import os
import pathlib
import struct
import sys


def identity():
    # Run with -I -S: no Python injection from the user env or site initialization.
    import sysconfig
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 13)
        or sysconfig.get_platform() != "win-amd64"
        or bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
        or struct.calcsize("P") != 8
    ):
        raise RuntimeError("Use an official x64 CPython 3.13 interpreter with the GIL.")
    print("RS_PYTHON\t" + json.dumps([sys.executable, sys.base_prefix], ensure_ascii=True))


def wandb_smoke():
    os.environ.update(WANDB_MODE="offline", WANDB_DISABLE_GIT="true",
                      WANDB_ERROR_REPORTING="false", WANDB_CONSOLE="off")
    import wandb
    with wandb.init(project="rusty-stack-local-smoke", mode="offline", dir=os.getcwd()) as run:
        if run.settings.mode != "offline":
            raise RuntimeError("W&B did not remain offline")
        run.log({"smoke_value": 42})
    if not list(pathlib.Path("wandb").glob("offline-run-*/run-*.wandb")):
        raise RuntimeError("W&B didn't create an offline run")
    print("RS_OK\twandb")


def mpi_smoke():
    from mpi4py import MPI
    vendor, _ = MPI.get_vendor()
    comm = MPI.COMM_WORLD
    if vendor != "Microsoft MPI" or comm.size != 2:
        raise RuntimeError("Native Microsoft MPI did not launch two ranks")
    if comm.allreduce(comm.rank + 1, op=MPI.SUM) != 3:
        raise RuntimeError("MS-MPI collective validation failed")
    if comm.rank == 0:
        print("RS_OK\tmpi4py", flush=True)


def directml_smoke():
    import runpy
    select_amd = runpy.run_path('dxgi.py')['stable_amd_adapter']
    import numpy as np
    import onnxruntime as ort

    with select_amd() as adapter:
        exercise_directml(adapter, np, ort)
    print("RS_OK\tonnxruntime-directml")


def exercise_directml(adapter, np, ort):
    # opset 13; two float[2] inputs X and Y, one Add with output Z. Embed the
    # actual ONNX protobuf rather than loading or downloading a remote model.
    model = bytes.fromhex(
        "08083a4a0a0e0a01580a015912015a220341646412057275737479"
        "5a0f0a0158120a0a08080112040a0208025a0f0a0159120a0a0808"
        "0112040a020802620f0a015a120a0a08080112040a0208024202100d"
    )
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.enable_profiling = True
    options.profile_file_prefix = "directml-local"
    # The pinned ORT Python wheel accepts enable_fallback in the constructor.
    # Disable both session-creation and run-time retries before either can run.
    session = ort.InferenceSession(model, options, providers=[
        ("DmlExecutionProvider", {"device_id": str(adapter)}),
    ], enable_fallback=False)
    if session.get_providers()[:1] != ["DmlExecutionProvider"]:
        raise RuntimeError("ONNX Runtime did not select DirectML")
    reported = session.get_provider_options().get("DmlExecutionProvider", {}).get("device_id")
    if reported is not None and str(reported) != str(adapter):
        raise RuntimeError("DirectML reported a different adapter than the selected AMD device")
    (answer,) = session.run(["Z"], {
        "X": np.array([2, 7], dtype=np.float32),
        "Y": np.array([3, 8], dtype=np.float32),
    })
    if not np.array_equal(answer, np.array([5, 15], dtype=np.float32)):
        raise RuntimeError("DirectML returned an incorrect result")
    with open(session.end_profiling(), encoding="utf-8") as trace:
        events = json.load(trace)
    kernels = [event["args"].get("provider") for event in events
               if event.get("cat") == "Node" and event.get("name", "").endswith("_kernel_time")]
    if kernels != ["DmlExecutionProvider"]:
        raise RuntimeError("The DirectML provider did not execute the expected kernel")


def installed_lock(path):
    expected = {}
    for line in pathlib.Path(path).read_text(encoding="ascii").splitlines():
        name, version, *_ = line.split("\t")
        expected[name] = version
    for name, version in expected.items():
        dist = importlib.metadata.distribution(name)
        if dist.version != version:
            raise RuntimeError("Unexpected version of " + name)
        installed = pathlib.Path(dist.locate_file("")).resolve()
        if not installed.is_relative_to(pathlib.Path(sys.prefix).resolve()):
            raise RuntimeError("Package does not belong to the Rusty environment: " + name)
    print("RS_OK\tlock")


if __name__ == "__main__":
    if sys.argv[1:] == ["identity"]:
        identity()
    elif len(sys.argv) == 3 and sys.argv[1] == "lock":
        installed_lock(sys.argv[2])
    elif len(sys.argv) == 2:
        {"wandb": wandb_smoke, "mpi4py": mpi_smoke,
         "onnxruntime-directml": directml_smoke}[sys.argv[1]]()
    else:
        raise RuntimeError("Unexpected smoke arguments")
