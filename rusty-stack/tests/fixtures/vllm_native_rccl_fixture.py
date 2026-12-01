"""CPU-only integration fixture for generated vLLM launchers, not a real GPU test."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time


root, ordinal_launcher, uuid_launcher, installer_probe = map(Path, sys.argv[1:])
home = root / "isolated home"
home.mkdir()
python = root / "managed venv/bin/python"
subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(python.parent.parent)], check=True)
site = Path(subprocess.check_output(
    [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
    text=True,
).strip())
runtime = root / "selected ROCm"
runtime_lib = runtime / "lib with spaces/librccl.so.1"
bundled_lib = site / "torch/native libraries/librccl.so.1"
unrelated_lib = runtime / "fake librccl.so directory/not-rccl.so"
deleted_lib = runtime / "lib with spaces/librccl.so.2"
for lib in (runtime_lib, bundled_lib, unrelated_lib, deleted_lib):
    lib.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-o", str(lib), "-"],
        input=b"int fixture(void) { return 1; }",
        check=True,
    )

(site / "torch/__init__.py").write_text("""import ctypes, os, sys
from pathlib import Path
if os.environ.get("FIXTURE_TORCH_LOG"):
    Path(os.environ["FIXTURE_TORCH_LOG"]).touch()
assert sys.flags.isolated
assert "PYTHONPATH" not in os.environ and "PYTHONHOME" not in os.environ
assert os.environ["PYTHONNOUSERSITE"] == "1"
if os.environ.get("RUSTY_RCCL_NATIVE_LAUNCH_GATE") == "1":
    assert "VLLM_NCCL_SO_PATH" not in os.environ
name = os.environ["ROCR_VISIBLE_DEVICES"]
assert "," not in name
library = os.environ["FIXTURE_LIBRARY"]
if name == os.environ.get("FIXTURE_DELETE_TOKEN"):
    library = os.environ["FIXTURE_DELETED_LIBRARY"]
    ctypes.CDLL(library)
    Path(library).unlink()
else:
    ctypes.CDLL(library)
class cuda:
    device_count = staticmethod(lambda: 1)
    get_device_name = staticmethod(lambda _: "Fixture GPU " + name)
    synchronize = staticmethod(lambda: None)
class tensor:
    def __init__(self, values, **_): self.value = values[0]
    def item(self): return self.value
""")
(site / "torch/distributed.py").write_text("""import os, signal, subprocess, sys
from pathlib import Path
def init_process_group(backend, init_method, rank, world_size):
    assert backend == "nccl" and world_size == 2
    if os.environ.get("FIXTURE_SIGNAL_RANK") == str(rank):
        os.kill(os.getpid(), signal.SIGTERM)
    if os.environ.get("FIXTURE_HELPER_RANK", "0") == str(rank) and os.environ.get("FIXTURE_HELPER_PID"):
        # A harmless child keeps the captured rank pipes open after the rank exits.
        helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
        Path(os.environ["FIXTURE_HELPER_PID"]).write_text(str(helper.pid))
    if os.environ.get("FIXTURE_BAD_COLLECTIVE") == str(rank):
        raise RuntimeError("fixture collective failure")
    if os.environ.get("FIXTURE_BAD_COLLECTIVE"):
        print("fixture healthy rank diagnostic", file=sys.stderr)
def all_reduce(tensor): tensor.value = 3.0
def destroy_process_group(): pass
""")
cli = site / "vllm/entrypoints/cli"
cli.mkdir(parents=True)
(cli / "main.py").write_text("""import ctypes, os, subprocess, sys
legacy = os.environ.get("FIXTURE_EXPECT_LEGACY")
if legacy:
    assert not sys.flags.isolated
    assert os.environ["VLLM_NCCL_SO_PATH"] == os.environ["FIXTURE_LIBRARY"]
    if legacy == "overlay":
        assert os.environ["FIXTURE_OVERLAY_PYTHON"] == "1"
        assert os.environ["MLSTACK_RCCL_OVERLAY_LIB"].endswith("/active/lib/librccl.so.1.0")
        assert os.environ["NCCL_P2P_DISABLE"] == os.environ["RCCL_P2P_DISABLE"] == "1"
        assert sys.argv[1:] == ["serve", "fixture model", "--tensor-parallel-size", "2"]
    else:
        assert "FIXTURE_OVERLAY_PYTHON" not in os.environ
        assert "MLSTACK_RCCL_OVERLAY_LIB" not in os.environ
        assert sys.argv[1:] == ["serve", "fixture model", "--tensor-parallel-size", "1"]
    print("LEGACY_VLLM_FIXTURE_LAUNCHED")
    raise SystemExit(0)
assert sys.flags.isolated
assert "PYTHONPATH" not in os.environ and "PYTHONHOME" not in os.environ
assert os.environ["PYTHONNOUSERSITE"] == "1"
assert os.environ["ROCR_VISIBLE_DEVICES"] == os.environ["FIXTURE_ROCR"]
assert os.environ["HIP_VISIBLE_DEVICES"] == os.environ["FIXTURE_HIP"]
assert "CUDA_VISIBLE_DEVICES" not in os.environ
assert "GPU_DEVICE_ORDINAL" not in os.environ
assert sys.argv[1:] == ["serve", "fixture model", "--tensor-parallel-size", "2"]
assert os.environ["VLLM_NCCL_SO_PATH"] == os.environ["FIXTURE_LIBRARY"]
assert ctypes.CDLL(os.environ["VLLM_NCCL_SO_PATH"]).fixture() == 1
subprocess.run([sys.executable, "-c", "import vllm; assert vllm.fixture"], check=True)
print("NATIVE_VLLM_FIXTURE_LAUNCHED")
""")
(site / "vllm/__init__.py").write_text("fixture = True\n")
hostile = home / ".mlstack/components/rccl/retired version/python"
hostile.mkdir(parents=True)
for module in ("sitecustomize", "torch", "vllm"):
    trap = "FIXTURE_TRAP_" + module.upper()
    (hostile / f"{module}.py").write_text(f"raise SystemExit({trap!r})\n")
    (root / f"{module}.py").write_text(f"raise SystemExit({trap!r})\n")

base_env = dict(
    PATH=os.environ["PATH"], HOME=str(home),
    PYTHONPATH=f":{hostile}", PYTHONHOME=str(root / "wrong python home"),
    ROCM_PATH=str(runtime), FIXTURE_LIBRARY=str(runtime_lib),
    FIXTURE_DELETED_LIBRARY=str(deleted_lib),
    FIXTURE_ROCR="0,1", FIXTURE_HIP="0,1",
)


def run(launcher=ordinal_launcher, error=None, **extra):
    env = dict(base_env, **extra)
    env = {key: value for key, value in env.items() if value is not None}
    result = subprocess.run(
        ["/bin/sh", str(launcher), "fixture model", "--tensor-parallel-size", "2"],
        cwd=root, env=env, capture_output=True, text=True, timeout=8,
    )
    combined = result.stdout + result.stderr
    assert "FIXTURE_TRAP_" not in combined, combined
    if error:
        assert result.returncode == 125 and error in combined, combined
        assert "NATIVE_VLLM_FIXTURE_LAUNCHED" not in combined, combined
    else:
        assert result.returncode == 0 and "NATIVE_VLLM_FIXTURE_LAUNCHED" in combined, combined
    return result


def check_legacy_launches():
    overlay = home / ".mlstack/components/rccl/active"
    overlay_lib = overlay / "lib/librccl.so.1.0"
    overlay_lib.parent.mkdir(parents=True)
    overlay_lib.write_bytes(runtime_lib.read_bytes())
    overlay_python = overlay / "python"
    overlay_python.mkdir()
    (overlay_python / "sitecustomize.py").write_text(
        'import os\nos.environ["FIXTURE_OVERLAY_PYTHON"] = "1"\n'
    )
    (overlay / "manifest").write_text(
        "sha256=" + hashlib.sha256(overlay_lib.read_bytes()).hexdigest() + "\n"
    )
    for tp, mode in (("1", "plain"), ("2", "overlay")):
        env = dict(
            base_env, PYTHONPATH=str(overlay_python), FIXTURE_EXPECT_LEGACY=mode,
            VLLM_NCCL_SO_PATH=str(runtime_lib),
            MLSTACK_RCCL_OVERLAY_LIB="/untrusted/inherited/path",
        )
        env.pop("PYTHONHOME")
        launch = subprocess.run(
            ["/bin/sh", str(ordinal_launcher), "fixture model", "--tensor-parallel-size", tp],
            cwd=home, env=env, capture_output=True, text=True, timeout=8,
        )
        assert launch.returncode == 0, launch
        assert "LEGACY_VLLM_FIXTURE_LAUNCHED" in launch.stdout, launch
        assert "native RCCL passed" not in launch.stdout, launch


def check_native_launches():
    proven = run()
    assert [line for line in proven.stdout.splitlines() if line.startswith("RCCL_NATIVE_LIB=")] == [
        f"RCCL_NATIVE_LIB={runtime_lib}",
    ]
    run(VLLM_NCCL_SO_PATH=str(runtime_lib))
    run(error="VLLM_NCCL_SO_PATH conflicts", VLLM_NCCL_SO_PATH=str(bundled_lib))
    run(ROCM_PATH=None, FIXTURE_LIBRARY=str(bundled_lib))
    run(ROCR_VISIBLE_DEVICES="1,3", HIP_VISIBLE_DEVICES="0,1", CUDA_VISIBLE_DEVICES="0,1",
        FIXTURE_ROCR="1,3")
    uuid_mask = "GPU-ab12,GPU-cd34"
    run(uuid_launcher, FIXTURE_ROCR=uuid_mask, FIXTURE_HIP=uuid_mask)
    run(uuid_launcher, ROCR_VISIBLE_DEVICES=uuid_mask, HIP_VISIBLE_DEVICES=uuid_mask,
        CUDA_VISIBLE_DEVICES=uuid_mask, FIXTURE_ROCR=uuid_mask, FIXTURE_HIP=uuid_mask)
    run(error="two homogeneous ROCr tokens", ROCR_VISIBLE_DEVICES="GPU-ab12,1")
    run(error="GPU_DEVICE_ORDINAL", GPU_DEVICE_ORDINAL="1")
    run(error="exactly one librccl", FIXTURE_LIBRARY=str(unrelated_lib))
    run(error="mapping was deleted", FIXTURE_DELETE_TOKEN="1")
    run(error="not loaded from selected", ROCM_PATH=str(root / "unrelated runtime"))


if sys.version_info >= (3, 11):
    check_native_launches()
else:
    imported = root / "native Torch was imported"
    rejected = run(error="Python 3.11 or newer", FIXTURE_TORCH_LOG=str(imported))
    assert "valid managed RCCL overlay" in rejected.stderr, rejected
    assert not imported.exists(), rejected
    check_legacy_launches()

installer = subprocess.run(
    [str(python), "-I", "-B", str(installer_probe), "--installer-native"],
    cwd=root, env=dict(base_env, ROCR_VISIBLE_DEVICES="0,1", FIXTURE_BAD_COLLECTIVE="0"),
    capture_output=True, text=True, timeout=8,
)
assert installer.returncode == 1, installer
assert "fixture collective failure" in installer.stderr, installer
assert "fixture healthy rank diagnostic" not in installer.stderr, installer
assert [line for line in installer.stdout.splitlines() if line.startswith("RCCL_LOADED_PATH=")] == [
    f"RCCL_LOADED_PATH=0:{runtime_lib}",
    f"RCCL_LOADED_PATH=1:{runtime_lib}",
], installer

# Shorten only the test copy of the exact launcher. A direct-child kill/drain
# would hang until the helper's 20-second sleep ends; the group must be stopped.
def shorten_probe(source, destination):
    unmodified = source.read_text()
    budget = "budget = 45 if launch_gate else 300"
    assert unmodified.count(budget) == 1
    destination.write_text(unmodified.replace(budget, "budget = 1"))


def assert_helper_killed(pid_path):
    pid = pid_path.read_text()
    proc_stat = Path("/proc") / pid / "stat"
    # After SIGKILL a helper may briefly remain a zombie under container PID 1.
    for _ in range(20):
        try:
            state = proc_stat.read_text().rsplit(")", 1)[1].split()[0]
            if state == "Z":
                return
        except FileNotFoundError:
            return
        time.sleep(0.05)
    raise AssertionError(f"rank helper {pid} remained alive")


if sys.version_info >= (3, 11):
    short_launcher = root / "short deadline launcher"
    shorten_probe(ordinal_launcher, short_launcher)
    helper_pid_path = root / "helper pid"
    start = time.monotonic()
    run(short_launcher, error="timed out", FIXTURE_HELPER_PID=str(helper_pid_path))
    assert time.monotonic() - start < 5
    assert_helper_killed(helper_pid_path)

short_installer_probe = root / "short installer probe.py"
shorten_probe(installer_probe, short_installer_probe)
installer_helper_pid = root / "installer helper pid"
installer_command = [str(python), "-I", "-B", str(short_installer_probe), "--installer-native"]
installer_env = dict(base_env, ROCR_VISIBLE_DEVICES="0,1", FIXTURE_BAD_COLLECTIVE="0")
timed_out = subprocess.run(
    installer_command, cwd=root, env=dict(
        installer_env, FIXTURE_HELPER_RANK="1", FIXTURE_HELPER_PID=str(installer_helper_pid),
    ),
    capture_output=True, text=True, timeout=5,
)
assert timed_out.returncode == 124, timed_out
assert "fixture collective failure" in timed_out.stderr and "timed out" in timed_out.stderr, timed_out
assert_helper_killed(installer_helper_pid)
interrupted = subprocess.run(
    installer_command, cwd=root, env=dict(installer_env, FIXTURE_SIGNAL_RANK="1"),
    capture_output=True, text=True, timeout=5,
)
assert interrupted.returncode == 143, interrupted
assert "fixture collective failure" in interrupted.stderr and "terminated with -15" in interrupted.stderr, interrupted
