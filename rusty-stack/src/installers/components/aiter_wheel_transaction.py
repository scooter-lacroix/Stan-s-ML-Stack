"""Build AMD AITER away from the target venv and replace only a proven variant."""

from base64 import urlsafe_b64encode
import csv
from email.parser import BytesParser
from hashlib import new as hash_file, sha256
from importlib import metadata, util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import tempfile
try:
    import tomllib
except ImportError:  # Python 3.10 still supported by upstream AITER.
    from pip._vendor import tomli as tomllib
from zipfile import ZipFile

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
from pip._vendor.packaging.version import Version

TARGET = "amd-aiter"
TRITON = {"triton", "amd-triton", "triton-rocm", "pytorch-triton", "pytorch-triton-rocm"}
MODULES = ("aiter", "aiter_meta", "aiter_worker_limits")
MARKER = ".rusty-aiter-wheel.json"


def direct_origin(dist):
    try:
        doc = json.loads(dist.read_text("direct_url.json") or "{}")
        url = doc["url"]
        archive = doc["archive_info"]
        if (not isinstance(url, str) or not url.startswith("file:///")
                or "?" in url or "#" in url or any(char.isspace() for char in url)
                or not isinstance(archive, dict)):
            return None
        hashes = archive.get("hashes", {})
        if not isinstance(hashes, dict):
            return None
        legacy = None
        if "hash" in archive:
            raw = archive["hash"]
            if not isinstance(raw, str) or not re.fullmatch(r"sha256=[a-fA-F0-9]{64}", raw):
                return None
            legacy = raw.removeprefix("sha256=").lower()
        digest = hashes.get("sha256", legacy)
        if not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
            return None
        digest = digest.lower()
        if legacy is not None and legacy != digest:
            return None
        return url, digest
    except (KeyError, OSError, TypeError, ValueError):
        return None


def incumbent(repo, check_marker=True):
    root = Path(sys.prefix).resolve()
    names = set().union(*(metadata.packages_distributions().get(module, ()) for module in MODULES))
    related = {"aiter", TARGET} | {canonicalize_name(name) for name in names}
    found = [(canonicalize_name(d.metadata["Name"]), d) for d in metadata.distributions()
             if d.metadata["Name"] and canonicalize_name(d.metadata["Name"]) in related]
    present = {module: util.find_spec(module) for module in MODULES}
    if not found and not any(present.values()):
        return None
    if len(found) != 1 or found[0][0] != TARGET or not present["aiter"]:
        raise SystemExit("Untracked or conflicting AITER variant/import in the selected venv; nothing was replaced.")
    dist = found[0][1]
    record = dist.read_text("RECORD")
    owned = {Path(dist.locate_file(entry)).resolve() for entry in (dist.files or ())}
    for spec in present.values():
        if spec is not None and (not spec.origin or Path(spec.origin).resolve() not in owned):
            raise SystemExit("AITER imports are not owned by one distribution in this venv; nothing was replaced.")
    if not record or not owned or any(not path.is_relative_to(root) for path in owned):
        raise SystemExit("AITER install has no venv-local wheel RECORD; nothing was replaced.")
    if check_marker:
        marker = root / MARKER
        try:
            receipt = json.loads(marker.read_text(encoding="utf-8")) if not marker.is_symlink() else {}
        except (OSError, ValueError):
            receipt = {}
        origin = direct_origin(dist)
        if (not origin or receipt.get("repo") != repo or receipt.get("version") != dist.version
                or (receipt.get("url"), receipt.get("sha256")) != origin
                or receipt.get("record_sha256") != sha256(record.encode()).hexdigest()):
            raise SystemExit("Existing amd-aiter does not have matching Rusty source-wheel provenance; use a separate managed venv. Nothing was replaced.")
    return dist.version, direct_origin(dist), record


def inspect_wheel(wheel_dir, wanted):
    wheels = sorted(wheel_dir.glob("*.whl"))
    if len(wheels) != 1 or wheels[0].is_symlink():
        raise SystemExit("Expected exactly one freshly built regular AITER wheel; nothing was replaced.")
    wheel = wheels[0]
    name, version, _, tags = parse_wheel_filename(wheel.name)
    if name != TARGET or (wanted and version != Version(wanted)) or not tags.intersection(sys_tags()):
        raise SystemExit(f"AITER wheel name, version or interpreter ABI did not match: {wheel.name}; nothing was replaced.")
    with ZipFile(wheel) as archive:
        members = archive.namelist()
        entries = [entry for entry in members if entry.endswith(".dist-info/METADATA")]
        if len(entries) != 1 or "aiter/__init__.py" not in members:
            raise SystemExit("Fresh AITER wheel is missing its unique metadata or package payload.")
        info = BytesParser().parsebytes(archive.read(entries[0]))
    if canonicalize_name(info["Name"]) != name or Version(info["Version"]) != version:
        raise SystemExit("AITER wheel filename and internal metadata disagree.")
    python = info.get("Requires-Python")
    if python:
        from pip._vendor.packaging.specifiers import SpecifierSet
        if not SpecifierSet(python).contains(".".join(map(str, sys.version_info[:3]))):
            raise SystemExit("AITER wheel does not support the selected Python version.")
    return wheel, version, info.get_all("Requires-Dist", [])


def checked_requirements(raw):
    requirements = []
    for line in raw:
        req = Requirement(line)
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(req.name)
        if req.url or name in {TARGET, "aiter"} or name.startswith(("nvidia-", "cuda-")):
            raise SystemExit(f"Unexpected AITER dependency {req}; nothing was replaced.")
        requirements.append(str(req))
    return requirements


def stage_wheel(stage, checkout, shared):
    child = stage / "build-env"
    wheel_dir = stage / "wheels"
    wheel_dir.mkdir()
    prefix = Path(sys.prefix).resolve()
    sites = {Path(sysconfig.get_path(key)).resolve() for key in ("purelib", "platlib")}
    if any(not site.is_relative_to(prefix) for site in sites):
        raise SystemExit("AITER builder cannot bind a venv-local site-packages.")
    triton = {canonicalize_name(d.metadata["Name"]) for d in metadata.distributions()
              if d.metadata["Name"] and canonicalize_name(d.metadata["Name"]) in TRITON}
    if len(triton) != 1 or util.find_spec("triton") is None:
        raise SystemExit("AITER requires exactly one compatible ROCm Triton in the selected venv before building.")
    import torch
    if not torch.version.hip or torch.version.cuda:
        raise SystemExit("AITER source build requires ROCm PyTorch in the selected venv.")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "PYTHON", "SETUPTOOLS_SCM_"))}
    env["PATH"] = str(child / "bin") + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(child)
    env["PIP_CONFIG_FILE"] = os.devnull
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["AITER_USE_SYSTEM_TRITON"] = "1"
    env["AITER_TRITON_ONLY"] = "0"
    env["BUILD_TARGET"] = "rocm"
    for key, name in (("HOME", "home"), ("XDG_CACHE_HOME", "cache"),
                      ("AITER_JIT_DIR", "jit"), ("TMPDIR", "tmp"),
                      ("TORCH_EXTENSIONS_DIR", "extensions"), ("TRITON_CACHE_DIR", "triton-cache")):
        folder = stage / name
        folder.mkdir()
        env[key] = str(folder)
    subprocess.run([sys.executable, "-I", "-B", "-m", "venv", "--without-pip", str(child)],
                   env=env, check=True)
    build_python = child / "bin/python"
    for binary in ("pip", "pip3", f"pip{sys.version_info.major}.{sys.version_info.minor}", "uv"):
        shim = child / "bin" / binary
        shim.write_text("#!/bin/sh\nprintf 'AITER build refuses an unscoped package-manager command\\n' >&2\nexit 1\n",
                        encoding="utf-8")
        shim.chmod(0o755)
    purelib = Path(subprocess.check_output(
        [str(build_python), "-I", "-B", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        env=env, text=True).strip()).resolve()
    if not purelib.is_relative_to(child.resolve()):
        raise SystemExit("AITER build interpreter is not isolated from the selected venv.")
    # An overlay lets the native builder import the selected Torch/Triton ABI.
    # The pip install/uninstall scheme belongs to the private child, never the
    # target; externally located distributions are non-local to that pip.
    if any("\n" in str(site) for site in sites):
        raise SystemExit("Unsupported newline in AITER target environment path.")
    (purelib / "rusty-selected-build-inputs.pth").write_text(
        "".join(f"{site}\n" for site in sorted(sites)), encoding="utf-8")
    with (checkout / "pyproject.toml").open("rb") as project:
        requires = tomllib.load(project)["build-system"]["requires"]
    requirements = checked_requirements([*requires, "setuptools-scm", "vcs-versioning"])
    subprocess.run([str(build_python), "-I", "-B", "-c", shared, "AITER build",
                    json.dumps(requirements)], env=env, check=True)
    env["PIP_NO_INDEX"] = "1"
    subprocess.run([str(build_python), "-I", "-B", "-m", "pip", "--isolated",
                    "wheel", "--no-build-isolation", "--no-index", "--no-deps",
                    "--no-cache-dir", "--wheel-dir", str(wheel_dir), "."],
                   cwd=checkout, env=env, check=True)
    return wheel_dir, build_python, env


RUNTIME_PROBE = r"""
from importlib import metadata, util
from pathlib import Path
import sys
import sysconfig

root, dependency_root, version = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if Path(sys.prefix).resolve() != root:
    raise SystemExit("AITER runtime probe did not run in the intended venv")
sites = {Path(sysconfig.get_path(key)).resolve() for key in ("purelib", "platlib")}
dists = [dist for dist in metadata.distributions(path=list(map(str, sites)))
         if (dist.metadata["Name"] or "").lower().replace("_", "-") == "amd-aiter"]
spec = util.find_spec("aiter")
if len(dists) != 1 or dists[0].version != version or not spec or not spec.origin:
    raise SystemExit("AITER runtime probe could not resolve the expected local package version")
origin = Path(spec.origin).resolve()
record = {Path(dists[0].locate_file(entry)).resolve() for entry in dists[0].files or ()}
if not origin.is_relative_to(root) or origin not in record:
    raise SystemExit("AITER runtime probe resolved an external AITER import")
for module in ("torch", "triton"):
    dep = util.find_spec(module)
    if not dep or not dep.origin or not Path(dep.origin).resolve().is_relative_to(dependency_root):
        raise SystemExit(f"AITER runtime probe resolved {module} outside the selected toolchain venv")

import torch
from triton.runtime import driver
if not torch.version.hip or torch.version.cuda or not torch.cuda.is_available():
    raise SystemExit("AITER requires working AMD ROCm PyTorch on a visible GPU")
target = driver.active.get_current_target()
if target.backend != "hip" or not str(target.arch).startswith("gfx"):
    raise SystemExit(f"AITER requires Triton's AMD HIP backend; got {target}")

import aiter
if Path(aiter.__file__).resolve() != origin:
    raise SystemExit("AITER switched to an unexpected import at runtime")
# AMD's reference RMSNorm test exercises a real AITER kernel against Torch.
x = torch.arange(256, device="cuda", dtype=torch.float32).remainder(9).add(1).reshape(2, 128).half()
w = torch.linspace(0.5, 1.5, 128, device="cuda", dtype=torch.float16)
got = aiter.rms_norm(x, w, 1e-5)
want = torch.nn.functional.rms_norm(x, (128,), w, 1e-5)
torch.cuda.synchronize()
torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3)
print(f"Verified amd-aiter=={version} ROCm RMSNorm with Triton HIP target {target.arch}")
"""


def check_runtime(python, venv, dependency_root, version, stage, env=None):
    env = dict(os.environ if env is None else env)
    env["VIRTUAL_ENV"] = str(venv)
    env["AITER_TRITON_ONLY"] = "0"
    for key, name in (("AITER_JIT_DIR", "jit"), ("TRITON_CACHE_DIR", "triton"),
                      ("TORCH_EXTENSIONS_DIR", "extensions"), ("XDG_CACHE_HOME", "cache")):
        folder = stage / (("target-probe-" if venv == dependency_root else "stage-probe-") + name)
        folder.mkdir(exist_ok=True)
        env[key] = str(folder)
    subprocess.run([str(python), "-I", "-B", "-c", RUNTIME_PROBE, str(venv),
                    str(dependency_root), str(version)], env=env, check=True, timeout=900)


def preflight(stage, repo, expected, force):
    previous = incumbent(repo)
    if previous is None:
        return
    if (expected and Version(previous[0]) != Version(expected)) or (force and not expected):
        raise SystemExit("No verified rollback wheel for an in-place AITER change; use a fresh managed venv. Existing AITER was not replaced.")
    root = Path(sys.prefix).resolve()
    check_runtime(sys.executable, root, root, previous[0], stage)
    if incumbent(repo) != previous:
        raise SystemExit("AITER changed during verification; refusing to reuse unverified contents.")
    (stage / "reuse").touch()
    print(f"Reusing verified owned amd-aiter=={previous[0]}; no in-place replacement was attempted.")


def archive_digest(wheel):
    digest = sha256()
    with wheel.open("rb") as archive:
        for block in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def installed_artifact_matches(installed, version, origin):
    return installed is not None and Version(installed[0]) == version and installed[1] == origin


def remove_failed_fresh_install(repo, version, origin, guarded):
    try:
        current = incumbent(repo, check_marker=False)
        if current is None:
            return
        if not installed_artifact_matches(current, version, origin):
            raise ValueError("unmatched artifact")
        guarded["pip"]("uninstall", "--yes", TARGET)
        if incumbent(repo, check_marker=False) is not None:
            raise ValueError("AITER remains present after cleanup")
        print("Removed only this failed fresh AITER artifact.")
    except (Exception, SystemExit) as error:
        print(f"Could not prove or remove the failed AITER artifact ({error}); no broader cleanup was attempted. Inspect this venv before retrying.", file=sys.stderr)


def install(stage, checkout, repo, expected, force, shared, guarded):
    if incumbent(repo) is not None:
        raise SystemExit("Existing AITER is never replaced in place. Use a fresh managed venv.")
    wheel_dir, build_python, build_env = stage_wheel(stage, checkout, shared)
    wheel, version, raw_requirements = inspect_wheel(wheel_dir, expected)
    requirements = checked_requirements(raw_requirements)
    child = build_python.parent.parent.resolve()
    selected = Path(sys.prefix).resolve()
    probe_env = dict(build_env)
    # This resolver may only add dependencies to the disposable child. Do not
    # inherit the offline flags used when building the already-fetched source.
    probe_env.pop("PIP_NO_INDEX", None)
    if requirements:
        subprocess.run([str(build_python), "-I", "-B", "-c", shared, "AITER staged runtime",
                        json.dumps(requirements)], env=probe_env, check=True)
    digest = archive_digest(wheel)
    origin = (wheel.as_uri(), digest)
    wheel_uri = f"{wheel.as_uri()}#sha256={digest}"
    subprocess.run([str(build_python), "-I", "-B", "-m", "pip", "--isolated",
                    "install", "--no-index", "--no-deps", wheel_uri],
                   env=build_env, check=True)
    check_runtime(build_python, child, selected, version, stage, env=build_env)
    if incumbent(repo) is not None or archive_digest(wheel) != digest:
        raise SystemExit("AITER target or staged wheel changed; no install was attempted.")
    # Only after the private wheel worked may compatible missing dependencies
    # be added to the target. The guard never replaces a selected package.
    if requirements:
        guarded["provision"]("AITER runtime", requirements, {})
    if incumbent(repo) is not None:
        raise SystemExit("AITER target changed before installation; no install was attempted.")
    try:
        guarded["pip"]("install", "--no-index", "--no-deps", wheel_uri)
        installed = incumbent(repo, check_marker=False)
        if not installed_artifact_matches(installed, version, origin):
            raise SystemExit("Installed AITER wheel identity did not match the staged artifact.")
        check_runtime(sys.executable, selected, selected, version, stage)
        if incumbent(repo, check_marker=False) != installed:
            raise SystemExit("AITER changed during its selected-environment verification.")
        # Provenance only describes a freshly installed, function-tested wheel.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=sys.prefix, delete=False) as target:
            pending = Path(target.name)
            json.dump({"repo": repo, "version": installed[0], "url": wheel.as_uri(), "sha256": digest,
                       "record_sha256": sha256(installed[2].encode()).hexdigest()}, target)
        try:
            pending.replace(Path(sys.prefix) / MARKER)
        finally:
            pending.unlink(missing_ok=True)
    except (Exception, SystemExit):
        remove_failed_fresh_install(repo, version, origin, guarded)
        raise


def owned_identity(repo):
    current = incumbent(repo)
    if current is None:
        raise SystemExit("No Rusty-owned AITER in the selected environment.")
    version, origin, record = current
    return {"version": version, "provenance": f"{origin[0]}#sha256={origin[1]}&record-sha256={sha256(record.encode()).hexdigest()}"}


def verify_record_files():
    dist = metadata.distribution(TARGET)
    record = dist.read_text("RECORD")
    seen_payload = False
    for path, recorded_hash, _ in csv.reader(io.StringIO(record or "")):
        file = Path(dist.locate_file(path))
        if not file.resolve().is_relative_to(Path(sys.prefix).resolve()) or file.is_symlink():
            raise SystemExit("An AITER RECORD path escapes the selected venv.")
        if not recorded_hash:
            if file.suffix == ".pyc" or path.endswith(".dist-info/RECORD"):
                continue
            raise SystemExit(f"Unhashed installed AITER payload {path}; preserving it.")
        algorithm, separator, expected = recorded_hash.partition("=")
        if not separator or algorithm not in {"sha256", "sha384", "sha512"}:
            raise SystemExit(f"Unsupported AITER RECORD hash for {path}; preserving it.")
        digest = hash_file(algorithm)
        with file.open("rb") as payload:
            for block in iter(lambda: payload.read(1024 * 1024), b""):
                digest.update(block)
        if urlsafe_b64encode(digest.digest()).decode().rstrip("=") != expected:
            raise SystemExit(f"Installed AITER payload {path} differs from its RECORD; preserving it.")
        seen_payload |= path == "aiter/__init__.py"
    if not seen_payload:
        raise SystemExit("Installed AITER import lacks a verified RECORD hash; preserving it.")


def uninstall_owned(repo, expected, provenance, guarded):
    if owned_identity(repo) != {"version": expected, "provenance": provenance}:
        raise SystemExit("AITER registry receipt does not match current wheel ownership; preserving AITER.")
    verify_record_files()
    if owned_identity(repo) != {"version": expected, "provenance": provenance}:
        raise SystemExit("AITER changed before removal; preserving AITER.")
    guarded["pip"]("uninstall", "--yes", TARGET)
    if incumbent(repo, check_marker=False) is not None:
        raise SystemExit("AITER remains installed after its ownership-checked uninstall.")
    (Path(sys.prefix) / MARKER).unlink(missing_ok=True)


if __name__ == "__main__":
    mode, raw_stage, repo, expected, force, shared, *extra = sys.argv[1:]
    namespace = {"__name__": "_aiter_guard"}
    exec(compile(shared, "<component Python wheel guard>", "exec"), namespace)
    namespace["require_private_venv"]("AITER")
    if expected:
        Version(expected)
        if not re.fullmatch(r"[0-9A-Za-z.+!_-]+", expected):
            raise SystemExit("AITER exact update target is not compatible with upstream Git tag selection.")
    if mode == "preflight":
        preflight(Path(raw_stage).resolve(), repo, expected, force == "1")
    elif mode == "install":
        stage = Path(raw_stage).resolve()
        install(stage, stage / "source", repo, expected, force == "1", shared, namespace)
    elif mode == "identity":
        print(json.dumps(owned_identity(repo)))
    elif mode == "uninstall-owned":
        uninstall_owned(repo, expected, extra[0], namespace)
