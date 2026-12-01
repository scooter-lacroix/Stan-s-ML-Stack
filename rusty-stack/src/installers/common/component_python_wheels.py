"""Stage and install a component's missing wheel dependencies without upgrading the venv."""

import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import unquote, urlsplit

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
from pip._vendor.packaging.version import Version


def require_private_venv(component):
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    if sys.prefix == sys.base_prefix or not cfg.is_file():
        raise SystemExit(f"{component} dependencies must be installed in a private virtualenv")
    for line in cfg.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() == "include-system-site-packages" and value.strip().lower() == "true":
            raise SystemExit(f"{component} refuses a virtualenv that inherits system Python packages")


# pip 23/24's vendored packaging does not support canonicalize_name(validate=).
def checked_name(raw_name):
    if not isinstance(raw_name, str) or re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", raw_name) is None:
        raise SystemExit(f"Invalid Python distribution name in wheel metadata: {raw_name!r}")
    return canonicalize_name(raw_name)


def installed_versions():
    versions = {}
    for dist in metadata.distributions():
        name = checked_name(dist.metadata["Name"])
        if name in versions:
            raise SystemExit(f"Duplicate installed metadata for {name}; resolve before provisioning")
        versions[name] = Version(dist.version)
    return versions


def pip(*args):
    # Do not inherit a target, a force-reinstall policy, or a user/system index
    # override. A real venv remains required independently of pip's policy.
    env = {key: value for key, value in os.environ.items() if not key.startswith("PIP_")}
    env["PIP_CONFIG_FILE"] = os.devnull
    subprocess.run(
        [sys.executable, "-I", "-m", "pip", "--isolated", args[0],
         "--no-input", "--disable-pip-version-check", "--no-cache-dir", *args[1:]],
        env=env, check=True,
    )


def wheel_plan(report, existing, component):
    plan = {}
    for entry in report["install"]:
        name = checked_name(entry["metadata"]["name"])
        version = Version(entry["metadata"]["version"])
        if name in existing or name in plan:
            raise SystemExit(f"{component} resolver would reinstall or change {name}; no packages were installed")
        if name in {"torch", "torchvision", "torchaudio", "triton", "triton-rocm", "pytorch-triton-rocm"} or name.startswith(("nvidia-", "cuda-")):
            raise SystemExit(f"{component} refuses to resolve GPU runtime dependency {name}; install the ROCm stack first")
        info = entry["download_info"]
        url = info["url"]
        parts = urlsplit(url)
        digest = info.get("archive_info", {}).get("hashes", {}).get("sha256", "")
        if (parts.scheme != "https" or not parts.netloc or parts.fragment
                or any(char.isspace() for char in url) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest)):
            raise SystemExit(f"{component} cannot stage {name}: resolver did not report a hashed HTTPS wheel")
        filename = unquote(parts.path.rsplit("/", 1)[-1])
        wheel_name, wheel_version, _, _ = parse_wheel_filename(filename)
        if (wheel_name, wheel_version) != (name, version):
            raise SystemExit(f"{component} cannot stage {name}: resolver wheel does not match its metadata")
        plan[name] = (version, f"{name} @ {url} --hash=sha256:{digest}")
    return plan


def provision(component, requirements, expected):
    existing = installed_versions()
    for name, version in expected.items():
        if existing.get(name) != version:
            raise SystemExit(f"{component} requires managed pin {name}=={version}; found {existing.get(name, 'missing')}. Provision the Rusty-managed PyTorch environment first.")

    with tempfile.TemporaryDirectory(prefix="rusty-component-python-") as directory:
        root = Path(directory)
        constraints = root / "installed.txt"
        constraints.write_text(
            "".join(f"{name}=={version}\n" for name, version in sorted(existing.items())),
            encoding="utf-8",
        )
        report = root / "plan.json"
        # Use installed metadata in the resolver: vendor-only ROCm wheels
        # already present do not need to be fetched from PyPI.
        pip("install", "--dry-run", "--report", str(report), "--only-binary=:all:",
            "--constraint", str(constraints), *requirements)
        plan = wheel_plan(json.loads(report.read_text(encoding="utf-8")), existing, component)
        if plan:
            downloads = root / "downloads.txt"
            downloads.write_text(
                "".join(f"{requirement}\n" for _, requirement in plan.values()),
                encoding="utf-8",
            )
            wheels = root / "wheels"
            wheels.mkdir()
            pip("download", "--no-index", "--no-deps", "--require-hashes",
                "--only-binary=:all:", "--dest", str(wheels), "--requirement", str(downloads))
            staged = {}
            paths = sorted(wheels.glob("*.whl"))
            for wheel in paths:
                name, version, _, _ = parse_wheel_filename(wheel.name)
                if name in staged:
                    raise SystemExit(f"Duplicate staged {component} wheel for {name}; no packages were installed")
                staged[name] = version
            if staged != {name: version for name, (version, _) in plan.items()}:
                raise SystemExit(f"Staged {component} wheels differ from the resolver plan; no packages were installed")
            if installed_versions() != existing:
                raise SystemExit(f"Python environment changed while staging {component}; retry without concurrent package managers")
            pip("install", "--no-index", "--no-deps", *map(str, paths))

    after = installed_versions()
    for name, version in existing.items():
        if after.get(name) != version:
            raise SystemExit(f"Existing distribution {name} changed during {component} dependency provisioning")
    for raw in requirements:
        req = Requirement(raw)
        name = canonicalize_name(req.name)
        if name not in after or not req.specifier.contains(after[name], prereleases=True):
            raise SystemExit(f"{component} dependency {req} is missing or incompatible in the selected environment")
    for name, (version, _) in plan.items():
        if after.get(name) != version:
            raise SystemExit(f"Staged {component} dependency {name}=={version} is missing after installation")


if __name__ == "__main__":
    component = sys.argv[1]
    require_private_venv(component)
    pins = [spec.split("==", 1) for spec in sys.argv[3:]]
    provision(component, json.loads(sys.argv[2]), {name: Version(version) for name, version in pins})
