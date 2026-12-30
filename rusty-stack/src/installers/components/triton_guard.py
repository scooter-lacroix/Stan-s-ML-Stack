"""Read-only Triton ownership and wheel validation in one selected venv."""
import contextlib
from email.parser import BytesParser
import hashlib
from importlib import metadata, util
import json
import os
import re
import subprocess
from pathlib import Path
import sys
from zipfile import ZipFile

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.specifiers import SpecifierSet
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
from pip._vendor.packaging.version import Version

ALIASES = {"triton", "triton-rocm", "triton-nightly", "pytorch-triton",
           "pytorch-triton-rocm", "pytorch-triton-xpu"}


def abort(message):
    raise SystemExit(message)


def checked_name(value):
    if not isinstance(value, str) or not re.fullmatch(
            r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", value, flags=re.ASCII):
        abort("Invalid distribution name in Triton inventory")
    return canonicalize_name(value)


def active_requirements(headers, all_extras=True):
    # Extras are not persisted for installed distributions. Check every
    # possibly activated extra instead of overlooking an ABI pin behind one.
    extras = [""] + ((headers.get_all("Provides-Extra") or []) if all_extras else [])
    for raw in headers.get_all("Requires-Dist") or []:
        req = Requirement(raw)
        if not req.marker or any(req.marker.evaluate({"extra": extra}) for extra in extras):
            yield req


def has_triton_files(dist):
    top_level = (dist.read_text("top_level.txt") or "").splitlines()
    return "triton" in top_level or any(
        entry.parts[:1] == ("triton",) for entry in dist.files or ())


def inventory():
    dists = {}
    pins = []
    providers = {}
    for dist in metadata.distributions():
        name = checked_name(dist.metadata["Name"])
        if name in dists:
            abort(f"Duplicate metadata for {name}; refusing to change Triton")
        dists[name] = dist
        if name in ALIASES or has_triton_files(dist):
            if name not in ALIASES:
                abort(f"Unknown distribution {name} owns triton; refusing to replace it")
            providers[name] = dist
        for req in active_requirements(dist.metadata):
            if canonicalize_name(req.name) in ALIASES:
                pins.append((name, req))
    if len(providers) > 1:
        abort(f"Ambiguous installed Triton providers ({', '.join(sorted(providers))}); no packages were changed")
    snapshot = sorted((name, dist.version, sorted(dist.requires or []))
                      for name, dist in dists.items())
    digest = hashlib.sha256(json.dumps(snapshot).encode()).hexdigest()
    return dists, pins, providers, digest


def matches(req, name, version):
    return (not req.url and canonicalize_name(req.name) == name
            and req.specifier.contains(version, prereleases=True))


def check_reverse(pins, name, version):
    for owner, req in pins:
        if not matches(req, name, version):
            abort(f"{owner} requires {req}; independent Triton {name}=={version} is incompatible. "
                  "Install or repair the matching ROCm PyTorch/Triton set; no packages were changed.")


def bound_target(target):
    if not target:
        return SpecifierSet()
    return SpecifierSet("==" + str(Version(target)))


def installed_provider_works(providers):
    spec = util.find_spec("triton")
    if spec is None:
        return False
    if not providers or not spec.origin:
        abort("Triton imports from an unowned location; refusing to replace it")
    dist = next(iter(providers.values()))
    origin = Path(spec.origin).resolve()
    if not any(Path(dist.locate_file(entry)).resolve() == origin for entry in dist.files or ()):
        abort("The importable Triton module is not owned by its installed distribution; no packages were changed")
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import triton
            return callable(getattr(triton, "jit", None)) and util.find_spec("triton.backends.amd") is not None
    except Exception:
        return False


def preflight(target):
    dists, pins, providers, digest = inventory()
    requested = bound_target(target)
    if providers:
        name, provider = next(iter(providers.items()))
        version = Version(provider.version)
        # Validate the existing distribution against every declared alias/ABI
        # pin, not triton.__version__ or a truncated release string.
        check_reverse(pins, name, version)
        # Force is not permission to replace a working vendor wheel with an
        # unproven source build or to delete another distribution's files.
        if requested.contains(version, prereleases=True) and installed_provider_works(providers):
            return "reuse " + digest
    else:
        installed_provider_works(providers)  # reject an unowned import
    if pins or "torch" in dists:
        bound = ", ".join(f"{name}: {req}" for name, req in pins) or "Torch does not declare a provable standalone Triton ABI"
        abort(f"{bound}. Requested Triton cannot be independently installed safely. "
              "Install or repair the corresponding ROCm PyTorch/Triton wheel set; no packages were changed.")
    if providers:
        abort("An existing Triton distribution will not be replaced by an unproven standalone source wheel; "
              "install the supported matching ROCm wheel set in a separate managed environment")
    return "stage " + digest


def validate_wheel(wheel, target, previous):
    dists, pins, providers, digest = inventory()
    if digest != previous or providers or pins or "torch" in dists:
        abort("Python ownership or reverse dependencies changed during staging; refusing to install Triton")
    name, version, _, tags = parse_wheel_filename(wheel.name)
    if name != "triton":
        abort(f"Unexpected wheel distribution {name}; refusing to overwrite another Triton provider")
    if not bound_target(target).contains(version, prereleases=True):
        abort(f"No staged wheel matches explicitly requested Triton {target}: built {version}; no packages were changed")
    if not set(tags).intersection(sys_tags()):
        abort("Staged Triton wheel does not match the selected interpreter/platform")
    with ZipFile(wheel) as archive:
        members = archive.namelist()
        metadata_paths = [path for path in members if path.endswith(".dist-info/METADATA")]
        if len(metadata_paths) != 1 or "triton/__init__.py" not in members or not any(
                path.startswith("triton/backends/amd/") for path in members):
            abort("Staged Triton wheel does not contain a complete AMD backend")
        headers = BytesParser().parsebytes(archive.read(metadata_paths[0]))
        if checked_name(headers["Name"]) != name or Version(headers["Version"]) != version:
            abort("Staged Triton wheel filename and metadata disagree")
        for req in active_requirements(headers, all_extras=False):
            dependency = dists.get(canonicalize_name(req.name))
            if dependency is None or not matches(req, canonicalize_name(req.name), Version(dependency.version)):
                abort(f"Staged Triton requires {req}, not satisfied in the selected venv; no packages were changed")
    print("wheel accepted")


def rollback(wheel):
    _, _, providers, _ = inventory()
    if not providers:
        print("absent")
        return
    provider = providers.get("triton")
    name, version, _, _ = parse_wheel_filename(wheel.name)
    if provider is None or name != "triton" or Version(provider.version) != version:
        abort("Installed Triton identity changed; refusing rollback")
    try:
        receipt = json.loads(provider.read_text("direct_url.json") or "")
        archive = receipt["archive_info"]
        digest = hashlib.sha256()
        with wheel.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        recorded = archive.get("hashes", {}).get("sha256") or archive.get("hash", "").removeprefix("sha256=")
        if receipt["url"] != wheel.resolve().as_uri() or recorded != digest.hexdigest():
            abort("Installed Triton provenance changed; refusing rollback")
    except (OSError, ValueError, KeyError, TypeError):
        abort("Missing or malformed Triton provenance; refusing rollback")
    child_env = {key: value for key, value in os.environ.items() if not key.startswith("PIP_")}
    child_env["PIP_CONFIG_FILE"] = os.devnull
    subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "--require-virtualenv",
                    "uninstall", "-y", "triton"], env=child_env, check=True, stdout=sys.stderr)
    print("rolled back")


if __name__ == "__main__":
    config = Path(sys.prefix) / "pyvenv.cfg"
    if sys.prefix == sys.base_prefix or not config.is_file() or any(
            key.strip().lower() == "include-system-site-packages" and val.strip().lower() == "true"
            for key, _, val in (line.partition("=") for line in config.read_text().splitlines())):
        abort("Triton requires the exact private virtualenv selected for installation")
    phase = sys.argv[1]
    if phase == "check":
        print(preflight(sys.argv[2]))
    elif phase == "wheel":
        validate_wheel(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif phase == "rollback":
        rollback(Path(sys.argv[2]))
    else:
        abort("Unknown Triton validation stage")
