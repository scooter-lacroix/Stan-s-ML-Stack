"""Probe and install a single ONNX Runtime wheel without overlaying other providers."""

from email.parser import BytesParser
from hashlib import sha256
from importlib import metadata, util
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
from pip._vendor.packaging.version import Version

TARGETS = {"onnxruntime-migraphx", "onnxruntime-rocm"}
KNOWN_RUNTIME_NAMES = TARGETS | {"onnxruntime", "onnxruntime-gpu", "ort-nightly", "ort-nightly-gpu"}


def sha256_file(archive):
    """Hash a file in bounded chunks (compatible with Python 3.10)."""
    digest = sha256()
    for chunk in iter(lambda: archive.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def detect_distribution(target, expected):
    # Different distributions install the same import namespace. Do not
    # import it to infer its owner or assume pip's same-name uninstall is safe.
    owners = {
        canonicalize_name(name)
        for name in metadata.packages_distributions().get("onnxruntime", ())
    } | KNOWN_RUNTIME_NAMES
    candidates = [
        (canonicalize_name(dist.metadata["Name"]), dist)
        for dist in metadata.distributions()
        if dist.metadata["Name"] and canonicalize_name(dist.metadata["Name"]) in owners
    ]
    spec = util.find_spec("onnxruntime")
    if candidates:
        if len(candidates) == 1:
            name, dist = candidates[0]
            if name == target and (expected is None or Version(dist.version) == expected):
                origin = Path(spec.origin).resolve() if spec and spec.origin else None
                in_venv = origin is not None and origin.is_relative_to(Path(sys.prefix).resolve())
                owns_import = in_venv and any(
                    Path(dist.locate_file(file)).resolve() == origin
                    for file in dist.files or ()
                    if str(file).startswith("onnxruntime/")
                )
                if owns_import:
                    return dist
                raise SystemExit("Selected ONNX Runtime metadata does not own an import in the selected venv. Repair it explicitly or use a fresh managed environment.")
        conflicts = ", ".join(sorted(f"{name}=={dist.version}" for name, dist in candidates))
        wanted = f"{target}=={expected}" if expected else target
        raise SystemExit(f"Cannot install {wanted}: the selected environment has {conflicts} sharing the onnxruntime import. Nothing was removed. Use a separate managed environment or explicitly resolve the conflict in this one.")
    if spec is not None:
        raise SystemExit("Untracked onnxruntime import found in the selected environment. Use a fresh managed environment or resolve it explicitly before installing the AMD wheel.")
    return None


def detect(target, expected):
    dist = detect_distribution(target, expected)
    return dist.version if dist is not None else None


def wheel_origin(dist):
    try:
        document = json.loads(dist.read_text("direct_url.json") or "{}")
        url = document["url"]
        archive = document["archive_info"]
        digest = archive.get("hashes", {}).get("sha256")
        if not digest and archive.get("hash", "").startswith("sha256="):
            digest = archive["hash"].removeprefix("sha256=")
        if not url.startswith("file://") or not digest:
            return None
        return url, digest
    except (OSError, KeyError, TypeError, AttributeError, ValueError):
        return None


def record_digest(dist):
    try:
        record = dist.read_text("RECORD")
        prefix = Path(sys.prefix).resolve()
        if not record or not dist.files or not all(
            Path(dist.locate_file(file)).resolve().is_relative_to(prefix)
            for file in dist.files
        ):
            return None
        return sha256(record.encode("utf-8")).hexdigest()
    except OSError:
        return None


def matches_transaction(dist, token):
    return (
        Version(dist.version) == Version(token["version"])
        and canonicalize_name(dist.metadata["Name"]) == token["name"]
        and wheel_origin(dist) == (token["url"], token["archive_sha256"])
        and (digest := record_digest(dist)) is not None
        and token.get("record_sha256", digest) == digest
    )


def write_token(path, token):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(token), encoding="utf-8")
    pending.replace(path)


def rollback(target, token_path, guarded):
    if not token_path.is_file():
        return
    token = json.loads(token_path.read_text(encoding="utf-8"))
    dist = detect_distribution(target, None)
    if dist is None:
        return
    if not matches_transaction(dist, token):
        raise SystemExit("ONNX Runtime changed after staging; leaving the currently installed package untouched. Inspect the selected managed environment before retrying.")
    guarded["pip"]("uninstall", "--yes", target)
    if detect_distribution(target, None) is not None:
        raise SystemExit("ONNX Runtime rollback did not remove the transaction's package")
    print(f"Rolled back this transaction's {target}=={token['version']}")


def identity(target, expected, token_path=None):
    dist = detect_distribution(target, expected)
    if dist is None:
        raise SystemExit("Selected ONNX Runtime distribution disappeared before validation completed")
    token = json.loads(token_path.read_text(encoding="utf-8")) if token_path is not None and token_path.is_file() else None
    if token is not None and not matches_transaction(dist, token):
        raise SystemExit("ONNX Runtime changed after installation; no ownership can be recorded")
    origin = wheel_origin(dist)
    record = record_digest(dist)
    provenance = f"{origin[0]}#sha256={origin[1]}&record-sha256={record}" if origin and record else None
    return {"distribution": target, "version": dist.version, "provenance": provenance, "newly_installed": token is not None}


def verify_receipt(target, version, provenance):
    if not version or not provenance:
        raise SystemExit("ONNX Runtime receipt lacks exact version or wheel provenance")
    current = identity(target, Version(version))
    if current["version"] != version or current["provenance"] != provenance:
        raise SystemExit("ONNX Runtime receipt does not match the installed wheel provenance")
    return current


def uninstall_owned(target, version, provenance, guarded):
    # Deliberately recheck just before this one uninstall, rather than adding
    # ORT to a bulk pip command that could process unrelated packages first.
    verify_receipt(target, version, provenance)
    guarded["pip"]("uninstall", "--yes", target)
    if detect_distribution(target, None) is not None:
        raise SystemExit("ONNX Runtime remains installed after the ownership-checked uninstall")


def staged_wheel(directory, target, expected):
    wheels = sorted(directory.glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"Expected one staged {target} wheel in {directory}; found {len(wheels)}")
    wheel = wheels[0]
    name, version, _, tags = parse_wheel_filename(wheel.name)
    if name != target or (expected and expected != version) or not tags.intersection(sys_tags()):
        raise SystemExit(f"Staged ONNX Runtime wheel does not match the selected distribution, version or interpreter: {wheel.name}")
    with ZipFile(wheel) as archive:
        entries = [entry for entry in archive.namelist() if entry.endswith(".dist-info/METADATA")]
        if len(entries) != 1:
            raise SystemExit(f"Staged wheel has ambiguous ONNX Runtime metadata: {wheel.name}")
        info = BytesParser().parsebytes(archive.read(entries[0]))
    if canonicalize_name(info["Name"]) != name or Version(info["Version"]) != version:
        raise SystemExit(f"Staged wheel name and metadata disagree: {wheel.name}")
    requirements = []
    for spec in info.get_all("Requires-Dist", []):
        req = Requirement(spec)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        if req.url or canonicalize_name(req.name) in KNOWN_RUNTIME_NAMES:
            raise SystemExit(f"Unexpected ONNX Runtime wheel dependency: {req}")
        requirements.append(str(req))
    return wheel, version, requirements


def install(directory, target, expected, guarded, token_path):
    wheel, version, requirements = staged_wheel(directory, target, expected)
    if detect(target, version) is not None:
        return
    if requirements:
        # The shared resolver may add absent requirements, but cannot replace
        # any installed dependency (including central pins that already exist).
        guarded["provision"]("ONNX Runtime", requirements, {})
    if detect(target, version) is not None:
        return
    with wheel.open("rb") as archive:
        digest = sha256_file(archive)
    token = {"name": target, "version": str(version), "url": wheel.resolve().as_uri(), "archive_sha256": digest}
    # Save the unique intended artifact BEFORE pip, so a partial failed
    # installation can be inspected without ever deleting another variant.
    write_token(token_path, token)
    # Older pip omits the archive hash for a bare local path. The URL
    # fragment makes pip verify the digest and record it in direct_url.json.
    guarded["pip"]("install", "--no-index", "--no-deps", f"{token['url']}#sha256={digest}")
    dist = detect_distribution(target, version)
    if dist is None or not matches_transaction(dist, token):
        raise SystemExit("Unable to prove pip installed the selected ONNX Runtime artifact")
    token["record_sha256"] = record_digest(dist)
    write_token(token_path, token)


if __name__ == "__main__":
    mode, target, raw_version, shared = sys.argv[1:5]
    if target not in TARGETS:
        raise SystemExit(f"Unexpected ONNX Runtime distribution: {target}")
    version = Version(raw_version) if raw_version else None
    guarded = {"__name__": "guarded_component_python"}
    exec(compile(shared, "<component Python wheel guard>", "exec"), guarded)
    guarded["require_private_venv"]("ONNX Runtime")
    if mode == "identity":
        print(json.dumps(identity(target, version, Path(sys.argv[5]))))
    elif mode == "owned":
        print(json.dumps(verify_receipt(target, raw_version, sys.argv[5])))
    elif mode == "uninstall-owned":
        uninstall_owned(target, raw_version, sys.argv[5], guarded)
    elif mode == "rollback":
        rollback(target, Path(sys.argv[5]), guarded)
    elif mode == "probe":
        actual = detect(target, version)
        if actual is not None:
            print(actual)
    elif mode == "download":
        if detect(target, version) is None:
            with tempfile.TemporaryDirectory(prefix="rusty-onnx-wheel-") as stage:
                spec = f"{target}=={version}" if version else target
                guarded["pip"]("download", "--only-binary=:all:", "--no-deps", "--dest", stage, spec)
                install(Path(stage), target, version, guarded, Path(sys.argv[5]))
    elif mode == "built":
        if detect(target, version) is None:
            install(Path(sys.argv[6]), target, version, guarded, Path(sys.argv[5]))
    else:
        raise SystemExit(f"Unknown ONNX Runtime transaction action: {mode}")
