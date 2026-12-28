#!/usr/bin/env python3
"""Archive Debian notices and exact source-version provenance for one AppImage."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from urllib.parse import quote

from appimage_elf import ENGINE_LAYERS, RUNTIME_LAYERS, run, sha256

PACKAGE = re.compile(r"[a-z0-9][a-z0-9+.-]+")
DOCS = Path("usr/share/doc")
COMMON = Path("usr/share/common-licenses")
# Include these even if the bundler omitted their copyright files. Add them
# to the manifest only when an ELF copy is actually attributed to them.
CORE_PACKAGES = {"libgtk-3-0t64", "libsoup-3.0-0"}
METADATA_FIELDS = ("package", "qualified_package", "architecture", "binary_version",
                   "source_package", "source_version")
README = """Rusty Stack Desktop AppImage: Debian third-party notices
This is an inventory for the AppImage SHA-256 named in manifest.json. It does
not cover every Rust crate, bundler component, or non-ELF asset. Unmatched ELF
objects (including the app and outer launcher) are listed rather than guessed.
For package notices also read the common Debian license texts in this archive.
Debian source-version links are lookup references, not a source distribution.
This archive does not declare an application license or certify compliance.
"""


def contained_file(path, root):
    """Materialize a regular file, never an escaping symlink or special file."""
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Not a regular file within {root}: {path}")
    return resolved


def installed_packages():
    fields = ("db:Status-Status", "Package", "binary:Package", "Architecture",
              "Version", "source:Package", "source:Version")
    fmt = "\\t".join("${" + field + "}" for field in fields) + "\\n"
    packages = {}
    for line in run("dpkg-query", "-W", "-f=" + fmt).splitlines():
        status, *values = line.split("\t")
        if status != "installed":
            continue
        metadata = dict(zip(METADATA_FIELDS, values, strict=True))
        name = metadata["package"]
        if (not all(values) or not PACKAGE.fullmatch(name) or
                not PACKAGE.fullmatch(metadata["source_package"])):
            raise ValueError(f"Incomplete Debian package metadata: {name}")
        if name in packages:
            raise ValueError(f"Ambiguous Debian package architecture: {name}")
        packages[name] = metadata
    return packages


def installed_files(package):
    return map(Path, run("dpkg-query", "-L", package).splitlines())


def build_id(path):
    match = re.search(r"\bBuild ID: ([0-9a-f]+)$", run("readelf", "-W", "-n", str(path)), re.MULTILINE)
    return match[1] if match else None


def remaining_elf_owners(root, filenames, candidates, packages, list_files):
    """Match relocated ELF basenames only with unique same-build GNU ID evidence."""
    by_name = defaultdict(set)
    names = {Path(file).name for file in filenames if not file.startswith("$")}
    for name in sorted(candidates):
        for path in list_files(packages[name]["qualified_package"]):
            if path.name in names and path.is_absolute() and path.is_file():
                by_name[path.name].add((name, path.resolve(strict=True)))

    owners = {}
    vendor_ids = {}
    for filename in sorted(filenames):
        choices = by_name.get(Path(filename).name)
        if not choices:
            continue
        identity = build_id(contained_file(root / filename, root))
        if not identity:
            continue
        matches = set()
        for name, vendor in sorted(choices):
            if vendor not in vendor_ids:
                vendor_ids[vendor] = build_id(vendor)
            if vendor_ids[vendor] == identity:
                matches.add(name)
        if len(matches) == 1:
            owners[filename] = matches.pop()
    return owners


def collect(appimage, appdir, abi, packages, builder_root, list_files):
    appdir = appdir.resolve(strict=True)
    appimage_sha = sha256(appimage)
    if abi.get("schema") != 1 or abi.get("appimage_sha256") != appimage_sha:
        raise ValueError("ABI receipt does not identify this AppImage")
    if (abi.get("source_security_suite") != "Debian trixie-security" or
            set(abi.get("engine", {})) != set(ENGINE_LAYERS)):
        raise ValueError("ABI receipt is missing the maintained Debian engine inventory")
    if set(abi.get("runtime_support", {})) != set(RUNTIME_LAYERS):
        raise ValueError("ABI receipt is missing the authenticated Debian runtime support inventory")

    docs = {p.parent.name: p for p in (appdir / DOCS).glob("*/copyright")}
    if any(not PACKAGE.fullmatch(name) for name in docs):
        raise ValueError("Unexpected AppImage copyright path")

    elf_files = {obj["file"] for obj in abi["objects"]}
    owners = {}
    covered = set()
    for field, expected, label in (("engine", ENGINE_LAYERS, "Engine"),
                                   ("runtime_support", RUNTIME_LAYERS, "Runtime support")):
        for soname, record in abi[field].items():
            package = expected[soname]
            if record.get("debian_package") != package:
                raise ValueError(f"{label} package does not match the ABI inventory: {soname}")
            version = record.get("debian_package_version")
            if (not version or packages.get(package, {}).get("binary_version") != version or
                    (field == "engine" and version != abi["engine_package_version"])):
                raise ValueError(f"The installed {label.lower()} changed after ABI audit: {package}")
            file = record["file"]
            payload = contained_file(appdir / file, appdir)
            resolved = payload.relative_to(appdir).as_posix()
            if resolved in covered or resolved not in elf_files or sha256(payload) != record["payload_sha256"]:
                raise ValueError(f"{label} payload does not match the ABI inventory: {file}")
            owners[file] = package
            covered.add(resolved)
    candidates = (docs.keys() | CORE_PACKAGES) & packages.keys()
    remaining = remaining_elf_owners(appdir, elf_files - covered, candidates, packages, list_files)
    owners.update(remaining)
    paths_by_package = defaultdict(list)
    for filename, package in sorted(owners.items()):
        paths_by_package[package].append(filename)

    files = {"README.txt": README.encode("utf-8")}
    metadata = []
    unmatched_notices = []
    builder_docs = (builder_root / DOCS).resolve(strict=True)
    for name in sorted(docs.keys() | paths_by_package.keys()):
        relative = (DOCS / name / "copyright").as_posix()
        bundled = contained_file(docs[name], appdir).read_bytes() if name in docs else None
        if name not in packages:
            files[relative] = bundled
            unmatched_notices.append(relative)
            continue

        data = contained_file(builder_docs / name / "copyright", builder_docs).read_bytes()
        if not data or (bundled is not None and data != bundled):
            raise ValueError(f"AppImage and Debian builder copyright do not agree: {name}")
        files[relative] = data
        info = packages[name]
        source = quote(info["source_package"], safe="")
        version = quote(info["source_version"], safe="")
        metadata.append({
            **info,
            "source_version_lookup": f"https://snapshot.debian.org/package/{source}/{version}/",
            "copyright_file": relative,
            "copyright_sha256": hashlib.sha256(data).hexdigest(),
            "known_elf_payload_paths": paths_by_package[name],
        })

    common_root = (builder_root / COMMON).resolve(strict=True)
    common = sorted(common_root.iterdir())
    if not common:
        raise ValueError("No Debian common-license texts found")
    for path in common:
        # Keep Debian's aliases as ordinary files in the portable sidecar.
        relative = COMMON / path.name
        text = contained_file(path, common_root).read_bytes()
        if contained_file(appdir / relative, appdir).read_bytes() != text:
            raise ValueError(f"AppImage and Debian builder common-license text do not agree: {path.name}")
        files[relative.as_posix()] = text

    manifest = {
        "schema": 1,
        "appimage": appimage.name,
        "appimage_sha256": appimage_sha,
        "packages": metadata,
        "unmatched_notice_paths": unmatched_notices,
        "unattributed_elf_objects": sorted(elf_files - covered - remaining.keys()),
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return files


def write_archive(output, files):
    with output.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w|", format=tarfile.USTAR_FORMAT) as archive:
            for name, data in sorted(files.items()):
                member = tarfile.TarInfo(name)
                member.size = len(data)
                member.mode = 0o644
                archive.addfile(member, io.BytesIO(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("appimage", type=Path)
    parser.add_argument("appdir", type=Path)
    parser.add_argument("abi_receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    abi = json.loads(args.abi_receipt.read_bytes())
    archive = collect(args.appimage, args.appdir, abi, installed_packages(), Path("/"), installed_files)
    write_archive(args.output, archive)
    print(f"Wrote {args.output} with {len(archive)} files for {abi['appimage_sha256']}")


if __name__ == "__main__":
    main()
