#!/usr/bin/env python3
"""Read-only audit of the x86-64 AppImage launcher and complete ELF payload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from appimage_linkage import GPG_PROVIDER, GLES_FRONTEND, bundled_gpg_symbols

ENGINE_LAYERS = {
    "libwebkit2gtk-4.1.so.0": "libwebkit2gtk-4.1-0",
    "libjavascriptcoregtk-4.1.so.0": "libjavascriptcoregtk-4.1-0",
    "WebKitWebProcess": "libwebkit2gtk-4.1-0",
    "WebKitGPUProcess": "libwebkit2gtk-4.1-0",
    "WebKitNetworkProcess": "libwebkit2gtk-4.1-0",
    "libwebkit2gtkinjectedbundle.so": "libwebkit2gtk-4.1-0",
}
RUNTIME_LAYERS = {
    GPG_PROVIDER: "libgpg-error0",
    GLES_FRONTEND: "libgles2",
}
MAPPED_LIBRARIES = {"libwebkit2gtk-4.1.so.0", "libjavascriptcoregtk-4.1.so.0"}
WEBKIT_ENGINE = "libwebkit2gtk-4.1.so.0"
VENDOR_WEBKIT_HELPER_DIR = "usr/lib/x86_64-linux-gnu/webkit2gtk-4.1"
BUNDLED_WEBKIT_HELPER_DIR = "webkit-processes"

SECTION = re.compile(r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+[a-f0-9]+\s+([a-f0-9]+)\s+([a-f0-9]+)")
SYSTEM_LOADER = re.compile(r"(?:libc\.so\.6|ld-linux-x86-64\.so\.2|libm\.so\.6|libpthread\.so\.0|librt\.so\.1|libdl\.so\.2)")


def run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=30,
                          env={**os.environ, "LC_ALL": "C"}).stdout


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_elf(path):
    return run("readelf", "-W", "-h", "-l", "-n", "-d", "-V", "-S", str(path))


def canonical_relative(file, root):
    return file.resolve(strict=True).relative_to(root).as_posix()


def needed_symbols(elf):
    versions = {}
    provider = None
    active = False
    for line in elf.splitlines():
        if line.startswith("Version "):
            active = line.startswith("Version needs section ")
            provider = None
        if not active:
            continue
        file_match = re.search(r"\bFile: (\S+)", line)
        if file_match:
            provider = file_match[1]
            versions.setdefault(provider, set())
        symbol = re.search(r"\bName: (\S+)", line)
        if provider and symbol:
            versions[provider].add(symbol[1])
    return {k: sorted(v) for k, v in sorted(versions.items())}


def declared_isa_levels(elf):
    levels = []
    for note in re.findall(r"x86 ISA needed: ([^\n]+)", elf):
        for level in note.split(","):
            level = level.strip()
            if level == "x86-64-baseline":
                levels.append(1)
            elif re.fullmatch(r"x86-64-v[2-4]", level):
                levels.append(int(level[-1]))
            else:
                raise ValueError(f"Unknown mandatory x86 ISA property: {level}")
    return levels


def describe(path, label, elf):
    if not (re.search(r"Class:\s+ELF64\b", elf) and
            re.search(r"Machine:\s+Advanced Micro Devices X86-64\b", elf)):
        raise ValueError(f"{label} is not an ELF64 x86-64 payload")
    needed = sorted(set(re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", elf)))
    interpreter = re.search(r"Requesting program interpreter: ([^\]]+)", elf)
    if interpreter and interpreter[1] != "/lib64/ld-linux-x86-64.so.2":
        raise ValueError(f"{label} has an unexpected native ELF interpreter: {interpreter[1]}")
    return {
        "file": label,
        "size_bytes": path.stat().st_size,
        "interpreter": interpreter[1] if interpreter else None,
        "needed": needed,
        "symbol_versions": needed_symbols(elf),
        "gnu_x86_isa_needed": max(declared_isa_levels(elf), default=None),
    }


def relocate_webkit_rodata(data):
    """Relocate the exact release helper directory, not any system mount path."""
    original = ("/" + VENDOR_WEBKIT_HELPER_DIR).encode() + b"\0"
    resource = ("./" + BUNDLED_WEBKIT_HELPER_DIR).encode() + b"\0"
    if data.count(original) != 1 or resource in data or len(resource) > len(original):
        raise ValueError("Unexpected authenticated Debian helper-directory ELF layout")
    expected_hosts = (b"/usr/bin/bwrap\0", b"/usr/bin/xdg-dbus-proxy\0",
                      b"/usr/share\0", b"/usr/lib\0")
    if not all(value in data for value in expected_hosts):
        raise ValueError("Missing original host helper or bind paths in Debian WebKit")
    return data.replace(original, resource.ljust(len(original), b"\0"), 1)


def section_location(elf, section):
    for line in elf.splitlines():
        match = SECTION.match(line)
        if match and match[1] == section:
            return tuple(int(value, 16) for value in match.groups()[1:])
    raise ValueError(f"Missing required ELF section: {section}")


def secure_vendor_copy(bundle_file, bundled_elf, vendor_path):
    def fingerprint(path, elf, relocate):
        sections = {}
        with path.open("rb") as stream:
            for line in elf.splitlines():
                match = SECTION.match(line)
                if not match or match[1] not in {".text", ".rodata"}:
                    continue
                offset, size = (int(value, 16) for value in match.groups()[1:])
                if not size or offset + size > path.stat().st_size:
                    raise ValueError(f"Bad immutable section in {path}")
                digest = hashlib.sha256()
                stream.seek(offset)
                if relocate and match[1] == ".rodata":
                    # Confinement requires original host bind/executable
                    # paths. Match only the one declared package relocation.
                    data = stream.read(size)
                    if len(data) != size:
                        raise ValueError(f"Truncated section in {path}")
                    digest.update(relocate_webkit_rodata(data))
                    sections[match[1]] = digest.hexdigest()
                    continue
                remaining = size
                while remaining:
                    block = stream.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise ValueError(f"Truncated section in {path}")
                    digest.update(block)
                    remaining -= len(block)
                sections[match[1]] = digest.hexdigest()
        build_id = re.search(r"Build ID: ([0-9a-f]+)", elf)
        if not build_id or ".text" not in sections:
            raise ValueError(f"Missing Debian GNU build ID or immutable code/data sections: {path}")
        return {"gnu_build_id": build_id[1], "section_sha256": sections}

    relocate = bundle_file.name == WEBKIT_ENGINE
    original = fingerprint(vendor_path, read_elf(vendor_path), relocate)
    if fingerprint(bundle_file, bundled_elf, False) != original:
        raise ValueError(f"AppImage {bundle_file.name} does not match the authenticated Debian engine")
    return {**original, "debian_input": str(vendor_path),
            "debian_input_sha256": sha256(vendor_path),
            "section_normalization": "Isolated AppDir helper-directory literal in vendor .rodata" if relocate else None,
            "payload_sha256": sha256(bundle_file)}


def number_floor(records, prefix):
    matches = []
    for obj in records:
        for symbols in obj["symbol_versions"].values():
            for token in symbols:
                if re.fullmatch(re.escape(prefix) + r"(?:\d+\.)+\d+", token):
                    matches.append((tuple(map(int, token.removeprefix(prefix).split("."))), obj["file"]))
    if not matches:
        return None
    highest = max(version for version, _ in matches)
    return {"version": ".".join(map(str, highest)),
            "files": sorted({file for version, file in matches if highest == version})}


def package_file_identity(name, package):
    package_version = run("dpkg-query", "-W", "-f=${Version}", package)
    candidates = [Path(line) for line in run("dpkg-query", "-L", package).splitlines()
                  if Path(line).name == name]
    if len(candidates) != 1:
        raise ValueError(f"Unexpected file inventory in Debian {package}: {name}")
    path = candidates[0].resolve(strict=True)
    return package_version, path


def verify_runtime_archive_file(package, file):
    # This checks the same individual payload bytes against apt/dpkg's
    # authenticated installed archive metadata; other slim-base files are
    # irrelevant to these explicit provider copies.
    entries = [line.split(maxsplit=1) for line in run(
        "dpkg-query", "--control-show", package, "md5sums").splitlines()]
    expected = [digest for digest, path in entries if path == str(file).lstrip("/")]
    if len(expected) != 1:
        raise ValueError(f"Missing authenticated Debian payload record: {file}")
    with file.open("rb") as stream:
        actual = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    if expected[0] != actual:
        raise ValueError(f"Installed runtime file differs from the authenticated Debian package: {file}")


def vendor_inputs(receipt):
    text = receipt.read_text()
    versions = re.findall(r"^verified_debian_security_webkit=(\S+)$", text, re.MULTILINE)
    if len(versions) != 1:
        raise ValueError("Missing unambiguous authenticated Debian WebKit provenance")
    version = versions[0]
    files = {}
    for name, pkg in (ENGINE_LAYERS | RUNTIME_LAYERS).items():
        installed_version, path = package_file_identity(name, pkg)
        if name in ENGINE_LAYERS and installed_version != version:
            raise ValueError(f"{pkg} changed after security-suite installation")
        if name in RUNTIME_LAYERS:
            verify_runtime_archive_file(pkg, path)
        files[name] = (pkg, installed_version, path)
    return version, files


def audit(bundle, root, vendor_receipt):
    root = root.resolve(strict=True)
    version, inputs = vendor_inputs(vendor_receipt)
    copies = {}
    records = [describe(bundle, "$AppImage launcher", read_elf(bundle))]
    canonical = set()
    aliases = {}
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            relative = canonical_relative(file, root)
            target = root / relative
            # Audit symlinked library aliases as well as their on-disk objects.
            if file.name in inputs:
                if file.name in copies:
                    raise ValueError(f"Duplicate Debian engine payload {file.name}")
                copies[file.name] = (target, file.relative_to(root).as_posix())
            aliases[file.relative_to(root).as_posix()] = relative
        elif file.is_file():
            target = file
            if file.name in inputs:
                if file.name in copies:
                    raise ValueError(f"Duplicate Debian engine payload {file.name}")
                copies[file.name] = (file, file.relative_to(root).as_posix())
        else:
            continue
        if SYSTEM_LOADER.fullmatch(file.name):
            raise ValueError(f"AppImage must use the host's matching glibc loader/libc: {file}")
        if target in canonical or not target.is_file():
            continue
        canonical.add(target)
        with target.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                continue
        records.append(describe(target, target.relative_to(root).as_posix(), read_elf(target)))
    if set(copies) != set(inputs):
        raise ValueError(f"Missing patched Debian files in AppImage: {sorted(inputs.keys() - copies.keys())}")
    layer = {}
    for name, (file, label) in copies.items():
        package, installed_version, vendor_file = inputs[name]
        layer[name] = {
            "file": label, "debian_package": package, "debian_package_version": installed_version,
            **secure_vendor_copy(file, read_elf(file), vendor_file),
        }
    marked = [(obj["gnu_x86_isa_needed"], obj["file"]) for obj in records
              if obj["gnu_x86_isa_needed"] is not None]
    return {
        "schema": 1, "appimage_sha256": sha256(bundle),
        "source_security_suite": "Debian trixie-security",
        "engine_package_version": version,
        "engine": {name: layer[name] for name in ENGINE_LAYERS},
        "runtime_support": {name: layer[name] for name in RUNTIME_LAYERS},
        "runtime_gpg_symbol_bindings": bundled_gpg_symbols(root),
        "elf_count": len(records), "symlinks": aliases,
        "minimum_named_glibc_symbol": number_floor(records, "GLIBC_"),
        "minimum_named_glibcxx_symbol": number_floor(records, "GLIBCXX_"),
        "minimum_declared_x86_64_isa": max((level for level, _ in marked), default=None),
        "marked_x86_64_files": [file for _, file in marked],
        "isa_limitation": "GNU required-property floor only; missing notes cannot certify CPU compatibility.",
        "objects": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("appimage", type=Path)
    parser.add_argument("appdir", type=Path)
    parser.add_argument("debian_provenance", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    receipt = audit(args.appimage, args.appdir, args.debian_provenance)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in receipt.items()
                      if key not in {"objects", "symlinks", "engine"}}, indent=2))


if __name__ == "__main__":
    main()
