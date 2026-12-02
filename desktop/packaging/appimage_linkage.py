#!/usr/bin/env python3
"""Check the AppImage's intentional runtime-provider boundaries with real ELF data."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

GPG_PROVIDER = "libgpg-error.so.0"
GLES_FRONTEND = "libGLESv2.so.2"
GL_DISPATCH = "libGLdispatch.so.0"
LINKER = "/lib64/ld-linux-x86-64.so.2"
ENGINE_FILES = (
    "usr/bin/rusty-stack-desktop",
    "usr/lib/libwebkit2gtk-4.1.so.0",
    "usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/WebKitWebProcess",
    "usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/WebKitNetworkProcess",
    "usr/lib/x86_64-linux-gnu/webkit2gtk-4.1/WebKitGPUProcess",
    "usr/lib/libGLESv2.so.2",
)


def run(*command):
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30,
                            env={**os.environ, "LC_ALL": "C"})
    if result.returncode:
        raise ValueError(f"Linkage probe failed ({' '.join(command)}):\n{result.stdout}{result.stderr}")
    return result.stdout


def symbol_table(text):
    imports = set()
    exports = set()
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 8 or not re.fullmatch(r"\d+:", fields[0]):
            continue
        binding, visibility, index, symbol = fields[4:8]
        if index == "UND":
            if binding == "GLOBAL":
                imports.add(symbol)
        elif binding in {"GLOBAL", "WEAK", "UNIQUE"} and visibility in {"DEFAULT", "PROTECTED"}:
            exports.add(symbol.replace("@@", "@"))
            # A default export satisfies an unversioned undefined reference
            # too; a nondefault-only compatibility name may not.
            if "@@" in symbol:
                exports.add(symbol.split("@@", 1)[0])
    return imports, exports


def symbols(file):
    return symbol_table(run("readelf", "-W", "--dyn-syms", str(file)))


def require_symbols(imports, exports, boundary):
    if not imports:
        raise ValueError(f"No mandatory dynamic imports to verify at {boundary}")
    missing = imports - exports
    if missing:
        raise ValueError(f"Unresolved mandatory symbols at {boundary}: {', '.join(sorted(missing))}")
    return sorted(imports)


def bundled_gpg_symbols(appdir):
    library_dir = appdir / "usr/lib"
    provider = library_dir / GPG_PROVIDER
    expected = provider.resolve(strict=True)
    expected.relative_to(appdir)
    _, gpg_exports = symbols(expected)
    consumer = "libgcrypt.so.20"
    imports, _ = symbols(library_dir / consumer)
    boundary = f"{consumer} -> {GPG_PROVIDER}"
    return {boundary: require_symbols(
        {symbol for symbol in imports if "@GPG_ERROR_" in symbol}, gpg_exports, boundary)}


def resolved_objects(loader_output):
    objects = {}
    for line in loader_output.splitlines():
        if " => " not in line:
            continue
        name, _, binding = line.strip().partition(" => ")
        path, sep, _ = binding.rpartition(" (0x")
        if not sep or not Path(path).is_absolute() or name in objects:
            raise ValueError(f"Unresolved or ambiguous dynamic loader entry: {line}")
        objects[name] = Path(path).resolve(strict=True)
    return objects


def verify_host_loader(appdir):
    """Use glibc's dependency-list mode; no ELF entry points are executed."""
    appdir = appdir.resolve(strict=True)
    library_dirs = (appdir / "usr/lib", appdir / "usr/lib/x86_64-linux-gnu")
    search_path = ":".join(str(path) for path in library_dirs)
    expected_gpg = (library_dirs[0] / GPG_PROVIDER).resolve(strict=True)
    expected_gles = (library_dirs[0] / GLES_FRONTEND).resolve(strict=True)
    graphs = {}
    for entry in ENGINE_FILES:
        file = (appdir / entry).resolve(strict=True)
        file.relative_to(appdir)
        loaded = resolved_objects(run(LINKER, "--library-path", search_path, "--list", str(file)))
        if not loaded:
            raise ValueError(f"Dynamic loader returned an empty dependency graph: {entry}")
        if entry in ENGINE_FILES[:2] and loaded.get(GPG_PROVIDER) != expected_gpg:
            raise ValueError(f"{entry} selects a host GPG provider instead of the audited AppDir copy")
        label = entry
        if file == expected_gles:
            dispatch = loaded.get(GL_DISPATCH)
            if dispatch is None or dispatch.is_relative_to(appdir):
                raise ValueError("The GLES vendor-neutral frontend must use the host's GLVND dispatch")
        graphs[label] = loaded
    dispatch = graphs[ENGINE_FILES[-1]][GL_DISPATCH]
    gles_imports, _ = symbols(expected_gles)
    _, dispatch_exports = symbols(dispatch)
    dispatch_symbols = require_symbols(
        {name for name in gles_imports if name.startswith(("__glDispatch", "_glapi_"))},
        dispatch_exports, f"{GLES_FRONTEND} -> {GL_DISPATCH}")
    return {
        "scoped_loader_dependencies": {
            entry: {name: str(path.relative_to(appdir)) if path.is_relative_to(appdir) else str(path)
                    for name, path in sorted(graph.items())}
            for entry, graph in graphs.items()
        },
        "gpg_versioned_symbol_bindings": bundled_gpg_symbols(appdir),
        "host_glvnd": {"provider": str(dispatch), "resolved_required_symbols": dispatch_symbols},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("appdir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = verify_host_loader(args.appdir)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print("Verified native loader dependencies, exact GPG symbols and host GLVND dispatch exports.")


if __name__ == "__main__":
    main()
