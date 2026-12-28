#!/usr/bin/env python3
"""Prove which engine files an ordinary running packaged desktop maps."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

from appimage_elf import MAPPED_LIBRARIES, sha256


def mapped_engine(pid):
    mappings = {name: set() for name in MAPPED_LIBRARIES}
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or "x" not in fields[1]:
            continue
        file = Path(fields[5])
        for name in mappings:
            if not re.fullmatch(re.escape(name) + r"(?:\.\d+)*", file.name):
                continue
            if not file.is_absolute():
                raise ValueError(f"Non-absolute runtime engine mapping: {file}")
            mappings[name].add(file.resolve(strict=True))
            break
    return mappings


def verify_mapped(appdir, attestation):
    appdir = appdir.resolve(strict=True)
    expected = {name: (appdir / attestation["engine"][name]["file"]).resolve(strict=True)
                for name in MAPPED_LIBRARIES}
    for file in expected.values():
        file.relative_to(appdir)
    binary = (appdir / "usr/bin/rusty-stack-desktop").resolve(strict=True)
    binary.relative_to(appdir)
    if os.geteuid() == 0:
        raise ValueError("Launch QA must run as an ordinary non-root user")
    with tempfile.TemporaryDirectory(prefix="rusty-appimage-profile-") as profile:
        config = {"HOME": profile, "XDG_DATA_HOME": f"{profile}/data",
                  "XDG_CONFIG_HOME": f"{profile}/config", "XDG_CACHE_HOME": f"{profile}/cache",
                  "XDG_RUNTIME_DIR": f"{profile}/runtime"}
        Path(config["XDG_RUNTIME_DIR"]).mkdir(mode=0o700)
        process = subprocess.Popen([str(appdir / "AppRun")], cwd=profile,
                                   env={**os.environ, **config}, start_new_session=True)
        try:
            # Avoid sampling the shell and AppRun loader that exec into the real
            # Tauri binary. This does not search peers or unrelated processes.
            deadline = time.monotonic() + 30
            process_exe = Path(f"/proc/{process.pid}/exe")
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise ValueError(f"Packaged desktop exited before inspection: {process.returncode}")
                try:
                    if process_exe.resolve(strict=True) == binary:
                        break
                except FileNotFoundError:
                    pass
                time.sleep(0.05)
            else:
                raise ValueError("No Tauri process from the verified AppDir reached native startup")
            mapped = mapped_engine(process.pid)
            evidence = {}
            for name, file in sorted(expected.items()):
                if mapped[name] != {file}:
                    raise ValueError(f"Packaged process is not mapping exactly {file}: {mapped[name]}")
                digest = sha256(file)
                if digest != attestation["engine"][name]["payload_sha256"]:
                    raise ValueError(f"Mapped package file differs from Debian build receipt: {file}")
                evidence[name] = {"file": str(file.relative_to(appdir)), "sha256": digest}
            return {
                "appimage_sha256": attestation["appimage_sha256"],
                "engine_package_version": attestation["engine_package_version"],
                "mapped_executable": str(binary.relative_to(appdir)),
                "mapped_engine": evidence,
            }
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("appimage", type=Path)
    parser.add_argument("appdir", type=Path)
    parser.add_argument("build_abi_receipt", type=Path)
    parser.add_argument("live_receipt", type=Path)
    args = parser.parse_args()
    attestation = json.loads(args.build_abi_receipt.read_text())
    if attestation["schema"] != 1 or attestation["appimage_sha256"] != sha256(args.appimage):
        raise ValueError("ELF provenance receipt does not match the actual AppImage")
    report = verify_mapped(args.appdir, attestation)
    args.live_receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
