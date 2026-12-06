#!/usr/bin/env python3
"""Prepare the final AppDir using the untouched signed engine plus one relocation."""
import argparse
from pathlib import Path
import shutil

from appimage_elf import (
    BUNDLED_WEBKIT_HELPER_DIR, VENDOR_WEBKIT_HELPER_DIR, WEBKIT_ENGINE, read_elf,
    relocate_webkit_rodata, section_location, secure_vendor_copy, vendor_inputs,
)

INJECTED = "libwebkit2gtkinjectedbundle.so"
LAUNCHER = Path(__file__).with_name("appimage-apprun.sh")
WRY_SOURCE = LAUNCHER.parents[1] / "src-tauri/vendor/wry"
WRY_NOTICES = ("LICENSE-APACHE", "LICENSE-MIT", "LICENSE.spdx")


def regular_beneath(root, relative):
    path = root / relative
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Not an ordinary input file beneath the AppDir: {relative}")
    return path


def prepare(appdir, sources):
    root = appdir.resolve(strict=True)
    engine = regular_beneath(root, "usr/lib/" + WEBKIT_ENGINE)
    injected = regular_beneath(root, VENDOR_WEBKIT_HELPER_DIR + "/injected-bundle/" + INJECTED)
    original_dir = injected.parent.parent
    helper_dir = root / BUNDLED_WEBKIT_HELPER_DIR
    launcher = regular_beneath(root, "AppRun")
    wrapper = regular_beneath(root, "AppRun.wrapped")
    regular_beneath(root, "apprun-hooks/linuxdeploy-plugin-gtk.sh")
    regular_beneath(root, "usr/bin/rusty-stack-desktop")
    for name in ("WebKitWebProcess", "WebKitNetworkProcess", "WebKitGPUProcess"):
        regular_beneath(root, VENDOR_WEBKIT_HELPER_DIR + "/" + name)
    if helper_dir.exists() or helper_dir.is_symlink():
        raise ValueError("Unexpected pre-existing private WebKit helper directory")

    vendor_engine = sources[WEBKIT_ENGINE][2]
    vendor_injected = sources[INJECTED][2]
    offset, length = section_location(read_elf(vendor_engine), ".rodata")
    with vendor_engine.open("rb") as source:
        source.seek(offset)
        payload = source.read(length)
    if len(payload) != length:
        raise ValueError("Truncated authenticated Debian engine .rodata")
    relocated = relocate_webkit_rodata(payload)

    # Start again from exact vendor bytes, so the broad upstream Tauri sed
    # change cannot survive in another ELF section. Dynamic dependencies use
    # only AppRun's canonical package loader path, not a changed RPATH.
    shutil.copyfile(vendor_engine, engine)
    shutil.copyfile(vendor_injected, injected)
    with engine.open("r+b") as bundled:
        bundled.seek(offset)
        bundled.write(relocated)
    secure_vendor_copy(engine, read_elf(engine), vendor_engine)
    secure_vendor_copy(injected, read_elf(injected), vendor_injected)

    original_dir.rename(helper_dir)
    shutil.copyfile(LAUNCHER, launcher)
    wrapper.unlink()
    notices = root / "usr/share/doc/rusty-stack-desktop/wry"
    notices.mkdir(parents=True, exist_ok=True)
    for name in WRY_NOTICES:
        shutil.copyfile(WRY_SOURCE / name, notices / name)


def verify_runtime(before, after, length):
    # appimagetool updates the standard 16-byte MD5 payload metadata; the
    # authenticated runtime code and all other header fields must be intact.
    start, size = section_location(read_elf(before), ".digest_md5")
    if size != 16 or start <= 0 or start + size > length:
        raise ValueError("Unexpected standard AppImage runtime digest section")
    with before.open("rb") as source, after.open("rb") as repacked:
        original = source.read(length)
        actual = repacked.read(length)
    end = start + size
    if (len(original) != length or len(actual) != length or
            original[:start] != actual[:start] or original[end:] != actual[end:]):
        raise ValueError("AppImage runtime changed outside standard digest metadata")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("prepare")
    stage.add_argument("appdir", type=Path)
    stage.add_argument("debian_provenance", type=Path)
    verify = commands.add_parser("verify-runtime")
    verify.add_argument("before", type=Path)
    verify.add_argument("after", type=Path)
    verify.add_argument("length", type=int)
    args = parser.parse_args()
    if args.command == "prepare":
        _, sources = vendor_inputs(args.debian_provenance)
        prepare(args.appdir, sources)
    else:
        verify_runtime(args.before, args.after, args.length)


if __name__ == "__main__":
    main()
