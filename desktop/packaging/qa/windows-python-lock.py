#!/usr/bin/env python3
"""Build a single Windows x64 CPython 3.13 wheel lock from uv's exact pins.

Re-resolve each direct package with uv pip compile --only-binary :all:
--python-version 3.13 --python-platform x86_64-pc-windows-msvc --no-header
--no-annotate --default-index https://pypi.org/simple/ --no-python-downloads.
Download only registry metadata here; reject yanked, source or ambiguous wheels.
The selected wheel URLs, complete byte counts and SHA256 are checked into source,
not resolved from a live index at install time.
"""
import json
import sys
import urllib.parse
import urllib.request

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from packaging.tags import cpython_tags, compatible_tags
from packaging.utils import parse_wheel_filename
from packaging.specifiers import SpecifierSet

TAGS = {t: i for i, t in reversed(list(enumerate([
    *cpython_tags(python_version=(3, 13), abis=["cp313"], platforms=["win_amd64"]),
    *compatible_tags(python_version=(3, 13), interpreter="cp313", platforms=["win_amd64"]),
])))}


def wheel(pin):
    name, version = pin.split("==", 1)
    if not (name and version and all(x.isascii() and (x.isalnum() or x in ".-_") for x in name + version)):
        raise ValueError("Expected one plain Python package name and exact version")
    endpoint = f"https://pypi.org/pypi/{name}/{version}/json"
    with urllib.request.urlopen(endpoint, timeout=40) as response:
        location = urllib.parse.urlsplit(response.geturl())
        if (location.scheme, location.netloc) != ("https", "pypi.org"):
            raise ValueError(f"{name}: unexpected metadata origin")
        raw = response.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError(f"{name}: oversized registry metadata")
    candidates = []
    for entry in json.loads(raw)["urls"]:
        if entry["yanked"] or entry["packagetype"] != "bdist_wheel":
            continue
        if entry.get("requires_python") and not SpecifierSet(entry["requires_python"]).contains("3.13.0"):
            continue
        filename = entry["filename"]
        matching = TAGS.keys() & parse_wheel_filename(filename)[3]
        if matching:
            candidates.append((min(TAGS[tag] for tag in matching), entry))
    candidates.sort(key=lambda item: item[0])
    if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
        raise ValueError(f"{name}: no unique best wheel")
    artifact = candidates[0][1]
    url = urllib.parse.urlsplit(artifact["url"])
    if (url.scheme, url.netloc, url.path.split("/")[-1], url.query, url.fragment) != (
        "https", "files.pythonhosted.org", artifact["filename"], "", ""
    ):
        raise ValueError(f"{name}: unexpected wheel origin or filename")
    return (name, version, artifact["filename"], str(artifact["size"]), artifact["digests"]["sha256"], artifact["url"])


def main():
    pins = Path(sys.argv[1]).read_text().splitlines()
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(wheel, filter(None, pins)))
    Path(sys.argv[2]).write_text("\n".join("\t".join(row) for row in rows) + "\n")
    print(Path(sys.argv[2]).name, len(rows), sum(int(row[3]) for row in rows))


if __name__ == "__main__":
    main()
