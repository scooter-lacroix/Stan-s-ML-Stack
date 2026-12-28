#!/usr/bin/env python3
"""Exact offline PFM and native backend fixture; inputs are synthetic and owned."""
import argparse
import json
import math
import re
from pathlib import Path
import struct
import subprocess
import tempfile


def invoke(exe, *args, status=0, private=False):
    try:
        result = subprocess.run([exe, *map(str, args)], capture_output=True, text=True,
                                check=False, timeout=60)
        if private and result.returncode != status:
            raise AssertionError("Private adapter helper status did not match the fixture.")
        assert result.returncode == status, (result.returncode, result.stdout, result.stderr)
        return json.loads(result.stdout if status == 0 else result.stderr)
    except (OSError, subprocess.SubprocessError, ValueError):
        if private:
            # TimeoutExpired includes argv, so do not print or chain it.
            raise AssertionError("Private adapter helper returned no valid fixture evidence.") from None
        raise


def image(path, dimensions, pixels, *, endian="<", scale=1):
    sign = "-" if endian == "<" else ""
    with path.open("wb") as out:
        out.write(f"PF\n# fixture only\n{dimensions[0]} {dimensions[1]}\n{sign}{scale}\n".encode("ascii"))
        pixel = struct.Struct(endian + "fff")
        for sample in pixels:
            out.write(pixel.pack(*sample))


def read_image(path):
    with path.open("rb") as data:
        assert data.readline() == b"PF\n"
        dims = tuple(map(int, data.readline().split()))
        assert data.readline() == b"-1.0\n"
        raw = data.read()
    assert len(raw) == dims[0] * dims[1] * 12
    return dims, list(struct.iter_unpack("<fff", raw))


def expected_mix(base, den, detail, colour):
    # Independent double-precision scalar specification.
    weights = (0.2126, 0.7152, 0.0722)
    old_y = sum(x * y for x, y in zip(base, weights))
    new_y = sum(x * y for x, y in zip(den, weights))
    luminance = old_y * (1 - detail) + new_y * detail
    return tuple(max(-65504, min(65504, (a * (1 - colour) / max(old_y, 1e-5) +
                     b * colour / max(new_y, 1e-5)) * luminance))
                 for a, b in zip(base, den))


def expected_residual(x, y, full_dims, low_dims, high, low_original, low_edited, strength, cap, fade):
    """Independent scalar model of the source's common-scalar ringing/cap logic."""
    w, h = full_dims
    lw, lh = low_dims
    qx, qy = (x + .5) * lw / w - .5, (y + .5) * lh / h - .5
    ax, ay = math.floor(qx), math.floor(qy)
    t, u = qx - ax, qy - ay

    def grid(px, py):
        return min(max(py, 0), lh - 1) * lw + min(max(px, 0), lw - 1)

    def kernel(r):
        r = abs(r)
        return 1 - 2.5 * r**2 + 1.5 * r**3 if r <= 1 else -.5 * (r - 1) * (2 - r)**2

    def difference(px, py, k):
        i = grid(px, py)
        return low_edited[i][k] - low_original[i][k]

    colour = high[y*w+x]
    estimate, minimum, maximum, reference = [], [], [], []
    for k in range(3):
        window = [difference(ax+dx, ay+dy, k) for dx in (0, 1) for dy in (0, 1)]
        minimum.append(min(window))
        maximum.append(max(window))
        estimate.append(sum(difference(ax+dx, ay+dy, k) * kernel(dx-t) * kernel(dy-u)
                            for dx in (-1, 0, 1, 2) for dy in (-1, 0, 1, 2)))
        weights = [((1-t)*(1-u), 0, 0), (t*(1-u), 1, 0), ((1-t)*u, 0, 1), (t*u, 1, 1)]
        reference.append(sum(a * low_original[grid(ax+dx, ay+dy)][k] for a, dx, dy in weights))
    centre = [(a+b)/2 for a, b in zip(minimum, maximum)]
    direction = [d-c for d, c in zip(estimate, centre)]
    edge = max(abs(d)/max((b-a)/2, 1e-6) for d, a, b in zip(direction, minimum, maximum))
    edit = [strength * (c + d/max(edge, 1)) for c, d in zip(centre, direction)]
    rel = [max(abs(c), abs(b)) for c, b in zip(colour, reference)]
    mismatch = max(abs(c-b)/max(r, 1e-5) for c, b, r in zip(colour, reference, rel))
    f = min(max((mismatch-.15)/.6, 0), 1)
    conf = 1 - (3*f*f-2*f*f*f)
    maximum = max(map(abs, edit))
    bound = cap * max(rel)
    factor = bound/maximum if 0 < bound < maximum else 1
    uvx, uvy = (x+.5)/w, (y+.5)/h
    edge_weight = min(1, min(uvx,uvy,1-uvx,1-uvy)/fade) if fade > 0 else 1
    return tuple(min(65504, max(0, c + d * factor * conf * edge_weight)) for c, d in zip(colour, edit))


def close(expected, shown):
    assert len(expected) == len(shown)
    for index, (a, b) in enumerate(zip(expected, shown)):
        if math.isnan(a):
            assert math.isnan(b), (index, a, b)
        else:
            assert math.isclose(a, b, rel_tol=3e-5, abs_tol=1e-5), (index, a, b)


def run(exe, backend):
    version = invoke(exe, "version")
    assert version["component"] == "rusty-amd-nr-stage" and version["scope"].endswith("not-inference")
    assert version["upstreamRevision"] == "f1fbfac5846987aae5adbf41a980aea82006a11d"
    probe = invoke(exe, "probe", "--backend", backend)
    assert probe["available"] and probe["backend"] == backend and probe["verifiedSamples"] == 0
    samples = invoke(exe, "self-test", "--backend", backend)
    assert samples["verifiedSamples"] >= 282 and samples["available"] and samples["backend"] == backend
    assert samples["vendorId"] == probe["vendorId"]
    assert set(samples) == {"schemaVersion", "operation", "backend", "available", "vendorId", "verifiedSamples"}
    if backend == "warp":
        assert samples["vendorId"] == 5140 and samples["verifiedSamples"] == 282
    private = None
    if backend == "hardware":
        proven = invoke(exe, "self-test", "--backend", backend, "--private-adapter-proof", "1", private=True)
        private = proven.pop("adapterIdentity")
        assert (re.fullmatch("[0-9a-f]{24}", private) and int(private[:8], 16) == proven["vendorId"]
                and int(private[8:], 16) != 0 and proven["verifiedSamples"] == 282)
    else:
        invalid = invoke(exe, "self-test", "--backend", backend, "--private-adapter-proof", "1", status=2)
        assert invalid["status"] == "invalid-arguments" and "adapterIdentity" not in invalid
    with tempfile.TemporaryDirectory(prefix="rnr-stage-qa-") as temp:
        folder = Path(temp)
        before, denoised, composed = (folder / name for name in ("báseline.pfm", "denoised.pfm", "out.pfm"))
        baseline = [(1, 0, 0), (0, 1, 0), (0.2, 0.3, 0.1), (0, 0, 0)]
        predictions = [(0, 1, 0), (0, 0, 1), (0.1, 0, 0.9), (float("nan"), 0, 0.25)]
        image(before, (2, 2), [(a / 2, b / 2, c / 2) for a, b, c in baseline], endian=">", scale=2)
        image(denoised, (2, 2), predictions)
        mix = lambda out, detail=0.4, colour=0.25: (
            "mix", "--backend", backend, "--base", before, "--denoised", denoised,
            "--output", out, "--detail", detail, "--colour", colour)
        receipt = invoke(exe, *mix(composed))
        assert receipt["dispatched"] is True and (receipt["width"], receipt["height"]) == (2, 2)
        dims, result = read_image(composed)
        assert dims == (2, 2)
        for i in range(3):
            close(expected_mix(baseline[i], predictions[i], 0.4, 0.25), result[i])
        close(predictions[3], result[3])
        output_bytes = composed.read_bytes()
        assert "adapterIdentity" not in receipt
        identity = "00001002fedcba9800000001"  # Synthetic, not a real machine's LUID.
        denied = folder / "adapter-denied.pfm"
        hardware_mix = lambda out, detail=0.4, colour=0.25: (
            "mix", "--backend", "hardware", "--base", before, "--denoised", denoised,
            "--output", out, "--detail", detail, "--colour", colour)
        for malformed in (identity.upper(), identity[:-1], "00001002" + "0"*16):
            failure = invoke(exe, *hardware_mix(denied), "--expected-adapter", malformed, status=2)
            assert failure["detail"] == "The expected hardware adapter identity is invalid." and not denied.exists()
        assert invoke(exe, *hardware_mix(denied, 1, 1), "--expected-adapter", identity,
                      status=2)["detail"] == "An expected adapter is allowed only for hardware dispatch."
        assert not denied.exists()
        copy = folder / "adapter-free-copy.pfm"
        copied = invoke(exe, *hardware_mix(copy, 1, 1))
        assert not copied["dispatched"] and "adapterIdentity" not in copied
        if private is not None:
            bound = folder / "bound-hardware.pfm"
            completion = invoke(exe, *hardware_mix(bound), "--expected-adapter", private, private=True)
            assert completion.pop("adapterIdentity") == private and completion["dispatched"] is True
            bound_dims, bound_pixels = read_image(bound)
            assert bound_dims == (2, 2)
            for i in range(3):
                close(expected_mix(baseline[i], predictions[i], 0.4, 0.25), bound_pixels[i])
            close(predictions[3], bound_pixels[3])
            wrong_vendor = 0x10DE if int(private[:8], 16) != 0x10DE else 0x1002
            wrong_adapter = f"{wrong_vendor:08x}" + private[8:]
            failure = invoke(exe, *hardware_mix(denied), "--expected-adapter", wrong_adapter,
                             status=3, private=True)
            assert failure["status"] == "stale-adapter" and "adapterIdentity" not in failure and not denied.exists()
        else:
            result = invoke(exe, *mix(denied), "--expected-adapter", identity, status=2)
            assert result["status"] == "invalid-arguments" and not denied.exists()
        invoke(exe, *mix(composed), status=1)
        assert composed.read_bytes() == output_bytes
        inactive = folder / "unchanged.pfm"
        assert not invoke(exe, *mix(inactive, 1, 1))["dispatched"]
        for original, actual in zip(predictions, read_image(inactive)[1]):
            close(original, actual)

        # Run across the fixed-size processing batch using distinct values on
        # both sides of the boundary, not only a uniform synthetic image.
        width, height = 1025, 129
        n = width * height
        source = lambda i: ((i % 113)/113, (i % 37)/37, 0.125)
        base = lambda i: (0.5, (i % 89)/89, 0.25)
        image(before, (width, height), (base(i) for i in range(n)))
        image(denoised, (width, height), (source(i) for i in range(n)))
        batched = folder / "batched.pfm"
        receipt = invoke(exe, *mix(batched))
        assert receipt["pixels"] == n and receipt["dispatched"]
        dims, result = read_image(batched)
        assert dims == (width, height)
        for i in (0, 127, 128, 1024, 131070, 131071, 131072, n-1):
            close(expected_mix(base(i), source(i), 0.4, 0.25), result[i])

        encoding = folder / "transfer.pfm"
        image(before, (2, 1), [(-0.5, 0.04045, 1), (0.25, -0.125, 0)])
        transfer = lambda src, dest, curve: (
            "transfer", "--backend", backend, "--input", src, "--output", dest, "--curve", curve)
        invoke(exe, *transfer(before, encoding, "srgb-decode"))
        close((-0.21404114, 0.003130805, 1), read_image(encoding)[1][0])
        restore = folder / "round-trip.pfm"
        invoke(exe, *transfer(encoding, restore, "srgb-encode"))
        close((-0.5, 0.04045, 1), read_image(restore)[1][0])

        # Nonpower-of-two, unequal resolutions, true row-window transition,
        # cross-edge confidence, signed lobes, and per-color common cap.
        low_base, low_edited = folder / "low.pfm", folder / "low-edited.pfm"
        full_dims, low_dims = (1025,129), (17,67)
        guides = [(0.125 + (i%11)/16, .25, .5) for i in range(low_dims[0]*low_dims[1])]
        edits = [(a + (i%7-3)/16, b-(i%5)/16, c+(i%3)/8) for i,(a,b,c) in enumerate(guides)]
        high = [(0.375 + (i%17)/64, .25, .5) for i in range(full_dims[0]*full_dims[1])]
        image(before,full_dims,high)
        image(low_base,low_dims,guides)
        image(low_edited,low_dims,edits)
        lifted = folder / "residual.pfm"
        residual = lambda out, strength=.8, limit=.25, fade=.02: (
            "residual", "--backend", backend, "--base", before, "--low-base", low_base, "--low-edited", low_edited,
            "--output", out, "--strength", strength, "--limit", limit, "--fade", fade)
        result = invoke(exe, *residual(lifted))
        assert result["operation"] == "residual" and result["dispatched"] and result["pixels"] == n
        dimensions, pixels = read_image(lifted)
        assert dimensions == full_dims
        for x,y in ((0,0),(1,0),(1024,0),(62,36),(492,56),(0,126),(1024,126),(1024,127),(0,128)):
            expected=expected_residual(x,y,full_dims,low_dims,high,guides,edits,.8,.25,.02)
            close(expected,pixels[y*full_dims[0]+x])
        noedit = folder / "no-spatial-edit.pfm"
        assert invoke(exe,*residual(noedit,strength=0,limit=0,fade=0))["dispatched"]
        close(high[131072],read_image(noedit)[1][131072])
        invalid = folder / "bad-spatial.pfm"
        invoke(exe,*residual(invalid,fade=.51),status=2)
        image(low_edited,(1,1),[(0,0,0)])
        invoke(exe,*residual(invalid),status=1)
        assert not invalid.exists()

        absent = folder / "must-not-exist.pfm"
        invoke(exe, *mix(absent, "nan"), status=2)
        image(before, (1, 1), [(0.25, 0, 0)])  # denoised remains the large fixture
        invoke(exe, *mix(absent), status=1)  # dimensions differ
        image(before, (1, 1), [(2, 0, 0)])
        invoke(exe, *transfer(before, absent, "srgb-decode"), status=1)
        denoised.write_bytes(b"PF\n1 1\n-1.0\n\x00")
        invoke(exe, *mix(absent), status=1)  # exact payload check
        assert not absent.exists()
        assert not list(folder.glob(".rusty-nr-*.tmp")), "a failed operation left a temporary output"
    return {"schemaVersion": 1, "result": "verified", "backend": backend, "vendorId": probe["vendorId"],
            "verifiedSamples": samples["verifiedSamples"], "fileFixture": "verified"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("backend", choices=("cpu", "warp", "hardware"))
    args = parser.parse_args()
    print(json.dumps(run(args.executable.resolve(strict=True), args.backend)))
