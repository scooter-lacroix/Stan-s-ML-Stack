#!/usr/bin/env python3
"""Independent fully local PFM temporal sequence, geometry, and output custody oracle."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile


def write(path, dims, pixels):
    with path.open("wb") as f:
        f.write(f"PF\n{dims[0]} {dims[1]}\n-1.0\n".encode("ascii"))
        for pix in pixels:
            f.write(struct.pack("<3f", *pix))


def read(path, expected):
    with path.open("rb") as f:
        assert f.readline() == b"PF\n"
        assert tuple(map(int, f.readline().split())) == expected
        assert f.readline() == b"-1.0\n"
        data = f.read()
    assert len(data) == 12 * expected[0] * expected[1]
    return list(struct.iter_unpack("<3f", data))


def call(exe, *args, status=0):
    proc = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == status, (proc.returncode, proc.stderr, proc.stdout, args)
    return json.loads(proc.stdout if status == 0 else proc.stderr)


def near(arr, target):
    assert len(arr) == len(target)
    assert all(math.isclose(a, b, rel_tol=2e-5, abs_tol=1e-6) for a, b in zip(arr, target)), (arr, target)


def suite(exe, backend):
    reference = call(exe, "temporal-self-test", "--backend", backend)
    assert reference["schemaVersion"] == 1
    assert reference["operation"] == "temporal-self-test"
    assert reference["backend"] == backend and reference["available"] is True
    assert reference["verifiedSamples"] == 12
    assert isinstance(reference["vendorId"], int)
    if backend == "hardware":
        assert reference["vendorId"] > 0
    else:
        assert reference["vendorId"] == (5140 if backend == "warp" else 0)
    width, height = dims = (7, 5)
    n = width * height
    point = width + 1
    with tempfile.TemporaryDirectory(prefix="rusty-amdnr-temporal-") as directory:
        root = Path(directory)
        raw, edit, geom, older, prior = (root / (name + ".pfm") for name in ("raw", "edit", "geom", "older", "prior"))
        b = (.5, .25, .125)
        e = (.7, .35, .175)
        delta = (.2, .1, .05)
        dep = (0., 0., .5)

        def run(label, *, history=older, guides=geom, prev=prior, depth="normal", reset="no", alpha=.5,
                cap=0, jitter=(0, 0), status=0, expected_dims=dims):
            output = root / label
            previous = ([] if prev is None else ["--previous-geometry", prev])
            previous += ([] if history is None else ["--history", history])
            receipt = call(exe, "temporal", "--backend", backend, "--base", raw, "--edited", edit,
                           "--geometry", guides, "--output-dir", output, "--depth", depth,
                           "--reset", reset, "--alpha", alpha, "--cap", cap,
                           "--jitter-x", jitter[0], "--jitter-y", jitter[1], *previous, status=status)
            assert not list(root.glob(".rusty-nr-temporal-*.tmp")), "hidden partial output left behind"
            if status:
                return receipt
            assert receipt["historyEligible"] is (reset == "no" and alpha > 0)
            assert receipt["pixels"] == math.prod(expected_dims)
            assert sorted(p.name for p in output.iterdir()) == ["colour.pfm", "history.pfm"]
            return read(output / "colour.pfm", expected_dims), read(output / "history.pfm", expected_dims)

        write(raw, dims, [b] * n)
        write(edit, dims, [e] * n)
        write(geom, dims, [dep] * n)
        write(prior, dims, [dep] * n)
        # GUI ABI: reset has no previous-frame fields. Carry cannot omit either.
        out, correction = run("séquence-zéro", reset="yes", history=None, prev=None)
        run("missing-prior-geo", prev=None, status=2)
        run("missing-prior-history", history=None, status=2)
        assert not (root/"missing-prior-geo").exists() and not (root/"missing-prior-history").exists()
        for rgb in out:
            near(rgb, e)
        for rgb in correction:
            near(rgb, (0, 0, 0))
        out, correction = run("one", history=root/"séquence-zéro"/"history.pfm")
        near(out[point], (.6, .3, .15))
        near(correction[point], (.1, .05, .025))
        out, correction = run("two", history=root/"one"/"history.pfm")
        near(out[point], (.65, .325, .1625))
        near(correction[point], (.15, .075, .0375))
        run("two", history=root/"one"/"history.pfm", status=1)
        near(read(root/"two"/"colour.pfm", dims)[point], out[point])
        out, _ = run("resettwo", alpha=0, history=root/"missing")
        near(out[point], e)

        old = [(0.04, .02, .01)] * n
        old[point+1] = (.12, .06, .03)
        write(older, dims, old)
        guides = [dep] * n
        guides[point+1] = (1., 0., .4)  # Nearest is next pixel under ordinary depth.
        write(geom, dims, guides)
        out, residual = run("dilate", alpha=.5, jitter=(-.5, 0.))
        near(out[point], (.64, .32, .16))  # x+1 from neighbour's motion; jitter steps back half.
        near(residual[point], (.14, .07, .035))
        out, _ = run("reversed", depth="reversed")
        near(out[point], (.62, .31, .155))  # Nearer=larger, so do not borrow the 0.4 neighbour.

        guides[point] = (0., 0., .9)
        write(geom, dims, guides)
        out, _ = run("occluded")
        near(out[point], e)
        guides[point] = (99., 0., .5)
        guides[point+1] = dep
        write(geom, dims, guides)
        out, _ = run("bad-motion")
        near(out[point], e)
        guides[point] = (math.nan, 0., .5)
        write(geom, dims, guides)
        out, _ = run("nonfinite-motion")
        near(out[point], e)

        guides[point] = (0., 0., math.nan)
        write(geom, dims, guides)
        out, _ = run("bad-current-depth")
        near(out[point], e)
        write(geom, dims, [dep] * n)
        old_geometry = [dep] * n
        old_geometry[point] = (0., 0., math.nan)
        write(prior, dims, old_geometry)
        out, _ = run("unknown-prior-depth")
        near(out[point], (.62, .31, .155))  # Pinned shader permits unknown previous depth.
        near(out[point-1], (.62, .31, .155))  # Zero-weight unknown depth must not poison this pixel.
        old[point] = (math.nan, .03, .01)
        write(older, dims, old)
        out, _ = run("bad-prior-residual")
        near(out[point], e)

        # Hue-preserving floor: -0.1 from history applied to a 0.1 red base while
        # aiming farther below black in this frame; one common scale protects red.
        b_floor = (.1, .5, .8)
        write(raw, dims, [b_floor] * n)
        write(edit, dims, [(-.3, .3, .7)] * n)
        write(older, dims, [(-.1, -.05, -.025)] * n)
        out, residual = run("floor")
        near(out[point], (0, .45, .775))
        near(residual[point], (-.1, -.05, -.025))
        out, residual = run("cap", cap=.05)
        near(residual[point], (-.04, -.02, -.01))
        near(out[point], (.06, .48, .79))

        # Negative cases: don't publish either colour or history on invalid input.
        write(geom, (1, 1), [dep])
        run("size-mismatch", status=1)
        assert not (root/"size-mismatch").exists()
        write(geom, dims, [(0., 0., float("inf"))] * n)
        run("invalid-depth", status=1)
        assert not (root/"invalid-depth").exists()
        run("jitter-range", status=2, jitter=(4.01, 0.))
        assert not (root/"jitter-range").exists()

        # PFM requires crossing real row-band boundaries in both CPU and WARP.
        # At width 1025, a band contains 127 rows; one adjacent row straddles
        # the boundary and must supply nearest-depth motion to both bands.
        big = (1025, 129)
        count = math.prod(big)
        pivot = big[0] * 127 + 5
        guides = [dep] * count
        guides[pivot-big[0]+1] = (1., 0., .4)
        old = [(0.04, .02, .01)] * count
        old[pivot+1] = (.12, .06, .03)
        write(raw, big, [b] * count)
        write(edit, big, [e] * count)
        write(geom, big, guides)
        write(prior, big, [dep] * count)
        write(older, big, old)
        out, res = run("band-halo", expected_dims=big)
        near(out[pivot], (.66, .33, .165))
        near(res[pivot], tuple(f*.8 for f in delta))
        near(out[0], (.62, .31, .155))
        near(out[-1], (.62, .31, .155))

    return {"schemaVersion":1, "operation":"temporal-pfm-sequence", "status":"completed",
            "backend":backend, "vendorId":reference["vendorId"], "independentSequence":True,
            "temporalSamples":reference["verifiedSamples"], "wholeBandPixels":count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("executable")
    parser.add_argument("--backend", required=True, choices=("cpu", "warp", "hardware"))
    opts = parser.parse_args()
    print(json.dumps(suite(str(Path(opts.executable).resolve()), opts.backend)))
