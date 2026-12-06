"""Small local checks only; no network, Docker, GPU, or opt-in runtime."""
import gzip
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

HARNESS = Path(__file__).with_name("owner-cpu-run.py")
QA = runpy.run_path(str(HARNESS))
PINS = json.loads(QA["MANIFEST"].read_bytes())


class OwnerCpu(unittest.TestCase):
    def test_exact_review_and_budget(self):
        self.assertEqual(QA["checksum"](QA["MANIFEST"].read_bytes()),
                         "1a02bc5960a8074d77e2037e76888682ded942a83b801c60bdf2e67f7b921138")
        packages = PINS["packages"]
        self.assertEqual(len(packages), len({r[0] for r in packages}))
        self.assertEqual(sum(r[2] for r in packages), 2598492624)
        self.assertEqual(sum(r[3] * 1024 for r in packages), 8093697024)
        self.assertEqual([r[2] for r in packages], sorted((r[2] for r in packages), reverse=True))
        self.assertGreaterEqual(PINS["minimumFreeBytes"], 10 * 1024 ** 3)

    def test_bad_approval_writes_no_evidence(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work) / "missing.json"
            child = subprocess.run([sys.executable, str(HARNESS), "--approval", "5" * 64,
                                    "--head", "a" * 40, "--checkout", str(HARNESS.parent),
                                    "--work-parent", work, "--evidence", str(out)], capture_output=True)
            self.assertEqual(child.returncode, 2)
            self.assertFalse(out.exists())

    def test_index_rejects_byte_change_source_drift_and_omitted_dependency(self):
        first = PINS["packages"][0]
        pin = {"packages": [first]}
        _, actual = QA["expected_package"](first)

        def result(record):
            blob = gzip.compress(("\n".join(f"{k}: {v}" for k, v in record.items()) + "\n").encode())
            approved = dict(pin, amdIndexBytes=len(blob), amdIndexSha256=QA["checksum"](blob))
            return QA["package_rows"](blob, approved)

        self.assertEqual(result(actual), [actual])
        for drift in (dict(actual, Architecture="arm64"), dict(actual, Size="40"),
                      dict(actual, Filename="other"), dict(actual, Depends="missing-rpath7.2.1")):
            with self.assertRaises(QA["Blocked"]):
                result(drift)
        with self.assertRaisesRegex(QA["Blocked"], "index-integrity"):
            QA["package_rows"](b"bogus", PINS)

    def test_loader_graph_requires_actual_amd_sonames_in_correct_namespace(self):
        lines = [
            f"\t{name} => /opt/rocm-7.2.1/lib/{name} (0x100)"
            for name in sorted(QA["AMD_SONAMES"])
        ]
        lines.append("\tlibggml.so.0 => /qa/home/.mlstack/components/llama-cpp/bin/../lib/libggml.so.0 (0x200)")
        self.assertEqual(QA["graph"]("\n".join(lines).encode()), len(lines))
        for invalid in (lines[1:], [*lines, lines[0]], [*lines, "libnotthere.so => not found"],
                        [lines[0].replace("/opt/rocm-7.2.1/lib/", "/tmp/"), *lines[1:]],
                        [lines[0].replace("/opt/rocm-7.2.1/lib/", "/usr/lib/x86_64-linux-gnu/"), *lines[1:]]):
            with self.assertRaises(QA["Blocked"]):
                QA["graph"]("\n".join(invalid).encode())

    def test_source_and_unprivileged_offline_oci_arguments(self):
        for url in ("http://repo.radeon.com/x", "https://other.example/x",
                    "https://repo.radeon.com:443/x", "https://user@repo.radeon.com/x",
                    "https://repo.radeon.com/x#fragment"):
            self.assertFalse(QA["allowed_url"](urlsplit(url), ("repo.radeon.com",)))
        self.assertTrue(QA["allowed_url"](urlsplit("https://repo.radeon.com/x"), ("repo.radeon.com",)))
        args = QA["docker_run"]("one:local", "one-main", "/tmp/stage/home", "/tmp/stage/amd",
                                "/tmp/stage/test", ("/qa/qualification",))
        for v in ("--security-opt=no-new-privileges", "--network=none", "--cap-drop=ALL",
                  "--read-only", "--pull=never", f"{os.getuid()}:{os.getgid()}",
                  "type=bind,src=/tmp/stage/amd,dst=/opt/rocm-7.2.1,readonly"):
            self.assertIn(v, args)
        for s in ("--privileged", "unconfined", "--device", "--pid=host"):
            self.assertNotIn(s, " ".join(args))

    def test_archive_keeps_checked_relative_links_and_refuses_replacement(self):
        blob = io.BytesIO()
        with tarfile.open(fileobj=blob, mode="w") as arc:
            good = tarfile.TarInfo("lib/x.so.1")
            good.size = 3
            arc.addfile(good, io.BytesIO(b"ELF"))
            relative = tarfile.TarInfo("lib/x.so")
            relative.type = tarfile.SYMTYPE
            relative.linkname = "x.so.1"
            arc.addfile(relative)
        with tempfile.TemporaryDirectory() as scratch:
            stage = Path(scratch)
            with tarfile.open(fileobj=io.BytesIO(blob.getvalue()), mode="r|") as arc:
                QA["unpack"](arc, stage, 3)
            self.assertEqual((stage / "lib/x.so").read_bytes(), b"ELF")
            with self.assertRaisesRegex(QA["Blocked"], "archive-collision"):
                with tarfile.open(fileobj=io.BytesIO(blob.getvalue()), mode="r|") as arc:
                    QA["unpack"](arc, stage, 3)
            arch = io.BytesIO()
            with tarfile.open(fileobj=arch, mode="w") as arc:
                away = tarfile.TarInfo("lib/escape")
                away.type = tarfile.SYMTYPE
                away.linkname = "../../outside"
                arc.addfile(away)
            with self.assertRaises(tarfile.FilterError):
                with tarfile.open(fileobj=io.BytesIO(arch.getvalue()), mode="r|") as arc:
                    QA["unpack"](arc, stage, 3)

    def test_cleanup_must_observe_absence(self):
        scope = QA["clean_oci"].__globals__
        with patch.dict(scope, {"command": unittest.mock.Mock(side_effect=[b"one-main\n", b"", b""])}):
            QA["clean_oci"]("container", "one-main")
        with patch.dict(scope, {"command": unittest.mock.Mock(side_effect=[b"", b"one-main\n"])}):
            with self.assertRaisesRegex(QA["Blocked"], "oci-cleanup-unverified"):
                QA["clean_oci"]("container", "one-main")


if __name__ == "__main__":
    unittest.main()
