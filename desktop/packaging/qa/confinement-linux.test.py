import configparser
from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

source = Path(__file__).with_name("confinement-linux.py")
spec = importlib.util.spec_from_file_location("confinement_linux", source)
audit = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = audit
spec.loader.exec_module(audit)

APP = audit.ProcFacts(32, "110", 100, 200, (32, 3), 2, 1, True, True)
WEB = audit.ProcFacts(36, "112", 101, 201, (36, 5, 2), 2, 2, True, True)
COMMITS = ("a" * 64, "b" * 64)


def flatpak_info():
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.read_string("[Application]\nname=" + audit.APP_ID +
                    "\n[Instance]\napp-commit=" + COMMITS[0] +
                    "\nruntime-commit=" + COMMITS[1] +
                    "\ninstance-id=445566\nsandbox=true\n[Context]\nshared=ipc;\n")
    return cfg


class Confinement(unittest.TestCase):
    def test_current_apparmor_labels_are_allowlisted_and_bound_to_owned_identity(self):
        from confinement_host_policy import OwnedPolicyEvidence, label_only
        with tempfile.TemporaryDirectory() as temp:
            proc = Path(temp)
            labels = proc / "attr/apparmor"
            labels.mkdir(parents=True)
            current = labels / "current"
            current.write_text("flatpak (unconfined)\n")
            self.assertEqual(label_only(proc), {"profile": "flatpak", "mode": "unconfined"})
            current.write_text("private-application-name (enforce)\n")
            self.assertEqual(label_only(proc), {"profile": "other", "mode": None})
            observer = OwnedPolicyEvidence()
            expected = (11, 23)
            observer.observe(proc, "systemBwrap", expected, lambda _: (11, 24), lambda _: "1")
            self.assertNotIn("systemBwrap", observer.seen)
            generation = iter(("1", "2"))
            observer.observe(proc, "systemBwrap", expected, lambda _: expected, lambda _: next(generation))
            self.assertNotIn("systemBwrap", observer.seen)
            current.write_text("bwrap-userns-restrict (enforce)")
            observer.observe(proc, "systemBwrap", expected, lambda _: expected, lambda _: "1")
            self.assertEqual(observer.seen["systemBwrap"]["mode"], "enforce")

    def test_appimage_adds_kernel_confinement(self):
        audit.verify_facts(APP, WEB, "appimage")
        for bad in ({"startTicks": "109"}, {"mountNamespace": APP.mountNamespace},
                    {"pidNamespace": APP.pidNamespace}, {"nspid": (36, 2)},
                    {"nspid": (38, 5, 2)}, {"seccompMode": 0}, {"noNewPrivs": False},
                    {"effectiveCapabilitiesZero": False}, {"seccompFilters": 1}):
            with self.subTest(bad=bad), self.assertRaises(audit.Unverified):
                audit.verify_facts(APP, replace(WEB, **bad), "appimage")

    def test_flatpak_needs_nested_pid_from_exact_scoped_procfs(self):
        scoped = replace(WEB, pid=7, nspid=(7, 2), seccompFilters=1)
        audit.verify_facts(APP, scoped, "flatpak")
        for bad in ({"mountNamespace": APP.mountNamespace}, {"pidNamespace": APP.pidNamespace},
                    {"nspid": (7,)}, {"seccompFilters": 0}):
            with self.subTest(bad=bad), self.assertRaises(audit.Unverified):
                audit.verify_facts(APP, replace(scoped, **bad), "flatpak")

    def test_flatpak_received_metadata_is_not_an_outer_only_receipt(self):
        self.assertEqual(audit.validate_flatpak(flatpak_info(), COMMITS, sub_sandbox=True), "445566")
        mutations = [
            ("Application", "name", "org.example.Unrelated"),
            ("Instance", "sandbox", "false"), ("Instance", "build", "true"),
            ("Instance", "app-commit", "c" * 64), ("Instance", "runtime-commit", "c" * 64),
            ("Instance", "instance-id", "unsafe"), ("Context", "shared", "ipc;network;"),
            ("Context", "filesystems", "home;"),
        ]
        for area, key, value in mutations:
            config = flatpak_info()
            config[area][key] = value
            with self.subTest(area=area, key=key), self.assertRaises(audit.Unverified):
                audit.validate_flatpak(config, COMMITS, sub_sandbox=True)

    def test_sha_sidecar_binds_the_exact_file_and_name(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "rusty.AppImage"
            content = b"exact archived bytes"
            digest = hashlib.sha256(content).hexdigest()
            package.write_bytes(content)
            sidecar = Path(str(package) + ".sha256")
            sidecar.write_text(digest + "  " + package.name + "\n")
            self.assertEqual(audit.checked_archive(package), digest)
            package.write_bytes(content + b"changed")
            with self.assertRaisesRegex(audit.Unverified, "mismatches"):
                audit.checked_archive(package)

    def test_owned_proc_walk_excludes_a_reused_unrelated_pid(self):
        with tempfile.TemporaryDirectory() as temp:
            proc = Path(temp)
            for pid, parent, children in ((40, 1, "41 43"), (41, 40, "42"),
                                          (42, 41, ""), (43, 7, "44")):
                entry = proc / str(pid)
                (entry / "task" / str(pid)).mkdir(parents=True)
                (entry / "status").write_text(f"PPid:\t{parent}\n")
                (entry / "task" / str(pid) / "children").write_text(children)
            with patch.object(audit, "PROC", proc):
                self.assertEqual({entry.name for entry in audit.process_tree(40)}, {"40", "41", "42"})


if __name__ == "__main__":
    unittest.main()
