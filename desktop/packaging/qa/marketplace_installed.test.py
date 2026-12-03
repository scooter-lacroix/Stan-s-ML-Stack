"""Local read contracts only: no installed app, egress or renderer fixture."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from marketplace_installed import (
    CAPACITY_SUFFIX, CAPACITY_UNKNOWN, capacity_receipt, listed_size_matches, no_model_store, selected_source,
    ubuntu_26,
)


def require(fact, code):
    if not fact:
        raise RuntimeError(code)
    return fact


class QualificationContract(unittest.TestCase):
    def test_exact_opt_in_is_appimage_only_and_same_source(self):
        sha = "b" * 40
        self.assertTrue(selected_source(sha, sha, "appimage", "same-sha"))
        for bad in (
            (sha, sha, "flatpak", "same-sha"), (sha, sha, "appimage", "combined"),
            ("a" * 40, sha, "appimage", "same-sha"), ("partial", "partial", "appimage", "same-sha"),
        ):
            self.assertFalse(selected_source(*bad))

    def test_only_the_named_ubuntu_release_is_eligible(self):
        self.assertTrue(ubuntu_26('NAME="Ubuntu"\nID=ubuntu\nVERSION_ID="26.04"\n'))
        self.assertFalse(ubuntu_26('ID=ubuntu\nVERSION_ID="24.04"\n'))
        self.assertFalse(ubuntu_26('ID=debian\nVERSION_ID="26.04"\n'))
        self.assertFalse(ubuntu_26('ID=ubuntu\nID=debian\nVERSION_ID="26.04"\n'))

    def test_capacity_is_observed_or_unknown_without_a_gpu_claim(self):
        for prefix, expected in (
            (CAPACITY_UNKNOWN, {"basis": "unavailable", "displayedAmount": None, "unit": None}),
            ("Estimated available host RAM was 9.25 GiB. Cgroup headroom was not included.",
             {"basis": "hostAvailable", "displayedAmount": "9.25", "unit": "GiB"}),
            ("The lower of estimated available host RAM and visible cgroup headroom was 0 B.",
             {"basis": "systemAndProcessLimit", "displayedAmount": "0", "unit": "B"}),
        ):
            self.assertEqual(capacity_receipt(prefix + CAPACITY_SUFFIX), expected)
            self.assertIsNone(capacity_receipt(prefix))
        self.assertIsNone(capacity_receipt("GPU passed." + CAPACITY_SUFFIX))
        self.assertIsNone(capacity_receipt("The smaller of free system RAM and the remaining process allowance was 0 B."
                                           + CAPACITY_SUFFIX))
        self.assertIsNone(capacity_receipt("Estimated available host RAM was -9 GiB. Cgroup headroom was not included."
                                           + CAPACITY_SUFFIX))

    def test_browse_only_row_means_listed_file_size_not_ram_or_download(self):
        q4 = 397_808_192
        self.assertTrue(listed_size_matches("379.4 MiB total listed file size", q4))
        self.assertTrue(listed_size_matches("379.4 MiB (397,808,192 bytes) total listed file size", q4))
        for wrong in (
            "379.4 MiB download",
            "379.4 MiB total listed file size · 967 MiB estimated RAM",
            "379.4 MiB (397,808,193 bytes) total listed file size",
            "379.5 MiB total listed file size",
            "Full listed file size unavailable",
        ):
            self.assertFalse(listed_size_matches(wrong, q4))

    def test_deterministic_installed_failure_never_invokes_external_check(self):
        spec = importlib.util.spec_from_file_location(
            "host_operations", Path(__file__).with_name("host-installed-operations.py")
        )
        host = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(host)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = "a" * 40
            output = directory / "receipt.json"
            options = SimpleNamespace(package="appimage", mode="same-sha", package_source=source,
                                      companion_source=source, qualify_marketplace_at=source, output=output)
            with patch.object(host, "qualify_external_marketplace") as external:
                self.assertEqual(host.probe(options, directory), 1)
            external.assert_not_called()
            observed = json.loads(output.read_text(encoding="ascii"))
            self.assertEqual(observed["reason"], "private-package-stage-missing")
            self.assertEqual(observed["externalMarketplace"], {
                "status": "notRun", "contractVersion": 2, "reason": "deterministic-qualification-incomplete",
            })

    def test_watch_rejects_a_transient_model_root_and_not_unrelated_app_state(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            root = parent / "models-v1"
            receipt = {}
            with self.assertRaisesRegex(ValueError, "^expected external failure$"):
                with no_model_store(parent, require, receipt):
                    (parent / "ordinary-layout-state").touch()
                    raise ValueError("expected external failure")
            self.assertEqual(receipt, {"modelStoreUntouched": True})
            unsafe = {}
            with self.assertRaisesRegex(RuntimeError, "^market-model-store-written$"):
                with no_model_store(parent, require, unsafe):
                    root.mkdir()
                    root.rmdir()
            self.assertEqual(unsafe, {})
            self.assertFalse(root.exists())
            root.mkdir()
            with self.assertRaisesRegex(RuntimeError, "^market-model-store-already-exists$"):
                with no_model_store(parent, require):
                    pass


if __name__ == "__main__":
    unittest.main()
