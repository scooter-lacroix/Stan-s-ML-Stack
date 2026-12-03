"""Scope/challenge tests; not an installed UI or model IPC fixture."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from models_installed import blocked_store, private_parent


def require(value, reason):
    if not value:
        raise RuntimeError(reason)


class ModelSmokeScope(unittest.TestCase):
    def test_exclusive_marker_removed_even_on_action_failure(self):
        with TemporaryDirectory() as raw:
            workspace = Path(raw).resolve(strict=True)
            private = workspace / "private"
            private.mkdir(mode=0o700)
            parent = private_parent(workspace, private / "app", require)
            model = parent / "models-v1"
            with self.assertRaisesRegex(RuntimeError, "observed action failed"):
                with blocked_store(model, require):
                    self.assertTrue(model.is_file())
                    with self.assertRaises(FileExistsError):
                        with blocked_store(model, require):
                            self.fail("Existing fixture should not be accepted")
                    raise RuntimeError("observed action failed")
            self.assertFalse(model.exists())
            model.mkdir(mode=0o700)
            with self.assertRaises(FileExistsError):
                with blocked_store(model, require):
                    self.fail("Existing model root should not be accepted")
            self.assertTrue(model.is_dir())

    def test_rejects_redirect_before_touching_target(self):
        with TemporaryDirectory() as root, TemporaryDirectory() as other:
            workspace, outside = (Path(p).resolve(strict=True) for p in (root, other))
            attached = workspace / "redirect"
            attached.symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "model-private-scope-parent"):
                private_parent(workspace, attached / "app", require)
            with self.assertRaisesRegex(RuntimeError, "model-private-scope"):
                private_parent(workspace, outside / "app", require)
            self.assertEqual(list(outside.iterdir()), [])

    def test_marker_cleanup_does_not_unlink_replacement(self):
        with TemporaryDirectory() as raw:
            model = Path(raw) / "models-v1"
            original = model.with_suffix(".our-file")
            with self.assertRaisesRegex(RuntimeError, "model-qa-marker-identity"):
                with blocked_store(model, require):
                    model.rename(original)
                    model.write_bytes(b"unrelated")
            self.assertEqual(model.read_bytes(), b"unrelated")
            self.assertTrue(original.is_file())


if __name__ == "__main__":
    unittest.main()
