"""Scope/challenge tests; not an installed UI or model IPC fixture."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from models_installed import EMPTY, ZERO, blocked_store, expect_empty, private_parent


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

    def test_only_same_observation_with_both_fixed_copy_and_zero_verifies_recovery(self):
        def view(empty=False, zero=False, read_error=False, loading=False, offscreen=()):
            visible = dict(empty=empty, zero=zero, readError=read_error, loading=loading, retry=read_error)
            return {key: {"showing": showing, "inViewport": showing and key not in offscreen}
                    for key, showing in visible.items()}

        def wait_once(probe, reason, timeout):
            self.assertEqual(timeout, 12)
            require(probe(), reason)

        cases = [
            ([view(read_error=True)], "models-retry-empty-copy", "model-empty-state-not-visible"),
            ([view(empty=True), view(empty=True)], "models-retry-zero-summary", "model-zero-summary-not-visible"),
            ([view(empty=True), view(zero=True)], "models-retry-zero-summary", "model-zero-summary-not-visible"),
            ([view(empty=True), view(empty=True, zero=True, read_error=True)], "models-retry-zero-summary", "model-zero-summary-not-visible"),
            ([view(empty=True), view(empty=True, zero=True, loading=True)], "models-retry-zero-summary", "model-zero-summary-not-visible"),
            ([view(empty=True), view(empty=True, zero=True, offscreen=("zero",))], "models-retry-zero-summary", "model-zero-summary-not-visible"),
            ([view(empty=True), view(empty=True, zero=True)], "models-retry-zero-summary", None),
        ]
        for observations, stage, error in cases:
            with self.subTest(stage=stage, error=error, observations=observations):
                window = Mock(evidence={})
                window.fixed_text_witnesses.side_effect = observations
                checkpoint = Mock()

                def expect():
                    expect_empty(window, ("text",), ("button",), "models-retry", checkpoint, wait_once)

                if error:
                    with self.assertRaisesRegex(RuntimeError, "^" + error + "$"):
                        expect()
                else:
                    expect()
                checkpoint.assert_called_with(stage)
                self.assertEqual(window.evidence["modelEmptyView"]["current"], observations[-1])
                expected = window.fixed_text_witnesses.call_args.args[0]
                self.assertEqual(expected["empty"], (EMPTY, ("text",), False))
                self.assertEqual(expected["zero"], (ZERO, ("text",), True))


if __name__ == "__main__":
    unittest.main()
