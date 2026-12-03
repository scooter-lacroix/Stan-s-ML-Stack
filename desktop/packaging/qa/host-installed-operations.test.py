"""Focused tests for scoped native X11 and the accessible text binding."""
import importlib.util
from pathlib import Path
import subprocess
import types
import unittest
from unittest.mock import Mock, patch


SPEC = importlib.util.spec_from_file_location(
    "host_operations", Path(__file__).with_name("host-installed-operations.py"))
HOST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HOST)


class HostOperationsTest(unittest.TestCase):
    def setUp(self):
        self.win = HOST.NativeWindow.__new__(HOST.NativeWindow)
        self.win.assert_process = Mock()
        self.win.pid_domain = ("10247", "2")
        self.win.package = "appimage"
        self.win.a11y_proxy = None

    def test_search_scopes_all_conditions_to_each_owned_pid(self):
        good = subprocess.CompletedProcess([], 0, b"31415\n", b"")
        empty = subprocess.CompletedProcess([], 1, b"", b"")
        with patch.object(HOST.subprocess, "run", side_effect=[empty, good]) as command:
            self.assertEqual(self.win.find_window(), "31415")
        self.win.assert_process.assert_called_once_with()
        self.assertEqual([call.args[0] for call in command.call_args_list], [
            [HOST.XDO_TOOL, "search", "--all", "--onlyvisible", "--limit", "2",
             "--pid", pid, "--name", "^Rusty Stack$"] for pid in self.win.pid_domain
        ])

    def test_search_only_empty_expected_status_is_retryable(self):
        for status, stdout, stderr in ((1, b"", b"error"), (1, b"1\n", b""), (2, b"", b"")):
            with self.subTest(status=status, stdout=stdout, stderr=stderr):
                with patch.object(HOST.subprocess, "run", return_value=subprocess.CompletedProcess(
                        [], status, stdout, stderr)):
                    with self.assertRaisesRegex(HOST.Unverified, "^private-x-search-failed$"):
                        self.win.find_window()

    def test_ownership_failure_never_reads_windows_and_pid_mismatch_refuses_input(self):
        self.win.assert_process.side_effect = HOST.Unverified("owned-native-process-identity")
        with patch.object(HOST.subprocess, "run") as command:
            with self.assertRaisesRegex(HOST.Unverified, "^owned-native-process-identity$"):
                self.win.find_window()
            command.assert_not_called()
        self.win.assert_process.side_effect = None
        self.win.id = "31415"
        with patch.object(self.win, "x", return_value="11234") as command:
            with self.assertRaisesRegex(HOST.Unverified, "^owned-window-pid-changed$"):
                self.win.assert_target()
            command.assert_called_once_with("getwindowpid", "31415")

    def test_scoped_search_does_not_pick_between_distinct_matches(self):
        with patch.object(self.win, "x", side_effect=["31415", "31416"]):
            with self.assertRaisesRegex(HOST.Unverified, "^ambiguous-owned-x-window$"):
                self.win.find_window()

    def test_failed_structured_benchmark_requires_the_actual_visible_summary(self):
        roles = types.SimpleNamespace(**{role: role for role in (
            "TEXT", "STATIC", "LABEL", "PARAGRAPH", "STATUS_BAR", "LINK", "HEADING", "PUSH_BUTTON")})
        picker = Mock()
        # Stop after diagnostics; no plan, environment, install or X side effects.
        picker.select.side_effect = [None] * len(HOST.OPERATIONS) + [RuntimeError("end of diagnostics")]
        picker.atspi = types.SimpleNamespace(Role=roles)
        evidence = {"success": False, "missing": 2, "detected": 1, "exitCode": 1, "durationMs": 37}
        with patch.object(HOST, "read_receipt", return_value=evidence):
            with self.assertRaisesRegex(RuntimeError, "^end of diagnostics$"):
                HOST.operate(picker, None, "same-sha", lambda _stage: None)
        labels = [call.args[0] for call in picker.control.call_args_list]
        self.assertIn("Benchmark did not complete", labels)
        self.assertIn("CLI-reported duration: 37 ms.", labels)
        self.assertNotIn("Check failed", labels)

    def test_same_dynamic_object_uses_text_interface_not_legacy_method(self):
        roles = types.SimpleNamespace(TEXT=1, STATIC=2, LABEL=3, PARAGRAPH=4)

        class DynamicAccessible:
            def get_name(self):
                return None

            def get_role(self):
                return roles.TEXT

            def get_text(self):
                return self

            def get_text_iface(self):
                return self

            def get_character_count(self):
                return 17

        interface = Mock(return_value="bounded   witness")
        self.win.atspi = types.SimpleNamespace(Role=roles, Text=types.SimpleNamespace(get_text=interface))
        node = DynamicAccessible()
        self.assertEqual(self.win.visible_text(node), "bounded witness")
        interface.assert_called_once_with(node, 0, 17)

    def test_exact_status_text_interface_and_child_are_observed_only_on_owned_tree(self):
        from models_installed import ZERO
        roles = types.SimpleNamespace(TEXT=1, STATIC=2, LABEL=3, PARAGRAPH=4, STATUS_BAR=5)
        self.win.atspi = types.SimpleNamespace(Role=roles, Text=types.SimpleNamespace(
            get_text=lambda node, start, count: node.value[start:count]),
            StateType=types.SimpleNamespace(SHOWING="showing"), CoordType=types.SimpleNamespace(SCREEN="screen"))
        self.win.assert_target = Mock()
        self.win.geometry = Mock(return_value=(16, 16, 1600, 1000))

        def node(kind, value, *, visible=True, x=25, name=None):
            control = Mock(value=value)
            control.get_role.return_value = kind
            control.get_name.return_value = name
            control.get_text_iface.return_value = control
            control.get_character_count.return_value = len(value)
            control.get_state_set.return_value.contains.return_value = visible
            control.get_component_iface.return_value.get_extents.return_value = types.SimpleNamespace(
                x=x, y=25, width=90, height=15)
            control.get_child_count.return_value = 0
            return control

        status = node(roles.STATUS_BAR, ZERO)
        child = node(roles.STATIC, ZERO)
        child.get_parent.return_value = status
        # An exact summary twice in one status subtree is one witness,
        # but a second independent exact node must never be silently picked.
        self.win.owned_nodes = Mock(return_value=iter((status, child)))
        expected = {"zero": (ZERO, (roles.STATUS_BAR, roles.STATIC), True)}
        self.assertEqual(self.win.fixed_text_witnesses(expected)["zero"], {
            "projection": "statusText", "showing": True, "inViewport": True,
        })
        child.get_parent.return_value = None
        self.win.owned_nodes.return_value = iter((status, child))
        with self.assertRaisesRegex(HOST.Unverified, "^ambiguous-owned-text-witness$"):
            self.win.fixed_text_witnesses(expected)

        status.get_text_iface.return_value = None
        status.get_child_count.return_value = 1
        status.get_child_at_index.return_value = child
        child.get_parent.return_value = status
        self.win.owned_nodes.return_value = iter((status, child))
        self.assertEqual(self.win.fixed_text_witnesses(expected)["zero"]["projection"], "statusChildren")

        hidden = node(roles.LABEL, ZERO, visible=False)
        offscreen = node(roles.LABEL, ZERO, x=2000)
        expected = {"zero": (ZERO, (roles.LABEL,), True)}
        self.win.owned_nodes.return_value = iter((hidden,))
        self.assertFalse(self.win.fixed_text_witnesses(expected)["zero"]["showing"])
        self.win.owned_nodes.return_value = iter((offscreen,))
        self.assertEqual(self.win.fixed_text_witnesses(expected)["zero"], {
            "projection": "text", "showing": True, "inViewport": False,
        })
        self.win.assert_target.side_effect = HOST.Unverified("owned-window-input-boundary")
        self.win.owned_nodes.reset_mock()
        with self.assertRaisesRegex(HOST.Unverified, "^owned-window-input-boundary$"):
            self.win.fixed_text_witnesses(expected)
        self.win.owned_nodes.assert_not_called()


if __name__ == "__main__":
    unittest.main()
