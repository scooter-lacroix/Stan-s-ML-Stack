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

    def covered_result(self, heading, absent=None, conflict=None):
        roles = types.SimpleNamespace(**{role: role for role in (
            "TEXT", "STATIC", "LABEL", "PARAGRAPH", "STATUS_BAR", "HEADING", "PUSH_BUTTON", "LANDMARK", "SECTION")})
        window = Mock(evidence={}, assert_target=Mock())
        window.atspi = types.SimpleNamespace(Role=roles, ScrollType=types.SimpleNamespace(TOP_EDGE=1))
        title, landmark = Mock(), Mock()
        title.get_role.return_value = roles.HEADING
        title.get_parent.return_value = landmark
        landmark.get_role.return_value = roles.LANDMARK
        window.find_control.return_value = title
        window.visible_text.side_effect = lambda node: heading if node in (landmark, title) else ""
        labels = {}

        def facts(expected, *, subtree):
            self.assertIs(subtree, landmark, "Only the named owned result landmark may supply facts")
            labels.update({key: label for key, (label, _, _) in expected.items()})
            present = (set(expected) - {absent, "genericFailure", "unknownTarget"}) | {conflict}
            return {key: {"projection": "text" if key in present else "none", "showing": key in present,
                          "inViewport": key in present and key != "settled"} for key in expected}

        window.fixed_text_witnesses.side_effect = facts
        return window, labels

    @staticmethod
    def bounded_wait(probe, reason, timeout=None):
        for _ in range(3):
            result = probe()
            if result:
                return result
        raise HOST.Unverified(reason)

    def test_benchmark_requires_the_honest_summary_duration_and_exit(self):
        window, labels = self.covered_result("GPU capability")
        result = HOST.check_receipt("benchmark", {"kind": "benchmark", "name": "gpu-capability",
                                    "success": False, "exitCode": 1, "durationMs": 37}, "same-sha")
        with patch.object(HOST, "wait_for", self.bounded_wait):
            HOST.verify_visible_result(window, "GPU capability", "benchmark", result, Mock())
        proof = window.evidence["hostCheckVisibility"]["benchmark"]
        self.assertEqual(proof["companion"], result)
        self.assertTrue(proof["observedResult"])
        self.assertEqual(labels["outcome"], "Benchmark did not complete")
        self.assertEqual(labels["duration"], "CLI-reported duration: 37 ms.")
        self.assertEqual(labels["exit"], "This operation did not install or update software. Exit code: 1.")

    def test_core_retains_genuine_receipt_even_if_exact_visible_fact_is_missing(self):
        result = HOST.check_receipt("core", {"kind": "core", "mode": "full", "items": 6,
                                    "detected": 0, "missing": 6, "exitCode": 1, "notAnEvidenceField": "raw"},
                                    "same-sha")
        window, labels = self.covered_result("Core checks", absent="counts")
        stage = Mock()
        with patch.object(HOST, "wait_for", self.bounded_wait):
            with self.assertRaisesRegex(HOST.Unverified, "^host-check-required-visible-fact-not-proved$"):
                HOST.verify_visible_result(window, "Core checks", "core", result, stage)
        proof = window.evidence["hostCheckVisibility"]["core"]
        self.assertFalse(proof["observedResult"])
        self.assertEqual(proof["companion"]["exitCode"], 1)
        self.assertNotIn("notAnEvidenceField", proof["companion"])
        self.assertEqual(proof["facts"]["counts"]["projection"], "none")
        self.assertEqual(labels["counts"], "0 detected · 6 not detected")
        stage.assert_called_with("host-check-core-visible-counts")

    def test_wrong_target_and_inconsistent_receipt_never_become_success(self):
        raw = {"kind": "core", "mode": "full", "items": 6, "detected": 0, "missing": 6, "exitCode": 0}
        with self.assertRaisesRegex(HOST.Unverified, "^host-check-companion-verify-shape$"):
            HOST.check_receipt("core", raw, "same-sha")
        raw["exitCode"] = 1
        window, _ = self.covered_result("Core checks", conflict="unknownTarget")
        with patch.object(HOST, "wait_for", self.bounded_wait):
            with self.assertRaisesRegex(HOST.Unverified, "^host-check-result-conflicting-terminal-state$"):
                HOST.verify_visible_result(window, "Core checks", "core", raw, Mock())
        self.assertFalse(window.evidence["hostCheckVisibility"]["core"]["observedResult"])

    def test_exact_text_outside_the_named_result_ancestor_is_not_evidence(self):
        window, _ = self.covered_result("Core checks")
        window.find_control.return_value.get_parent.return_value = None
        result = {"kind": "core", "mode": "full", "items": 6, "detected": 0, "missing": 6, "exitCode": 1}
        with patch.object(HOST, "wait_for", self.bounded_wait):
            with self.assertRaisesRegex(HOST.Unverified, "^host-check-result-section-missing$"):
                HOST.verify_visible_result(window, "Core checks", "core", result, Mock())
        window.fixed_text_witnesses.assert_not_called()
        self.assertFalse(window.evidence["hostCheckVisibility"]["core"]["observedResult"])

    def test_inference_status_uses_explicit_fixed_status_not_a_plain_name_lookup(self):
        from inference_installed import NO_VERIFIED_RUNTIME, expect_inventory_missing
        window = Mock(evidence={}, assert_target=Mock())
        window.atspi.Role = types.SimpleNamespace(STATUS_BAR="status", TEXT="text")
        evidence = {"projection": "statusText", "showing": True, "inViewport": True}
        window.fixed_text_witnesses.return_value = {"settled": evidence}
        expect_inventory_missing(window, "reopened", self.bounded_wait)
        window.fixed_text_witnesses.assert_called_once_with({"settled": (NO_VERIFIED_RUNTIME, ("status",), True)})
        window.find_control.assert_not_called()
        self.assertEqual(window.evidence["inferenceInventoryStatus"]["reopened"], evidence)
        window.fixed_text_witnesses.return_value["settled"] = {**evidence, "inViewport": False}
        with self.assertRaisesRegex(HOST.Unverified, "^inference-inventory-not-stable$"):
            expect_inventory_missing(window, "first", self.bounded_wait)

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
