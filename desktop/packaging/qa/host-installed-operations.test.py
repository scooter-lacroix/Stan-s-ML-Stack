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


class NamedReviewProjectionTest(unittest.TestCase):
    def setUp(self):
        self.win = HOST.NativeWindow.__new__(HOST.NativeWindow)
        self.win.assert_target = Mock()
        self.win.geometry = Mock(return_value=(16, 16, 1600, 1000))
        self.roles = types.SimpleNamespace(**{role: role for role in (
            "DIALOG", "SECTION", "LIST", "LIST_ITEM", "TEXT", "STATIC", "LABEL", "PARAGRAPH",
            "HEADING", "STATUS_BAR", "PUSH_BUTTON")})
        self.win.atspi = types.SimpleNamespace(Role=self.roles,
            StateType=types.SimpleNamespace(SHOWING="showing", VISIBLE="visible", ENABLED="enabled", SENSITIVE="sensitive"),
            CoordType=types.SimpleNamespace(SCREEN="screen"),
            ScrollType=types.SimpleNamespace(ANYWHERE="anywhere"),
            Text=types.SimpleNamespace(get_text=Mock(side_effect=lambda node, start, end: node.value[start:end]),
                get_range_extents=Mock(side_effect=lambda node, _start, _end, _coord: node.range)))
        self.win.x = Mock()
        self.root = self.node("SECTION", "main")
        self.win.application = self.root
        self.review = self.append(self.root, self.node("DIALOG", "dialog", "Review installation"))
        self.set_rect(self.review, 30, 40, 550, 300)
        self.list = self.append(self.review, self.node("LIST", "ol", "Exact command", "host-op-command-list"))
        self.item = self.append(self.list, self.node("LIST_ITEM", "li"))
        self.code = self.append(self.item, self.node("SECTION", "code", value=HOST.MANUAL_COMMAND))
        self.close = self.append(self.review, self.node("PUSH_BUTTON", "button", "Close"))

    def node(self, role, tag, name="", element_id=None, *, value=None, source="WebKitGTK"):
        child = Mock(children=[], value=value)
        child.get_role.return_value = getattr(self.roles, role)
        child.get_name.return_value = name
        child.get_attributes.return_value = {"toolkit": source, "tag": tag, "id": element_id}
        child.states = {"showing", "visible", "enabled", "sensitive"}
        child.get_state_set.return_value.contains.side_effect = lambda flag: flag in child.states
        child.get_child_count.side_effect = lambda: len(child.children)
        child.get_child_at_index.side_effect = lambda i: child.children[i]
        child.get_parent.return_value = None
        child.get_text_iface.return_value = child if value is not None else None
        child.get_character_count.side_effect = lambda: len(child.value)
        self.set_rect(child, 45, 60, 300, 20)
        child.range = types.SimpleNamespace(x=45, y=60, width=260, height=20)
        return child

    @staticmethod
    def set_rect(node, x, y, width, height):
        node.get_component_iface.return_value.get_extents.return_value = types.SimpleNamespace(
            x=x, y=y, width=width, height=height)

    @staticmethod
    def append(parent, node):
        parent.children.append(node)
        node.get_parent.return_value = parent
        return node

    def test_literal_code_read_is_only_inside_exact_named_owned_review(self):
        foreign = self.append(self.root, self.node("DIALOG", "dialog", "Other"))
        self.append(foreign, self.node("PUSH_BUTTON", "button", "Open terminal"))
        self.assertTrue(HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND))
        self.win.atspi.Text.get_text.assert_called_once_with(self.code, 0, len(HOST.MANUAL_COMMAND))
        labels = (self.roles.PUSH_BUTTON,)
        self.assertIs(HOST.named_review_control(self.win, "Close", labels), self.close)
        self.assertIsNone(HOST.named_review_control(self.win, "Open terminal", labels))
        terminal = self.append(self.review, self.node("PUSH_BUTTON", "button", "Open terminal"))
        self.assertIs(HOST.named_review_control(self.win, "Open terminal", labels), terminal)

    def test_nested_foreign_and_generic_lookalikes_do_not_supply_the_review(self):
        self.code.get_attributes.return_value["tag"] = "div"
        self.assertIsNone(HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND))
        self.code.get_attributes.return_value["tag"] = "code"
        self.list.get_attributes.return_value["id"] = "unrelated-list"
        self.assertIsNone(HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND))
        self.list.get_attributes.return_value["id"] = "host-op-command-list"
        self.code.get_attributes.return_value["toolkit"] = "other"
        self.assertIsNone(HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND))
        self.code.get_attributes.return_value["toolkit"] = "WebKitGTK"
        self.code.get_parent.return_value = self.review
        with self.assertRaisesRegex(HOST.Unverified, "^expected-owned-review-code$"):
            HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND)
        self.win.atspi.Text.get_text.assert_not_called()

    def test_noncanonical_or_ambiguous_displayed_argv_never_qualifies(self):
        for line in [HOST.MANUAL_COMMAND + " --reviewed-target", HOST.MANUAL_COMMAND.replace(HOST.ENV_NAME, "Other"),
                     HOST.MANUAL_COMMAND.replace(" --env", "  --env")]:
            self.code.value = line
            with self.assertRaisesRegex(HOST.Unverified, "^wrong-owned-review-command$"):
                HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND)
        self.append(self.item, self.node("SECTION", "code", value=HOST.MANUAL_COMMAND))
        with self.assertRaisesRegex(HOST.Unverified, "^ambiguous-owned-review-command$"):
            HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND)

    def test_single_static_provider_child_and_bounded_visible_geometry(self):
        self.code.get_text_iface.return_value = None
        # Accessible-name-only lookalike is intentionally not a visible command.
        self.code.get_name.return_value = HOST.MANUAL_COMMAND
        self.assertIsNone(HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND))
        text = self.append(self.code, self.node("STATIC", "", value=HOST.MANUAL_COMMAND))
        self.assertTrue(HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND))
        self.win.atspi.Text.get_text.assert_called_once_with(text, 0, len(HOST.MANUAL_COMMAND))
        component = self.code.get_component_iface.return_value
        text.range.x = 1600
        self.assertIsNone(HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND))
        component.scroll_to.assert_called_once_with("anywhere")
        text.range.x = 50
        text.states.remove("visible")
        self.assertIsNone(HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND))
        text.value = "x" * 181
        with self.assertRaisesRegex(HOST.Unverified, "^owned-review-command-bound$"):
            HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND)

    def test_wrapped_text_range_checks_dialog_scroll_clip_not_just_window(self):
        self.code.value = HOST.ADVANCED_COMMAND
        self.code.range = types.SimpleNamespace(x=45, y=170, width=460, height=60)
        self.assertIs(HOST.exact_review_command(self.win, HOST.ADVANCED_COMMAND), self.code)
        self.win.atspi.Text.get_range_extents.assert_called_once_with(
            self.code, 0, len(HOST.ADVANCED_COMMAND), "screen")

        # UIA component box remains fully inside. Each part of the real text
        # range below clips the dialog while at least intersecting the window.
        for x, y in ((24, 170), (45, 31), (124, 170), (45, 291)):
            with self.subTest(x=x, y=y):
                self.code.range.x, self.code.range.y = x, y
                self.assertIsNone(HOST.exact_review_command(self.win, HOST.ADVANCED_COMMAND))
        self.code.range = None
        self.assertIsNone(HOST.exact_review_command(self.win, HOST.ADVANCED_COMMAND))

    def test_scroll_can_reveal_text_range_without_changing_literal_or_owner(self):
        self.code.range.y = 335
        component = self.code.get_component_iface.return_value
        component.scroll_to.side_effect = lambda _: setattr(self.code.range, "y", 150)
        self.assertIs(HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND), self.code)
        component.scroll_to.assert_called_once_with("anywhere")

    def test_reveal_action_rechecks_same_command_even_when_scrolled_out(self):
        terminal = self.append(self.review, self.node("PUSH_BUTTON", "button", "Open terminal"))
        terminal.states.remove("showing")
        scope = self.review, HOST.MANUAL_COMMAND, self.code
        log = []

        def on_scroll(_):
            terminal.states.add("showing")
            self.code.range.y = 20  # scrolling to button clips, literal stays intact.
            log.append("scroll")

        terminal.get_component_iface.return_value.scroll_to.side_effect = on_scroll
        self.win.x.side_effect = lambda *_: log.append("input")
        HOST.use_review_action(self.win, scope, "Open terminal", before_click=lambda: log.append("marker"))
        self.assertEqual(log, ["scroll", "marker", "input"])
        self.win.atspi.Text.get_text.assert_called_once_with(self.code, 0, len(HOST.MANUAL_COMMAND))

    def test_unready_or_changed_confirmation_never_requests_input(self):
        scope = self.review, HOST.MANUAL_COMMAND, self.code
        for flag in ("enabled", "sensitive", "visible"):
            self.close.states.remove(flag)
            self.assertIsNone(HOST.review_action(self.win, self.review, "Close"))
            self.close.states.add(flag)
        component = self.close.get_component_iface.return_value
        updates = (
            ("owned-review-action-moved-or-unavailable", lambda: self.close.states.remove("showing")),
            ("owned-review-action-moved-or-unavailable", lambda: self.set_rect(self.close, 45, 335, 300, 20)),
            ("wrong-owned-review-command", lambda: setattr(self.code, "value", HOST.ADVANCED_COMMAND)),
            ("owned-install-review-command-changed", lambda: self.item.children.__setitem__(
                slice(None), [self.node("SECTION", "code", value=HOST.MANUAL_COMMAND)])),
            ("owned-install-review-changed", lambda: self.root.children.remove(self.review)),
        )
        for reason, update in updates:
            with self.subTest(reason=reason):
                def mutate(_):
                    update()
                    self.item.children[0].get_parent.return_value = self.item

                component.scroll_to.side_effect = mutate
                marker = Mock()
                with self.assertRaisesRegex(HOST.Unverified, "^" + reason + "$"):
                    HOST.use_review_action(self.win, scope, "Close", before_click=marker)
                marker.assert_not_called()
                self.win.x.assert_not_called()
                self.close.states.add("showing")
                self.set_rect(self.close, 45, 60, 300, 20)
                self.code.value = HOST.MANUAL_COMMAND
                self.item.children[:] = [self.code]
                self.root.children[:] = [self.review]

    def test_scope_rejects_unfocused_or_unowned_window_before_projection(self):
        self.win.assert_target.side_effect = HOST.Unverified("owned-window-input-boundary")
        with self.assertRaisesRegex(HOST.Unverified, "^owned-window-input-boundary$"):
            HOST.exact_review_command(self.win, HOST.MANUAL_COMMAND)
        self.win.atspi.Text.get_text.assert_not_called()
        self.review.get_role.assert_not_called()


if __name__ == "__main__":
    unittest.main()
