"""Check exact WebKitGTK Summary classification without an installed display."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SPEC = importlib.util.spec_from_file_location(
    "host_operations", Path(__file__).with_name("host-installed-operations.py"))
HOST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HOST)


class Node:
    def __init__(self, kind, label, flags=(), children=(), tag="", toolkit="WebKitGTK"):
        self.kind, self.label = kind, label
        self.flags, self.children, self.tag, self.toolkit = set(flags), children, tag, toolkit

    def get_role(self):
        return self.kind

    def get_name(self):
        return self.label

    def get_attributes(self):
        return {"tag": self.tag, "toolkit": self.toolkit}

    def get_child_count(self):
        return len(self.children)

    def get_child_at_index(self, index):
        return self.children[index]

    def get_state_set(self):
        return SimpleNamespace(contains=self.flags.__contains__)


class Disclosure(unittest.TestCase):
    def setUp(self):
        self.win = HOST.NativeWindow.__new__(HOST.NativeWindow)
        kinds = ("UNKNOWN", "PUSH_BUTTON", "TOGGLE_BUTTON", "TEXT", "STATIC", "LABEL", "PARAGRAPH")
        self.flags = ("SHOWING", "FOCUSABLE", "ENABLED")
        self.win.atspi = SimpleNamespace(Role=SimpleNamespace(**{k: k for k in kinds}),
                                         StateType=SimpleNamespace(**{k: k for k in self.flags}))
        self.win.evidence = {}

    def select(self, *children, label="Inference"):
        self.win.application = Node("FRAME", "", children=children)
        # Preserve the real matcher and uniqueness logic, but no wall-clock retries.
        with patch.object(HOST, "wait_for", side_effect=lambda probe, why, _: HOST.require(probe(), why)):
            return self.win.disclosure(label)

    def test_54_unknown_is_only_allowed_as_exact_owned_html_summary(self):
        summary = Node("UNKNOWN", "Inference", self.flags, tag="summary")
        self.assertIs(self.select(summary), summary)
        self.assertEqual(self.win.evidence["lastDisclosure"], {
            "namedRole": False, "summaryTag": True, "summaryLabel": True, "showingFocusable": True,
        })

    def test_label_children_or_exact_original_glyph_are_supported(self):
        child = Node("STATIC", "Inference")
        for label, children in (("", [child]), ("Inference⌄", []), ("Inference ⌄", [])):
            with self.subTest(label=label):
                summary = Node("UNKNOWN", label, self.flags, children, tag="summary")
                self.assertIs(self.select(summary), summary)

    def test_bad_tag_toolkit_or_unavailable_controls_dont_become_click_targets(self):
        rejected = [
            Node("UNKNOWN", "Inference", self.flags, tag="div"),
            Node("UNKNOWN", "Inference", self.flags, tag="summary", toolkit="OtherToolkit"),
            Node("UNKNOWN", "Inference", self.flags[:2], tag="summary"),
            Node("UNKNOWN", "Inference", self.flags[1:], tag="summary"),
            Node("UNKNOWN", "Inference services", self.flags, tag="summary"),
        ]
        with self.assertRaisesRegex(HOST.Unverified, "^expected-owned-disclosure$"):
            self.select(*rejected)
        self.assertFalse(self.win.evidence["lastDisclosure"]["showingFocusable"])

    def test_explicit_supported_legacy_role_and_advanced_disclosure_are_not_broadened(self):
        legacy = Node("PUSH_BUTTON", "Inference", self.flags)
        self.assertIs(self.select(legacy), legacy)
        advanced = Node("UNKNOWN", "Advanced installer settings", self.flags, tag="summary")
        self.assertIs(self.select(legacy, advanced, label="Advanced installer settings"), advanced)
        twin = Node("UNKNOWN", "Inference", self.flags, tag="summary")
        with self.assertRaisesRegex(HOST.Unverified, "^ambiguous-owned-control$"):
            self.select(legacy, twin)


if __name__ == "__main__":
    unittest.main()
