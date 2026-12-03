"""Test the installed receipt's policy and failure paths, not native input."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from inference_installed import DESTINATIONS, FLATPAK_OFFLINE, MISSING_RUNTIME, NO_BASELINE, NO_VERIFIED_RUNTIME
from inference_installed import operate, paths_without_runtime_or_models, selected_source


def require(value, code):
    if not value:
        raise ValueError(code)
    return value


def wait_for(probe, code, **_):
    return require(probe(), code)


class TestReadOnlyPolicy(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.stage = self.root / "package"
        self.home = self.stage / "home"
        self.home.mkdir(parents=True)
        self.env = {"HOME": str(self.home), "XDG_DATA_HOME": str(self.root / "data")}

    def test_exact_opt_in_is_not_truthy_across_sha_change(self):
        head = "a" * 40
        self.assertFalse(selected_source(None, head))
        self.assertFalse(selected_source("b" * 40, head))
        self.assertTrue(selected_source(head, head))

    def test_no_existing_store_or_symlink_escape(self):
        for mode in ("appimage", "flatpak"):
            with self.subTest(mode=mode):
                runtime, models = paths_without_runtime_or_models(self.root, self.stage, mode, self.env, require)
                self.assertFalse(runtime.exists())
                models.parent.mkdir(parents=True, exist_ok=True)
                models.touch()
                with self.assertRaisesRegex(ValueError, "unexpected-local-assets"):
                    paths_without_runtime_or_models(self.root, self.stage, mode, self.env, require)
                models.unlink()
                models.symlink_to("/nonexistent-unowned-models")
                with self.assertRaisesRegex(ValueError, "private-state-scope"):
                    paths_without_runtime_or_models(self.root, self.stage, mode, self.env, require)

    def test_action_sequence_and_unverified_paths_fail_closed(self):
        for flatpak in (False, True):
            with self.subTest(flatpak=flatpak):
                window = FakeWindow(flatpak)
                result = self.exercise(window, flatpak)
                self.assertEqual(window.visits, ["services", "playground", "tuning", "services"])
                self.assertEqual(window.pointer_actions, ["Send prompt"])
                self.assertTrue(result["nativeSendAttemptInert"])
                self.assertFalse(result["liveInferenceTested"])
                self.assertEqual(list(window.evidence.get("inferenceInventoryStatus", {})),
                                 [] if flatpak else ["first", "reopened"])
        for fault, code in (("enabled-send", "inference-unready-send-enabled"),
                            ("accepts-text", "inference-unready-prompt-accepted-text"),
                            ("tuning-review", "inference-unqualified-benchmark-or-profile-exposed"),
                            ("no-native-baseline", "inference-tuning-native-baseline-proof-missing"),
                            ("unsettled-native-inventory", "inference-inventory-not-stable"),
                            ("duplicate-link", "inference-menu-destination-ambiguous")):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, code):
                self.exercise(FakeWindow(False, fault), False)

    def exercise(self, window, flatpak):
        return operate(window, self.root, self.stage, "flatpak" if flatpak else "appimage",
                       self.env, lambda _step: None, require, wait_for)


class FakeWindow:
    """Strict scripted AT-SPI observations, confined to tests in this file."""
    def __init__(self, flatpak, fault=None):
        self.flatpak, self.fault = flatpak, fault
        self.route, self.active, self.open, self.count = "", "", False, 0
        self.visits, self.pointer_actions = [], []
        self.evidence = {}
        states = {name: name for name in ("SHOWING", "ENABLED", "SENSITIVE", "EDITABLE", "FOCUSED")}
        roles = {name: name for name in ("TEXT", "STATUS_BAR", "LINK", "PUSH_BUTTON", "HEADING", "ENTRY")}
        self.atspi = SimpleNamespace(StateType=SimpleNamespace(**states), Role=SimpleNamespace(**roles),
                                     ScrollType=SimpleNamespace(ANYWHERE=None))

    def find_control(self, label, kinds):
        target = "This Flatpak app" if self.flatpak else "This native Linux app"
        shown = {
            "services": ["Inference services", target, "No service running"]
            + ([FLATPAK_OFFLINE, "Your model library"] if self.flatpak else
               ["Runtime inventory", MISSING_RUNTIME, "Review service launch"]),
            "playground": ["Playground", target,
                           FLATPAK_OFFLINE if self.flatpak else "No managed local service is ready. Start one from Inference services.",
                           "Start a ready local service to send a prompt.", "Prompt", "Send prompt",
                           "No messages yet. Try a short question to check your local setup."],
            "tuning": ["Benchmark & Tune"] + ([target, FLATPAK_OFFLINE] if self.flatpak else
                      ["No eligible local benchmark", "Refresh eligible models"]
                      + ([] if self.fault == "no-native-baseline" else [NO_BASELINE])
                      + (["Review benchmark"] if self.fault == "tuning-review" else [])),
        }
        links = [" ".join(names) for names in DESTINATIONS.values()] if self.open and "LINK" in kinds else []
        if self.fault == "duplicate-link" and links:
            links.append(DESTINATIONS["services"][0])
        if label not in ["Inference", *shown.get(self.route, []), *links]:
            return None
        if label in (x[0] for x in DESTINATIONS.values()) and "LINK" in kinds and label not in links:
            return None
        flags = {"SHOWING"}
        if label == self.active:
            flags.add("FOCUSED")
        if label == "Send prompt" and self.fault == "enabled-send":
            flags.add("ENABLED")

        def grab_focus():
            self.active = label
            # A live state query must observe the focus move.
            flags.add("FOCUSED")
            return True

        return SimpleNamespace(get_state_set=lambda: SimpleNamespace(contains=flags.__contains__),
                               get_component_iface=lambda: SimpleNamespace(scroll_to=lambda _: None, grab_focus=grab_focus),
                               get_text_iface=lambda: SimpleNamespace(get_character_count=lambda: self.count))

    def fixed_text_witnesses(self, expected):
        require(self.route == "services" and not self.flatpak and expected == {
            "settled": (NO_VERIFIED_RUNTIME, ("STATUS_BAR",), True),
        }, "unexpected-fixed-inference-status-query")
        actual = self.fault != "unsettled-native-inventory"
        return {"settled": {"projection": "statusText" if actual else "none",
                            "showing": actual, "inViewport": actual}}

    def disclosure(self, label):
        require(label == "Inference", "unexpected-disclosure")
        return self.find_control(label, ("PUSH_BUTTON",))

    def assert_target(self):
        pass

    def keys(self, key):
        require(key == "Return", "unexpected-native-key")
        if self.active == "Inference":
            self.open = not self.open
        else:
            match = [route for route, labels in DESTINATIONS.items() if self.active == " ".join(labels)]
            require(self.open and len(match) == 1, "unexpected-native-menu-key")
            self.route = match[0]
            self.visits.append(self.route)
            self.open = False

    def x(self, command, _modifiers, _separator, _text):
        require(command == "type" and self.active == "Prompt", "unexpected-keyboard-input")
        if self.fault == "accepts-text":
            self.count = 1

    def click(self, label, *_):
        self.pointer_actions.append(label)


if __name__ == "__main__":
    unittest.main()
