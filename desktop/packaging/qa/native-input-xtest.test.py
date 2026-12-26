import importlib.util
import pathlib
import unittest
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location("native_xtest", pathlib.Path(__file__).with_name("native-input-xtest.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class FixedActionTests(unittest.TestCase):
    def driver(self):
        x = object.__new__(m.OwnedX11)
        x.d, x.screen, x.initial = 1, 0, (16, 16, 1600, 960)
        x.points = {"components": (20, 30), "overview": (80, 90)}
        x.guard = Mock()
        x.roundtrip = Mock()
        x.motion = Mock(return_value=1)
        x.button = Mock(return_value=1)
        x.root, x.window = 1, 3
        x.pointer_owned = Mock(return_value=True)
        x.top = Mock(return_value=7)
        x.sync = Mock(return_value=1)
        x.errors = 0
        x.pressed_state = Mock(return_value=(set(), set()))
        x.press = Mock()
        x.key = Mock(return_value=1)
        x.codes = {"Control_L": 37,"Tab":23,"r":27,"o":32,"c":54,"m":58,"a":38,"BackSpace":22}
        return x

    def test_navigate_exact_point_and_binding(self):
        x = self.driver()
        self.assertEqual([v["kind"] for v in x.dispatch("components")], ["components"])
        x.motion.assert_called_once_with(1, 0, 36, 46, 0)
        self.assertEqual(x.guard.call_count, 4)
        self.assertEqual(x.button.call_count, 2)

    def test_pointer_occlusion_refuses_before_button(self):
        x = self.driver()
        x.pointer_owned.return_value = False
        with self.assertRaises(m.Refused):
            x.dispatch("components")
        x.button.assert_not_called()

    def test_guard_refuses_before_any_input_and_arbitrary_actions_never_admitted(self):
        x = self.driver()
        x.guard.side_effect = m.Refused()
        for action in ("components", "type", "clear", "overview", "shell", "type-secret"):
            with self.assertRaises(m.Refused):
                x.dispatch(action)
        x.motion.assert_not_called()
        x.button.assert_not_called()
        x.press.assert_not_called()
        x.key.assert_not_called()

    def test_fixed_keys_only_and_onsets(self):
        x = self.driver()
        times = x.dispatch("type")
        self.assertEqual([v["kind"] for v in times], ["focus", "type"])
        self.assertLessEqual(int(times[0]["ns"]), int(times[1]["ns"]))
        self.assertEqual([c.args[0] for c in x.press.call_args_list], list(("Tab", "r", "o", "c", "m")))
        x.press.reset_mock()
        self.assertEqual([v["kind"] for v in x.dispatch("clear")], ["clear"])
        self.assertEqual([c.args[0] for c in x.press.call_args_list], ["a", "BackSpace"])
        self.assertEqual([c.args for c in x.key.call_args_list], [(1, 37, 1, 0), (1, 37, 0, 0)])

    def test_actual_pointer_chain_requires_owned_client_not_frame_sibling(self):
        x = self.driver()
        del x.pointer_owned
        x.top.return_value=2
        parents={2:1,3:2,4:3,5:2}
        x.parent=Mock(side_effect=lambda child:parents[child])
        owned={1:2,2:3,3:4,4:0}
        x.pointer_state=Mock(side_effect=lambda current:(36,46,owned[current],0))
        self.assertTrue(x.pointer_owned(36,46))
        sibling={1:2,2:5,5:0}
        x.pointer_state.side_effect=lambda current:(36,46,sibling[current],0)
        self.assertFalse(x.pointer_owned(36,46))
        x.pointer_state.side_effect=lambda current:(37 if current==2 else 36,46,owned[current],0)
        with self.assertRaises(m.Refused):
            x.pointer_owned(36,46)

    def test_key_failure_releases_every_successful_down_only_and_no_later_press(self):
        x=self.driver()
        del x.press
        # Ctrl down, A down, A up fails; both successful downs must receive
        # release-only cleanup even if the first cleanup call also fails.
        x.key.side_effect=[1,1,0,0,1]
        x.pressed_state.side_effect=[({37,38},set()),(set(),set())]
        with self.assertRaises(m.Refused) as failure:
            x.dispatch("clear")
        self.assertNotIsInstance(failure.exception,m.CleanupUncertain)
        self.assertEqual([c.args for c in x.key.call_args_list],
                         [(1,37,1,0),(1,38,1,0),(1,38,0,0),(1,37,0,0),(1,38,0,0)])

    def test_button_release_failure_is_explicitly_uncertain_and_no_new_press(self):
        x=self.driver()
        x.button.side_effect=[1,0,0]
        x.pressed_state.side_effect=[(set(),{1}),(set(),{1})]
        with self.assertRaises(m.CleanupUncertain):
            x.dispatch("components")
        self.assertEqual([c.args for c in x.button.call_args_list],[(1,1,1,0),(1,1,0,0),(1,1,0,0)])

    def test_tab_focus_transfer_refuses_before_any_text(self):
        x=self.driver()
        del x.press
        # Initial ownership is valid. Tab's press/release can move focus;
        # the next guard must fail before even the first letter.
        x.guard.side_effect=[None,m.Refused()]
        with self.assertRaises(m.Refused):
            x.dispatch("type")
        self.assertEqual([c.args for c in x.key.call_args_list],[(1,23,1,0),(1,23,0,0)])
        self.assertEqual(x.guard.call_count,2)

    def test_focus_loss_after_first_letter_stops_remaining_text(self):
        x=self.driver()
        del x.press
        x.guard.side_effect=[None,None,m.Refused()]
        with self.assertRaises(m.Refused):
            x.dispatch("type")
        self.assertEqual([c.args for c in x.key.call_args_list],
                         [(1,23,1,0),(1,23,0,0),(1,27,1,0),(1,27,0,0)])

    def test_clear_focus_transfer_refuses_before_backspace(self):
        x=self.driver()
        del x.press
        x.guard.side_effect=[None,m.Refused()]
        with self.assertRaises(m.Refused):
            x.dispatch("clear")
        self.assertEqual([c.args for c in x.key.call_args_list],
                         [(1,37,1,0),(1,38,1,0),(1,38,0,0),(1,37,0,0)])


if __name__ == "__main__":
    unittest.main()
