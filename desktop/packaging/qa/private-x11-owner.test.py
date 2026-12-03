"""Policy/ABI fixtures only; a real installed Flatpak must complete X11 qualification."""
from contextlib import redirect_stdout
import ctypes as C
import io
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import importlib.util

import private_x11_owner as XRES


SPEC = importlib.util.spec_from_file_location(
    "host_operations", Path(__file__).with_name("host-installed-operations.py"))
HOST = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HOST)


class FlatpakWindow(unittest.TestCase):
    def setUp(self):
        self.win = HOST.NativeWindow.__new__(HOST.NativeWindow)
        self.win.package = "flatpak"
        self.win.a11y_proxy = None
        self.win.owner = Path("/proc/10247")
        self.win.assert_process = Mock()
        self.win.evidence = {}

    def test_sandbox_has_no_wm_pid_but_exact_xres_can_attest_one_visible_window(self):
        with patch.object(self.win, "x", return_value="31415\n31416") as x, patch.object(
            HOST.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"01\n"),
        ) as proof:
            self.assertEqual(self.win.find_window(), "31416")
        self.assertEqual(self.win.assert_process.call_count, 2)
        x.assert_called_once_with("search", "--all", "--onlyvisible", "--limit", "9", "--name", "^Rusty Stack$")
        self.assertEqual(proof.call_args.args[0][-3:], ["10247", "31415", "31416"])
        self.assertEqual(self.win.evidence, {"flatpakX11": {"matchingTitleCount": 2, "ownedCount": 1}})

    def test_title_alone_or_lost_xres_never_gives_input_authority(self):
        self.win.id = "31415"
        for output, code in ((b"0\n", "owned-window-xres-changed"), (b"1", "xres-private-reply-invalid"),
                             (b"16\n", "xres-private-reply-invalid"), (b"1\n\n", "xres-private-reply-invalid")):
            with self.subTest(output=output), patch.object(self.win, "x", return_value="31415"), patch.object(
                HOST.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output),
            ), self.assertRaisesRegex(HOST.Unverified, f"^{code}$"):
                self.win.assert_target()

    def test_unavailable_xres_and_multiple_verified_windows_fail_closed(self):
        for status, output, code in ((4, b"", "xres-local-client-pid-unavailable"),
                                     (0, b"11\n", "ambiguous-owned-x-window")):
            with self.subTest(status=status), patch.object(self.win, "x", return_value="31415\n31416"), patch.object(
                HOST.subprocess, "run", return_value=subprocess.CompletedProcess([], status, output),
            ), self.assertRaisesRegex(HOST.Unverified, f"^{code}$"):
                self.win.find_window()

    def test_registry_requires_exact_proxy_not_namespace_alias_and_matches_native_frame(self):
        registry = Mock()
        alias, app = Mock(), Mock()
        alias.get_process_id.return_value = 2
        app.get_process_id.return_value = 5389
        registry.get_child_count.return_value = 2
        registry.get_child_at_index.side_effect = lambda index: [alias, app][index]
        self.win.atspi = Mock()
        self.win.atspi.get_desktop.return_value = registry
        self.win.assert_target = Mock()
        self.win.assert_a11y_proxy = Mock()
        self.win.flatpak_a11y_peer = Mock(return_value=None)
        self.win.frame_matches_window = Mock(return_value=False)
        self.assertIsNone(self.win.find_application())
        self.win.frame_matches_window.assert_not_called()
        self.win.flatpak_a11y_peer.return_value = (Path("/proc/5389"), (1, 2), "84", (1, 3))
        self.assertIsNone(self.win.find_application())
        self.win.frame_matches_window.assert_called_once_with(app)
        self.win.frame_matches_window.return_value = True
        self.assertIs(self.win.find_application(), app)
        self.assertEqual(self.win.evidence["flatpakAtspi"], {
            "registrationCount": 2, "directMatchCount": 0, "proxyMatchCount": 1, "verifiedFrame": True
        })

    def test_only_exact_visible_frame_with_same_geometry_is_a_witness(self):
        self.win.atspi = SimpleNamespace(Role=SimpleNamespace(FRAME=1),
                                         StateType=SimpleNamespace(SHOWING=2),
                                         CoordType=SimpleNamespace(SCREEN=3))
        self.win.geometry = Mock(return_value=(16, 16, 1600, 1000))
        frame, app = Mock(), Mock()
        frame.get_role.return_value = 1
        frame.get_name.return_value = "Rusty Stack"
        frame.get_state_set.return_value.contains.return_value = True
        rect = SimpleNamespace(x=17, y=16, width=1600, height=1000)
        frame.get_component_iface.return_value.get_extents.return_value = rect
        app.get_child_count.return_value = 1
        app.get_child_at_index.return_value = frame
        self.assertFalse(self.win.frame_matches_window(app))
        rect.x = 16
        self.assertTrue(self.win.frame_matches_window(app))
        frame.get_component_iface.return_value.get_extents.assert_called_with(3)
        app.get_child_count.return_value = 2
        with self.assertRaisesRegex(HOST.Unverified, "^ambiguous-owned-atspi-toplevel$"):
            self.win.frame_matches_window(app)

    def test_daemonized_a11y_proxy_requires_exact_mounted_socket_and_instance(self):
        proxy = Path("/proc/5389")
        self.win.commits = ("a" * 64, "b" * 64)
        self.win.confinement = Mock(Unverified=RuntimeError)
        self.win.confinement.optional_inode.return_value = (1, 8)
        self.win.confinement.generation.return_value = "89"
        self.win.confinement.stable_executable.return_value = True
        self.win.confinement.flatpak_metadata.side_effect = lambda process: {
            self.win.owner: "exact-app-record", proxy: "socket-peer-record"
        }[process]
        client = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=None)
        client.getsockopt.return_value = HOST.struct.pack("iII", 5389, HOST.os.geteuid(), 0)
        info = SimpleNamespace(st_mode=HOST.stat.S_IFSOCK, st_dev=2, st_ino=5)
        with patch.object(HOST.Path, "lstat", return_value=info), patch.object(
            HOST.socket, "socket", return_value=client,
        ):
            self.win.confinement.validate_flatpak.side_effect = [str(10247), str(101)]
            with self.assertRaisesRegex(HOST.Unverified, "^owned-atspi-proxy-instance-mismatch$"):
                self.win.flatpak_a11y_peer()
            self.assertFalse(self.win.evidence["flatpakProxy"]["matchedLaunchInstance"])
            self.win.confinement.validate_flatpak.side_effect = [str(10247), str(10247)]
            self.assertEqual(self.win.flatpak_a11y_peer(), (proxy, (1, 8), "89", (2, 5)))
            self.assertTrue(all(self.win.evidence["flatpakProxy"].values()))
            self.win.confinement.validate_flatpak.assert_called_with(
                "socket-peer-record", self.win.commits, sub_sandbox=False)
            self.win.confinement.process_tree.assert_not_called()
            self.win.confinement.validate_flatpak.side_effect = [str(10247)]
            self.win.confinement.stable_executable.return_value = False
            with self.assertRaisesRegex(HOST.Unverified, "^owned-atspi-proxy-executable$"):
                self.win.flatpak_a11y_peer()
        client.connect.assert_called_with(b"/proc/10247/root/run/flatpak/at-spi-bus")

    def test_proxy_mounted_socket_replacement_never_retains_authority(self):
        self.win.confinement = Mock(Unverified=RuntimeError)
        self.win.confinement.stable_executable.return_value = True
        self.win.confinement.generation.return_value = "89"
        self.win.a11y_proxy = (Path("/proc/5389"), (1, 8), "89", (2, 5))
        with patch.object(self.win, "a11y_socket_identity", return_value=(2, 6)):
            with self.assertRaisesRegex(HOST.Unverified, "^owned-atspi-proxy-changed$"):
                self.win.assert_a11y_proxy()

    def test_helper_writes_only_bits_and_rejects_non_private_session_before_xlib(self):
        with patch.object(XRES, "private_display", return_value=False), patch.object(
            XRES, "owned_connections",
        ) as query, redirect_stdout(io.StringIO()) as result:
            self.assertEqual(XRES.main(["10247", "31415"]), 2)
            self.assertEqual(result.getvalue(), "")
            query.assert_not_called()
        with patch.object(XRES, "private_display", return_value=True), patch.object(
            XRES, "owned_connections", return_value=[False, True],
        ) as query, redirect_stdout(io.StringIO()) as result:
            self.assertEqual(XRES.main(["10247", "31415", "31416"]), 0)
            self.assertEqual(result.getvalue(), "01\n")
            query.assert_called_once_with(10247, [31415, 31416])

    def test_public_client_value_abi_without_opening_a_display(self):
        try:
            lib = C.CDLL("libXRes.so.1")
        except OSError:
            self.skipTest("This unit runner has no libXRes; native package job provisions it.")
        read_pid = lib.XResGetClientPid
        read_pid.argtypes = [C.POINTER(XRES.ClientIdValue)]
        read_pid.restype = C.c_int
        pid = C.c_uint32(10247)
        value = XRES.ClientIdValue(XRES.ClientIdSpec(31415, XRES.LOCAL_PID_MASK), 4,
                                   C.cast(C.pointer(pid), C.c_void_p))
        self.assertEqual(read_pid(C.byref(value)), 10247)
        value.spec.mask = 1
        self.assertEqual(read_pid(C.byref(value)), -1)


if __name__ == "__main__":
    unittest.main()
