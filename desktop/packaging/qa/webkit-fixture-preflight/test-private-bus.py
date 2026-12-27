import os
from pathlib import Path
import socket
import stat
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import private_bus as bus

# The actual normal installed file contains relative includes/authority.
# This fixture tests exact byte preservation including formatting/unknown tags.
NORMAL = (b'<!-- fixture -->\n<busconfig>\n  <type>session</type>\n  '
          + bus.ORIGINAL + b'\n  <auth>EXTERNAL</auth>\n'
          b'  <includedir>session.d</includedir>\n'
          b'  <include ignore_missing="yes">/etc/dbus-1/session.conf</include>\n'
          b'  <policy context="default"><allow own="*"/></policy>\n</busconfig>\n')


class TestPrivateBus(unittest.TestCase):
    def test_actual_installed_session_config_is_exact_one_delta(self):
        normal = bus.read_normal_config()
        new = bus.fixed_session_config(normal)
        self.assertEqual(new.replace(bus.FIXED, bus.ORIGINAL, 1), normal)
        self.assertTrue(bus.one_normal_listener(new, bus.EXPECTED_ADDRESS))
        self.assertIn(b"<includedir>session.d</includedir>", new)

    def test_fixture_byte_exact_policy(self):
        new = bus.fixed_session_config(NORMAL)
        self.assertEqual(new, NORMAL.replace(bus.ORIGINAL, bus.FIXED))
        self.assertEqual(new.count(bus.FIXED), 1)
        self.assertNotIn(bus.ORIGINAL, new)

    def test_unrecognized_configuration_rejected(self):
        variants = [
            b"", NORMAL + b"x" * bus.MAX_CONFIG_BYTES,
            NORMAL.replace(bus.ORIGINAL, b"<listen>unix:abstract=example</listen>"),
            NORMAL.replace(bus.ORIGINAL, b"<!--" + bus.ORIGINAL + b"-->"),
            NORMAL.replace(bus.ORIGINAL, bus.ORIGINAL + b"<listen>tcp:host=localhost</listen>"),
            NORMAL.replace(bus.ORIGINAL, b"<unknown>" + bus.ORIGINAL + b"</unknown>"),
            NORMAL.replace(b"<type>session</type>", b"<type>system</type>"),
            NORMAL.replace(b"</busconfig>", b""),
        ]
        for data in variants:
            with self.subTest(size=len(data)):
                with self.assertRaises((ValueError, ET.ParseError)):
                    bus.fixed_session_config(data)

    def test_exact_address_with_ordinary_guid(self):
        exact = bus.EXPECTED_ADDRESS
        guid = "1234567890abcdef" * 2
        self.assertTrue(bus.exact_private_address(exact))
        self.assertTrue(bus.exact_private_address(exact + ",guid=" + guid))
        for bad in [
            "unix:abstract=/tmp/dbus-fixture,guid=" + guid,
            "unix:path=/tmp/dbus-fixture",
            "unix:path=/run/user/../user/fixture-bus",
            exact + ";unix:path=/tmp/other",
            exact + ",guid=" + guid[:-1],
            exact + ",guid=" + guid.upper(),
            exact + ",guid=" + "g" * 32,
            exact + ",guid=" + guid + ",extra=x",
            exact + ",foo=" + guid,
            exact + "\n",
            "tcp:host=127.0.0.1",
        ]:
            with self.subTest(address=bad):
                self.assertFalse(bus.exact_private_address(bad))

    def test_actual_socket_type_and_private_profile(self):
        uid = os.getuid()
        left, right = socket.socketpair()
        try:
            actual_socket = os.fstat(left.fileno())
            private = SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=uid)
            self.assertTrue(bus.private_socket_state(private, actual_socket, uid))
            self.assertFalse(bus.private_socket_state(os.stat("/tmp"), actual_socket, uid))
            self.assertFalse(bus.private_socket_state(private, os.stat(__file__), uid))
            self.assertFalse(bus.private_socket_state(private, SimpleNamespace(st_mode=stat.S_IFLNK, st_uid=uid), uid))
            self.assertFalse(bus.private_socket_state(private, actual_socket, uid + 1))
        finally:
            left.close()
            right.close()

    def test_frontdoor_proof_needs_exact_owned_socket_and_config(self):
        uid = os.getuid()
        directory = SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=uid)
        sock = SimpleNamespace(st_mode=stat.S_IFSOCK | 0o700, st_uid=uid)
        def lstat(path):
            return directory if path == bus.RUNTIME else sock
        with patch.object(Path, "resolve", lambda p, **_kw: p), patch.object(Path, "lstat", lstat):
            with patch.object(bus, "read_normal_config", return_value=NORMAL):
                self.assertFalse(bus.has_private_bus(bus.EXPECTED_ADDRESS))
            with patch.object(bus, "read_normal_config", return_value=bus.fixed_session_config(NORMAL)):
                self.assertTrue(bus.has_private_bus(bus.EXPECTED_ADDRESS))
                self.assertFalse(bus.has_private_bus("unix:path=/run/user/not-fixture"))
        with patch.object(Path, "resolve", lambda p, **_kw: p), patch.object(Path, "lstat", side_effect=FileNotFoundError):
            self.assertFalse(bus.has_private_bus(bus.EXPECTED_ADDRESS))


if __name__ == "__main__":
    unittest.main()
