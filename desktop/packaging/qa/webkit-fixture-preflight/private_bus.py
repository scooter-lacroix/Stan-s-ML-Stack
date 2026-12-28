"""Narrow fixture-only D-Bus listener staging and in-namespace proof."""

import os
from pathlib import Path
import re
import stat
import sys
import xml.etree.ElementTree as ET

CONFIG = Path("/usr/share/dbus-1/session.conf")
RUNTIME = Path("/run/user")
SOCKET = RUNTIME / "fixture-bus"
MAX_CONFIG_BYTES = 256 * 1024
ORIGINAL = b"<listen>unix:tmpdir=/tmp</listen>"
FIXED = b"<listen>unix:path=/run/user/fixture-bus</listen>"
EXPECTED_ADDRESS = "unix:path=" + str(SOCKET)
ADDRESS = re.compile(re.escape(EXPECTED_ADDRESS) + r"(?:,guid=[0-9a-f]{32})?\Z")


def read_normal_config(path=CONFIG):
    path = Path(path)
    if path.resolve(strict=True) != path:
        raise ValueError("configuration path must be canonical")
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("configuration is not an ordinary file")
        data = stream.read(MAX_CONFIG_BYTES + 1)
    if not data or len(data) > MAX_CONFIG_BYTES:
        raise ValueError("configuration size")
    return data


def one_normal_listener(data, listener):
    root = ET.fromstring(data)
    if root.tag != "busconfig" or [x.text for x in root.findall("type")] != ["session"]:
        return False
    nodes = list(root.iter("listen"))
    return (
        len(nodes) == 1 and root.find("listen") is nodes[0]
        and nodes[0].text == listener and not nodes[0].attrib and not len(nodes[0])
    )


def fixed_session_config(data):
    if not 0 < len(data) <= MAX_CONFIG_BYTES:
        raise ValueError("configuration size")
    if data.count(ORIGINAL) != 1 or not one_normal_listener(data, "unix:tmpdir=/tmp"):
        raise ValueError("unexpected ordinary session listener")
    staged = data.replace(ORIGINAL, FIXED, 1)
    if not one_normal_listener(staged, EXPECTED_ADDRESS):
        raise ValueError("unexpected staged session listener")
    return staged


def exact_private_address(address):
    return ADDRESS.fullmatch(address) is not None


def private_socket_state(runtime_info, socket_info, uid):
    return (
        uid > 0 and stat.S_ISDIR(runtime_info.st_mode)
        and runtime_info.st_uid == uid and (runtime_info.st_mode & 0o077) == 0
        and stat.S_ISSOCK(socket_info.st_mode) and socket_info.st_uid == uid
    )


def has_private_bus(address):
    if not exact_private_address(address):
        return False
    try:
        return (
            RUNTIME.resolve(strict=True) == RUNTIME
            and private_socket_state(RUNTIME.lstat(), SOCKET.lstat(), os.getuid())
            and one_normal_listener(read_normal_config(), EXPECTED_ADDRESS)
        )
    except (OSError, ValueError, ET.ParseError):
        return False


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(2)
    try:
        config = fixed_session_config(read_normal_config())
        with Path(sys.argv[1]).open("xb") as output:
            output.write(config)
    except (OSError, ValueError, ET.ParseError):
        raise SystemExit(1)
