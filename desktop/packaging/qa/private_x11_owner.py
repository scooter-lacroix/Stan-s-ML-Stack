"""Report matching XRes LocalClientPid facts for bounded, exact-title candidates.

Use only from the private installed-package QA pass. The helper is a subprocess
so Xlib connection loss cannot terminate the owner of the sanitized receipt.
"""
import ctypes as C
import os
from pathlib import Path
import re
import sys


LOCAL_PID_MASK = 2
MAX_CANDIDATES = 8


class ClientIdSpec(C.Structure):
    _fields_ = [("client", C.c_ulong), ("mask", C.c_uint)]


class ClientIdValue(C.Structure):
    _fields_ = [("spec", ClientIdSpec), ("length", C.c_long), ("value", C.c_void_p)]


class XResUnavailable(Exception):
    pass


def private_display():
    root = os.environ.get("RUSTY_QA_PRIVATE_DESKTOP")
    auth = os.environ.get("XAUTHORITY")
    display = os.environ.get("DISPLAY", "")
    return (root and auth and Path(root).is_absolute()
            and Path(auth).resolve(strict=True).is_relative_to(Path(root).resolve(strict=True))
            and Path(auth).is_file() and re.fullmatch(r":[0-9]+(?:\.0)?", display))


def owned_connections(expected_pid, windows):
    # libXRes's public 1.2 API. Query one resource ID at a time so reply
    # deduplication across windows from one client cannot misassociate a PID.
    x11, xres = C.CDLL("libX11.so.6"), C.CDLL("libXRes.so.1")
    integer, ptr, ids = C.POINTER(C.c_int), C.c_void_p, C.POINTER(ClientIdValue)

    def bind(library, name, result, *arguments):
        method = getattr(library, name)
        method.restype, method.argtypes = result, arguments
        return method

    connect = bind(x11, "XOpenDisplay", ptr, C.c_char_p)
    close = bind(x11, "XCloseDisplay", C.c_int, ptr)
    extension = bind(xres, "XResQueryExtension", C.c_int, ptr, integer, integer)
    version = bind(xres, "XResQueryVersion", C.c_int, ptr, integer, integer)
    query = bind(xres, "XResQueryClientIds", C.c_int, ptr, C.c_long, C.POINTER(ClientIdSpec),
                 C.POINTER(C.c_long), C.POINTER(ids))
    pid = bind(xres, "XResGetClientPid", C.c_int, ids)
    free = bind(xres, "XResClientIdsDestroy", None, C.c_long, ids)

    display = connect(None)
    if not display:
        raise ConnectionError
    try:
        first, second = C.c_int(), C.c_int()
        if (not extension(display, C.byref(first), C.byref(second))
                or not version(display, C.byref(first), C.byref(second))
                or (first.value, second.value) < (1, 2)):
            raise XResUnavailable
        matches = []
        for window in windows:
            count, values = C.c_long(), ids()
            spec = ClientIdSpec(window, LOCAL_PID_MASK)
            # A vanished resource or client yields no verifiable owner.
            # Unlike XResQueryVersion, QueryClientIds returns zero on success.
            if query(display, 1, C.byref(spec), C.byref(count), C.byref(values)) != 0:
                matches.append(False)
                continue
            try:
                matches.append(bool(count.value == 1 and values
                                    and values[0].spec.mask == LOCAL_PID_MASK
                                    and values[0].length == 4 and values[0].value
                                    and pid(values) == expected_pid))
            finally:
                free(count.value, values)
        return matches
    finally:
        close(display)


def main(argv):
    if len(argv) < 2 or len(argv) > MAX_CANDIDATES + 1 or not all(
        re.fullmatch(r"[1-9][0-9]{0,9}", value) for value in argv
    ):
        return 2
    pid, *windows = map(int, argv)
    if pid > 0x7fffffff or any(window > 0xffffffff for window in windows):
        return 2
    try:
        if not private_display():
            return 2
        result = owned_connections(pid, windows)
    except ConnectionError:
        return 3
    except XResUnavailable:
        return 4
    except (OSError, AttributeError):
        return 5
    # Pipe only match bits. Never emit a PID, title, XID, path or raw error.
    print("".join("1" if match else "0" for match in result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
