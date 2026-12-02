"""Select the DXGI ordinal used by the Microsoft DirectML provider.

No driver tuning, adapters flags overrides, or CPU fallback. Fail explicitly
when a native hardware AMD adapter cannot be determined unambiguously.
"""
from contextlib import contextmanager
import ctypes as win
from ctypes import wintypes
import uuid


class LUID(win.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class AdapterDesc(win.Structure):
    _fields_ = [
        ("description", win.c_wchar * 128),
        ("vendor", wintypes.UINT), ("device", wintypes.UINT),
        ("subsystem", wintypes.UINT), ("revision", wintypes.UINT),
        ("dedicated_video", win.c_size_t), ("dedicated_system", win.c_size_t),
        ("shared_system", win.c_size_t), ("luid", LUID),
        ("flags", wintypes.UINT),
    ]


def method(obj, slot, result, *args):
    table = win.cast(obj, win.POINTER(win.POINTER(win.c_void_p)))[0]
    return win.WINFUNCTYPE(result, win.c_void_p, *args)(table[slot])


def release(obj):
    method(obj, 2, wintypes.ULONG)(obj)


def check(result, operation):
    if result < 0:
        raise OSError(f"{operation} failed (0x{result & 0xffffffff:08x})")


@contextmanager
def ordinal_with_unchanged_topology(find, is_current):
    """An ordinal is valid only while the factory's adapter ordering holds."""
    error = "The Windows graphics adapter list changed. Retry DirectML verification."
    if not is_current():
        raise RuntimeError(error)
    ordinal = find()
    if not is_current():
        raise RuntimeError(error)
    yield ordinal
    if not is_current():
        raise RuntimeError(error)


def find_amd_ordinal(factory):
    amd = []
    # IDXGIFactory1::EnumAdapters1, the enumeration used by DirectML.
    adapters = method(factory, 12, wintypes.LONG, wintypes.UINT, win.POINTER(win.c_void_p))
    for ordinal in range(64):
        adapter = win.c_void_p()
        result = adapters(factory, ordinal, win.byref(adapter))
        if result & 0xffffffff == 0x887A0002:  # DXGI_ERROR_NOT_FOUND
            break
        check(result, "DXGI adapter enumeration")
        try:
            desc = AdapterDesc()
            # IDXGIAdapter1::GetDesc1
            get_desc = method(adapter, 10, wintypes.LONG, win.POINTER(AdapterDesc))
            check(get_desc(adapter, win.byref(desc)), "DXGI adapter identification")
            if desc.vendor == 0x1002 and not desc.flags & 2:  # AMD; no software adapter
                amd.append(ordinal)
        finally:
            release(adapter)
    else:
        raise RuntimeError("DXGI adapter inventory exceeded the supported probe size")
    if len(amd) != 1:
        raise RuntimeError("DirectML verification needs exactly one identifiable AMD hardware adapter")
    return amd[0]


@contextmanager
def stable_amd_adapter():
    # Search only System32 for the OS copy of dxgi.dll.
    dxgi = win.WinDLL("dxgi.dll", winmode=0x00000800)
    iid = (win.c_ubyte * 16).from_buffer_copy(
        uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    create = dxgi.CreateDXGIFactory1
    create.argtypes = (win.c_void_p, win.POINTER(win.c_void_p))
    create.restype = wintypes.LONG
    factory = win.c_void_p()
    check(create(iid, win.byref(factory)), "DXGI factory creation")
    try:
        # Hold this factory across session construction and the actual run:
        # IDXGIFactory1::IsCurrent becomes false when adapters change.
        current = method(factory, 13, wintypes.BOOL)
        with ordinal_with_unchanged_topology(lambda: find_amd_ordinal(factory),
                                            lambda: current(factory)) as ordinal:
            yield ordinal
    finally:
        release(factory)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] != ["preflight"]:
        raise RuntimeError("Unexpected built-in DXGI probe arguments")
    with stable_amd_adapter():
        pass
    print("RS_OK\tamd-adapter")
