#!/usr/bin/env python3
"""Owned, fixed-action XTest driver for the disposable Xvfb QA session only."""
import ctypes as C
import json
import os
import re
import sys
import time
from ctypes.util import find_library

Window = C.c_ulong
Atom = C.c_ulong
UInt = C.c_uint
Int = C.c_int
Display = C.c_void_p
P = C.POINTER
MAX_ACTIONS = 24
ACTIONS = ("components", "type", "clear", "overview")


class Refused(Exception):
    pass


class CleanupUncertain(Refused):
    pass


def require(ok):
    if not ok:
        raise Refused()


def proc_identity(pid):
    # Exact process lifetime, not just a possibly reused PID.
    with open(f"/proc/{pid}/stat", "rb") as handle:
        stat = handle.read(4096)
    return stat.rsplit(b")", 1)[1].split()[19]


def bind(lib, name, args, result):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


class OwnedX11:
    def __init__(self, pid, window, points, dimensions):
        require(re.fullmatch(r":\d+(?:\.0)?", os.environ.get("DISPLAY", "")) is not None)
        require(pid > 0 and 1 < window <= 0xFFFFFFFF)
        self.pid, self.window = pid, window
        self.identity = proc_identity(pid)
        self.points = points
        self.dimensions = dimensions
        self.x = C.CDLL(find_library("X11") or "libX11.so.6")
        self.t = C.CDLL(find_library("Xtst") or "libXtst.so.6")
        self.open = bind(self.x, "XOpenDisplay", [C.c_char_p], Display)
        self.close_display = bind(self.x, "XCloseDisplay", [Display], Int)
        self.d = self.open(None)
        require(self.d)
        self.errors = 0
        self.error_callback = C.CFUNCTYPE(Int, Display, C.c_void_p)(self.on_error)
        bind(self.x, "XSetErrorHandler", [C.c_void_p], C.c_void_p)(self.error_callback)
        self.sync = bind(self.x, "XSync", [Display, Int], Int)
        self.free = bind(self.x, "XFree", [C.c_void_p], Int)
        self.screen = bind(self.x, "XDefaultScreen", [Display], Int)(self.d)
        self.root = bind(self.x, "XRootWindow", [Display, Int], Window)(self.d, self.screen)
        self.focus = bind(self.x, "XGetInputFocus", [Display, P(Window), P(Int)], Int)
        self.tree = bind(self.x, "XQueryTree", [Display, Window, P(Window), P(Window), P(P(Window)), P(UInt)], Int)
        self.geometry = bind(self.x, "XGetGeometry", [Display, Window, P(Window), P(Int), P(Int), P(UInt), P(UInt), P(UInt), P(UInt)], Int)
        self.translate = bind(self.x, "XTranslateCoordinates", [Display, Window, Window, Int, Int, P(Int), P(Int), P(Window)], Int)
        self.pointer = bind(self.x, "XQueryPointer", [Display, Window, P(Window), P(Window), P(Int), P(Int), P(Int), P(Int), P(UInt)], Int)
        self.atom = bind(self.x, "XInternAtom", [Display, C.c_char_p, Int], Atom)(self.d, b"_NET_WM_PID", 1)
        self.getprop = bind(self.x, "XGetWindowProperty",
            [Display, Window, Atom, C.c_long, C.c_long, Int, Atom, P(Atom), P(Int), P(C.c_ulong), P(C.c_ulong), P(P(C.c_ubyte))], Int)
        self.keysym = bind(self.x, "XStringToKeysym", [C.c_char_p], C.c_ulong)
        self.keycode = bind(self.x, "XKeysymToKeycode", [Display, C.c_ulong], C.c_ubyte)
        self.key_symbol = bind(self.x, "XkbKeycodeToKeysym", [Display, C.c_ubyte, Int, Int], C.c_ulong)
        self.keymap = bind(self.x, "XQueryKeymap", [Display, C.c_void_p], Int)
        test_ext = bind(self.t, "XTestQueryExtension", [Display, P(Int), P(Int), P(Int), P(Int)], Int)
        require(test_ext(self.d, *(C.byref(Int()) for _ in range(4))))
        self.motion = bind(self.t, "XTestFakeMotionEvent", [Display, Int, Int, Int, C.c_ulong], Int)
        self.button = bind(self.t, "XTestFakeButtonEvent", [Display, UInt, Int, C.c_ulong], Int)
        self.key = bind(self.t, "XTestFakeKeyEvent", [Display, UInt, Int, C.c_ulong], Int)
        self.codes = {}
        for key in ("Tab", "r", "o", "c", "m", "Control_L", "a", "BackSpace"):
            symbol = self.keysym(key.encode("ascii"))
            code = self.keycode(self.d, symbol)
            require(code and self.key_symbol(self.d, code, 0, 0) == symbol)
            self.codes[key] = code
        self.initial = self.bounds()
        require(self.initial[2:] == dimensions)
        for x, y in points.values():
            require(0 <= x < dimensions[0] and 0 <= y < dimensions[1])
        self.guard()

    def on_error(self, _display, _event):
        self.errors += 1
        return 0

    def roundtrip(self):
        self.sync(self.d, 0)
        require(self.errors == 0)

    def parent(self, window):
        root, parent, children, count = Window(), Window(), P(Window)(), UInt()
        ok = self.tree(self.d, window, C.byref(root), C.byref(parent), C.byref(children), C.byref(count))
        if children:
            self.free(children)
        require(ok and root.value == self.root)
        return parent.value

    def ancestor(self, window, requested):
        for _ in range(32):
            if window == requested:
                return True
            if window in (0, 1, self.root):
                return False
            parent = self.parent(window)
            if parent == window:
                return False
            window = parent
        return False

    def top(self):
        window = self.window
        for _ in range(32):
            parent = self.parent(window)
            if parent == self.root:
                return window
            require(parent not in (0, 1, window))
            window = parent
        raise Refused()

    def bounds(self):
        root, x, y, width, height, border, depth = Window(), Int(), Int(), UInt(), UInt(), UInt(), UInt()
        require(self.geometry(self.d, self.window, C.byref(root), C.byref(x), C.byref(y),
                              C.byref(width), C.byref(height), C.byref(border), C.byref(depth)))
        require(root.value == self.root)
        rx, ry, child = Int(), Int(), Window()
        require(self.translate(self.d, self.window, self.root, 0, 0, C.byref(rx), C.byref(ry), C.byref(child)))
        return rx.value, ry.value, width.value, height.value

    def owner_pid(self):
        actual, fmt, count, after, data = Atom(), Int(), C.c_ulong(), C.c_ulong(), P(C.c_ubyte)()
        status = self.getprop(self.d, self.window, self.atom, 0, 1, 0, 6,
                              C.byref(actual), C.byref(fmt), C.byref(count), C.byref(after), C.byref(data))
        try:
            require(status == 0 and actual.value == 6 and fmt.value == 32 and count.value == 1 and after.value == 0 and data)
            return C.cast(data, P(C.c_ulong))[0]
        finally:
            if data:
                self.free(data)

    def pointer_state(self, window):
        root, child, x, y, wx, wy, mask = Window(), Window(), Int(), Int(), Int(), Int(), UInt()
        require(self.pointer(self.d, window, C.byref(root), C.byref(child), C.byref(x), C.byref(y),
                             C.byref(wx), C.byref(wy), C.byref(mask)))
        require(root.value == self.root)
        return x.value, y.value, child.value, mask.value

    def pointer_info(self):
        x, y, child, mask = self.pointer_state(self.root)
        require(mask == 0)
        return x, y, child

    def pointer_owned(self, rx, ry):
        # A matching root-level WM frame is insufficient: a sibling overlay
        # can receive the click within that frame. Follow actual pointer
        # children through every branch until the exact owned client is seen.
        current, visited, owned = self.root, set(), False
        for _ in range(32):
            require(current not in visited)
            visited.add(current)
            x, y, child, mask = self.pointer_state(current)
            require((x, y) == (rx, ry) and mask == 0)
            owned = owned or current == self.window
            if not child:
                return owned
            require(child not in (1, current) and self.parent(child) == current)
            if current == self.root:
                require(child == self.top())
            current = child
        raise Refused()

    def guard(self):
        require(proc_identity(self.pid) == self.identity and self.owner_pid() == self.pid)
        window, revert = Window(), Int()
        require(self.focus(self.d, C.byref(window), C.byref(revert)))
        require(self.ancestor(window.value, self.window))
        require(self.bounds() == self.initial)
        self.pointer_info()
        keys = (C.c_ubyte * 32)()
        require(self.keymap(self.d, C.byref(keys)))
        require(not any(keys))
        self.roundtrip()

    def key_down(self, code):
        require(self.key(self.d, code, 1, 0))
        self.pressed_keys.add(code)
        self.held_keys.add(code)

    def key_up(self, code):
        require(code in self.held_keys and self.key(self.d, code, 0, 0))
        self.held_keys.remove(code)

    def button_down(self, code):
        require(self.button(self.d, code, 1, 0))
        self.pressed_buttons.add(code)
        self.held_buttons.add(code)

    def button_up(self, code):
        require(code in self.held_buttons and self.button(self.d, code, 0, 0))
        self.held_buttons.remove(code)

    def press(self, name):
        code = self.codes[name]
        self.key_down(code)
        self.key_up(code)

    def pressed_state(self):
        keys = (C.c_ubyte * 32)()
        require(self.keymap(self.d, C.byref(keys)))
        _, _, _, mask = self.pointer_state(self.root)
        active_keys = {code for code in self.pressed_keys if keys[code // 8] & (1 << (code % 8))}
        active_buttons = {code for code in self.pressed_buttons if mask & (1 << (7 + code))}
        return active_keys, active_buttons

    def release_pressed(self):
        # On an interrupted action, only release keys/buttons positively
        # pressed by this dispatch. Never compensate with any new downs or
        # input outside the owned window. Even a successful queued release
        # can fail asynchronously, so query actual server state.
        if not self.pressed_keys and not self.pressed_buttons:
            return
        try:
            self.sync(self.d, 0)
            active_keys, active_buttons = self.pressed_state()
        except Exception:
            # If query fails, release every known successfully pressed key
            # or button, not any unrelated key and never a new press.
            active_keys, active_buttons = self.pressed_keys, self.pressed_buttons
        for code in sorted(self.held_keys | active_keys):
            try:
                self.key(self.d, code, 0, 0)
            except Exception:
                pass  # still attempt all other owned releases
        for code in sorted(self.held_buttons | active_buttons):
            try:
                self.button(self.d, code, 0, 0)
            except Exception:
                pass
        try:
            self.sync(self.d, 0)
            errors = self.errors
            active_keys, active_buttons = self.pressed_state()
            self.sync(self.d, 0)
            require(not active_keys and not active_buttons and self.errors == errors)
        except Exception as error:
            raise CleanupUncertain() from error

    def dispatch(self, action):
        require(action in ACTIONS)
        self.pressed_keys, self.pressed_buttons = set(), set()
        self.held_keys, self.held_buttons = set(), set()
        self.guard()
        timestamps = []
        def mark(kind):
            timestamps.append({"kind": kind, "ns": str(time.monotonic_ns())})
        try:
            if action in self.points:
                x, y = self.points[action]
                rx, ry = self.initial[0] + x, self.initial[1] + y
                mark(action)
                require(self.motion(self.d, self.screen, rx, ry, 0))
                self.roundtrip()
                self.guard()
                require(self.pointer_owned(rx, ry))
                # Fresh ownership after the actual pointer-child proof.
                self.guard()
                require(self.pointer_owned(rx, ry))
                self.button_down(1)
                self.button_up(1)
            elif action == "type":
                mark("focus")
                self.press("Tab")
                # Tab changes focus. Flush its native events and prove the
                # actual focused window is still our client/descendant before
                # any text, not merely when the sequence has ended.
                self.roundtrip()
                self.guard()
                mark("type")
                for i, key in enumerate("rocm"):
                    if i:
                        self.roundtrip()
                        self.guard()
                    self.press(key)
            else:
                mark("clear")
                ctrl = self.codes["Control_L"]
                self.key_down(ctrl)
                self.press("a")
                self.key_up(ctrl)
                # Selection shortcut can also move focus; never delete in
                # a different native window.
                self.roundtrip()
                self.guard()
                self.press("BackSpace")
            self.roundtrip()
            self.guard()
            require(not self.held_keys and not self.held_buttons)
        except Exception:
            self.release_pressed()
            raise
        return timestamps

    def close(self):
        if self.d:
            self.close_display(self.d)
            self.d = None


def main():
    require(len(sys.argv) == 9)
    pid, window, width, height, cx, cy, ox, oy = (int(v) for v in sys.argv[1:])
    require(0 < width <= 1920 and 0 < height <= 1080)
    driver = OwnedX11(pid, window, {"components": (cx, cy), "overview": (ox, oy)}, (width, height))
    try:
        print(json.dumps({"ready": True, "clockNs": str(time.monotonic_ns())}), flush=True)
        for _ in range(MAX_ACTIONS + 1):
            line = sys.stdin.buffer.readline(64)
            require(line.endswith(b"\n"))
            action = line[:-1].decode("ascii")
            if action == "quit":
                print('{"closed":true}', flush=True)
                return
            require(action in ACTIONS)
            print(json.dumps({"onsets": driver.dispatch(action)}), flush=True)
        raise Refused()
    finally:
        driver.close()


if __name__ == "__main__":
    try:
        main()
    except CleanupUncertain:
        print('{"cleanupUncertain":true}', flush=True)
        sys.exit(1)
    except Exception:
        # No raw process IDs, window handles, display paths, input or OS errors.
        print('{"refused":true}', flush=True)
        sys.exit(1)
