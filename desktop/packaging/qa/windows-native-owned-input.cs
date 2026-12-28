// Real Win32 input for the process-scoped Windows UI Automation fixture.
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

public static class RustyQaKeys {
    [StructLayout(LayoutKind.Sequential)]
    private struct MouseInput { public int x, y; public uint data, flags, time; public UIntPtr extra; }
    [StructLayout(LayoutKind.Sequential)]
    private struct KeyInput { public ushort vk, scan; public uint flags, time; public UIntPtr extra; }
    [StructLayout(LayoutKind.Explicit)]
    private struct InputUnion {
        [FieldOffset(0)] public MouseInput mouse;
        [FieldOffset(0)] public KeyInput key;
    }
    [StructLayout(LayoutKind.Sequential)]
    private struct Input { public uint type; public InputUnion value; }

    [StructLayout(LayoutKind.Sequential)]
    private struct Point { public int x, y; }
    [StructLayout(LayoutKind.Sequential)]
    private struct Rect { public int left, top, right, bottom; }

    [DllImport("user32.dll")]
    static extern IntPtr SetThreadDpiAwarenessContext(IntPtr context);
    [DllImport("user32.dll")]
    static extern IntPtr WindowFromPoint(Point point);
    [DllImport("user32.dll")]
    static extern IntPtr GetAncestor(IntPtr hwnd, uint flags);
    [DllImport("user32.dll", SetLastError=true)]
    static extern bool GetClientRect(IntPtr hwnd, out Rect rect);
    [DllImport("user32.dll", SetLastError=true)]
    static extern bool ClientToScreen(IntPtr hwnd, ref Point point);
    [DllImport("user32.dll")]
    static extern uint GetDpiForWindow(IntPtr hwnd);
    [DllImport("user32.dll", SetLastError=true)]
    static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll", SetLastError=true)]
    static extern bool GetCursorPos(out Point point);

    [DllImport("user32.dll")]
    static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")]
    static extern bool SetForegroundWindow(IntPtr hwnd);
    [DllImport("user32.dll")]
    static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll", SetLastError=true)]
    static extern uint SendInput(uint count, Input[] inputs, int size);

    public static void RequireForeground(IntPtr hwnd) {
        if (!IsWindowVisible(hwnd)) throw new InvalidOperationException("The runtime app is not visible.");
        if (GetForegroundWindow() != hwnd) SetForegroundWindow(hwnd);
        if (GetForegroundWindow() != hwnd)
            throw new InvalidOperationException("Windows did not grant foreground focus to the installed app.");
    }

    public static void AssertForeground(IntPtr hwnd) {
        if (!IsWindowVisible(hwnd) || GetForegroundWindow() != hwnd)
            throw new InvalidOperationException("The installed app lost native foreground focus.");
    }

    public static bool IsForeground(IntPtr hwnd) {
        return IsWindowVisible(hwnd) && GetForegroundWindow() == hwnd;
    }

    public struct ClientObservation {
        public int x, y, width, height, dpi;
    }

    public static ClientObservation ReadOwnedClient(IntPtr hwnd) {
        AssertForeground(hwnd);
        IntPtr restore = SetThreadDpiAwarenessContext(new IntPtr(-4));
        if (restore == IntPtr.Zero) throw new InvalidOperationException("Cannot observe the physical client.");
        try {
            Rect area;
            var origin = new Point();
            int dpi = (int)GetDpiForWindow(hwnd);
            if (dpi <= 0 || !GetClientRect(hwnd, out area) || !ClientToScreen(hwnd, ref origin) ||
                area.left != 0 || area.top != 0 || area.right <= 0 || area.bottom <= 0)
                throw new InvalidOperationException("Cannot prove the physical client dimensions.");
            AssertForeground(hwnd);
            return new ClientObservation { x=origin.x, y=origin.y, width=area.right, height=area.bottom, dpi=dpi };
        } finally { SetThreadDpiAwarenessContext(restore); }
    }

    static void CheckPoint(IntPtr hwnd, Point screen) {
        AssertForeground(hwnd);
        Rect client;
        var origin = new Point();
        if (!GetClientRect(hwnd, out client) || !ClientToScreen(hwnd, ref origin))
            throw new Win32Exception(Marshal.GetLastWin32Error(), "Cannot inspect the owned app client for pointer input.");
        if (screen.x < origin.x || screen.x >= origin.x + client.right ||
            screen.y < origin.y || screen.y >= origin.y + client.bottom)
            throw new InvalidOperationException("UI Automation hit point was outside the owned app client.");
        IntPtr hit = WindowFromPoint(screen);
        if (hit != hwnd && GetAncestor(hit, 2) != hwnd)
            throw new InvalidOperationException("The named rail link was obscured; no pointer input was sent.");
    }

    public static void CheckOwnedPoint(IntPtr hwnd, int x, int y) {
        IntPtr restore = SetThreadDpiAwarenessContext(new IntPtr(-4));
        if (restore == IntPtr.Zero) throw new InvalidOperationException("Cannot observe physical UIA screen coordinates.");
        try { CheckPoint(hwnd, new Point { x=x, y=y }); }
        finally { SetThreadDpiAwarenessContext(restore); }
    }

    public static void ClickOwnedPoint(IntPtr hwnd, int x, int y) {
        IntPtr restore = SetThreadDpiAwarenessContext(new IntPtr(-4));
        if (restore == IntPtr.Zero) throw new InvalidOperationException("Cannot target physical UIA screen coordinates.");
        try {
            var point = new Point { x=x, y=y };
            CheckPoint(hwnd, point);
            Point actual;
            if (!SetCursorPos(x,y) || !GetCursorPos(out actual))
                throw new Win32Exception(Marshal.GetLastWin32Error(), "Cannot position the pointer on the owned app.");
            if (actual.x != x || actual.y != y) throw new InvalidOperationException("Pointer moved before the scoped click.");
            CheckPoint(hwnd,point);
            var down = new Input { type=0, value=new InputUnion { mouse=new MouseInput { flags=2u } } };
            var up = new Input { type=0, value=new InputUnion { mouse=new MouseInput { flags=4u } } };
            if (SendInput(2, new [] { down, up }, Marshal.SizeOf(typeof(Input))) != 2) {
                int error = Marshal.GetLastWin32Error();
                if (IsForeground(hwnd)) SendInput(1, new [] { up }, Marshal.SizeOf(typeof(Input)));
                throw new Win32Exception(error, "Sending owned pointer input failed.");
            }
        } finally { SetThreadDpiAwarenessContext(restore); }
    }

    public static void ReverseTab(IntPtr hwnd) {
        AssertForeground(hwnd);
        var shiftDown = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=0x10 } } };
        var shiftUp = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=0x10, flags=2u } } };
        var tabDown = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=9 } } };
        var tabUp = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=9, flags=2u } } };
        if (SendInput(4, new[] { shiftDown, tabDown, tabUp, shiftUp }, Marshal.SizeOf(typeof(Input))) == 4) return;
        int error = Marshal.GetLastWin32Error();
        if (GetForegroundWindow() == hwnd) SendInput(2, new[] { tabUp, shiftUp }, Marshal.SizeOf(typeof(Input)));
        throw new Win32Exception(error, "Sending native reverse Tab input failed.");
    }

    public static void Press(IntPtr hwnd, ushort vk) {
        // Never queue a key to a process whose window we did not launch.
        AssertForeground(hwnd);
        uint extended = vk >= 33 && vk <= 40 ? 1u : 0u; // KEYEVENTF_EXTENDEDKEY for navigation keys.
        var down = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=vk, flags=extended } } };
        var up = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=vk, flags=extended | 2u } } };
        if (SendInput(2, new [] { down, up }, Marshal.SizeOf(typeof(Input))) != 2)
            throw new Win32Exception(Marshal.GetLastWin32Error(), "Sending native keyboard input failed.");
    }
}
