# Test-only JSON-line RPC from windows-native.mjs. It resolves the launched
# application's HWND and only returns process metrics for its descendants.
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)

Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;


public static class RustyQaWin32 {
    [StructLayout(LayoutKind.Sequential)]
    public struct Rect { public int left, top, right, bottom; }

    [StructLayout(LayoutKind.Sequential)]
    struct Point { public int x, y; }

    [StructLayout(LayoutKind.Sequential)]
    struct MonitorInfo { public uint size; public Rect monitor, work; public uint flags; }

    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)]
    struct ProcessEntry {
        public uint size, flags, pid;
        public UIntPtr heap;
        public uint module, threads, parent;
        public int priority;
        public uint reserved;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst=260)] public string executable;
    }

    public class WindowSample {
        public int dpi, clientWidth, clientHeight, outerX, outerY, outerWidth, outerHeight;
        public int workX, workY, workWidth, workHeight, clientX, clientY;
        public bool withinWorkArea;
    }

    public class ProcessSample {
        public uint pid, parent;
        public string name;
        public long rssKiB, privateKiB;
        public string startTicks;
        public double cpuMs;
    }

    [DllImport("kernel32.dll", SetLastError=true)]
    static extern IntPtr CreateToolhelp32Snapshot(uint flags, uint processId);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)]
    static extern bool Process32FirstW(IntPtr snapshot, ref ProcessEntry entry);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)]
    static extern bool Process32NextW(IntPtr snapshot, ref ProcessEntry entry);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool CloseHandle(IntPtr handle);
    [DllImport("user32.dll")]
    static extern IntPtr SetThreadDpiAwarenessContext(IntPtr dpiContext);
    [DllImport("user32.dll")]
    static extern uint GetDpiForWindow(IntPtr hwnd);
    [DllImport("user32.dll", SetLastError=true)]
    static extern bool GetWindowRect(IntPtr hwnd, out Rect area);
    [DllImport("user32.dll", SetLastError=true)]
    static extern bool GetClientRect(IntPtr hwnd, out Rect area);
    [DllImport("user32.dll")]
    static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")]
    static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint flags);
    [DllImport("user32.dll", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)]
    static extern bool GetMonitorInfoW(IntPtr monitor, ref MonitorInfo info);
    [DllImport("user32.dll", SetLastError=true)]
    static extern bool SetWindowPos(IntPtr hwnd, IntPtr after, int x, int y, int cx, int cy, uint flags);

    [DllImport("user32.dll")]
    static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")]
    static extern bool SetForegroundWindow(IntPtr hwnd);
    [DllImport("user32.dll")]
    static extern IntPtr WindowFromPoint(Point point);
    [DllImport("user32.dll")]
    static extern IntPtr GetAncestor(IntPtr hwnd, uint flags);
    [DllImport("user32.dll", SetLastError=true)]
    static extern bool ClientToScreen(IntPtr hwnd, ref Point coordinates);

    public static WindowSample Window(int pid, int cssWidth, int cssHeight, bool forScreenshot = false) {
        using (var owner = Process.GetProcessById(pid)) {
            IntPtr hwnd = owner.MainWindowHandle;
            if (hwnd == IntPtr.Zero || !IsWindowVisible(hwnd))
                throw new InvalidOperationException("The installed app has no visible native window.");
            IntPtr restore = SetThreadDpiAwarenessContext(new IntPtr(-4));
            if (restore == IntPtr.Zero)
                throw new InvalidOperationException("Could not inspect real physical window dimensions in a DPI-aware thread.");
            try {
                Rect outer, client;
                var info = new MonitorInfo { size = (uint)Marshal.SizeOf<MonitorInfo>() };
                if (!GetWindowRect(hwnd, out outer) || !GetClientRect(hwnd, out client) ||
                    !GetMonitorInfoW(MonitorFromWindow(hwnd, 2), ref info))
                    throw new Win32Exception(Marshal.GetLastWin32Error());
                int dpi = (int)GetDpiForWindow(hwnd);
                if (dpi <= 0) throw new InvalidOperationException("No native window DPI reported.");
                if (cssWidth > 0 && cssHeight > 0) {
                    int chromeWidth = (outer.right - outer.left) - client.right;
                    int chromeHeight = (outer.bottom - outer.top) - client.bottom;
                    int width = (int)Math.Round(cssWidth * dpi / 96.0) + chromeWidth;
                    int height = (int)Math.Round(cssHeight * dpi / 96.0) + chromeHeight;
                    // Do not change system display settings or focus another app.
                    if (!SetWindowPos(hwnd, IntPtr.Zero, info.work.left + 12, info.work.top + 12,
                                      width, height, 0x14))
                        throw new Win32Exception(Marshal.GetLastWin32Error());
                    if (!GetWindowRect(hwnd, out outer) || !GetClientRect(hwnd, out client))
                        throw new Win32Exception(Marshal.GetLastWin32Error());
                }
                var origin = new Point();
                if (!ClientToScreen(hwnd, ref origin))
                    throw new Win32Exception(Marshal.GetLastWin32Error());
                bool withinWorkArea = outer.left >= info.work.left && outer.top >= info.work.top &&
                    outer.right <= info.work.right && outer.bottom <= info.work.bottom;
                if (forScreenshot) {
                    // Safe screen fallback: only capture the owned foreground
                    // client, entirely within its display with no obscured corners.
                    if (!withinWorkArea)
                        throw new InvalidOperationException("Native screenshot requires a fully visible app window.");
                    if (GetForegroundWindow() != hwnd) SetForegroundWindow(hwnd);
                    if (GetForegroundWindow() != hwnd)
                        throw new InvalidOperationException("Windows did not grant foreground focus to the owned native app.");
                    foreach (int x in new [] { 1, client.right / 2, client.right - 2 })
                        foreach (int y in new [] { 1, client.bottom / 2, client.bottom - 2 }) {
                            var point = new Point { x = origin.x + x, y = origin.y + y };
                            IntPtr target = WindowFromPoint(point);
                            if (target != hwnd && GetAncestor(target, 2) != hwnd)
                                throw new InvalidOperationException("The app is obscured; no screen pixels were copied.");
                        }
                }
                return new WindowSample {
                    dpi = dpi, clientWidth = client.right, clientHeight = client.bottom,
                    outerWidth = outer.right - outer.left, outerHeight = outer.bottom - outer.top,
                    outerX = outer.left, outerY = outer.top,
                    workX = info.work.left, workY = info.work.top,
                    workWidth = info.work.right - info.work.left, workHeight = info.work.bottom - info.work.top,
                    withinWorkArea = withinWorkArea, clientX = origin.x, clientY = origin.y
                };
            } finally { SetThreadDpiAwarenessContext(restore); }
        }
    }

    public static ProcessSample[] ProcessTree(uint owner) {
        IntPtr snapshot = CreateToolhelp32Snapshot(2, 0);
        if (snapshot == new IntPtr(-1)) throw new Win32Exception(Marshal.GetLastWin32Error());
        var children = new Dictionary<uint, List<uint>>();
        try {
            var item = new ProcessEntry { size = (uint)Marshal.SizeOf<ProcessEntry>() };
            if (!Process32FirstW(snapshot, ref item)) throw new Win32Exception(Marshal.GetLastWin32Error());
            do {
                if (!children.TryGetValue(item.parent, out var siblings))
                    children[item.parent] = siblings = new List<uint>();
                if (item.pid != item.parent) siblings.Add(item.pid);
            } while (Process32NextW(snapshot, ref item));
        } finally { CloseHandle(snapshot); }

        var wanted = new Queue<(uint pid, uint parent)>();
        var visited = new HashSet<uint>();
        var result = new List<ProcessSample>();
        wanted.Enqueue((owner, 0));
        while (wanted.Count > 0) {
            var item = wanted.Dequeue();
            if (!visited.Add(item.pid)) continue;
            try {
                using (Process process = Process.GetProcessById((int)item.pid)) {
                    result.Add(new ProcessSample {
                        pid = item.pid, parent = item.parent, name = process.ProcessName,
                        startTicks = process.StartTime.ToUniversalTime().Ticks.ToString(System.Globalization.CultureInfo.InvariantCulture),
                        rssKiB = process.WorkingSet64 / 1024, privateKiB = process.PrivateMemorySize64 / 1024,
                        cpuMs = process.TotalProcessorTime.TotalMilliseconds
                    });
                }
            } catch (ArgumentException) { /* Child exited after the snapshot. */ }
              catch (InvalidOperationException) { /* Child exited while its counters were read. */ }
              catch (Win32Exception) { /* Inaccessible or exited process is not included. */ }
            if (children.TryGetValue(item.pid, out var descendants))
                foreach (uint child in descendants) wanted.Enqueue((child, item.pid));
        }
        return result.ToArray();
    }
}
'@

[Console]::WriteLine('{"ready":true}')
while ($null -ne ($line = [Console]::ReadLine())) {
    try {
        $request = $line | ConvertFrom-Json
        switch ($request.op) {
            'window' {
                $sample = [RustyQaWin32]::Window([int]$request.pid, [int]($request.width ?? 0), [int]($request.height ?? 0))
            }
            'processes' {
                $sample = @([RustyQaWin32]::ProcessTree([uint32]$request.pid))
            }
            'webview-roles' {
                # Only inspect command-line flags of separately verified descendants.
                # Output a role and identity, never the command line itself.
                $sample = @(
                    foreach ($entry in [RustyQaWin32]::ProcessTree([uint32]$request.pid)) {
                        if ($entry.name -ne 'msedgewebview2') { continue }
                        $info = Get-CimInstance -ClassName Win32_Process -Filter ('ProcessId = ' + $entry.pid) -Property ProcessId, ParentProcessId, CommandLine
                        if ($null -ne $info -and $info.ParentProcessId -eq $entry.parent -and
                            $info.CommandLine -match '(?:^|[\s"])--type=(gpu-process|renderer)(?:[\s"]|$)') {
                            @{ pid=$entry.pid; startTicks=$entry.startTicks; role=$Matches[1] }
                        }
                    }
                )
            }
            'screen' {
                # Do not read the rest of the desktop or an obscured window.
                Add-Type -AssemblyName System.Drawing.Common
                $sample = [RustyQaWin32]::Window([int]$request.pid, 0, 0, $true)
                $bitmap = [Drawing.Bitmap]::new($sample.clientWidth, $sample.clientHeight)
                try {
                    $graphics = [Drawing.Graphics]::FromImage($bitmap)
                    try {
                        $size = [Drawing.Size]::new($sample.clientWidth, $sample.clientHeight)
                        $graphics.CopyFromScreen($sample.clientX, $sample.clientY, 0, 0, $size)
                    } finally { $graphics.Dispose() }
                    $bitmap.Save([string]$request.path, [Drawing.Imaging.ImageFormat]::Png)
                } finally { $bitmap.Dispose() }
            }
            default { throw "Unknown Windows QA control: $($request.op)" }
        }
        [Console]::WriteLine((@{ id = $request.id; result = $sample } | ConvertTo-Json -Compress -Depth 5))
    } catch {
        [Console]::WriteLine((@{ id = $request.id; error = [string]$_.Exception.Message } | ConvertTo-Json -Compress -Depth 5))
    }
}
