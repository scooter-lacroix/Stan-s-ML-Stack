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
using System.Text;
using System.Threading;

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

    public class WindowTag {
        public uint pid;
        public string hwnd, title, windowClass;
    }

    public class WindowSample {
        public WindowTag identity;
        public int dpi, clientWidth, clientHeight, outerX, outerY, outerWidth, outerHeight;
        public int workX, workY, workWidth, workHeight, clientX, clientY;
        public int effectiveMinWidth, effectiveMinHeight;
        public bool withinWorkArea;

        public bool SameGeometry(WindowSample other) {
            return other != null && identity.hwnd == other.identity.hwnd && dpi == other.dpi &&
                clientWidth == other.clientWidth && clientHeight == other.clientHeight &&
                outerX == other.outerX && outerY == other.outerY &&
                outerWidth == other.outerWidth && outerHeight == other.outerHeight &&
                workX == other.workX && workY == other.workY &&
                workWidth == other.workWidth && workHeight == other.workHeight;
        }
    }

    public class StartupObservation {
        public double elapsedMs;
        public string state;
        public WindowSample window;
    }

    public class StartupReport {
        public int polls, visibleUntitledOrHelperPolls;
        public bool verified;
        public string failure;
        public StartupObservation firstUsable, stable;
        public List<StartupObservation> observations = new List<StartupObservation>();
        public List<WindowTag> nonProductWindows = new List<WindowTag>();
    }

    public class ProcessSample {
        public uint pid, parent;
        public string name;
        public long rssKiB, privateKiB;
        public string startTicks;
        public double cpuMs;
    }

    [DllImport("shell32.dll", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)]
    static extern IntPtr CommandLineToArgvW(string command, out int argc);
    [DllImport("kernel32.dll", ExactSpelling=true)]
    static extern IntPtr LocalFree(IntPtr address);

    public static string BrowserProfileArgument(string command) {
        if (String.IsNullOrWhiteSpace(command)) return null;
        var args = CommandLineToArgvW(command, out int count);
        if (args == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
        try {
            const string Flag = "--user-data-dir=";
            string profile = null;
            for (int i = 1; i < count; i++) {
                string arg = Marshal.PtrToStringUni(Marshal.ReadIntPtr(args, i * IntPtr.Size));
                if (arg == "--") break;
                if (arg == "--type" || arg.StartsWith("--type=", StringComparison.Ordinal)) return null;
                if (!arg.StartsWith(Flag, StringComparison.Ordinal)) continue;
                if (profile != null || arg.Length == Flag.Length) return null;
                profile = arg.Substring(Flag.Length);
            }
            return profile;
        } finally { LocalFree(args); }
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
    delegate bool EnumCallback(IntPtr hwnd, IntPtr data);
    [DllImport("user32.dll", SetLastError=true)]
    static extern bool EnumWindows(EnumCallback callback, IntPtr data);
    [DllImport("user32.dll")]
    static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint owner);
    [DllImport("user32.dll", CharSet=CharSet.Unicode, ExactSpelling=true)]
    static extern int GetWindowTextW(IntPtr hwnd, StringBuilder text, int maximum);
    [DllImport("user32.dll", CharSet=CharSet.Unicode, ExactSpelling=true)]
    static extern int GetClassNameW(IntPtr hwnd, StringBuilder name, int maximum);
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
    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    static extern bool PrintWindow(IntPtr hwnd, IntPtr targetDc, uint flags);

    static List<(IntPtr handle, WindowTag tag)> VisibleOwnedWindows(int pid) {
        var windows = new List<(IntPtr, WindowTag)>();
        if (!EnumWindows((hwnd, data) => {
            GetWindowThreadProcessId(hwnd, out uint owner);
            if (owner != (uint)pid || !IsWindowVisible(hwnd)) return true;
            var title = new StringBuilder(256);
            var windowClass = new StringBuilder(256);
            GetWindowTextW(hwnd, title, title.Capacity);
            GetClassNameW(hwnd, windowClass, windowClass.Capacity);
            windows.Add((hwnd, new WindowTag {
                pid=owner, hwnd="0x" + hwnd.ToInt64().ToString("X"), title=title.ToString(),
                windowClass=windowClass.ToString()
            }));
            return true;
        }, IntPtr.Zero))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        return windows;
    }

    static bool IsProduct(WindowTag tag) { return tag.title == "Rusty Stack"; }

    public static WindowSample Window(int pid, int cssWidth, int cssHeight, bool forScreenshot = false) {
        var candidates = VisibleOwnedWindows(pid).FindAll(window => IsProduct(window.tag));
        if (candidates.Count != 1)
            throw new InvalidOperationException("The installed app must have exactly one visible owned Rusty Stack HWND.");
        var candidate = candidates[0];
        return ReadWindow(candidate.handle, candidate.tag, cssWidth, cssHeight, forScreenshot);
    }

    public static void PrintOwnedClient(int pid, WindowSample expected, IntPtr targetDc) {
        if (targetDc == IntPtr.Zero || expected == null || expected.clientWidth <= 0 || expected.clientHeight <= 0)
            throw new ArgumentException("A usable owned client and bitmap device context are required.");
        var candidates = VisibleOwnedWindows(pid).FindAll(window => IsProduct(window.tag));
        if (candidates.Count != 1 || candidates[0].tag.hwnd != expected.identity.hwnd ||
            candidates[0].tag.pid != expected.identity.pid)
            throw new InvalidOperationException("The exact owned print HWND changed.");
        var owned = candidates[0];
        IntPtr restore = SetThreadDpiAwarenessContext(new IntPtr(-4));
        if (restore == IntPtr.Zero)
            throw new InvalidOperationException("Could not print the DPI-aware owned client.");
        try {
            if (GetForegroundWindow() != owned.handle ||
                !expected.SameGeometry(ReadWindow(owned.handle,owned.tag,0,0,false)))
                throw new InvalidOperationException("The owned print viewport is no longer the verified foreground client.");
            const uint PW_CLIENTONLY = 1;
            if (!PrintWindow(owned.handle,targetDc,PW_CLIENTONLY))
                throw new InvalidOperationException("The installed window could not print its composited client.");
            if (GetForegroundWindow() != owned.handle ||
                !expected.SameGeometry(ReadWindow(owned.handle,owned.tag,0,0,false)))
                throw new InvalidOperationException("The owned print viewport changed during diagnostic capture.");
        } finally { SetThreadDpiAwarenessContext(restore); }
    }

    public static WindowSample FrameWindow(int pid, int minWidth, int minHeight) {
        if (minWidth <= 0 || minHeight <= 0) throw new ArgumentException("Expected configured frame viewport minimums.");
        // The compact product scrolls the whole document, including its
        // rail. Use the largest visible client for the hybrid rail workload;
        // the separate functional QA still explicitly verifies the minimum.
        var current = Window(pid,0,0);
        int horizontalChrome = current.outerWidth-current.clientWidth;
        int verticalChrome = current.outerHeight-current.clientHeight;
        int physicalWidth = current.workWidth-horizontalChrome-24;
        int physicalHeight = current.workHeight-verticalChrome-24;
        if (physicalWidth <= 0 || physicalHeight <= 0) throw new InvalidOperationException("No visible native viewport for frame timing.");
        int cssWidth = (int)Math.Floor(physicalWidth*96.0/current.dpi);
        int cssHeight = (int)Math.Floor(physicalHeight*96.0/current.dpi);
        var sample = Window(pid,cssWidth,cssHeight);
        var state = GeometryState(sample,minWidth,minHeight);
        if (state != "usable") throw new InvalidOperationException("Installed frame viewport is not usable: " + state);
        return sample;
    }

    static WindowSample ReadWindow(IntPtr hwnd, WindowTag tag, int cssWidth, int cssHeight, bool forScreenshot) {
        GetWindowThreadProcessId(hwnd, out uint owner);
        if (owner != tag.pid || !IsWindowVisible(hwnd))
            throw new InvalidOperationException("The owned native Rusty Stack HWND is no longer visible.");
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
                if (client.right <= 0 || client.bottom <= 0)
                    throw new InvalidOperationException("Native screenshot requires a usable app client.");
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
                identity = tag, dpi = dpi, clientWidth = client.right, clientHeight = client.bottom,
                outerWidth = outer.right - outer.left, outerHeight = outer.bottom - outer.top,
                outerX = outer.left, outerY = outer.top,
                workX = info.work.left, workY = info.work.top,
                workWidth = info.work.right - info.work.left, workHeight = info.work.bottom - info.work.top,
                withinWorkArea = withinWorkArea, clientX = origin.x, clientY = origin.y
            };
        } finally { SetThreadDpiAwarenessContext(restore); }
    }

    static string GeometryState(WindowSample sample, double minWidth, double minHeight) {
        if (sample.clientWidth <= 0 || sample.clientHeight <= 0) return "zero-client";
        // An actual positive client already overhanging is a failure even if
        // it changes moments later; stabilization never masks early overflow.
        if (!sample.withinWorkArea) return "outside-work-area";
        int chromeW = sample.outerWidth - sample.clientWidth;
        int chromeH = sample.outerHeight - sample.clientHeight;
        int availableW = sample.workWidth - chromeW, availableH = sample.workHeight - chromeH;
        if (chromeW < 0 || chromeH < 0 || availableW <= 0 || availableH <= 0 ||
            sample.clientWidth > availableW || sample.clientHeight > availableH)
            return "inconsistent-physical-geometry";
        sample.effectiveMinWidth = Math.Min(availableW, (int)Math.Round(minWidth*sample.dpi/96.0,MidpointRounding.AwayFromZero));
        sample.effectiveMinHeight = Math.Min(availableH, (int)Math.Round(minHeight*sample.dpi/96.0,MidpointRounding.AwayFromZero));
        if (sample.clientWidth < sample.effectiveMinWidth || sample.clientHeight < sample.effectiveMinHeight)
            return "below-effective-minimum";
        return "usable";
    }

    public static StartupReport StartupWindow(int pid, double minWidth, double minHeight) {
        if (minWidth <= 0 || minHeight <= 0) throw new ArgumentException("Expected the configured minimum window dimensions.");
        var clock = Stopwatch.StartNew();
        var report = new StartupReport();
        var helpersSeen = new HashSet<string>();
        StartupObservation prior = null;
        StartupObservation stableSince = null;
        int consecutive = 0;
        while (clock.ElapsedMilliseconds < 10000) {
            report.polls++;
            var all = VisibleOwnedWindows(pid);
            var candidates = all.FindAll(window => IsProduct(window.tag));
            if (all.Count > candidates.Count) report.visibleUntitledOrHelperPolls++;
            foreach (var window in all) {
                if (!IsProduct(window.tag) && helpersSeen.Add(window.tag.hwnd))
                    report.nonProductWindows.Add(window.tag);
            }
            if (candidates.Count > 1) {
                report.failure = "More than one visible owned HWND has the exact product title.";
                return report;
            }
            if (candidates.Count == 1) {
                var candidate = candidates[0];
                WindowSample geometry;
                try {
                    geometry = ReadWindow(candidate.handle,candidate.tag,0,0,false);
                } catch (Win32Exception) {
                    // The HWND may have changed while being sampled. A
                    // different valid window must still prove usable bounds.
                    geometry = null;
                } catch (InvalidOperationException) {
                    geometry = null;
                }
                if (geometry != null) {
                    string state = GeometryState(geometry,minWidth,minHeight);
                    var observation = new StartupObservation {
                        elapsedMs=clock.Elapsed.TotalMilliseconds,state=state,window=geometry
                    };
                    if (prior == null || state != prior.state || !geometry.SameGeometry(prior.window))
                        report.observations.Add(observation);
                    prior = observation;
                    if (state == "outside-work-area" || state == "inconsistent-physical-geometry") {
                        report.failure = "The first observed positive client or its decorated frame exceeded native bounds.";
                        return report;
                    }
                    if (state == "usable") {
                        if (report.firstUsable == null) report.firstUsable = observation;
                        if (stableSince == null || !geometry.SameGeometry(stableSince.window)) {
                            stableSince = observation;
                            consecutive = 1;
                        } else {
                            consecutive++;
                        }
                        if (consecutive >= 3 && observation.elapsedMs-stableSince.elapsedMs >= 30) {
                            report.stable=observation;
                            report.verified=true;
                            return report;
                        }
                        Thread.Sleep(10);
                        continue;
                    }
                }
            }
            stableSince = null;
            consecutive = 0;
            Thread.Sleep(10);
        }
        report.failure = "No stable visible titled app client met its effective native minimum.";
        return report;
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

function Get-ExactDirectoryPresence {
    param ([string] $ExpectedPath)
    try { $attributes = [IO.File]::GetAttributes($ExpectedPath) }
    catch [IO.FileNotFoundException] { return $false }
    catch [IO.DirectoryNotFoundException] { return $false }
    if (($attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0 -or
        ($attributes -band [IO.FileAttributes]::Directory) -eq 0) {
        throw 'The exact native managed directory is redirected or not a directory.'
    }
    return $true
}

function Read-PathFingerprint {
    param ([Microsoft.Win32.RegistryKey] $RootKey,[string] $SubKey)
    $key = $RootKey.OpenSubKey($SubKey,$false)
    if ($null -eq $key) { return @{present=$false} }
    try {
        $value = $key.GetValue('Path',$null,[Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        if ($null -eq $value) { return @{present=$false} }
        if ($value -isnot [string]) { throw 'Expected the exact registry PATH value to be a string.' }
        $kind = $key.GetValueKind('Path').ToString()
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $digest = [Convert]::ToHexString($sha.ComputeHash([Text.Encoding]::Unicode.GetBytes($value))).ToLowerInvariant() }
        finally { $sha.Dispose() }
        return @{present=$true;kind=$kind;sha256=$digest}
    } finally { $key.Dispose() }
}

function Get-DefaultModelBrowserLocation([string]$Candidate) {
    # Match only the observed owned browser argument, not a caller-supplied
    # file read. The shell diagnostic separately proves non-reparse ancestry.
    if ($Candidate -notmatch '^[A-Z]:[\\/]' -or -not [IO.Path]::IsPathFullyQualified($Candidate)) { return }
    $absolute=[IO.Path]::GetFullPath($Candidate).TrimEnd('\')
    $known=[Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData,
        [Environment+SpecialFolderOption]::DoNotVerify)
    if ($known -notmatch '^[A-Z]:[\\/]') { return }
    $root=Join-Path $known 'io.github.scooterlacroix.RustyStack'
    if ($absolute -ieq $root -and (Get-ExactDirectoryPresence $root)) { return 'app-root' }
    $browserRoot=Join-Path $root 'EBWebView'
    if ($absolute -ieq $browserRoot -and (Get-ExactDirectoryPresence $root) -and
        (Get-ExactDirectoryPresence $browserRoot)) { return 'app-root-ebwebview' }
}

function Native-ReadOnlySnapshot {
    $local = [Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
    if (-not $local -or -not (Get-ExactDirectoryPresence $local)) { throw 'Cannot attest the current user LocalAppData known folder.' }
    $nativeRoot=Join-Path $local 'Rusty Stack'
    $rootPresent=Get-ExactDirectoryPresence $nativeRoot
    $componentsPresent = $false
    if ($rootPresent) { $componentsPresent=Get-ExactDirectoryPresence (Join-Path $nativeRoot 'components') }
    # No enumeration or contents of user directories. Return only two
    # known-folder presence bits and non-reversible PATH fingerprints.
    return @{rootPresent=$rootPresent;componentsPresent=$componentsPresent
        userPath=(Read-PathFingerprint ([Microsoft.Win32.Registry]::CurrentUser) 'Environment')
        machinePath=(Read-PathFingerprint ([Microsoft.Win32.Registry]::LocalMachine) 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment')}
}

[Console]::WriteLine('{"ready":true}')
while ($null -ne ($line = [Console]::ReadLine())) {
    try {
        $request = $line | ConvertFrom-Json
        switch ($request.op) {
            'startup-window' {
                $sample = [RustyQaWin32]::StartupWindow([int]$request.pid, [double]$request.minWidth, [double]$request.minHeight)
            }
            'window' {
                $sample = [RustyQaWin32]::Window([int]$request.pid, [int]($request.width ?? 0), [int]($request.height ?? 0))
            }
            'frame-window' {
                $sample = [RustyQaWin32]::FrameWindow([int]$request.pid, [int]$request.minWidth, [int]$request.minHeight)
            }
            'native-store-snapshot' {
                $sample = Native-ReadOnlySnapshot
            }
            'processes' {
                $sample = @([RustyQaWin32]::ProcessTree([uint32]$request.pid))
            }
            'webview-profile' {
                # Examine only the owned app and its direct WebView2 children.
                # Never return a full command line or scan any profile folders.
                $root = [uint32] $request.pid
                $tree = @([RustyQaWin32]::ProcessTree($root))
                $appIdentity = @($tree | Where-Object { $_.pid -eq $root -and $_.name -eq 'rusty-stack-desktop' })
                if ($appIdentity.Count -ne 1) { throw 'No owned installed process for WebView2 profile attestation.' }
                $sample = @(
                    foreach ($entry in $tree) {
                        if ($entry.parent -ne $root -or $entry.name -ne 'msedgewebview2') { continue }
                        $info = Get-CimInstance -ClassName Win32_Process -Filter ('ProcessId = ' + $entry.pid) -Property ProcessId, ParentProcessId, CommandLine
                        if ($null -eq $info -or $info.ParentProcessId -ne $root -or $info.ProcessId -ne $entry.pid) { continue }
                        $path = [RustyQaWin32]::BrowserProfileArgument($info.CommandLine)
                        if (-not $path) { continue }
                        $candidate = Get-Process -Id $entry.pid -ErrorAction SilentlyContinue
                        if ($null -eq $candidate) { continue }
                        try {
                            if ($candidate.StartTime.ToUniversalTime().Ticks.ToString([Globalization.CultureInfo]::InvariantCulture) -cne $entry.startTicks) { continue }
                            if ($request.defaultModels -eq $true) {
                                @{ parentPid=$root; ownerStartTicks=$appIdentity[0].startTicks; browserPid=$entry.pid;
                                   browserStartTicks=$entry.startTicks; defaultLocation=(Get-DefaultModelBrowserLocation $path) }
                            } else {
                                @{ parentPid=$root; ownerStartTicks=$appIdentity[0].startTicks; browserPid=$entry.pid;
                                   browserStartTicks=$entry.startTicks; dataDir=$path }
                            }
                        } finally { $candidate.Dispose() }
                    }
                )
            }
            'screen' {
                Add-Type -AssemblyName System.Drawing.Common
                $ownedPrint = $request.strictForeground -eq $true
                $sample = [RustyQaWin32]::Window([int]$request.pid, 0, 0, (-not $ownedPrint))
                $bitmap = if ($ownedPrint) {
                    [Drawing.Bitmap]::new($sample.clientWidth, $sample.clientHeight, [Drawing.Imaging.PixelFormat]::Format24bppRgb)
                } else { [Drawing.Bitmap]::new($sample.clientWidth, $sample.clientHeight) }
                try {
                    $graphics = [Drawing.Graphics]::FromImage($bitmap)
                    try {
                        if ($ownedPrint) {
                            # Print the HWND itself, never screen pixels from
                            # nearby or transiently overlapping windows.
                            $targetDc = $graphics.GetHdc()
                            try { [RustyQaWin32]::PrintOwnedClient([int]$request.pid, $sample, $targetDc) }
                            finally { $graphics.ReleaseHdc($targetDc) }
                        } else {
                            $size = [Drawing.Size]::new($sample.clientWidth, $sample.clientHeight)
                            $graphics.CopyFromScreen($sample.clientX, $sample.clientY, 0, 0, $size)
                        }
                    } finally { $graphics.Dispose() }
                    if ($ownedPrint) {
                        # Some composited HWNDs return success with a blank
                        # client. That is not useful native visual evidence.
                        $colors = [Collections.Generic.HashSet[int]]::new()
                        foreach ($xFraction in @(0.1,0.3,0.5,0.7,0.9)) {
                            foreach ($yFraction in @(0.1,0.3,0.5,0.7,0.9)) {
                                $x = [int][Math]::Floor($xFraction * $sample.clientWidth)
                                $y = [int][Math]::Floor($yFraction * $sample.clientHeight)
                                $null = $colors.Add($bitmap.GetPixel($x,$y).ToArgb())
                            }
                        }
                        if ($colors.Count -lt 2) { throw 'The owned HWND returned a blank printed client; no diagnostic screenshot was saved.' }
                    }
                    $bitmap.Save([string]$request.path, [Drawing.Imaging.ImageFormat]::Png)
                } finally { $bitmap.Dispose() }
            }
            default { throw "Unknown Windows QA control: $($request.op)" }
        }
        [Console]::WriteLine((@{ id = $request.id; result = $sample } | ConvertTo-Json -Compress -Depth 8))
    } catch {
        [Console]::WriteLine((@{ id = $request.id; error = [string]$_.Exception.Message } | ConvertTo-Json -Compress -Depth 8))
    }
}
