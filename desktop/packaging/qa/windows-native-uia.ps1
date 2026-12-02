param(
    [Parameter(Mandatory=$true)][int] $AppPid,
    [Parameter(Mandatory=$true)][ValidateSet('Overview', 'Catalog', 'Guide', 'Scroll')][string] $Route
)
# Windows PowerShell 5.1 ships the native .NET Framework UI Automation client.
# Every accessibility query starts at the owned installed app's HWND.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -TypeDefinition @'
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

    public static void Press(IntPtr hwnd, ushort vk) {
        // Never queue a key to a process whose window we did not launch.
        if (GetForegroundWindow() != hwnd)
            throw new InvalidOperationException("The installed app lost native foreground focus.");
        uint extended = vk >= 33 && vk <= 40 ? 1u : 0u; // KEYEVENTF_EXTENDEDKEY for navigation keys.
        var down = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=vk, flags=extended } } };
        var up = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=vk, flags=extended | 2u } } };
        if (SendInput(2, new [] { down, up }, Marshal.SizeOf(typeof(Input))) != 2)
            throw new Win32Exception(Marshal.GetLastWin32Error(), "Sending native keyboard input failed.");
    }
}
'@

$owner = Get-Process -Id $AppPid
if ($owner.ProcessName -ne 'rusty-stack-desktop') {
    throw "PID $AppPid is not the isolated installed application."
}
$window = $owner.MainWindowHandle
if ($window -eq [IntPtr]::Zero -or $owner.MainWindowTitle -cne 'Rusty Stack') {
    throw 'The installed application has no visible Rusty Stack HWND with its exact product title.'
}
[RustyQaKeys]::RequireForeground($window)
$automation = [System.Windows.Automation.AutomationElement]::FromHandle($window)
if ($null -eq $automation -or $automation.Current.ProcessId -ne $AppPid) {
    throw 'Could not resolve the owned native application UI Automation subtree.'
}

function Find-AppControl {
    param ([string] $Name)
    $condition = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::NameProperty, $Name)
    $automation.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $condition)
}

function Wait-AppState {
    param ([scriptblock] $Check, [string] $Label)
    $timeout = [Diagnostics.Stopwatch]::StartNew()
    while ($timeout.ElapsedMilliseconds -lt 7000) {
        try { $result = & $Check } catch [System.Windows.Automation.ElementNotAvailableException] { $result = $null }
        if ($result) { return $result }
        Start-Sleep -Milliseconds 120
    }
    throw "Timed out waiting for the installed app's accessible $Label."
}

function Assert-Focus {
    param ([string] $Name)
    # UIAutomation FocusedElement may belong to another app. Read only the
    # focus property of a descendant already found within this app's HWND.
    $null = Wait-AppState {
        $candidate = Find-AppControl $Name
        $null -ne $candidate -and $candidate.Current.HasKeyboardFocus
    } "keyboard focus on '$Name'"
}

if ($Route -eq 'Scroll') {
    # Exercise real scrolling at approximately held-key autorepeat cadence.
    # UIA coordinates prove movement, while QPC limits PresentMon analysis to
    # the active input interval. No idle gap is treated as a dropped frame.
    $search = Wait-AppState { Find-AppControl 'Search components' } 'catalog search'
    $initial = $search.Current.BoundingRectangle.Top
    $moved = $false
    $presses = 0
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $qpcStartMs = [Diagnostics.Stopwatch]::GetTimestamp() * 1000.0 / [Diagnostics.Stopwatch]::Frequency
    while ($clock.ElapsedMilliseconds -lt 4500) {
        $key = if (([Math]::Floor($presses / 20) % 2) -eq 0) { 40 } else { 38 }
        [RustyQaKeys]::Press($window, $key) # VK_DOWN, then VK_UP
        $presses++
        Start-Sleep -Milliseconds 70
        if (-not $moved -and ($presses % 8) -eq 0) {
            $current = Find-AppControl 'Search components'
            if ($null -ne $current) {
                $moved = $current.Current.IsOffscreen -or [Math]::Abs($current.Current.BoundingRectangle.Top - $initial) -gt 20
            }
        }
    }
    $qpcEndMs = [Diagnostics.Stopwatch]::GetTimestamp() * 1000.0 / [Diagnostics.Stopwatch]::Frequency
    if (-not $moved) { throw 'Owned catalog did not show a native scroll offset, so no frame sample is certified.' }
    Write-Output (@{ route=$Route; presses=$presses; qpcStartMs=$qpcStartMs; qpcEndMs=$qpcEndMs; observedMovement=$true } | ConvertTo-Json -Compress)
    exit 0
}

$destinations = @{
    'Overview' = @('Overview', 'Overview', 'Your ML workstation.')
    'Catalog' = @('Overview', 'Components', 'Explore components.')
    'Guide' = @('Checks', 'Guided setup', 'Set up your stack.')
}
$origin, $destination, $title = $destinations[$Route]
$before = Wait-AppState { Find-AppControl $origin } "navigation item '$origin'"
$before.SetFocus()
Assert-Focus $origin
$keys = @()
if ($origin -ne $destination) {
    [RustyQaKeys]::Press($window, 9) # VK_TAB
    Assert-Focus $destination
    $keys += 'Tab'
}
[RustyQaKeys]::Press($window, 13) # VK_RETURN
$keys += 'Enter'
$heading = Wait-AppState { Find-AppControl $title } "route heading '$title'"
if ($Route -eq 'Catalog') {
    $null = Wait-AppState { Find-AppControl 'Select ROCm for review' } 'live catalog component checkbox'
}
Write-Output (@{
    route=$Route; origin=$origin; destination=$destination; heading=$heading.Current.Name; nativeKeys=$keys
} | ConvertTo-Json -Compress)
