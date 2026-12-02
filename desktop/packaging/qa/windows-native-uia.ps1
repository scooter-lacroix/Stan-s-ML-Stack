param(
    [Parameter(Mandatory=$true)][int] $AppPid,
    [Parameter(Mandatory=$true)][ValidateSet('Overview', 'Catalog', 'Guide')][string] $Route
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
        var down = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=vk } } };
        var up = new Input { type=1, value=new InputUnion { key=new KeyInput { vk=vk, flags=2 } } };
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
if ($window -eq [IntPtr]::Zero) { throw 'The installed application has no native HWND.' }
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
