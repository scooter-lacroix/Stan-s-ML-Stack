param(
    [Parameter(Mandatory=$true)][int] $AppPid,
    [Parameter(Mandatory=$true)][ValidateSet('Overview', 'Catalog', 'Guide', 'Scroll', 'Frames')][string] $Route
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

    public static void AssertForeground(IntPtr hwnd) {
        if (!IsWindowVisible(hwnd) || GetForegroundWindow() != hwnd)
            throw new InvalidOperationException("The installed app lost native foreground focus.");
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

if ($Route -eq 'Frames') {
    # Prove the input independently from the app recorder. No browser
    # debugging, clipboard interception, privilege/OS changes or JS injection.
    function Wait-WhileForeground {
        param ([scriptblock] $Check, [string] $Label, [int] $TimeoutMs = 1400)
        $deadline = [Diagnostics.Stopwatch]::StartNew()
        do {
            [RustyQaKeys]::AssertForeground($window)
            try { $result = & $Check } catch [System.Windows.Automation.ElementNotAvailableException] { $result = $null }
            [RustyQaKeys]::AssertForeground($window)
            if ($result) { return $result }
            Start-Sleep -Milliseconds 32
        } while ($deadline.ElapsedMilliseconds -lt $TimeoutMs)
        throw "Timed out observing the installed app's $Label without leaving the owned HWND."
    }

    function Focus-AndPressEnter {
        param ([System.Windows.Automation.AutomationElement] $Control, [string] $Label)
        [RustyQaKeys]::AssertForeground($window)
        $Control.SetFocus()
        $null = Wait-WhileForeground { $Control.Current.HasKeyboardFocus } "keyboard focus on '$Label'"
        [RustyQaKeys]::Press($window, 13)
    }

    function Read-ReadonlyAutomationText {
        param ([System.Windows.Automation.AutomationElement] $Control)
        # A modern readonly textarea exposes ValuePattern. Some WebView2
        # versions expose TextPattern instead; require its readonly attribute.
        $pattern = $null
        if ($Control.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern, [ref] $pattern)) {
            if (-not $pattern.Current.IsReadOnly) { throw 'Frame timing receipt was not exposed as readonly.' }
            $value = [string] $pattern.Current.Value
        } elseif ($Control.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern, [ref] $pattern)) {
            $range = $pattern.DocumentRange
            $readOnly = $range.GetAttributeValue([System.Windows.Automation.TextPattern]::IsReadOnlyAttribute)
            if ($readOnly -isnot [bool] -or -not $readOnly) { throw 'Frame timing text lacked a readonly UI Automation attribute.' }
            $value = $range.GetText(300001)
        } else {
            throw 'The installed WebView does not expose accessible frame timing JSON.'
        }
        if ([string]::IsNullOrWhiteSpace($value) -or $value.Length -gt 300000) {
            throw 'The accessible frame timing receipt was empty or exceeded its size bound.'
        }
        return $value
    }

    # Cache static navigation controls before recording. Verify dynamic headings
    # separately inside the owned UI tree after every actual route transition.
    $checks = Wait-AppState { Find-AppControl 'Checks' } 'Checks navigation link'
    $overview = Wait-AppState { Find-AppControl 'Overview' } 'Overview navigation link'
    $catalog = Wait-AppState { Find-AppControl 'Components' } 'Components navigation link'
    Focus-AndPressEnter $checks 'Checks'
    $begin = Wait-AppState { Find-AppControl 'Measure frame timing' } 'optional frame timing control'
    Focus-AndPressEnter $begin 'Measure frame timing'
    $confirm = Wait-AppState { Find-AppControl 'Start 8-second capture' } 'explicit frame timing confirmation'
    $confirm.SetFocus()
    $null = Wait-WhileForeground { $confirm.Current.HasKeyboardFocus } 'keyboard focus on the capture confirmation'

    $captureDurationMs = 8000
    $edgeGraceMs = 250
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $armPressed = $watch.Elapsed.TotalMilliseconds
    [RustyQaKeys]::Press($window, 13)
    $null = Wait-WhileForeground { Find-AppControl 'Cancel frame capture' } 'live capture indicator'
    $armObserved = $watch.Elapsed.TotalMilliseconds
    # Allow the normal recorder to establish its leading frame before real
    # input. Only the later keyboard-to-arrival intervals enter the gate.
    while ($watch.Elapsed.TotalMilliseconds -lt ($armObserved + $edgeGraceMs + 25)) {
        [RustyQaKeys]::AssertForeground($window)
        Start-Sleep -Milliseconds 32
    }

    $focusCondition = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::HasKeyboardFocusProperty, $true)
    function Read-OwnedFocus {
        $node = $automation.FindFirst([System.Windows.Automation.TreeScope]::Descendants, $focusCondition)
        if ($null -ne $node) { return ($node.GetRuntimeId() -join ',') }
    }

    $observations = [Collections.Generic.List[object]]::new()
    $from = 'checks'
    $firstTabMs = $null
    for ($turn = 0; $turn -lt 16; $turn++) {
        $toCatalog = ($turn % 2) -eq 0
        $targetLink = if ($toCatalog) { $catalog } else { $overview }
        $targetRoute = if ($toCatalog) { 'components' } else { 'overview' }
        $title = if ($toCatalog) { 'Explore components.' } else { 'Your ML workstation.' }
        # Use the application's own focus order during capture. Query the
        # owned UIA subtree to witness each move before issuing another key.
        $tabs = [Collections.Generic.List[double]]::new()
        while ($tabs.Count -lt 12 -and -not $targetLink.Current.HasKeyboardFocus) {
            $priorFocus = Wait-WhileForeground { Read-OwnedFocus } 'the current owned keyboard focus'
            $at = $watch.Elapsed.TotalMilliseconds
            [RustyQaKeys]::ReverseTab($window)
            $tabs.Add($at)
            if ($null -eq $firstTabMs) { $firstTabMs = $at }
            $null = Wait-WhileForeground {
                $focused = Read-OwnedFocus
                if ($focused -and $focused -cne $priorFocus) { $focused }
            } 'the next owned focus target reached by reverse Tab'
        }
        if ($tabs.Count -eq 0 -or -not $targetLink.Current.HasKeyboardFocus) {
            throw "Native reverse Tab did not reach the expected $targetRoute link."
        }
        $pressed = $watch.Elapsed.TotalMilliseconds
        [RustyQaKeys]::Press($window, 13)
        $heading = Wait-WhileForeground {
            $node = Find-AppControl $title
            if ($null -ne $node -and -not $node.Current.IsOffscreen) { $node }
        } "visible route heading '$title'"
        $observations.Add(@{
            fromRoute=$from; route=$targetRoute; heading=$heading.Current.Name; enterKey='Enter'
            tabChord='Shift+Tab'; tabPressesMs=$tabs.ToArray(); pressedMs=$pressed; observedMs=$watch.Elapsed.TotalMilliseconds
        })
        $from = $targetRoute
        if ($watch.Elapsed.TotalMilliseconds -ge ($captureDurationMs - 50)) { throw 'Eight real navigation pairs did not complete inside the capture.' }
        # Preserve the minimum sustained span without adding fixed pauses
        # when genuine input/route observation has already consumed the slot.
        if ($turn -lt 15) {
            $nextAt = $firstTabMs + 145 * ($turn + 1)
            while ($watch.Elapsed.TotalMilliseconds -lt $nextAt) {
                [RustyQaKeys]::AssertForeground($window)
                Start-Sleep -Milliseconds 16
            }
        }
    }

    # A completed recorder is retained when leaving Checks. Stay foreground
    # until the natural 8s deadline plus its 250ms acquisition grace, then
    # reopen the read-only UI without adding any events to the recording.
    while ($watch.Elapsed.TotalMilliseconds -lt ($armObserved + $captureDurationMs + $edgeGraceMs + 100)) {
        [RustyQaKeys]::AssertForeground($window)
        Start-Sleep -Milliseconds 32
    }
    $reopenPressed = $watch.Elapsed.TotalMilliseconds
    Focus-AndPressEnter $checks 'Checks'
    $null = Wait-WhileForeground { Find-AppControl 'Frame timing results' } 'retained frame timing results'
    $reopenObserved = $watch.Elapsed.TotalMilliseconds
    $reveal = Wait-WhileForeground { Find-AppControl 'Show frame timing JSON' } 'frame timing receipt disclosure'
    Focus-AndPressEnter $reveal 'Show frame timing JSON'
    $field = Wait-WhileForeground { Find-AppControl 'Frame timing JSON' } 'readonly frame timing JSON'
    [RustyQaKeys]::AssertForeground($window)
    $value = Read-ReadonlyAutomationText $field
    [RustyQaKeys]::AssertForeground($window)
    Write-Output (@{
        route=$Route; windowPid=$AppPid; foregroundVerified=$true; reportReadMethod='readonly-ui-automation'
        arm=@{pressedMs=$armPressed; observedMs=$armObserved}
        reopen=@{pressedMs=$reopenPressed; observedMs=$reopenObserved}
        readAtMs=$watch.Elapsed.TotalMilliseconds
        navigation=$observations.ToArray(); captureJson=$value
    } | ConvertTo-Json -Compress -Depth 7)
    exit 0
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
