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
Add-Type -AssemblyName WindowsBase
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
    param ([scriptblock] $AppStateProbe, [string] $AppStateDescription, [object[]] $AppStateArguments = @())
    $stateTimer = [Diagnostics.Stopwatch]::StartNew()
    while ($stateTimer.ElapsedMilliseconds -lt 7000) {
        try { $stateMatch = & $AppStateProbe @AppStateArguments }
        catch [System.Windows.Automation.ElementNotAvailableException] { $stateMatch = $null }
        if ($stateMatch) { return $stateMatch }
        Start-Sleep -Milliseconds 120
    }
    throw "Timed out waiting for the installed app's accessible $AppStateDescription."
}

function Assert-Focus {
    param ([string] $Name)
    # UIAutomation FocusedElement may belong to another app. Read only the
    # focus property of a descendant already found within this app's HWND.
    $null = Wait-AppState {
        param($expectedFocusName)
        $candidate = Find-AppControl $expectedFocusName
        $null -ne $candidate -and $candidate.Current.HasKeyboardFocus
    } "keyboard focus on '$Name'" -AppStateArguments @($Name)
}

if ($Route -eq 'Frames') {
    # Prove the input independently from the app recorder. No browser
    # debugging, clipboard interception, privilege/OS changes or JS injection.
    function Wait-WhileForeground {
        param ([scriptblock] $ForegroundProbe, [string] $ForegroundDescription, [object[]] $ForegroundArguments = @())
        $foregroundTimer = [Diagnostics.Stopwatch]::StartNew()
        do {
            [RustyQaKeys]::AssertForeground($window)
            try { $foregroundMatch = & $ForegroundProbe @ForegroundArguments }
            catch [System.Windows.Automation.ElementNotAvailableException] { $foregroundMatch = $null }
            [RustyQaKeys]::AssertForeground($window)
            if ($foregroundMatch) { return $foregroundMatch }
            Start-Sleep -Milliseconds 32
        } while ($foregroundTimer.ElapsedMilliseconds -lt 1400)
        throw "Timed out observing the installed app's $ForegroundDescription without leaving the owned HWND."
    }

    function Focus-AndPressEnter {
        param ([System.Windows.Automation.AutomationElement] $Control, [string] $Label)
        [RustyQaKeys]::AssertForeground($window)
        $Control.SetFocus()
        $null = Wait-WhileForeground {
            param($expectedFocusControl)
            $expectedFocusControl.Current.HasKeyboardFocus
        } "keyboard focus on '$Label'" -ForegroundArguments @($Control)
        [RustyQaKeys]::Press($window, 13)
    }

    function Read-ReadonlyTextChunks {
        param ($TextProvider, [int] $ChunkUnits, [bool] $ValueReadOnly)
        $document = $TextProvider.DocumentRange
        if ($null -eq $document) { throw 'The readonly frame timing control exposed no document range.' }
        $readOnly = $document.GetAttributeValue([System.Windows.Automation.TextPattern]::IsReadOnlyAttribute)
        # Some providers expose the readonly state on the value pattern only.
        # Never accept a conflicting writable result from either pattern.
        if (($readOnly -is [bool] -and -not $readOnly) -or ($readOnly -isnot [bool] -and -not $ValueReadOnly)) {
            throw 'Frame timing text lacked a readonly UI Automation attribute.'
        }
        $start = [System.Windows.Automation.Text.TextPatternRangeEndpoint]::Start
        $end = [System.Windows.Automation.Text.TextPatternRangeEndpoint]::End
        $character = [System.Windows.Automation.Text.TextUnit]::Character
        $cursor = $document.Clone()
        $cursor.MoveEndpointByRange($end,$document,$start)
        if ($cursor.CompareEndpoints($start,$document,$start) -ne 0 -or
            $cursor.CompareEndpoints($end,$document,$start) -ne 0) {
            throw 'Frame timing text did not start at the actual document range start.'
        }

        $whole = [Text.StringBuilder]::new()
        $maxUnits = 300000
        $responseUnits = 4096
        while ($cursor.CompareEndpoints($start,$document,$end) -lt 0) {
            $chunk = $cursor.Clone()
            $moved = $chunk.MoveEndpointByUnit($end,$character,$ChunkUnits)
            $remainingOrder = $chunk.CompareEndpoints($end,$document,$end)
            if ($moved -le 0 -or $moved -gt $ChunkUnits -or $remainingOrder -gt 0 -or
                ($moved -lt $ChunkUnits -and $remainingOrder -lt 0) -or
                $chunk.CompareEndpoints($start,$cursor,$start) -ne 0 -or
                $chunk.CompareEndpoints($end,$cursor,$start) -le 0) {
                throw 'Frame timing text range did not make exact monotonic endpoint progress.'
            }

            # The UIA Character unit may span several UTF-16 code units.
            # Bound each response separately, and never accept a clipped
            # response or one shorter than the provider's moved units.
            $text = $chunk.GetText($responseUnits + 1)
            if ($null -eq $text -or $text.Length -lt $moved -or $text.Length -gt $responseUnits) {
                throw 'The provider truncated a frame timing text range or exceeded its per-response bound.'
            }
            if ($whole.Length + $text.Length -gt $maxUnits) {
                throw 'The accessible frame timing receipt exceeded its size bound.'
            }
            $null = $whole.Append($text)

            $cursor.MoveEndpointByRange($end,$chunk,$end)
            $cursor.MoveEndpointByRange($start,$chunk,$end)
            if ($cursor.CompareEndpoints($start,$chunk,$end) -ne 0 -or
                $cursor.CompareEndpoints($end,$chunk,$end) -ne 0) {
                throw 'Frame timing text ranges were not exactly adjacent.'
            }
        }
        if ($cursor.CompareEndpoints($start,$document,$end) -ne 0 -or $whole.Length -eq 0) {
            throw 'The accessible frame timing receipt was empty or did not reach the document end.'
        }
        return $whole.ToString()
    }

    function Read-ReadonlyAutomationText {
        param ([System.Windows.Automation.AutomationElement] $Control)
        if ($Control.Current.Name -cne 'Frame timing JSON' -or
            $Control.Current.ControlType -ne [System.Windows.Automation.ControlType]::Edit) {
            throw 'The requested receipt is not the exact readonly diagnostic editor.'
        }
        $valuePattern = $null
        $valueReadOnly = $Control.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref] $valuePattern)
        $valuePrefix = $null
        if ($valueReadOnly) {
            if (-not $valuePattern.Current.IsReadOnly) { throw 'Frame timing receipt was not exposed as readonly.' }
            # Hosted WebView2 truncated this pattern to exactly 10,000
            # characters. It is only corroboration; never the receipt.
            $valuePrefix = [string]$valuePattern.Current.Value
        }
        $textPattern = $null
        if (-not $Control.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern,[ref] $textPattern)) {
            throw 'The installed WebView does not expose a complete readonly frame timing text range.'
        }

        $value = Read-ReadonlyTextChunks $textPattern 1021 $valueReadOnly
        $repeated = Read-ReadonlyTextChunks $textPattern 769 $valueReadOnly
        if (-not [string]::Equals($value,$repeated,[StringComparison]::Ordinal) -or
            ($null -ne $valuePrefix -and ([string]::IsNullOrEmpty($valuePrefix) -or
                -not $value.StartsWith($valuePrefix,[StringComparison]::Ordinal)))) {
            throw 'The readonly UI Automation frame timing text changed or was inconsistent across bounded reads.'
        }
        # Preserve Unicode exactly, including astral characters spanning
        # multiple code units, and fail closed on malformed surrogate data.
        $utf16 = [Text.UnicodeEncoding]::new($false,$false,$true)
        $null = $utf16.GetByteCount($value)
        return $value
    }

    function Find-RailLink {
        param ([string] $ExactLinkName)
        $name = [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::NameProperty,$ExactLinkName)
        $type = [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Hyperlink)
        $condition = [System.Windows.Automation.AndCondition]::new([System.Windows.Automation.Condition[]]@($name,$type))
        $linkMatches = $automation.FindAll([System.Windows.Automation.TreeScope]::Descendants,$condition)
        if ($linkMatches.Count -gt 1) { throw "Accessible rail link '$ExactLinkName' was not unique in the installed app." }
        if ($linkMatches.Count -eq 1) { return $linkMatches[0] }
    }

    function Reveal-OwnedNamedControl {
        param ([System.Windows.Automation.AutomationElement] $VisibilityControl, [string] $ExactVisibleName)
        [RustyQaKeys]::AssertForeground($window)
        if ($VisibilityControl.Current.Name -cne $ExactVisibleName) { throw 'The owned control did not retain its exact expected name.' }
        if (-not $VisibilityControl.Current.IsOffscreen) { return $false }
        $pattern = $null
        if (-not $VisibilityControl.TryGetCurrentPattern([System.Windows.Automation.ScrollItemPattern]::Pattern,[ref] $pattern)) {
            throw 'The real named control is offscreen and exposes no standard UIA ScrollItemPattern.'
        }
        $pattern.ScrollIntoView() # No synthetic focus or invocation.
        $null = Wait-WhileForeground {
            param($expectedVisibleControl)
            -not $expectedVisibleControl.Current.IsOffscreen
        } 'the named control in view' -ForegroundArguments @($VisibilityControl)
        return $true
    }

    function Find-VerifiedControlPoint {
        param ([System.Windows.Automation.AutomationElement] $TargetControl, [string] $ExactControlName)
        [RustyQaKeys]::AssertForeground($window)
        if ($TargetControl.Current.Name -cne $ExactControlName -or -not $TargetControl.Current.IsEnabled) {
            throw 'The exact named owned control was missing or disabled before the physical click.'
        }
        $repositioned = Reveal-OwnedNamedControl $TargetControl $ExactControlName
        $bounds = $TargetControl.Current.BoundingRectangle
        if ($bounds.IsEmpty -or $bounds.Width -le 1 -or $bounds.Height -le 1) {
            throw 'The exact named control had no usable accessible screen bounds.'
        }
        $point = [System.Windows.Point]::new(0,0)
        if (-not $TargetControl.TryGetClickablePoint([ref]$point)) {
            # Some providers omit the preferred clickable point. The
            # rectangle midpoint is only a candidate and must still pass
            # both native and exact UI Automation hit-testing.
            $point = [System.Windows.Point]::new(($bounds.Left + $bounds.Width / 2),($bounds.Top + $bounds.Height / 2))
        }
        $x = [int][Math]::Round($point.X)
        $y = [int][Math]::Round($point.Y)
        $screen = [System.Windows.Point]::new($x,$y)
        if (-not $bounds.Contains($screen)) {
            throw 'The reported clickable point was not inside the exact named control.'
        }
        [RustyQaKeys]::CheckOwnedPoint($window,$x,$y)
        $node = [System.Windows.Automation.AutomationElement]::FromPoint($screen)
        $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
        for ($depth = 0; $depth -lt 8 -and $null -ne $node; $depth++) {
            if ($node.Equals($TargetControl)) { return @{x=$x;y=$y;revealedByScrollItem=$repositioned} }
            if ($node.Equals($automation)) { break }
            $node = $walker.GetParent($node)
        }
        throw 'The owned native hit did not identify the exact named accessible control.'
    }

    function Read-ScopedNamedFocus {
        # Restrict the failure log to the owned tree and standard QA names.
        $condition = [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::HasKeyboardFocusProperty,$true)
        $focused = $automation.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$condition)
        if ($null -eq $focused) { return $null }
        $known = @('Overview','Components','Checks','Guided setup','Cancel frame capture','Measure frame timing',
            'Start 8-second capture','Frame timing results','Show frame timing JSON','Frame timing JSON',
            'Your ML workstation.','Explore components.','Check your workstation.','Search components')
        $observedName = $focused.Current.Name
        $safeName = $null
        if ($observedName -cin $known) { $safeName = $observedName }
        return @{name=$safeName; controlType=$focused.Current.ControlType.ProgrammaticName}
    }

    function Find-FrameButton {
        param ([string] $ExactButtonName)
        $buttonName = [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::NameProperty,$ExactButtonName)
        $buttonType = [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Button)
        $condition = [System.Windows.Automation.AndCondition]::new([System.Windows.Automation.Condition[]]@($buttonName,$buttonType))
        $buttonMatches = $automation.FindAll([System.Windows.Automation.TreeScope]::Descendants,$condition)
        if ($buttonMatches.Count -gt 1) { throw "Accessible diagnostics button '$ExactButtonName' was not unique." }
        if ($buttonMatches.Count -eq 1) { return $buttonMatches[0] }
    }

    function Read-FrameButtonFacts {
        param ([string] $ExactButtonName)
        $button = Find-FrameButton $ExactButtonName
        if ($null -eq $button) { return @{present=$false} }
        $current = $button.Current
        return @{present=$true; name=$ExactButtonName; controlType=$current.ControlType.ProgrammaticName
            enabled=$current.IsEnabled; focusable=$current.IsKeyboardFocusable; focused=$current.HasKeyboardFocus
            offscreen=$current.IsOffscreen}
    }

    function Read-FramePreparationState {
        # Never enumerate text fields or broad accessibility trees. Queries
        # name only the product's known route headings and frame diagnostics.
        $activeRoutes = [Collections.Generic.List[string]]::new()
        foreach ($routeKey in @('checks','overview','components')) {
            if ($null -ne (Find-AppControl $titles[$routeKey])) { $activeRoutes.Add($routeKey) }
        }
        $statuses = @{}
        foreach ($statusKey in @('loading','loadFailed','prepared')) {
            $statusLabel = $frameStatusLabels[$statusKey]
            if ($null -ne (Find-AppControl $statusLabel)) { $statuses[$statusKey] = $statusLabel }
        }
        $buttons = @{}
        foreach ($buttonName in @('Measure frame timing','Start 8-second capture','Cancel frame capture')) {
            $buttons[$buttonName] = Read-FrameButtonFacts $buttonName
        }
        return @{activeRoutes=$activeRoutes.ToArray(); statusLabels=$statuses; controls=$buttons
            diagnosticsHeadingPresent=($null -ne (Find-AppControl 'Frame diagnostics'))}
    }

    $railLinks = @{}
    $railLabels = @{checks='Checks';overview='Overview';components='Components'}
    $titles = @{checks='Check your workstation.';overview='Your ML workstation.';components='Explore components.'}
    # Windows PowerShell 5.1 can read BOM-less files as legacy ANSI.
    $frameStatusLabels = @{
        loading=('Loading local frame diagnostics' + [string][char]0x2026)
        loadFailed='Frame diagnostics could not load. Close and reopen Rusty Stack Desktop to try again. Other checks still work.'
        prepared='Wait briefly after starting, then switch between Overview and Components or try a component filter. Finish before the 8 seconds end and return to Checks for results or to cancel. Keep this window visible and active.'
    }
    $captureDurationMs = 8000
    $edgeGraceMs = 250
    $observations = [Collections.Generic.List[object]]::new()
    $receipt = @{route=$Route;windowPid=$AppPid;inputMode='owned-pointer-focus-and-keyboard';foregroundVerified=$false
        reportReadMethod='readonly-ui-automation';preArm=@{};arm=$null;reopen=$null;readAtMs=$null;captureJson=$null;failure=$null}
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $stage = 'locate-owned-rail'
    $from = 'checks'
    $turn = -1
    $inProgress = $null
    $armPressed = $null
    $armObserved = $null
    $firstTabMs = $null

    function Wait-NaturalEnd {
        $lastArm = if ($null -ne $armObserved) { $armObserved } else { $armPressed }
        while ($watch.Elapsed.TotalMilliseconds -lt ($lastArm + $captureDurationMs + $edgeGraceMs + 100)) {
            [RustyQaKeys]::AssertForeground($window)
            Start-Sleep -Milliseconds 32
        }
    }
    function Read-FrameReceipt {
        [RustyQaKeys]::AssertForeground($window)
        $reopenPressed = $watch.Elapsed.TotalMilliseconds
        if ($null -eq (Find-AppControl $titles.checks)) { Focus-AndPressEnter $railLinks.checks 'Checks' }
        $null = Wait-WhileForeground { Find-AppControl 'Frame timing results' } 'retained frame timing results'
        $reopenObserved = $watch.Elapsed.TotalMilliseconds
        $field = Find-AppControl 'Frame timing JSON'
        if ($null -eq $field) {
            $reveal = Wait-WhileForeground { Find-AppControl 'Show frame timing JSON' } 'receipt disclosure'
            Focus-AndPressEnter $reveal 'Show frame timing JSON'
            $field = Wait-WhileForeground { Find-AppControl 'Frame timing JSON' } 'readonly frame timing JSON'
        }
        [RustyQaKeys]::AssertForeground($window)
        $value = Read-ReadonlyAutomationText $field
        [RustyQaKeys]::AssertForeground($window)
        $receipt.reopen = @{pressedMs=$reopenPressed;observedMs=$reopenObserved}
        $receipt.readAtMs = $watch.Elapsed.TotalMilliseconds
        $receipt.captureJson = $value
    }

    try {
        foreach ($key in @('checks','overview','components')) {
            $railName = $railLabels[$key]
            # A separate probe argument avoids PowerShell dynamic scope
            # binding the requested link to the polling description.
            $railLinks[$key] = Wait-AppState {
                param($requestedRailName)
                Find-RailLink $requestedRailName
            } "navigation link '$railName'" -AppStateArguments @($railName)
        }
        $stage = 'open-checks-with-keyboard'
        Focus-AndPressEnter $railLinks.checks 'Checks'
        $null = Wait-AppState { Find-AppControl 'Check your workstation.' } 'Checks route before diagnostics'
        $receipt.preArm.before = Read-FramePreparationState

        $stage = 'find-owned-measure-button'
        $measure = Wait-AppState { Find-FrameButton 'Measure frame timing' } 'optional frame timing button'
        $stage = 'verify-owned-measure-hit'
        $measurePoint = Find-VerifiedControlPoint $measure 'Measure frame timing'
        $receipt.preArm.measureClick = @{x=$measurePoint.x;y=$measurePoint.y;hitVerified=$true;sent=$false
            control='Measure frame timing';input='owned-native-pointer';revealedByScrollItem=$measurePoint.revealedByScrollItem}
        $stage = 'activate-measure-with-pointer'
        [RustyQaKeys]::ClickOwnedPoint($window,$measurePoint.x,$measurePoint.y)
        $receipt.preArm.measureClick.sent = $true

        $stage = 'wait-loaded-frame-confirmation'
        # The loaded module replaces Measure. Reacquire Start and the
        # allowlisted status from the live tree; never reuse the old button.
        $confirm = Wait-AppState {
            param($moduleFailureLabel)
            [RustyQaKeys]::AssertForeground($window)
            if ($null -ne (Find-AppControl $moduleFailureLabel)) {
                throw 'The installed app reported that local frame diagnostics could not load.'
            }
            Find-FrameButton 'Start 8-second capture'
        } 'explicit frame timing confirmation' -AppStateArguments @($frameStatusLabels.loadFailed)
        $receipt.preArm.prepared = Read-FramePreparationState

        $stage = 'reveal-start-without-changing-focus'
        $receipt.preArm.startRevealedByScrollItem = Reveal-OwnedNamedControl $confirm 'Start 8-second capture'

        $stage = 'verify-natural-start-focus'
        # The product deliberately hands focus from the real pointer action to
        # Start. Require the native user-facing focus transfer before Enter;
        # do not repair it or start with a second pointer action.
        $null = Wait-WhileForeground {
            param($confirmationControl)
            $confirmationControl.Current.IsEnabled -and $confirmationControl.Current.IsKeyboardFocusable -and
                $confirmationControl.Current.HasKeyboardFocus -and -not $confirmationControl.Current.IsOffscreen
        } 'focus transferred to the visible Start button' -ForegroundArguments @($confirm)
        $receipt.preArm.armInput = 'Enter from the focused Start button'
        $watch.Restart()
        $stage = 'arm-capture'
        $armPressed = $watch.Elapsed.TotalMilliseconds
        [RustyQaKeys]::Press($window,13)
        $null = Wait-WhileForeground { Find-AppControl 'Cancel frame capture' } 'live capture indicator'
        $armObserved = $watch.Elapsed.TotalMilliseconds
        $receipt.arm = @{pressedMs=$armPressed;observedMs=$armObserved}
        $stage = 'acquire-leading-frame'
        while ($watch.Elapsed.TotalMilliseconds -lt ($armObserved + $edgeGraceMs + 25)) {
            [RustyQaKeys]::AssertForeground($window)
            Start-Sleep -Milliseconds 32
        }

        for ($turn = 0; $turn -lt 16; $turn++) {
            $to = if (($turn % 2) -eq 0) { 'components' } else { 'overview' }
            $inProgress = @{fromRoute=$from;route=$to}
            $activeLink = $railLinks[$from]
            $targetLink = $railLinks[$to]
            $oldTitle = $titles[$from]
            $title = $titles[$to]

            $stage = 'verify-owned-rail-hit'
            $point = Find-VerifiedControlPoint $activeLink $railLabels[$from]
            $pointer = @{x=$point.x;y=$point.y;atMs=$watch.Elapsed.TotalMilliseconds;hitVerified=$true}
            $inProgress.pointer = $pointer
            $stage = 'focus-current-rail-with-pointer'
            [RustyQaKeys]::ClickOwnedPoint($window,$point.x,$point.y)
            $same = Wait-WhileForeground {
                param($expectedPointerLink,$expectedExistingHeading)
                if ($expectedPointerLink.Current.HasKeyboardFocus) { Find-AppControl $expectedExistingHeading }
            } 'pointer focus on the unchanged route' -ForegroundArguments @($activeLink,$oldTitle)
            $pointer.link = $activeLink.Current.Name
            $pointer.heading = $same.Current.Name
            $pointer.observedMs = $watch.Elapsed.TotalMilliseconds

            $stage = 'tab-to-next-rail-link'
            $tabAt = $watch.Elapsed.TotalMilliseconds
            if ($null -eq $firstTabMs) { $firstTabMs = $tabAt }
            if ($from -ceq 'overview') {
                $inProgress.tabChord = 'Tab'
                [RustyQaKeys]::Press($window,9)
            } else {
                $inProgress.tabChord = 'Shift+Tab'
                [RustyQaKeys]::ReverseTab($window)
            }
            $inProgress.tabPressedMs = $tabAt
            $null = Wait-WhileForeground {
                param($expectedTargetLink)
                $expectedTargetLink.Current.HasKeyboardFocus
            } "keyboard focus on '$to'" -ForegroundArguments @($targetLink)
            $inProgress.tabFocusedLink = $targetLink.Current.Name
            $inProgress.tabObservedMs = $watch.Elapsed.TotalMilliseconds

            $stage = 'activate-route-and-observe-heading'
            $inProgress.enterKey = 'Enter'
            $inProgress.pressedMs = $watch.Elapsed.TotalMilliseconds
            [RustyQaKeys]::Press($window,13)
            $heading = Wait-WhileForeground {
                param($expectedRouteHeading)
                $node = Find-AppControl $expectedRouteHeading
                if ($null -ne $node -and -not $node.Current.IsOffscreen) { $node }
            } "visible route heading '$title'" -ForegroundArguments @($title)
            $inProgress.heading = $heading.Current.Name
            $inProgress.observedMs = $watch.Elapsed.TotalMilliseconds
            $observations.Add($inProgress)
            $inProgress = $null
            $from = $to
            if ($watch.Elapsed.TotalMilliseconds -ge ($captureDurationMs - 50)) {
                throw 'Eight real navigation pairs did not complete inside the capture.'
            }
            if ($turn -lt 15) {
                $nextAt = $firstTabMs + 145 * ($turn + 1)
                while ($watch.Elapsed.TotalMilliseconds -lt $nextAt) {
                    [RustyQaKeys]::AssertForeground($window)
                    Start-Sleep -Milliseconds 16
                }
            }
        }

        $stage = 'natural-completion'
        Wait-NaturalEnd
        $stage = 'read-readonly-receipt'
        Read-FrameReceipt
        $receipt.foregroundVerified = $true
    } catch {
        $message = [string]$_.Exception.Message
        $foreground = [RustyQaKeys]::IsForeground($window)
        $focus = $null
        if ($foreground) { try { $focus = Read-ScopedNamedFocus } catch { } }
        $receipt.failure = @{stage=$stage;turn=$turn;fromRoute=$from;foreground=$foreground;lastOwnedFocus=$focus
            atMs=$watch.Elapsed.TotalMilliseconds;reason=$message;currentTurn=$inProgress}
        if ($null -eq $armPressed -and $foreground) {
            try { $receipt.failure.preArmState = Read-FramePreparationState }
            catch { $receipt.failure.preArmStateError = [string]$_.Exception.Message }
        }
        # One ordinary report read after natural expiry, never a new capture,
        # focus recovery or cross-window input. Keep the failing disposition.
        if ($null -ne $armPressed -and $foreground -and $null -eq $receipt.captureJson -and $stage -cne 'read-readonly-receipt') {
            try { Wait-NaturalEnd; Read-FrameReceipt }
            catch { $receipt.failure.partialReportError = [string]$_.Exception.Message }
        }
    }
    $receipt.navigation = $observations.ToArray()
    Write-Output ($receipt | ConvertTo-Json -Compress -Depth 9)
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
$before = Wait-AppState { param($expectedOrigin) Find-AppControl $expectedOrigin } "navigation item '$origin'" -AppStateArguments @($origin)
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
$heading = Wait-AppState { param($expectedHeading) Find-AppControl $expectedHeading } "route heading '$title'" -AppStateArguments @($title)
if ($Route -eq 'Catalog') {
    $null = Wait-AppState { Find-AppControl 'Select ROCm for review' } 'live catalog component checkbox'
}
Write-Output (@{
    route=$Route; origin=$origin; destination=$destination; heading=$heading.Current.Name; nativeKeys=$keys
} | ConvertTo-Json -Compress)
