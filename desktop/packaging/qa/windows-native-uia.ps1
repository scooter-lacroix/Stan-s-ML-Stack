param(
    [Parameter(Mandatory=$true)][int] $AppPid,
    [Parameter(Mandatory=$true)][ValidateSet('Overview', 'Catalog', 'Guide', 'Scroll', 'Frames', 'NativeDefault', 'NativeReadOnly')][string] $Route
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

if ($Route -eq 'Frames') {
    # Prove the input independently from the app recorder. No browser
    # debugging, clipboard interception, privilege/OS changes or JS injection.
    function Throw-ReadonlyTransportFailure {
        param ([string] $TransportMessage)
        $transportError = [InvalidOperationException]::new($TransportMessage)
        $transportError.Data['rusty.qa.readonly.transport'] = $true
        throw $transportError
    }

    function Update-FrameReadWitness {
        param ([hashtable] $ReadWitness, [string] $PrefixCandidate)
        if ([string]::IsNullOrEmpty($PrefixCandidate)) { return }
        $prior = $ReadWitness.prefix
        if ($prior) {
            if (-not $prior.StartsWith($PrefixCandidate,[StringComparison]::Ordinal) -and
                -not $PrefixCandidate.StartsWith($prior,[StringComparison]::Ordinal)) {
                throw 'Readonly frame timing surfaces exposed conflicting text; no fallback is allowed.'
            }
        }
        if ($PrefixCandidate.Length -gt $prior.Length) { $ReadWitness.prefix = $PrefixCandidate }
        # Match only the schema and capture ID at the start of this same
        # editor, never a string with a similar field elsewhere in the JSON.
        if ($ReadWitness.prefix -cmatch '^\{"schemaVersion":1,"captureId":"([0-9a-f]{24})"[,}]') {
            $ReadWitness.captureId = $Matches[1]
        }
    }

    function Get-ReadonlyDocumentRange {
        param ($TextProvider, [bool] $ValueReadOnly)
        $document = $TextProvider.DocumentRange
        if ($null -eq $document) { Throw-ReadonlyTransportFailure 'The readonly frame timing control exposed no document range.' }
        $readOnly = $document.GetAttributeValue([System.Windows.Automation.TextPattern]::IsReadOnlyAttribute)
        # Some providers expose the readonly state on the value pattern only.
        # Never accept a conflicting writable result from either pattern.
        if (($readOnly -is [bool] -and -not $readOnly) -or ($readOnly -isnot [bool] -and -not $ValueReadOnly)) {
            throw 'Frame timing text lacked a readonly UI Automation attribute.'
        }
        return $document
    }

    function Get-FrameJsonStatus {
        param ([string] $Candidate)
        if ([string]::IsNullOrWhiteSpace($Candidate) -or $Candidate.Length -gt 300000) { return 'incomplete' }
        try { $document = ConvertFrom-Json -InputObject $Candidate -ErrorAction Stop }
        catch { return 'incomplete' }
        # This is a completeness check, not the independent release gate.
        if (-not $Candidate.StartsWith('{',[StringComparison]::Ordinal) -or
            -not $Candidate.EndsWith('}',[StringComparison]::Ordinal) -or
            $document -isnot [pscustomobject] -or $document.schemaVersion -ne 1 -or
            $document.captureId -cnotmatch '^[0-9a-f]{24}$' -or
            $document.frameTimestampsMs -isnot [array] -or $document.events -isnot [array]) { return 'corrupt' }
        return 'complete'
    }

    function Read-ReadonlyAutomationText {
        param ([System.Windows.Automation.AutomationElement] $Control, [ref] $ReadMechanism, [hashtable] $ReadWitness = @{})
        if ($Control.Current.Name -cne 'Frame timing JSON' -or
            $Control.Current.ControlType -ne [System.Windows.Automation.ControlType]::Edit) {
            throw 'The requested receipt is not the exact readonly diagnostic editor.'
        }

        $valuePattern = $null
        $valueReadOnly = $Control.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref] $valuePattern)
        $value = $null
        $repeated = $null
        $method = $null
        if ($valueReadOnly) {
            if (-not $valuePattern.Current.IsReadOnly) { throw 'Frame timing receipt was not exposed as readonly.' }
            $value = [string]$valuePattern.Current.Value
            if ($value.Length -gt 300000) { throw 'The accessible frame timing receipt exceeded its size bound.' }
            Update-FrameReadWitness $ReadWitness $value
            $valueStatus = Get-FrameJsonStatus $value
            if ($valueStatus -eq 'corrupt') { throw 'The readonly ValuePattern text was a corrupt or unrelated JSON object.' }
            if ($valueStatus -eq 'complete') {
                $repeated = [string]$valuePattern.Current.Value
                $method = 'valuepattern-whole-document'
            }
        }

        if (-not $method) {
            # Hosted ValuePattern returned exactly 10,000 units; keep its
            # observed prefix for identity, never accept an incomplete object.
            $textPattern = $null
            if (-not $Control.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern,[ref] $textPattern)) {
                Throw-ReadonlyTransportFailure 'The installed WebView does not expose a complete readonly frame timing text range.'
            }
            $firstDocument = Get-ReadonlyDocumentRange $textPattern $valueReadOnly
            $secondDocument = Get-ReadonlyDocumentRange $textPattern $valueReadOnly
            try {
                $value = $firstDocument.GetText(300001)
                $repeated = $secondDocument.GetText(300001)
            } catch {
                Throw-ReadonlyTransportFailure "Ordinary readonly document could not be read (providerErrorType=$($_.Exception.GetType().Name))."
            }
            $method = 'textpattern-whole-document'
        }
        if ($valueReadOnly -and -not $valuePattern.Current.IsReadOnly) {
            throw 'Frame timing receipt was no longer readonly during verification.'
        }
        if ($value.Length -gt 300000 -or $repeated.Length -gt 300000) {
            throw 'The accessible frame timing receipt exceeded its size bound.'
        }
        if (-not [string]::Equals($value,$repeated,[StringComparison]::Ordinal)) {
            throw 'The readonly UI Automation frame timing text changed or was inconsistent across whole-document reads.'
        }
        Update-FrameReadWitness $ReadWitness $value
        $status = Get-FrameJsonStatus $value
        if ($status -eq 'corrupt') { throw 'The readonly whole-document text was a corrupt or unrelated JSON object.' }
        if ($status -ne 'complete') {
            Throw-ReadonlyTransportFailure "Ordinary readonly whole-document reads did not contain a complete frame JSON object (firstUnits=$($value.Length); repeatUnits=$($repeated.Length))."
        }
        if ($ReadWitness.prefix -and -not $value.StartsWith($ReadWitness.prefix,[StringComparison]::Ordinal)) {
            throw 'The complete frame result did not cover the readonly provider prefix.'
        }
        # Preserve valid Unicode exactly before the native producer/transport
        # bytes are parsed and independently checked by the frame gate.
        $utf16 = [Text.UnicodeEncoding]::new($false,$false,$true)
        $null = $utf16.GetByteCount($value)
        if ($null -ne $ReadMechanism) { $ReadMechanism.Value = $method }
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
    function Read-OwnedFramePartMetadata {
        [RustyQaKeys]::AssertForeground($window)
        $group = Find-AppControl 'Frame timing JSON part metadata'
        if ($null -eq $group) { return $null }
        if ($group.Current.ControlType -ne [System.Windows.Automation.ControlType]::Group) {
            throw 'Frame part metadata did not expose its exact owned accessible group.'
        }
        $condition = [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Text)
        $metadataText = $group.FindAll([System.Windows.Automation.TreeScope]::Descendants,$condition)
        if ($metadataText.Count -gt 16) { throw 'The exact owned frame part metadata group exceeded its expected control bound.' }
        $metadata = @{}
        foreach ($item in $metadataText) {
            $line = $item.Current.Name
            $field = $null
            $parsedValue = $null
            if ($line -cmatch '^Capture ID: ([0-9a-f]{24})$') {
                $field='captureId'; $parsedValue=$Matches[1]
            } elseif ($line -cmatch '^UTF-8 bytes: ([1-9][0-9]{0,6})$') {
                $field='bytes'; $parsedValue=[int]$Matches[1]
            } elseif ($line -cmatch '^Part ([1-9][0-9]{0,2}) of ([1-9][0-9]{0,2})$') {
                if ($metadata.ContainsKey('index') -or $metadata.ContainsKey('count')) { throw 'Frame part index metadata was not unique.' }
                $metadata.index=[int]$Matches[1]; $metadata.count=[int]$Matches[2]
            } elseif ($line -cmatch '^SHA-256: ([0-9a-f]{64})$') {
                $field='sha256'; $parsedValue=$Matches[1]
            } elseif ($line -ceq 'SHA-256 unavailable') {
                throw 'The owned frame report could not calculate its visible SHA-256.'
            }
            if ($field) {
                if ($metadata.ContainsKey($field)) { throw 'Frame part metadata contained duplicate known fields.' }
                $metadata[$field]=$parsedValue
            }
        }
        [RustyQaKeys]::AssertForeground($window)
        if ($metadata.Count -eq 5) { return $metadata }
        return $null
    }

    function Read-OwnedFramePartText {
        param ([System.Windows.Automation.AutomationElement] $PartEditor)
        [RustyQaKeys]::AssertForeground($window)
        if ($PartEditor.Current.ControlType -ne [System.Windows.Automation.ControlType]::Edit -or
            $PartEditor.Current.Name -cne 'Frame timing JSON part') {
            throw 'The requested report part is not the exact owned readonly editor.'
        }
        $null = Reveal-OwnedNamedControl $PartEditor 'Frame timing JSON part'
        $partValue = $null
        if ($PartEditor.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref] $partValue)) {
            if (-not $partValue.Current.IsReadOnly) { throw 'The frame report part was not readonly.' }
            $value = $partValue.Current.Value
            $repeated = $partValue.Current.Value
            if (-not $partValue.Current.IsReadOnly) { throw 'The frame report part was no longer readonly.' }
        } else {
            $partText = $null
            if (-not $PartEditor.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern,[ref] $partText)) {
                throw 'The owned readonly frame report part was inaccessible.'
            }
            $firstPartRange = Get-ReadonlyDocumentRange $partText $false
            $secondPartRange = Get-ReadonlyDocumentRange $partText $false
            $value = $firstPartRange.GetText(4097)
            $repeated = $secondPartRange.GetText(4097)
        }
        [RustyQaKeys]::AssertForeground($window)
        if ([string]::IsNullOrEmpty($value) -or $value.Length -gt 4096 -or
            -not [string]::Equals($value,$repeated,[StringComparison]::Ordinal)) {
            throw 'The exact readonly frame report part changed or exceeded its visible size bound.'
        }
        return $value
    }

    function Assert-SameFramePartMetadata {
        param ([hashtable] $ActualPart,[hashtable] $OriginalPart,[int] $ExpectedIndex)
        if ($null -eq $ActualPart -or $ActualPart.index -ne $ExpectedIndex -or $ActualPart.captureId -cne $OriginalPart.captureId -or
            $ActualPart.count -ne $OriginalPart.count -or $ActualPart.bytes -ne $OriginalPart.bytes -or
            $ActualPart.sha256 -cne $OriginalPart.sha256) {
            throw "Readonly frame part $ExpectedIndex changed identity, count, bytes, digest or index."
        }
    }

    function Read-VerifiedFrameReportParts {
        param ([hashtable] $SameCaptureWitness)
        if ($SameCaptureWitness.captureId -cnotmatch '^[0-9a-f]{24}$' -or [string]::IsNullOrEmpty($SameCaptureWitness.prefix)) {
            throw 'A scoped readonly capture ID could not be established; visible parts will not be opened.'
        }
        $showParts = Wait-WhileForeground { Find-FrameButton 'Read report in parts' } 'visible report parts control'
        $null = Reveal-OwnedNamedControl $showParts 'Read report in parts'
        Focus-AndPressEnter $showParts 'Read report in parts'
        $null = Wait-WhileForeground { Find-AppControl 'Frame timing JSON parts' } 'report parts view'
        $first = Wait-WhileForeground { Read-OwnedFramePartMetadata } 'complete report part metadata and SHA-256'
        if ($first.captureId -cne $SameCaptureWitness.captureId -or $first.index -ne 1 -or
            $first.count -lt 2 -or $first.count -gt 256 -or $first.bytes -gt 900000) {
            throw 'The visible multipart report was not the same bounded readonly capture.'
        }

        $utf8 = [Text.UTF8Encoding]::new($false,$true)
        $builder = [Text.StringBuilder]::new()
        $actualBytes = 0
        for ($partIndex = 1; $partIndex -le $first.count; $partIndex++) {
            if ($partIndex -gt 1) {
                $next = Wait-WhileForeground { Find-FrameButton 'Next report part' } 'next report part button'
                $null = Reveal-OwnedNamedControl $next 'Next report part'
                if (-not $next.Current.IsEnabled) { throw 'The current readonly report ended before its stated part count.' }
                Focus-AndPressEnter $next 'Next report part'
            }
            $visiblePart = Wait-WhileForeground {
                param($wantedIndex)
                $candidatePart = Read-OwnedFramePartMetadata
                if ($candidatePart -and $candidatePart.index -eq $wantedIndex) { $candidatePart }
            } "visible report part $partIndex" -ForegroundArguments @($partIndex)
            Assert-SameFramePartMetadata $visiblePart $first $partIndex
            $editor = Wait-WhileForeground { Find-AppControl 'Frame timing JSON part' } 'exact readonly report part editor'
            $partText = Read-OwnedFramePartText $editor
            Assert-SameFramePartMetadata (Read-OwnedFramePartMetadata) $first $partIndex
            $partBytes = $utf8.GetByteCount($partText)
            if ($partBytes -le 0 -or $partBytes -gt 4096 -or
                $actualBytes+$partBytes -gt $first.bytes -or $builder.Length+$partText.Length -gt 300000) {
                throw 'A visible readonly frame report part exceeded its byte or text bound.'
            }
            $actualBytes += $partBytes
            $null = $builder.Append($partText)
        }
        $finalNext = Find-FrameButton 'Next report part'
        if ($null -eq $finalNext -or $finalNext.Current.IsEnabled) { throw 'The last owned report part did not close the expected navigation range.' }
        $value = $builder.ToString()
        if ($actualBytes -ne $first.bytes -or -not $value.StartsWith($SameCaptureWitness.prefix,[StringComparison]::Ordinal) -or
            (Get-FrameJsonStatus $value) -ne 'complete') {
            throw 'The assembled readonly frame parts did not match the original capture prefix, byte length, or raw JSON shape.'
        }
        $sha = [Security.Cryptography.SHA256]::Create()
        try { $actualDigest = [BitConverter]::ToString($sha.ComputeHash($utf8.GetBytes($value))).Replace('-','').ToLowerInvariant() }
        finally { $sha.Dispose() }
        if ($actualDigest -cne $first.sha256) { throw 'The assembled readonly frame parts did not match the visible SHA-256.' }
        return @{value=$value;attestation=@{captureId=$first.captureId;bytes=$actualBytes;partCount=$first.count;sha256=$actualDigest}}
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
        $readMechanism = $null
        $sameCaptureWitness = @{}
        try { $value = Read-ReadonlyAutomationText $field ([ref]$readMechanism) $sameCaptureWitness }
        catch {
            if ($_.Exception.Data['rusty.qa.readonly.transport'] -ne $true) { throw }
            $receipt.primaryReadTransportReason = $_.Exception.Message
            $assembled = Read-VerifiedFrameReportParts $sameCaptureWitness
            $readMechanism = 'visible-readonly-parts-sha256'
            $value = $assembled.value
            $receipt.partReceipt = $assembled.attestation
        }
        [RustyQaKeys]::AssertForeground($window)
        $receipt.readMechanism = $readMechanism
        $receipt.reopen = @{pressedMs=$reopenPressed;observedMs=$reopenObserved}
        $receipt.readAtMs = $watch.Elapsed.TotalMilliseconds
        $receipt.captureJson = $value
    }

    function Confirm-FramePartsAccessibility {
        param ([hashtable] $CompletedReceipt)
        $measuredTransport = $CompletedReceipt.readMechanism
        if ($measuredTransport -ceq 'visible-readonly-parts-sha256') {
            return @{status='verified';measuredTransport=$measuredTransport;exercisedSeparately=$false
                attestation=$CompletedReceipt.partReceipt}
        }
        try {
            $fullValue = $CompletedReceipt.captureJson
            $utf8 = [Text.UTF8Encoding]::new($false,$true)
            if ($utf8.GetByteCount($fullValue) -le 4096) {
                return @{status='not-required';measuredTransport=$measuredTransport;exercisedSeparately=$false
                    reason='The full readonly report fits one visible part.'}
            }
            # This is a separate UX receipt after the main readAtMs. It
            # neither changes the captured text nor moves a timing boundary.
            $fullWitness = @{}
            Update-FrameReadWitness $fullWitness $fullValue
            $parts = Read-VerifiedFrameReportParts $fullWitness
            if (-not [string]::Equals($parts.value,$fullValue,[StringComparison]::Ordinal)) {
                throw 'The visible report parts differed from the already accepted complete raw capture.'
            }
            return @{status='verified';measuredTransport=$measuredTransport;exercisedSeparately=$true
                attestation=$parts.attestation}
        } catch {
            return @{status='failed';measuredTransport=$measuredTransport;exercisedSeparately=$true
                reason=[string]$_.Exception.Message}
        }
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
        $receipt.partsAccessibility = Confirm-FramePartsAccessibility $receipt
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

function Find-ExactDescendant {
    param ([System.Windows.Automation.AutomationElement] $ScopedParent,[string] $ExactDescendantName)
    $condition = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::NameProperty,$ExactDescendantName)
    $ScopedParent.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$condition)
}

function Find-ExactNamedScope {
    param ([string] $ScopeLabel,[string] $RequiredOwnedChild)
    $candidate = Find-AppControl $ScopeLabel
    $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
    for ($depth=0;$depth -lt 8 -and $null -ne $candidate -and -not $candidate.Equals($automation);$depth++) {
        if ($candidate.Current.Name -ceq $ScopeLabel -and $null -ne (Find-ExactDescendant $candidate $RequiredOwnedChild)) {
            return $candidate
        }
        $candidate=$walker.GetParent($candidate)
    }
    return $null
}

function Read-NativeTargetChoice {
    $name = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::NameProperty,'Execution target')
    $type = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::ComboBox)
    $condition = [System.Windows.Automation.AndCondition]::new([System.Windows.Automation.Condition[]]@($name,$type))
    $chooser = Wait-AppState {
        param($choiceCondition)
        $automation.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$choiceCondition)
    } 'the exact Windows execution target chooser' -AppStateArguments @($condition)
    $selection = $null
    if ($chooser.TryGetCurrentPattern([System.Windows.Automation.SelectionPattern]::Pattern,[ref]$selection)) {
        $selected = $selection.Current.GetSelection()
        if ($selected.Length -eq 1 -and $selected[0].Current.Name -ceq 'Windows (this PC)') {
            return 'SelectionPattern'
        }
        if ($selected.Length -gt 0) { throw 'The owned Windows native chooser did not have Windows (this PC) selected.' }
    }
    $value = $null
    if ($chooser.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value) -and
        $value.Current.Value -cin @('Windows (this PC)','native')) { return 'ValuePattern' }
    throw 'The exact owned execution target control did not expose a native Windows selection witness.'
}

if ($Route -eq 'NativeDefault') {
    $null = Wait-AppState { Find-AppControl 'Your ML workstation.' } 'the installed fresh Overview route'
    $null = Wait-AppState { Find-AppControl 'Windows (this PC)' } 'the native Windows target label'
    $null = Wait-AppState { Find-AppControl 'Ready to check this PC' } 'the fresh unprobed native status'
    $choiceMethod = Read-NativeTargetChoice
    if ($null -ne (Find-AppControl 'Default WSL distribution')) { throw 'The fresh installed default showed legacy WSL status.' }
    Write-Output (@{route=$Route;target='Windows (this PC)';selectionMethod=$choiceMethod;status='Ready to check this PC'
        readOnly=$true;nativeKeys=@()} | ConvertTo-Json -Compress)
    exit 0
}

if ($Route -eq 'NativeReadOnly') {
    $expected = @(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'windows-native-expected.json') -Raw | ConvertFrom-Json)
    if ($expected.Count -ne 3) { throw 'Expected the three source-backed native Windows representative recipes.' }
    $overview = Wait-AppState { Find-AppControl 'Overview' } 'Overview rail link'
    Focus-AndPressEnter $overview 'Overview'
    $null = Wait-AppState { Find-AppControl 'Your ML workstation.' } 'native Overview'
    $choiceMethod = Read-NativeTargetChoice
    $discover = Wait-AppState { Find-AppControl 'Check this PC' } 'the real native discovery action'
    $point = Find-VerifiedControlPoint $discover 'Check this PC'
    [RustyQaKeys]::ClickOwnedPoint($window,$point.x,$point.y)
    $null = Wait-AppState { Find-AppControl 'Native discovery complete' } 'the completed native read-only discovery'
    $catalog = Wait-AppState { Find-AppControl 'Components' } 'Components rail link'
    Focus-AndPressEnter $catalog 'Components'
    $null = Wait-AppState { Find-AppControl 'Explore components.' } 'native component library'
    if ($null -ne (Find-AppControl 'Select ROCm for review')) { throw 'A native Windows catalog exposed the legacy WSL manifest selection.' }
    foreach ($initialRecipe in $expected) {
        $null = Wait-AppState {
            param($nativeInitialRecipe)
            Find-ExactNamedScope $nativeInitialRecipe.name $nativeInitialRecipe.installLabel
        } "unfiltered native $($initialRecipe.category) catalog card" -AppStateArguments @($initialRecipe)
    }

    $search = Wait-AppState { Find-AppControl 'Search native components' } 'native catalog search'
    if ($search.Current.ControlType -ne [System.Windows.Automation.ControlType]::Edit) { throw 'The native search is not an owned editable control.' }
    $null = Reveal-OwnedNamedControl $search 'Search native components'
    $search.SetFocus()
    Assert-Focus 'Search native components'
    $inputPattern = $null
    if (-not $search.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$inputPattern) -or
        $inputPattern.Current.IsReadOnly -or $inputPattern.Current.Value -cne '') {
        throw 'Native search did not expose a fresh editable field.'
    }
    foreach ($vk in @(82,79,67,77)) { # r, o, c, m. No clipboard, scripts, or arbitrary keys.
        if (-not $search.Current.HasKeyboardFocus) { throw 'The owned native search lost keyboard focus.' }
        [RustyQaKeys]::Press($window,$vk)
    }
    $null = Wait-WhileForeground {
        param($nativeInputPattern)
        $nativeInputPattern.Current.Value -ceq 'rocm'
    } 'actual typed native ROCm search' -ForegroundArguments @($inputPattern)
    $rocmRecipe = $expected | Where-Object { $_.id -ceq 'rocm' }
    $rocmCard = Wait-WhileForeground {
        param($nativeRecipe)
        Find-ExactNamedScope $nativeRecipe.name $nativeRecipe.installLabel
    } 'matching approved ROCm card' -ForegroundArguments @($rocmRecipe)
    foreach ($unmatched in ($expected | Where-Object { $_.id -cne 'rocm' })) {
        $hiddenCard = Find-ExactNamedScope $unmatched.name $unmatched.installLabel
        if ($null -ne $hiddenCard) {
            throw 'Native ROCm search did not filter an unrelated recipe.'
        }
    }
    foreach ($vk in @(8,8,8,8)) {
        if (-not $search.Current.HasKeyboardFocus) { throw 'The owned native search lost keyboard focus before clearing.' }
        [RustyQaKeys]::Press($window,$vk)
    }
    $null = Wait-WhileForeground {
        param($nativeInputPattern)
        $nativeInputPattern.Current.Value -ceq ''
    } 'native search cleared by keyboard' -ForegroundArguments @($inputPattern)

    $reviews = [Collections.Generic.List[object]]::new()
    foreach ($recipe in $expected) {
        $card = Wait-AppState {
            param($nativeRecipe)
            Find-ExactNamedScope $nativeRecipe.name $nativeRecipe.installLabel
        } "native $($recipe.category) recipe" -AppStateArguments @($recipe)
        $status='Not installed'
        if ($null -eq (Find-ExactDescendant $card $recipe.category) -or $null -eq (Find-ExactDescendant $card $status)) {
            throw 'The known native recipe did not expose its source category and fresh native observation.'
        }
        $install = Find-ExactDescendant $card $recipe.installLabel
        if ($install.Current.ControlType -ne [System.Windows.Automation.ControlType]::Button) { throw 'The exact native review control was not a button.' }
        $null = Reveal-OwnedNamedControl $install $recipe.installLabel
        Focus-AndPressEnter $install $recipe.installLabel
        $dialog = Wait-WhileForeground { Find-ExactNamedScope 'Review native install' 'Confirm install' } 'the real install consent dialog'
        foreach ($label in @('Publisher source','Download size','Per-user install scope',$recipe.source)) {
            if ($null -eq (Find-ExactDescendant $dialog $label)) { throw 'Native consent did not show the exact required publisher evidence and scope.' }
        }
        $cancel = Find-ExactDescendant $dialog 'Cancel'
        if ($null -eq $cancel -or -not $cancel.Current.HasKeyboardFocus) { throw 'Native consent did not focus the conservative Cancel action.' }
        # Intentionally never send a key or click to Confirm install.
        [RustyQaKeys]::Press($window,27)
        $null = Wait-WhileForeground {
            $confirm = Find-AppControl 'Confirm install'
            $null -eq $confirm -or $confirm.Current.IsOffscreen
        } 'native consent canceled by Escape'
        $reviews.Add(@{id=$recipe.id;name=$recipe.name;category=$recipe.category;source=$recipe.source
            status=$status;review='opened';cancel='Escape';confirmed=$false})
    }
    Write-Output (@{route=$Route;target='Windows (this PC)';selectionMethod=$choiceMethod
        discovery='Native discovery complete';typedFilter='rocm';clearedFilter=$true;reviews=$reviews.ToArray()
        legacyManifestPresent=$false;installExecuted=$false;optionalWslExercised=$false} | ConvertTo-Json -Compress -Depth 7)
    exit 0
}

if ($Route -eq 'Scroll') {
    # Exercise real scrolling at approximately held-key autorepeat cadence.
    # UIA coordinates prove movement, while QPC limits PresentMon analysis to
    # the active input interval. No idle gap is treated as a dropped frame.
    $search = Wait-AppState { Find-AppControl 'Search native components' } 'catalog search'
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
            $current = Find-AppControl 'Search native components'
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
    $null = Wait-AppState { Find-AppControl 'Search native components' } 'installed-native catalog search'
}
Write-Output (@{
    route=$Route; origin=$origin; destination=$destination; heading=$heading.Current.Name; nativeKeys=$keys
} | ConvertTo-Json -Compress)
