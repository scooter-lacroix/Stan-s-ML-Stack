param(
    [Parameter(Mandatory=$true)][int] $AppPid,
    [Parameter(Mandatory=$true)][ValidateSet('Overview', 'Catalog', 'Guide', 'CompactGuide', 'Scroll', 'Frames', 'NativeDefault', 'NativeReadOnly', 'ModelsOnly')][string] $Route
)
# Windows PowerShell 5.1 ships the native .NET Framework UI Automation client.
# Every accessibility query starts at the owned installed app's HWND.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName WindowsBase
Add-Type -Path (Join-Path $PSScriptRoot 'windows-native-owned-input.cs')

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

function Assert-RailFocus {
    param ([System.Windows.Automation.AutomationElement] $ExpectedLink,[string] $Name)
    # Workspace is both the landmark and a hyperlink. The caller already
    # selected a unique, owned hyperlink; do not replace it with a name-only
    # first match, a global focused element, or a same-named caption.
    if ($null -eq $ExpectedLink -or $ExpectedLink.Current.Name -cne $Name -or
        $ExpectedLink.Current.ControlType -ne [System.Windows.Automation.ControlType]::Hyperlink) {
        throw 'The focus witness is not the expected navigation hyperlink.'
    }
    $null = Wait-AppState {
        param($linkToCheck)
        [RustyQaKeys]::AssertForeground($window)
        $focused = $linkToCheck.Current.HasKeyboardFocus -and -not $linkToCheck.Current.IsOffscreen
        [RustyQaKeys]::AssertForeground($window)
        $focused
    } "keyboard focus on the '$Name' hyperlink" -AppStateArguments @($ExpectedLink)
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
    param ([System.Windows.Automation.AutomationElement] $Control, [string] $Label, [hashtable] $Activation)
    if ($null -ne $Activation) { $Activation.phase = 'foreground-check' }
    [RustyQaKeys]::AssertForeground($window)
    if ($null -ne $Activation) { $Activation.phase = 'request-focus' }
    $Control.SetFocus()
    # This wait observes focus and foreground together; the phase doesn't attribute failure to either.
    if ($null -ne $Activation) { $Activation.phase = 'observe-focus' }
    $null = Wait-WhileForeground {
        param($expectedFocusControl)
        $expectedFocusControl.Current.HasKeyboardFocus
    } "keyboard focus on '$Label'" -ForegroundArguments @($Control)
    if ($null -ne $Activation) { $Activation.phase = 'dispatch-enter' }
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

function Find-ExactDescendant {
    param ([System.Windows.Automation.AutomationElement] $ScopedParent,[string] $ExactDescendantName)
    $condition = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::NameProperty,$ExactDescendantName)
    $ScopedParent.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$condition)
}

function Find-OwnedCatalogSearch {
    $name = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::NameProperty,'Search native components')
    $type = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Edit)
    $condition = [System.Windows.Automation.AndCondition]::new([System.Windows.Automation.Condition[]]@($name,$type))
    $matches = $automation.FindAll([System.Windows.Automation.TreeScope]::Descendants,$condition)
    if ($matches.Count -gt 1) { throw 'Native search qualification: ambiguous owned Edit.' }
    if ($matches.Count -eq 1 -and $matches[0].Current.Name -ceq 'Search native components') { return $matches[0] }
}

function Read-OwnedCatalogSearchPattern {
    param ([System.Windows.Automation.AutomationElement] $Search)
    $state = $Search.Current
    if (-not $state.IsEnabled -or -not $state.IsKeyboardFocusable -or $state.IsPassword) {
        throw 'Native search qualification: owned Edit is disabled, not focusable, or a password field.'
    }
    $pattern = $null
    if (-not $Search.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$pattern)) {
        throw 'Native search qualification: owned Edit exposes no ValuePattern.'
    }
    if ($pattern.Current.IsReadOnly) { throw 'Native search qualification: owned Edit is readonly.' }
    return $pattern
}

function Find-OwnedRecipeRowButton {
    param ([string] $ExactRecipeName)
    $name = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::NameProperty,$ExactRecipeName)
    $button = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Button)
    $match = [System.Windows.Automation.AndCondition]::new([System.Windows.Automation.Condition[]]@($name,$button))
    $matches = $automation.FindAll([System.Windows.Automation.TreeScope]::Descendants,$match)
    if ($matches.Count -gt 1) { throw 'The owned component button was ambiguous.' }
    if ($matches.Count -eq 1) { return $matches[0] }
}

function Find-ExactNamedScope {
    param ([string] $ScopeLabel,[string] $RequiredOwnedChild,[hashtable] $ScopeWitness)
    $name = [System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::NameProperty,$ScopeLabel)
    $matches = $automation.FindAll([System.Windows.Automation.TreeScope]::Descendants,$name)
    $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
    $scope = $null
    foreach ($match in $matches) {
        $candidate = $match
        for ($depth=0;$depth -lt 8 -and $null -ne $candidate -and -not $candidate.Equals($automation);$depth++) {
            if ($candidate.Current.Name -ceq $ScopeLabel -and $null -ne (Find-ExactDescendant $candidate $RequiredOwnedChild)) {
                if ($null -ne $scope -and -not $scope.Equals($candidate)) {
                    if ($null -ne $ScopeWitness) { $ScopeWitness.lastScopeSample = 'ambiguous-exact-scope' }
                    throw 'The exact named owned action scope was ambiguous.'
                }
                $scope = $candidate
                break
            }
            $candidate=$walker.GetParent($candidate)
        }
    }
    if ($null -ne $ScopeWitness) {
        # Only summarize the existing, completed query. Do not add UIA reads.
        $ScopeWitness.lastScopeSample = if ($null -ne $scope) { 'exact-scope-with-child' }
            elseif ($matches.Count -gt 0) { 'title-without-owned-child' }
            else { 'exact-title-not-observed' }
    }
    return $scope
}

function Find-OwnedRouteTitle {
    param ([string] $KnownTitle)
    # Every named main is labelled by its own H1. A unique route control
    # inside that main prevents a same-named chrome/work-queue link from
    # falsely certifying navigation (notably the Guided setup link).
    $markers = @{
        'Control room' = 'Latest activity'
        'Component library' = 'Search native components'
        'System checks' = 'Frame diagnostics'
        'Guided setup' = 'Continue'
        'Model library' = 'Browse marketplace'
        'Model marketplace' = 'Find models'
    }
    $modelMarkerRoles=@{
        'Model library' = [System.Windows.Automation.ControlType]::Hyperlink
        'Model marketplace' = [System.Windows.Automation.ControlType]::Button
    }
    if (-not $markers.ContainsKey($KnownTitle)) { throw 'Unrecognized owned route title.' }
    $candidate = if ($KnownTitle -ceq 'Component library') { Find-OwnedCatalogSearch }
        else { Find-AppControl $markers[$KnownTitle] }
    if ($null -ne $candidate -and $modelMarkerRoles.ContainsKey($KnownTitle)) {
        $current=$candidate.Current
        if ($current.Name -cne $markers[$KnownTitle] -or $current.ControlType -ne $modelMarkerRoles[$KnownTitle] -or
            $current.IsOffscreen -or -not $current.IsEnabled) { return }
    }
    $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
    for ($depth=0;$depth -lt 8 -and $null -ne $candidate -and -not $candidate.Equals($automation);$depth++) {
        if ($candidate.Current.Name -ceq $KnownTitle) { return $candidate }
        $candidate=$walker.GetParent($candidate)
    }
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


    function Read-ScopedNamedFocus {
        # Restrict the failure log to the owned tree and standard QA names.
        $condition = [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::HasKeyboardFocusProperty,$true)
        $focused = $automation.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$condition)
        if ($null -eq $focused) { return $null }
        $known = @('Workspace','Components','Checks','Guided setup','Cancel frame capture','Measure frame timing',
            'Start 8-second capture','Frame timing results','Show frame timing JSON','Frame timing JSON',
            'Control room','Component library','System checks','Search components')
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
            if ($null -ne (Find-OwnedRouteTitle $titles[$routeKey])) { $activeRoutes.Add($routeKey) }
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
    $railLabels = @{checks='Checks';overview='Workspace';components='Components'}
    $titles = @{checks='System checks';overview='Control room';components='Component library'}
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
    function Read-BoundedFrameField {
        param ([System.Windows.Automation.AutomationElement] $Field, [string] $ExactLabel,
            [ValidateRange(1,4096)][int] $LengthLimit, [switch] $Reveal)
        [RustyQaKeys]::AssertForeground($window)
        if ($Field.Current.ControlType -ne [System.Windows.Automation.ControlType]::Edit -or
            $Field.Current.Name -cne $ExactLabel) {
            throw 'The requested frame field is not the exact owned readonly editor.'
        }
        if ($Reveal) { $null = Reveal-OwnedNamedControl $Field $ExactLabel }
        $valuePattern = $null
        if ($Field.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref] $valuePattern)) {
            if (-not $valuePattern.Current.IsReadOnly) { throw 'The frame field was not readonly.' }
            $value = $valuePattern.Current.Value
            $repeated = $valuePattern.Current.Value
            if (-not $valuePattern.Current.IsReadOnly) { throw 'The frame field was no longer readonly.' }
        } else {
            $textPattern = $null
            if (-not $Field.TryGetCurrentPattern([System.Windows.Automation.TextPattern]::Pattern,[ref] $textPattern)) {
                throw 'The exact owned readonly frame field was inaccessible.'
            }
            $firstRange = Get-ReadonlyDocumentRange $textPattern $false
            $secondRange = Get-ReadonlyDocumentRange $textPattern $false
            $value = $firstRange.GetText($LengthLimit+1)
            $repeated = $secondRange.GetText($LengthLimit+1)
        }
        [RustyQaKeys]::AssertForeground($window)
        if ([string]::IsNullOrEmpty($value) -or $value.Length -gt $LengthLimit -or
            -not [string]::Equals($value,$repeated,[StringComparison]::Ordinal)) {
            throw 'The exact readonly frame field changed or exceeded its visible size bound.'
        }
        return $value
    }

    function Read-OwnedFramePartMetadata {
        [RustyQaKeys]::AssertForeground($window)
        $label = 'Frame timing JSON part metadata'
        $field = Find-AppControl $label
        if ($null -eq $field) { $receipt.partMetadataState='missing-readonly-editor'; return $null }
        $receipt.partMetadataState='reading-readonly-editor'
        $value = Read-BoundedFrameField $field $label 192
        # Windows UIA may normalize textarea LF separators to CRLF. Do not
        # normalize the JSON chunks, digest, whitespace or metadata fields.
        $lines = $value -csplit '\r?\n'
        $receipt.partMetadataState='invalid-field-format'
        if ($lines.Count -ne 4 -or
            $lines[0] -cnotmatch '^Capture ID: [0-9a-f]{24}$' -or
            $lines[1] -cnotmatch '^UTF-8 bytes: [1-9][0-9]{0,6}$' -or
            $lines[2] -cnotmatch '^Part ([1-9][0-9]{0,2}) of ([1-9][0-9]{0,2})$') {
            throw 'The readonly part metadata did not expose the exact capture ID, UTF-8 byte length and part position.'
        }
        $index = [int]$Matches[1]
        $count = [int]$Matches[2]
        if ($lines[3] -ceq ('Computing SHA-256' + [char]0x2026)) { $receipt.partMetadataState='digest-pending'; return $null }
        if ($lines[3] -ceq 'SHA-256 unavailable') {
            $receipt.partMetadataState='digest-unavailable'
            throw 'The owned frame report could not calculate its visible SHA-256.'
        }
        if ($lines[3] -cnotmatch '^SHA-256: [0-9a-f]{64}$') { throw 'The readonly part metadata did not expose an exact SHA-256.' }
        $receipt.partMetadataState='verified-format'
        return @{captureId=$lines[0].Substring(12); bytes=[int]$lines[1].Substring(13);
            index=$index; count=$count; sha256=$lines[3].Substring(9)}
    }

    function Read-OwnedFramePartText {
        param ([System.Windows.Automation.AutomationElement] $PartEditor)
        Read-BoundedFrameField $PartEditor 'Frame timing JSON part' 4096 -Reveal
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
        if ($null -eq (Find-OwnedRouteTitle $titles.checks)) { Focus-AndPressEnter $railLinks.checks 'Checks' }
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
                reason=[string]$_.Exception.Message; metadataState=$CompletedReceipt.partMetadataState}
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
        $null = Wait-AppState { Find-OwnedRouteTitle 'System checks' } 'Checks route before diagnostics'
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
                if ($expectedPointerLink.Current.HasKeyboardFocus) { Find-OwnedRouteTitle $expectedExistingHeading }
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
                $node = Find-OwnedRouteTitle $expectedRouteHeading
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
    $null = Wait-AppState { Find-OwnedRouteTitle 'Control room' } 'the installed fresh Overview route'
    $null = Wait-AppState { Find-AppControl 'Windows (this PC)' } 'the native Windows target label'
    $null = Wait-AppState { Find-AppControl 'Ready to check this PC' } 'the fresh unprobed native status'
    $choiceMethod = Read-NativeTargetChoice
    if ($null -ne (Find-AppControl 'Default WSL distribution')) { throw 'The fresh installed default showed legacy WSL status.' }
    Write-Output (@{route=$Route;target='Windows (this PC)';selectionMethod=$choiceMethod;status='Ready to check this PC'
        readOnly=$true;nativeKeys=@()} | ConvertTo-Json -Compress)
    exit 0
}

function Read-ExpectedNativeRecipes {
    param ([string] $Json)
    # Windows PowerShell 5.1 writes a JSON array as one pipeline object.
    # A typed assignment accepts that and the enumerating newer PowerShell.
    [object[]] $recipes = ConvertFrom-Json -InputObject $Json
    $required = @('rocm','mpi4py','amd-nr-launcher')
    if ($recipes.Count -ne $required.Count) { throw 'Expected the three source-backed native Windows representative recipes.' }
    for ($index = 0; $index -lt $required.Count; $index++) {
        $recipe = $recipes[$index]
        if ($recipe.id -cne $required[$index] -or [string]::IsNullOrWhiteSpace($recipe.name) -or
            [string]::IsNullOrWhiteSpace($recipe.category) -or [string]::IsNullOrWhiteSpace($recipe.installLabel) -or
            $recipe.source -cnotmatch '^https://[^\s]+$' -or
            (($recipe.id -ceq 'amd-nr-launcher') -ne (-not [string]::IsNullOrWhiteSpace($recipe.installUnavailable)))) {
            throw "Invalid source-backed native Windows representative recipe at position $($index+1)."
        }
    }
    return ,$recipes
}

if ($Route -eq 'NativeReadOnly') {
    $expected = Read-ExpectedNativeRecipes (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'windows-native-expected.json') -Raw -Encoding UTF8)
    $overview = Wait-AppState { Find-RailLink 'Workspace' } 'Workspace nav link'
    Focus-AndPressEnter $overview 'Workspace'
    $null = Wait-AppState { Find-OwnedRouteTitle 'Control room' } 'native Overview'
    $choiceMethod = Read-NativeTargetChoice
    $discover = Wait-AppState { Find-AppControl 'Check this PC' } 'the real native discovery action'
    $point = Find-VerifiedControlPoint $discover 'Check this PC'
    [RustyQaKeys]::ClickOwnedPoint($window,$point.x,$point.y)
    $null = Wait-AppState { Find-AppControl 'Native discovery complete' } 'the completed native read-only discovery'
    $catalog = Wait-AppState { Find-RailLink 'Components' } 'Components rail link'
    Focus-AndPressEnter $catalog 'Components'
    $null = Wait-AppState { Find-OwnedRouteTitle 'Component library' } 'native component library'
    if ($null -ne (Find-AppControl 'Select ROCm for review')) { throw 'A native Windows catalog exposed the legacy WSL manifest selection.' }
    foreach ($initialRecipe in $expected) {
        $null = Wait-AppState {
            param($nativeInitialRecipe)
            Find-OwnedRecipeRowButton $nativeInitialRecipe.name
        } "unfiltered native $($initialRecipe.category) component button" -AppStateArguments @($initialRecipe)
    }

    $search = Wait-AppState { Find-OwnedCatalogSearch } 'unique owned native search Edit'
    $inputPattern = Read-OwnedCatalogSearchPattern $search
    if ($inputPattern.Current.Value -cne '') { throw 'Native search qualification: owned Edit was not initially empty.' }
    $null = Reveal-OwnedNamedControl $search 'Search native components'
    [RustyQaKeys]::AssertForeground($window)
    $search.SetFocus()
    $null = Wait-WhileForeground {
        param($ownedSearch)
        $ownedSearch.Current.HasKeyboardFocus -and -not $ownedSearch.Current.IsOffscreen
    } 'focus on the unique owned native search Edit' -ForegroundArguments @($search)
    foreach ($vk in @(82,79,67,77)) { # r, o, c, m. No clipboard, scripts, or arbitrary keys.
        if (-not $search.Current.HasKeyboardFocus) { throw 'The owned native search lost keyboard focus.' }
        [RustyQaKeys]::Press($window,$vk)
    }
    $null = Wait-WhileForeground {
        param($ownedSearch,$nativeInputPattern)
        $ownedSearch.Current.HasKeyboardFocus -and -not $nativeInputPattern.Current.IsReadOnly -and
            $nativeInputPattern.Current.Value -ceq 'rocm'
    } 'actual typed native ROCm search' -ForegroundArguments @($search,$inputPattern)
    $rocmRecipe = $expected | Where-Object { $_.id -ceq 'rocm' }
    $null = Wait-WhileForeground {
        param($nativeRecipe)
        Find-OwnedRecipeRowButton $nativeRecipe.name
    } 'matching approved ROCm component button' -ForegroundArguments @($rocmRecipe)
    foreach ($unmatched in ($expected | Where-Object { $_.id -cne 'rocm' })) {
        $hiddenRow = Find-OwnedRecipeRowButton $unmatched.name
        if ($null -ne $hiddenRow) {
            throw 'Native ROCm search did not filter an unrelated recipe.'
        }
    }
    foreach ($vk in @(8,8,8,8)) {
        if (-not $search.Current.HasKeyboardFocus) { throw 'The owned native search lost keyboard focus before clearing.' }
        [RustyQaKeys]::Press($window,$vk)
    }
    $null = Wait-WhileForeground {
        param($ownedSearch,$nativeInputPattern)
        $ownedSearch.Current.HasKeyboardFocus -and -not $nativeInputPattern.Current.IsReadOnly -and
            $nativeInputPattern.Current.Value -ceq ''
    } 'native search cleared by keyboard' -ForegroundArguments @($search,$inputPattern)

    $reviews = [Collections.Generic.List[object]]::new()
    foreach ($recipe in $expected) {
        $row = Wait-AppState {
            param($nativeRecipe)
            Find-OwnedRecipeRowButton $nativeRecipe.name
        } "native $($recipe.category) component button" -AppStateArguments @($recipe)
        $null = Reveal-OwnedNamedControl $row $recipe.name
        Focus-AndPressEnter $row $recipe.name
        $details = Wait-WhileForeground {
            param($nativeRecipe)
            $marker = if ($nativeRecipe.installUnavailable) { 'Fresh install' } else { $nativeRecipe.installLabel }
            Find-ExactNamedScope $nativeRecipe.name $marker
        } "the selected $($recipe.category) recipe inspector" -ForegroundArguments @($recipe)
        $status='Not installed'
        foreach ($requiredDetail in @($recipe.category,$status,$recipe.source,$recipe.id)) {
            if ($null -eq (Find-ExactDescendant $details $requiredDetail)) {
                throw 'The inspected native recipe did not expose its exact ID, source, category and fresh local observation.'
            }
        }
        $install = Find-ExactDescendant $details $recipe.installLabel
        if ($recipe.installUnavailable) {
            $buttonType = [System.Windows.Automation.PropertyCondition]::new(
                [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Button)
            $detailButtons = $details.FindAll([System.Windows.Automation.TreeScope]::Descendants,$buttonType)
            $closeCount = 0
            $verifyName = 'Verify ' + $recipe.name
            foreach ($detailButton in $detailButtons) {
                $detailState = $detailButton.Current
                if ($detailState.Name -ceq 'Close details' -and $detailState.IsEnabled) { $closeCount++ }
                elseif ($detailState.Name -cne $verifyName -or $detailState.IsEnabled) {
                    throw 'The unavailable launcher inspector exposed an unexpected action for a fresh profile.'
                }
            }
            if ($closeCount -ne 1) { throw 'The exact launcher inspector did not expose its owned close action.' }
            if ($null -ne $install -or $null -eq (Find-ExactDescendant $details $recipe.installUnavailable)) {
                throw 'The AMD NR Launcher must show why its pinned release cannot be installed and offer no install action.'
            }
            $reviews.Add(@{id=$recipe.id;name=$recipe.name;category=$recipe.category;source=$recipe.source
                status=$status;review='unavailable';reason=$recipe.installUnavailable;installControlPresent=$false;confirmed=$false;closeControlObserved=$true})
            continue
        }
        if ($install.Current.ControlType -ne [System.Windows.Automation.ControlType]::Button) { throw 'The exact native review control was not a button.' }
        $activation = @{phase='reveal-review';lastScopeSample='not-observed'}
        try {
            $null = Reveal-OwnedNamedControl $install $recipe.installLabel
            Focus-AndPressEnter $install $recipe.installLabel -Activation $activation
            $activation.phase = 'observe-exact-dialog'
            $dialog = Wait-WhileForeground {
                param($scopeWitness)
                Find-ExactNamedScope 'Review native install' 'Confirm install' -ScopeWitness $scopeWitness
            } 'the real install consent dialog' -ForegroundArguments @($activation)
        } catch {
            $enterDispatch = if ($activation.phase -ceq 'observe-exact-dialog') { 'os-queued' }
                elseif ($activation.phase -ceq 'dispatch-enter') { 'unconfirmed' } else { 'not-attempted' }
            Write-Output (@{schema=1;route='NativeReadOnly';status='consent-observation-failed';recipeId=$recipe.id
                activationPhase=$activation.phase;enterDispatch=$enterDispatch;lastScopeSample=$activation.lastScopeSample} |
                ConvertTo-Json -Compress)
            throw
        }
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

if ($Route -ceq 'ModelsOnly') {
    . (Join-Path $PSScriptRoot 'windows-native-model-library.ps1')
    Write-Output ((Invoke-InstalledModelLibrary) | ConvertTo-Json -Compress -Depth 4)
    exit 0
}

if ($Route -ceq 'CompactGuide') {
    . (Join-Path $PSScriptRoot 'windows-native-compact-guide.ps1')
    Write-Output ((Invoke-CompactGuide) | ConvertTo-Json -Compress -Depth 6)
    exit 0
}

if ($Route -eq 'Scroll') {
    # Exercise real scrolling at approximately held-key autorepeat cadence.
    # UIA coordinates prove functional movement; these are not frame samples.
    [RustyQaKeys]::AssertForeground($window)
    $search = Wait-AppState { Find-OwnedCatalogSearch } 'unique owned catalog search Edit'
    $baseline = $search.Current
    if ($baseline.IsOffscreen -or $baseline.BoundingRectangle.IsEmpty -or
        $baseline.BoundingRectangle.Width -le 1 -or $baseline.BoundingRectangle.Height -le 1) {
        throw 'Owned catalog search was not visible before native scrolling.'
    }
    $initial = $baseline.BoundingRectangle.Top
    $moved = $false
    $presses = 0
    $clock = [Diagnostics.Stopwatch]::StartNew()
    while ($clock.ElapsedMilliseconds -lt 4500) {
        $key = if (([Math]::Floor($presses / 20) % 2) -eq 0) { 40 } else { 38 }
        [RustyQaKeys]::Press($window, $key) # VK_DOWN, then VK_UP
        $presses++
        Start-Sleep -Milliseconds 70
        if (-not $moved -and ($presses % 8) -eq 0) {
            $current = Find-OwnedCatalogSearch
            if ($null -ne $current) {
                $moved = $current.Current.IsOffscreen -or [Math]::Abs($current.Current.BoundingRectangle.Top - $initial) -gt 20
            }
        }
    }
    $clock.Stop()
    [RustyQaKeys]::AssertForeground($window)
    if (-not $moved) { throw 'Owned catalog did not show a native scroll offset, so no frame sample is certified.' }
    Write-Output (@{ route=$Route; presses=$presses; elapsedMs=$clock.ElapsedMilliseconds; observedMovement=$true;
        foregroundVerified=$true; windowPid=$automation.Current.ProcessId;
        hwnd=('0x{0:x}' -f $window.ToInt64()) } | ConvertTo-Json -Compress)
    exit 0
}

$destinations = @{
    'Overview' = @('Workspace', 'Workspace', 'Control room')
    'Catalog' = @('Workspace', 'Components', 'Component library')
    'Guide' = @('Checks', 'Guided setup', 'Guided setup')
}
$origin, $destination, $title = $destinations[$Route]
$before = Wait-AppState { param($expectedOrigin) Find-RailLink $expectedOrigin } "navigation item '$origin'" -AppStateArguments @($origin)
$before.SetFocus()
Assert-RailFocus $before $origin
$keys = @()
if ($origin -ne $destination) {
    $after = Wait-AppState { param($expectedDestination) Find-RailLink $expectedDestination } "navigation item '$destination'" -AppStateArguments @($destination)
    [RustyQaKeys]::Press($window, 9) # VK_TAB
    Assert-RailFocus $after $destination
    $keys += 'Tab'
}
[RustyQaKeys]::Press($window, 13) # VK_RETURN
$keys += 'Enter'
$heading = Wait-AppState { param($expectedHeading) Find-OwnedRouteTitle $expectedHeading } "route heading '$title'" -AppStateArguments @($title)
if ($Route -eq 'Catalog') {
    $null = Wait-AppState { Find-OwnedCatalogSearch } 'unique installed-native catalog search Edit'
}
Write-Output (@{
    route=$Route; origin=$origin; destination=$destination; heading=$heading.Current.Name; nativeKeys=$keys
} | ConvertTo-Json -Compress)
