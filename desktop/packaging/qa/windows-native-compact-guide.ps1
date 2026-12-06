# Dot-sourced only by the exact owned installed UIA fixture after timing.
# All strings compared with UIA are public, fixed product copy. The report
# never serializes UIA objects, absolute screen coordinates, or error text.
function Find-CompactGuideControl {
    param ($Scope,[string[]] $Names,[string] $Kind,[hashtable] $Observation)
    if ($null -ne $Observation) { $Observation.lookup = 'unknown' }
    if ($null -eq $Scope) { return }
    $element = [System.Windows.Automation.AutomationElement]
    $type = [System.Windows.Automation.ControlType].GetField($Kind).GetValue($null)
    $found = $null
    foreach ($name in $Names) {
        $condition = [System.Windows.Automation.AndCondition]::new([System.Windows.Automation.Condition[]]@(
            [System.Windows.Automation.PropertyCondition]::new($element::NameProperty,$name),
            [System.Windows.Automation.PropertyCondition]::new($element::ControlTypeProperty,$type)
        ))
        foreach ($match in $Scope.FindAll([System.Windows.Automation.TreeScope]::Descendants,$condition)) {
            if ($match.Current.Name -cne $name) { continue }
            if ($null -ne $found) {
                if ($null -ne $Observation) { $Observation.lookup = 'ambiguous' }
                throw 'Ambiguous exact Guide control.'
            }
            $found = $match
        }
    }
    if ($null -ne $Observation) {
        $Observation.lookup = if ($null -eq $found) { 'zero' } else { 'one' }
    }
    return $found
}

function Test-CompactGuideDescendant {
    param ($Main,$Child)
    $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
    for ($depth=0; $depth -lt 16 -and $null -ne $Child; $depth++) {
        if ($Child.Equals($Main)) { return $true }
        $Child = $walker.GetParent($Child)
    }
    return $false
}

function Find-CompactGuideLesson {
    param ([string] $Title,[string] $RequiredControl,[string] $Instruction)
    $main = Find-OwnedRouteTitle 'Guided setup'
    if ($null -eq $main) { return }
    $section = Find-ExactNamedScope $Title $RequiredControl
    if ($null -eq $section -or -not (Test-CompactGuideDescendant $main $section)) { return }
    $body = Find-CompactGuideControl $section $Instruction 'Text'
    if ($null -ne $body) { return @{main=$main;section=$section;body=$body} }
}

function Measure-CompactGuideBounds {
    param ($State,$Client)
    if ($null -eq $State) { return }
    $rect = $State.BoundingRectangle
    if ($null -eq $rect -or $rect.IsEmpty) { return }
    $left = [Math]::Floor($rect.Left-$Client.x)
    $top = [Math]::Floor($rect.Top-$Client.y)
    $right = [Math]::Ceiling($rect.Right-$Client.x)
    $bottom = [Math]::Ceiling($rect.Bottom-$Client.y)
    foreach ($number in @($left,$top,$right,$bottom)) {
        if ([double]::IsNaN($number) -or [double]::IsInfinity($number)) { return }
    }
    if ($right -le $left -or $bottom -le $top) { return }
    if ($State.IsOffscreen -or $left -lt 0 -or $top -lt 0 -or $right -gt $Client.width -or $bottom -gt $Client.height) {
        return @{clipped=$true}
    }
    return @{left=[int]$left;top=[int]$top;right=[int]$right;bottom=[int]$bottom}
}

function Read-CompactGuideWindowsTarget {
    param ($Chooser)
    $selection = $null
    if ($Chooser.TryGetCurrentPattern([System.Windows.Automation.SelectionPattern]::Pattern,[ref]$selection)) {
        $selected = $selection.Current.GetSelection()
        if ($selected.Length -eq 1 -and $selected[0].Current.Name -ceq 'Windows (this PC)') { return 'SelectionPattern' }
        if ($selected.Length -gt 0) { throw 'The exact Guide chooser has a different selected target.' }
    }
    $value = $null
    if ($Chooser.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value) -and
        $value.Current.Value -cin @('Windows (this PC)','native')) { return 'ValuePattern' }
    throw 'UIA does not establish the selected Guide target.'
}

function Invoke-CompactGuideResume {
    param ($Second,[string] $SecondInstruction,[hashtable] $Result)
    $Result.pauseResumeStage = 'pause-control'
    $pause = Find-CompactGuideControl $Second.main 'Pause guide' 'Button'
    if ($null -eq $pause -or -not $pause.Current.IsEnabled -or -not $pause.Current.IsKeyboardFocusable) {
        throw 'The exact Guide pause control is not available.'
    }
    $Result.pauseResumeStage = 'pause-activation'
    $activation = @{}
    try {
        Focus-AndPressEnter $pause 'Pause guide' -Activation $activation
    } catch {
        # A phase records what was being attempted, not which underlying check failed.
        if ($activation.ContainsKey('phase')) { $Result.pauseActivationPhase = $activation.phase }
        throw
    }
    $Result.pauseResumeStage = 'workspace-route'
    $overview = Wait-WhileForeground { Find-OwnedRouteTitle 'Control room' } 'Guide pause returns to the Workspace'
    $probe = @{lookup='unknown'}
    $link = @{lookup='unknown';eligibility='unknown'}
    $Result['pauseResumeLink'] = $link
    try {
        $resume = Wait-WhileForeground {
            # Reset this diagnostic on every entered poll; old observations
            # cannot stand in for an interrupted/stale provider lookup.
            $probe.lookup = 'unknown'
            # The scope and link remain one owned observation on each poll.
            $Result.pauseResumeStage = 'checkpoint-scope'
            $checkpoint = Find-ExactNamedScope 'Setup checkpoint' 'Check this PC'
            if (Test-CompactGuideDescendant $overview $checkpoint) {
                $Result.pauseResumeStage = 'resume-link'
                Find-CompactGuideControl $checkpoint @('Resume guided setup Step 2 of 4','Resume guided setup') 'Hyperlink' -Observation $probe
            }
        } 'the exact owned Guide checkpoint link'
    } catch {
        # Keep only an observed cardinality on the same foreground endpoint.
        # No exception text, guessed eligibility, or new input on refusal.
        if ($probe.lookup -cin @('zero','ambiguous')) {
            try {
                if ([RustyQaKeys]::IsForeground($window)) { $link.lookup = $probe.lookup }
            } catch { }
        }
        throw
    }
    # Only an actual return through the unchanged wait's foreground check
    # confirms a unique matched link. Property failures leave eligibility unknown.
    if ($probe.lookup -ceq 'one') { $link.lookup = 'one' }
    if (-not $resume.Current.IsEnabled) {
        $link.eligibility = 'disabled'
        throw 'The exact Guide resume control is not available.'
    }
    if (-not $resume.Current.IsKeyboardFocusable) {
        $link.eligibility = 'not-focusable'
        throw 'The exact Guide resume control is not available.'
    }
    $Result.pauseResumeStage = 'resume-activation'
    Focus-AndPressEnter $resume 'Resume guided setup'
    $Result.pauseResumeStage = 'resumed-lesson'
    $null = Wait-WhileForeground {
        $lesson = Find-CompactGuideLesson 'Check this PC' 'Back' $SecondInstruction
        if ($lesson) { Find-CompactGuideControl $lesson.main 'Guide step 2 of 4' 'ComboBox' }
    } 'the saved second native Guide step'
    $Result.pauseResumeStage = 'complete'
}

function Invoke-CompactGuide {
    $result = @{route='CompactGuide';schema=1;status='unverified';stage='open-guide';
        viewport=$null;controls=$null;targetSelection=$null;stepNavigation=$false;pauseResume='not-attempted';pauseResumeStage='not-attempted'}
    $firstInstruction = 'Choose Windows (this PC) to run tools directly in Windows. Use Existing WSL 2 only for a Linux distribution you already set up.'
    $secondInstruction = 'A read-only scan looks for the approved packages this build knows how to check. It does not install drivers or request administrator approval. An unlisted component is not evidence your hardware is unsupported.'
    try {
        $rail = Wait-WhileForeground { Find-RailLink 'Guided setup' } 'the exact owned Guided setup rail link'
        Focus-AndPressEnter $rail 'Guided setup'
        $result.stage = 'first-step'
        $first = Wait-WhileForeground { Find-CompactGuideLesson 'Choose where to run' 'Continue' $firstInstruction } 'the named first native Guide step and body'
        $result.stage = 'compact-controls'
        $controls = @{
            title=(Find-CompactGuideControl $first.section 'Choose where to run' 'Text')
            body=$first.body
            stepPicker=(Find-CompactGuideControl $first.main 'Guide step 1 of 4' 'ComboBox')
            executionTarget=(Find-CompactGuideControl $first.section 'Execution target' 'ComboBox')
            continueButton=(Find-CompactGuideControl $first.section 'Continue' 'Button')
        }
        foreach ($key in @('stepPicker','executionTarget','continueButton')) {
            $node = $controls[$key]
            if ($null -eq $node -or -not $node.Current.IsEnabled -or -not $node.Current.IsKeyboardFocusable) {
                throw 'A required compact Guide control is not usable.'
            }
        }

        # No ScrollIntoView or extra focus before these simultaneous bounds.
        # These are physical client/element pixels, not guessed CSS viewport.
        $result.stage = 'client-geometry'
        $client = [RustyQaKeys]::ReadOwnedClient($window)
        $result.viewport = @{width=$client.width;height=$client.height;dpi=$client.dpi}
        if ([Math]::Abs($client.width*96.0/$client.dpi-600) -gt 4 -or
            [Math]::Abs($client.height*96.0/$client.dpi-480) -gt 4) { throw 'The actual client is not compact.' }
        $boxes = @{}
        foreach ($key in @('title','body','stepPicker','executionTarget','continueButton')) {
            $node = $controls[$key]
            if ($null -eq $node) { throw 'The compact Guide has no uniquely named control bounds.' }
            $box = Measure-CompactGuideBounds $node.Current $client
            if ($null -eq $box) { throw 'UIA did not expose usable bounds for a required element.' }
            if ($box.clipped) {
                if ($client.Equals([RustyQaKeys]::ReadOwnedClient($window))) {
                    $result.status = 'observed-clipping'
                    $result.clippedControl = $key
                }
                return $result
            }
            $boxes[$key] = $box
        }
        $point = Find-VerifiedControlPoint $controls.continueButton 'Continue'
        if ($point.revealedByScrollItem) { throw 'Continue required a scroll.' }
        $afterBounds = [RustyQaKeys]::ReadOwnedClient($window)
        if (-not $client.Equals($afterBounds)) { throw 'The physical client changed during the observation.' }
        $result.controls = $boxes

        $result.stage = 'native-target-selection'
        $result.targetSelection = Read-CompactGuideWindowsTarget $controls.executionTarget
        $result.stage = 'trusted-step-selection'
        $picker = $controls.stepPicker
        [RustyQaKeys]::AssertForeground($window)
        $picker.SetFocus()
        $null = Wait-WhileForeground { $picker.Current.HasKeyboardFocus } 'focus on the actual first native Guide selector'
        [RustyQaKeys]::Press($window,40) # Down on the closed native ComboBox; never start detection.
        $second = Wait-WhileForeground {
            $lesson = Find-CompactGuideLesson 'Check this PC' 'Back' $secondInstruction
            if ($lesson -and (Find-CompactGuideControl $lesson.main 'Guide step 2 of 4' 'ComboBox')) { $lesson }
        } 'the second native Guide step after Down'
        $result.stepNavigation = $true
        $result.status = 'verified-native-client'
        $result.stage = 'complete'
        try {
            Invoke-CompactGuideResume $second $secondInstruction $result
            $result.pauseResume = 'verified'
        } catch { $result.pauseResume = 'unverified' }
    } catch {
        # The fixed stage is the only failure detail. No raw OS/user data.
    }
    return $result
}
