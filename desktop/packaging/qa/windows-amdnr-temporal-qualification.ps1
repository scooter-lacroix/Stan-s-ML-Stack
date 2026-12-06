# Sourced only by windows-amdnr-qualification.ps1 after exact internal NSIS,
# installed generation, real WARP receipt and owned foreground were proved.
# No raw inputs, outputs, window identifiers, dumps or screenshots are exported.
function Get-TemporalFixture {
    @{
        width=2; height=2
        base=[double[][]]@(@(.5,.25,.125),@(.4,.3,.2),@(.8,.25,.2),@(.3,.4,.6))
        edited=[double[][]]@(@(.7,.35,.175),@(.3,.5,.25),@(.7,.35,.1),@(.5,.2,.7))
        geometry=[double[][]]@(@(0,0,.5),@(0,0,.5),@(0,0,.5),@(0,0,.5))
    }
}

function Get-TemporalExpectedSamples([hashtable] $Fixture,[bool] $Carry) {
    # Independent scalar oracle for this deliberately constrained fixture:
    # zero previous residual, equal constant depth, no active relative cap,
    # and current RGB far from clipping. Prior sampling remains zero even
    # with the explicitly selected fractional jitter.
    $colour=[Collections.Generic.List[double]]::new()
    $history=[Collections.Generic.List[double]]::new()
    for ($p=0; $p -lt $Fixture.edited.Length; $p++) {
        for ($c=0; $c -lt 3; $c++) {
            $before=$Fixture.base[$p][$c]; $after=$Fixture.edited[$p][$c]
            if ($Carry) {
                $colour.Add(($before+$after)/2)
                $history.Add(($after-$before)/2)
            } else {
                $colour.Add($after)
                $history.Add(0)
            }
        }
    }
    return @{colour=$colour.ToArray(); history=$history.ToArray()}
}

function Test-TemporalPfm([string] $Path,[double[]] $Expected) {
    Assert-QualificationPlain $Path $false
    $header=[Text.Encoding]::ASCII.GetBytes("PF`n2 2`n-1.0`n")
    $file=Get-Item -LiteralPath $Path
    if ($Expected.Length -ne 12 -or $file.Length -ne $header.Length+48) { throw 'temporal-pfm-size' }
    $bytes=[IO.File]::ReadAllBytes($file.FullName)
    for ($i=0; $i -lt $header.Length; $i++) {
        if ($bytes[$i] -ne $header[$i]) { throw 'temporal-pfm-header' }
    }
    $maxError=0.0
    for ($i=0; $i -lt $Expected.Length; $i++) {
        $sample=[double][BitConverter]::ToSingle($bytes,$header.Length+4*$i)
        if ([double]::IsNaN($sample) -or [double]::IsInfinity($sample)) { throw 'temporal-pfm-nonfinite' }
        $errorAmount=[Math]::Abs($sample-$Expected[$i])
        if ($errorAmount -gt 0.000015) { throw 'temporal-pfm-numeric' }
        $maxError=[Math]::Max($maxError,$errorAmount)
    }
    @{sha256=(Get-QualificationHash $Path); samples=12; maxError=[Math]::Round($maxError,10)}
}

function Confirm-TemporalPair([string] $Path,[hashtable] $Expected) {
    Assert-QualificationPlain $Path $true
    $names=@(Get-ChildItem -LiteralPath $Path -Force | Select-Object -ExpandProperty Name | Sort-Object)
    if (($names -join ',') -cne 'colour.pfm,history.pfm') { throw 'temporal-pair-inventory' }
    return @{
        colour=(Test-TemporalPfm (Join-Path $Path 'colour.pfm') $Expected.colour)
        history=(Test-TemporalPfm (Join-Path $Path 'history.pfm') $Expected.history)
        outputFiles=2; width=2; height=2
    }
}

function Get-TemporalOpenedSelect {
    param([System.Windows.Automation.AutomationElement] $Dialog,[string] $Label)
    $control=Find-QualificationNamed $Dialog $Label ([System.Windows.Automation.ControlType]::ComboBox)
    if ($null -eq $control) { throw 'temporal-select-missing' }
    return $control
}

function Get-TemporalSelectName {
    param([System.Windows.Automation.AutomationElement] $Control)
    $choice=$null
    if ($Control.TryGetCurrentPattern([System.Windows.Automation.SelectionPattern]::Pattern,[ref]$choice)) {
        $selected=$choice.Current.GetSelection()
        if ($selected.Length -eq 1) { return $selected[0].Current.Name }
    }
    return Get-QualificationValue $Control
}

function Set-TemporalSelect {
    param([System.Windows.Automation.AutomationElement] $Dialog,[string] $Label,[string] $Name,[string] $Value)
    $control=Get-TemporalOpenedSelect $Dialog $Label
    Focus-QualificationControl $control $window
    # The exact three requested selections are the last named choices in
    # their own native HTML selects. A changed order fails the readback.
    [RustyAmdNrQaNative]::Press($window,$app.Id,35)
    $null=Wait-QualificationState {
        param($hostControl,$shown,$expectedValue)
        [RustyAmdNrQaNative]::Require($window,$app.Id)
        (Get-TemporalSelectName $hostControl) -cin @($shown,$expectedValue)
    } 'temporal-select-not-witnessed' 8 -QualificationProbeArgs @($control,$Name,$Value)
}

function Get-TemporalNumber {
    param([System.Windows.Automation.AutomationElement] $Control)
    $range=$null
    if ($Control.TryGetCurrentPattern([System.Windows.Automation.RangeValuePattern]::Pattern,[ref]$range)) {
        return $range.Current.Value
    }
    $number=0.0
    $raw=Get-QualificationValue $Control
    if (-not [double]::TryParse($raw,[Globalization.NumberStyles]::Float,
        [Globalization.CultureInfo]::InvariantCulture,[ref]$number)) { throw 'temporal-number-not-witnessed' }
    return $number
}

function Get-TemporalNumberControl {
    param([System.Windows.Automation.AutomationElement] $Dialog,[string] $Label)
    $control=Find-QualificationNamed $Dialog $Label ([System.Windows.Automation.ControlType]::Spinner)
    if ($null -eq $control) {
        $control=Find-QualificationNamed $Dialog $Label ([System.Windows.Automation.ControlType]::Edit)
    }
    if ($null -eq $control) { throw 'temporal-number-not-witnessed' }
    return $control
}

function Set-TemporalNumber {
    param([System.Windows.Automation.AutomationElement] $Control,[string] $Value)
    if ($Value -cnotmatch '^-?[0-4](?:\.[0-9]{1,2})?$') { throw 'temporal-number-not-witnessed' }
    Focus-QualificationControl $Control $window
    [RustyAmdNrQaNative]::SelectAll($window,$app.Id)
    foreach ($char in $Value.ToCharArray()) {
        if (-not $Control.Current.HasKeyboardFocus) { throw 'uia-focus-not-witnessed' }
        $vk=switch ($char) {
            {$_ -ceq '-'} { 189; break }
            {$_ -ceq '.'} { 190; break }
            default { [int]$_ }
        }
        [RustyAmdNrQaNative]::Press($window,$app.Id,[ushort]$vk)
    }
    $expected=[double]::Parse($Value,[Globalization.CultureInfo]::InvariantCulture)
    $null=Wait-QualificationState {
        param($hostControl,$expected)
        [RustyAmdNrQaNative]::Require($window,$app.Id)
        $hostControl.Current.HasKeyboardFocus -and [Math]::Abs((Get-TemporalNumber $hostControl)-$expected) -lt 0.00001
    } 'temporal-number-not-witnessed' 8 -QualificationProbeArgs @($Control,$expected)
}

function Get-TemporalPickerSpec {
    param([string] $Role,[string] $Case)
    if ($Case -cnotin @('reset','carry','cancel','collision')) { throw 'temporal-picker-scope' }
    switch -CaseSensitive ($Role) {
        'base' { return @{title='Choose the current base PFM'; leaf='temporal-base.pfm'} }
        'edited' { return @{title='Choose the current edited PFM'; leaf='temporal-edited.pfm'} }
        'geometry' { return @{title='Choose the current motion and depth PFM'; leaf='temporal-guide.pfm'} }
        'prior' { return @{title='Choose the previous motion and depth PFM'; leaf='temporal-prior-guide.pfm'} }
        'history' { return @{title='Choose the previous history PFM'; leaf='temporal-reset\history.pfm'} }
        'folder' { return @{title='Name a new temporal result folder (no overwrite)'; leaf=('temporal-'+$Case)} }
        default { throw 'temporal-picker-scope' }
    }
}

function Find-TemporalFolderEditor {
    param([System.Windows.Automation.AutomationElement] $Scope,[IntPtr] $Handle)
    # The incumbent finder already proves canonical SDK edit/combobox IDs.
    # A modern provider may expose only the custom folder-name label, so
    # admit that exact enclosing label in the same owned dialog (not ID 1001).
    $known=Find-QualificationFilenameEditor $Scope $Handle
    if ($null -ne $known) { return $known }
    if ($script:receipt.filePicker.state -ceq 'ambiguous') { throw 'native-filename-field-not-unique' }
    $filter=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Edit)
    $edits=$Scope.FindAll([System.Windows.Automation.TreeScope]::Descendants,$filter)
    if ($edits.Count -gt 64) { throw 'native-filename-scope-unbounded' }
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $exact=@(foreach ($edit in $edits) {
        $state=$edit.Current
        if (-not $state.IsEnabled -or -not $state.IsKeyboardFocusable -or $state.IsOffscreen -or $state.IsPassword -or
            -not (Test-QualificationWithinDialog $edit $Scope $walker)) { continue }
        $node=$edit; $labeled=$false
        for ($depth=0; $depth -lt 12 -and $null -ne $node -and -not $node.Equals($Scope); $depth++) {
            $candidate=$node.Current
            $label=$candidate.LabeledBy
            if (($candidate.ControlType -eq [System.Windows.Automation.ControlType]::ComboBox -and
                $candidate.Name -cin @('New folder name','New folder name:')) -or
                ($null -ne $label -and $label.Current.ControlType -eq [System.Windows.Automation.ControlType]::Text -and
                $label.Current.Name -cin @('New folder name','New folder name:') -and
                (Test-QualificationWithinDialog $label $Scope $walker))) {
                $labeled=$true; break
            }
            $node=$walker.GetParent($node)
        }
        $value=$null
        if ($labeled -and $edit.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value) -and
            -not $value.Current.IsReadOnly) { @{Editor=$edit;ValuePattern=$value} }
    })
    if ($exact.Count -gt 1) { throw 'native-filename-field-not-unique' }
    [RustyAmdNrQaNative]::Require($Handle,$app.Id)
    if ($exact.Count -eq 1) {
        $script:receipt.filePicker.state='labeled-folder-name'
        return $exact[0]
    }
    return $null
}

function Use-TemporalNativePicker {
    param([string] $Case,[string] $Role,[switch] $Dismiss)
    if ($Dismiss -and ($Case -cne 'cancel' -or $Role -cne 'history')) { throw 'temporal-picker-scope' }
    $script:step='temporal-'+$Case+'-'+$Role
    $spec=Get-TemporalPickerSpec $Role $Case
    $title=$spec.title
    $target=Join-Path $scratch $spec.leaf
    Assert-QualificationPlain $scratch $true
    if ($Role -ceq 'history') { Assert-QualificationPlain (Join-Path $scratch 'temporal-reset') $true }
    if ($Role -cne 'folder' -or $Case -ceq 'collision') { Assert-QualificationPlain $target $false }
    elseif (Test-Path -LiteralPath $target) { throw 'temporal-output-not-new' }
    $handle=Wait-QualificationState {
        param($wanted)
        $owned=[RustyAmdNrQaNative]::Dialog($window,$app.Id,$wanted)
        if ($owned -ne [IntPtr]::Zero) { return $owned }
    } 'native-file-dialog-not-witnessed' 18 -QualificationProbeArgs @($title)
    $scope=[System.Windows.Automation.AutomationElement]::FromHandle($handle)
    if ($null -eq $scope -or $scope.Current.ProcessId -ne $app.Id -or $scope.Current.Name -cne $title) {
        throw 'native-file-dialog-not-owned'
    }
    if ($Dismiss) {
        [RustyAmdNrQaNative]::Press($handle,$app.Id,27)
    } else {
        $resolved=Wait-QualificationState {
            param($d,$h,$expectedTitle,$folder)
            if ([RustyAmdNrQaNative]::Dialog($window,$app.Id,$expectedTitle) -ne $h) { throw 'native-file-dialog-not-owned' }
            if ($folder) { Find-TemporalFolderEditor $d $h }
            else { Find-QualificationFilenameEditor $d $h }
        } 'native-filename-field-unverified' 8 -QualificationProbeArgs @($scope,$handle,$title,($Role -ceq 'folder'))
        $edit=$resolved.Editor
        Focus-QualificationControl $edit $handle
        [RustyAmdNrQaNative]::SelectAll($handle,$app.Id)
        if (-not $edit.Current.HasKeyboardFocus) { throw 'uia-focus-not-witnessed' }
        [RustyAmdNrQaNative]::Type($handle,$app.Id,$target)
        $null=Wait-QualificationState {
            param($editor,$value,$exactPath,$owned)
            [RustyAmdNrQaNative]::Require($owned,$app.Id)
            $editor.Current.HasKeyboardFocus -and -not $value.Current.IsReadOnly -and $value.Current.Value -ceq $exactPath
        } 'native-filename-not-typed' 8 -QualificationProbeArgs @($edit,$resolved.ValuePattern,$target,$handle)
        $script:receipt.filePicker.typed=$true
        if (-not $edit.Current.HasKeyboardFocus -or [RustyAmdNrQaNative]::Dialog($window,$app.Id,$title) -ne $handle) {
            throw 'native-file-dialog-not-owned'
        }
        [RustyAmdNrQaNative]::Press($handle,$app.Id,13)
    }
    # A lost focus/prompt isn't acceptance. Require the exact HWND to close.
    $null=Wait-QualificationState {
        param($owned)
        -not [RustyAmdNrQaNative]::IsWindow($owned)
    } 'native-file-dialog-did-not-accept' 14 -QualificationProbeArgs @($handle)
    if (-not $Dismiss) { $script:receipt.filePicker.closed=$true }
    $script:temporalNativeDialogs++
}

function Start-TemporalQualificationImage {
    param([string] $Case,[string] $RecipeName,[string] $Cursor,[string] $Generation,[string] $SelectionHash)
    $script:step='temporal-'+$Case+'-open-stage'
    $image=$qualificationContract.image
    $ready=Wait-QualificationState { Find-QualificationInspector $RecipeName $image.use } 'verified-stage-not-usable'
    Enter-QualificationControl (Find-QualificationNamed $ready $image.use) $image.use
    $dialog=Wait-QualificationState { Find-QualificationScope $image.use $image.approve } 'image-review-unavailable'
    Assert-QualificationImageScope $dialog
    Set-TemporalSelect $dialog 'Operation' 'Stabilize correction across frames' 'temporal'
    $mode=Get-TemporalOpenedSelect $dialog 'Frame history'
    $depth=Get-TemporalOpenedSelect $dialog 'Depth convention'
    $alpha=Get-TemporalNumberControl $dialog 'History weight'
    $cap=Get-TemporalNumberControl $dialog 'Correction limit'
    $jitterX=Get-TemporalNumberControl $dialog 'Horizontal jitter (pixels)'
    $jitterY=Get-TemporalNumberControl $dialog 'Vertical jitter (pixels)'
    $device=Get-TemporalOpenedSelect $dialog $image.deviceLabel
    if ((Get-TemporalSelectName $mode) -cnotin @('Reset history','reset') -or
        (Get-TemporalSelectName $depth) -cnotin @('Normal depth','normal') -or
        (Get-TemporalSelectName $device) -cnotin @($image.warpLabel,'warp') -or
        [Math]::Abs((Get-TemporalNumber $alpha)-.65) -gt 0.00001 -or
        [Math]::Abs((Get-TemporalNumber $cap)-.25) -gt 0.00001 -or
        (Get-TemporalNumber $jitterX) -ne 0 -or (Get-TemporalNumber $jitterY) -ne 0) {
        throw 'temporal-defaults-not-witnessed'
    }
    $carry=$Case -cin @('carry','cancel')
    if ($carry) {
        Set-TemporalSelect $dialog 'Frame history' 'Carry forward' 'carry-forward'
        Set-TemporalSelect $dialog 'Depth convention' 'Reversed depth' 'reversed'
        Set-TemporalNumber $alpha '0.5'
        Set-TemporalNumber $cap '0'
        Set-TemporalNumber $jitterX '-0.5'
        Set-TemporalNumber $jitterY '0.25'
        $plan='Choose the current base, edited image, and motion/depth guide, plus the previous guide and previous history.pfm. Only matching history can contribute.'
    } else {
        $plan='Choose the current base, edited image, and motion/depth guide. The new folder contains the edited colour and zeroed history.'
    }
    if (-not (Confirm-QualificationExactText $dialog $plan) -or
        -not (Confirm-QualificationExactText $dialog 'The new folder must not already exist. Both colour.pfm and history.pfm are saved together.')) {
        throw 'temporal-mode-plan-not-witnessed'
    }
    $approve='Choose temporal files'
    $button=Find-QualificationNamed $dialog $approve ([System.Windows.Automation.ControlType]::Button)
    Assert-QualificationSelection $Cursor $Generation $SelectionHash
    Enter-QualificationControl $button $approve
    foreach ($role in @('base','edited','geometry')) { Use-TemporalNativePicker $Case $role }
    if ($carry) {
        Use-TemporalNativePicker $Case 'prior'
        Use-TemporalNativePicker $Case 'history' -Dismiss:($Case -ceq 'cancel')
    }
    if ($Case -cne 'cancel') { Use-TemporalNativePicker $Case 'folder' }
    $null=Wait-QualificationState {
        [RustyAmdNrQaNative]::GetForegroundWindow() -eq $window
    } 'installed-window-did-not-resume'
}

function Invoke-QualificationTemporal {
    param([string] $RecipeName,[string] $Cursor,[string] $Generation,[string] $SelectionHash)
    $script:step='temporal-prepare-synthetic-inputs'
    $script:temporalNativeDialogs=0
    if (-not [BitConverter]::IsLittleEndian) { throw 'pfm-fixture-platform' }
    $fixture=Get-TemporalFixture
    $inputHashes=@{}
    foreach ($entry in @(@('temporal-base.pfm','base'),@('temporal-edited.pfm','edited'),
                        @('temporal-guide.pfm','geometry'),@('temporal-prior-guide.pfm','geometry'))) {
        $path=Join-Path $scratch $entry[0]
        if (Test-Path -LiteralPath $path) { throw 'temporal-output-not-new' }
        Write-QualificationPfm $path $fixture[$entry[1]]
        $inputHashes[$path]=Get-QualificationHash $path
    }
    $observed=@{}
    foreach ($case in @('reset','carry')) {
        Start-TemporalQualificationImage $case $RecipeName $Cursor $Generation $SelectionHash
        $script:step='temporal-'+$case+'-validate-numeric-output'
        $result=Wait-QualificationState {
            Find-QualificationScope $qualificationContract.report.scope 'New temporal result folder saved'
        } 'temporal-pair-not-saved' 250
        $path=Join-Path $scratch ('temporal-'+$case)
        $detail='Saved 2 '+[char]0x00D7+' 2 colour.pfm and history.pfm using WARP software. '
        if ($case -ceq 'reset') { $detail+='No previous history was blended; history.pfm starts at zero.' }
        else { $detail+='Previous history was eligible where motion and depth matched.' }
        if (-not (Confirm-QualificationExactText $result $detail) -or
            -not (Find-QualificationNamed $result $path)) { throw 'temporal-warp-receipt-not-witnessed' }
        $observed[$case]=Confirm-TemporalPair $path (Get-TemporalExpectedSamples $fixture ($case -ceq 'carry'))
        Assert-QualificationSelection $Cursor $Generation $SelectionHash
        foreach ($leaf in @('colour.pfm','history.pfm')) {
            $file=Join-Path $path $leaf
            $inputHashes[$file]=Get-QualificationHash $file
        }
    }
    if ($observed.reset.colour.sha256 -ceq $observed.carry.colour.sha256 -or
        $observed.reset.history.sha256 -ceq $observed.carry.history.sha256) { throw 'temporal-carry-not-distinct' }

    Start-TemporalQualificationImage 'cancel' $RecipeName $Cursor $Generation $SelectionHash
    $script:step='temporal-cancel-verify-no-folder'
    $null=Wait-QualificationState {
        Find-QualificationScope $qualificationContract.report.scope 'Image operation canceled'
    } 'temporal-cancel-not-witnessed' 45
    if (Test-Path -LiteralPath (Join-Path $scratch 'temporal-cancel')) { throw 'temporal-cancel-not-witnessed' }

    # Save-style dialogs navigate into existing directories rather than
    # returning their names. An already occupied *file* at the authorized
    # new-folder pathname deterministically exercises the application's gate.
    $occupied=Join-Path $scratch 'temporal-collision'
    $stream=[IO.File]::Open($occupied,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try { $stream.WriteByte(42) } finally { $stream.Dispose() }
    $occupiedHash=Get-QualificationHash $occupied
    Start-TemporalQualificationImage 'collision' $RecipeName $Cursor $Generation $SelectionHash
    $script:step='temporal-collision-verify-unchanged'
    $report=Wait-QualificationState {
        Find-QualificationScope $qualificationContract.report.scope $qualificationContract.report.imageFailed
    } 'temporal-collision-not-witnessed' 80
    $message=$RecipeName+': Choose a new temporal result folder. Existing files and folders are never overwritten.'
    if (-not (Confirm-QualificationExactText $report $message) -or
        (Get-QualificationHash $occupied) -cne $occupiedHash) { throw 'temporal-collision-not-witnessed' }

    Assert-QualificationSelection $Cursor $Generation $SelectionHash
    foreach ($file in $inputHashes.Keys) {
        if ((Get-QualificationHash $file) -cne $inputHashes[$file]) { throw 'temporal-fixture-changed' }
    }
    if ($script:temporalNativeDialogs -ne 19) { throw 'temporal-picker-scope' }
    $observed.backend='warp'; $observed.nativeDialogs=$script:temporalNativeDialogs; $observed.inputAndPriorPairsUnchanged=$true
    $observed.cancelledInOwnedHistoryPicker=$true; $observed.existingFileRefusedUnchanged=$true
    return $observed
}
