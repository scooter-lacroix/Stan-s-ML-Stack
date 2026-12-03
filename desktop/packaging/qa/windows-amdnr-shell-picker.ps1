# QA only. Direct native accessibility patterns on one owned item dialog.
# A verified synthetic input may be assigned to the stock filename edit via
# UIA ValuePattern. No keys, address editor, clipboard, app IPC or debugger.
function Resolve-QualificationShellMatch {
    param([object[]] $Candidates,[string[]] $Names,[string[]] $Roles)
    $exact=@($Candidates | Where-Object {
        $_.Owned -and $_.Enabled -and $_.Name -cin $Names -and $_.Role -cin $Roles
    })
    if ($exact.Count -gt 1) { throw 'native-shell-control-ambiguous' }
    if ($exact.Count -eq 1) { return $exact[0] }
    return $null
}

function Get-QualificationFileLeafNames([string] $Leaf) {
    if ($Leaf -cnotmatch '\A[A-Za-z0-9-]{1,90}\.pfm\z') { throw 'native-shell-fixture-invalid' }
    # The shell may hide known extensions. Neither form is fuzzy.
    return @($Leaf,$Leaf.Substring(0,$Leaf.Length-4))
}

function Assert-QualificationShellDialog($Dialog) {
    if ([RustyAmdNrQaNative]::Dialog($window,$app.Id,$Dialog.Title) -ne $Dialog.Handle) {
        throw 'native-file-dialog-not-owned'
    }
}

function Find-QualificationShellControl {
    param($Dialog,[System.Windows.Automation.AutomationElement] $Root,[string[]] $Names,[string[]] $Roles)
    if ($null -eq $Root) { return $null }
    Assert-QualificationShellDialog $Dialog
    $clauses=@(foreach ($label in $Names) {
        [System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::NameProperty,$label)
    })
    $match=if ($clauses.Count -eq 1) {$clauses[0]} else {
        [System.Windows.Automation.OrCondition]::new([System.Windows.Automation.Condition[]]$clauses)
    }
    $nodes=$Root.FindAll([System.Windows.Automation.TreeScope]::Descendants,$match)
    if ($nodes.Count -gt 32) { throw 'native-shell-scope-unbounded' }
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $observations=@(foreach ($node in $nodes) {
        $state=$node.Current
        @{
            Node=$node; Name=$state.Name; Role=$state.ControlType.ProgrammaticName
            Enabled=($state.IsEnabled -and -not $state.IsOffscreen)
            Owned=($state.ProcessId -eq $app.Id -and (Test-QualificationWithinDialog $node $Root $walker))
        }
    })
    $found=Resolve-QualificationShellMatch $observations $Names $Roles
    Assert-QualificationShellDialog $Dialog
    if ($null -ne $found) { return $found.Node }
    return $null
}

function Find-QualificationShellFolderMarker($Dialog,[string] $Leaf) {
    $names=Get-QualificationFileLeafNames $Leaf
    # Do not require the system's pane name to be English or depend on This PC.
    # The unpredictable fixture leaf itself and native list ancestry identify it.
    $marker=Find-QualificationShellControl $Dialog $Dialog.Scope $names @('ControlType.ListItem','ControlType.DataItem')
    if ($null -eq $marker) { return $null }
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $peer=$walker.GetParent($marker)
    for ($depth=0; $depth -lt 12 -and $null -ne $peer -and -not $peer.Equals($Dialog.Scope); $depth++) {
        $state=$peer.Current
        if ($state.ProcessId -eq $app.Id -and -not $state.IsOffscreen -and
            $state.ControlType.ProgrammaticName -cin @('ControlType.List','ControlType.DataGrid')) { return $marker }
        $peer=$walker.GetParent($peer)
    }
    return $null
}

function Resolve-QualificationShellFilename {
    param([object[]] $Candidates)
    $exact=@($Candidates | Where-Object { $_.AutomationId -ceq '1148' })
    $edits=@($exact | Where-Object { $_.Role -ceq 'ControlType.Edit' })
    $eligible=@($edits | Where-Object {
        $_.Owned -and $_.Enabled -and $_.OnScreen -and -not $_.Password
    })
    $writable=@($eligible | Where-Object { $_.Writable })
    $outline=@{idMatches=$exact.Count; editRoleMatches=$edits.Count; ownedVisibleEdits=$eligible.Count;
        writableMatches=$writable.Count}
    # An equally plausible read-only edit must not resolve an ambiguous ID.
    $candidate=if ($edits.Count -eq 1 -and $writable.Count -eq 1) {$writable[0]} else {$null}
    return @{candidate=$candidate; outline=$outline; ambiguous=($edits.Count -gt 1)}
}

function Find-QualificationShellFilename($Dialog) {
    Assert-QualificationShellDialog $Dialog
    # Microsoft's WinApp UIA guide documents AutomationId 1148 for the file
    # item dialog's filename text field; require its actual Edit role and an
    # editable ValuePattern in THIS dialog, never just a unique generic Edit.
    $id=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::AutomationIdProperty,'1148')
    $nodes=$Dialog.Scope.FindAll([System.Windows.Automation.TreeScope]::Descendants,$id)
    if ($nodes.Count -gt 16) { throw 'native-shell-scope-unbounded' }
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $observations=@(foreach ($node in $nodes) {
        $state=$node.Current
        $owned=$state.ProcessId -eq $app.Id -and (Test-QualificationWithinDialog $node $Dialog.Scope $walker)
        $value=$null
        $writable=$owned -and $state.AutomationId -ceq '1148' -and
            $state.ControlType -eq [System.Windows.Automation.ControlType]::Edit -and
            $state.IsEnabled -and -not $state.IsOffscreen -and -not $state.IsPassword -and
            $node.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value) -and
            -not $value.Current.IsReadOnly
        @{
            AutomationId=$state.AutomationId; Role=$state.ControlType.ProgrammaticName; Owned=$owned
            Enabled=$state.IsEnabled; OnScreen=(-not $state.IsOffscreen); Password=$state.IsPassword
            Writable=$writable; Value=$value
        }
    })
    $resolved=Resolve-QualificationShellFilename $observations
    $script:receipt.filePicker.filenameProvider=$resolved.outline
    Assert-QualificationShellDialog $Dialog
    if ($resolved.ambiguous) { throw 'native-filename-field-not-unique' }
    if ($null -ne $resolved.candidate) { return $resolved.candidate.Value }
    return $null
}

function Read-QualificationShellEditOutline($Dialog) {
    Assert-QualificationShellDialog $Dialog
    $edit=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,
        [System.Windows.Automation.ControlType]::Edit)
    $nodes=$Dialog.Scope.FindAll([System.Windows.Automation.TreeScope]::Descendants,$edit)
    $counts=@{bounded=($nodes.Count -le 32); editRoles=[Math]::Min($nodes.Count,32);
        ownedVisible=0; documentedId=0; classicId=0; genericId=0; emptyId=0; otherId=0}
    if (-not $counts.bounded) { return $counts }
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    foreach ($node in $nodes) {
        $state=$node.Current
        if ($state.ProcessId -ne $app.Id -or $state.IsOffscreen -or $state.IsPassword -or
            -not (Test-QualificationWithinDialog $node $Dialog.Scope $walker)) { continue }
        $counts.ownedVisible++
        switch -CaseSensitive -Exact ($state.AutomationId) {
            '1148' { $counts.documentedId++ }
            '1152' { $counts.classicId++ }
            '1001' { $counts.genericId++ }
            ''     { $counts.emptyId++ }
            default { $counts.otherId++ }
        }
    }
    Assert-QualificationShellDialog $Dialog
    return $counts
}

function Test-QualificationShellSaveDefault([string] $Value,[string] $ExpectedLeaf,[string] $ExpectedPath) {
    return $Value -ceq $ExpectedLeaf -or $Value -ceq $ExpectedPath
}

function Invoke-QualificationShellControl {
    param($Dialog,[System.Windows.Automation.AutomationElement] $Node)
    Assert-QualificationShellDialog $Dialog
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    if ($null -eq $Node -or -not $Node.Current.IsEnabled -or $Node.Current.IsOffscreen -or
        $Node.Current.ProcessId -ne $app.Id -or -not (Test-QualificationWithinDialog $Node $Dialog.Scope $walker)) {
        throw 'native-shell-action-unverified'
    }
    $invoke=$null
    if (-not $Node.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern,[ref]$invoke)) {
        throw 'native-shell-action-unverified'
    }
    Assert-QualificationShellDialog $Dialog
    $invoke.Invoke()
}

function Get-QualificationShellFixturePath {
    param([string] $Path,[string] $Base)
    if ($Path -cnotmatch '\A[A-Z]:\\[^\r\n]+\z' -or $Base -cnotmatch '\A[A-Z]:\\[^\r\n]+\z' -or
        $Path.Length -gt 230 -or $Base.Length -gt 220) { throw 'native-shell-fixture-invalid' }
    if ([IO.Path]::GetFullPath($Path) -cne $Path -or [IO.Path]::GetFullPath($Base) -cne $Base -or
        [IO.Path]::GetDirectoryName($Path) -cne $Base) { throw 'native-shell-fixture-invalid' }
    return [IO.Path]::GetFileName($Path)
}

function Get-QualificationShellFixtureHash([string] $Path) {
    $null=Get-QualificationShellFixturePath $Path $scratch
    $folder=$scratch
    for ($depth=0; $null -ne $folder; $depth++) {
        if ($depth -ge 12) { throw 'native-shell-fixture-invalid' }
        Assert-QualificationPlain $folder $true
        $folder=[IO.Path]::GetDirectoryName($folder)
    }
    Assert-QualificationPlain $Path $false
    # Every known synthetic 2x2 RGB PFM is short. Bound reads even if the
    # fixture has been unexpectedly replaced.
    $length=(Get-Item -LiteralPath $Path -Force).Length
    if ($length -lt 48 -or $length -gt 128) { throw 'native-shell-fixture-invalid' }
    return Get-QualificationHash $Path
}

function Assert-QualificationShellFixture {
    param([string] $Path,[string] $ExpectedHash)
    if ($ExpectedHash -cnotmatch '\A[a-f0-9]{64}\z' -or
        (Get-QualificationShellFixtureHash $Path) -cne $ExpectedHash) { throw 'native-shell-fixture-invalid' }
}

function Use-QualificationShellPicker {
    param([string] $Title,[string] $Path,[string] $Marker,[object] $PickerContract,
        [string] $FixtureHash='', [string] $MarkerHash='', [switch] $SeedCollision)
    if ($Title -cnotin @($PickerContract.reference,$PickerContract.denoised,$PickerContract.output)) {
        throw 'native-shell-fixture-invalid'
    }
    $leaf=Get-QualificationShellFixturePath $Path $scratch
    $markerLeaf=Get-QualificationShellFixturePath $Marker $scratch
    $save=$Title -ceq $PickerContract.output
    $script:receipt.filePicker=[ordered]@{
        state='owned-dialog-pending'; filenameProvider=$null; editOutline=$null; fixtureAdmitted=$false
        folderWitness=$false; filenameValueSet=$false; filenameReadBack=$false; saveDefaultMatched=$false
        namedActionInvoked=$false; collisionSeeded=$false; collisionSentinelVerified=$false; typed=$false; closed=$false
    }
    if ($markerLeaf -cne "witness-$scenario.pfm") { throw 'native-shell-fixture-invalid' }
    Assert-QualificationShellFixture $Marker $MarkerHash
    if ($save) {
        if ($leaf -cne $PickerContract.outputLeaf) { throw 'native-shell-fixture-invalid' }
        if (Test-Path -LiteralPath $Path) { throw 'fixture-output-not-new' }
    } else {
        $expectedLeaf=if ($Title -ceq $PickerContract.reference) {"reference-$scenario.pfm"} else {"denoised-$scenario.pfm"}
        if ($leaf -cne $expectedLeaf -or $SeedCollision) { throw 'native-shell-fixture-invalid' }
        Assert-QualificationShellFixture $Path $FixtureHash
    }
    $script:receipt.filePicker.fixtureAdmitted=$true
    $handle=Wait-QualificationState {
        param($wanted)
        $found=[RustyAmdNrQaNative]::Dialog($window,$app.Id,$wanted)
        if ($found -ne [IntPtr]::Zero) { $found }
    } 'native-file-dialog-not-witnessed' 18 -QualificationProbeArgs @($Title)
    $scope=[System.Windows.Automation.AutomationElement]::FromHandle($handle)
    if ($null -eq $scope -or $scope.Current.ProcessId -ne $app.Id -or $scope.Current.Name -cne $Title) {
        throw 'native-file-dialog-not-owned'
    }
    $dialog=@{Scope=$scope;Handle=$handle;Title=$Title}
    try {
        $value=Wait-QualificationState {
            param($owned)
            Find-QualificationShellFilename $owned
        } 'native-filename-field-unverified' 5 -QualificationProbeArgs @($dialog)
    } catch {
        if ($_.Exception.Message -cin @('native-filename-field-unverified','native-filename-field-not-unique')) {
            # The diagnostic is read-only and best effort. Keep the original
            # fail-closed verdict if the provider vanishes before the outline.
            try { $script:receipt.filePicker.editOutline=Read-QualificationShellEditOutline $dialog } catch {}
        }
        throw
    }
    if ($save) {
        if (-not (Test-QualificationShellSaveDefault $value.Current.Value $leaf $Path)) {
            throw 'native-shell-save-default-unverified'
        }
        $script:receipt.filePicker.saveDefaultMatched=$true
        # For Save, prove the actual dialog already shows the private expected
        # folder. Reading the filename alone does not attest its directory.
        $null=Wait-QualificationState {
            param($owned,$markerName)
            Find-QualificationShellFolderMarker $owned $markerName
        } 'native-shell-folder-unverified' 5 -QualificationProbeArgs @($dialog,$markerLeaf)
        $script:receipt.filePicker.folderWitness=$true
    } else {
        Assert-QualificationShellFixture $Path $FixtureHash
        Assert-QualificationShellDialog $dialog
        $value.SetValue($Path)
        $script:receipt.filePicker.filenameValueSet=$true
        Assert-QualificationShellDialog $dialog
        if ($value.Current.Value -cne $Path) { throw 'native-shell-filename-readback-unverified' }
        $script:receipt.filePicker.filenameReadBack=$true
    }

    $label=if ($save) {$PickerContract.saveButton} else {$PickerContract.openButton}
    $action=Wait-QualificationState {
        param($owned,$label)
        Find-QualificationShellControl $owned $owned.Scope @($label) @('ControlType.Button')
    } 'native-shell-action-unverified' 5 -QualificationProbeArgs @($dialog,$label)
    $value=Find-QualificationShellFilename $dialog
    if ($null -eq $value) { throw 'native-filename-field-unverified' }
    if ($save) {
        if (-not (Test-QualificationShellSaveDefault $value.Current.Value $leaf $Path)) {
            throw 'native-shell-save-default-unverified'
        }
        if ($null -eq (Find-QualificationShellFolderMarker $dialog $markerLeaf)) { throw 'native-shell-folder-unverified' }
        if ($SeedCollision) {
            Assert-QualificationShellFixture $Marker $MarkerHash
            Assert-QualificationShellDialog $dialog
            # The owned marker is a different valid PFM, never the output
            # from the earlier run. Use no-replace while this modal is open.
            [IO.File]::Copy($Marker,$Path,$false)
            $script:receipt.filePicker.collisionSeeded=$true
            Assert-QualificationShellFixture $Path $MarkerHash
            $script:receipt.filePicker.collisionSentinelVerified=$true
        }
    } else {
        Assert-QualificationShellFixture $Path $FixtureHash
        if ($value.Current.Value -cne $Path) { throw 'native-shell-filename-readback-unverified' }
    }
    Invoke-QualificationShellControl $dialog $action
    $script:receipt.filePicker.namedActionInvoked=$true
    $null=Wait-QualificationState {
        param($ownedHandle)
        [RustyAmdNrQaNative]::HasClosed($ownedHandle)
    } 'native-file-dialog-did-not-accept' 12 -QualificationProbeArgs @($handle)
    $script:receipt.filePicker.closed=$true
    $script:receipt.filePicker.state=if ($save) {'owned-shell-save-accepted'} else {'owned-filename-value-and-open'}
}
