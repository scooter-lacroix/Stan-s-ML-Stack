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
    param([object[]] $Anchors,[object[]] $Edits,[int] $LabelCount,[bool] $Save)
    $typed=@($Anchors | Where-Object { $_.Role -cin @('ControlType.Edit','ControlType.ComboBox') })
    $named=@($typed | Where-Object { $_.OwnedVisible -and $_.ExactLabel })
    $linked=@($Edits | Where-Object { $_.RecordedRelationship })
    $readable=@($linked | Where-Object { $_.OwnedVisible -and $null -ne $_.Value })
    $writable=@($readable | Where-Object { -not $_.ReadOnly })
    $usable=@(if ($Save) { $readable } else { $writable })
    $outline=@{
        idMatches=$Anchors.Count
        idEditRoles=@($typed | Where-Object { $_.Role -ceq 'ControlType.Edit' }).Count
        idComboRoles=@($typed | Where-Object { $_.Role -ceq 'ControlType.ComboBox' }).Count
        idOtherRoles=($Anchors.Count-$typed.Count)
        exactVisibleLabels=$LabelCount
        labelledOwnedAnchors=$named.Count
        linkedEdits=$linked.Count
        readableMatches=$readable.Count
        writableMatches=$writable.Count
    }
    # Provider duplicates or a second equally plausible embedded edit are not
    # resolved by visibility, writability, ID aliases, or a first match.
    $ambiguous=$typed.Count -gt 1 -or $LabelCount -gt 1 -or $linked.Count -gt 1
    $candidate=if (-not $ambiguous -and $named.Count -eq 1 -and $usable.Count -eq 1) { $usable[0] }
    return @{candidate=$candidate;outline=$outline;ambiguous=$ambiguous}
}

function Test-QualificationShellNode($Node,$Root,$Walker) {
    if ($null -eq $Node) { return $false }
    $state=$Node.Current
    return ($state.ProcessId -eq $app.Id -and $state.IsEnabled -and -not $state.IsOffscreen -and -not $state.IsPassword -and
        (Test-QualificationWithinDialog $Node $Root $Walker))
}

function Find-QualificationShellFilename($Dialog,[bool] $Save) {
    Assert-QualificationShellDialog $Dialog
    # dlgs.h maps 1148 to the traditional filename combo ID (cmb13), not to
    # an Edit role. A Common Item Dialog's actual provider decides the shape.
    # The UIA control-view relationship must identify the combo's unique edit;
    # raw view also has to place that same object inside the exact combo.
    $element=[System.Windows.Automation.AutomationElement]
    $types=[System.Windows.Automation.ControlType]
    $condition=[System.Windows.Automation.PropertyCondition]
    $desc=[System.Windows.Automation.TreeScope]::Descendants
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $controls=[System.Windows.Automation.TreeWalker]::ControlViewWalker
    $id=$condition::new($element::AutomationIdProperty,'1148')
    $role=$condition::new($element::ControlTypeProperty,$types::Edit)
    $names=@('PFM filename:','PFM filename')
    $nodes=$Dialog.Scope.FindAll($desc,$id)
    if ($nodes.Count -gt 16) { throw 'native-shell-scope-unbounded' }
    $labelMatches=@(foreach ($name in $names) {
        $matches=$Dialog.Scope.FindAll($desc,$condition::new($element::NameProperty,$name))
        if ($matches.Count -gt 16) { throw 'native-shell-scope-unbounded' }
        foreach ($label in $matches) {
            if ($label.Current.Name -ceq $name -and $label.Current.ControlType -eq $types::Text -and
                (Test-QualificationShellNode $label $Dialog.Scope $walker)) { $label }
        }
    })
    $anchors=@(foreach ($node in $nodes) {
        $state=$node.Current
        $owned=(Test-QualificationShellNode $node $Dialog.Scope $walker)
        $exact=$false
        if ($owned -and $state.AutomationId -ceq '1148' -and $state.ControlType -in @($types::Edit,$types::ComboBox)) {
            $exact=$state.Name -cin $names
            $label=$state.LabeledBy
            if ($null -ne $label) {
                $exact=($labelMatches.Count -eq 1 -and $label.Equals($labelMatches[0]) -and
                    ($exact -or [string]::IsNullOrEmpty($state.Name)))
            }
        }
        @{Node=$node;Role=$state.ControlType.ProgrammaticName;OwnedVisible=$owned;ExactLabel=$exact}
    })
    $edits=@(foreach ($anchor in $anchors) {
        if (-not $anchor.OwnedVisible -or -not $anchor.ExactLabel) { continue }
        $node=$anchor.Node
        $direct=$anchor.Role -ceq 'ControlType.Edit'
        $children=if ($direct) { @($node) } else { @($node.FindAll($desc,$role)) }
        if (@($children).Count -gt 16) { throw 'native-shell-scope-unbounded' }
        foreach ($child in $children) {
            $parent=if (-not $direct) { $controls.GetParent($child) }
            $linked=$child.Current.ControlType -eq $types::Edit -and
                ($direct -or ($null -ne $parent -and $parent.Equals($node) -and
                    (Test-QualificationWithinDialog $child $node $walker)))
            $owned=(Test-QualificationShellNode $child $Dialog.Scope $walker)
            $value=$null
            if ($linked -and $owned) {
                $null=$child.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value)
            }
            @{Node=$child;Anchor=$node;RecordedRelationship=$linked;OwnedVisible=$owned;Value=$value;
                ReadOnly=($null -eq $value -or $value.Current.IsReadOnly)}
        }
    })
    $result=Resolve-QualificationShellFilename $anchors $edits $labelMatches.Count $Save
    $script:receipt.filePicker.filenameProvider=$result.outline
    Assert-QualificationShellDialog $Dialog
    if ($result.ambiguous) { throw 'native-filename-field-not-unique' }
    if ($null -ne $result.candidate) { return $result.candidate }
    return $null
}

function Confirm-QualificationShellFilename($Dialog,$Previous,[bool] $Save) {
    $current=Find-QualificationShellFilename $Dialog $Save
    if ($null -eq $current -or -not $current.Node.Equals($Previous.Node) -or
        -not $current.Anchor.Equals($Previous.Anchor)) { throw 'native-filename-field-unverified' }
    return $current.Value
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
    param($Dialog,[System.Windows.Automation.AutomationElement] $Node,[string] $ExpectedLabel)
    if ($ExpectedLabel -cnotin @('Open selected PFM','Save new PFM')) { throw 'native-shell-action-unverified' }
    Assert-QualificationShellDialog $Dialog
    # A Save collision is deliberately seeded after locating the button.
    # A stale proxy, renamed action or newly competing button is not the
    # same exact reviewed affordance, even if it is still in the dialog.
    $current=Find-QualificationShellControl $Dialog $Dialog.Scope @($ExpectedLabel) @('ControlType.Button')
    if ($null -eq $Node -or $null -eq $current -or -not $current.Equals($Node)) {
        throw 'native-shell-action-unverified'
    }
    $invoke=$null
    if (-not $current.TryGetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern,[ref]$invoke)) {
        throw 'native-shell-action-unverified'
    }
    Assert-QualificationShellDialog $Dialog
    $state=$current.Current
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    if ($state.Name -cne $ExpectedLabel -or $state.ControlType -ne [System.Windows.Automation.ControlType]::Button -or
        -not $state.IsEnabled -or $state.IsOffscreen -or $state.ProcessId -ne $app.Id -or
        -not (Test-QualificationWithinDialog $current $Dialog.Scope $walker)) {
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
        $filename=Wait-QualificationState {
            param($owned,$isSave)
            Find-QualificationShellFilename $owned $isSave
        } 'native-filename-field-unverified' 5 -QualificationProbeArgs @($dialog,$save)
    } catch {
        if ($_.Exception.Message -cin @('native-filename-field-unverified','native-filename-field-not-unique')) {
            # The diagnostic is read-only and best effort. Keep the original
            # fail-closed verdict if the provider vanishes before the outline.
            try { $script:receipt.filePicker.editOutline=Read-QualificationShellEditOutline $dialog } catch {}
        }
        throw
    }
    if ($save) {
        $value=Confirm-QualificationShellFilename $dialog $filename $true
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
        $value=Confirm-QualificationShellFilename $dialog $filename $false
        Assert-QualificationShellDialog $dialog
        $value.SetValue($Path)
        $script:receipt.filePicker.filenameValueSet=$true
        $value=Confirm-QualificationShellFilename $dialog $filename $false
        if ($value.Current.Value -cne $Path) { throw 'native-shell-filename-readback-unverified' }
        $script:receipt.filePicker.filenameReadBack=$true
    }

    $label=if ($save) {$PickerContract.saveButton} else {$PickerContract.openButton}
    $action=Wait-QualificationState {
        param($owned,$label)
        Find-QualificationShellControl $owned $owned.Scope @($label) @('ControlType.Button')
    } 'native-shell-action-unverified' 5 -QualificationProbeArgs @($dialog,$label)
    $value=Confirm-QualificationShellFilename $dialog $filename $save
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
    Invoke-QualificationShellControl $dialog $action $label
    $script:receipt.filePicker.namedActionInvoked=$true
    $null=Wait-QualificationState {
        param($ownedHandle)
        [RustyAmdNrQaNative]::HasClosed($ownedHandle)
    } 'native-file-dialog-did-not-accept' 12 -QualificationProbeArgs @($handle)
    $script:receipt.filePicker.closed=$true
    $script:receipt.filePicker.state=if ($save) {'owned-shell-save-accepted'} else {'owned-filename-value-and-open'}
}
