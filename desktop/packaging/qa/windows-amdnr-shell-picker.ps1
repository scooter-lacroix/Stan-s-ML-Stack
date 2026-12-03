# QA only. Direct native accessibility patterns on one owned item dialog.
# No filename/address text, global keys, clipboard, app IPC or debugger.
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
            Enabled=$state.IsEnabled
            Owned=($state.ProcessId -eq $app.Id -and (Test-QualificationWithinDialog $node $Root $walker))
        }
    })
    $found=Resolve-QualificationShellMatch $observations $Names $Roles
    Assert-QualificationShellDialog $Dialog
    if ($null -ne $found) { return $found.Node }
    return $null
}

function Find-QualificationShellView($Dialog) {
    return Find-QualificationShellControl $Dialog $Dialog.Scope @('Items View','Folder View') @('ControlType.List','ControlType.DataGrid')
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

function Enter-QualificationScratchInShell {
    param($Dialog,[string] $Folder)
    $itemRoles=@('ControlType.ListItem','ControlType.DataItem')
    # Follow only this verified local path's components through the OS item
    # view. No ambient address navigation or hidden-file setting is changed.
    $drive=[IO.DriveInfo]::new([IO.Path]::GetPathRoot($Folder))
    if ($drive.DriveType -ne [IO.DriveType]::Fixed) { throw 'native-shell-fixture-invalid' }
    $driveTag=$drive.Name.TrimEnd('\')
    $driveLabels=@($driveTag,"Local Disk ($driveTag)")
    if (-not [string]::IsNullOrWhiteSpace($drive.VolumeLabel)) { $driveLabels+=($drive.VolumeLabel+" ($driveTag)") }
    $relative=$Folder.Substring($drive.Name.Length).Split('\')
    if ($relative.Count -lt 1 -or $relative.Count -gt 8) { throw 'native-shell-fixture-invalid' }
    $ancestor=$drive.Name
    foreach ($segment in $relative) {
        if ($segment -cnotmatch '\A[A-Za-z0-9._ -]{1,90}\z' -or $segment -cin @('.','..')) {
            throw 'native-shell-fixture-invalid'
        }
        $ancestor=Join-Path $ancestor $segment
        Assert-QualificationPlain $ancestor $true
        if ((Get-Item -LiteralPath $ancestor -Force).Attributes -band [IO.FileAttributes]::Hidden) {
            throw 'native-shell-fixture-invalid'
        }
    }
    if ($ancestor -cne $Folder) { throw 'native-shell-fixture-invalid' }

    $script:receipt.filePicker.navigation='this-pc'
    $nav=Find-QualificationShellControl $Dialog $Dialog.Scope @('This PC') @('ControlType.TreeItem')
    if ($null -eq $nav -or $nav.Current.IsOffscreen) { throw 'native-shell-navigation-unavailable' }
    $treeSelection=$null
    if ($nav.TryGetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern,[ref]$treeSelection)) {
        # The exact native Navigation Tree's This PC can expose Select but
        # no Invoke. Confirm selection before looking in the owned item pane.
        Assert-QualificationShellDialog $Dialog
        $treeSelection.Select()
        if (-not $treeSelection.Current.IsSelected) { throw 'native-shell-navigation-unavailable' }
    } else {
        Invoke-QualificationShellControl $Dialog $nav
    }
    $script:receipt.filePicker.navigation='fixed-drive'
    $root=Wait-QualificationState {
        param($owned,$labels,$roles)
        Find-QualificationShellControl $owned (Find-QualificationShellView $owned) $labels $roles
    } 'native-shell-navigation-unavailable' 5 -QualificationProbeArgs @($Dialog,$driveLabels,$itemRoles)
    Invoke-QualificationShellControl $Dialog $root
    $script:receipt.filePicker.navigation='fixture-directory'
    foreach ($segment in $relative) {
        $folderItem=Wait-QualificationState {
            param($owned,$part,$roles)
            Find-QualificationShellControl $owned (Find-QualificationShellView $owned) @($part) $roles
        } 'native-shell-navigation-unavailable' 5 -QualificationProbeArgs @($Dialog,$segment,$itemRoles)
        Invoke-QualificationShellControl $Dialog $folderItem
        $script:receipt.filePicker.traversed++
    }
}

function Use-QualificationShellPicker {
    param([string] $Title,[string] $Path,[string] $Marker,[object] $PickerContract,[string] $CollisionSource='')
    if ($Title -cnotin @($PickerContract.reference,$PickerContract.denoised,$PickerContract.output)) {
        throw 'native-shell-fixture-invalid'
    }
    $leaf=Get-QualificationShellFixturePath $Path $scratch
    $markerLeaf=Get-QualificationShellFixturePath $Marker $scratch
    Assert-QualificationPlain $scratch $true
    Assert-QualificationPlain $Marker $false
    $save=$Title -ceq $PickerContract.output
    if ($leaf -ceq $markerLeaf -or ($save -and $leaf -cne $PickerContract.outputLeaf)) {
        throw 'native-shell-fixture-invalid'
    }
    if ($save) {
        if (Test-Path -LiteralPath $Path) { throw 'fixture-output-not-new' }
        if ($CollisionSource) {
            $collisionLeaf=Get-QualificationShellFixturePath $CollisionSource $scratch
            if ($collisionLeaf -cne 'computed-original.pfm') { throw 'native-shell-fixture-invalid' }
            Assert-QualificationPlain $CollisionSource $false
        }
    } else {
        if ($CollisionSource) { throw 'native-shell-fixture-invalid' }
        Assert-QualificationPlain $Path $false
    }
    $script:receipt.filePicker=[ordered]@{
        state='owned-shell-pending'; navigation='not-started'; traversed=0; folderWitness=$false; selectedItem=$false
        namedActionInvoked=$false; collisionSeeded=$false; typed=$false; closed=$false
    }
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
    $roles=@('ControlType.ListItem','ControlType.DataItem')
    if (-not $save) { Enter-QualificationScratchInShell $dialog $scratch }
    # The unguessable fixture marker and output bytes attest the selected
    # folder. Save must already be there: never relocate a default in QA.
    $names=Get-QualificationFileLeafNames $markerLeaf
    $null=Wait-QualificationState {
        param($owned,$markerNames,$itemRoles)
        Find-QualificationShellControl $owned (Find-QualificationShellView $owned) $markerNames $itemRoles
    } 'native-shell-folder-unverified' 5 -QualificationProbeArgs @($dialog,$names,$roles)
    $script:receipt.filePicker.folderWitness=$true
    $script:receipt.filePicker.navigation='fixture-witnessed'
    if (-not $save) {
        $names=Get-QualificationFileLeafNames $leaf
        $item=Wait-QualificationState {
            param($owned,$fileNames,$itemRoles)
            Find-QualificationShellControl $owned (Find-QualificationShellView $owned) $fileNames $itemRoles
        } 'native-shell-item-unverified' 5 -QualificationProbeArgs @($dialog,$names,$roles)
        $selection=$null
        if ($item.Current.IsOffscreen -or -not $item.TryGetCurrentPattern(
            [System.Windows.Automation.SelectionItemPattern]::Pattern,[ref]$selection)) {
            throw 'native-shell-item-unverified'
        }
        $container=$selection.Current.SelectionContainer
        $view=Find-QualificationShellView $dialog
        $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
        if ($null -eq $container -or $null -eq $view -or $container.Current.ProcessId -ne $app.Id -or
            -not (Test-QualificationWithinDialog $container $view $walker)) {
            throw 'native-shell-item-unverified'
        }
        Assert-QualificationShellDialog $dialog
        $selection.Select()
        Assert-QualificationShellDialog $dialog
        if (-not $selection.Current.IsSelected) { throw 'native-shell-item-unverified' }
        $script:receipt.filePicker.selectedItem=$true
    }
    $label=if ($save) {$PickerContract.saveButton} else {$PickerContract.openButton}
    $action=Wait-QualificationState {
        param($owned,$label)
        Find-QualificationShellControl $owned $owned.Scope @($label) @('ControlType.Button')
    } 'native-shell-action-unverified' 5 -QualificationProbeArgs @($dialog,$label)
    if (-not $save -and (-not $selection.Current.IsSelected -or $item.Current.IsOffscreen)) {
        throw 'native-shell-item-unverified'
    }
    if ($save -and $CollisionSource) {
        Assert-QualificationShellDialog $dialog
        Assert-QualificationPlain $scratch $true
        # Seed a genuine late collision in our fixture. Copy is no-replace.
        [IO.File]::Copy($CollisionSource,$Path,$false)
        $script:receipt.filePicker.collisionSeeded=$true
    }
    Invoke-QualificationShellControl $dialog $action
    $script:receipt.filePicker.namedActionInvoked=$true
    $null=Wait-QualificationState {
        param($ownedHandle)
        [RustyAmdNrQaNative]::HasClosed($ownedHandle)
    } 'native-file-dialog-did-not-accept' 12 -QualificationProbeArgs @($handle)
    $script:receipt.filePicker.closed=$true
    $script:receipt.filePicker.state=if ($save) {'owned-shell-save-accepted'} else {'owned-shell-pfm-selected'}
}
