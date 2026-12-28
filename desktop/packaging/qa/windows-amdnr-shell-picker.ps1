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

# Diagnostic only: counts from the exact, already bounded and owned-visible
# observations. Never retain provider names, automation IDs, values or handles.
function Get-QualificationSaveTypeOutline {
    param([object[]] $Candidates,[string[]] $Names)
    $exact=@($Candidates | Where-Object { $_.Owned -and $_.Enabled -and $_.Name -cin $Names })
    $text=@($exact | Where-Object { $_.Role -ceq 'ControlType.Text' }).Count
    $combo=@($exact | Where-Object { $_.Role -ceq 'ControlType.ComboBox' }).Count
    $pane=@($exact | Where-Object { $_.Role -ceq 'ControlType.Pane' }).Count
    return @{textRoles=$text; comboRoles=$combo; paneRoles=$pane; otherRoles=($exact.Count-$text-$combo-$pane)}
}

function Find-QualificationShellControl {
    param($Dialog,[System.Windows.Automation.AutomationElement] $Root,[string[]] $Names,[string[]] $Roles,[switch] $SaveTypeOutline)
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
    # This uses the same bounded observations as the existing unique selector.
    if ($SaveTypeOutline) { $script:receipt.filePicker.saveTypeOutline=Get-QualificationSaveTypeOutline $observations $Names }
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


# Native alternate is only for the observed *absent* typed provider, never
# for an ambiguous or partly proved UIA selector.
function Test-QualificationCanonicalPickerEligibility($Outline) {
    return ($null -ne $Outline -and $Outline.idMatches -gt 0 -and
        $Outline.idOtherRoles -eq $Outline.idMatches -and
        $Outline.idEditRoles -eq 0 -and $Outline.idComboRoles -eq 0 -and
        $Outline.exactVisibleLabels -eq 0 -and $Outline.labelledOwnedAnchors -eq 0 -and
        $Outline.linkedEdits -eq 0 -and $Outline.readableMatches -eq 0 -and $Outline.writableMatches -eq 0)
}

function Find-QualificationCanonicalPicker($Dialog,[bool] $Save) {
    if ($null -ne (Find-QualificationShellFilename $Dialog $Save) -or
        -not (Test-QualificationCanonicalPickerEligibility $script:receipt.filePicker.filenameProvider)) { return $null }
    Assert-QualificationShellDialog $Dialog
    $proof=[RustyAmdNrQaNative]::ResolveCanonicalPicker($window,$Dialog.Handle,$app.Id,$Dialog.Title,$Save)
    if ($null -ne $proof) { return ,$proof }
    return $null
}

function Confirm-QualificationCanonicalPicker($Dialog,[IntPtr[]] $Previous,[bool] $Save) {
    $current=Find-QualificationCanonicalPicker $Dialog $Save
    if (-not [RustyAmdNrQaNative]::PickerSameProof($current,$Previous)) {
        throw 'native-filename-field-unverified'
    }
}

function Read-QualificationCanonicalPicker($Dialog,[IntPtr[]] $Proof,[bool] $Save) {
    Confirm-QualificationCanonicalPicker $Dialog $Proof $Save
    $value=[RustyAmdNrQaNative]::ReadCanonicalPicker($window,$Dialog.Handle,$app.Id,$Dialog.Title,$Save,$Proof)
    if ($null -eq $value) { throw 'native-shell-filename-readback-unverified' }
    return $value
}


# A separate observed Save provider has no SDK filename ID. Accept only its
# one explicitly labeled Pane with one owned native ComboBox; never choose a
# logical Edit by position or a second candidate by readback.
function Test-QualificationNamedSaveEligibility($Outline) {
    return ($null -ne $Outline -and $Outline.idMatches -eq 0 -and
        $Outline.idOtherRoles -eq 0 -and $Outline.idEditRoles -eq 0 -and $Outline.idComboRoles -eq 0 -and
        $Outline.exactVisibleLabels -eq 1 -and $Outline.labelledOwnedAnchors -eq 0 -and
        $Outline.linkedEdits -eq 0 -and $Outline.readableMatches -eq 0 -and $Outline.writableMatches -eq 0)
}

function Resolve-QualificationNamedSaveMatch([object[]] $Candidates) {
    if ($Candidates.Count -ne 2 -or @($Candidates | Where-Object { -not $_.Eligible }).Count -ne 0) { return $null }
    $labels=@($Candidates | Where-Object { $_.Role -ceq 'ControlType.Text' })
    $panes=@($Candidates | Where-Object { $_.Role -ceq 'ControlType.Pane' })
    if ($labels.Count -ne 1 -or $panes.Count -ne 1) { return $null }
    $label=$labels[0]; $pane=$panes[0]
    if ($label.Name -cnotin @('PFM filename:','PFM filename') -or $pane.Name -cne $label.Name -or
        $null -eq $pane.Label -or -not $pane.Label.Equals($label.Node) -or
        $pane.NativeHandle -isnot [IntPtr] -or $pane.NativeHandle -eq [IntPtr]::Zero -or $pane.Node.Equals($label.Node)) { return $null }
    return @{Pane=$pane.Node;Label=$label.Node;NativeHandle=$pane.NativeHandle}
}

function Test-QualificationNamedSaveNode($Node,$Dialog,$Raw,$Control) {
    if (-not (Test-QualificationShellNode $Node $Dialog.Scope $Raw)) { return $false }
    foreach ($walker in @($Raw,$Control)) {
        $peer=$Node; $within=$false
        for ($depth=0;$depth -lt 16 -and $null -ne $peer;$depth++) {
            if ($peer.Equals($Dialog.Scope)) { $within=$true; break }
            $state=$peer.Current
            if ($state.ProcessId -ne $app.Id -or $state.IsPassword) { return $false }
            $peer=$walker.GetParent($peer)
        }
        if (-not $within) { return $false }
    }
    return $true
}

function Find-QualificationNamedSavePicker($Dialog) {
    if ($Dialog.Title -cne 'Save as a new RGB PFM (no overwrite)' -or
        $null -ne (Find-QualificationShellFilename $Dialog $true) -or
        -not (Test-QualificationNamedSaveEligibility $script:receipt.filePicker.filenameProvider)) { return $null }
    Assert-QualificationShellDialog $Dialog
    $element=[System.Windows.Automation.AutomationElement]
    $condition=[System.Windows.Automation.PropertyCondition]
    $desc=[System.Windows.Automation.TreeScope]::Descendants
    $raw=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $control=[System.Windows.Automation.TreeWalker]::ControlViewWalker
    $nodes=[Collections.Generic.List[object]]::new()
    foreach ($name in @('PFM filename:','PFM filename')) {
        $matches=$Dialog.Scope.FindAll($desc,$condition::new($element::NameProperty,$name))
        if ($matches.Count -gt 2 -or $nodes.Count+$matches.Count -gt 2) { return $null }
        foreach ($node in $matches) {
            if (-not (Test-QualificationNamedSaveNode $node $Dialog $raw $control)) { return $null }
            $state=$node.Current
            if ($state.Name -cne $name) { return $null }
            $label=$null; $native=[IntPtr]::Zero
            if ($state.ControlType.ProgrammaticName -ceq 'ControlType.Pane') {
                $label=$state.LabeledBy
                $native=[IntPtr]$state.NativeWindowHandle
            }
            $nodes.Add(@{Node=$node;Name=$state.Name;Role=$state.ControlType.ProgrammaticName;
                Eligible=$true;Label=$label;NativeHandle=$native})
        }
    }
    $match=Resolve-QualificationNamedSaveMatch ($nodes.ToArray())
    if ($null -eq $match) { return $null }
    Assert-QualificationShellDialog $Dialog
    $proof=[RustyAmdNrQaNative]::ResolveNamedSavePicker($window,$Dialog.Handle,$app.Id,$Dialog.Title,$match.NativeHandle)
    if ($null -eq $proof) { return $null }
    return @{Pane=$match.Pane;Label=$match.Label;Native=$proof}
}

function Confirm-QualificationNamedSavePicker($Dialog,$Previous) {
    $current=Find-QualificationNamedSavePicker $Dialog
    if ($null -eq $current -or -not $current.Pane.Equals($Previous.Pane) -or
        -not $current.Label.Equals($Previous.Label) -or
        -not [RustyAmdNrQaNative]::PickerSameNamedSaveProof($current.Native,$Previous.Native)) {
        throw 'native-filename-field-unverified'
    }
}

# Mixed PFM's Windows filename can show the bare stem. Native UIA may expose
# the stock file-type selector as ComboBox or Pane. Neither role alone is
# proof: only its own exact labeled HWND is sent to the native verifier, which
# still requires a distinct child ComboBox/CBS_DROPDOWNLIST in the same thread
# and the singleton selected PFM entry. Never search a Pane's descendants for
# a resembling selector, infer one by position/ID, or set a filename/type.
function Resolve-QualificationNamedSaveTypeMatch {
    param([object[]] $Candidates,$FileNameProof)
    $names=@('Save as type:','Save as type')
    $labels=@($Candidates | Where-Object { $_.Role -ceq 'ControlType.Text' })
    $selectors=@($Candidates | Where-Object { $_.Role -cin @('ControlType.ComboBox','ControlType.Pane') })
    if ($labels.Count -ne 1) {
        return @{Proof=$null;Reason=$(if ($labels.Count -eq 0) {'uia-label-missing'} else {'uia-label-ambiguous'})}
    }
    if ($selectors.Count -ne 1) {
        return @{Proof=$null;Reason=$(if ($selectors.Count -eq 0) {'uia-selector-missing'} else {'uia-selector-ambiguous'})}
    }
    if ($Candidates.Count -ne 2 -or $null -eq $FileNameProof -or
        $null -eq $FileNameProof.Pane -or $null -eq $FileNameProof.Label -or
        $null -eq $FileNameProof.Native -or $FileNameProof.Native.Count -ne 4) {
        return @{Proof=$null;Reason='uia-distinct-members-unverified'}
    }
    $label=$labels[0]; $selector=$selectors[0]
    if ($null -eq $label.Node -or $null -eq $selector.Node -or
        $selector.Node.Equals($FileNameProof.Pane) -or $selector.Node.Equals($FileNameProof.Label) -or
        $label.Node.Equals($FileNameProof.Pane) -or $label.Node.Equals($FileNameProof.Label) -or
        $selector.Node.Equals($label.Node)) {
        return @{Proof=$null;Reason='uia-distinct-members-unverified'}
    }
    if (-not $label.Eligible -or -not $selector.Eligible) {
        return @{Proof=$null;Reason='uia-member-scope-unverified'}
    }
    if ($label.Name -cnotin $names -or $selector.Name -cne $label.Name -or
        $null -eq $selector.Label -or -not $selector.Label.Equals($label.Node)) {
        return @{Proof=$null;Reason='uia-label-relationship-unverified'}
    }
    if ($selector.NativeHandle -isnot [IntPtr] -or $selector.NativeHandle -eq [IntPtr]::Zero -or
        $selector.NativeHandle -in @($FileNameProof.Native[0],$FileNameProof.Native[1])) {
        return @{Proof=$null;Reason='uia-native-handle-unverified'}
    }
    return @{Proof=@{Node=$selector.Node;Label=$label.Node;Native=$selector.NativeHandle;
        Role=$selector.Role;Name=$selector.Name};Reason='uia-members-verified'}
}

function Test-QualificationSameNamedSaveTypeProof($Current,$Previous) {
    if ($null -eq $Current -or $null -eq $Previous) { return ($null -eq $Current -and $null -eq $Previous) }
    return ($Current.Native -eq $Previous.Native -and $Current.Role -ceq $Previous.Role -and
        $Current.Name -ceq $Previous.Name -and $Current.Node.Equals($Previous.Node) -and
        $Current.Label.Equals($Previous.Label))
}

function Find-QualificationNamedSavePfmType($Dialog,$FileNameProof) {
    $script:receipt.filePicker.saveTypeProof='uia-title-unverified'
    if ($Dialog.Title -cne 'Save as a new RGB PFM (no overwrite)' -or $null -eq $Dialog.Scope) { return $null }
    Assert-QualificationShellDialog $Dialog
    $names=@('Save as type:','Save as type')
    $element=[System.Windows.Automation.AutomationElement]
    $condition=[System.Windows.Automation.PropertyCondition]
    $raw=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $control=[System.Windows.Automation.TreeWalker]::ControlViewWalker
    $clauses=@(foreach ($name in $names) { $condition::new($element::NameProperty,$name) })
    $match=[System.Windows.Automation.OrCondition]::new([System.Windows.Automation.Condition[]]$clauses)
    $script:receipt.filePicker.saveTypeProof='uia-selector-query'
    $nodes=$Dialog.Scope.FindAll([System.Windows.Automation.TreeScope]::Descendants,$match)
    if ($nodes.Count -gt 32) { throw 'native-shell-scope-unbounded' }
    # One exact-name observation for the label and both admitted roles. The
    # same bounded outline is diagnostic only; even a hidden/foreign extra
    # exact-name object vetoes the proof rather than being silently discarded.
    $observations=@(foreach ($node in $nodes) {
        $state=$node.Current
        $owned=($state.ProcessId -eq $app.Id -and (Test-QualificationWithinDialog $node $Dialog.Scope $raw))
        $enabled=($state.IsEnabled -and -not $state.IsOffscreen)
        $role=$state.ControlType.ProgrammaticName
        $eligible=($owned -and $enabled -and -not $state.IsPassword -and
            (Test-QualificationNamedSaveNode $node $Dialog $raw $control))
        $label=$null; $native=[IntPtr]::Zero
        if ($eligible -and $role -cin @('ControlType.ComboBox','ControlType.Pane')) {
            $label=$state.LabeledBy
            $native=[IntPtr]$state.NativeWindowHandle
        }
        @{Node=$node;Name=$state.Name;Role=$role;Owned=$owned;Enabled=$enabled;
            Eligible=$eligible;Label=$label;NativeHandle=$native}
    })
    $script:receipt.filePicker.saveTypeOutline=Get-QualificationSaveTypeOutline $observations $names
    Assert-QualificationShellDialog $Dialog
    $resolved=Resolve-QualificationNamedSaveTypeMatch $observations $FileNameProof
    $script:receipt.filePicker.saveTypeProof=$resolved.Reason
    return $resolved.Proof
}

function Assert-QualificationNamedSaveDefault($Dialog,$Proof,[string] $Leaf,[string] $Path,$Previous=$null) {
    $script:receipt.filePicker.saveTypeProof='not-requested'
    $script:receipt.filePicker.saveTypeOutline=$null
    Confirm-QualificationNamedSavePicker $Dialog $Proof
    $disposition=[RustyAmdNrQaNative]::NamedSaveDefaultDisposition($window,$Dialog.Handle,$app.Id,$Dialog.Title,
        $Proof.Native,$Leaf,$Path)
    $type=$null; $typeHandle=[IntPtr]::Zero
    if ($disposition -ceq 'combo-conflict-leaf-stem' -and $Leaf -ceq 'rusty-mix-output.pfm') {
        $type=Find-QualificationNamedSavePfmType $Dialog $Proof
        if ($null -ne $type) {
            $typeHandle=$type.Native
            $nativeReason='native-query-unverified'
            $disposition=[RustyAmdNrQaNative]::NamedSaveQualifiedDisposition($window,$Dialog.Handle,$app.Id,$Dialog.Title,
                $Proof.Native,$Leaf,$Path,$typeHandle,[ref]$nativeReason)
            $script:receipt.filePicker.saveTypeProof=$nativeReason
        } else {
            $disposition='combo-stem-pfm-type-unverified'
        }
    }
    $script:receipt.filePicker.saveDefaultRead=$disposition
    if ($null -ne $Previous -and ($disposition -cne $Previous.Disposition -or
        $typeHandle -ne $Previous.TypeHandle -or
        -not (Test-QualificationSameNamedSaveTypeProof $type $Previous.Type))) { throw 'native-shell-save-default-unverified' }
    if (-not [RustyAmdNrQaNative]::IsNamedSaveQualifiedMatch($disposition,$typeHandle)) {
        throw 'native-shell-save-default-unverified'
    }
    return @{Disposition=$disposition;Type=$type;TypeHandle=$typeHandle}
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

# The failure receipt contains only fixed buckets; it is not a second selector.
function Get-QualificationShellIdBucket([string] $Id) {
    switch -CaseSensitive -Exact ($Id) {
        '1148' { return 'filename-combo' }
        '1152' { return 'classic-edit' }
        '1001' { return 'generic-edit' }
        '1090' { return 'filename-label' }
        '1149' { return 'filetype-combo' }
        '1'    { return 'ok' }
        '2'    { return 'cancel' }
        '0'    { return 'zero' }
        ''     { return 'empty' }
        default { return 'other' }
    }
}

function Get-QualificationShellNameBucket([string] $Name) {
    switch -CaseSensitive -Exact ($Name) {
        'PFM filename:'     { return 'pfm' }
        'PFM filename'      { return 'pfm' }
        'File name:'        { return 'stock' }
        'File name'         { return 'stock' }
        'Open selected PFM' { return 'open-pfm' }
        'Save new PFM'      { return 'save-pfm' }
        ''                  { return 'empty' }
        default             { return 'other' }
    }
}

function Get-QualificationShellRoleBucket($Role) {
    $name=if ($null -ne $Role) { $Role.ProgrammaticName } else { '' }
    switch -CaseSensitive -Exact ($name) {
        'ControlType.Edit'     { return 'edit' }
        'ControlType.ComboBox' { return 'combo' }
        'ControlType.Pane'     { return 'pane' }
        'ControlType.Group'    { return 'group' }
        'ControlType.Text'     { return 'text' }
        'ControlType.Button'   { return 'button' }
        'ControlType.Window'   { return 'window' }
        'ControlType.List'     { return 'list' }
        'ControlType.ListItem' { return 'list-item' }
        'ControlType.DataItem' { return 'data-item' }
        default                { return 'other' }
    }
}

function Read-QualificationShellAncestorOutline($Node,$Dialog,$Walker) {
    # Prove the view really links to the exact dialog before examining it.
    # Never read properties above the dialog root or beyond the existing 16
    # node scope bound. A different control view may not prove that path.
    $parts=[Collections.Generic.List[string]]::new()
    if (-not (Test-QualificationWithinDialog $Node $Dialog.Scope $Walker)) {
        return @{status='unverified';parts=$parts.ToArray()}
    }
    $peer=$Walker.GetParent($Node)
    for ($depth=0; $depth -lt 15 -and $null -ne $peer; $depth++) {
        if ($peer.Equals($Dialog.Scope)) { return @{status='dialog';parts=$parts.ToArray()} }
        $state=$peer.Current
        if ($state.ProcessId -ne $app.Id) { return @{status='foreign';parts=$parts.ToArray()} }
        if ($state.IsPassword) { return @{status='protected';parts=$parts.ToArray()} }
        $parts.Add((Get-QualificationShellRoleBucket $state.ControlType)+':'+
            (Get-QualificationShellIdBucket $state.AutomationId))
        $peer=$Walker.GetParent($peer)
    }
    return @{status='unverified';parts=$parts.ToArray()}
}

function Read-QualificationShellNativeOutline($Dialog,$State) {
    Assert-QualificationShellDialog $Dialog
    return [RustyAmdNrQaNative]::ObserveFilenameControl($Dialog.Handle,[IntPtr]$State.NativeWindowHandle,$app.Id)
}

function Read-QualificationShellCandidate($Dialog,$Node,$Raw,$Control) {
    Assert-QualificationShellDialog $Dialog
    $row=[ordered]@{ownership='unverified';role='unread';id='unread';name='unread';visible=$false;enabled=$false;
        protected=$false;labelRelation='unread';labelRole='unread';labelId='unread';labelName='unread';labelEligible=$false;
        rawScope='unread';rawAncestors=@();controlScope='unread';controlAncestors=@();
        valueObserved=$false;valueAvailable=$false;valueWritable=$false;native=$null}
    $state=$Node.Current
    if ($state.ProcessId -ne $app.Id) { $row.ownership='foreign'; return $row }
    if (-not (Test-QualificationWithinDialog $Node $Dialog.Scope $Raw)) { return $row }
    $row.ownership='owned'
    $row.role=Get-QualificationShellRoleBucket $state.ControlType
    $row.id=Get-QualificationShellIdBucket $state.AutomationId
    $row.visible=-not $state.IsOffscreen
    $row.enabled=$state.IsEnabled
    $row.protected=$state.IsPassword
    if ($row.protected) { return $row }
    $row.name=Get-QualificationShellNameBucket $state.Name
    $rawPath=Read-QualificationShellAncestorOutline $Node $Dialog $Raw
    $controlPath=Read-QualificationShellAncestorOutline $Node $Dialog $Control
    $row.rawScope=$rawPath.status; $row.rawAncestors=$rawPath.parts
    $row.controlScope=$controlPath.status; $row.controlAncestors=$controlPath.parts
    $label=$state.LabeledBy
    if ($null -eq $label) { $row.labelRelation='absent' }
    elseif ($label.Current.ProcessId -ne $app.Id) { $row.labelRelation='foreign' }
    elseif (-not (Test-QualificationWithinDialog $label $Dialog.Scope $Raw)) { $row.labelRelation='unverified' }
    elseif ($label.Current.IsPassword) { $row.labelRelation='protected' }
    else {
        $labelState=$label.Current
        $row.labelRelation='owned'
        $row.labelRole=Get-QualificationShellRoleBucket $labelState.ControlType
        $row.labelId=Get-QualificationShellIdBucket $labelState.AutomationId
        $row.labelName=Get-QualificationShellNameBucket $labelState.Name
        $row.labelEligible=$labelState.IsEnabled -and -not $labelState.IsOffscreen
    }
    if ($row.visible -and $row.enabled) {
        # No Current.Value, clipboard, keyboard, Invoke or focus change.
        $pattern=$null
        $found=$Node.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$pattern)
        $row.valueObserved=$true
        $row.valueAvailable=$found -and $null -ne $pattern
        $row.valueWritable=$row.valueAvailable -and -not $pattern.Current.IsReadOnly
        $row.native=Read-QualificationShellNativeOutline $Dialog $state
    }
    return $row
}

# Each row is an ASCII schema-described record, not a raw UIA object.
# Compact codes keep 32 full observations (including both ancestor paths)
# within the existing 8 KiB qualification receipt size gate.
function ConvertTo-QualificationShellCandidateCode($Row) {
    $ownership=@{owned='O';foreign='F';unverified='U';unread='-'}
    $roles=@{edit='E';combo='C';pane='P';group='G';text='T';button='B';window='W';list='L';
        'list-item'='I';'data-item'='D';other='X';unread='-'}
    $ids=@{'filename-combo'='C';'classic-edit'='E';'generic-edit'='G';'filename-label'='L';
        'filetype-combo'='F';ok='K';cancel='Q';zero='Z';empty='N';other='X';unread='-'}
    $names=@{pfm='P';stock='S';'open-pfm'='O';'save-pfm'='V';empty='N';other='X';unread='-'}
    $relations=@{owned='O';foreign='F';unverified='U';protected='P';absent='A';unread='-'}
    $scopes=@{dialog='D';foreign='F';unverified='U';protected='P';unread='-'}
    $nativeStatus=@{'owned-dialog-child'='O';'no-handle'='N';
        'not-current-owned-child'='U';'unverified-parent'='P'}
    $nativeClass=@{edit='E';combo='C';'combo-ex'='X';static='S';button='B';dialog='D';other='O';unread='-'}
    $nativeLabel=@{pfm='P';stock='S';other='O';absent='A';unverified='U';unavailable='T';
        'no-anchor'='N';ambiguous='M';unread='-'}
    $state=[int]$Row.visible+2*[int]$Row.enabled+4*[int]$Row.protected
    $identity=@($ownership[$Row.ownership],$roles[$Row.role],$ids[$Row.id],$names[$Row.name],$state) -join ''
    $label=@($relations[$Row.labelRelation],$roles[$Row.labelRole],$ids[$Row.labelId],
        $names[$Row.labelName],[int]$Row.labelEligible) -join ''
    $paths=@(foreach ($view in @(@{scope=$Row.rawScope;parts=$Row.rawAncestors},
            @{scope=$Row.controlScope;parts=$Row.controlAncestors})) {
        $pairs=@(foreach ($part in $view.parts) {
            $category=$part.Split(':')
            if ($category.Count -ne 2 -or -not $roles.ContainsKey($category[0]) -or
                -not $ids.ContainsKey($category[1])) { throw 'native-shell-diagnostic-invalid-category' }
            $roles[$category[0]]+$ids[$category[1]]
        })
        $scopes[$view.scope]+($pairs -join '')
    })
    $value=[int]$Row.valueObserved+2*[int]$Row.valueAvailable+4*[int]$Row.valueWritable
    $native='-'
    if ($null -ne $Row.native) {
        $n=$Row.native
        $bits=[int]$n.classicItem+2*[int]$n.comboItem+4*[int]$n.comboEditor+
            8*[int]$n.comboParentItem+16*[int]$n.comboExParentItem
        $native=@($nativeStatus[$n.status],$nativeClass[$n.windowClass],$nativeClass[$n.parentClass],
            $ids[$n.controlId],$bits,$nativeLabel[$n.pairedLabel]) -join ''
    }
    $code=@($identity,$label,$paths[0],$paths[1],$value,$native) -join '|'
    if ($code -cnotmatch '\A[OFU][ECPGTBWLIDX-][CEGLFKQZNX-][PSOVNX-][0-7]\|[OFUPA-][ECPGTBWLIDX-][CEGLFKQZNX-][PSOVNX-][01]\|[DFUP-](?:[ECPGTBWLIDX-][CEGLFKQZNX-]){0,15}\|[DFUP-](?:[ECPGTBWLIDX-][CEGLFKQZNX-]){0,15}\|[0-7]\|(?:-|[ONUP][ECXSBDO-][ECXSBDO-][CEGLFKQZNX-](?:[0-9]|[12][0-9]|3[01])[PSOAUTNM-])\z' -or
        $code.Length -gt 96) { throw 'native-shell-diagnostic-invalid-category' }
    return $code
}

# Stopwatch is monotonic. This is an aggregate observation budget, not
# cancellation of a single blocked UIA/Win32 provider call.
function Get-QualificationShellDiagnosticElapsed($Watch) {
    return $Watch.ElapsedMilliseconds
}

function Test-QualificationShellDiagnosticBudget($Watch,$Outline) {
    if ((Get-QualificationShellDiagnosticElapsed $Watch) -lt 8000) { return $true }
    $Outline.bounded=$false
    $Outline.timedOut=$true
    return $false
}

function Read-QualificationShellProviderOutline($Dialog,[bool] $Save) {
    $clock=[Diagnostics.Stopwatch]::StartNew()
    Assert-QualificationShellDialog $Dialog
    $element=[System.Windows.Automation.AutomationElement]
    $types=[System.Windows.Automation.ControlType]
    $condition=[System.Windows.Automation.PropertyCondition]
    $desc=[System.Windows.Automation.TreeScope]::Descendants
    $action=if ($Save) {'Save new PFM'} else {'Open selected PFM'}
    $actionBucket=Get-QualificationShellNameBucket $action
    $outline=[ordered]@{format='picker-buckets-v1';bounded=$true;timedOut=$false;queryCounts=[ordered]@{};observed=0;
        namedActionMatches=0;namedActionEligible=0;candidates=@()}
    $queries=@(
        @{key='editRoles';match=$condition::new($element::ControlTypeProperty,$types::Edit);limit=32},
        @{key='documentedId';match=$condition::new($element::AutomationIdProperty,'1148');limit=16},
        @{key='pfmColon';match=$condition::new($element::NameProperty,'PFM filename:');limit=16},
        @{key='pfmPlain';match=$condition::new($element::NameProperty,'PFM filename');limit=16},
        @{key='stockColon';match=$condition::new($element::NameProperty,'File name:');limit=16},
        @{key='stockPlain';match=$condition::new($element::NameProperty,'File name');limit=16},
        @{key='namedAction';match=$condition::new($element::NameProperty,$action);limit=32}
    )
    $nodes=[Collections.Generic.List[object]]::new()
    foreach ($query in $queries) {
        if (-not (Test-QualificationShellDiagnosticBudget $clock $outline)) { return $outline }
        Assert-QualificationShellDialog $Dialog
        $matches=$Dialog.Scope.FindAll($desc,$query.match)
        $outline.queryCounts[$query.key]=[Math]::Min($matches.Count,$query.limit)
        if ($matches.Count -gt $query.limit) { $outline.bounded=$false; return $outline }
        foreach ($node in $matches) {
            $duplicate=$false
            foreach ($existing in $nodes) {
                if ($existing.Equals($node)) { $duplicate=$true; break }
            }
            if (-not $duplicate) {
                if ($nodes.Count -ge 32) { $outline.bounded=$false; return $outline }
                $nodes.Add($node)
            }
        }
    }
    $raw=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $control=[System.Windows.Automation.TreeWalker]::ControlViewWalker
    $rows=[Collections.Generic.List[string]]::new()
    $actionMatches=0; $actionEligible=0
    foreach ($node in $nodes) {
        if (-not (Test-QualificationShellDiagnosticBudget $clock $outline)) { return $outline }
        $row=Read-QualificationShellCandidate $Dialog $node $raw $control
        if ($row.role -ceq 'button' -and $row.name -ceq $actionBucket) {
            $actionMatches++
            if ($row.visible -and $row.enabled -and -not $row.protected) { $actionEligible++ }
        }
        $rows.Add((ConvertTo-QualificationShellCandidateCode $row))
    }
    if (-not (Test-QualificationShellDiagnosticBudget $clock $outline)) { return $outline }
    Assert-QualificationShellDialog $Dialog
    if (-not (Test-QualificationShellDiagnosticBudget $clock $outline)) { return $outline }
    $outline.candidates=$rows.ToArray()
    $outline.observed=$rows.Count
    $outline.namedActionMatches=$actionMatches; $outline.namedActionEligible=$actionEligible
    return $outline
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
        state='owned-dialog-pending'; filenameProvider=$null; canonicalNative=$false; canonicalSaveLabel=$false; canonicalAction='not-requested'; editOutline=$null; providerOutline=$null; fixtureAdmitted=$false
        folderWitness=$false; filenameValueSet=$false; filenameReadBack=$false; saveDefaultMatched=$false; saveDefaultRead='not-read'
        saveTypeProof='not-requested'; saveTypeOutline=$null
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
    $filename=$null; $nativeProof=$null; $namedSaveProof=$null
    try {
        $filename=Wait-QualificationState {
            param($owned,$isSave)
            Find-QualificationShellFilename $owned $isSave
        } 'native-filename-field-unverified' 5 -QualificationProbeArgs @($dialog,$save)
    } catch {
        if ($_.Exception.Message -ceq 'native-filename-field-unverified' -and
            (Test-QualificationCanonicalPickerEligibility $script:receipt.filePicker.filenameProvider)) {
            $nativeProof=Find-QualificationCanonicalPicker $dialog $save
        }
        if ($null -eq $nativeProof -and $save -and $_.Exception.Message -ceq 'native-filename-field-unverified' -and
            (Test-QualificationNamedSaveEligibility $script:receipt.filePicker.filenameProvider)) {
            $namedSaveProof=Find-QualificationNamedSavePicker $dialog
        }
        if ($null -eq $nativeProof -and $null -eq $namedSaveProof -and $_.Exception.Message -cin @('native-filename-field-unverified','native-filename-field-not-unique')) {
            # The diagnostic is read-only and best effort. Keep the original
            # fail-closed verdict if the provider vanishes before the outline.
            try { $script:receipt.filePicker.editOutline=Read-QualificationShellEditOutline $dialog } catch {}
            try { $script:receipt.filePicker.providerOutline=Read-QualificationShellProviderOutline $dialog $save } catch {}
        }
        if ($null -eq $nativeProof -and $null -eq $namedSaveProof) { throw }
    }
    if ($null -ne $namedSaveProof) {
        $script:receipt.filePicker.canonicalNative=$true
        $script:receipt.filePicker.canonicalSaveLabel=$true
        $saveDefaultProof=Assert-QualificationNamedSaveDefault $dialog $namedSaveProof $leaf $Path
        $script:receipt.filePicker.saveDefaultMatched=$true
        $null=Wait-QualificationState {
            param($owned,$markerName)
            Find-QualificationShellFolderMarker $owned $markerName
        } 'native-shell-folder-unverified' 5 -QualificationProbeArgs @($dialog,$markerLeaf)
        $script:receipt.filePicker.folderWitness=$true
        if ($SeedCollision) {
            if ($null -eq (Find-QualificationShellFolderMarker $dialog $markerLeaf)) { throw 'native-shell-folder-unverified' }
            $null=Assert-QualificationNamedSaveDefault $dialog $namedSaveProof $leaf $Path $saveDefaultProof
            if ($null -eq (Find-QualificationShellFolderMarker $dialog $markerLeaf)) { throw 'native-shell-folder-unverified' }
            Assert-QualificationShellFixture $Marker $MarkerHash
            [IO.File]::Copy($Marker,$Path,$false)
            $script:receipt.filePicker.collisionSeeded=$true
            Assert-QualificationShellFixture $Path $MarkerHash
            $script:receipt.filePicker.collisionSentinelVerified=$true
        }
        if ($null -eq (Find-QualificationShellFolderMarker $dialog $markerLeaf)) { throw 'native-shell-folder-unverified' }
        Assert-QualificationShellFixture $Marker $MarkerHash
        $freshDefault=Assert-QualificationNamedSaveDefault $dialog $namedSaveProof $leaf $Path $saveDefaultProof
        if ($null -eq (Find-QualificationShellFolderMarker $dialog $markerLeaf)) { throw 'native-shell-folder-unverified' }
        $disposition=[RustyAmdNrQaNative]::InvokeNamedSavePicker($window,$handle,$app.Id,$Title,
            $namedSaveProof.Native,$leaf,$Path,$freshDefault.TypeHandle)
        if ($disposition -notin @(1,2)) { throw 'native-shell-action-unverified' }
        $script:receipt.filePicker.canonicalAction=if ($disposition -eq 1) {'returned'} else {'uncertain'}
        $null=Wait-QualificationState {
            param($opened,$proof,$sent)
            [RustyAmdNrQaNative]::ObserveNamedSavePickerTransition($window,$opened,$app.Id,$proof,$sent)
        } 'native-file-dialog-did-not-accept' 12 -QualificationProbeArgs @($handle,$namedSaveProof.Native,$disposition)
        $script:receipt.filePicker.canonicalAction=if ($disposition -eq 1) {'returned-transition'} else {'uncertain-transition'}
    } elseif ($null -ne $nativeProof) {
        $script:receipt.filePicker.canonicalNative=$true
        if ($save) {
            $current=Read-QualificationCanonicalPicker $dialog $nativeProof $true
            if (-not (Test-QualificationShellSaveDefault $current $leaf $Path)) { throw 'native-shell-save-default-unverified' }
            $script:receipt.filePicker.saveDefaultMatched=$true
            $null=Wait-QualificationState {
                param($owned,$markerName)
                Find-QualificationShellFolderMarker $owned $markerName
            } 'native-shell-folder-unverified' 5 -QualificationProbeArgs @($dialog,$markerLeaf)
            $script:receipt.filePicker.folderWitness=$true
            if ($null -eq (Find-QualificationShellFolderMarker $dialog $markerLeaf)) { throw 'native-shell-folder-unverified' }
            if ($SeedCollision) {
                Assert-QualificationShellFixture $Marker $MarkerHash
                Confirm-QualificationCanonicalPicker $dialog $nativeProof $true
                [IO.File]::Copy($Marker,$Path,$false)
                $script:receipt.filePicker.collisionSeeded=$true
                Assert-QualificationShellFixture $Path $MarkerHash
                $script:receipt.filePicker.collisionSentinelVerified=$true
            }
        } else {
            Assert-QualificationShellFixture $Path $FixtureHash
            Confirm-QualificationCanonicalPicker $dialog $nativeProof $false
            if (-not [RustyAmdNrQaNative]::SetCanonicalPicker($window,$handle,$app.Id,$Title,$nativeProof,$Path)) {
                throw 'native-shell-filename-readback-unverified'
            }
            $script:receipt.filePicker.filenameValueSet=$true
            if ((Read-QualificationCanonicalPicker $dialog $nativeProof $false) -cne $Path) {
                throw 'native-shell-filename-readback-unverified'
            }
            $script:receipt.filePicker.filenameReadBack=$true
            Assert-QualificationShellFixture $Path $FixtureHash
        }
        if ($save -and $null -eq (Find-QualificationShellFolderMarker $dialog $markerLeaf)) { throw 'native-shell-folder-unverified' }
        Confirm-QualificationCanonicalPicker $dialog $nativeProof $save
        $disposition=[RustyAmdNrQaNative]::InvokeCanonicalPicker($window,$handle,$app.Id,$Title,$save,$nativeProof,$Path,$leaf)
        if ($disposition -notin @(1,2)) { throw 'native-shell-action-unverified' }
        $script:receipt.filePicker.canonicalAction=if ($disposition -eq 1) {'returned'} else {'uncertain'}
        # A returned status alone is not success; a destroyed target can also
        # make the synchronous send report failure. Never issue a second click.
        # Observe exactly the next modal in the same STA thread, or the exact
        # original main app after Save. Subsequent real PFM and collision
        # assertions still determine whether the whole operation succeeded.
        $nextTitle=if ($Title -ceq $PickerContract.reference) {$PickerContract.denoised}
            elseif ($Title -ceq $PickerContract.denoised) {$PickerContract.output} else {''}
        $null=Wait-QualificationState {
            param($opened,$proof,$next,$sent)
            [RustyAmdNrQaNative]::ObserveCanonicalPickerTransition($window,$opened,$app.Id,$proof,$next,$sent)
        } 'native-file-dialog-did-not-accept' 12 -QualificationProbeArgs @($handle,$nativeProof,$nextTitle,$disposition)
        $script:receipt.filePicker.canonicalAction=if ($disposition -eq 1) {'returned-transition'} else {'uncertain-transition'}
    } else {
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
    }
    $script:receipt.filePicker.namedActionInvoked=$true
    $null=Wait-QualificationState {
        param($ownedHandle)
        [RustyAmdNrQaNative]::HasClosed($ownedHandle)
    } 'native-file-dialog-did-not-accept' 12 -QualificationProbeArgs @($handle)
    $script:receipt.filePicker.closed=$true
    $script:receipt.filePicker.state=if ($save) {'owned-shell-save-accepted'} else {'owned-filename-value-and-open'}
}
