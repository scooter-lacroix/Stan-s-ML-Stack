# Loads definitions only, never UI Automation assemblies, the real app, a
# system file picker, or an installer.
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest

function Import-QualificationDefinitions([string] $File,[string[]] $Names) {
    $tokens=$null
    $errors=$null
    $ast=[System.Management.Automation.Language.Parser]::ParseFile(
        (Join-Path $PSScriptRoot $File),[ref]$tokens,[ref]$errors)
    if ($errors) { throw 'Qualification script has parser errors.' }
    foreach ($name in $Names) {
        $fn=$ast.Find({param($node)
            $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -ceq $name
        },$true)
        if ($null -eq $fn) { throw 'Expected an actual qualification function in the checked script.' }
        $fn.Extent.Text
    }
}
$functions=Import-QualificationDefinitions 'windows-amdnr-qualification.ps1' @(
    'Get-QualificationFailureCode','Get-QualificationExactTextPattern','Get-QualificationWarpFailure','Assert-QualificationSelection',
    'Read-QualificationReceipt','Assert-QualificationPlain','Get-QualificationHash','Assert-QualificationCollisionOutcome',
    'Get-QualificationFirstSpatialWitness',
    'Find-QualificationRegisteredInspector')
. ([scriptblock]::Create($functions -join [Environment]::NewLine))
$functions=Import-QualificationDefinitions 'windows-amdnr-qualification-uia.ps1' @('Wait-QualificationState','Resolve-QualificationFilenameRole',
    'Get-QualificationFilenameLeaf','Test-QualificationFilenameName','New-QualificationFilenameOutline',
    'Resolve-QualificationFilenameMnemonic','Test-QualificationFocusedFilenameMnemonic')
. ([scriptblock]::Create($functions -join [Environment]::NewLine))

function Assert-QualificationCase([object] $Seen,[object] $Wanted) {
    if ($Seen -cne $Wanted) { throw "Qualification fixture failed: observed '$Seen' instead of '$Wanted'." }
}

$needle='C:\Users\Private\unexpected-provider-state'
$wrapped=[System.Reflection.TargetInvocationException]::new($needle,[InvalidOperationException]::new('uia-lost-foreground'))
Assert-QualificationCase (Get-QualificationFailureCode $wrapped) 'uia-lost-foreground'
Assert-QualificationCase (Get-QualificationFailureCode ([UnauthorizedAccessException]::new($needle))) 'qualification-access-denied'
Assert-QualificationCase (Get-QualificationFailureCode ([System.Runtime.InteropServices.COMException]::new($needle))) 'uia-com-failure'
Assert-QualificationCase (Get-QualificationFailureCode ([Exception]::new('uia-not-owned '+$needle))) 'unexpected-qualification-error'
Assert-QualificationCase (Get-QualificationFailureCode ([Exception]::new($needle))) 'unexpected-qualification-error'

# The real renderer creates ONE accessible line with the exact component
# prefix, a Unicode multiplication sign, and the actual chosen Win32 backend.
$real='AMDNR image stages: Processed 2 '+[char]0x00D7+' 2 pixels using the warp Direct3D image stage.'
$contract=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'windows-amdnr-qualification-contract.json')) | ConvertFrom-Json
$matcher=Get-QualificationExactTextPattern ('AMDNR image stages: '+$contract.report.mixSummary)
Assert-QualificationCase ($real -cmatch '^Processed 2 . 2 pixels using the warp Direct3D image stage\.$') $false
Assert-QualificationCase ($real -cmatch $matcher) $true
foreach ($falseReceipt in @($real.Replace('warp','hardware'),$real.Replace('2 pixels','8 pixels'),
    $real.Replace([char]0x00D7,[char]0x0078),$real.Replace('AMDNR image stages','Other recipe'),($real+[char]10))) {
    Assert-QualificationCase ($falseReceipt -cmatch $matcher) $false
}

$app=@{HasExited=$false}
$oldName='AMDNR image stages'
$ready=Wait-QualificationState {param($recipeName,$installLabel) "$recipeName / $installLabel"} 'internal-recipe-unavailable' 2 -QualificationProbeArgs @($oldName,'Install bundled image stages')
Assert-QualificationCase $ready 'AMDNR image stages / Install bundled image stages'
try {
    Wait-QualificationState { $false } 'installed-foreground-unavailable' 0
    throw 'Expected the unobserved foreground to fail closed.'
} catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'installed-foreground-unavailable' }


# Only the registered discovery state owns the enabled Verify Button. Use the
# actual qualification function with inert name/role/ownership boundaries.
& {
    $expectedRecipe='AMDNR image stages'
    $expectedInstall='Install bundled image stages'
    $expectedVerify="Verify $expectedRecipe"
    $button='fixture-button'
    $ownedInspector=[pscustomobject]@{owned=$true}
    function Find-QualificationInspector([string] $Name,[string] $Child) {
        if ($state.scope -and $Name -ceq $expectedRecipe -and $Child -ceq $expectedVerify) {
            return $ownedInspector
        }
        return $null
    }
    function Find-QualificationNamed([object] $Root,[string] $Name,[object] $Kind) {
        if (-not [object]::ReferenceEquals($Root,$ownedInspector)) { throw 'Fixture lookup escaped the inspector.' }
        if ($Name -ceq 'amd-nr-stage' -and $state.identity) { return $true }
        if ($Name -ceq 'Detected' -and $state.detected) { return $true }
        if ($Name -ceq $expectedInstall -and $Kind -ceq $button -and $state.install) { return $true }
        if ($Name -ceq $expectedVerify -and $Kind -ceq $button -and $state.verifyButton) {
            return [pscustomobject]@{Current=[pscustomobject]@{IsEnabled=$state.enabled}}
        }
        return $null
    }
    $registered=@{scope=$true;identity=$true;detected=$true;install=$false;verifyButton=$true;enabled=$true}
    foreach ($wrong in @(@{},@{detected=$false;install=$true},@{scope=$false},@{identity=$false},
        @{install=$true},@{verifyButton=$false},@{enabled=$false})) {
        $state=$registered.Clone()
        foreach ($key in $wrong.Keys) { $state[$key]=$wrong[$key] }
        $found=Find-QualificationRegisteredInspector $expectedRecipe $expectedInstall $expectedVerify $button
        if ($wrong.Count -eq 0) { Assert-QualificationCase ([object]::ReferenceEquals($found,$ownedInspector)) $true }
        else { Assert-QualificationCase ($null -eq $found) $true }
    }
}

# 1001 can occur on unrelated controls or on the right native edit under
# the right combo. Only the owned relationship is significant.
$address=@{id='1001';Writable=$true;FilenameName=$false;FilenameCombo=$false;FilenameLabel=$false;ClassicEdit=$false}
$search=@{id='1001';Writable=$true;FilenameName=$false;FilenameCombo=$false;FilenameLabel=$false;ClassicEdit=$false}
$filename=@{id='1001';Writable=$true;FilenameName=$false;FilenameCombo=$true;FilenameLabel=$false;ClassicEdit=$false}
$labelled=@{id='different';Writable=$true;FilenameName=$false;FilenameCombo=$false;FilenameLabel=$true;ClassicEdit=$false}
$classic=@{id='1152';Writable=$true;FilenameName=$false;FilenameCombo=$false;FilenameLabel=$false;ClassicEdit=$true}
$readonly=@{id='1152';Writable=$false;FilenameName=$false;FilenameCombo=$false;FilenameLabel=$false;ClassicEdit=$true}
Assert-QualificationCase (@(@($address,$search,$filename) | Where-Object id -CEQ '1001').Count) 3
Assert-QualificationCase (Resolve-QualificationFilenameRole @($address,$search)).status 'not-proved'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($address,$search,$filename)).status 'filename-combo-edit'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($address,$labelled,$readonly)).status 'labeled-filename-edit'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($search,$classic)).status 'classic-filename-edit'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($classic,$labelled)).status 'ambiguous'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($search,$readonly)).status 'not-proved'

# UIA Edit itself may carry the label while its compound provider supplies
# no LabeledBy and no native HWND. A generic edit never qualifies on that basis.
foreach ($english in @('File name','File name:')) {
    Assert-QualificationCase (Test-QualificationFilenameName $english) $true
}
foreach ($nearMiss in @('Filename','File name pattern','file name:','Search','Address','Private path / File name:','')) {
    Assert-QualificationCase (Test-QualificationFilenameName $nearMiss) $false
}
$aui=@{Writable=$true;FilenameName=$true;FilenameCombo=$false;FilenameLabel=$false;ClassicEdit=$false}
Assert-QualificationCase (Resolve-QualificationFilenameRole @($aui,$address,$search)).status 'named-filename-edit'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($aui,$classic)).status 'ambiguous'
$aui.Writable=$false
Assert-QualificationCase (Resolve-QualificationFilenameRole @($aui,$address,$search)).status 'not-proved'
# cc4f235 deployed receipt: one writable Edit, zero native HWNDs or label
# links. Cardinality alone remains a rejection. Test a separately witnessed
# OS mnemonic, no unrelated/ambient Edit promoted, then exact focus proof.
$absent=@{Owned=$true;Enabled=$true;OnScreen=$true;Password=$false;AccessKey='';Name='';Role='Edit'}
$wrong=@{Owned=$true;Enabled=$true;OnScreen=$true;Password=$false;AccessKey='Alt+N';Name='Search';Role='Edit'}
$labelKey=@{Owned=$true;Enabled=$true;OnScreen=$true;Password=$false;AccessKey='Alt+n';Name='File name:';Role='Text'}
Assert-QualificationCase (Resolve-QualificationFilenameMnemonic @($absent,$wrong)).matches 0
Assert-QualificationCase (Resolve-QualificationFilenameMnemonic @($absent,$wrong,$labelKey)).matches 1
Assert-QualificationCase (Resolve-QualificationFilenameMnemonic @($labelKey,$labelKey)).matches 2
$observed=@{Owned=$true;OnScreen=$true;Enabled=$true;Focused=$true;Focusable=$true
    Password=$false;Writable=$true;Role='Edit';Name='';WithinAnchor=$false;FocusMoved=$true}
Assert-QualificationCase (Test-QualificationFocusedFilenameMnemonic $labelKey $observed) $true
foreach ($flag in @('Owned','OnScreen','Enabled','Focused','Focusable','Writable','FocusMoved')) {
    $counterexample=$observed.Clone()
    $counterexample[$flag]=$false
    Assert-QualificationCase (Test-QualificationFocusedFilenameMnemonic $labelKey $counterexample) $false
}
$withoutProof=$observed.Clone()
$withoutProof.Name='Address'
Assert-QualificationCase (Test-QualificationFocusedFilenameMnemonic $labelKey $withoutProof) $false
$combo=$labelKey.Clone();$combo.Role='ComboBox'
Assert-QualificationCase (Test-QualificationFocusedFilenameMnemonic $combo $observed) $false
$observed.WithinAnchor=$true
Assert-QualificationCase (Test-QualificationFocusedFilenameMnemonic $combo $observed) $true
$outline=New-QualificationFilenameOutline 123
Assert-QualificationCase ($outline.controlCount -eq 64 -and $outline.ownedTree -eq 0 -and
    $outline.exactFilenameName -eq 0 -and $outline.knownRoleMissingValue -eq 0 -and
    -not $outline.typed -and -not $outline.closed) $true
# The externally collected probe exposes only bounded counts and state.
foreach ($entry in $outline.GetEnumerator()) {
    if ($entry.Key -ceq 'state') { Assert-QualificationCase $entry.Value 'not-proved' }
    elseif ($entry.Value -isnot [int] -and $entry.Value -isnot [bool]) {
        throw 'Picker outline included a provider value.'
    }
}
Assert-QualificationCase (Get-QualificationFilenameLeaf 'Choose the reference PFM before denoising' $contract.picker) 'baseline.pfm'
Assert-QualificationCase (Get-QualificationFilenameLeaf 'Choose the already-denoised PFM' $contract.picker) 'denoised.pfm'
Assert-QualificationCase (Get-QualificationFilenameLeaf 'Save as a new RGB PFM (no overwrite)' $contract.picker) 'exclusive-output.pfm'
try { Get-QualificationFilenameLeaf 'Some unrelated dialog' $contract.picker; throw 'Unexpected filename scope success.' }
catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'native-filename-fixture-outside-scope' }

$proofPattern=Get-QualificationExactTextPattern $contract.image.deviceProof
Assert-QualificationCase ('Verification used WARP, not a physical GPU.' -cmatch $proofPattern) $false
Assert-QualificationCase ($contract.image.deviceProof -cmatch $proofPattern) $true
Assert-QualificationCase ($contract.image.deviceProof.Replace('with no software fallback','with software fallback') -cmatch $proofPattern) $false
$selectionPath=Join-Path ([IO.Path]::GetTempPath()) ('amdnr-generation-fixture-'+[Guid]::NewGuid().ToString('N')+'.json')
try {
    $selection='{"schema":1,"id":"amd-nr-stage","version":"0.3.4.2-port.1","generation":"generation-P9z0V1q2KsA6xp7L"}'
    [IO.File]::WriteAllText($selectionPath,$selection)
    $initialHash=Get-QualificationHash $selectionPath
    Assert-QualificationSelection $selectionPath 'generation-P9z0V1q2KsA6xp7L' $initialHash
    # Same generation label is not a replay token for a changed receipt.
    [IO.File]::WriteAllText($selectionPath,$selection+' ')
    try {
        Assert-QualificationSelection $selectionPath 'generation-P9z0V1q2KsA6xp7L' $initialHash
        throw 'A changed generation receipt was accepted.'
    } catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'selected-graphics-generation-changed' }
} finally { [IO.File]::Delete($selectionPath) }

$helper=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'windows-amdnr-qualification-uia.ps1'))
$native=[Regex]::Match($helper,"(?ms)^Add-Type -TypeDefinition @'\r?\n(?<code>.*?)\r?\n'@$")
if (-not $native.Success) { throw 'Expected the actual scoped Win32 input helper.' }
Add-Type -TypeDefinition $native.Groups['code'].Value -CompilerOptions '/langversion:5'
# Test the supported verdict used after Enter is callable
# from PowerShell, not another private method that compiles but fails on use.
$hasClosed=[RustyAmdNrQaNative].GetMethod('HasClosed',[type[]]@([IntPtr]))
Assert-QualificationCase ($null -ne $hasClosed -and $hasClosed.IsPublic -and $hasClosed.IsStatic -and
    $hasClosed.ReturnType -eq [bool]) $true
Assert-QualificationCase ([RustyAmdNrQaNative]::HasClosed([IntPtr]::Zero)) $false
$filenameKey=[RustyAmdNrQaNative].GetMethod('FilenameAccessKey',[type[]]@([IntPtr],[uint32]))
Assert-QualificationCase ($null -ne $filenameKey -and $filenameKey.IsPublic -and $filenameKey.IsStatic) $true
# A missing native handle for a virtual provider is a negative on only the
# Win32 branch; it must not read Win32 or masquerade as proven SDK ownership.
Assert-QualificationCase ([RustyAmdNrQaNative]::IsFilenameDialogItem([IntPtr]::Zero,[IntPtr]::Zero,0,$true)) $false
Assert-QualificationCase ([RustyAmdNrQaNative]::IsFilenameComboEdit([IntPtr]::Zero,[IntPtr]::Zero,0)) $false

$nativeOutline=[RustyAmdNrQaNative]::ObserveFilenameControl([IntPtr]::Zero,[IntPtr]::Zero,0)
Assert-QualificationCase ($nativeOutline.status -ceq 'no-handle' -and $nativeOutline.windowClass -ceq 'unread' -and
    -not $nativeOutline.comboEditor -and -not $nativeOutline.classicItem) $true
Assert-QualificationCase $nativeOutline.Count 10
$nativeClosure=Import-QualificationDefinitions 'windows-amdnr-qualification-uia.ps1' @('Set-QualificationFilename')
Assert-QualificationCase ($nativeClosure -cmatch '\[RustyAmdNrQaNative\]::HasClosed\(\$oldOwnedDialog\)') $true

# Exercise the actual documented-ID spatial selector policy; do not simulate
# a Windows provider exposing a suitable writable Edit at runtime.
$selectors=@('Resolve-QualificationShellMatch','Get-QualificationFileLeafNames',
    'Resolve-QualificationShellFilename','Test-QualificationShellSaveDefault','Get-QualificationShellFixturePath',
    'Test-QualificationCanonicalPickerEligibility','Test-QualificationNamedSaveEligibility',
    'Resolve-QualificationNamedSaveMatch','Resolve-QualificationNamedSaveTypeMatch',
    'Test-QualificationSameNamedSaveTypeProof')
$selection=Import-QualificationDefinitions 'windows-amdnr-shell-picker.ps1' $selectors
. ([scriptblock]::Create($selection -join [Environment]::NewLine))

# The exact native helper above was compiled. Pure identity/style controls
# do not call any foreign process or assume that a real native dialog passed.
$proof=[IntPtr[]]@(11,12,13,14,15,71,72)
Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameProof($proof,[IntPtr[]]@(11,12,13,14,15,71,72))) $true
Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameProof($null,$proof)) $false
Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameProof([IntPtr[]]@(11,12,13,14,15),$proof)) $false
for ($i=0; $i -lt $proof.Length; $i++) {
    $changed=[IntPtr[]]$proof.Clone()
    $changed[$i]=[IntPtr]99
    Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameProof($changed,$proof)) $false
    $changed[$i]=[IntPtr]::Zero
    Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameProof($changed,$changed)) $false
}
$duplicate=[IntPtr[]]@(11,12,13,14,14,71,72)
Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameProof($duplicate,$duplicate)) $false
Assert-QualificationCase ([RustyAmdNrQaNative]::PickerEditStyleAllowed(0x40000000,$false)) $true
Assert-QualificationCase ([RustyAmdNrQaNative]::PickerEditStyleAllowed(0x40000800,$false)) $false
Assert-QualificationCase ([RustyAmdNrQaNative]::PickerEditStyleAllowed(0x40000800,$true)) $true
foreach ($save in @($false,$true)) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::PickerEditStyleAllowed(0x40000020,$save)) $false
    Assert-QualificationCase ([RustyAmdNrQaNative]::PickerEditStyleAllowed(0,$save)) $false
    Assert-QualificationCase ($null -eq [RustyAmdNrQaNative]::ResolveCanonicalPicker([IntPtr]::Zero,[IntPtr]::Zero,0,'Exact fixture',$save)) $true
}
# A zero/timeout from the synchronous click is not by itself failure or
# success. A rejected proof can never pass; a single admitted uncertain
# request may pass only with exact old closure and the expected ownership.
foreach ($status in @(0,1,2,3)) {
    foreach ($closed in @($false,$true)) {
        foreach ($owned in @($false,$true)) {
            foreach ($next in @($false,$true)) {
                $wanted=$status -in @(1,2) -and $closed -and $owned -and $next
                Assert-QualificationCase ([RustyAmdNrQaNative]::PickerTransitionAccepted($status,$closed,$owned,$next)) $wanted
            }
        }
    }
}
Assert-QualificationCase ([RustyAmdNrQaNative]::ObserveCanonicalPickerTransition([IntPtr]::Zero,[IntPtr]::Zero,0,$proof,'Exact next',2)) $false
$missing=@{idMatches=3;idOtherRoles=3;idEditRoles=0;idComboRoles=0;exactVisibleLabels=0;
    labelledOwnedAnchors=0;linkedEdits=0;readableMatches=0;writableMatches=0}
Assert-QualificationCase (Test-QualificationCanonicalPickerEligibility $missing) $true
Assert-QualificationCase (Test-QualificationCanonicalPickerEligibility $null) $false
foreach ($key in @('idEditRoles','idComboRoles','exactVisibleLabels','labelledOwnedAnchors','linkedEdits','readableMatches','writableMatches')) {
    $ambiguous=$missing.Clone()
    $ambiguous[$key]=1
    Assert-QualificationCase (Test-QualificationCanonicalPickerEligibility $ambiguous) $false
}
$wrong=$missing.Clone(); $wrong.idOtherRoles=2
Assert-QualificationCase (Test-QualificationCanonicalPickerEligibility $wrong) $false
$wrong.idMatches=0; $wrong.idOtherRoles=0
Assert-QualificationCase (Test-QualificationCanonicalPickerEligibility $wrong) $false


# Save-only observed provider: exactly one named Text paired with one Pane
# with native ComboBox handle. The pure match never calls native Windows.
$saveOutline=@{idMatches=0;idOtherRoles=0;idEditRoles=0;idComboRoles=0;exactVisibleLabels=1;
    labelledOwnedAnchors=0;linkedEdits=0;readableMatches=0;writableMatches=0}
Assert-QualificationCase (Test-QualificationNamedSaveEligibility $saveOutline) $true
foreach ($key in @('idMatches','idOtherRoles','idEditRoles','idComboRoles','labelledOwnedAnchors',
        'linkedEdits','readableMatches','writableMatches')) {
    $changed=$saveOutline.Clone(); $changed[$key]=1
    Assert-QualificationCase (Test-QualificationNamedSaveEligibility $changed) $false
}
foreach ($count in @(0,2)) {
    $changed=$saveOutline.Clone(); $changed.exactVisibleLabels=$count
    Assert-QualificationCase (Test-QualificationNamedSaveEligibility $changed) $false
}
Assert-QualificationCase (Test-QualificationNamedSaveEligibility $null) $false
$label=@{Node='owned-label';Name='PFM filename:';Role='ControlType.Text';Eligible=$true;Label=$null;NativeHandle=[IntPtr]::Zero}
$pane=@{Node='owned-pane';Name='PFM filename:';Role='ControlType.Pane';Eligible=$true;Label='owned-label';NativeHandle=[IntPtr]11}
$pair=Resolve-QualificationNamedSaveMatch @($label,$pane)
Assert-QualificationCase ($pair.Pane -ceq 'owned-pane' -and $pair.Label -ceq 'owned-label' -and
    $pair.NativeHandle -eq [IntPtr]11) $true
Assert-QualificationCase ($null -eq (Resolve-QualificationNamedSaveMatch @($label))) $true
Assert-QualificationCase ($null -eq (Resolve-QualificationNamedSaveMatch @($label,$pane,$pane))) $true
foreach ($change in @(@{Key='Eligible';Value=$false},@{Key='Name';Value='PFM filename'},
        @{Key='Label';Value='foreign-label'},@{Key='Label';Value=$null},@{Key='NativeHandle';Value=[IntPtr]::Zero},
        @{Key='NativeHandle';Value=$null},@{Key='Role';Value='ControlType.Edit'},@{Key='Node';Value='owned-label'})) {
    $changed=$pane.Clone(); $changed[$change.Key]=$change.Value
    Assert-QualificationCase ($null -eq (Resolve-QualificationNamedSaveMatch @($label,$changed))) $true
}
$foreignLabel=$label.Clone(); $foreignLabel.Eligible=$false
Assert-QualificationCase ($null -eq (Resolve-QualificationNamedSaveMatch @($foreignLabel,$pane))) $true
# Save type: the exact owned labeled Pane can identify the HWND of a native
# drop-down list, but UIA is not sufficient to establish that native role.
# Both roles are admitted by the same pure matcher and require the same
# native verify/selection proof exercised below.
$typeFilename=@{Pane='filename-pane';Label='filename-label';Native=[IntPtr[]]@(11,12,71,72)}
$typeLabel=@{Node='type-label';Name='Save as type:';Role='ControlType.Text';Eligible=$true}
$typePane=@{Node='type-pane';Name='Save as type:';Role='ControlType.Pane';Eligible=$true;
    Label='type-label';NativeHandle=[IntPtr]101}
$typeCombo=$typePane.Clone(); $typeCombo.Role='ControlType.ComboBox'
foreach ($selector in @($typePane,$typeCombo)) {
    foreach ($name in @('Save as type:','Save as type')) {
        $matchingLabel=$typeLabel.Clone(); $matchingLabel.Name=$name
        $matchingSelector=$selector.Clone(); $matchingSelector.Name=$name
        $match=Resolve-QualificationNamedSaveTypeMatch @($matchingLabel,$matchingSelector) $typeFilename
        Assert-QualificationCase $match.Reason 'uia-members-verified'
        Assert-QualificationCase ($match.Proof.Node -ceq 'type-pane' -and $match.Proof.Label -ceq 'type-label' -and
            $match.Proof.Native -eq [IntPtr]101 -and $match.Proof.Role -ceq $selector.Role -and
            $match.Proof.Name -ceq $name) $true
        $reverse=Resolve-QualificationNamedSaveTypeMatch @($matchingSelector,$matchingLabel) $typeFilename
        Assert-QualificationCase (Test-QualificationSameNamedSaveTypeProof $match.Proof $reverse.Proof) $true
    }
}
$acceptedType=(Resolve-QualificationNamedSaveTypeMatch @($typeLabel,$typePane) $typeFilename).Proof
foreach ($change in @(
    @{Key='Name';Value='Save as type';Reason='uia-label-relationship-unverified'},
    @{Key='Name';Value='save as type:';Reason='uia-label-relationship-unverified'},
    @{Key='Label';Value='unrelated-label';Reason='uia-label-relationship-unverified'},
    @{Key='Label';Value=$null;Reason='uia-label-relationship-unverified'},
    @{Key='Node';Value='filename-pane';Reason='uia-distinct-members-unverified'},
    @{Key='Node';Value='filename-label';Reason='uia-distinct-members-unverified'},
    @{Key='Node';Value='type-label';Reason='uia-distinct-members-unverified'},
    @{Key='Node';Value=$null;Reason='uia-distinct-members-unverified'},
    @{Key='Eligible';Value=$false;Reason='uia-member-scope-unverified'},
    @{Key='NativeHandle';Value=[IntPtr]::Zero;Reason='uia-native-handle-unverified'},
    @{Key='NativeHandle';Value=[IntPtr]11;Reason='uia-native-handle-unverified'},
    @{Key='NativeHandle';Value=[IntPtr]12;Reason='uia-native-handle-unverified'},
    @{Key='NativeHandle';Value=101;Reason='uia-native-handle-unverified'},
    @{Key='NativeHandle';Value=$null;Reason='uia-native-handle-unverified'},
    @{Key='Role';Value='ControlType.Edit';Reason='uia-selector-missing'},
    @{Key='Role';Value='ControlType.Custom';Reason='uia-selector-missing'},
    @{Key='Role';Value='controltype.Pane';Reason='uia-selector-missing'})) {
    $changed=$typePane.Clone(); $changed[$change.Key]=$change.Value
    $result=Resolve-QualificationNamedSaveTypeMatch @($typeLabel,$changed) $typeFilename
    Assert-QualificationCase ($null -eq $result.Proof) $true
    Assert-QualificationCase $result.Reason $change.Reason
}
foreach ($change in @(
    @{Key='Name';Value='PFM filename:';Reason='uia-label-relationship-unverified'},
    @{Key='Node';Value='filename-pane';Reason='uia-distinct-members-unverified'},
    @{Key='Node';Value='filename-label';Reason='uia-distinct-members-unverified'},
    @{Key='Eligible';Value=$false;Reason='uia-member-scope-unverified'},
    @{Key='Role';Value='ControlType.Custom';Reason='uia-label-missing'})) {
    $changed=$typeLabel.Clone(); $changed[$change.Key]=$change.Value
    $result=Resolve-QualificationNamedSaveTypeMatch @($changed,$typePane) $typeFilename
    Assert-QualificationCase ($null -eq $result.Proof) $true
    Assert-QualificationCase $result.Reason $change.Reason
}
$extra=$typePane.Clone(); $extra.Eligible=$false
$decoy=@{Node='decoy';Name='Save as type:';Role='ControlType.Custom';Eligible=$true}
foreach ($case in @(
    @{Candidates=@($typeLabel,$typePane,$typeCombo);Reason='uia-selector-ambiguous'},
    @{Candidates=@($typeLabel,$typePane,$extra);Reason='uia-selector-ambiguous'},
    @{Candidates=@($typeLabel,$typeLabel,$typePane);Reason='uia-label-ambiguous'},
    @{Candidates=@($typeLabel,$typePane,$typePane);Reason='uia-selector-ambiguous'},
    @{Candidates=@($typeLabel,$typePane,$decoy);Reason='uia-distinct-members-unverified'},
    @{Candidates=@($typeLabel);Reason='uia-selector-missing'},
    @{Candidates=@($typePane);Reason='uia-label-missing'})) {
    $result=Resolve-QualificationNamedSaveTypeMatch $case.Candidates $typeFilename
    Assert-QualificationCase ($null -eq $result.Proof) $true
    Assert-QualificationCase $result.Reason $case.Reason
}
Assert-QualificationCase ($null -eq (Resolve-QualificationNamedSaveTypeMatch @($typeLabel,$typePane) $null).Proof) $true
Assert-QualificationCase (Test-QualificationSameNamedSaveTypeProof $null $null) $true
Assert-QualificationCase (Test-QualificationSameNamedSaveTypeProof $acceptedType $null) $false
Assert-QualificationCase (Test-QualificationSameNamedSaveTypeProof $null $acceptedType) $false
foreach ($change in @(@{Key='Native';Value=[IntPtr]102},@{Key='Node';Value='replacement'},
    @{Key='Label';Value='replacement'},@{Key='Role';Value='ControlType.ComboBox'},@{Key='Name';Value='Save as type'})) {
    $changed=$acceptedType.Clone(); $changed[$change.Key]=$change.Value
    Assert-QualificationCase (Test-QualificationSameNamedSaveTypeProof $changed $acceptedType) $false
}
$saveProof=[IntPtr[]]@(11,12,71,72)
Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameNamedSaveProof($saveProof,$saveProof)) $true
for ($i=0;$i -lt $saveProof.Length;$i++) {
    $changed=[IntPtr[]]$saveProof.Clone(); $changed[$i]=[IntPtr]99
    Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameNamedSaveProof($changed,$saveProof)) $false
    $changed[$i]=[IntPtr]::Zero
    Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameNamedSaveProof($changed,$changed)) $false
}
$duplicate=[IntPtr[]]@(11,11,71,72)
Assert-QualificationCase ([RustyAmdNrQaNative]::PickerSameNamedSaveProof($duplicate,$duplicate)) $false
$leaf='rusty-mix-output.pfm'; $full='C:\synthetic-fixture\rusty-mix-output.pfm'
foreach ($value in @($leaf,$full)) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSaveValueEquals($value,$leaf,$full)) $true
}
foreach ($value in @('','rusty-mix-output.pfm.exe','RUSTY-MIX-OUTPUT.PFM',
        'C:\other\rusty-mix-output.pfm','rusty-mix-output.pfm ')) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSaveValueEquals($value,$leaf,$full)) $false
}
Assert-QualificationCase ($null -eq [RustyAmdNrQaNative]::ResolveNamedSavePicker([IntPtr]::Zero,[IntPtr]::Zero,0,
    'Save as a new RGB PFM (no overwrite)',[IntPtr]::Zero)) $true
Assert-QualificationCase ($null -eq [RustyAmdNrQaNative]::ResolveNamedSavePicker([IntPtr]11,[IntPtr]12,71,
    'Choose the reference PFM before denoising',[IntPtr]13)) $true
Assert-QualificationCase ([RustyAmdNrQaNative]::InvokeNamedSavePicker([IntPtr]::Zero,[IntPtr]::Zero,0,
    'Save as a new RGB PFM (no overwrite)',$saveProof,$leaf,$full)) 0
Assert-QualificationCase ([RustyAmdNrQaNative]::ObserveNamedSavePickerTransition([IntPtr]::Zero,[IntPtr]::Zero,0,$saveProof,2)) $false

$opened='reference-4bb44cf2c67444efb939e274aaec258f.pfm'
$names=Get-QualificationFileLeafNames $opened
$allowed=@{Owned=$true;Enabled=$true;Name=$names[1];Role='ControlType.ListItem';Node='actual synthetic list item'}
$wrongName=@{Owned=$true;Enabled=$true;Name=$names[1]+'.exe';Role='ControlType.ListItem'}
$wrongRole=@{Owned=$true;Enabled=$true;Name=$names[1];Role='ControlType.Edit'}
$wrongWindow=@{Owned=$false;Enabled=$true;Name=$names[1];Role='ControlType.ListItem'}
$disabled=@{Owned=$true;Enabled=$false;Name=$names[1];Role='ControlType.ListItem'}
$role=@('ControlType.ListItem','ControlType.DataItem')
Assert-QualificationCase (Resolve-QualificationShellMatch @($wrongName,$wrongRole,$wrongWindow,$disabled,$allowed) $names $role).Node 'actual synthetic list item'
Assert-QualificationCase ($null -eq (Resolve-QualificationShellMatch @($wrongName,$wrongRole,$wrongWindow,$disabled) $names $role)) $true
try { Resolve-QualificationShellMatch @($allowed,$allowed) $names $role; throw 'Accepted duplicate file candidates.' }
catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'native-shell-control-ambiguous' }
foreach ($bad in @('../reference.pfm','reference.pfm.exe','..','some folder.pfm',('reference.pfm'+[char]10))) {
    try { Get-QualificationFileLeafNames $bad; throw 'Accepted unscoped name.' }
    catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'native-shell-fixture-invalid' }
}
if ([Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT) {
    Assert-QualificationCase (Get-QualificationShellFixturePath ('D:\qa\'+$opened) 'D:\qa') $opened
    try { Get-QualificationShellFixturePath ('D:\elsewhere\'+$opened) 'D:\qa'; throw 'Accepted outside folder.' }
    catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'native-shell-fixture-invalid' }
}
. (Join-Path $PSScriptRoot 'windows-amdnr-shell-picker-fixture.ps1')
$expectedLeaf='rusty-mix-output.pfm'
$expectedPath='D:\qa\'+$expectedLeaf
Assert-QualificationCase (Test-QualificationShellSaveDefault $expectedLeaf $expectedLeaf $expectedPath) $true
Assert-QualificationCase (Test-QualificationShellSaveDefault $expectedPath $expectedLeaf $expectedPath) $true
foreach ($wrongSave in @('', 'D:\elsewhere\rusty-mix-output.pfm', 'computed-original.pfm')) {
    Assert-QualificationCase (Test-QualificationShellSaveDefault $wrongSave $expectedLeaf $expectedPath) $false
}

$probeCode=(Import-QualificationDefinitions 'windows-amdnr-shell-picker.ps1' @(
    'Use-QualificationShellPicker','Find-QualificationShellFilename','Confirm-QualificationShellFilename',
    'Read-QualificationShellEditOutline',
    'Invoke-QualificationShellControl','Find-QualificationShellFolderMarker')) -join [Environment]::NewLine
Assert-QualificationCase ($probeCode -cmatch '(SendInput|::Press\(|::Type\(|FilenameAccessKey|SendKeys|Clipboard)') $false
Assert-QualificationCase ([regex]::Matches($probeCode,'\.SetValue\(').Count) 1

$diagnosticCode=(Import-QualificationDefinitions 'windows-amdnr-shell-picker.ps1' @(
    'Get-QualificationShellIdBucket','Get-QualificationShellNameBucket','Get-QualificationShellRoleBucket',
    'Read-QualificationShellAncestorOutline','Read-QualificationShellNativeOutline','Read-QualificationShellCandidate',
    'ConvertTo-QualificationShellCandidateCode','Get-QualificationShellDiagnosticElapsed',
    'Test-QualificationShellDiagnosticBudget','Read-QualificationShellProviderOutline')) -join [Environment]::NewLine
Assert-QualificationCase ($diagnosticCode -cmatch '(SendInput|::Press\(|::Type\(|FilenameAccessKey|SendKeys|Clipboard|\.SetValue\(|\.Invoke\(|\.Current\.Value|\.SetFocus\()') $false
Assert-QualificationCase ($diagnosticCode -cmatch '::ObserveFilenameControl\(' -and
    $diagnosticCode -cmatch 'if \(\$nodes.Count -ge 32\)') $true
Assert-QualificationCase ($probeCode -cmatch '\$value\.SetValue\(\$Path\)' -and
    $probeCode -cmatch '\$invoke\.Invoke\(\)' -and $probeCode -cmatch '::HasClosed\(\$ownedHandle\)') $true
# Make sure the only mutation is in the Open branch, not the Save receipt.
$pickerTokens=$null; $pickerErrors=$null
$pickerAst=[System.Management.Automation.Language.Parser]::ParseInput($probeCode,[ref]$pickerTokens,[ref]$pickerErrors)
Assert-QualificationCase (@($pickerErrors).Count) 0
$setter=$pickerAst.Find({param($node)
    $node -is [System.Management.Automation.Language.InvokeMemberExpressionAst] -and
    $node.Member.Value -ceq 'SetValue'
},$true)
$branch=$setter
$guard=$setter.Parent
for ($depth=0; $depth -lt 8 -and $null -ne $guard -and
    $guard -isnot [System.Management.Automation.Language.IfStatementAst]; $depth++) {
    $branch=$guard
    $guard=$guard.Parent
}
Assert-QualificationCase ($guard -is [System.Management.Automation.Language.IfStatementAst] -and
    $guard.ElseClause -eq $branch -and $guard.Clauses[0].Item1.Extent.Text -ceq '$save') $true
Assert-QualificationCase ($null -eq $pickerAst.Find({param($node)
    $node -is [System.Management.Automation.Language.StringConstantExpressionAst] -and
    $node.Value -ceq 'This PC'
},$true)) $true

# Exercise the real hash oracle with valid and different on-disk PFMs.
# A reported refusal is not enough if a replacement actually occurred.
. (Join-Path $PSScriptRoot 'windows-amdnr-qualification-fixture.ps1')
$fixture=Join-Path ([IO.Path]::GetTempPath()) ('rusty-pfm-collision-test-'+[Guid]::NewGuid().ToString('N'))
$null=[IO.Directory]::CreateDirectory($fixture)
try {
    $target=Join-Path $fixture 'saved.pfm'
    $sentinel=Join-Path $fixture 'marker.pfm'
    $backup=Join-Path $fixture 'computed.pfm'
    Write-QualificationPfm $sentinel @(@(.1,.2,.3),@(.2,.2,.2),@(.3,.4,.5),@(.5,.6,.7))
    Write-QualificationPfm $backup @(@(.3,.2,.1),@(.1,.2,.3),@(.4,.4,.4),@(.5,.6,.8))
    $computedHash=Get-QualificationHash $backup
    $sentinelHash=Get-QualificationHash $sentinel
    Assert-QualificationCase ($computedHash -cne $sentinelHash) $true
    [IO.File]::Copy($sentinel,$target,$false)
    $facts=@{RefusalObserved=$true; SeedVerified=$true; ExpectedComputedHash=$computedHash;
        ExpectedSentinelHash=$sentinelHash; DestinationHash=(Get-QualificationHash $target);
        SentinelSourceHash=(Get-QualificationHash $sentinel); BackupHash=(Get-QualificationHash $backup)}
    Assert-QualificationCollisionOutcome @facts

    # Simulate the precise regression: rerunning the same inputs wrote the
    # byte-for-byte original computed result rather than preserving the seed.
    [IO.File]::Copy($backup,$target,$true)
    $overwritten=$facts.Clone()
    $overwritten.DestinationHash=Get-QualificationHash $target
    Assert-QualificationCase ($overwritten.DestinationHash -ceq $computedHash) $true
    try { Assert-QualificationCollisionOutcome @overwritten; throw 'Detected refusal text but missed an actual replacement.' }
    catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'output-collision-mutated-files' }

    $identical=$facts.Clone(); $identical.ExpectedSentinelHash=$computedHash; $identical.DestinationHash=$computedHash
    try { Assert-QualificationCollisionOutcome @identical; throw 'Accepted an indistinguishable sentinel.' }
    catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'output-collision-fixture-not-distinct' }
    foreach ($flag in @('RefusalObserved','SeedVerified')) {
        $unobserved=$facts.Clone(); $unobserved[$flag]=$false
        try { Assert-QualificationCollisionOutcome @unobserved; throw 'Accepted unobserved evidence.' }
        catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'output-collision-not-refused' }
    }
    foreach ($key in @('SentinelSourceHash','BackupHash')) {
        $modified=$facts.Clone()
        $modified[$key]=if ($key -ceq 'BackupHash') {$sentinelHash} else {$computedHash}
        try { Assert-QualificationCollisionOutcome @modified; throw 'Accepted a changed source or backup.' }
        catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'output-collision-mutated-files' }
    }
} finally { [IO.Directory]::Delete($fixture,$true) }
# Retain a separate receipt only for a completed first spatial operation.
# Real synthetic PFM reads provide the actual numeric and digest evidence;
# picker records below are synthetic policy controls, not installed UI proof.
$firstSpatialFixture=Join-Path ([IO.Path]::GetTempPath()) ('rusty-pfm-first-witness-'+[Guid]::NewGuid().ToString('N'))
$null=[IO.Directory]::CreateDirectory($firstSpatialFixture)
try {
    [double[][]]$before=@(@(1.0,.2,.1),@(.2,1.0,.3),@(.2,.3,.1),@(.4,.5,.2))
    [double[][]]$denoised=@(@(.2,1.0,.4),@(.2,.3,1.0),@(.1,.2,.9),@(.7,.2,.5))
    [double[][]]$oracle=@(
        @(1.359864657246183,.4667222830892061,.2130747507487729),
        @(.1676138739019049,.5793454111761912,.5101447691861907),
        @(.16341762410463434,.25829466932164097,.30556877585203807),
        @(.44402920192964523,.36303320932753397,.2646819994280498))
    $inputOne=Join-Path $firstSpatialFixture 'first.pfm'
    $inputTwo=Join-Path $firstSpatialFixture 'second.pfm'
    $resultPath=Join-Path $firstSpatialFixture 'computed.pfm'
    Write-QualificationPfm $inputOne $before
    Write-QualificationPfm $inputTwo $denoised
    Write-QualificationPfm $resultPath $oracle
    $initialHashes=@((Get-QualificationHash $inputOne),(Get-QualificationHash $inputTwo))
    $image=Test-QualificationPfm $resultPath $before $denoised .65 .25
    $afterHashes=@((Get-QualificationHash $inputOne),(Get-QualificationHash $inputTwo))
    $open=@{state='owned-filename-value-and-open';fixtureAdmitted=$true;namedActionInvoked=$true;closed=$true;
        typed=$false;collisionSeeded=$false;collisionSentinelVerified=$false;filenameValueSet=$true;filenameReadBack=$true}
    $save=@{state='owned-shell-save-accepted';fixtureAdmitted=$true;namedActionInvoked=$true;closed=$true;
        typed=$false;collisionSeeded=$false;collisionSentinelVerified=$false;filenameValueSet=$false;filenameReadBack=$false;
        saveDefaultMatched=$true;folderWitness=$true;canonicalNative=$true;canonicalSaveLabel=$true;
        canonicalAction='returned-transition';saveDefaultRead='combo-stem-pfm-type-match';saveTypeProof='exact-pfm-selection';
        saveTypeOutline=@{paneRoles=1;comboRoles=0;textRoles=1;otherRoles=0;Raw='private-marker'};
        providerOutline=@{Raw='private-marker'};filenameProvider=@{Raw='private-marker'}}
    $image.Raw='private-marker'
    $facts=@{Pickers=@($open,$open.Clone(),$save);Image=$image;WarpReportVerified=$true;
        ExpectedInputHashes=$initialHashes;ObservedInputHashes=$afterHashes}
    $witness=Get-QualificationFirstSpatialWitness @facts
    Assert-QualificationCase ($null -ne $witness) $true
    Assert-QualificationCase ($witness.sha256 -ceq $image.sha256 -and $witness.backend -ceq 'warp' -and $witness.nativeReportVerified -and
        $witness.channelsChecked -eq 12 -and $witness.bytes -eq 60 -and $witness.nativeDialogs -eq 3 -and
        $witness.inputFilesUnchanged -and $witness.outputDistinctFromInputs) $true
    Assert-QualificationCase ($witness.save.saveTypeProof -ceq 'exact-pfm-selection' -and
        $witness.save.saveTypeOutline.paneRoles -eq 1 -and $witness.save.saveTypeOutline.comboRoles -eq 0 -and
        $witness.save.saveDefaultMatched -and $witness.save.folderWitness -and $witness.save.closed -and
        -not $witness.save.collisionSeeded -and -not $witness.save.typed) $true
    $json=$witness | ConvertTo-Json -Depth 6 -Compress
    Assert-QualificationCase ([Text.Encoding]::UTF8.GetByteCount($json) -le 768) $true
    Assert-QualificationCase ($json.Contains('private-marker') -or $json.Contains($firstSpatialFixture) -or
        $json.Contains($initialHashes[0]) -or $json.Contains($initialHashes[1])) $false

    foreach ($variant in @('combo-type','combo-full','edit-full','canonical','uia')) {
        $s=$save.Clone()
        switch -CaseSensitive ($variant) {
            'combo-type' { $s.saveTypeOutline=@{paneRoles=0;comboRoles=1;textRoles=1;otherRoles=0};$s.canonicalAction='uncertain-transition' }
            'combo-full' { $s.saveDefaultRead='combo-match';$s.saveTypeProof='not-requested';$s.saveTypeOutline=$null }
            'edit-full' { $s.saveDefaultRead='edit-match';$s.saveTypeProof='not-requested';$s.saveTypeOutline=$null }
            'canonical' { $s.canonicalSaveLabel=$false;$s.saveDefaultRead='not-read';$s.saveTypeProof='not-requested';$s.saveTypeOutline=$null }
            'uia' { $s.canonicalNative=$false;$s.canonicalSaveLabel=$false;$s.canonicalAction='not-requested';$s.saveDefaultRead='not-read';$s.saveTypeProof='not-requested';$s.saveTypeOutline=$null }
        }
        $case=$facts.Clone(); $case.Pickers=@($open,$open.Clone(),$s)
        $proof=Get-QualificationFirstSpatialWitness @case
        Assert-QualificationCase ($null -ne $proof -and $proof.save.canonicalAction -ceq $s.canonicalAction -and
            $proof.save.saveDefaultRead -ceq $s.saveDefaultRead -and $proof.save.saveTypeProof -ceq $s.saveTypeProof) $true
    }
    $failure=$facts.Clone();$failure.WarpReportVerified=$false
    Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    foreach ($key in @('Pickers','Image','ExpectedInputHashes','ObservedInputHashes')) {
        $failure=$facts.Clone();$failure[$key]=$null
        Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    }
    $failure=$facts.Clone();$failure.Pickers=@($open,$open.Clone())
    Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    $failure=$facts.Clone();$failure.Pickers=@($open,$open.Clone(),$save,$save)
    Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    foreach ($i in @(0,1)) {
        $failure=$facts.Clone();$hashes=$afterHashes.Clone();$hashes[$i]=$image.sha256;$failure.ObservedInputHashes=$hashes
        Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
        $failure=$facts.Clone();$same=$image.Clone();$same.sha256=$initialHashes[$i];$failure.Image=$same
        Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    }
    foreach ($change in @(@{Key='width';Value=1},@{Key='height';Value=1},@{Key='channelsChecked';Value=11},
        @{Key='bytes';Value=59},@{Key='sha256';Value='private-marker'})) {
        $failure=$facts.Clone();$bad=$image.Clone();$bad[$change.Key]=$change.Value;$failure.Image=$bad
        Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    }
    foreach ($change in @(@{Key='fixtureAdmitted';Value=$false},@{Key='namedActionInvoked';Value=$false},
        @{Key='closed';Value=$false},@{Key='typed';Value=$true},@{Key='filenameValueSet';Value=$false},
        @{Key='filenameReadBack';Value=$false},@{Key='state';Value='private-marker'})) {
        $failure=$facts.Clone();$bad=$open.Clone();$bad[$change.Key]=$change.Value;$failure.Pickers=@($bad,$open.Clone(),$save)
        Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    }
    foreach ($change in @(@{Key='fixtureAdmitted';Value=$false},@{Key='namedActionInvoked';Value=$false},
        @{Key='closed';Value=$false},@{Key='typed';Value=$true},@{Key='collisionSeeded';Value=$true},
        @{Key='collisionSentinelVerified';Value=$true},@{Key='folderWitness';Value=$false},
        @{Key='saveDefaultMatched';Value=$false},@{Key='filenameValueSet';Value=$true},
        @{Key='filenameReadBack';Value=$true},@{Key='canonicalNative';Value=$false},
        @{Key='canonicalSaveLabel';Value=$false},@{Key='canonicalAction';Value='returned'},
        @{Key='saveDefaultRead';Value='private-marker'},@{Key='saveTypeProof';Value='uia-selector-missing'},
        @{Key='saveTypeOutline';Value=@{paneRoles=1;comboRoles=1;textRoles=1;otherRoles=0}},
        @{Key='saveTypeOutline';Value=@{paneRoles=1;comboRoles=0;textRoles=0;otherRoles=0}},
        @{Key='saveTypeOutline';Value=$null},@{Key='state';Value='owned-dialog-pending'})) {
        $failure=$facts.Clone();$bad=$save.Clone();$bad[$change.Key]=$change.Value;$failure.Pickers=@($open,$open.Clone(),$bad)
        Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    }
    # A scalar must have the producer's actual type, not merely coerce
    # to equal the expected value or compare true against a collection.
    foreach ($key in @('width','height','channelsChecked','bytes')) {
        foreach ($badValue in @(@{V=@($image[$key],$image[$key])},@{V=[string]$image[$key]},@{V=$true},@{V=[long]$image[$key]})) {
            $failure=$facts.Clone();$bad=$image.Clone();$bad[$key]=$badValue.V;$failure.Image=$bad
            Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
        }
    }
    foreach ($key in @('paneRoles','comboRoles','textRoles','otherRoles')) {
        foreach ($badValue in @(@{V=@($save.saveTypeOutline[$key],$save.saveTypeOutline[$key])},
            @{V=[string]$save.saveTypeOutline[$key]},@{V=($save.saveTypeOutline[$key] -eq 1)},
            @{V=[long]$save.saveTypeOutline[$key]})) {
            $failure=$facts.Clone();$bad=$save.Clone();$bad.saveTypeOutline=$save.saveTypeOutline.Clone()
            $bad.saveTypeOutline[$key]=$badValue.V;$failure.Pickers=@($open,$open.Clone(),$bad)
            Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
        }
    }
    foreach ($i in @(0,1,2)) {
        $failure=$facts.Clone();$pickers=$facts.Pickers.Clone();$bad=$pickers[$i].Clone()
        $bad.state=@($bad.state,$bad.state);$pickers[$i]=$bad;$failure.Pickers=$pickers
        Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    }
    foreach ($badValue in @(@{V='true'},@{V='false'},@{V=1},@{V=@($true,$false)})) {
        $failure=$facts.Clone();$failure.WarpReportVerified=$badValue.V
        Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    }
    foreach ($key in @('ExpectedInputHashes','ObservedInputHashes')) {
        $failure=$facts.Clone();$bad=$facts[$key].Clone();$bad[0]=@($bad[0],$bad[0]);$failure[$key]=$bad
        Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    }

    # A changed real input hash must not be projected into a success witness.
    [IO.File]::Delete($inputOne)
    Write-QualificationPfm $inputOne $denoised
    $failure=$facts.Clone();$failure.ObservedInputHashes=@((Get-QualificationHash $inputOne),(Get-QualificationHash $inputTwo))
    Assert-QualificationCase ($failure.ObservedInputHashes[0] -cne $initialHashes[0]) $true
    Assert-QualificationCase ($null -eq (Get-QualificationFirstSpatialWitness @failure)) $true
    # Real first-milestone failure: a copied input is not a computed output.
    $badOutput=Join-Path $firstSpatialFixture 'bad.pfm'
    Write-QualificationPfm $badOutput $denoised
    try { $null=Test-QualificationPfm $badOutput $before $denoised .65 .25; throw 'Accepted uncomputed output.' }
    catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'pfm-output-sample' }
    # A later failure is still unverified and cannot erase the separate proof.
    $partial=@{status='unverified';image=$null;firstSpatialWitness=$witness}
    try {
        Assert-QualificationCollisionOutcome -RefusalObserved $false -SeedVerified $false -ExpectedComputedHash $image.sha256
        throw 'Accepted unverified collision.'
    } catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'output-collision-not-refused' }
    Assert-QualificationCase ($partial.status -ceq 'unverified' -and $null -eq $partial.image -and
        ($partial.firstSpatialWitness | ConvertTo-Json -Depth 6 -Compress) -ceq $json) $true
} finally { [IO.Directory]::Delete($firstSpatialFixture,$true) }

Assert-QualificationCase ($probeCode -cmatch '\[IO\.File\]::Copy\(\$Marker,\$Path,\$false\)') $true

# Exercise only the bounded diagnostic formatter; these synthetic captions
# never stand in for an installed WARP result.
$warpRecipe='AMDNR image stages'
$category=Get-QualificationWarpFailure ($warpRecipe+': The graphics stage did not return the exact requested backend proof.') $warpRecipe
Assert-QualificationCase $category.category 'stage-backend-proof-invalid'
Assert-QualificationCase ($null -eq $category.win32) $true
$launchFailure=$warpRecipe+': Could not start the exact Windows executable in its job: '+$needle+' (os error 5)'
$category=Get-QualificationWarpFailure $launchFailure $warpRecipe
Assert-QualificationCase $category.category 'stage-launch-failed'
Assert-QualificationCase $category.win32 5
Assert-QualificationCase (($category | ConvertTo-Json -Compress).Contains($needle)) $false
foreach ($unexpected in @(
    $launchFailure.Replace($warpRecipe,'Other component')
    $launchFailure.Replace('(os error 5)','(os error 65536)')
    ($launchFailure+[char]10)
    ($warpRecipe+': The graphics stage did not return the exact requested backend proof. '+$needle)
    ($warpRecipe+': Microsoft WARP software Direct3D passed 282 checked samples (vendor 1414).')
)) {
    Assert-QualificationCase ($null -eq (Get-QualificationWarpFailure $unexpected $warpRecipe)) $true
}
Assert-QualificationCase (Get-QualificationFailureCode ([Exception]::new('warp-verification-returned-failure'))) 'warp-verification-returned-failure'

# Only the exact canonical child can provide an alternate read. A conflicting,
# truncated, malformed, or already matching combo must never use that path.
foreach ($outcome in @('empty','unavailable')) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::CanReadNamedSaveEdit($outcome)) $true
}
foreach ($outcome in @('match','conflict','invalid','ownership-unverified','unknown','')) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::CanReadNamedSaveEdit($outcome)) $false
}
foreach ($outcome in @('combo-match','edit-match')) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveReadMatch($outcome)) $true
}
foreach ($outcome in @('combo-conflict','combo-invalid','combo-empty-edit-unverified','edit-empty','edit-conflict','edit-invalid','edit-unavailable','ownership-unverified','')) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveReadMatch($outcome)) $false
}
# Raw conflict categories never admit Save, even when a separate type
# handle was found. No provider text escapes in the receipt.
$diagnosticLeaf='rusty-mix-output.pfm'
$diagnosticPath='C:\owned\rusty-mix-output.pfm'
foreach ($case in @(
    @('rusty-mix-output','conflict-leaf-stem'),
    @('C:\owned\rusty-mix-output','conflict-path-stem'),
    @('rusty-mix-output.pfm.pfm','conflict-duplicate-extension'),
    @('PFM filename:','conflict-label'),
    @('RUSTY-MIX-OUTPUT.PFM','conflict-case'),
    @('"rusty-mix-output.pfm"','conflict-quoted'),
    @('arbitrary-private-provider-value','conflict')
)) {
    $category=[RustyAmdNrQaNative]::NamedSaveConflictDisposition($case[0],$diagnosticLeaf,$diagnosticPath)
    Assert-QualificationCase $category $case[1]
    Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveConflict($category)) $true
    Assert-QualificationCase ([RustyAmdNrQaNative]::CanReadNamedSaveEdit($category)) $false
    Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveReadMatch('combo-'+$category)) $false
    Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveReadMatch('edit-'+$category)) $false
}
foreach ($notConflict in @('','match','invalid','empty','unavailable','ownership-unverified')) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveConflict($notConflict)) $false
}
Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSaveDefaultDisposition([IntPtr]::Zero,[IntPtr]::Zero,0,
    'Save as a new RGB PFM (no overwrite)',$saveProof,$leaf,$full)) 'ownership-unverified'
$pfmType='RGB Portable Float Map (*.pfm)'
Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSavePfmTypeSelectionMatches(1,0,$pfmType)) $true
foreach ($bad in @('RGB Portable Float Map','RGB Portable Float Map (*.PFM)','All files (*.*)',($pfmType+' '))) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSavePfmTypeSelectionMatches(1,0,$bad)) $false
}
Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSavePfmTypeSelectionMatches(0,0,$pfmType)) $false
Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSavePfmTypeSelectionMatches(2,0,$pfmType)) $false
Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSavePfmTypeSelectionMatches(1,1,$pfmType)) $false
Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSavePfmTypeSelectionMatches(1,[UInt64]::MaxValue,$pfmType)) $false
$typeHandle=[IntPtr]101
foreach ($bad in @('combo-conflict-leaf-stem','combo-stem-pfm-type-unverified','combo-match','edit-match',
        'combo-conflict-path-stem','combo-conflict-duplicate-extension','ownership-unverified')) {
    Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveQualifiedMatch($bad,$typeHandle)) $false
}
Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveQualifiedMatch('combo-match',[IntPtr]::Zero)) $true
Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveQualifiedMatch('combo-stem-pfm-type-match',[IntPtr]::Zero)) $false
Assert-QualificationCase ([RustyAmdNrQaNative]::IsNamedSaveQualifiedMatch('combo-stem-pfm-type-match',$typeHandle)) $true
Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSaveQualifiedDisposition([IntPtr]::Zero,[IntPtr]::Zero,0,
    'Save as a new RGB PFM (no overwrite)',$saveProof,$leaf,$full,$typeHandle)) 'ownership-unverified'
$reason=''
Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSaveQualifiedDisposition([IntPtr]::Zero,[IntPtr]::Zero,0,
    'Save as a new RGB PFM (no overwrite)',$saveProof,$leaf,$full,$typeHandle,[ref]$reason)) 'ownership-unverified'
Assert-QualificationCase $reason 'native-filename-stem-unverified'
Assert-QualificationCase ([RustyAmdNrQaNative]::NamedSaveQualifiedDisposition([IntPtr]::Zero,[IntPtr]::Zero,0,
    'Save as a new RGB PFM (no overwrite)',$saveProof,$leaf,$full,[IntPtr]::Zero,[ref]$reason)) 'ownership-unverified'
Assert-QualificationCase $reason 'type-not-requested'
Assert-QualificationCase ([RustyAmdNrQaNative]::InvokeNamedSavePicker([IntPtr]::Zero,[IntPtr]::Zero,0,
    'Save as a new RGB PFM (no overwrite)',$saveProof,$leaf,$full,$typeHandle)) 0
# The outline reports only bounded role counts, excluding irrelevant, disabled,
# or out-of-scope candidates. No provider name/value/native identities escape.
$outlineFn=(Import-QualificationDefinitions 'windows-amdnr-shell-picker.ps1' @('Get-QualificationSaveTypeOutline')) -join [Environment]::NewLine
. ([scriptblock]::Create($outlineFn))
$typeNames=@('Save as type:','Save as type')
$outlineCandidates=@(
    @{Name='Save as type:';Role='ControlType.Text';Owned=$true;Enabled=$true;Raw='private-fixture-value'},
    @{Name='Save as type:';Role='ControlType.Pane';Owned=$true;Enabled=$true;Raw='private-fixture-value'},
    @{Name='Save as type';Role='ControlType.ComboBox';Owned=$true;Enabled=$true},
    @{Name='Save as type';Role='ControlType.Custom';Owned=$true;Enabled=$true},
    @{Name='Save as type';Role='ControlType.ComboBox';Owned=$false;Enabled=$true},
    @{Name='Save as type';Role='ControlType.ComboBox';Owned=$true;Enabled=$false},
    @{Name='PFM filename:';Role='ControlType.ComboBox';Owned=$true;Enabled=$true},
    @{Name='save as type:';Role='ControlType.ComboBox';Owned=$true;Enabled=$true})
$typeOutline=Get-QualificationSaveTypeOutline $outlineCandidates $typeNames
Assert-QualificationCase $typeOutline.Keys.Count 4
foreach ($key in @('textRoles','comboRoles','paneRoles','otherRoles')) {
    Assert-QualificationCase $typeOutline[$key] 1
}
Assert-QualificationCase (($typeOutline | ConvertTo-Json -Compress) -cmatch 'private-fixture-value|Save as type|PFM filename') $false
Write-Output 'Internal AMDNR QA privacy, registered discovery, exact WARP receipt, owned filename and Save type proof, scoped wait, picker closure and distinct-byte no-overwrite oracle passed.'
