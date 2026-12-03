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
    'Read-QualificationReceipt','Assert-QualificationPlain','Get-QualificationHash')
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
$nativeClosure=Import-QualificationDefinitions 'windows-amdnr-qualification-uia.ps1' @('Set-QualificationFilename')
Assert-QualificationCase ($nativeClosure -cmatch '\[RustyAmdNrQaNative\]::HasClosed\(\$oldOwnedDialog\)') $true

# Exercise the actual no-edit spatial selector policy; do not simulate an
# installed Shell provider or assume it exposes a particular role.
$selection=Import-QualificationDefinitions 'windows-amdnr-shell-picker.ps1' @(
    'Resolve-QualificationShellMatch','Get-QualificationFileLeafNames','Use-QualificationShellPicker',
    'Enter-QualificationScratchInShell','Invoke-QualificationShellControl','Get-QualificationShellFixturePath')
. ([scriptblock]::Create($selection -join [Environment]::NewLine))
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
$probeCode=$selection -join [Environment]::NewLine
Assert-QualificationCase ($probeCode -cmatch '(SendInput|::Press\(|::Type\(|ValuePattern|SetValue\(|FilenameAccessKey|SendKeys|Clipboard)') $false
Assert-QualificationCase ($probeCode -cmatch '\$selection\.Select\(\)' -and
    $probeCode -cmatch '\$invoke\.Invoke\(\)' -and $probeCode -cmatch '::HasClosed\(\$ownedHandle\)') $true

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
Write-Output 'Internal AMDNR QA privacy, exact WARP receipt, owned filename role/scope, scoped wait and public picker closure helper passed.'
