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
    'Get-QualificationFailureCode','Get-QualificationExpectedMixText')
. ([scriptblock]::Create($functions -join [Environment]::NewLine))
$functions=Import-QualificationDefinitions 'windows-amdnr-qualification-uia.ps1' @('Wait-QualificationState','Resolve-QualificationFilenameRole','Get-QualificationFilenameLeaf')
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
$matcher=Get-QualificationExpectedMixText 'AMDNR image stages'
Assert-QualificationCase ($real -cmatch '^Processed 2 . 2 pixels using the warp Direct3D image stage\.$') $false
Assert-QualificationCase ($real -cmatch $matcher) $true
foreach ($falseReceipt in @($real.Replace('warp','hardware'),$real.Replace('2 pixels','8 pixels'),
    $real.Replace([char]0x00D7,[char]0x0078),$real.Replace('AMDNR image stages','Other recipe'))) {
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
$address=@{id='1001';Writable=$true;FilenameCombo=$false;FilenameLabel=$false;ClassicEdit=$false}
$search=@{id='1001';Writable=$true;FilenameCombo=$false;FilenameLabel=$false;ClassicEdit=$false}
$filename=@{id='1001';Writable=$true;FilenameCombo=$true;FilenameLabel=$false;ClassicEdit=$false}
$labelled=@{id='different';Writable=$true;FilenameCombo=$false;FilenameLabel=$true;ClassicEdit=$false}
$classic=@{id='1152';Writable=$true;FilenameCombo=$false;FilenameLabel=$false;ClassicEdit=$true}
$readonly=@{id='1152';Writable=$false;FilenameCombo=$false;FilenameLabel=$false;ClassicEdit=$true}
Assert-QualificationCase (@(@($address,$search,$filename) | Where-Object id -CEQ '1001').Count) 3
Assert-QualificationCase (Resolve-QualificationFilenameRole @($address,$search)).status 'not-proved'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($address,$search,$filename)).status 'filename-combo-edit'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($address,$labelled,$readonly)).status 'labeled-filename-edit'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($search,$classic)).status 'classic-filename-edit'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($classic,$labelled)).status 'ambiguous'
Assert-QualificationCase (Resolve-QualificationFilenameRole @($search,$readonly)).status 'not-proved'
Assert-QualificationCase (Get-QualificationFilenameLeaf 'Choose the reference PFM before denoising') 'baseline.pfm'
Assert-QualificationCase (Get-QualificationFilenameLeaf 'Choose the already-denoised PFM') 'denoised.pfm'
Assert-QualificationCase (Get-QualificationFilenameLeaf 'Save as a new RGB PFM (no overwrite)') 'exclusive-output.pfm'
try { Get-QualificationFilenameLeaf 'Some unrelated dialog'; throw 'Unexpected filename scope success.' }
catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) 'native-filename-fixture-outside-scope' }

$helper=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'windows-amdnr-qualification-uia.ps1'))
$native=[Regex]::Match($helper,"(?ms)^Add-Type -TypeDefinition @'\r?\n(?<code>.*?)\r?\n'@$")
if (-not $native.Success) { throw 'Expected the actual scoped Win32 input helper.' }
Add-Type -TypeDefinition $native.Groups['code'].Value -CompilerOptions '/langversion:5'
Write-Output 'Internal AMDNR QA privacy, exact WARP receipt, owned filename role/scope, scoped wait and C# 5 helper passed.'
