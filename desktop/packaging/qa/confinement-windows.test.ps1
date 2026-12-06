$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot 'confinement-windows.ps1'
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($script, [ref]$null, [ref]$errors)
if ($errors) { throw ($errors -join "`n") }
# Load only the tested helpers, not an installer or the ordinary launch.
foreach ($name in @('Initialize-TokenReader', 'Test-CimGeneration', 'Get-TokenProof')) {
    $functionAst = $ast.Find({ param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -ceq $name
    }, $true)
    if ($null -eq $functionAst) { throw "Missing $name" }
    . ([ScriptBlock]::Create($functionAst.Extent.Text))
}
Initialize-TokenReader
$owner = @{ IntegrityRid = 0x2000 }
$container = @{ AppContainer = $true; HasAppContainerSid = $true; RestrictingSids = 0; IntegrityRid = 0x1000 }
$restricted = @{ AppContainer = $false; HasAppContainerSid = $false; RestrictingSids = 4; IntegrityRid = 0 }
if ((Get-TokenProof $owner $container) -cne 'appcontainer-primary-token') { throw 'AppContainer proof failed.' }
if ((Get-TokenProof $owner $restricted) -cne 'restricted-low-integrity-primary-token') { throw 'Restricted proof failed.' }
foreach ($negative in @(
    @{ AppContainer = $true; HasAppContainerSid = $false; RestrictingSids = 0; IntegrityRid = 0 },
    @{ AppContainer = $false; HasAppContainerSid = $false; RestrictingSids = 0; IntegrityRid = 0 },
    @{ AppContainer = $false; HasAppContainerSid = $false; RestrictingSids = 2; IntegrityRid = 0x2000 }
)) {
    $rejected = $false
    try { [void](Get-TokenProof $owner $negative) } catch { $rejected = $true }
    if (-not $rejected) { throw 'An incomplete token falsely passed.' }
}
$base = [datetime]::Parse('2026-01-01T00:00:00Z').ToUniversalTime()
$row = @{ CreationDate = $base }
if (-not (Test-CimGeneration @{ Started = [string]($base.Ticks + 9) } $row)) { throw 'DMTF precision was not respected.' }
if (Test-CimGeneration @{ Started = [string]($base.Ticks + 10) } $row) { throw 'A different live generation was accepted.' }
if ($IsWindows) {
    if ([RustyConfinementWin32]::Role('"C:\Program Files\Test\msedgewebview2.exe" --type=renderer') -cne 'renderer') {
        throw 'Quoted renderer role was not parsed.'
    }
    $rejected = $false
    try { [void][RustyConfinementWin32]::Role('msedgewebview2.exe --type=renderer --no-sandbox') } catch { $rejected = $true }
    if (-not $rejected) { throw 'Nonordinary renderer arguments falsely passed.' }
}
Write-Output 'Confinement Windows policy tests passed (native APAI role tests only on Windows).'
