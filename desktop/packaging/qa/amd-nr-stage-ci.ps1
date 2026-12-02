param(
    [Parameter(Mandatory)][string] $BuildDirectory,
    [Parameter(Mandatory)][string] $PayloadDirectory,
    [Parameter(Mandatory)][string] $EvidencePath,
    [switch] $VerifyHardware
)
$ErrorActionPreference = 'Stop'
if (-not $IsWindows) { throw 'The actual Direct3D/WARP component acceptance requires Windows.' }
$source = Join-Path $PSScriptRoot '../../components/amd-nr'
$fixture = Join-Path $PSScriptRoot 'amd-nr-stage.test.py'

function Run-Checked([string] $Tool, [string[]] $Arguments) {
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool returned exit code $LASTEXITCODE." }
}

if (Test-Path -LiteralPath $PayloadDirectory) { throw 'Use a new private staff payload directory.' }
Run-Checked 'cmake' @('-S', $source, '-B', $BuildDirectory, '-A', 'x64')
Run-Checked 'cmake' @('--build', $BuildDirectory, '--config', 'Release')
Run-Checked 'ctest' @('--test-dir', $BuildDirectory, '-C', 'Release', '--output-on-failure')
Run-Checked 'cmake' @('--install', $BuildDirectory, '--config', 'Release', '--prefix', $PayloadDirectory)
$payload = (Resolve-Path -LiteralPath $PayloadDirectory).Path
$exe = Join-Path $payload 'rusty-amd-nr-stage.exe'
$tests = @('cpu', 'warp')
if ($VerifyHardware) { $tests += 'hardware' }
$observed = foreach ($backend in $tests) {
    $raw = Run-Checked 'python' @('-I', '-B', $fixture, $exe, $backend)
    $raw | ConvertFrom-Json
}
$expected = @('AMDNR_NOTICE.txt','COPYING','provenance.json','README.md','rusty-amd-nr-stage.exe')
$actual = @(Get-ChildItem -LiteralPath $payload)
if ($actual.Count -ne $expected.Count -or $actual.Where({ $_.PSIsContainer -or $_.Name -cnotin $expected })) {
    throw 'Staff payload unexpectedly contained a file other than the exact executable and attribution.'
}
[ordered]@{
    schemaVersion = 1
    status = 'verified'
    scope = 'offline GPL component, internal QA, not a neural model'
    releasePublication = $false
    architecture = 'x64'
    sha256 = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant()
    tests = @($observed)
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $EvidencePath -Encoding utf8
