param(
    [Parameter(Mandatory)][string] $BuildDirectory,
    [Parameter(Mandatory)][string] $PayloadDirectory,
    [Parameter(Mandatory)][string] $EvidencePath,
    [Parameter(Mandatory)][string] $TemporalEvidencePath,
    [switch] $VerifyHardware
)
$ErrorActionPreference = 'Stop'
if (-not $IsWindows) { throw 'The actual Direct3D/WARP component acceptance requires Windows.' }
$source = Join-Path $PSScriptRoot '../../components/amd-nr'
$fixture = Join-Path $PSScriptRoot 'amd-nr-stage.test.py'
$temporalFixture = Join-Path $PSScriptRoot 'amd-nr-temporal.test.py'

function Run-Checked([string] $Tool, [string[]] $Arguments) {
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool returned exit code $LASTEXITCODE." }
}

if (Test-Path -LiteralPath $PayloadDirectory) { throw 'Use a new private staff payload directory.' }
Run-Checked 'cmake' @('-S', $source, '-B', $BuildDirectory, '-A', 'x64')
Run-Checked 'cmake' @('--build', $BuildDirectory, '--config', 'Release')
# Preserve the spatial gate and receipt. The independent temporal file
# fixture below runs its own analytical sequence checks through the CLI.
Run-Checked 'ctest' @('--test-dir', $BuildDirectory, '-C', 'Release', '--output-on-failure',
    '--tests-regex', '^(cpu-reference|windows-warp)$')
Run-Checked 'cmake' @('--install', $BuildDirectory, '--config', 'Release', '--prefix', $PayloadDirectory)
$payload = (Resolve-Path -LiteralPath $PayloadDirectory).Path
$exe = Join-Path $payload 'rusty-amd-nr-stage.exe'
$sha256 = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant()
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
    sha256 = $sha256
    tests = @($observed)
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $EvidencePath -Encoding utf8


$temporalObserved = foreach ($backend in $tests) {
    $raw = Run-Checked 'python' @('-I', '-B', $temporalFixture, $exe, '--backend', $backend)
    $receipt = $raw | ConvertFrom-Json
    if ($receipt.schemaVersion -ne 1 -or $receipt.operation -cne 'temporal-pfm-sequence' -or
        $receipt.status -cne 'completed' -or $receipt.backend -cne $backend -or
        $receipt.independentSequence -ne $true -or $receipt.temporalSamples -ne 12 -or
        $receipt.wholeBandPixels -ne 132225 -or
        ($backend -ceq 'cpu' -and $receipt.vendorId -ne 0) -or
        ($backend -ceq 'warp' -and $receipt.vendorId -ne 5140)) {
        throw 'The separate temporal self-test and multi-frame file qualification receipt is invalid.'
    }
    $receipt
}
if ((Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant() -cne $sha256) {
    throw 'The staged executable was replaced during qualification.'
}
[ordered]@{
    schemaVersion = 1
    status = 'verified'
    operation = 'temporal-only'
    scope = 'noninterleaved residual temporal, staticRelax=0, owner-held offline CLI'
    releasePublication = $false
    architecture = 'x64'
    sha256 = $sha256
    tests = @($temporalObserved)
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $TemporalEvidencePath -Encoding utf8
