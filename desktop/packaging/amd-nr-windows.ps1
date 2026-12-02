[CmdletBinding()]
param(
    [Parameter(Mandatory)][switch] $OwnerHeldInternal
)
$ErrorActionPreference = 'Stop'
if (-not $OwnerHeldInternal -or -not $IsWindows) {
    throw 'This build is only for an explicitly selected owner-held QA workspace on native Windows.'
}
if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64' -or
    [System.Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -ne 'X64') {
    throw 'This component must be built and verified in a native x64 Windows process.'
}
$desktop = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$root = Join-Path $desktop 'target/amd-nr-internal'
if (Test-Path -LiteralPath $root) {
    throw 'Use a fresh owner-held worktree or remove your previous private target/amd-nr-internal staging tree first.'
}
$null = New-Item -ItemType Directory -Path $root
$payload = Join-Path $root 'payload'
$evidence = Join-Path $root 'component-qa.json'
$stage = Join-Path $PSScriptRoot 'qa/amd-nr-stage-ci.ps1'
& $stage -BuildDirectory (Join-Path $root 'build') -PayloadDirectory $payload -EvidencePath $evidence |
    ForEach-Object { Write-Host $_ }
$observed = Get-Content -LiteralPath $evidence -Raw | ConvertFrom-Json
if ($observed.schemaVersion -ne 1 -or $observed.status -cne 'verified' -or
    $observed.architecture -cne 'x64' -or $observed.releasePublication -ne $false) {
    throw 'The genuine native stage QA did not produce the required private proof.'
}
$exe = Join-Path $payload 'rusty-amd-nr-stage.exe'
$sha = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant()
if ($observed.sha256 -cne $sha) { throw 'The stage changed after native QA.' }
$proof = & $exe self-test --backend warp
if ($LASTEXITCODE -ne 0) { throw 'The staged executable did not pass native WARP verification.' }
$receipt = $proof | ConvertFrom-Json
if ($receipt.schemaVersion -ne 1 -or $receipt.operation -cne 'self-test' -or
    $receipt.backend -cne 'warp' -or $receipt.available -ne $true -or $receipt.verifiedSamples -ne 282) {
    throw 'The stage did not supply a real WARP self-test receipt.'
}

# Complete corresponding source of this separate executable, including build
# and local verification scripts, notices, and the embedded Direct3D shader.
$componentFiles = @(
    'AMDNR_NOTICE.txt', 'CMakeLists.txt', 'COPYING', 'README.md', 'provenance.json',
    'src/direct3d.cpp', 'src/main.cpp', 'src/pfm.cpp', 'src/pfm.hpp',
    'src/residual.cpp', 'src/residual.hpp', 'src/residual-hlsl.hpp', 'src/stage.cpp', 'src/stage.hpp'
)
$component = Join-Path $desktop 'components/amd-nr'
$actual = @(Get-ChildItem -LiteralPath $component -File -Recurse -Force | ForEach-Object {
    [IO.Path]::GetRelativePath($component, $_.FullName).Replace('\', '/')
})
if (Compare-Object -ReferenceObject $componentFiles -DifferenceObject $actual -CaseSensitive) {
    throw 'Corresponding source inventory changed. Review the staged sources instead of distributing an incomplete tree.'
}
$sourceFiles = @($componentFiles | ForEach-Object { "components/amd-nr/$_" }) + @(
    'packaging/amd-nr-windows.ps1', 'packaging/qa/amd-nr-stage-ci.ps1', 'packaging/qa/amd-nr-stage.test.py'
)
$lockPaths = @('AMDNR_NOTICE.txt', 'COPYING', 'README.md', 'provenance.json', 'rusty-amd-nr-stage.exe')
foreach ($relative in $sourceFiles) {
    $destination = Join-Path $payload "source/desktop/$relative"
    $null = New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force
    Copy-Item -LiteralPath (Join-Path $desktop $relative) -Destination $destination
    $lockPaths += "source/desktop/$relative"
}
$lines = @("rusty-amd-nr-internal`t0.3.4.2-port.1`tf1fbfac5846987aae5adbf41a980aea82006a11d")
foreach ($relative in ($lockPaths | Sort-Object -CaseSensitive)) {
    $file = Get-Item -LiteralPath (Join-Path $payload $relative)
    $digest = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $lines += "$relative`t$($file.Length)`t$digest"
}
$lock = Join-Path $root 'payload.lock'
[IO.File]::WriteAllText($lock, ($lines -join "`n") + "`n", [Text.UTF8Encoding]::new($false))
# No upload, release, signing, signing credentials, game assets or external binary downloads.
[ordered]@{
    schemaVersion = 1
    resourceDir = $payload
    lockFile = $lock
    verification = $evidence
    releasePublication = $false
    kind = 'owner-held internal only'
} | ConvertTo-Json -Compress
