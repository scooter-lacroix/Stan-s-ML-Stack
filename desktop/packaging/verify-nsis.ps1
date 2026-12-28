param(
    [Parameter(Mandatory = $true)]
    [string] $Installer,

    [string] $NativeQaOutput,

    [string] $ConfinementOutput,

    [string] $AmdNrQualificationOutput,

    [string] $RocmReviewApproval,

    [string] $RocmPrivateEvidenceDir
)

$ErrorActionPreference = 'Stop'
$installerPath = (Resolve-Path -LiteralPath $Installer).Path
$installDir = Join-Path ([System.IO.Path]::GetTempPath()) ("rusty-stack-smoke-" + [guid]::NewGuid().ToString('N'))

function Invoke-CheckedProcess {
    param(
        [string] $File,
        [string[]] $Arguments,
        [int] $Seconds,
        [int] $ExpectedExit,
        [string] $Stage
    )

    $process = Start-Process -FilePath $File -ArgumentList $Arguments -PassThru
    try {
        if (-not $process.WaitForExit($Seconds * 1000)) {
            $process.Kill($true)
            $process.WaitForExit()
            throw "$Stage timed out after $Seconds seconds."
        }
        if ($process.ExitCode -ne $ExpectedExit) {
            throw "$Stage returned $($process.ExitCode); expected $ExpectedExit."
        }
    }
    finally {
        $process.Dispose()
    }
}

$sdkRun = -not [string]::IsNullOrEmpty($RocmReviewApproval)
if ($sdkRun -ne (-not [string]::IsNullOrEmpty($RocmPrivateEvidenceDir)) -or
    ($sdkRun -and ($NativeQaOutput -or $ConfinementOutput -or $AmdNrQualificationOutput -or
      $RocmReviewApproval -cnotmatch '^[a-f0-9]{64}$' -or -not [IO.Path]::IsPathFullyQualified($RocmPrivateEvidenceDir) -or
      (Test-Path -LiteralPath $RocmPrivateEvidenceDir)))) {
    throw 'SDK qualification requires a reviewed component plan, fresh private evidence and no other diagnostic mode.'
}
$uninstallAllowed = $true
$lifecycle = [ordered]@{ schema = 1; installed = $false; idle = $false; uninstalled = $false }
if ($sdkRun -and (Test-Path -LiteralPath "$RocmPrivateEvidenceDir.lifecycle.json")) {
    throw 'Refusing to replace an existing private lifecycle record.'
}

$modelQaRequested=$NativeQaOutput -and $env:RUSTY_QA_MODEL_LIBRARY -ceq '1'
$modelQaHosted=$modelQaRequested -and [Environment]::OSVersion.Platform -eq [PlatformID]::Win32NT -and
    $env:GITHUB_ACTIONS -ceq 'true' -and $env:RUNNER_ENVIRONMENT -ceq 'github-hosted' -and
    $env:RUNNER_OS -ceq 'Windows' -and $env:GITHUB_REPOSITORY -ieq 'scooter-lacroix/Stan-s-ML-Stack' -and
    $env:GITHUB_JOB -ceq 'windows-native-ui' -and [IO.Directory]::Exists($env:RUNNER_TEMP) -and
    $NativeQaOutput -ceq 'windows-native-evidence' -and (Get-Location).ProviderPath -ieq $env:GITHUB_WORKSPACE
if ($modelQaRequested -and -not $modelQaHosted) {
    throw 'Installed Windows Models qualification refused at hosted-scope-unverified.'
}

# NSIS requires /D= as the last token and consumes the unquoted remaining path.
Invoke-CheckedProcess $installerPath @('/S', "/D=$installDir") 120 0 'NSIS install'
try {
    $installed = Join-Path $installDir 'rusty-stack-desktop.exe'
    $lifecycle.installed = [IO.File]::Exists($installed)
    # Normal packages must never include the private runtime or evidence payload.
    $componentNames = @(Get-ChildItem -LiteralPath $installDir -Force -Recurse -ErrorAction Stop |
        Where-Object { $_.Name -ieq 'amd-nr-internal' -or $_.Name -ieq 'rusty-amd-nr-stage.exe' })
    if ($AmdNrQualificationOutput) {
        if ($NativeQaOutput -or $ConfinementOutput -or
            @($componentNames | Where-Object { -not $_.PSIsContainer -and $_.Name -ieq 'rusty-amd-nr-stage.exe' }).Count -ne 1) {
            throw 'Internal qualification requires its own installation of the exact private resource.'
        }
    } elseif ($componentNames.Count -ne 0) {
        throw 'An internal AMDNR resource was found in an ordinary Windows installer; do not upload it.'
    }
    $modelBeforeShell='not-requested'
    $modelAfterSmoke='not-requested'
    function Stop-InstalledModelsQa([string] $Stage) {
        # Only the workflow's exact dedicated output, never a caller's other
        # path or an existing report. Outside that scope fail with a code only.
        if ($modelQaHosted) {
            try {
                $entry=Get-Item -LiteralPath $NativeQaOutput
                if ($entry.PSIsContainer -and -not ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    $report=[ordered]@{
                        completed=$false
                        modelLibrary=@{schema=1;route='ModelsOnly';status='blocked';stage=$Stage}
                        ordinaryModelProfile=@{status='blocked';preSmoke=$modelBeforeShell;afterFirstSmoke=$modelAfterSmoke}
                    } | ConvertTo-Json -Depth 4
                    $file=[IO.File]::Open((Join-Path $entry.FullName 'native-windows-report.json'),
                        [IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)
                    try {
                        $bytes=[Text.Encoding]::UTF8.GetBytes($report)
                        $file.Write($bytes,0,$bytes.Length)
                    } finally { $file.Dispose() }
                }
            } catch { }
        }
        throw "Installed Windows Models qualification refused at $Stage."
    }
    if ($modelQaRequested) {
        $modelBeforeShell='hosted-scope-unverified'
        if ($modelQaHosted) {
            $modelBeforeShell='preflight-unavailable'
            $profileOverride=$false
            foreach ($name in @('WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS','WEBVIEW2_BROWSER_EXECUTABLE_FOLDER',
                'WEBVIEW2_USER_DATA_FOLDER','WEBVIEW2_RELEASE_CHANNEL_PREFERENCE','WEBVIEW2_RELEASE_CHANNELS',
                'WEBVIEW2_CHANNEL_SEARCH_KIND')) {
                if (Test-Path "Env:$name") { $profileOverride=$true; break }
            }
            if ($profileOverride) { $modelBeforeShell='profile-overrides-present' }
            else {
                try {
                    Add-Type -Path (Join-Path $PSScriptRoot 'qa/windows-native-model-storage-diagnostic.cs')
                    $modelBeforeShell=[RustyQaModelStorage]::ProbeFreshHostedShell()
                } catch { }
            }
        }
        if ($modelBeforeShell -cne 'shell-root-absent') { Stop-InstalledModelsQa 'ordinary-pre-smoke-unverified' }
    }
    Invoke-CheckedProcess $installed @('--smoke-test') 45 42 'Native WebView smoke'
    if ($modelQaRequested) {
        $modelAfterSmoke='post-smoke-unavailable'
        try { $modelAfterSmoke=[RustyQaModelStorage]::ProbeFreshHostedShellAfterSmoke() } catch { }
        if ($modelAfterSmoke -cne 'shell-root-prepared') { Stop-InstalledModelsQa 'ordinary-first-shell-unverified' }
    }
    Write-Output 'Installed native WebView completed the renderer-to-Rust handshake (exit 42).'

    if ($ConfinementOutput) {
        # Independent ordinary launch from this exact smoke-tested installation.
        $output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ConfinementOutput)
        [void](New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($output)) -Force)
        & (Join-Path $PSScriptRoot 'qa/confinement-windows.ps1') -InstalledExe $installed `
            -Installer $installerPath -OutputPath $output
    }

    if ($NativeQaOutput) {
        # Diagnostic only: the nsis packaging job does not request this hook.
        # The separate disposable Windows job launches a fresh installed session.
        $output = (New-Item -ItemType Directory -Path $NativeQaOutput -Force).FullName
        $profile = Join-Path $installDir 'qa-webview2-profile'
        'NSIS installation and exit-42 smoke passed before native diagnostics.' |
            Set-Content -LiteralPath (Join-Path $output 'windows-installer-smoke.txt') -Encoding ascii
        & node (Join-Path $PSScriptRoot 'qa/windows-native.mjs') $installed $output $profile $modelBeforeShell $modelAfterSmoke 2>&1 |
            Tee-Object -FilePath (Join-Path $output 'windows-native.log')
        if ($LASTEXITCODE -ne 0) {
            throw "Installed Windows native QA returned $LASTEXITCODE; see the diagnostic artifact."
        }
    }

    if ($sdkRun) {
        $sdkReceipt = Join-Path $RocmPrivateEvidenceDir 'windows-install-qualification.json'
        $sha = (Get-FileHash -LiteralPath $installed -Algorithm SHA256).Hash.ToLowerInvariant()
        $pwsh = Join-Path $PSHOME 'pwsh.exe'
        $uninstallAllowed = $false
        & node (Join-Path $PSScriptRoot 'qa/windows-install-qualification.mjs') run rocm-legacy-first $installed $sha $RocmPrivateEvidenceDir $pwsh $RocmReviewApproval
        $sdkExit = $LASTEXITCODE
        if ([IO.File]::Exists($sdkReceipt) -and (Get-Item -LiteralPath $sdkReceipt).Length -le 131072) {
            $sdk = Get-Content -LiteralPath $sdkReceipt -Raw | ConvertFrom-Json
            $uninstallAllowed = $sdk.cleanup.status -ceq 'owned-scratch-removed'
            $lifecycle.idle = $uninstallAllowed
            if ($sdkExit -ne 0 -or $sdk.status -cne 'qualified' -or -not $uninstallAllowed) {
                throw 'The one-time native SDK case did not qualify. See the sanitized receipt, not the private raw report.'
            }
        } else {
            throw 'The native SDK case did not produce a bounded completion receipt; do not interrupt unconfirmed work.'
        }
    }
    if ($AmdNrQualificationOutput) {
        $proof = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($AmdNrQualificationOutput)
        $parent = [IO.Path]::GetDirectoryName($proof)
        [void](New-Item -ItemType Directory -Path $parent -Force)
        $sha = (Get-FileHash -LiteralPath $installed -Algorithm SHA256).Hash.ToLowerInvariant()
        $uiaHost = Join-Path ([Environment]::SystemDirectory) 'WindowsPowerShell/v1.0/powershell.exe'
        & $uiaHost -NoLogo -NoProfile -NonInteractive -File (Join-Path $PSScriptRoot 'qa/windows-amdnr-qualification.ps1') -InstalledApp $installed -AppSha256 $sha -Evidence $proof
        $exit = $LASTEXITCODE
        if (-not [IO.File]::Exists($proof) -or (Get-Item -LiteralPath $proof).Length -gt 8192) {
            throw 'No bounded installed native component evidence was produced.'
        }
        $observed = Get-Content -LiteralPath $proof -Raw | ConvertFrom-Json
        if ($exit -ne 0 -or $observed.status -cne 'qualified' -or $observed.phase -cne 'complete' -or
            $observed.appSha256 -cne $sha -or $observed.warp.samples -ne 282 -or $observed.warp.vendorId -ne 5140 -or
            $observed.image.overwriteRejected -ne $true -or $observed.removal.recoveryRetained -ne $true -or
            $observed.physicalHardware -cne 'not-tested' -or $observed.neuralInference -cne 'not-tested') {
            throw 'Installed AMDNR GUI, native dialogs and WARP proof did not satisfy qualification.'
        }
    }
}
finally {
    try {
        if ($sdkRun -and -not $uninstallAllowed) {
            throw 'The verified program did not confirm all work stopped; its disposable runner will be retired without touching a live installation.'
        }
        if ($AmdNrQualificationOutput -or $sdkRun) {
            $uninstaller = Join-Path $installDir 'uninstall.exe'
            if (-not [IO.File]::Exists($uninstaller)) { throw 'The installed qualification package has no scoped uninstaller.' }
            Invoke-CheckedProcess $uninstaller @('/S', "_?=$installDir") 120 0 'Scoped NSIS uninstall'
            if ([IO.File]::Exists((Join-Path $installDir 'rusty-stack-desktop.exe'))) {
                throw 'The desktop remained installed after its scoped uninstaller returned.'
            }
            $lifecycle.uninstalled = $true
        }
    } finally {
        if ($sdkRun) {
            $file = [IO.File]::Open("$RocmPrivateEvidenceDir.lifecycle.json", [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
            try {
                $bytes = [Text.UTF8Encoding]::new($false).GetBytes(($lifecycle | ConvertTo-Json -Compress))
                $file.Write($bytes, 0, $bytes.Length)
            } finally {
                $file.Dispose()
            }
        }
    }
}
