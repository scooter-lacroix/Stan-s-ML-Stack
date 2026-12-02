param(
    [Parameter(Mandatory = $true)]
    [string] $Installer,

    [string] $NativeQaOutput,

    [string] $ConfinementOutput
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

# NSIS requires /D= as the last token and consumes the unquoted remaining path.
Invoke-CheckedProcess $installerPath @('/S', "/D=$installDir") 120 0 'NSIS install'
Invoke-CheckedProcess (Join-Path $installDir 'rusty-stack-desktop.exe') @('--smoke-test') 45 42 'Native WebView smoke'
Write-Output 'Installed native WebView completed the renderer-to-Rust handshake (exit 42).'

if ($ConfinementOutput) {
    # Independent ordinary launch from this exact smoke-tested installation.
    $output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ConfinementOutput)
    [void](New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($output)) -Force)
    $installed = Join-Path $installDir 'rusty-stack-desktop.exe'
    & (Join-Path $PSScriptRoot 'qa/confinement-windows.ps1') -InstalledExe $installed `
        -Installer $installerPath -OutputPath $output
}

if ($NativeQaOutput) {
    # Diagnostic only: the nsis packaging job does not request this hook.
    # The separate disposable Windows job launches a fresh installed session.
    $output = (New-Item -ItemType Directory -Path $NativeQaOutput -Force).FullName
    $profile = Join-Path $installDir 'qa-webview2-profile'
    $installed = Join-Path $installDir 'rusty-stack-desktop.exe'
    'NSIS installation and exit-42 smoke passed before native diagnostics.' |
        Set-Content -LiteralPath (Join-Path $output 'windows-installer-smoke.txt') -Encoding ascii
    & node (Join-Path $PSScriptRoot 'qa/windows-native.mjs') $installed $output $profile 2>&1 |
        Tee-Object -FilePath (Join-Path $output 'windows-native.log')
    if ($LASTEXITCODE -ne 0) {
        throw "Installed Windows native QA returned $LASTEXITCODE; see the diagnostic artifact."
    }
}
