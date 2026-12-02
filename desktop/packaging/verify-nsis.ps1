param(
    [Parameter(Mandatory = $true)]
    [string] $Installer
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
