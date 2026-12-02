param(
    [Parameter(Mandatory=$true)][string] $InstalledApp,
    [Parameter(Mandatory=$true)][ValidatePattern('^[a-fA-F0-9]{64}$')][string] $AppSha256,
    [Parameter(Mandatory=$true)][string] $Evidence
)

# Invoked by the separately scoped internal NSIS job, never by a distributed
# build. The artifact is a fixed schema of counts, hashes and status only.
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$receipt=[ordered]@{
    schemaVersion=1; status='unverified'; phase='preflight'; appSha256=$null
    install=$null; warp=$null; image=$null; removal=$null
    physicalHardware='not-tested'; neuralInference='not-tested'; scratchCleaned=$false
}
$phase='preflight'
$app=$null
$scratch=$null

function Get-QualificationHash([string] $Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}
function Assert-QualificationPlain([string] $Path,[bool] $Directory) {
    $item=Get-Item -LiteralPath $Path -Force
    if ($item.PSIsContainer -ne $Directory -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'non-plain-path'
    }
}
function Confirm-InternalNsis([string] $Directory) {
    $expected=[IO.Path]::Combine($Directory,'uninstall.exe')
    foreach ($view in @([Microsoft.Win32.RegistryView]::Registry64,[Microsoft.Win32.RegistryView]::Registry32)) {
        $base=[Microsoft.Win32.RegistryKey]::OpenBaseKey([Microsoft.Win32.RegistryHive]::CurrentUser,$view)
        try {
            $key=$base.OpenSubKey('Software\Microsoft\Windows\CurrentVersion\Uninstall\Rusty Stack Internal QA',$false)
            if ($null -eq $key) { continue }
            try {
                if ($key.GetValue('DisplayName','') -ceq 'Rusty Stack Internal QA' -and
                    ([string]$key.GetValue('InstallLocation','')).Trim('"') -ieq $Directory -and
                    ([string]$key.GetValue('UninstallString','')).Trim('"') -ieq $expected) { return $true }
            } finally { $key.Dispose() }
        } finally { $base.Dispose() }
    }
    return $false
}
function Read-QualificationReceipt([string] $Path) {
    Assert-QualificationPlain $Path $false
    if ((Get-Item -LiteralPath $Path).Length -gt 4096) { throw 'oversized-receipt' }
    $content=[IO.File]::ReadAllText($Path) | ConvertFrom-Json
    $keys=@($content.PSObject.Properties.Name | Sort-Object)
    if (($keys -join ',') -cne 'generation,id,schema,version' -or $content.schema -ne 1 -or
        $content.id -cne 'amd-nr-stage' -or $content.version -cne '0.3.4.2-port.1' -or
        $content.generation -cnotmatch '^generation-[a-zA-Z0-9]{16}$') { throw 'invalid-receipt' }
    return $content
}
function Remove-QualificationScratch([string] $Path) {
    $item=Get-Item -LiteralPath $Path -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'scratch-redirected' }
    if ($item.PSIsContainer) {
        foreach ($entry in [IO.Directory]::EnumerateFileSystemEntries($Path)) { Remove-QualificationScratch $entry }
        [IO.Directory]::Delete($Path,$false)
    } else {
        [IO.File]::Delete($Path)
    }
}

try {
    if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT -or
        -not [Environment]::Is64BitProcess -or -not [Environment]::UserInteractive) { throw 'native-interactive-windows-required' }
    if (-not [IO.Path]::IsPathRooted($InstalledApp) -or -not [IO.Path]::IsPathRooted($Evidence) -or
        $InstalledApp -notmatch '^[A-Z]:\\' -or $Evidence -notmatch '^[A-Z]:\\' -or
        [IO.Path]::GetExtension($Evidence) -cne '.json' -or (Test-Path -LiteralPath $Evidence)) { throw 'invalid-path-contract' }
    Assert-QualificationPlain $InstalledApp $false
    $installedDir=[IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($InstalledApp))
    if ([IO.Path]::GetFileName($InstalledApp) -cne 'rusty-stack-desktop.exe') { throw 'wrong-product' }
    Assert-QualificationPlain (Join-Path $installedDir 'uninstall.exe') $false
    if (-not (Confirm-InternalNsis $installedDir)) { throw 'not-current-user-internal-nsis' }
    $bundled=Join-Path $installedDir 'amd-nr-internal'
    Assert-QualificationPlain $bundled $true
    $assetNames=@('rusty-amd-nr-stage.exe','AMDNR_NOTICE.txt','COPYING','provenance.json',
        'source\desktop\components\amd-nr\src\direct3d.cpp')
    $assetHashes=@{}
    foreach ($asset in $assetNames) {
        $file=Join-Path $bundled $asset
        Assert-QualificationPlain $file $false
        $assetHashes[$asset]=Get-QualificationHash $file
    }
    if ((Get-QualificationHash $InstalledApp) -cne $AppSha256.ToLowerInvariant()) { throw 'app-digest-mismatch' }
    $receipt.appSha256=$AppSha256.ToLowerInvariant()

    $local=[Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
    Assert-QualificationPlain $local $true
    $component=Join-Path $local 'Rusty Stack\components\amd-nr-stage\0.3.4.2-port.1'
    if (Test-Path -LiteralPath $component) { throw 'existing-managed-state' }
    $scratch=Join-Path ([IO.Path]::GetTempPath()) ('rusty-amdnr-qa-'+[Guid]::NewGuid().ToString('N'))
    $null=New-Item -ItemType Directory -Path $scratch
    $profile=Join-Path $scratch 'webview'
    $null=New-Item -ItemType Directory -Path $profile

    . (Join-Path $PSScriptRoot 'windows-amdnr-qualification-uia.ps1')
    . (Join-Path $PSScriptRoot 'windows-amdnr-qualification-fixture.ps1')
    $phase='launch-and-discover'
    $launch=[Diagnostics.ProcessStartInfo]::new($InstalledApp)
    $launch.WorkingDirectory=$installedDir
    $launch.UseShellExecute=$false
    $launch.EnvironmentVariables['WEBVIEW2_USER_DATA_FOLDER']=$profile
    $launch.EnvironmentVariables.Remove('WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS')
    $app=[Diagnostics.Process]::Start($launch)
    $window=Wait-QualificationState {
        $app.Refresh()
        $candidate=$app.MainWindowHandle
        if ($app.MainWindowTitle -ceq 'Rusty Stack' -and [RustyAmdNrQaNative]::Owned($candidate,$app.Id)) { $candidate }
    } 'installed-hwnd-unavailable' 50
    [RustyAmdNrQaNative]::Focus($window,$app.Id)
    $automation=[System.Windows.Automation.AutomationElement]::FromHandle($window)
    if ($null -eq $automation -or $automation.Current.ProcessId -ne $app.Id) { throw 'installed-uia-unavailable' }
    $null=Wait-QualificationState { Find-QualificationNamed $automation 'Ready to check this PC' } 'native-default-unavailable'
    Enter-QualificationControl (Wait-QualificationState { Find-QualificationNamed $automation 'Components' } 'catalog-nav-unavailable') 'Components'
    $search=Wait-QualificationState { Find-QualificationNamed $automation 'Search native components' } 'native-catalog-unavailable'
    Focus-QualificationControl $search $window
    [RustyAmdNrQaNative]::Type($window,$app.Id,'amd-nr-stage')
    $null=Wait-QualificationState { (Get-QualificationValue $search) -ceq 'amd-nr-stage' } 'recipe-filter-not-typed'
    $name='AMDNR image stages'
    $install='Install bundled image stages'
    $card=Wait-QualificationState { Find-QualificationScope $name $install } 'internal-recipe-unavailable'
    if (Find-QualificationNamed $automation 'AMD ROCm SDK') { throw 'unrelated-card-not-filtered' }
    Enter-QualificationControl (Find-QualificationNamed $automation 'Check this PC') 'Check this PC'
    $card=Wait-QualificationState {
        $found=Find-QualificationScope $name $install
        if ($null -ne $found -and (Find-QualificationNamed $found 'Not installed')) { $found }
    } 'fresh-managed-state-not-witnessed'

    $phase='install-consent'
    Enter-QualificationControl (Find-QualificationNamed $card $install) $install
    $dialog=Wait-QualificationState { Find-QualificationScope 'Review native install' 'Confirm install' } 'install-consent-unavailable'
    $source='https://github.com/3zwr1/AMD-NR---OptiScaler/tree/f1fbfac5846987aae5adbf41a980aea82006a11d'
    foreach ($label in @('Publisher source','Download size','0 B','Per-user install scope',$source)) {
        if ($null -eq (Find-QualificationNamed $dialog $label)) { throw 'internal-install-evidence-missing' }
    }
    if (-not (Confirm-QualificationText $dialog '^Internal owner-held build only\.') -or
        -not (Find-QualificationNamed $dialog 'Cancel').Current.HasKeyboardFocus) { throw 'internal-install-scope-missing' }
    Enter-QualificationControl (Find-QualificationNamed $dialog 'Confirm install') 'Confirm install'

    $phase='installed-generation'
    $null=Wait-QualificationState { Find-QualificationScope 'Last native operation' 'Installer reported success' } 'managed-install-not-witnessed' 90
    $cursor=Join-Path $component 'current.json'
    $selected=Read-QualificationReceipt $cursor
    $selectedFolder=Join-Path $component $selected.generation
    $payload=Join-Path $selectedFolder 'payload'
    foreach ($folder in @($component,$selectedFolder,$payload)) { Assert-QualificationPlain $folder $true }
    $installedReceipt=Join-Path $selectedFolder 'installed.json'
    if ((Read-QualificationReceipt $installedReceipt).generation -cne $selected.generation) { throw 'receipt-selection-mismatch' }
    $selectedHash=Get-QualificationHash $cursor
    Assert-QualificationPlain (Join-Path $payload 'rusty-amd-nr-stage.exe') $false
    Assert-QualificationPlain (Join-Path $payload 'AMDNR_NOTICE.txt') $false
    Assert-QualificationPlain (Join-Path $payload 'COPYING') $false
    foreach ($asset in $assetNames) {
        $file=Join-Path $payload $asset
        Assert-QualificationPlain $file $false
        if ((Get-QualificationHash $file) -cne $assetHashes[$asset]) { throw 'bundled-copy-mismatch' }
    }
    $stageHash=$assetHashes['rusty-amd-nr-stage.exe']
    $noticeHash=$assetHashes['AMDNR_NOTICE.txt']
    $receipt.install=@{ bundled=$true; downloadBytes=0; registrationMatched=$true; receiptsMatched=$true;
        correspondingAssetHashesMatched=$assetNames.Count; stageSha256=$stageHash;
        noticeSha256=$noticeHash; installedReceiptSha256=(Get-QualificationHash $installedReceipt) }

    Enter-QualificationControl (Find-QualificationNamed $automation 'Check this PC') 'Check this PC'
    $card=Wait-QualificationState {
        $found=Find-QualificationScope $name $install
        if ($null -ne $found -and (Find-QualificationNamed $found 'Detected')) { $found }
    } 'installed-managed-state-not-witnessed'
    if (Find-QualificationNamed $card 'Use native graphics stage') { throw 'operation-unlocked-before-verifying' }
    $phase='warp-verification'
    Enter-QualificationControl (Find-QualificationNamed $card "Verify $name") "Verify $name"
    $report=Wait-QualificationState { Find-QualificationScope 'Last native operation' 'Verification passed' } 'warp-verification-not-passed' 70
    if (-not (Confirm-QualificationText $report '^Microsoft WARP software Direct3D passed 282 checked samples \(vendor 1414\)\. This is not a neural-inference test\.$')) {
        throw 'warp-sample-receipt-invalid'
    }
    $receipt.warp=@{backend='warp';samples=282;vendorId=5140;physicalHardwareClaimed=$false}

    $phase='synthetic-pfm'
    [double[][]]$before=@(@(1.0,0.2,0.1),@(0.2,1.0,0.3),@(0.2,0.3,0.1),@(0.4,0.5,0.2))
    [double[][]]$denoised=@(@(0.2,1.0,0.4),@(0.2,0.3,1.0),@(0.1,0.2,0.9),@(0.7,0.2,0.5))
    $first=Join-Path $scratch 'baseline.pfm'
    $second=Join-Path $scratch 'denoised.pfm'
    $output=Join-Path $scratch 'exclusive-output.pfm'
    Write-QualificationPfm $first $before
    Write-QualificationPfm $second $denoised
    $firstHash=Get-QualificationHash $first
    $secondHash=Get-QualificationHash $second
    if (Test-Path -LiteralPath $output) { throw 'fixture-output-not-new' }

    function Use-QualificationImage {
        $ready=Wait-QualificationState { Find-QualificationScope $name 'Use native graphics stage' } 'verified-stage-not-usable'
        Enter-QualificationControl (Find-QualificationNamed $ready 'Use native graphics stage') 'Use native graphics stage'
        $imageDialog=Wait-QualificationState { Find-QualificationScope 'Use native graphics stage' 'Choose PFM files' } 'image-review-unavailable'
        if (-not (Confirm-QualificationText $imageDialog '^Verification used WARP, not a physical GPU\.') -or
            -not (Confirm-QualificationText $imageDialog 'Your inputs stay unchanged; existing files are never overwritten\.')) {
            throw 'image-safety-disclosure-missing'
        }
        $op=Find-QualificationNamed $imageDialog 'Operation' ([System.Windows.Automation.ControlType]::ComboBox)
        $device=Find-QualificationNamed $imageDialog 'Processing device' ([System.Windows.Automation.ControlType]::ComboBox)
        foreach ($pair in @(@($op,'Mix detail and colour'),@($device,'WARP (software)'))) {
            $control=$pair[0]; $expected=$pair[1]
            $pattern=$null
            if ($null -eq $control -or
                -not $control.TryGetCurrentPattern([System.Windows.Automation.SelectionPattern]::Pattern,[ref]$pattern)) {
                # The native HTML select may expose only a readonly ValuePattern.
                if ((Get-QualificationValue $control) -cne $expected) { throw 'image-control-default-changed' }
                continue
            }
            $selectedOptions=$pattern.Current.GetSelection()
            if ($selectedOptions.Length -ne 1 -or $selectedOptions[0].Current.Name -cne $expected) { throw 'image-control-default-changed' }
        }
        Enter-QualificationControl (Find-QualificationNamed $imageDialog 'Choose PFM files') 'Choose PFM files'
        Set-QualificationFilename 'Choose the reference PFM before denoising' $first
        Set-QualificationFilename 'Choose the already-denoised PFM' $second
        Set-QualificationFilename 'Save as a new RGB PFM (no overwrite)' $output
        $null=Wait-QualificationState {
            if ([RustyAmdNrQaNative]::GetForegroundWindow() -eq $window) { $true }
        } 'installed-window-did-not-resume'
    }
    Use-QualificationImage
    $imageReport=Wait-QualificationState { Find-QualificationScope 'Last native operation' 'New PFM image saved' } 'native-pfm-not-saved' 250
    if (-not (Confirm-QualificationText $imageReport '^Processed 2 . 2 pixels using the warp Direct3D image stage\.$')) {
        throw 'image-warp-dispatch-not-confirmed'
    }
    $image=Test-QualificationPfm $output $before $denoised 0.65 0.25
    if (($firstHash -cne (Get-QualificationHash $first)) -or ($secondHash -cne (Get-QualificationHash $second)) -or
        $image.sha256 -in @($firstHash,$secondHash)) { throw 'image-input-or-output-integrity' }

    $phase='exclusive-output'
    Use-QualificationImage
    $collision=Wait-QualificationState { Find-QualificationScope 'Last native operation' 'Image operation did not finish' } 'output-collision-not-refused' 90
    if (-not (Confirm-QualificationText $collision 'existing files are never overwritten|Nothing was overwritten') -or
        $image.sha256 -cne (Get-QualificationHash $output) -or
        $firstHash -cne (Get-QualificationHash $first) -or $secondHash -cne (Get-QualificationHash $second)) {
        throw 'output-collision-mutated-files'
    }
    $image.backend='warp'; $image.inputFilesUnchanged=$true; $image.overwriteRejected=$true; $image.nativeDialogs=6
    $receipt.image=$image

    $phase='remove-generation'
    $card=Wait-QualificationState { Find-QualificationScope $name "Remove $name" } 'selected-removal-unavailable'
    Enter-QualificationControl (Find-QualificationNamed $card "Remove $name") "Remove $name"
    $remove=Wait-QualificationState { Find-QualificationScope 'Review native removal' 'Deactivate and keep files' } 'removal-consent-unavailable'
    if ($null -eq (Find-QualificationNamed $remove $selected.generation) -or
        $null -eq (Find-QualificationNamed $remove $payload) -or
        -not (Find-QualificationNamed $remove 'Cancel').Current.HasKeyboardFocus) { throw 'removal-not-exactly-scoped' }
    Enter-QualificationControl (Find-QualificationNamed $remove 'Deactivate and keep files') 'Deactivate and keep files'
    $null=Wait-QualificationState { Find-QualificationScope 'Last native operation' 'Managed installation deactivated' } 'removal-not-witnessed' 60
    $retired=Join-Path $component ('removed-'+$selected.generation.Substring('generation-'.Length))
    $tombstone=$retired+'.json'
    $retained=Join-Path $retired 'payload'
    foreach ($directory in @($retired,$retained)) { Assert-QualificationPlain $directory $true }
    $tomb=Read-QualificationReceipt $tombstone
    if ((Test-Path -LiteralPath $cursor) -or (Test-Path -LiteralPath $selectedFolder) -or
        $tomb.generation -cne $selected.generation -or (Get-QualificationHash $tombstone) -cne $selectedHash -or
        (Get-QualificationHash (Join-Path $retained 'rusty-amd-nr-stage.exe')) -cne $stageHash -or
        (Get-QualificationHash (Join-Path $retained 'AMDNR_NOTICE.txt')) -cne $noticeHash) { throw 'recovery-receipt-mismatch' }
    Enter-QualificationControl (Find-QualificationNamed $automation 'Check this PC') 'Check this PC'
    $null=Wait-QualificationState {
        $card=Find-QualificationScope $name $install
        $null -ne $card -and $null -ne (Find-QualificationNamed $card 'Not installed')
    } 'deactivated-state-not-witnessed'
    foreach ($asset in $assetNames) {
        if ((Get-QualificationHash (Join-Path $retained $asset)) -cne $assetHashes[$asset]) { throw 'recovered-asset-mismatch' }
    }
    $receipt.removal=@{generationMatched=$true;activePointerAbsent=$true;recoveryRetained=$true;payloadHashesUnchanged=$true}
    $receipt.status='qualified'
    $phase='complete'
} catch {
    # Never serialize exception strings, control dumps, file paths or contents.
    $receipt.status='unverified'
    Write-Warning ('The internal installed AMDNR qualification did not complete at: '+$phase)
} finally {
    if ($null -ne $app) {
        try {
            if (-not $app.HasExited) {
                $null=$app.CloseMainWindow()
                if (-not $app.WaitForExit(8000)) {
                    $app.Kill()
                    if (-not $app.WaitForExit(8000)) { throw 'owned-app-still-running' }
                }
            }
        } catch {
            $receipt.status='unverified'; $phase='owned-app-close'
        } finally { $app.Dispose() }
    }
    if ($null -ne $scratch -and (Test-Path -LiteralPath $scratch) -and $phase -ne 'owned-app-close') {
        try {
            foreach ($delay in @(0,200,600,1500,2500)) {
                if ($delay) { Start-Sleep -Milliseconds $delay }
                try { Remove-QualificationScratch $scratch; break }
                catch { if (-not (Test-Path -LiteralPath $scratch)) { break } }
            }
            $receipt.scratchCleaned=-not (Test-Path -LiteralPath $scratch)
        } catch { $receipt.scratchCleaned=$false }
        if (-not $receipt.scratchCleaned) { $receipt.status='unverified'; $phase='scratch-cleanup' }
    }
    $receipt.phase=$phase
    try {
        if ([IO.Path]::IsPathRooted($Evidence) -and $Evidence -match '^[A-Z]:\\' -and
            [IO.Path]::GetExtension($Evidence) -ceq '.json') {
            $stream=[IO.File]::Open($Evidence,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
            try {
                $bytes=[Text.UTF8Encoding]::new($false).GetBytes(($receipt | ConvertTo-Json -Depth 6 -Compress)+[Environment]::NewLine)
                $stream.Write($bytes,0,$bytes.Length)
            } finally { $stream.Dispose() }
        }
    } catch {
        $receipt.status='unverified'
        Write-Warning 'Could not write the new bounded qualification report.'
    }
}
if ($receipt.status -ne 'qualified') { exit 1 }
Write-Output 'Internal installed AMDNR software-only qualification passed.'
