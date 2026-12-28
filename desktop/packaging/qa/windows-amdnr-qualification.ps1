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
    schemaVersion=1; status='unverified'; phase='preflight'; step='preflight'; failureCode=$null; elapsedMs=$null; appSha256=$null
    foregroundAtFailure=$null; library=$null; install=$null; warp=$null; warpObservation=$null; firstSpatialWitness=$null; image=$null; temporal=$null; removal=$null; filePicker=$null
    physicalHardware='not-tested'; neuralInference='not-tested'; scratchCleaned=$false
}
$phase='preflight'
$step='verify-native-environment'
$runTime=[Diagnostics.Stopwatch]::StartNew()
$ownedAppStopped=$true
$app=$null
$scratch=$null

function Get-QualificationFailureCode([Exception] $Failure) {
    # Do not publish the raw message, provider arguments, automation names,
    # file paths or dumps. Match only exact stable codes, including wrapped
    # MethodInvocationException causes, or class the sanitized failure.
    $allowed=@(
        'app-digest-mismatch', 'bundled-copy-mismatch', 'catalog-nav-unavailable', 'qualification-contract-invalid', 'selected-graphics-generation-changed',
        'deactivated-state-not-witnessed', 'discovery-control-unavailable', 'existing-managed-state',
        'filtered-catalog-state-unverified', 'fixture-output-not-new', 'fresh-managed-state-not-witnessed',
        'image-control-default-changed', 'image-input-or-output-integrity', 'image-review-unavailable',
        'image-safety-disclosure-missing', 'image-warp-dispatch-not-confirmed', 'install-consent-unavailable', 'image-conservative-focus-missing', 'removal-safety-disclosure-missing',
        'installed-app-exited', 'installed-foreground-unavailable', 'installed-hwnd-unavailable',
        'installed-managed-state-not-witnessed', 'installed-uia-unavailable', 'installed-window-did-not-resume',
        'internal-install-evidence-missing', 'internal-install-scope-missing', 'internal-recipe-unavailable',
        'invalid-path-contract', 'invalid-receipt', 'managed-install-not-witnessed',
        'native-catalog-unavailable', 'native-default-unavailable', 'native-file-dialog-did-not-accept',
        'native-file-dialog-not-owned', 'native-file-dialog-not-witnessed', 'native-filename-field-not-unique',
        'native-filename-field-unverified', 'native-filename-fixture-outside-scope', 'native-filename-scope-unbounded', 'native-filename-not-typed', 'native-interactive-windows-required', 'native-overview-unavailable',
        'native-shell-control-ambiguous', 'native-shell-scope-unbounded', 'native-shell-action-unverified',
        'native-shell-fixture-invalid', 'native-shell-folder-unverified',
        'native-shell-save-default-unverified', 'native-shell-filename-readback-unverified', 'native-pfm-not-saved', 'native-search-not-fresh-editable','native-search-not-unique', 'native-search-unavailable',
        'native-target-not-selected', 'native-target-selector-unavailable', 'non-plain-path',
        'not-current-user-internal-nsis', 'operation-unlocked-before-verifying', 'output-collision-mutated-files',
        'output-collision-not-refused', 'output-collision-fixture-not-distinct', 'oversized-receipt', 'owned-app-still-running',
        'owned-launch-unavailable', 'pfm-fixture-channels', 'pfm-fixture-platform',
        'pfm-output-header', 'pfm-output-sample', 'pfm-output-shape',
        'receipt-selection-mismatch', 'recipe-filter-not-typed', 'recovered-asset-mismatch',
        'recovery-receipt-mismatch', 'removal-consent-unavailable', 'removal-not-exactly-scoped',
        'removal-not-witnessed', 'scratch-redirected', 'selected-removal-unavailable',
        'uia-control-not-enabled', 'uia-focus-not-witnessed', 'uia-invalid-typed-value',
        'uia-key-not-delivered', 'uia-lost-foreground', 'uia-no-readable-value',
        'uia-not-owned', 'uia-reveal-not-witnessed', 'uia-wrong-control', 'unexpected-legacy-catalog',
        'unfiltered-rocm-card-unavailable', 'verified-stage-not-usable', 'warp-sample-receipt-invalid',
        'warp-verification-not-passed', 'warp-verification-returned-failure', 'wrong-product',
        'library-inspector-not-witnessed', 'temporal-select-missing', 'temporal-select-not-witnessed',
        'temporal-number-not-witnessed', 'temporal-defaults-not-witnessed', 'temporal-mode-plan-not-witnessed',
        'temporal-picker-scope', 'temporal-output-not-new', 'temporal-pair-not-saved',
        'temporal-pair-inventory', 'temporal-pfm-size', 'temporal-pfm-header', 'temporal-pfm-nonfinite',
        'temporal-pfm-numeric', 'temporal-warp-receipt-not-witnessed', 'temporal-carry-not-distinct',
        'temporal-cancel-not-witnessed', 'temporal-collision-not-witnessed', 'temporal-fixture-changed'
    )
    $category='unexpected-qualification-error'
    $cause=$Failure
    for ($depth=0; $null -ne $cause -and $depth -lt 8; $depth++) {
        if ($allowed -ccontains $cause.Message) { return $cause.Message }
        switch -CaseSensitive ($cause.GetType().FullName) {
            'System.UnauthorizedAccessException' { $category='qualification-access-denied' }
            'System.IO.FileNotFoundException' { $category='qualification-file-unavailable' }
            'System.IO.DirectoryNotFoundException' { $category='qualification-file-unavailable' }
            'System.Windows.Automation.ElementNotAvailableException' { $category='uia-element-unavailable' }
            'System.Windows.Automation.ElementNotEnabledException' { $category='uia-element-disabled' }
            'System.Runtime.InteropServices.COMException' { $category='uia-com-failure' }
            'System.ComponentModel.Win32Exception' { $category='qualification-native-api-failure' }
        }
        $cause=$cause.InnerException
    }
    return $category
}

function Get-QualificationExactTextPattern([string] $Expected) {
    if ([string]::IsNullOrWhiteSpace($Expected)) { throw 'qualification-contract-invalid' }
    return '\A'+[Regex]::Escape($Expected)+'\z'
}

function Get-QualificationWarpFailure([string] $Line,[string] $Recipe) {
    $prefix=$Recipe+': '
    if ($Line.Length -gt 608 -or -not $Line.StartsWith($prefix,[StringComparison]::Ordinal)) { return $null }
    $detail=$Line.Substring($prefix.Length)
    $category=switch -CaseSensitive -Exact ($detail) {
        'Wait for the current workstation operation to finish.' {'app-operation-busy'}
        'This component has another active operation; wait for it before retrying.' {'component-operation-busy'}
        'The Windows runtime did not confirm the selected generation. Check this PC before trying again.' {'generation-not-confirmed'}
        'The reviewed component generation has changed. Refresh and retry.' {'generation-changed'}
        'A graphics resource does not match this desktop build''s embedded receipt.' {'asset-receipt-mismatch'}
        'A bundled graphics resource has the wrong size.' {'asset-size-mismatch'}
        'The installed graphics stage did not complete; no output was published.' {'stage-did-not-complete'}
        'The graphics stage result did not match its fixed interface.' {'stage-result-invalid'}
        'The graphics stage did not return the exact requested backend proof.' {'stage-backend-proof-invalid'}
        'The graphics stage did not supply bounded completion evidence.' {'stage-evidence-unbounded'}
        'Windows executable timed out after 35000 ms.' {'stage-timeout'}
        'Windows executable canceled.' {'stage-canceled'}
        'Windows executable canceled before it ran.' {'stage-canceled'}
        'Windows executable canceled before launch.' {'stage-canceled'}
    }
    if ($category) { return @{category=$category; win32=$null} }
    $start=[Regex]::Match($detail,'\ACould not start the exact Windows executable in its job: [^\r\n]{1,180} \(os error ([0-9]{1,5})\)\z')
    if ($start.Success) {
        $code=[int]$start.Groups[1].Value
        if ($code -le 65535) { return @{category='stage-launch-failed'; win32=$code} }
    }
    return $null
}

function Read-QualificationWarpObservation {
    param([System.Collections.IDictionary] $Observation,[string] $Recipe)
    # No root-wide UI dump. Retain only exact fixed UI predicates and a
    # reviewed error category/code from the scoped native-operation report.
    if ($app.HasExited -or -not [RustyAmdNrQaNative]::Owned($window,$app.Id)) {
        $Observation.readback='owned-window-unavailable'; return
    }
    $labels=$qualificationContract.report
    $Observation.namedScope=[bool](Find-QualificationNamed $automation $labels.scope)
    $Observation.passTitleInApp=[bool](Find-QualificationNamed $automation $labels.verified)
    $Observation.warpBadgeInApp=[bool](Find-QualificationNamed $automation $labels.warpOnlyBadge)
    $Observation.hardwareBadgeInApp=[bool](Find-QualificationNamed $automation $labels.hardwareBadge)
    $Observation.verifyTitleStillEnabled=$false
    $card=Find-QualificationInspector $Recipe "Verify $Recipe"
    $verify=Find-QualificationNamed $card "Verify $Recipe" ([System.Windows.Automation.ControlType]::Button)
    if ($null -ne $verify) { $Observation.verifyTitleStillEnabled=$verify.Current.IsEnabled }
    $failed=Find-QualificationScope $labels.scope $labels.verifyFailed
    $Observation.scopedFailure=$null -ne $failed
    if ($null -ne $failed) {
        $Observation.failure=@{category='other-scoped-failure';win32=$null}
        $textOnly=[System.Windows.Automation.PropertyCondition]::new(
            [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Text)
        $lines=$failed.FindAll([System.Windows.Automation.TreeScope]::Descendants,$textOnly)
        if ($lines.Count -le 32) {
            foreach ($line in $lines) {
                $known=Get-QualificationWarpFailure $line.Current.Name $Recipe
                if ($null -ne $known) { $Observation.failure=$known; break }
            }
        }
    }
    $Observation.readback='observed'
}

function Assert-QualificationSelection([string] $Pointer,[string] $Generation,[string] $Hash) {
    if ((Read-QualificationReceipt $Pointer).generation -cne $Generation -or
        (Get-QualificationHash $Pointer) -cne $Hash) { throw 'selected-graphics-generation-changed' }
}

function Find-QualificationLibraryRow([string] $Name) {
    $list=Find-QualificationNamed $automation 'Components' ([System.Windows.Automation.ControlType]::List)
    return Find-QualificationNamed $list $Name ([System.Windows.Automation.ControlType]::Button)
}
function Find-QualificationInspector([string] $Name,[string] $Child) {
    # The WebView accessibility projection of #library-inspector is the
    # named details region, distinct from the collapsed library row button.
    $scope=Find-QualificationScope $Name 'Close details'
    if ($null -ne $scope -and (Find-QualificationNamed $scope 'Component ID') -and
        (Find-QualificationNamed $scope $Child)) { return $scope }
    return $null
}
function Find-QualificationRegisteredInspector {
    param([string] $Name,[string] $InstallLabel,[string] $VerifyLabel,[object] $ButtonKind)
    # A registered selection must expose Verify, not the absent-state Install.
    $scope=Find-QualificationInspector $Name $VerifyLabel
    if ($null -eq $scope -or -not (Find-QualificationNamed $scope 'amd-nr-stage') -or
        -not (Find-QualificationNamed $scope 'Detected') -or
        (Find-QualificationNamed $scope $InstallLabel $ButtonKind)) { return $null }
    $verify=Find-QualificationNamed $scope $VerifyLabel $ButtonKind
    if ($null -ne $verify -and $verify.Current.IsEnabled) { return $scope }
    return $null
}
function Assert-QualificationImageScope {
    param([System.Windows.Automation.AutomationElement] $Dialog)
    $spec=$qualificationContract.image
    $deviceProof='Only backends verified for this generation can be selected. WARP runs in software. Direct3D GPU uses the adapter verified in this session, with no software fallback. If that adapter is unavailable, verify again.'
    foreach ($statement in @($spec.body,$deviceProof,$spec.scope,$spec.mixPlan)) {
        if (-not (Confirm-QualificationExactText $Dialog $statement)) { throw 'image-safety-disclosure-missing' }
    }
    $cancel=Find-QualificationNamed $Dialog $qualificationContract.cancel ([System.Windows.Automation.ControlType]::Button)
    if ($null -eq $cancel -or -not $cancel.Current.HasKeyboardFocus) { throw 'image-conservative-focus-missing' }
}

function Get-QualificationHash([string] $Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}
# Optional first-operation witness, never a qualification gate. Only already
# checked synthetic facts and closed proof fields are copied; no provider
# names, raw values, handles, paths, or file contents can enter the receipt.
function Get-QualificationFirstSpatialWitness {
    # Leave arguments uncoerced: PowerShell's typed parameter binding and
    # collection comparisons could otherwise make malformed observations
    # appear to be the scalar facts produced by the actual QA routines.
    param($Pickers,$Image,$WarpReportVerified,$ExpectedInputHashes,$ObservedInputHashes)
    if ($WarpReportVerified -isnot [bool] -or -not $WarpReportVerified -or
        $Pickers -isnot [array] -or $Pickers.Rank -ne 1 -or $Pickers.Count -ne 3 -or
        $Image -isnot [Collections.IDictionary] -or
        $ExpectedInputHashes -isnot [array] -or $ExpectedInputHashes.Rank -ne 1 -or $ExpectedInputHashes.Count -ne 2 -or
        $ObservedInputHashes -isnot [array] -or $ObservedInputHashes.Rank -ne 1 -or $ObservedInputHashes.Count -ne 2) { return $null }
    $digest=$Image['sha256']
    if ($digest -isnot [string] -or $digest -cnotmatch '\A[a-f0-9]{64}\z') { return $null }
    # Test-QualificationPfm supplies Int32 dimensions, channel count and
    # byte[].Length. Do not accept strings, arrays or Boolean substitutions.
    foreach ($key in @('width','height','channelsChecked','bytes')) {
        if ($Image[$key] -isnot [int]) { return $null }
    }
    if ($Image['width'] -ne 2 -or $Image['height'] -ne 2 -or
        $Image['channelsChecked'] -ne 12 -or $Image['bytes'] -ne 60) { return $null }
    for ($i=0;$i -lt 2;$i++) {
        if ($ExpectedInputHashes[$i] -isnot [string] -or $ObservedInputHashes[$i] -isnot [string] -or
            $ExpectedInputHashes[$i] -cnotmatch '\A[a-f0-9]{64}\z' -or
            $ExpectedInputHashes[$i] -cne $ObservedInputHashes[$i] -or
            $digest -ceq $ExpectedInputHashes[$i]) { return $null }
    }
    foreach ($picker in $Pickers) {
        if ($picker -isnot [Collections.IDictionary]) { return $null }
        foreach ($flag in @('fixtureAdmitted','namedActionInvoked','closed')) {
            if ($picker[$flag] -isnot [bool] -or -not $picker[$flag]) { return $null }
        }
        foreach ($flag in @('typed','collisionSeeded','collisionSentinelVerified')) {
            if ($picker[$flag] -isnot [bool] -or $picker[$flag]) { return $null }
        }
    }
    for ($i=0;$i -lt 2;$i++) {
        if ($Pickers[$i]['state'] -isnot [string] -or
            $Pickers[$i]['state'] -cne 'owned-filename-value-and-open') { return $null }
        foreach ($flag in @('filenameValueSet','filenameReadBack')) {
            if ($Pickers[$i][$flag] -isnot [bool] -or -not $Pickers[$i][$flag]) { return $null }
        }
    }
    $save=$Pickers[2]
    if ($save['state'] -isnot [string] -or $save['state'] -cne 'owned-shell-save-accepted') { return $null }
    foreach ($flag in @('saveDefaultMatched','folderWitness')) {
        if ($save[$flag] -isnot [bool] -or -not $save[$flag]) { return $null }
    }
    foreach ($flag in @('filenameValueSet','filenameReadBack')) {
        if ($save[$flag] -isnot [bool] -or $save[$flag]) { return $null }
    }
    $native=$save['canonicalNative']; $named=$save['canonicalSaveLabel']
    $action=$save['canonicalAction']; $read=$save['saveDefaultRead']; $type=$save['saveTypeProof']
    if ($native -isnot [bool] -or $named -isnot [bool] -or ($named -and -not $native) -or
        $action -isnot [string] -or $read -isnot [string] -or $type -isnot [string]) { return $null }
    if ($native) {
        if ($action -cnotin @('returned-transition','uncertain-transition')) { return $null }
    } elseif ($action -cne 'not-requested') { return $null }
    $outline=$null
    if ($named) {
        if ($read -cnotin @('combo-match','edit-match','combo-stem-pfm-type-match')) { return $null }
    } elseif ($read -cne 'not-read') { return $null }
    if ($read -ceq 'combo-stem-pfm-type-match') {
        $observed=$save['saveTypeOutline']
        if ($type -cne 'exact-pfm-selection' -or $observed -isnot [Collections.IDictionary]) { return $null }
        # Get-QualificationSaveTypeOutline supplies Int32 counts.
        foreach ($key in @('textRoles','otherRoles','paneRoles','comboRoles')) {
            if ($observed[$key] -isnot [int]) { return $null }
        }
        if ($observed['textRoles'] -ne 1 -or $observed['otherRoles'] -ne 0) { return $null }
        if ($observed['paneRoles'] -eq 1 -and $observed['comboRoles'] -eq 0) {
            $outline=@{paneRoles=1;comboRoles=0;textRoles=1;otherRoles=0}
        } elseif ($observed['paneRoles'] -eq 0 -and $observed['comboRoles'] -eq 1) {
            $outline=@{paneRoles=0;comboRoles=1;textRoles=1;otherRoles=0}
        } else { return $null }
    } elseif ($type -cne 'not-requested' -or $null -ne $save['saveTypeOutline']) { return $null }
    return [ordered]@{
        backend='warp'; nativeReportVerified=$true; nativeDialogs=3; width=2; height=2; channelsChecked=12; bytes=60;
        sha256=$digest; inputFilesUnchanged=$true; outputDistinctFromInputs=$true
        save=[ordered]@{
            canonicalNative=$native; canonicalSaveLabel=$named; canonicalAction=$action
            saveDefaultRead=$read; saveTypeProof=$type; saveTypeOutline=$outline
            saveDefaultMatched=$true; folderWitness=$true; namedActionInvoked=$true; closed=$true
            filenameValueSet=$false; filenameReadBack=$false; collisionSeeded=$false; collisionSentinelVerified=$false; typed=$false
        }
    }
}

function Assert-QualificationCollisionOutcome {
    param([bool] $RefusalObserved,[bool] $SeedVerified,[string] $ExpectedComputedHash,
        [string] $ExpectedSentinelHash,[string] $DestinationHash,[string] $SentinelSourceHash,[string] $BackupHash)
    if (-not $RefusalObserved -or -not $SeedVerified) { throw 'output-collision-not-refused' }
    if ($ExpectedComputedHash -ceq $ExpectedSentinelHash) { throw 'output-collision-fixture-not-distinct' }
    if ($DestinationHash -cne $ExpectedSentinelHash -or $SentinelSourceHash -cne $ExpectedSentinelHash -or
        $BackupHash -cne $ExpectedComputedHash) { throw 'output-collision-mutated-files' }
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
    $step='verify-installed-nsis-path'
    if (-not [IO.Path]::IsPathRooted($InstalledApp) -or -not [IO.Path]::IsPathRooted($Evidence) -or
        $InstalledApp -notmatch '^[A-Z]:\\' -or $Evidence -notmatch '^[A-Z]:\\' -or
        [IO.Path]::GetExtension($Evidence) -cne '.json' -or (Test-Path -LiteralPath $Evidence)) { throw 'invalid-path-contract' }
    Assert-QualificationPlain $InstalledApp $false
    $installedDir=[IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($InstalledApp))
    if ([IO.Path]::GetFileName($InstalledApp) -cne 'rusty-stack-desktop.exe') { throw 'wrong-product' }
    Assert-QualificationPlain (Join-Path $installedDir 'uninstall.exe') $false
    if (-not (Confirm-InternalNsis $installedDir)) { throw 'not-current-user-internal-nsis' }
    $step='authenticate-installed-package-files'
    $bundled=Join-Path $installedDir 'amd-nr-internal'
    Assert-QualificationPlain $bundled $true
    $assetNames=@('rusty-amd-nr-stage.exe','AMDNR_NOTICE.txt','COPYING','provenance.json',
        'source\desktop\components\amd-nr\src\direct3d.cpp',
        'source\desktop\components\amd-nr\src\temporal.cpp',
        'source\desktop\components\amd-nr\src\temporal-file.cpp')
    $assetHashes=@{}
    foreach ($asset in $assetNames) {
        $file=Join-Path $bundled $asset
        Assert-QualificationPlain $file $false
        $assetHashes[$asset]=Get-QualificationHash $file
    }
    if ((Get-QualificationHash $InstalledApp) -cne $AppSha256.ToLowerInvariant()) { throw 'app-digest-mismatch' }
    $receipt.appSha256=$AppSha256.ToLowerInvariant()

    $step='create-inert-owned-fixtures'
    $local=[Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
    Assert-QualificationPlain $local $true
    $component=Join-Path $local 'Rusty Stack\components\amd-nr-stage\0.3.4.2-port.1'
    if (Test-Path -LiteralPath $component) { throw 'existing-managed-state' }
    $temporary=if ([string]::IsNullOrWhiteSpace($env:RUNNER_TEMP)) {[IO.Path]::GetTempPath()} else {$env:RUNNER_TEMP}
    $temporary=[IO.Path]::GetFullPath($temporary)
    Assert-QualificationPlain $temporary $true
    $scenario=[Guid]::NewGuid().ToString('N')
    $scratch=Join-Path $temporary ('rusty-amdnr-qa-'+$scenario)
    $null=New-Item -ItemType Directory -Path $scratch
    $profile=Join-Path $scratch 'webview'
    $null=New-Item -ItemType Directory -Path $profile

    $step='load-native-uia-helper'
    . (Join-Path $PSScriptRoot 'windows-amdnr-qualification-uia.ps1')
    . (Join-Path $PSScriptRoot 'windows-amdnr-shell-picker.ps1')
    . (Join-Path $PSScriptRoot 'windows-amdnr-qualification-fixture.ps1')
    . (Join-Path $PSScriptRoot 'windows-amdnr-temporal-qualification.ps1')
    $step='load-reviewed-qualification-contract'
    $contractPath=Join-Path $PSScriptRoot 'windows-amdnr-qualification-contract.json'
    Assert-QualificationPlain $contractPath $false
    if ((Get-Item -LiteralPath $contractPath).Length -gt 8192) { throw 'qualification-contract-invalid' }
    $qualificationContract=[IO.File]::ReadAllText($contractPath) | ConvertFrom-Json
    if ($qualificationContract.schemaVersion -ne 1) { throw 'qualification-contract-invalid' }
    $phase='launch-and-discover'
    $step='start-registered-app'
    $launch=[Diagnostics.ProcessStartInfo]::new($InstalledApp)
    $launch.WorkingDirectory=$installedDir
    $launch.UseShellExecute=$false
    $launch.EnvironmentVariables['WEBVIEW2_USER_DATA_FOLDER']=$profile
    $launch.EnvironmentVariables.Remove('WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS')
    $app=[Diagnostics.Process]::Start($launch)
    $ownedAppStopped=$null -eq $app
    if ($null -eq $app) { throw 'owned-launch-unavailable' }
    $step='wait-owned-visible-main-window'
    $window=Wait-QualificationState {
        $app.Refresh()
        $candidate=$app.MainWindowHandle
        if ($app.MainWindowTitle -ceq 'Rusty Stack' -and [RustyAmdNrQaNative]::Owned($candidate,$app.Id)) { $candidate }
    } 'installed-hwnd-unavailable' 50
    $step='confirm-owned-foreground'
    $null=Wait-QualificationState {
        [RustyAmdNrQaNative]::TryFocus($window,$app.Id)
    } 'installed-foreground-unavailable' 5
    $step='resolve-owned-uia-root'
    $automation=[System.Windows.Automation.AutomationElement]::FromHandle($window)
    if ($null -eq $automation -or $automation.Current.ProcessId -ne $app.Id) { throw 'installed-uia-unavailable' }
    $step='verify-clean-native-overview'
    $null=Wait-QualificationState { Find-QualificationNamed $automation 'Control room' } 'native-overview-unavailable'
    $null=Wait-QualificationState { Find-QualificationNamed $automation 'Ready to check this PC' } 'native-default-unavailable'
    Confirm-QualificationNativeTarget
    $step='activate-components-hyperlink'
    $catalogLink=Wait-QualificationState {
        Find-QualificationNamed $automation 'Components' ([System.Windows.Automation.ControlType]::Hyperlink)
    } 'catalog-nav-unavailable'
    Enter-QualificationControl $catalogLink 'Components' -Hyperlink
    $step='verify-native-component-library'
    $null=Wait-QualificationState { Find-QualificationNamed $automation 'Component library' } 'native-catalog-unavailable'
    if (Find-QualificationNamed $automation 'Select ROCm for review') { throw 'unexpected-legacy-catalog' }
    $name='AMDNR image stages'
    $install='Install bundled image stages'
    $step='verify-unfiltered-stage-and-rocm'
    $null=Wait-QualificationState { Find-QualificationLibraryRow $name } 'internal-recipe-unavailable'
    $null=Wait-QualificationState { Find-QualificationLibraryRow 'AMD ROCm SDK' } 'unfiltered-rocm-card-unavailable'
    $step='type-owned-catalog-filter'
    $search=Wait-QualificationState {
        Find-QualificationCatalogSearch
    } 'native-search-unavailable'
    Type-QualificationRecipe $search
    $step='verify-filtered-library-row'
    $row=Wait-QualificationState {
        $stageRow=Find-QualificationLibraryRow $name
        if ($null -ne $stageRow -and -not (Find-QualificationLibraryRow 'AMD ROCm SDK')) { return $stageRow }
    } 'filtered-catalog-state-unverified' 8
    $step='open-exact-library-inspector'
    if (Find-QualificationInspector $name $install) { throw 'library-inspector-not-witnessed' }
    Enter-QualificationControl $row $name
    $card=Wait-QualificationState { Find-QualificationInspector $name $install } 'library-inspector-not-witnessed'
    if (-not (Find-QualificationNamed $card 'Per-user scope') -or -not (Find-QualificationNamed $card 'amd-nr-stage')) {
        throw 'library-inspector-not-witnessed'
    }
    $receipt.library=@{nativeRowOpened=$true; inspectorScoped=$true; exactRecipe=$true; nativeFilterWitnessed=$true}
    $step='activate-real-readonly-discovery'
    $discover=Wait-QualificationState {
        Find-QualificationNamed $automation 'Check this PC' ([System.Windows.Automation.ControlType]::Button)
    } 'discovery-control-unavailable'
    Enter-QualificationControl $discover 'Check this PC'
    $step='verify-fresh-managed-state'
    $card=Wait-QualificationState {
        param($stageName,$installLabel)
        $found=Find-QualificationInspector $stageName $installLabel
        if ($null -ne $found -and (Find-QualificationNamed $found 'Not installed')) { $found }
    } 'fresh-managed-state-not-witnessed' -QualificationProbeArgs @($name,$install)

    $phase='install-consent'
    $step='activate-stage-install-review'
    Enter-QualificationControl (Find-QualificationNamed $card $install) $install
    $step='verify-install-review-scope'
    $dialog=Wait-QualificationState { Find-QualificationScope 'Review native install' 'Confirm install' } 'install-consent-unavailable'
    $source='https://github.com/3zwr1/AMD-NR---OptiScaler/tree/f1fbfac5846987aae5adbf41a980aea82006a11d'
    foreach ($label in @('Publisher source','Download size','0 B','Per-user install scope',$source)) {
        if ($null -eq (Find-QualificationNamed $dialog $label)) { throw 'internal-install-evidence-missing' }
    }
    if (-not (Confirm-QualificationText $dialog '^Internal owner-held build only\.') -or
        -not (Find-QualificationNamed $dialog 'Cancel').Current.HasKeyboardFocus) { throw 'internal-install-scope-missing' }
    $step='grant-exact-reviewed-install'
    Enter-QualificationControl (Find-QualificationNamed $dialog 'Confirm install') 'Confirm install'

    $phase='installed-generation'
    $step='await-install-outcome'
    $null=Wait-QualificationState { Find-QualificationScope 'Last native operation' 'Installer reported success' } 'managed-install-not-witnessed' 90
    $step='attest-installed-managed-files'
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
    $step='verify-installed-discovery-state'
    $verifyName="Verify $name"
    $card=Wait-QualificationState {
        param($stageName,$installLabel,$verifyLabel)
        Find-QualificationRegisteredInspector $stageName $installLabel $verifyLabel ([System.Windows.Automation.ControlType]::Button)
    } 'installed-managed-state-not-witnessed' -QualificationProbeArgs @($name,$install,$verifyName)
    if (Find-QualificationNamed $card 'Use native graphics stage') { throw 'operation-unlocked-before-verifying' }
    Assert-QualificationSelection $cursor $selected.generation $selectedHash
    $phase='warp-verification'
    $step='activate-exact-warp-verification'
    $receipt.warpObservation=[ordered]@{backend='warp'; keySubmitted=$false; progressObserved=$false;
        namedScope=$false; passTitleInApp=$false; scopedPass=$false; exactSoftwareProof=$false; scopedFailure=$false;
        warpBadgeInApp=$false; hardwareBadgeInApp=$false; verifyTitleStillEnabled=$false;
        readback='not-attempted'; failure=$null}
    try {
        Enter-QualificationControl (Find-QualificationNamed $card $verifyName ([System.Windows.Automation.ControlType]::Button)) $verifyName
        $receipt.warpObservation.keySubmitted=$true
        $step='await-exact-verification-result'
        $labels=$qualificationContract.report
        $report=Wait-QualificationState {
            $passed=Find-QualificationScope $labels.scope $labels.verified
            if ($null -ne $passed) { return $passed }
            if (-not $receipt.warpObservation.progressObserved) {
                $receipt.warpObservation.progressObserved=[bool](Find-QualificationNamed $automation $labels.verifying)
            }
        } 'warp-verification-not-passed' 70
        $receipt.warpObservation.scopedPass=$true
        $step='verify-software-renderer-sample-count'
        $receipt.warpObservation.exactSoftwareProof=Confirm-QualificationExactText $report $labels.warpProof
        if (-not $receipt.warpObservation.exactSoftwareProof) { throw 'warp-sample-receipt-invalid' }
        $step='verify-software-only-activated-generation'
        Assert-QualificationSelection $cursor $selected.generation $selectedHash
        $verifiedCard=Find-QualificationInspector $name $qualificationContract.image.use
        if ($null -eq $verifiedCard -or
            $null -eq (Find-QualificationNamed $verifiedCard $qualificationContract.report.warpOnlyBadge) -or
            $null -ne (Find-QualificationNamed $verifiedCard $qualificationContract.report.hardwareBadge)) {
            throw 'warp-sample-receipt-invalid'
        }
    } catch {
        $original=$_
        try { Read-QualificationWarpObservation $receipt.warpObservation $name }
        catch { $receipt.warpObservation.readback='uia-unavailable' }
        if ($receipt.warpObservation.scopedFailure -and
            (Get-QualificationFailureCode $original.Exception) -ceq 'warp-verification-not-passed') {
            throw 'warp-verification-returned-failure'
        }
        throw $original
    }

    $receipt.warp=@{backend='warp';samples=282;vendorId=5140;physicalHardwareClaimed=$false;generationMatched=$true}
    $receipt.warpObservation=$null # a qualified receipt needs no failure diagnostic

    $phase='synthetic-pfm'
    $step='create-synthetic-pfm-inputs'
    [double[][]]$before=@(@(1.0,0.2,0.1),@(0.2,1.0,0.3),@(0.2,0.3,0.1),@(0.4,0.5,0.2))
    [double[][]]$denoised=@(@(0.2,1.0,0.4),@(0.2,0.3,1.0),@(0.1,0.2,0.9),@(0.7,0.2,0.5))
    $first=Join-Path $scratch ('reference-'+$scenario+'.pfm')
    $second=Join-Path $scratch ('denoised-'+$scenario+'.pfm')
    $output=Join-Path $scratch $qualificationContract.picker.outputLeaf
    $marker=Join-Path $scratch ('witness-'+$scenario+'.pfm')
    $backup=Join-Path $scratch 'computed-original.pfm'
    Write-QualificationPfm $marker $before
    $markerHash=Get-QualificationHash $marker
    Write-QualificationPfm $first $before
    Write-QualificationPfm $second $denoised
    $firstHash=Get-QualificationHash $first
    $secondHash=Get-QualificationHash $second
    if (Test-Path -LiteralPath $output) { throw 'fixture-output-not-new' }

    $spatialPickers=[Collections.Generic.List[object]]::new()
    function Use-QualificationImage([switch] $SeedCollision) {
        $spec=$qualificationContract.image
        $script:step='open-verified-file-only-stage'
        Assert-QualificationSelection $cursor $selected.generation $selectedHash
        $ready=Wait-QualificationState { Find-QualificationInspector $name $spec.use } 'verified-stage-not-usable'
        Enter-QualificationControl (Find-QualificationNamed $ready $spec.use) $spec.use
        $script:step='verify-file-only-scope-and-device'
        $imageDialog=Wait-QualificationState { Find-QualificationScope $spec.use $spec.approve } 'image-review-unavailable'
        Assert-QualificationImageScope $imageDialog
        $op=Find-QualificationNamed $imageDialog $spec.operationLabel ([System.Windows.Automation.ControlType]::ComboBox)
        $device=Find-QualificationNamed $imageDialog $spec.deviceLabel ([System.Windows.Automation.ControlType]::ComboBox)
        foreach ($pair in @(@($op,$spec.mixLabel),@($device,$spec.warpLabel))) {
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
        $script:step='confirm-file-only-operation'
        Assert-QualificationSelection $cursor $selected.generation $selectedHash
        Enter-QualificationControl (Find-QualificationNamed $imageDialog $spec.approve) $spec.approve
        $script:step='pick-owned-reference-file'
        Use-QualificationShellPicker $qualificationContract.picker.reference $first $marker $qualificationContract.picker `
            -FixtureHash $firstHash -MarkerHash $markerHash
        $spatialPickers.Add($receipt.filePicker)
        $script:step='pick-owned-denoised-file'
        Use-QualificationShellPicker $qualificationContract.picker.denoised $second $marker $qualificationContract.picker `
            -FixtureHash $secondHash -MarkerHash $markerHash
        $spatialPickers.Add($receipt.filePicker)
        $script:step='pick-owned-output-file'
        Use-QualificationShellPicker $qualificationContract.picker.output $output $marker $qualificationContract.picker `
            -MarkerHash $markerHash -SeedCollision:$SeedCollision
        $spatialPickers.Add($receipt.filePicker)
        $script:step='resume-owned-app-after-file-picker'
        $null=Wait-QualificationState {
            if ([RustyAmdNrQaNative]::GetForegroundWindow() -eq $window) { $true }
        } 'installed-window-did-not-resume'
    }
    Use-QualificationImage
    $step='verify-native-warp-output-receipt'
    $imageReport=Wait-QualificationState {
        Find-QualificationScope $qualificationContract.report.scope $qualificationContract.report.saved
    } 'native-pfm-not-saved' 250
    if (-not (Confirm-QualificationExactText $imageReport ($name+': New PFM saved.')) -or
        -not (Confirm-QualificationExactText $imageReport $qualificationContract.report.mixSummary)) {
        throw 'image-warp-dispatch-not-confirmed'
    }
    $step='verify-computed-pfm-and-input-digests'
    $image=Test-QualificationPfm $output $before $denoised 0.65 0.25
    $observedFirstHash=Get-QualificationHash $first
    if ($firstHash -cne $observedFirstHash) { throw 'image-input-or-output-integrity' }
    $observedSecondHash=Get-QualificationHash $second
    if (($secondHash -cne $observedSecondHash) -or
        $image.sha256 -in @($firstHash,$secondHash)) { throw 'image-input-or-output-integrity' }

    # The first native WARP result and both input digests already passed.
    # Retain that closed evidence before the next dialog replaces filePicker.
    # Projection failure supplies no witness; it cannot change the existing
    # collision, six-picker, temporal or final qualification gates.
    try {
        $receipt.firstSpatialWitness=Get-QualificationFirstSpatialWitness -Pickers ($spatialPickers.ToArray()) `
            -Image $image -WarpReportVerified $true -ExpectedInputHashes @($firstHash,$secondHash) `
            -ObservedInputHashes @($observedFirstHash,$observedSecondHash)
    } catch { $receipt.firstSpatialWitness=$null }

    $phase='exclusive-output'
    # Begin with an absent name. Keep the verified compute result as a
    # separate backup and use the different PFM marker as the late collision.
    if ($image.sha256 -ceq $markerHash) { throw 'output-collision-fixture-not-distinct' }
    Assert-QualificationShellFixture $marker $markerHash
    [IO.File]::Move($output,$backup)
    Assert-QualificationShellFixture $backup $image.sha256
    Use-QualificationImage -SeedCollision
    $step='verify-existing-output-was-refused'
    $collision=Wait-QualificationState {
        Find-QualificationScope $qualificationContract.report.scope $qualificationContract.report.imageFailed
    } 'output-collision-not-refused' 90
    $collisionProved=(Confirm-QualificationExactText $collision ($name+': '+$qualificationContract.report.collisionBeforeWrite)) -or
        (Confirm-QualificationExactText $collision ($name+': '+$qualificationContract.report.collisionAtPublish))
    Assert-QualificationCollisionOutcome -RefusalObserved $collisionProved `
        -SeedVerified ($receipt.filePicker.collisionSeeded -and $receipt.filePicker.collisionSentinelVerified) `
        -ExpectedComputedHash $image.sha256 -ExpectedSentinelHash $markerHash `
        -DestinationHash (Get-QualificationShellFixtureHash $output) `
        -SentinelSourceHash (Get-QualificationShellFixtureHash $marker) `
        -BackupHash (Get-QualificationShellFixtureHash $backup)
    if ($firstHash -cne (Get-QualificationShellFixtureHash $first) -or
        $secondHash -cne (Get-QualificationShellFixtureHash $second)) { throw 'output-collision-mutated-files' }
    if ($spatialPickers.Count -ne 6 -or
        @($spatialPickers | Where-Object { -not $_.fixtureAdmitted -or -not $_.namedActionInvoked -or -not $_.closed -or $_.typed }).Count -ne 0 -or
        @($spatialPickers | Where-Object {
            $_.state -ceq 'owned-filename-value-and-open' -and $_.filenameValueSet -and $_.filenameReadBack
        }).Count -ne 4 -or
        @($spatialPickers | Where-Object {
            $_.state -ceq 'owned-shell-save-accepted' -and $_.saveDefaultMatched -and $_.folderWitness -and -not $_.filenameValueSet
        }).Count -ne 2) {
        throw 'native-shell-action-unverified'
    }
    $image.backend='warp'; $image.inputFilesUnchanged=$true; $image.overwriteRejected=$true
    $image.nativeDialogs=$spatialPickers.Count; $image.nativeSelection='exact-native-filename-value-and-named-invoke'
    $image.noShellKeystrokes=$true; $image.nativeSaveDefaultVerified=$true
    $image.collisionSentinelSha256=$markerHash
    $receipt.image=$image

    $phase='synthetic-temporal-pfm'
    $receipt.temporal=Invoke-QualificationTemporal $name $cursor $selected.generation $selectedHash

    $phase='remove-generation'
    $step='activate-exact-generation-deactivation-review'
    $deactivate="Deactivate $name"
    $card=Wait-QualificationState { Find-QualificationInspector $name $deactivate } 'selected-removal-unavailable'
    Enter-QualificationControl (Find-QualificationNamed $card $deactivate) $deactivate
    $step='verify-removal-scope-and-safe-default'
    $removalSpec=$qualificationContract.removal
    $remove=Wait-QualificationState { Find-QualificationScope $removalSpec.title $removalSpec.approve } 'removal-consent-unavailable'
    foreach ($label in @($removalSpec.componentLabel,$name,$removalSpec.generationLabel,
        $selected.generation,$removalSpec.locationLabel,$payload)) {
        if ($null -eq (Find-QualificationNamed $remove $label)) { throw 'removal-not-exactly-scoped' }
    }
    $cancel=Find-QualificationNamed $remove $qualificationContract.cancel ([System.Windows.Automation.ControlType]::Button)
    if ($null -eq $cancel -or -not $cancel.Current.HasKeyboardFocus) { throw 'removal-not-exactly-scoped' }
    foreach ($statement in @($removalSpec.body,$removalSpec.scope)) {
        if (-not (Confirm-QualificationExactText $remove $statement)) { throw 'removal-safety-disclosure-missing' }
    }
    $step='grant-exact-reviewed-removal'
    Assert-QualificationSelection $cursor $selected.generation $selectedHash
    Enter-QualificationControl (Find-QualificationNamed $remove $removalSpec.approve) $removalSpec.approve
    $removed=Wait-QualificationState {
        Find-QualificationScope $qualificationContract.report.scope $qualificationContract.report.removed
    } 'removal-not-witnessed' 60
    if (-not (Confirm-QualificationExactText $removed $qualificationContract.report.retained)) {
        throw 'removal-safety-disclosure-missing'
    }
    $step='attest-recovery-and-file-digests'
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
    $step='verify-deactivated-discovery-state'
    $null=Wait-QualificationState {
        $card=Find-QualificationInspector $name $install
        $null -ne $card -and $null -ne (Find-QualificationNamed $card 'Not installed')
    } 'deactivated-state-not-witnessed'
    foreach ($asset in $assetNames) {
        if ((Get-QualificationHash (Join-Path $retained $asset)) -cne $assetHashes[$asset]) { throw 'recovered-asset-mismatch' }
    }
    $receipt.removal=@{generationMatched=$true;activePointerAbsent=$true;recoveryRetained=$true;payloadHashesUnchanged=$true}
    $receipt.status='qualified'
    $phase='complete'
    $step='complete'
} catch {
    # Never serialize exception strings, control dumps, file paths or contents.
    $receipt.status='unverified'
    $receipt.failureCode=Get-QualificationFailureCode $_.Exception
    if ($receipt.failureCode -eq 'uia-lost-foreground' -and $null -ne $app) {
        # Observe only. Never steal a different window's focus or send keys.
        try { $receipt.foregroundAtFailure=[RustyAmdNrQaNative]::ForegroundScope($window,$app.Id) }
        catch { $receipt.foregroundAtFailure='unknown' }
    }
    Write-Warning ('Internal installed AMDNR qualification stopped: '+$phase+' / '+$step+' / '+$receipt.failureCode)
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
            $ownedAppStopped=$true
        } catch {
            $receipt.status='unverified'
            if (-not $receipt.failureCode) {
                $phase='owned-app-close'; $step='stop-owned-process'; $receipt.failureCode='owned-app-still-running'
            }
        } finally { $app.Dispose() }
    }
    if ($null -ne $scratch -and (Test-Path -LiteralPath $scratch) -and $ownedAppStopped) {
        try {
            foreach ($delay in @(0,200,600,1500,2500)) {
                if ($delay) { Start-Sleep -Milliseconds $delay }
                try { Remove-QualificationScratch $scratch; break }
                catch { if (-not (Test-Path -LiteralPath $scratch)) { break } }
            }
            $receipt.scratchCleaned=-not (Test-Path -LiteralPath $scratch)
        } catch { $receipt.scratchCleaned=$false }
        if (-not $receipt.scratchCleaned) {
            $receipt.status='unverified'
            if (-not $receipt.failureCode) {
                $phase='scratch-cleanup'; $step='retain-scratch-on-unsafe-cleanup'; $receipt.failureCode='scratch-cleanup-incomplete'
            }
        }
    }
    $receipt.phase=$phase
    $receipt.step=$step
    $receipt.elapsedMs=[long]$runTime.ElapsedMilliseconds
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
