$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'windows-rocm-hosted-once.ps1') -PreflightOnly -Evidence unused

function Expect($Actual,$Expected) {
    if ($Actual -cne $Expected) { throw "Fixture assertion failed: $Actual != $Expected" }
}
Expect $rocmMinimum 23025641940
Expect $rocmApproval '008486fa6bb739214408372f5646e48ddafa9724504546a3f642ca416e837463'
$facts=@{
    windows=$true; nativeX64=$true; processX64=$true; tokenObserved=$true
    elevated=$false; administrator=$false; interactiveDefaultDesktop=$true; knownPlainLocalAppData=$true
    volumeObserved=$true; fixedLocalNtfs=$true; availableBytes=$rocmMinimum
    priorStateObserved=$true; priorNormalApp=$false; priorManagedSdk=$false
}
Expect (Get-RocmHostedBlock $facts) 'none'
foreach ($case in @(
    @{key='tokenObserved';value=$false;code='ordinary-token-unverified'},
    @{key='elevated';value=$true;code='elevated-or-admin-token'},
    @{key='administrator';value=$true;code='elevated-or-admin-token'},
    @{key='interactiveDefaultDesktop';value=$false;code='interactive-stock-desktop-unavailable'},
    @{key='nativeX64';value=$false;code='native-x64-unavailable'},
    @{key='fixedLocalNtfs';value=$false;code='fixed-local-ntfs-unavailable'},
    @{key='availableBytes';value=$null;code='local-appdata-space-unverified'},
    @{key='availableBytes';value=($rocmMinimum-1);code='insufficient-local-appdata-space'},
    @{key='priorNormalApp';value=$true;code='prior-app-or-managed-sdk'},
    @{key='priorManagedSdk';value=$true;code='prior-app-or-managed-sdk'}
)) {
    $bad=$facts.Clone(); $bad[$case.key]=$case.value
    Expect (Get-RocmHostedBlock $bad) $case.code
}
$gen='generation-A12bC34dE56fG78h'
$digest='a'*64
$private='C:\Users\Private\DO-NOT-SERIALIZE'
$raw=@{
    case='rocm-legacy-first'; approval=$rocmApproval; status='qualified'
    review=@{recipe=@{id='rocm';version='10.2.0';sha256=$rocmArchiveSha;bytes=$rocmSdkBytes;expandedBytes=$rocmExpandedBytes}}
    uiWitness=@(@{ownedBrowser=$true;legacyProcessEnvironment=$true;private=$private})
    installConsent=@{title='Review native install'; focus='Cancel'; fields=@{
        Component='AMD ROCm SDK 10.2.0'; 'Download size'='5.23 GiB'; 'Publisher source'='https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html'
    }}
    installResult=@{title='Installer reported success';text=$private}
    installation=@{generation=$gen; receiptSha256=$digest; fileSha256=@{}
        retainedMarks=@('bin/hipInfo.exe','bin/amdhip64_7.dll','bin/rocm_kpack.dll')}
    cleanup=@{status='owned-scratch-removed'; detail=$private}
    removalResult=@{title='Managed installation deactivated';text=$private}
    removalConsent=@{managedGeneration=$gen}
    recoveryRetained=$true
    recovery=@{generation=$gen;directory='removed-A12bC34dE56fG78h';personalAdditionSha256=$digest;private=$private}
    host=@{baseline=@{graphics=@{observed=$true;amdDisplay=@()}}}
    verification=@{title='Verification did not pass';classification='no-visible-amd-device-in-probe';text=$private}
}
foreach ($item in $rocmFiles.GetEnumerator()) { $raw.installation.fileSha256[$item.Key]=$item.Value }
$observed=ConvertTo-RocmAuthorizedReceipt $raw
Expect $observed.installed $true
Expect $observed.recoveryWitnessed $true
Expect $observed.hardwareEvidence 'no-visible-device-observed'
Expect $observed.hipAllocationReadback $false
Expect $observed.installedFileHashesVerified 4
Expect $observed.internetMarksVerified 3
if (($observed | ConvertTo-Json -Compress) -match 'DO-NOT-SERIALIZE|A12bC34d') { throw 'Private raw content escaped projection.' }

$raw.host.baseline.graphics.observed=$false
Expect (ConvertTo-RocmAuthorizedReceipt $raw).hardwareEvidence 'not-established'
$raw.host.baseline.graphics.observed=$true
$raw.verification=@{
    title='Verification passed';classification='allocation-readback'
    text='HIP allocation, fill, readback and comparison passed on 1 HIP-reported visible ordinal(s): AMD. Loaded and bound the managed KPack helper.'
    hipRuntime=@{runtimeVersionCode=70123456;exactPathMatchesSelectedGeneration=$true;sha256=$rocmFiles['bin/amdhip64_7.dll']}
}
$hardware=ConvertTo-RocmAuthorizedReceipt $raw
Expect $hardware.hipAllocationReadback $true
Expect $hardware.hipOrdinalsChecked 1
$raw.verification.hipRuntime.exactPathMatchesSelectedGeneration='true'
Expect (ConvertTo-RocmAuthorizedReceipt $raw).hipAllocationReadback $false
$raw.installation.fileSha256['bin/rocm_kpack.dll']=$digest
Expect (ConvertTo-RocmAuthorizedReceipt $raw).installed $false
$raw.approval=$digest
Expect (ConvertTo-RocmAuthorizedReceipt $raw).observation 'missing-or-invalid'
'Hosted ROCm preflight and safe receipt fixtures passed; no installer or download was started.'
