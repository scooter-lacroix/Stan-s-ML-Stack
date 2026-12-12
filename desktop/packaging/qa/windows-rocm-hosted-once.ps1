[CmdletBinding(DefaultParameterSetName='Full')]
param(
    [Parameter(Mandatory,ParameterSetName='Preflight')][switch] $PreflightOnly,
    [Parameter(Mandatory,ParameterSetName='Full')][string] $Installer,
    [Parameter(Mandatory,ParameterSetName='Full')][ValidatePattern('^[a-fA-F0-9]{64}$')][string] $InstallerSha256,
    [Parameter(Mandatory,ParameterSetName='Full')][ValidatePattern('^[a-fA-F0-9]{64}$')][string] $Approval,
    [Parameter(Mandatory)][string] $Evidence
)

# This immutable digest comes from the independently approved legacy-first
# review. Never mint approval by running the qualification tool's review mode.
$rocmApproval='008486fa6bb739214408372f5646e48ddafa9724504546a3f642ca416e837463'
$rocmArchiveSha='cac6dc4b98cd22308b3a98fb2a19015e895693b90f7a7c51cf943a228130518a'
$rocmFiles=[ordered]@{
    '.info/version'='8b5969cf20acfa2ba9f3ebf72ec0f6bc2478cd3b08d7bee4ee37259c83479107'
    'bin/hipInfo.exe'='3e65d379e0a4f8e61feb4bf33a06c42be5f679640c962315cfda819a94503ccd'
    'bin/amdhip64_7.dll'='5d88a505027b6a5b1c1ea4d4a76b7a9fa4c866a238679d20bee923f78ed38232'
    'bin/rocm_kpack.dll'='453b5d4344996b3629eb431d7f89276344dd34a5b94224de61be60d256227e9a'
}
$rocmSdkBytes=[uint64]5617984006
$rocmExpandedBytes=[uint64]16333916110
$rocmMinimum=$rocmSdkBytes+$rocmExpandedBytes+[uint64]1GB
$normalRegistryKey='Software\Microsoft\Windows\CurrentVersion\Uninstall\Rusty Stack'

function Get-RocmHostedBlock($Facts) {
    if (-not $Facts.windows -or -not $Facts.nativeX64 -or -not $Facts.processX64) { return 'native-x64-unavailable' }
    if (-not $Facts.tokenObserved) { return 'ordinary-token-unverified' }
    if ($Facts.elevated -or $Facts.administrator) { return 'elevated-or-admin-token' }
    if (-not $Facts.interactiveDefaultDesktop) { return 'interactive-stock-desktop-unavailable' }
    if (-not $Facts.knownPlainLocalAppData) { return 'known-local-appdata-unavailable' }
    if (-not $Facts.volumeObserved -or -not $Facts.fixedLocalNtfs) { return 'fixed-local-ntfs-unavailable' }
    if ($null -eq $Facts.availableBytes) { return 'local-appdata-space-unverified' }
    if ($Facts.availableBytes -lt $rocmMinimum) { return 'insufficient-local-appdata-space' }
    if (-not $Facts.priorStateObserved) { return 'prior-state-unverified' }
    if ($Facts.priorNormalApp -or $Facts.priorManagedSdk) { return 'prior-app-or-managed-sdk' }
    return 'none'
}

function Test-RocmPlainLocalPath([string] $Path, [bool] $Directory) {
    if ($Path -notmatch '^[A-Z]:\\' -or $Path -match '(?:^|[\\/])\.\.?(?:[\\/]|$)') { return $false }
    $item=Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if ($item.PSIsContainer -ne $Directory) { return $false }
    do {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { return $false }
        $item=if ($item -is [IO.FileInfo]) { $item.Directory } else { $item.Parent }
    } while ($null -ne $item)
    return $true
}

function Get-RocmExactNormalRegistration {
    foreach ($scope in @([Microsoft.Win32.RegistryHive]::CurrentUser,[Microsoft.Win32.RegistryHive]::LocalMachine)) {
        foreach ($view in @([Microsoft.Win32.RegistryView]::Registry64,[Microsoft.Win32.RegistryView]::Registry32)) {
            $registry=[Microsoft.Win32.RegistryKey]::OpenBaseKey($scope,$view)
            try {
                $key=$registry.OpenSubKey($normalRegistryKey,$false)
                if ($null -ne $key) { $key.Dispose(); return $true }
            } finally { $registry.Dispose() }
        }
    }
    return $false
}

function Add-RocmPreflightNative {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
public static class RustyRocmHostedFacts {
    [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll",SetLastError=true)]
    static extern bool IsWow64Process2(IntPtr process,out ushort guest,out ushort native);
    [DllImport("kernel32.dll")] static extern uint GetCurrentThreadId();
    [DllImport("advapi32.dll",SetLastError=true)]
    static extern bool GetTokenInformation(IntPtr token, int kind, out int result, int size, out int actual);
    [DllImport("user32.dll")] static extern IntPtr GetProcessWindowStation();
    [DllImport("user32.dll")] static extern IntPtr GetThreadDesktop(uint thread);
    [DllImport("user32.dll",SetLastError=true)] static extern IntPtr OpenInputDesktop(uint flags,bool inherit,uint access);
    [DllImport("user32.dll")] static extern bool CloseDesktop(IntPtr desktop);
    [DllImport("user32.dll",CharSet=CharSet.Unicode)]
    static extern bool GetUserObjectInformation(IntPtr handle,int index,StringBuilder buffer,uint size,out uint needed);
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode,SetLastError=true)]
    static extern bool GetVolumePathName(string path,StringBuilder volume,uint capacity);
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode)] static extern uint GetDriveType(string root);
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode,SetLastError=true)]
    static extern bool GetVolumeInformation(string root,IntPtr name,uint nameCapacity,IntPtr serial,
        IntPtr maxComponent,IntPtr flags,StringBuilder filesystem,uint fsCapacity);
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode,SetLastError=true)]
    static extern bool GetDiskFreeSpaceEx(string path,out ulong currentUser,out ulong total,out ulong free);

    public static bool NativeX64() {
        ushort guest,native;
        if (!IsWow64Process2(GetCurrentProcess(),out guest,out native))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        return guest==0 && native==0x8664;
    }
    public static bool Elevated(IntPtr token) {
        int result, count;
        if (!GetTokenInformation(token,20,out result,4,out count) || count!=4 || (result!=0 && result!=1))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        return result==1;
    }
    static string ObjectName(IntPtr handle) {
        var result=new StringBuilder(256);
        uint count;
        return handle!=IntPtr.Zero && GetUserObjectInformation(handle,2,result,512,out count) ? result.ToString() : "";
    }
    public static bool InteractiveDefault() {
        if (!Environment.UserInteractive || System.Diagnostics.Process.GetCurrentProcess().SessionId==0 ||
            !String.Equals(ObjectName(GetProcessWindowStation()),"WinSta0",StringComparison.OrdinalIgnoreCase) ||
            !String.Equals(ObjectName(GetThreadDesktop(GetCurrentThreadId())),"Default",StringComparison.OrdinalIgnoreCase))
            return false;
        IntPtr input=OpenInputDesktop(0,false,1);
        if (input==IntPtr.Zero) return false;
        try { return String.Equals(ObjectName(input),"Default",StringComparison.OrdinalIgnoreCase); }
        finally { CloseDesktop(input); }
    }
    public static bool FixedNtfs(string path) {
        var volume=new StringBuilder(1024);
        if (!GetVolumePathName(path,volume,(uint)volume.Capacity)) throw new Win32Exception(Marshal.GetLastWin32Error());
        var root=volume.ToString();
        if (GetDriveType(root)!=3) return false;
        var fs=new StringBuilder(32);
        if (!GetVolumeInformation(root,IntPtr.Zero,0,IntPtr.Zero,IntPtr.Zero,IntPtr.Zero,fs,(uint)fs.Capacity))
            throw new Win32Exception(Marshal.GetLastWin32Error());
        return String.Equals(fs.ToString(),"NTFS",StringComparison.OrdinalIgnoreCase);
    }
    public static ulong AvailableForToken(string path) {
        ulong user,total,free;
        if (!GetDiskFreeSpaceEx(path,out user,out total,out free)) throw new Win32Exception(Marshal.GetLastWin32Error());
        return user;
    }
}
'@
}

function Get-RocmHostedPreflight {
    $facts=[ordered]@{
        windows=$IsWindows; nativeX64=$false; processX64=$false
        tokenObserved=$false; elevated=$null; administrator=$null
        interactiveDefaultDesktop=$false; knownPlainLocalAppData=$false
        volumeObserved=$false; fixedLocalNtfs=$false; availableBytes=$null
        priorStateObserved=$false; priorNormalApp=$null; priorManagedSdk=$null
        requiredBytes=$rocmMinimum
    }
    $local=$null
    if ($IsWindows) {
        try {
            Add-RocmPreflightNative
            $facts.nativeX64=[RustyRocmHostedFacts]::NativeX64()
            $facts.processX64=[Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -eq [Runtime.InteropServices.Architecture]::X64
        } catch { return @{public=$facts; local=$null} }
        try {
            $identity=[Security.Principal.WindowsIdentity]::GetCurrent()
            try {
                $principal=[Security.Principal.WindowsPrincipal]::new($identity)
                $facts.elevated=[RustyRocmHostedFacts]::Elevated($identity.Token)
                $facts.administrator=$principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
                $facts.tokenObserved=$true
            } finally { $identity.Dispose() }
        } catch {}
        try { $facts.interactiveDefaultDesktop=[RustyRocmHostedFacts]::InteractiveDefault() } catch {}
        try {
            $local=[Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
            if ($local -and (Test-RocmPlainLocalPath $local $true)) {
                $facts.knownPlainLocalAppData=$true
                $facts.fixedLocalNtfs=[RustyRocmHostedFacts]::FixedNtfs($local)
                $facts.volumeObserved=$true
                if ($facts.fixedLocalNtfs) { $facts.availableBytes=[RustyRocmHostedFacts]::AvailableForToken($local) }
                $facts.priorNormalApp=Get-RocmExactNormalRegistration
                $facts.priorManagedSdk=Test-Path -LiteralPath (Join-Path $local 'Rusty Stack/components/rocm/10.2.0')
                $facts.priorStateObserved=$true
            }
        } catch {}
    }
    return @{public=$facts;local=$local}
}

function Read-RocmBoundedJson([string] $Path,[int] $Limit) {
    try {
        if (-not (Test-RocmPlainLocalPath $Path $false)) { return $null }
        $stream=[IO.File]::Open($Path,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::Read)
        try {
            if ($stream.Length -gt $Limit) { return $null }
            $buffer=[byte[]]::new([int]$stream.Length)
            $stream.ReadExactly($buffer,0,$buffer.Length)
            return ([Text.UTF8Encoding]::new($false,$true).GetString($buffer) | ConvertFrom-Json -AsHashtable -Depth 16)
        } finally { $stream.Dispose() }
    } catch { return $null }
}

function Get-RocmField($Object,[string] $Name) {
    if ($Object -is [Collections.IDictionary]) { return ,$Object[$Name] }
}
function Test-RocmTrue($Value) { return $Value -is [bool] -and $Value }
function Test-RocmDigest($Value) { return $Value -is [string] -and $Value -cmatch '^[a-f0-9]{64}$' }
function Get-RocmHash([string] $Path) { return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }

function ConvertTo-RocmAuthorizedReceipt($Raw) {
    $out=[ordered]@{
        observation='missing-or-invalid'; phase='none'; installedFileHashesVerified=0; internetMarksVerified=0
        installConsentObserved=$false; installed=$false; recoveryWitnessed=$false
        hardwareEvidence='not-established'; hipAllocationReadback=$false; hipRuntimeVersion=$null
        observedAmdDisplayCount=$null; hipOrdinalsChecked=$null
        uiSessionOwned=$false; scopedScratchCleaned=$false; sourceBytesApproved=$rocmSdkBytes
        installReceiptSha256=$null
    }
    $review=Get-RocmField $Raw 'review'
    $recipe=Get-RocmField $review 'recipe'
    if ((Get-RocmField $Raw 'case') -cne 'rocm-legacy-first' -or (Get-RocmField $Raw 'approval') -cne $rocmApproval -or
        (Get-RocmField $recipe 'id') -cne 'rocm' -or (Get-RocmField $recipe 'version') -cne '10.2.0' -or
        (Get-RocmField $recipe 'sha256') -cne $rocmArchiveSha -or (Get-RocmField $recipe 'bytes') -ne $rocmSdkBytes -or
        (Get-RocmField $recipe 'expandedBytes') -ne $rocmExpandedBytes) { return $out }
    $statuses=@('qualified','blocked-insufficient-disk','blocked-managed-install','failed-or-unverified','verification-blocked-after-install-and-recovery')
    $status=Get-RocmField $Raw 'status'
    if ($status -is [string] -and $status -cin $statuses) { $out.observation=$status }
    $stages=@{
        'preflight'='preflight'
        'initial UI and consent'='native-ui-and-consent'
        'approved managed install'='managed-install'
        'native verification'='native-verification'
        'generation-bound removal'='generation-removal'
    }
    $phase=Get-RocmField (Get-RocmField $Raw 'failure') 'stage'
    if ($phase -is [string] -and $stages.ContainsKey($phase)) { $out.phase=$stages[$phase] }
    if ($out.observation -ceq 'qualified') { $out.phase='complete' }
    $consent=Get-RocmField $Raw 'installConsent'
    $fields=Get-RocmField $consent 'fields'
    $out.installConsentObserved=(Get-RocmField $consent 'title') -ceq 'Review native install' -and
        (Get-RocmField $consent 'focus') -ceq 'Cancel' -and (Get-RocmField $fields 'Component') -ceq 'AMD ROCm SDK 10.2.0' -and
        (Get-RocmField $fields 'Publisher source') -ceq 'https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html' -and
        (Get-RocmField $fields 'Download size') -ceq '5.23 GiB'
    $ui=Get-RocmField $Raw 'uiWitness'
    $out.uiSessionOwned=$ui -is [array] -and $ui.Count -eq 1 -and
        (Test-RocmTrue (Get-RocmField $ui[0] 'ownedBrowser')) -and (Test-RocmTrue (Get-RocmField $ui[0] 'legacyProcessEnvironment'))
    $out.scopedScratchCleaned=(Get-RocmField (Get-RocmField $Raw 'cleanup') 'status') -ceq 'owned-scratch-removed'
    $installed=Get-RocmField $Raw 'installation'
    $files=Get-RocmField $installed 'fileSha256'
    if ($files -is [Collections.IDictionary] -and $files.Count -eq $rocmFiles.Count) {
        foreach ($entry in $rocmFiles.GetEnumerator()) {
            if ((Get-RocmField $files $entry.Key) -ceq $entry.Value) { $out.installedFileHashesVerified++ }
        }
    }
    $marks=Get-RocmField $installed 'retainedMarks'
    if ($marks -is [array] -and $marks.Count -eq 3) {
        foreach ($name in @('bin/hipInfo.exe','bin/amdhip64_7.dll','bin/rocm_kpack.dll')) {
            if (@($marks | Where-Object { $_ -ceq $name }).Count -eq 1) { $out.internetMarksVerified++ }
        }
    }
    $digest=Get-RocmField $installed 'receiptSha256'
    if (Test-RocmDigest $digest) { $out.installReceiptSha256=$digest }
    $gen=Get-RocmField $installed 'generation'
    $out.installed=$out.installConsentObserved -and $out.uiSessionOwned -and
        (Get-RocmField (Get-RocmField $Raw 'installResult') 'title') -ceq 'Installer reported success' -and
        $out.installedFileHashesVerified -eq 4 -and $out.internetMarksVerified -eq 3 -and
        $null -ne $out.installReceiptSha256 -and $gen -is [string] -and $gen -cmatch '^generation-[0-9A-Za-z]{16}$'
    $recovery=Get-RocmField $Raw 'recovery'
    $out.recoveryWitnessed=$out.installed -and (Test-RocmTrue (Get-RocmField $Raw 'recoveryRetained')) -and
        (Get-RocmField (Get-RocmField $Raw 'removalResult') 'title') -ceq 'Managed installation deactivated' -and
        (Get-RocmField (Get-RocmField $Raw 'removalConsent') 'managedGeneration') -ceq $gen -and
        (Get-RocmField $recovery 'generation') -ceq $gen -and
        (Get-RocmField $recovery 'directory') -ceq ($gen -creplace '^generation-','removed-') -and
        (Test-RocmDigest (Get-RocmField $recovery 'personalAdditionSha256'))
    $baseline=Get-RocmField (Get-RocmField $Raw 'host') 'baseline'
    $display=Get-RocmField $baseline 'graphics'
    $adapters=Get-RocmField $display 'amdDisplay'
    if ((Test-RocmTrue (Get-RocmField $display 'observed')) -and $adapters -is [array] -and $adapters.Count -le 128) {
        $out.observedAmdDisplayCount=$adapters.Count
    }
    $verify=Get-RocmField $Raw 'verification'
    $result=Get-RocmField $verify 'classification'
    if ($out.installed -and (Get-RocmField $verify 'title') -ceq 'Verification did not pass') {
        if ($result -ceq 'no-visible-amd-device-in-probe' -and $null -ne $out.observedAmdDisplayCount -and $out.observedAmdDisplayCount -eq 0) {
            $out.hardwareEvidence='no-visible-device-observed'
        }
        elseif ($result -ceq 'device-unavailable-or-masked') { $out.hardwareEvidence='device-unavailable-or-masked' }
        elseif ($result -ceq 'verification-blocked') { $out.hardwareEvidence='verification-blocked' }
    }
    if ($out.installed -and $result -ceq 'allocation-readback' -and (Get-RocmField $verify 'title') -ceq 'Verification passed') {
        $hip=Get-RocmField $verify 'hipRuntime'
        $version=Get-RocmField $hip 'runtimeVersionCode'
        $text=Get-RocmField $verify 'text'
        $count=0
        if ($text -is [string] -and $text -cmatch 'HIP allocation, fill, readback and comparison passed on ([1-9][0-9]{0,2}) HIP-reported visible ordinal\(s\)' -and
            $text.Contains('Loaded and bound the managed KPack helper.')) { $count=[int]$Matches[1] }
        if ($count -gt 0 -and $count -le 128 -and
            ($version -is [int] -or $version -is [long]) -and $version -ge 70000000 -and $version -lt 80000000 -and
            (Test-RocmTrue (Get-RocmField $hip 'exactPathMatchesSelectedGeneration')) -and
            (Get-RocmField $hip 'sha256') -ceq $rocmFiles['bin/amdhip64_7.dll']) {
            $out.hipAllocationReadback=$true
            $out.hipRuntimeVersion=$version
            $out.hipOrdinalsChecked=$count
            $out.hardwareEvidence='hip-ordinal-readback-observed'
        }
    }
    return $out
}

function Confirm-RocmRecoveryAfterDesktopUninstall([string] $Local,$Raw,$Projected) {
    if (-not $Projected.recoveryWitnessed) { return $false }
    try {
        $recovery=Get-RocmField $Raw 'recovery'
        $relative=Get-RocmField $recovery 'directory'
        if ($relative -isnot [string] -or $relative -cnotmatch '^removed-[0-9A-Za-z]{16}$') { return $false }
        $component=Join-Path $Local 'Rusty Stack/components/rocm/10.2.0'
        $retired=Join-Path $component $relative
        $payload=Join-Path $retired 'payload'
        if ((Test-Path -LiteralPath (Join-Path $component 'current.json')) -or
            -not (Test-RocmPlainLocalPath $payload $true)) { return $false }
        $installed=Join-Path $retired 'installed.json'
        $tombstone=Join-Path $component ($relative+'.json')
        foreach ($file in @($installed,$tombstone)) {
            if (-not (Test-RocmPlainLocalPath $file $false) -or
                (Get-RocmHash $file) -cne $Projected.installReceiptSha256) { return $false }
        }
        foreach ($entry in $rocmFiles.GetEnumerator()) {
            $file=Join-Path $payload $entry.Key
            if (-not (Test-RocmPlainLocalPath $file $false) -or (Get-RocmHash $file) -cne $entry.Value) { return $false }
        }
        $synthetic=Join-Path $payload 'rusty-install-qualification-personal-addition.txt'
        return (Test-RocmPlainLocalPath $synthetic $false) -and
            (Get-RocmHash $synthetic) -ceq (Get-RocmField $recovery 'personalAdditionSha256')
    } catch { return $false }
}

function Publish-RocmHostedEvidence([string] $Path,$Receipt) {
    $data=[Text.UTF8Encoding]::new($false).GetBytes(($Receipt | ConvertTo-Json -Depth 5 -Compress)+"`n")
    if ($data.Length -gt 8192) { throw 'scalar-evidence-too-large' }
    $file=[IO.File]::Open($Path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try { $file.Write($data,0,$data.Length) }
    finally { $file.Dispose() }
}

# Tests may import pure gates and evidence projection without starting work.
if ($MyInvocation.InvocationName -eq '.') { return }

$ErrorActionPreference='Stop'
$receipt=[ordered]@{
    schema=1; case='rocm-legacy-first'
    mode=if ($PreflightOnly) {'preflight'} else {'qualification'}
    status='blocked'; blocker='evidence-path-invalid'; attemptStarted=$false
    preflight=$null; reviewedApprovalMatched=$false; installerSha256=$null
    qualification=$null; desktopInstalled=$false; desktopIdle=$false; desktopUninstalled=$false
    recoveryRetainedAfterDesktopUninstall=$false; rawPrivateFilesCleaned=$false
}
$privateParent=$null
$rawPath=$null
$lifecyclePath=$null
$canWrite=$false
try {
    if ($Evidence -notmatch '^[A-Z]:\\' -or [IO.Path]::GetExtension($Evidence) -cne '.json' -or
        (Test-Path -LiteralPath $Evidence) -or
        -not (Test-RocmPlainLocalPath ([IO.Path]::GetDirectoryName($Evidence)) $true)) {
        throw 'invalid-evidence-location'
    }
    $canWrite=$true
    $receipt.blocker='preflight-not-observed'
    $preflight=Get-RocmHostedPreflight
    $receipt.preflight=$preflight.public
    $receipt.blocker=Get-RocmHostedBlock $preflight.public
    if ($receipt.blocker -ne 'none') { throw 'preflight-blocked' }
    if ($PreflightOnly) {
        $receipt.status='eligible'
    } else {
        $receipt.blocker='not-first-github-hosted-windows-attempt'
        if ($env:GITHUB_ACTIONS -cne 'true' -or $env:GITHUB_RUN_ATTEMPT -cne '1' -or
            $env:RUNNER_ENVIRONMENT -cne 'github-hosted' -or $env:RUNNER_OS -cne 'Windows') { throw 'hosted-attempt-required' }
        $receipt.blocker='independently-reviewed-approval-mismatch'
        if ($Approval.ToLowerInvariant() -cne $rocmApproval) { throw 'review-approval-mismatch' }
        $receipt.reviewedApprovalMatched=$true
        $receipt.blocker='exact-normal-installer-unverified'
        if ([IO.Path]::GetExtension($Installer) -ine '.exe' -or -not (Test-RocmPlainLocalPath $Installer $false) -or
            (Get-RocmHash $Installer) -cne $InstallerSha256.ToLowerInvariant()) { throw 'installer-pin-mismatch' }
        $receipt.installerSha256=$InstallerSha256.ToLowerInvariant()
        $receipt.blocker='host-tools-or-private-temp-unavailable'
        if (-not (Get-Command node -CommandType Application -ErrorAction SilentlyContinue) -or
            -not (Test-RocmPlainLocalPath $env:RUNNER_TEMP $true)) { throw 'host-tools-unavailable' }
        $marker=Join-Path $env:RUNNER_TEMP 'rusty-stack-rocm-single-approved-attempt'
        $receipt.blocker='single-attempt-already-claimed-or-unavailable'
        $claim=[IO.File]::Open($marker,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
        $claim.Dispose() # Intentionally survive success or failure on this runner.

        $receipt.blocker='private-evidence-setup-failed'
        $privateParent=Join-Path $preflight.local ('rusty-stack-qa-'+[Guid]::NewGuid().ToString('N'))
        $null=[IO.Directory]::CreateDirectory($privateParent)
        $privateReport=Join-Path $privateParent 'qualification'
        $rawPath=Join-Path $privateReport 'windows-install-qualification.json'
        $lifecyclePath=$privateReport+'.lifecycle.json'
        $receipt.attemptStarted=$true
        $receipt.status='unverified'
        $receipt.blocker='normal-nsis-or-native-qualification-failed'
        $sharedPassed=$false
        try {
            & (Join-Path $PSScriptRoot '../verify-nsis.ps1') -Installer $Installer `
                -RocmReviewApproval $rocmApproval -RocmPrivateEvidenceDir $privateReport *> $null
            $sharedPassed=$true
        } catch {} # Never serialize or print a raw child error/path/payload.

        $raw=Read-RocmBoundedJson $rawPath 65536
        $receipt.qualification=ConvertTo-RocmAuthorizedReceipt $raw
        $lifecycle=Read-RocmBoundedJson $lifecyclePath 4096
        if ((Get-RocmField $lifecycle 'schema') -eq 1) {
            $receipt.desktopInstalled=Test-RocmTrue (Get-RocmField $lifecycle 'installed')
            $receipt.desktopIdle=$receipt.desktopInstalled -and (Test-RocmTrue (Get-RocmField $lifecycle 'idle'))
            $receipt.desktopUninstalled=$receipt.desktopIdle -and (Test-RocmTrue (Get-RocmField $lifecycle 'uninstalled')) -and
                -not (Get-RocmExactNormalRegistration)
        }
        if ($receipt.desktopUninstalled) {
            $receipt.recoveryRetainedAfterDesktopUninstall=Confirm-RocmRecoveryAfterDesktopUninstall $preflight.local $raw $receipt.qualification
        }
        $q=$receipt.qualification
        if ($q.observation -ceq 'blocked-insufficient-disk') { $receipt.blocker='runtime-insufficient-disk' }
        elseif ($q.observation -ceq 'blocked-managed-install') {
            $installText=Get-RocmField (Get-RocmField $raw 'installResult') 'text'
            $receipt.blocker=if ($installText -is [string] -and $installText -match 'needs at least [0-9]+ free bytes') {
                'runtime-insufficient-disk'
            } elseif ($installText -is [string] -and $installText -match 'Windows (attachment policy blocked|requires its own approval prompt|did not approve saving|did not preserve)') {
                'managed-install-security-policy'
            } else { 'managed-install-rejected' }
        }
        elseif ($q.phase -ceq 'native-ui-and-consent') { $receipt.blocker='native-ui-or-consent-unverified' }
        elseif ($q.observation -ceq 'verification-blocked-after-install-and-recovery') { $receipt.blocker='native-verification-blocked' }
        elseif ($q.observation -ceq 'qualified' -and -not $receipt.desktopUninstalled) { $receipt.blocker='exact-desktop-uninstall-unverified' }
        elseif ($q.observation -ceq 'qualified' -and -not $receipt.recoveryRetainedAfterDesktopUninstall) { $receipt.blocker='recovery-after-desktop-uninstall-unverified' }
        if ($sharedPassed -and $receipt.recoveryRetainedAfterDesktopUninstall -and $q.observation -ceq 'qualified' -and
            $q.installed -and $q.scopedScratchCleaned -and ($q.hipAllocationReadback -or $q.hardwareEvidence -ceq 'no-visible-device-observed')) {
            $receipt.status='qualified'
            $receipt.blocker='none'
        }
    }
} catch {
    # Receipt contents deliberately contain no exception/command-line text.
} finally {
    if ($privateParent) {
        try {
            foreach ($privateFile in @($rawPath,$lifecyclePath)) {
                if ((Test-Path -LiteralPath $privateFile) -and (Test-RocmPlainLocalPath $privateFile $false)) {
                    [IO.File]::Delete($privateFile)
                }
            }
            if (Test-Path -LiteralPath $privateReport) {
                if (Test-RocmPlainLocalPath $privateReport $true) { [IO.Directory]::Delete($privateReport,$false) }
            }
            if (Test-RocmPlainLocalPath $privateParent $true) { [IO.Directory]::Delete($privateParent,$false) }
            $receipt.rawPrivateFilesCleaned=-not (Test-Path -LiteralPath $privateParent)
        } catch {}
        if (-not $receipt.rawPrivateFilesCleaned -and $receipt.status -ceq 'qualified') {
            $receipt.status='unverified'; $receipt.blocker='owned-private-evidence-cleanup-unverified'
        }
    }
    if ($canWrite) {
        try { Publish-RocmHostedEvidence $Evidence $receipt }
        catch { Write-Warning 'Could not write new bounded ROCm evidence.'; exit 1 }
    }
}
Write-Output ('Hosted Windows ROCm qualification: '+$receipt.status+' ('+$receipt.blocker+').')
if (-not $canWrite) { exit 1 }
if ($receipt.status -in @('eligible','qualified')) { exit 0 }
if (-not $receipt.attemptStarted) { exit 2 }
exit 1
