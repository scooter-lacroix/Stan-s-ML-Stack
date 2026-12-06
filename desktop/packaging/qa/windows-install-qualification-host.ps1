param([Parameter(Mandatory=$true)][string] $ExpectedApp)

# Read-only environment witness for the opt-in qualification. Never installs a
# driver, writes a registry value, scans a user's files or reloads policy.
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)

function Get-Fingerprint([string] $Value) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        return ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::Unicode.GetBytes($Value)))).Replace('-','').ToLowerInvariant()
    } finally { $sha.Dispose() }
}

function Read-Value([Microsoft.Win32.RegistryKey] $Root, [string] $KeyName, [string] $Name) {
    $key = $Root.OpenSubKey($KeyName, $false)
    if ($null -eq $key) { return @{ present=$false } }
    try {
        $value = $key.GetValue($Name, $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        if ($null -eq $value) { return @{ present=$false } }
        if ($value -isnot [string] -and $value -isnot [int] -and $value -isnot [long]) {
            throw "Unexpected representation of a monitored Windows setting."
        }
        return @{ present=$true; kind=$key.GetValueKind($Name).ToString(); sha256=(Get-Fingerprint ([string]$value)) }
    } finally { $key.Dispose() }
}

$machine = [Microsoft.Win32.Registry]::LocalMachine
$user = [Microsoft.Win32.Registry]::CurrentUser
$ident = [Security.Principal.WindowsIdentity]::GetCurrent()
try {
    $principal = [Security.Principal.WindowsPrincipal]::new($ident)
    if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Run the qualification as a non-elevated disposable Windows user.'
    }
} finally { $ident.Dispose() }

# The standard current-user NSIS bundle writes this single Add/Remove
# Programs record. Read no unrelated application registration and output only
# a Boolean, never the path. Registration alone does not authenticate bytes.
$expectedFolder = [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($ExpectedApp))
$expectedUninstall = [IO.Path]::Combine($expectedFolder,'uninstall.exe')
$nsis = $false
foreach ($view in @([Microsoft.Win32.RegistryView]::Registry64,[Microsoft.Win32.RegistryView]::Registry32)) {
    $base = [Microsoft.Win32.RegistryKey]::OpenBaseKey([Microsoft.Win32.RegistryHive]::CurrentUser,$view)
    try {
        $record = $base.OpenSubKey('Software\Microsoft\Windows\CurrentVersion\Uninstall\Rusty Stack',$false)
        if ($null -eq $record) { continue }
        try {
            $location = ([string]$record.GetValue('InstallLocation','')).Trim('"')
            $uninstaller = ([string]$record.GetValue('UninstallString','')).Trim('"')
            if ($record.GetValue('DisplayName','') -ceq 'Rusty Stack' -and
                [string]::Equals($location,$expectedFolder,[StringComparison]::OrdinalIgnoreCase) -and
                [string]::Equals($uninstaller,$expectedUninstall,[StringComparison]::OrdinalIgnoreCase)) {
                $nsis=$true
            }
        } finally { $record.Dispose() }
    } finally { $base.Dispose() }
}

$localAppData = [Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData)
if (-not $localAppData -or -not [System.IO.Directory]::Exists($localAppData)) { throw 'The actual Local AppData known folder was unavailable.' }
$pathState = @{
    user=(Read-Value $user 'Environment' 'Path')
    machine=(Read-Value $machine 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment' 'Path')
}
$security = @{
    machineShellPolicy=(Read-Value $machine 'SOFTWARE\Policies\Microsoft\Windows\System' 'EnableSmartScreen')
    machineShellLevel=(Read-Value $machine 'SOFTWARE\Policies\Microsoft\Windows\System' 'ShellSmartScreenLevel')
    shellSetting=(Read-Value $machine 'SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer' 'SmartScreenEnabled')
    attachmentZonePolicy=(Read-Value $user 'Software\Microsoft\Windows\CurrentVersion\Policies\Attachments' 'SaveZoneInformation')
}
# Runtime security status is visibility-limited on some ordinary/managed
# Windows hosts. Do not elevate or tamper; retain that explicit boundary.
try {
    $status = Get-MpComputerStatus
    $security.defender = @{
        observed=$true; realTimeProtection=$status.RealTimeProtectionEnabled
        antiVirus=$status.AntivirusEnabled; ioav=$status.IoavProtectionEnabled
        tamperProtection=$status.IsTamperProtected
    }
} catch { $security.defender = @{ observed=$false } }
try {
    $adapters = @(Get-CimInstance -ClassName Win32_VideoController -Property PNPDeviceID,DriverVersion,Status -OperationTimeoutSec 12 |
        Where-Object { $_.PNPDeviceID -match '^PCI\\VEN_1002(?:&|$)' } |
        ForEach-Object { [pscustomobject]@{
            id=(Get-Fingerprint $_.PNPDeviceID)
            version=$_.DriverVersion
            status=$_.Status
        }} | Sort-Object -Property id)
    $graphics = @{ observed=$true; amdDisplay=$adapters }
} catch { $graphics = @{ observed=$false; amdDisplay=@() } }

@{ localAppData=$localAppData; nsisRegistrationMatches=$nsis; pathState=$pathState; security=$security; graphics=$graphics } |
    ConvertTo-Json -Compress -Depth 7
