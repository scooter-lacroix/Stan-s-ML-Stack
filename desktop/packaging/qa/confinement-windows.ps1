param(
    [Parameter(Mandatory)][string] $InstalledExe,
    [Parameter(Mandatory)][string] $Installer,
    [Parameter(Mandatory)][string] $OutputPath
)

$ErrorActionPreference = 'Stop'
$report = [ordered]@{
    schemaVersion = 1
    package = 'nsis-x64'
    status = 'unverified'
    launch = 'ordinary-installed-WebView2'
    limits = 'Primary-token confinement only; no process policy, controller, CLI or compositor claim.'
}
$process = $null

function Initialize-TokenReader {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;

public static class RustyConfinementWin32
{
    private const uint ProcessQueryLimitedInformation = 0x1000;
    private const uint TokenQuery = 0x0008;
    private const int TokenRestrictedSids = 11;
    private const int TokenIntegrityLevel = 25;
    private const int TokenIsAppContainer = 29;
    private const int TokenAppContainerSid = 31;

    public sealed class Identity
    {
        public string Image, Started;
        public bool AppContainer, HasAppContainerSid;
        public int RestrictingSids, IntegrityRid;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr OpenProcess(uint access, bool inherit, uint id);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr handle);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetExitCodeProcess(IntPtr process, out uint exitCode);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetProcessTimes(IntPtr process, out long created, out long exited,
        out long kernel, out long user);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool QueryFullProcessImageName(IntPtr process, int flags, StringBuilder path, ref int size);
    [DllImport("advapi32.dll", SetLastError = true)]
    private static extern bool OpenProcessToken(IntPtr process, uint access, out IntPtr token);
    [DllImport("advapi32.dll", SetLastError = true)]
    private static extern bool GetTokenInformation(IntPtr token, int infoClass, IntPtr data, uint length, out uint used);
    [DllImport("advapi32.dll")]
    private static extern bool IsValidSid(IntPtr sid);
    [DllImport("advapi32.dll")]
    private static extern IntPtr GetSidSubAuthorityCount(IntPtr sid);
    [DllImport("advapi32.dll")]
    private static extern IntPtr GetSidSubAuthority(IntPtr sid, uint index);
    [DllImport("shell32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CommandLineToArgvW(string commandLine, out int count);
    [DllImport("kernel32.dll")]
    private static extern IntPtr LocalFree(IntPtr memory);

    private static T ReadToken<T>(IntPtr token, int infoClass, Func<IntPtr,T> read)
    {
        uint bytes;
        GetTokenInformation(token, infoClass, IntPtr.Zero, 0, out bytes);
        if (bytes < 4 || bytes > 65536) throw new Win32Exception(Marshal.GetLastWin32Error());
        IntPtr data = Marshal.AllocHGlobal((int)bytes);
        try
        {
            if (!GetTokenInformation(token, infoClass, data, bytes, out bytes))
                throw new Win32Exception(Marshal.GetLastWin32Error());
            return read(data);
        }
        finally { Marshal.FreeHGlobal(data); }
    }

    public static Identity Inspect(uint id, bool queryToken)
    {
        IntPtr process = OpenProcess(ProcessQueryLimitedInformation, false, id);
        if (process == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
        try
        {
            long start, exit, kernel, user;
            uint exitCode;
            if (!GetExitCodeProcess(process, out exitCode) || exitCode != 259 ||
                !GetProcessTimes(process, out start, out exit, out kernel, out user))
                throw new InvalidOperationException("The observed process is no longer the living generation.");
            int capacity = 32768;
            var image = new StringBuilder(capacity);
            if (!QueryFullProcessImageName(process, 0, image, ref capacity))
                throw new Win32Exception(Marshal.GetLastWin32Error());
            var identity = new Identity { Image = image.ToString(),
                Started = DateTime.FromFileTimeUtc(start).Ticks.ToString(System.Globalization.CultureInfo.InvariantCulture) };
            if (!queryToken) return identity;
            IntPtr token;
            if (!OpenProcessToken(process, TokenQuery, out token))
                throw new Win32Exception(Marshal.GetLastWin32Error());
            try
            {
                identity.AppContainer = ReadToken(token, TokenIsAppContainer, p => Marshal.ReadInt32(p) == 1);
                identity.HasAppContainerSid = identity.AppContainer && ReadToken(token, TokenAppContainerSid, p => {
                    IntPtr sid = Marshal.ReadIntPtr(p);
                    return sid != IntPtr.Zero && IsValidSid(sid);
                });
                identity.RestrictingSids = ReadToken(token, TokenRestrictedSids, p => Marshal.ReadInt32(p));
                identity.IntegrityRid = ReadToken(token, TokenIntegrityLevel, p => {
                    IntPtr sid = Marshal.ReadIntPtr(p);
                    if (sid == IntPtr.Zero || !IsValidSid(sid)) throw new InvalidOperationException("Invalid token integrity SID.");
                    byte count = Marshal.ReadByte(GetSidSubAuthorityCount(sid));
                    if (count == 0) throw new InvalidOperationException("Token integrity SID has no subauthority.");
                    return Marshal.ReadInt32(GetSidSubAuthority(sid, (uint)count - 1));
                });
                return identity;
            }
            finally { CloseHandle(token); }
        }
        finally { CloseHandle(process); }
    }

    public static string Role(string commandLine)
    {
        if (String.IsNullOrWhiteSpace(commandLine) || commandLine.Length > 32768)
            throw new InvalidOperationException("Signed WebView2 command role was not readable.");
        int count;
        IntPtr argv = CommandLineToArgvW(commandLine, out count);
        if (argv == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error());
        try
        {
            string role = null;
            for (int i = 1; i < count; i++)
            {
                string arg = Marshal.PtrToStringUni(Marshal.ReadIntPtr(argv, i * IntPtr.Size));
                int separator = arg.IndexOf('=');
                string name = separator < 0 ? arg : arg.Substring(0, separator);
                if (name == "--no-sandbox" || name == "--remote-debugging-port" || name == "--remote-debugging-pipe")
                    throw new InvalidOperationException("Non-ordinary WebView2 launch flag observed.");
                if (name != "--type") continue;
                if (role != null || !arg.StartsWith("--type=", StringComparison.Ordinal) || arg.Length <= 7)
                    throw new InvalidOperationException("Ambiguous WebView2 command role.");
                role = arg.Substring(7);
            }
            return role ?? "browser";
        }
        finally { LocalFree(argv); }
    }
}
'@
}

function Get-DirectWebViewChildren([uint32] $ParentId) {
    # WMI handles the parent predicate; do not request machine-wide command lines.
    @(Get-CimInstance -ClassName Win32_Process -Filter "ParentProcessId = $ParentId AND Name = 'msedgewebview2.exe'" -Property ProcessId,ParentProcessId,Name,CreationDate,CommandLine -OperationTimeoutSec 5)
}

function Test-CimGeneration($Identity, $Row) {
    # WMI DMTF dates have microsecond precision; FILETIME has 100ns precision.
    return ($null -ne $Row.CreationDate -and
        [Math]::Abs([long]$Identity.Started - $Row.CreationDate.ToUniversalTime().Ticks) -lt 10)
}

function Get-TokenProof($Owner, $Renderer) {
    if ($Renderer.AppContainer -and $Renderer.HasAppContainerSid) { return 'appcontainer-primary-token' }
    # Low integrity alone, a sandbox-looking command flag, or a token shared
    # with the owner would not prove a restricted primary token.
    if (-not $Renderer.AppContainer -and $Renderer.RestrictingSids -gt 0 -and
        $Renderer.IntegrityRid -ge 0 -and $Renderer.IntegrityRid -le 0x1000 -and
        $Renderer.IntegrityRid -lt $Owner.IntegrityRid) { return 'restricted-low-integrity-primary-token' }
    throw 'The renderer primary token does not substantiate AppContainer or restricting SIDs plus lower integrity.'
}

function Get-OwnedRendererEvidence([uint32] $OwnerId, [string] $ExpectedExe, [string] $OwnerStarted, $Deadline) {
    $owner = [RustyConfinementWin32]::Inspect($OwnerId, $true)
    if ($owner.Started -cne $OwnerStarted -or $owner.Image -ine $ExpectedExe) {
        throw 'The launched native application changed process identity.'
    }
    $parents = @(Get-DirectWebViewChildren $OwnerId)
    if ($parents.Count -ne 1) { throw 'Exact ordinary WebView2 browser child was not uniquely observable.' }
    $browserRow = $parents[0]
    $browserId = [uint32] $browserRow.ProcessId
    $browser = [RustyConfinementWin32]::Inspect($browserId, $false)
    if ($browserRow.ParentProcessId -ne $OwnerId -or [long]$browser.Started -lt [long]$OwnerStarted -or
        -not (Test-CimGeneration $browser $browserRow) -or
        [IO.Path]::GetFileName($browser.Image) -ine 'msedgewebview2.exe' -or
        [RustyConfinementWin32]::Role($browserRow.CommandLine) -cne 'browser') {
        throw 'The exact WebView2 browser process identity or browser role was not verified.'
    }

    $pending = [System.Collections.Generic.Queue[UInt32]]::new()
    $pending.Enqueue($browserId)
    $visited = [System.Collections.Generic.HashSet[UInt32]]::new()
    $generations = @{ $browserId = [long]$browser.Started }
    $renderers = [System.Collections.Generic.List[object]]::new()
    while ($pending.Count -gt 0) {
        $parentId = $pending.Dequeue()
        if (-not $visited.Add($parentId)) { throw 'WebView2 process ancestry is ambiguous.' }
        if ($visited.Count -gt 48 -or $Deadline.Elapsed.TotalSeconds -ge 25) {
            throw 'Owned WebView2 process observation exceeded its bound.'
        }
        foreach ($entry in (Get-DirectWebViewChildren $parentId)) {
            $childId = [uint32] $entry.ProcessId
            $identity = [RustyConfinementWin32]::Inspect($childId, $false)
            if ($identity.Image -ine $browser.Image -or $entry.ParentProcessId -ne $parentId -or
                [long]$identity.Started -lt $generations[$parentId] -or -not (Test-CimGeneration $identity $entry)) {
                throw 'A WebView2 child did not match the exact runtime or changed process generation.'
            }
            $pending.Enqueue($childId)
            $generations[$childId] = [long]$identity.Started
            if ([RustyConfinementWin32]::Role($entry.CommandLine) -cne 'renderer') { continue }
            $token = [RustyConfinementWin32]::Inspect($childId, $true)
            if ($token.Started -cne $identity.Started -or $token.Image -ine $identity.Image) {
                throw 'The renderer changed identity while reading its token.'
            }
            $renderers.Add([ordered]@{
                pid = $childId; parentPid = $parentId; startTicks = $identity.Started; role = 'renderer'
                appContainer = $token.AppContainer; appContainerSidValid = $token.HasAppContainerSid
                restrictingSidCount = $token.RestrictingSids; integrityRid = $token.IntegrityRid
                proof = (Get-TokenProof $owner $token)
            })
        }
    }
    if ($renderers.Count -eq 0) { throw 'No exact owned WebView2 renderer token was observable.' }
    if ([RustyConfinementWin32]::Inspect($browserId, $false).Started -cne $browser.Started -or
        [RustyConfinementWin32]::Inspect($OwnerId, $false).Started -cne $OwnerStarted) {
        throw 'The browser or app generation changed during the observation.'
    }
    $signature = Get-AuthenticodeSignature -LiteralPath $browser.Image
    if ($signature.Status -ne 'Valid' -or
        $signature.SignerCertificate.GetNameInfo([System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false) -cne 'Microsoft Corporation') {
        throw 'The exact running WebView2 executable did not have verifiable Microsoft Authenticode provenance.'
    }
    return [ordered]@{
        owner = [ordered]@{ pid = $OwnerId; startTicks = $OwnerStarted; integrityRid = $owner.IntegrityRid }
        browser = [ordered]@{ pid = $browserId; parentPid = $OwnerId; startTicks = $browser.Started
            role = 'browser'; file = 'msedgewebview2.exe'; publisher = 'Microsoft Corporation'
            version = [Diagnostics.FileVersionInfo]::GetVersionInfo($browser.Image).ProductVersion }
        renderers = @($renderers | Sort-Object { $_.pid })
    }
}

try {
    $exe = (Resolve-Path -LiteralPath $InstalledExe).Path
    $outer = (Resolve-Path -LiteralPath $Installer).Path
    if ([IO.Path]::GetFileName($exe) -cne 'rusty-stack-desktop.exe' -or [IO.Path]::GetExtension($outer) -ine '.exe') {
        throw 'Expected the exact installed Rusty Stack executable and verified installer.'
    }
    foreach ($variable in @('WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS', 'WEBVIEW2_BROWSER_EXECUTABLE_FOLDER',
                             'WEBVIEW2_USER_DATA_FOLDER', 'WEBVIEW2_RELEASE_CHANNEL_PREFERENCE',
                             'WEBVIEW2_RELEASE_CHANNELS', 'WEBVIEW2_CHANNEL_SEARCH_KIND')) {
        if (Test-Path "Env:$variable") { throw "Ordinary WebView2 observation refuses override variable $variable." }
    }
    $archiveSha256 = (Get-FileHash -LiteralPath $outer -Algorithm SHA256).Hash.ToLowerInvariant()
    $sidecar = (Get-Content -LiteralPath "$outer.sha256" -Raw).Trim()
    if ($sidecar -cne "$archiveSha256  $([IO.Path]::GetFileName($outer))") {
        throw 'Installer SHA-256 mismatches the exact sidecar.'
    }
    $report.artifactSha256 = $archiveSha256
    $report.installedExeSha256 = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant()
    Initialize-TokenReader
    $process = Start-Process -FilePath $exe -WorkingDirectory ([IO.Path]::GetDirectoryName($exe)) -PassThru
    $started = $process.StartTime.ToUniversalTime().Ticks.ToString()
    $deadline = [Diagnostics.Stopwatch]::StartNew()
    $last = $null
    $reason = 'The renderer did not establish a stable native identity before the deadline.'
    while (-not $process.HasExited -and $deadline.Elapsed.TotalSeconds -lt 25) {
        try {
            $witness = Get-OwnedRendererEvidence ([uint32]$process.Id) $exe $started $deadline
            $fingerprint = $witness | ConvertTo-Json -Depth 7 -Compress
            if ($fingerprint -ceq $last) {
                foreach ($key in $witness.Keys) { $report[$key] = $witness[$key] }
                $report.status = 'verified'
                break
            }
            $last = $fingerprint
        } catch {
            $reason = $_.Exception.GetBaseException().Message
            $last = $null
        }
        Start-Sleep -Milliseconds 250
    }
    if ($report.status -ne 'verified') {
        if ($process.HasExited) { $reason = 'The ordinary installed application exited before confinement was verified.' }
        $report.reason = $reason
    }
} catch {
    $report.reason = $_.Exception.GetBaseException().Message
} finally {
    if ($null -ne $process) {
        try {
            if (-not $process.HasExited) {
                $process.Kill($true)
                [void]$process.WaitForExit(3000)
            }
        } catch {
            $report.status = 'unverified'
            $report.reason = 'The owned ordinary app session did not close cleanly.'
        } finally { $process.Dispose() }
    }
    $report | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $OutputPath -Encoding utf8
}
Write-Output "Windows ordinary renderer confinement: $($report.status)"
if ($report.status -ne 'verified') { throw $report.reason }
