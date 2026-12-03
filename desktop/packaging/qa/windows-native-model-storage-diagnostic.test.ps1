# Portable policy assertions for the real QA signatures/logic. Never call
# the live native probes under a hosted fixture impersonation.
$ErrorActionPreference='Stop'
Add-Type -Path (Join-Path $PSScriptRoot 'windows-native-model-storage-diagnostic.cs') -CompilerOptions '/langversion:5'
$flags=[Reflection.BindingFlags]::NonPublic -bor [Reflection.BindingFlags]::Static
$classify=[RustyQaModelStorage].GetMethod('FreshShellAcl',$flags)
function Assert-FreshAcl([string]$Expected,[object[]]$Arguments) {
    if ($classify.Invoke($null,$Arguments) -cne $Expected) { throw 'Unexpected fresh-shell ACL class.' }
}
Assert-FreshAcl 'protected-explicit-owner-grant' @($true,$true,1,$true,$true,[uint32]3,[uint32]0x001f01ff)
# Successful legacy admission is not evidence that the fresh protected-ACL creation ran.
Assert-FreshAcl 'unprotected' @($true,$false,1,$true,$true,[uint32]3,[uint32]0x001f01ff)
Assert-FreshAcl 'different-owner' @($false,$true,1,$true,$true,[uint32]3,[uint32]0x001f01ff)
foreach($bad in @(
    @($true,$true,2,$true,$true,[uint32]3,[uint32]0x001f01ff),
    @($true,$true,1,$false,$true,[uint32]3,[uint32]0x001f01ff),
    @($true,$true,1,$true,$false,[uint32]3,[uint32]0x001f01ff),
    @($true,$true,1,$true,$true,[uint32]0x13,[uint32]0x001f01ff),
    @($true,$true,1,$true,$true,[uint32]3,[uint32]0x00120189)
)) { Assert-FreshAcl 'wrong-explicit-grant' $bad }

$t=$null;$e=$null
$ast=[System.Management.Automation.Language.Parser]::ParseFile(
    (Join-Path $PSScriptRoot 'windows-native-model-library.ps1'),[ref]$t,[ref]$e)
if ($e.Count) { throw 'Invalid model QA syntax.' }
foreach($wanted in @('Assert-ModelOwnedMarker','Test-ModelFreshShellDiagnostic')) {
    $definition=$ast.Find({param($node)
        $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -ceq $wanted
    },$true)
    if (-not $definition) { throw 'Missing real canary gate.' }
    . ([scriptblock]::Create($definition.Extent.Text))
}
$pre=@{status='observed';knownAncestors='plain-directory-chain';appDirectory='plain-directory';
    modelDirectory='missing';descriptor='readable';appOwner='current-account';
    appGrants='trusted-grants-only';appFreshAcl='protected-explicit-owner-grant'}
if (-not (Test-ModelFreshShellDiagnostic $pre)) { throw 'Rejected verified fresh shell.' }
foreach ($bad in @('unprotected','wrong-explicit-grant','different-owner')) {
    $pre.appFreshAcl=$bad
    if (Test-ModelFreshShellDiagnostic $pre) { throw 'Accepted unsupported ACL as fresh.' }
}
$pre.appFreshAcl='protected-explicit-owner-grant'; $pre.modelDirectory='access-denied'
if (Test-ModelFreshShellDiagnostic $pre) { throw 'Accepted ACL denial as absence.' }

$held=[IO.MemoryStream]::new()
try {
    $held.WriteByte(0x52)
    Assert-ModelOwnedMarker $held
    $held.Position=0
    $held.WriteByte(0x53)
    try { Assert-ModelOwnedMarker $held; throw 'Accepted changed canary byte.' }
    catch { if ($_.Exception.Message -cne 'The owned model QA marker changed bytes.') { throw } }
    $held.WriteByte(0x52)
    try { Assert-ModelOwnedMarker $held; throw 'Accepted an enlarged canary.' }
    catch { if ($_.Exception.Message -cne 'The owned model QA marker changed shape.') { throw } }
} finally { $held.Dispose() }

# A local/unsupported process cannot enter either synthetic hosted probe.
if ([RustyQaModelStorage]::ProbeFreshHostedShell() -cne 'hosted-scope-unverified' -or
    [RustyQaModelStorage]::ProbeFreshHostedShellAfterSmoke() -cne 'hosted-scope-unverified') {
    throw 'A local policy check unexpectedly accessed a hosted path.'
}
'Fresh ACL, hosted scope, and exact retained canary tests passed.'
