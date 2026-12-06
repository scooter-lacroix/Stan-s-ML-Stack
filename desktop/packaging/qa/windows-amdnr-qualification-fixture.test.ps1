$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'windows-amdnr-qualification-fixture.ps1')
$root=Join-Path ([IO.Path]::GetTempPath()) ('rusty-pfm-qualification-test-'+[Guid]::NewGuid().ToString('N'))
$null=[IO.Directory]::CreateDirectory($root)
try {
    $out=Join-Path $root 'test.pfm'
    [double[][]]$before=@(@(1.0,.2,.1),@(.2,1.0,.3),@(.2,.3,.1),@(.4,.5,.2))
    [double[][]]$denoised=@(@(.2,1.0,.4),@(.2,.3,1.0),@(.1,.2,.9),@(.7,.2,.5))
    [double[][]]$oracle=@(
        @(1.359864657246183,.4667222830892061,.2130747507487729),
        @(.1676138739019049,.5793454111761912,.5101447691861907),
        @(.16341762410463434,.25829466932164097,.30556877585203807),
        @(.44402920192964523,.36303320932753397,.2646819994280498)
    )
    Write-QualificationPfm $out $oracle
    $result=Test-QualificationPfm $out $before $denoised .65 .25
    if ($result.width -ne 2 -or $result.height -ne 2 -or
        $result.channelsChecked -ne 12 -or $result.sha256 -cnotmatch '^[a-f0-9]{64}$') { throw 'missing-test-evidence' }
    try { Write-QualificationPfm $out $before; throw 'overwrote-existing-fixture' }
    catch [Management.Automation.MethodInvocationException] {
        if ($_.Exception.InnerException -isnot [IO.IOException]) { throw }
    }
    [IO.File]::Delete($out)
    Write-QualificationPfm $out $denoised
    try { $null=Test-QualificationPfm $out $before $denoised .65 .25; throw 'copied-input-appeared-valid' }
    catch { if ($_.Exception.Message -ne 'pfm-output-sample') { throw } }
} finally { [IO.Directory]::Delete($root,$true) }
'PFM qualification oracle fixtures passed.'
