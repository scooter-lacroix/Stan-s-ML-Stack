# Compatible with the stock Windows PowerShell 5.1 used for installed UIA.
# Execute the actual production inventory helper, without Windows APIs/Input.
$ErrorActionPreference = 'Stop'
$path = Join-Path $PSScriptRoot 'windows-native-uia.ps1'
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($path,[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw ($errors -join [Environment]::NewLine) }
$list = @($ast.FindAll({
    param($item)
    $item -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $item.Name -ceq 'Read-ExpectedNativeRecipes'
},$true))
if ($list.Count -ne 1) { throw 'Expected the exact production inventory loader.' }
. ([scriptblock]::Create($list[0].Extent.Text))

$fixture = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $PSScriptRoot 'windows-native-expected.json')
function Assert-Inventory {
    $results = Read-ExpectedNativeRecipes $fixture
    if ($results.Count -ne 3 -or ($results.id -join ',') -cne 'rocm,mpi4py,amd-nr-launcher' -or
        ($results.category -join ',') -cne 'Foundation,Core,Gaming') {
        throw 'The production inventory loader did not yield the exact three source-backed rows.'
    }
    if ($results[0].installUnavailable -or $results[1].installUnavailable -or
        $results[2].installUnavailable -cnotmatch '^Launcher 0\.3\.5\.129 ') {
        throw 'Only the exact stale launcher may replace the consent proof.'
    }
    foreach ($bad in @('[]',$fixture.Replace('"mpi4py"','"rocm"'),
        $fixture.Replace('https://pypi.org/','http://pypi.org/'),$fixture.Replace('"installUnavailable"','"missing"'))) {
        $rejected = $false
        try { $null = Read-ExpectedNativeRecipes $bad } catch { $rejected = $true }
        if (-not $rejected) { throw 'Malformed, duplicated or incomplete inventory was accepted.' }
    }
}
Assert-Inventory
if ($PSVersionTable.PSVersion.Major -gt 5) {
    # Simulate 5.1's single array pipeline item on modern pwsh.
    & {
        function ConvertFrom-Json {
            param([string] $InputObject)
            Microsoft.PowerShell.Utility\ConvertFrom-Json -InputObject $InputObject -NoEnumerate
        }
        Assert-Inventory
    }
}
'Production inventory validates three known source-backed recipes on native/simulated single-object pipeline output.'
