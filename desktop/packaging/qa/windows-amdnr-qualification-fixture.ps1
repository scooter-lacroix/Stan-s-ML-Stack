# Synthetic fixture only. Output is never sent or attached.
function Write-QualificationPfm {
    param([string] $Path, [double[][]] $Samples)
    if ($Samples.Count -ne 4 -or -not [BitConverter]::IsLittleEndian) { throw 'pfm-fixture-platform' }
    $stream=[IO.File]::Open($Path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try {
        $header=[Text.Encoding]::ASCII.GetBytes("PF`n2 2`n-1.0`n")
        $stream.Write($header,0,$header.Length)
        foreach ($sample in $Samples) {
            if ($sample.Length -ne 3) { throw 'pfm-fixture-channels' }
            foreach ($channel in $sample) {
                $bytes=[BitConverter]::GetBytes([single]$channel)
                $stream.Write($bytes,0,$bytes.Length)
            }
        }
    } finally { $stream.Dispose() }
}

function Test-QualificationPfm {
    param([string] $Path, [double[][]] $Before, [double[][]] $Denoised, [double] $Detail, [double] $Colour)
    $item=Get-Item -LiteralPath $Path
    $header=[Text.Encoding]::ASCII.GetBytes("PF`n2 2`n-1.0`n")
    if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $item.Length -ne ($header.Length+48)) {
        throw 'pfm-output-shape'
    }
    $bytes=[IO.File]::ReadAllBytes($Path)
    for ($i=0; $i -lt $header.Length; $i++) {
        if ($bytes[$i] -ne $header[$i]) { throw 'pfm-output-header' }
    }
    $weights=@(0.2126,0.7152,0.0722)
    for ($p=0; $p -lt 4; $p++) {
        $oldY=0.0; $newY=0.0
        for ($c=0; $c -lt 3; $c++) {
            $oldY += $Before[$p][$c]*$weights[$c]
            $newY += $Denoised[$p][$c]*$weights[$c]
        }
        $luma=$oldY*(1-$Detail)+$newY*$Detail
        for ($c=0; $c -lt 3; $c++) {
            $expected=($Before[$p][$c]*(1-$Colour)/[Math]::Max($oldY,0.00001) +
                $Denoised[$p][$c]*$Colour/[Math]::Max($newY,0.00001))*$luma
            $expected=[Math]::Max(-65504.0,[Math]::Min(65504.0,$expected))
            $actual=[BitConverter]::ToSingle($bytes,$header.Length+($p*3+$c)*4)
            if ([single]::IsNaN($actual) -or [single]::IsInfinity($actual) -or
                [Math]::Abs($actual-$expected) -gt [Math]::Max(0.00001,[Math]::Abs($expected)*0.00003)) {
                throw 'pfm-output-sample'
            }
        }
    }
    return @{width=2;height=2;channelsChecked=12;bytes=$bytes.Length;
        sha256=(Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()}
}
