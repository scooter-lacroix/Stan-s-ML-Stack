# Test the exact production bounds projection without calling Windows or
# providing an application, accessibility tree, or synthetic input.
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows-native-compact-guide.ps1')
$client = @{x=-1920;y=-88;width=750;height=600;dpi=120}
$visible = @{IsOffscreen=$false;BoundingRectangle=@{IsEmpty=$false;Left=-1900.2;Top=-60.5;Right=-1200;Bottom=400.5}}
$checked = Measure-CompactGuideBounds $visible $client
if ($checked.left -ne 19 -or $checked.top -ne 27 -or $checked.right -ne 720 -or $checked.bottom -ne 489) {
    throw 'Bounds must be rounded outward, in actual client-relative physical coordinates.'
}
$edge = @{IsOffscreen=$false;BoundingRectangle=@{IsEmpty=$false;Left=-1920;Top=-88;Right=-1170;Bottom=512}}
if ($null -eq (Measure-CompactGuideBounds $edge $client)) { throw 'An exactly contained HWND client edge must pass.' }
foreach ($offered in @(
    @{IsOffscreen=$false;BoundingRectangle=$null},
    @{IsOffscreen=$false;BoundingRectangle=@{IsEmpty=$true}},
    @{IsOffscreen=$false;BoundingRectangle=@{IsEmpty=$false;Left=-1920;Top=-88;Right=-1920;Bottom=10}},
    @{IsOffscreen=$false;BoundingRectangle=@{IsEmpty=$false;Left=-1900;Top=[double]::NaN;Right=-1500;Bottom=10}}
)) {
    if ($null -ne (Measure-CompactGuideBounds $offered $client)) {
        throw 'Absent, empty, or nonfinite UIA bounds must not count as visible.'
    }
}
foreach ($knownClip in @(
    @{IsOffscreen=$true;BoundingRectangle=$visible.BoundingRectangle},
    @{IsOffscreen=$false;BoundingRectangle=@{IsEmpty=$false;Left=-1920.01;Top=-88;Right=-1170;Bottom=512}},
    @{IsOffscreen=$false;BoundingRectangle=@{IsEmpty=$false;Left=-1920;Top=-88;Right=-1170;Bottom=512.01}}
)) {
    $refusal = Measure-CompactGuideBounds $knownClip $client
    if ($refusal.Count -ne 1 -or $refusal.clipped -ne $true) {
        throw 'Known offscreen/out-of-bounds controls are not a successful or unavailable observation.'
    }
}
'Production compact Guide bounds require full containment in the physical client and never export screen coordinates.'
