param([string] $Source = (Join-Path $PSScriptRoot 'windows-native-uia.ps1'))
# Run in a fresh pwsh process. Execute the actual helper and cache-loop AST
# against only a stub UIA provider, with no Windows DLLs or native input.
$ErrorActionPreference = 'Stop'
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Source,[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw ($errors -join [Environment]::NewLine) }

Add-Type -TypeDefinition @'
using System;

namespace System.Windows.Automation {
    public class Condition {}
    public enum TreeScope { Descendants }
    public sealed class ControlType {
        public static readonly ControlType Hyperlink = new ControlType("ControlType.Hyperlink");
        public static readonly ControlType Edit = new ControlType("ControlType.Edit");
        public static readonly ControlType Button = new ControlType("ControlType.Button");
        public static readonly ControlType Text = new ControlType("ControlType.Text");
        public string ProgrammaticName { get; private set; }
        private ControlType(string name) { ProgrammaticName = name; }
    }
    public sealed class PropertyCondition : Condition {
        public readonly string Property;
        public readonly object Value;
        public PropertyCondition(string property, object value) { Property = property; Value = value; }
    }
    public sealed class AndCondition : Condition {
        public readonly Condition[] Conditions;
        public AndCondition(Condition[] conditions) { Conditions = conditions; }
    }
    public sealed class AutomationElement {
        public const string NameProperty = "Name";
        public const string ControlTypeProperty = "ControlType";
        public const string HasKeyboardFocusProperty = "HasKeyboardFocus";
        public AutomationElement Current { get { return this; } }
        public ControlType ControlType { get; private set; }
        public string Name { get; private set; }
        public bool IsEnabled { get; set; } = true;
        public bool IsKeyboardFocusable { get; set; } = true;
        public bool HasKeyboardFocus { get; set; }
        public bool IsOffscreen { get; set; }
        public AutomationElement(string name, ControlType controlType) { Name = name; ControlType = controlType; }
    }
    public sealed class ElementNotAvailableException : Exception {}
}
'@

# Stub only the native provider. It rejects a wrong query immediately, so a
# dynamic-scope regression cannot hide behind the retry timer.
$automation = [pscustomobject] @{
    Requested = [Collections.Generic.List[string]]::new()
    Named = @{}
    Buttons = @{}
    Focus = [System.Windows.Automation.AutomationElement]::new('Overview',[System.Windows.Automation.ControlType]::Hyperlink)
}
$automation | Add-Member -MemberType ScriptMethod -Name FindAll -Value {
    param($Scope,$Condition)
    if ($Scope.ToString() -cne 'Descendants' -or $Condition.Conditions.Count -ne 2) {
        throw 'The rail query must stay inside the descendant subtree.'
    }
    $byName,$byType = $Condition.Conditions
    if ([object]::ReferenceEquals($byType.Value,[System.Windows.Automation.ControlType]::Button)) {
        if ($byName.Property -cne 'Name' -or $byType.Property -cne 'ControlType' -or
            $byName.Value -cnotin @('Measure frame timing','Start 8-second capture','Cancel frame capture')) {
            throw 'Unexpected or too-broad diagnostic control query.'
        }
        if ($this.Buttons.ContainsKey($byName.Value)) {
            return ,([System.Windows.Automation.AutomationElement[]]@($this.Buttons[$byName.Value]))
        }
        return ,([System.Windows.Automation.AutomationElement[]]@())
    }
    if ($byName.Property -cne 'Name' -or $byType.Property -cne 'ControlType' -or
        -not [object]::ReferenceEquals($byType.Value,[System.Windows.Automation.ControlType]::Hyperlink)) {
        throw 'The production rail query did not require an exact named hyperlink.'
    }
    $this.Requested.Add([string]$byName.Value)
    if ($byName.Value -cnotin @('Checks','Overview','Components')) {
        throw "Unexpected native rail query '$($byName.Value)'; expected the exact accessible link name."
    }
    return ,([System.Windows.Automation.AutomationElement[]]@(
        [System.Windows.Automation.AutomationElement]::new($byName.Value,[System.Windows.Automation.ControlType]::Hyperlink)
    ))
}
$automation | Add-Member -MemberType ScriptMethod -Name FindFirst -Value {
    param($Scope,$Condition)
    if ($Scope.ToString() -cne 'Descendants') { throw 'An observation left the owned subtree.' }
    if ($Condition.Property -ceq 'Name') {
        if ($this.Named.ContainsKey($Condition.Value)) { return $this.Named[$Condition.Value] }
        return $null
    }
    if ($Condition.Property -cne 'HasKeyboardFocus' -or $Condition.Value -ne $true) {
        throw 'Scoped failure diagnostics must stay inside the owned descendant focus subtree.'
    }
    return $this.Focus
}

foreach ($helperName in @('Wait-AppState','Find-RailLink','Read-ScopedNamedFocus','Find-AppControl',
    'Find-FrameButton','Read-FrameButtonFacts','Read-FramePreparationState')) {
    $helper = @($ast.FindAll({
        param($item)
        $item -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $item.Name -ceq $helperName
    },$true))
    if ($helper.Count -ne 1) { throw "Expected one production $helperName function." }
    . ([scriptblock]::Create($helper[0].Extent.Text))
}
$railLoop = @($ast.FindAll({
    param($item)
    $item -is [System.Management.Automation.Language.ForEachStatementAst] -and
        $item.Body.Extent.Text.Contains('Wait-AppState') -and $item.Body.Extent.Text.Contains('Find-RailLink')
},$true))
if ($railLoop.Count -ne 1) { throw 'Expected one production rail lookup loop.' }
# Keep the cache and label map mirrored to the actual variable names in scope.
$stubLabels = @{checks='Checks';overview='Overview';components='Components'}
$labels = $railLabels = $stubLabels
$links = @{}
$railLinks = @{}
. ([scriptblock]::Create($railLoop[0].Extent.Text))
$cache = if ($railLinks.Count) { $railLinks } else { $links }
if (($automation.Requested -join ',') -cne 'Checks,Overview,Components' -or $cache.Count -ne 3 -or
    $cache.checks.Name -cne 'Checks' -or $cache.overview.Name -cne 'Overview' -or $cache.components.Name -cne 'Components') {
    throw 'Production did not cache all three exact rail hyperlinks in order.'
}

$focus = Read-ScopedNamedFocus
if ($focus.name -cne 'Overview' -or $focus.controlType -cne 'ControlType.Hyperlink') { throw 'Expected the known focus label.' }
$automation.Focus = [System.Windows.Automation.AutomationElement]::new('private sample text',[System.Windows.Automation.ControlType]::Edit)
$focus = Read-ScopedNamedFocus
$payload = $focus | ConvertTo-Json -Compress
if ($null -ne $focus.name -or $payload -notmatch '"name":null' -or $payload -match 'private sample text') {
    throw 'Unknown focused control names must serialize as null and never expose the text.'
}
'Production Windows UIA cache queried Checks, Overview, Components and preserved scoped null focus metadata.'

foreach ($assignmentName in @('titles','frameStatusLabels')) {
    $assignment = @($ast.FindAll({
        param($item)
        $item -is [System.Management.Automation.Language.AssignmentStatementAst] -and
            $item.Left -is [System.Management.Automation.Language.VariableExpressionAst] -and
            $item.Left.VariablePath.UserPath -ceq $assignmentName
    },$true))
    if ($assignment.Count -ne 1) { throw "Expected one production $$assignmentName assignment." }
    . ([scriptblock]::Create($assignment[0].Extent.Text))
}
$automation.Named[$titles.checks] = [System.Windows.Automation.AutomationElement]::new($titles.checks,[System.Windows.Automation.ControlType]::Text)
$automation.Named['Frame diagnostics'] = [System.Windows.Automation.AutomationElement]::new('Frame diagnostics',[System.Windows.Automation.ControlType]::Text)
$automation.Named['Private sample field'] = [System.Windows.Automation.AutomationElement]::new('Private sample field',[System.Windows.Automation.ControlType]::Edit)
$measure = [System.Windows.Automation.AutomationElement]::new('Measure frame timing',[System.Windows.Automation.ControlType]::Button)
$automation.Buttons[$measure.Name] = $measure
$initialState = Read-FramePreparationState
if (($initialState.activeRoutes -join ',') -cne 'checks' -or -not $initialState.diagnosticsHeadingPresent -or
    $initialState.statusLabels.Count -ne 0 -or -not $initialState.controls['Measure frame timing'].enabled -or
    $initialState.controls['Start 8-second capture'].present) { throw 'Initial preparation state was not independently scoped.' }

$measure.IsEnabled = $false
$automation.Named[$frameStatusLabels.loading] = [System.Windows.Automation.AutomationElement]::new($frameStatusLabels.loading,[System.Windows.Automation.ControlType]::Text)
$loadingState = Read-FramePreparationState
if ($loadingState.statusLabels.loading -cne $frameStatusLabels.loading -or $loadingState.controls[$measure.Name].enabled) {
    throw 'The existing disabled button must remain distinguishable while importing.'
}
$automation.Named.Remove($frameStatusLabels.loading)
$automation.Named[$frameStatusLabels.loadFailed] = [System.Windows.Automation.AutomationElement]::new($frameStatusLabels.loadFailed,[System.Windows.Automation.ControlType]::Text)
$failureState = Read-FramePreparationState
if ($failureState.statusLabels.loadFailed -cne $frameStatusLabels.loadFailed -or
    ($failureState | ConvertTo-Json -Compress -Depth 8) -match 'Private sample field') {
    throw 'Import failure classification leaked or failed to preserve the exact known status.'
}
$automation.Named.Remove($frameStatusLabels.loadFailed)
$automation.Buttons.Remove($measure.Name)
$confirm = [System.Windows.Automation.AutomationElement]::new('Start 8-second capture',[System.Windows.Automation.ControlType]::Button)
$confirm.HasKeyboardFocus = $true
$automation.Buttons[$confirm.Name] = $confirm
$automation.Named[$frameStatusLabels.prepared] = [System.Windows.Automation.AutomationElement]::new($frameStatusLabels.prepared,[System.Windows.Automation.ControlType]::Text)
$preparedState = Read-FramePreparationState
if ($preparedState.controls[$measure.Name].present -or -not $preparedState.controls[$confirm.Name].focused -or
    $preparedState.statusLabels.prepared -cne $frameStatusLabels.prepared) {
    throw 'Prepared result did not expose the distinct Start control and its real focus.'
}
'Production preparation diagnostics distinguish owned initial, loading, explicit load failure, and focused Start states.'
