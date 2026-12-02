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
using System.Globalization;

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
    public sealed class TestDocument {
        public string Text;
        public string ChangedText;
        public int RangeReads;
        public int ValueCap = 10000;
        public int TextCap = 10000;
        public bool SupportsText = true;
        public bool SupportsValue = true;
        public bool ValueReadOnly = true;
        public object RangeReadOnly = true;
        public bool NoProgress;
        public bool BrokenAdjacency;
    }
    public sealed class ValuePattern {
        public static readonly object Pattern = new object();
        private readonly TestDocument document;
        public ValuePattern(TestDocument source) { document = source; }
        public ValuePattern Current { get { return this; } }
        public bool IsReadOnly { get { return document.ValueReadOnly; } }
        public string Value { get { return document.Text.Substring(0, Math.Min(document.ValueCap,document.Text.Length)); } }
    }
    public sealed class TextPattern {
        public static readonly object Pattern = new object();
        public static readonly object IsReadOnlyAttribute = new object();
        private readonly TestDocument document;
        public TextPattern(TestDocument source) { document = source; }
        public Text.TestRange DocumentRange {
            get {
                document.RangeReads++;
                return new Text.TestRange(document, document.RangeReads > 1 && document.ChangedText != null
                    ? document.ChangedText : document.Text);
            }
        }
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
        public TestDocument Document { get; set; }
        public bool TryGetCurrentPattern(object pattern, out object value) {
            value = null;
            if (Document == null) return false;
            if (pattern == ValuePattern.Pattern && Document.SupportsValue) value = new ValuePattern(Document);
            if (pattern == TextPattern.Pattern && Document.SupportsText) value = new TextPattern(Document);
            return value != null;
        }
        public AutomationElement(string name, ControlType controlType) { Name = name; ControlType = controlType; }
    }
    public sealed class ElementNotAvailableException : Exception {}
}
namespace System.Windows.Automation.Text {
    public enum TextPatternRangeEndpoint { Start, End }
    public enum TextUnit { Character }
    public sealed class TestRange {
        private readonly TestDocument document;
        private readonly string payload;
        private readonly int[] boundaries;
        private int start, end;
        public TestRange(TestDocument source, string text) {
            document=source; payload=text;
            var offsets=StringInfo.ParseCombiningCharacters(text);
            boundaries=new int[offsets.Length+1];
            offsets.CopyTo(boundaries,0);
            boundaries[offsets.Length]=text.Length;
            end=offsets.Length;
        }
        public TestRange Clone() { return (TestRange)MemberwiseClone(); }
        public object GetAttributeValue(object attribute) { return document.RangeReadOnly; }
        private int At(TextPatternRangeEndpoint endpoint) {
            return endpoint == TextPatternRangeEndpoint.Start ? start : end;
        }
        public int CompareEndpoints(TextPatternRangeEndpoint endpoint, TestRange target, TextPatternRangeEndpoint targetEndpoint) {
            return At(endpoint).CompareTo(target.At(targetEndpoint));
        }
        private void Put(TextPatternRangeEndpoint endpoint, int position) {
            if (endpoint == TextPatternRangeEndpoint.Start) { start=position; end=Math.Max(start,end); }
            else { end=position; start=Math.Min(start,end); }
        }
        public void MoveEndpointByRange(TextPatternRangeEndpoint endpoint, TestRange target, TextPatternRangeEndpoint targetEndpoint) {
            var position=target.At(targetEndpoint);
            if (document.BrokenAdjacency && position>0 && endpoint==TextPatternRangeEndpoint.Start) position--;
            Put(endpoint,position);
        }
        public int MoveEndpointByUnit(TextPatternRangeEndpoint endpoint, TextUnit ignored, int count) {
            if (document.NoProgress) return 0;
            var old=At(endpoint);
            Put(endpoint, Math.Min(boundaries.Length-1, old+count));
            return At(endpoint)-old;
        }
        public string GetText(int requested) {
            var length=boundaries[end]-boundaries[start];
            if (requested >= 0) length=Math.Min(length,requested);
            length=Math.Min(length,document.TextCap);
            return payload.Substring(boundaries[start],length);
        }
    }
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


# Execute the same production reader against a provider with Windows' observed
# 10,000-character ValuePattern cap, not a rewritten approximation.
foreach ($receiptHelperName in @('Read-ReadonlyTextChunks','Read-ReadonlyAutomationText')) {
    $receiptHelper = @($ast.FindAll({
        param($item)
        $item -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $item.Name -ceq $receiptHelperName
    },$true))
    if ($receiptHelper.Count -eq 1) { . ([scriptblock]::Create($receiptHelper[0].Extent.Text)) }
    elseif ($receiptHelperName -ceq 'Read-ReadonlyAutomationText') { throw 'Missing the production readonly receipt reader.' }
}

$rocket = [char]::ConvertFromUtf32(0x1F680)
$combining = [string][char]0x0301
$unicode = "$rocket" + 'e' + $combining + [string][char]0x6771
$expected = '{"schemaVersion":1,"note":"' + (('node-' + $unicode) * 1300) + '","complete":true}'
$editor = [System.Windows.Automation.AutomationElement]::new('Frame timing JSON',[System.Windows.Automation.ControlType]::Edit)
$document = [System.Windows.Automation.TestDocument]::new()
$document.Text = $expected
$editor.Document = $document
$value = Read-ReadonlyAutomationText $editor
if ($value -cne $expected) {
    throw "Expected exact complete readonly JSON ($($expected.Length) UTF-16 units); got $($value.Length)."
}
if ($document.RangeReads -ne 2 -or -not (($value | ConvertFrom-Json).complete)) {
    throw 'Expected two independent document ranges and a complete JSON document.'
}
$value = Read-ReadonlyAutomationText $editor
if ($value -cne $expected -or $document.RangeReads -ne 4) { throw 'A repeat read did not return immutable exact Unicode.' }

function Assert-ReceiptRejected {
    param ([scriptblock] $ArrangeFault,[string] $ExpectedMessage)
    $badDocument = [System.Windows.Automation.TestDocument]::new()
    $badDocument.Text = $expected
    & $ArrangeFault $badDocument
    $editor.Document = $badDocument
    $failureMessage = $null
    try { $null = Read-ReadonlyAutomationText $editor } catch { $failureMessage = $_.Exception.Message }
    if ($failureMessage -notmatch $ExpectedMessage) {
        throw "Expected readonly receipt rejection '$ExpectedMessage'; got '$failureMessage'."
    }
}
Assert-ReceiptRejected { param($fault) $fault.SupportsText = $false } 'complete readonly frame timing text range'
Assert-ReceiptRejected { param($fault) $fault.ValueReadOnly = $false } 'not exposed as readonly'
Assert-ReceiptRejected { param($fault) $fault.RangeReadOnly = $false } 'lacked a readonly'
Assert-ReceiptRejected { param($fault) $fault.NoProgress = $true } 'monotonic endpoint progress'
Assert-ReceiptRejected { param($fault) $fault.BrokenAdjacency = $true } 'not exactly adjacent'
Assert-ReceiptRejected { param($fault) $fault.TextCap = 100 } '(truncated|response)'
Assert-ReceiptRejected { param($fault) $fault.Text = 'z' * 300001 } 'size bound'
Assert-ReceiptRejected { param($fault) $fault.Text = 'e' + ($combining * 8200) } '(truncated|response)'
Assert-ReceiptRejected { param($fault) $fault.ChangedText = $expected.Replace('true}','false}') } 'changed or was inconsistent'
Assert-ReceiptRejected { param($fault) $fault.Text = ('z' * 12000) + [string][char]0xD800 } '(Unable to translate|fallback|surrogate)'
$bounded = [System.Windows.Automation.TestDocument]::new()
$bounded.Text = 'z' * 300000
$bounded.SupportsValue = $false
$editor.Document = $bounded
if ((Read-ReadonlyAutomationText $editor).Length -ne 300000) { throw 'The exact total bound should be accepted without ValuePattern.' }
'Production readonly reader reconstructed over 10,000 UTF-16 units exactly, checked Unicode and rejected truncation, staleness and invalid bounds.'
