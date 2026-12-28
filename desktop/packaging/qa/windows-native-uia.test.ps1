param([string] $Source = (Join-Path $PSScriptRoot 'windows-native-uia.ps1'))
# Run in a fresh pwsh process. Execute the actual helper and cache-loop AST
# against only a stub UIA provider, with no Windows DLLs or native input.
$ErrorActionPreference = 'Stop'
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Source,[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw ($errors -join [Environment]::NewLine) }
& (Join-Path $PSScriptRoot 'windows-native-uia-inventory.test.ps1')
& (Join-Path $PSScriptRoot 'windows-native-compact-guide.test.ps1')

Add-Type -TypeDefinition @'
using System;
public static class RustyQaKeys {
    public static void AssertForeground(IntPtr checkedWindow) {
        if (checkedWindow == IntPtr.Zero) throw new InvalidOperationException("Missing exact owned test window");
    }
}

namespace System.Windows.Automation {
    public class Condition {}
    public enum TreeScope { Descendants }
    public sealed class ControlType {
        public static readonly ControlType Hyperlink = new ControlType("ControlType.Hyperlink");
        public static readonly ControlType Edit = new ControlType("ControlType.Edit");
        public static readonly ControlType Button = new ControlType("ControlType.Button");
        public static readonly ControlType Group = new ControlType("ControlType.Group");
        public static readonly ControlType Custom = new ControlType("ControlType.Custom");
        public static readonly ControlType Document = new ControlType("ControlType.Document");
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
        public string OverrideValueText;
        public int RangeReads;
        public int ValueReads;
        public int ValueCap = 10000;
        public int WholeCap = 10000;
        public int LastTextLimit;
        public bool SupportsText = true;
        public bool SupportsValue = true;
        public bool ValueReadOnly = true;
        public object RangeReadOnly = true;
    }
    public sealed class ValuePattern {
        public static readonly object Pattern = new object();
        private readonly TestDocument document;
        public ValuePattern(TestDocument source) { document = source; }
        public ValuePattern Current { get { return this; } }
        public bool IsReadOnly { get { return document.ValueReadOnly; } }
        public string Value {
            get {
                document.ValueReads++;
                var observed = document.OverrideValueText ?? document.Text;
                return observed.Substring(0, Math.Min(document.ValueCap,observed.Length));
            }
        }
    }
    public sealed class TextPattern {
        public static readonly object Pattern = new object();
        public static readonly object IsReadOnlyAttribute = new object();
        private readonly TestDocument document;
        public TextPattern(TestDocument source) { document = source; }
        public TestRange DocumentRange {
            get {
                document.RangeReads++;
                return new TestRange(document, document.RangeReads > 1 && document.ChangedText != null
                    ? document.ChangedText : document.Text);
            }
        }
    }
    public sealed class TreeWalker {
        public static readonly TreeWalker RawViewWalker = new TreeWalker();
        public AutomationElement GetParent(AutomationElement child) { return child == null ? null : child.Parent; }
        private AutomationElement Sibling(AutomationElement child, int offset) {
            if (child.Parent == null) return null;
            var siblings = child.Parent.Children;
            var current = Array.IndexOf(siblings,child);
            var next = current + offset;
            return current >= 0 && next >= 0 && next < siblings.Length ? siblings[next] : null;
        }
        public AutomationElement GetPreviousSibling(AutomationElement child) { return Sibling(child,-1); }
        public AutomationElement GetNextSibling(AutomationElement child) { return Sibling(child,1); }
    }
    public sealed class AutomationElement {
        public const string NameProperty = "Name";
        public const string AutomationIdProperty = "AutomationId";
        public const string ControlTypeProperty = "ControlType";
        public const string HasKeyboardFocusProperty = "HasKeyboardFocus";
        public AutomationElement Current { get { return this; } }
        public ControlType ControlType { get; private set; }
        public string Name { get; set; }
        public string AutomationId { get; set; }
        public string ClassName { get; set; }
        public bool IsEnabled { get; set; } = true;
        public bool IsKeyboardFocusable { get; set; } = true;
        public bool HasKeyboardFocus { get; set; }
        public bool IsOffscreen { get; set; }
        public bool IsPassword { get; set; }
        public TestDocument Document { get; set; }
        public AutomationElement Parent { get; set; }
        public AutomationElement[] Children { get; set; } = new AutomationElement[0];
        public AutomationElement FindFirst(TreeScope scope, PropertyCondition condition) {
            if (scope != TreeScope.Descendants || condition.Property != NameProperty) {
                throw new InvalidOperationException("Expected a descendant by exact product label.");
            }
            foreach (var child in Children) {
                if (child.Name.Equals(condition.Value)) return child;
                var nested = child.FindFirst(scope,condition);
                if (nested != null) return nested;
            }
            return null;
        }
        public AutomationElement[] FindAll(TreeScope scope, PropertyCondition condition) {
            if (scope != TreeScope.Descendants || (condition.Property != NameProperty && condition.Property != AutomationIdProperty))
                throw new InvalidOperationException("Expected exact name or ID in descendants.");
            var result = new System.Collections.Generic.List<AutomationElement>();
            foreach (var child in Children) {
                var value = condition.Property == NameProperty ? child.Name : child.AutomationId;
                if (String.Equals(value, (string)condition.Value, StringComparison.Ordinal)) result.Add(child);
                result.AddRange(child.FindAll(scope,condition));
            }
            return result.ToArray();
        }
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
    public sealed class TestRange {
        private readonly TestDocument document;
        private readonly string payload;
        public TestRange(TestDocument source, string text) { document=source; payload=text; }
        public object GetAttributeValue(object attribute) { return document.RangeReadOnly; }
        public string GetText(int requested) {
            document.LastTextLimit=requested;
            return payload.Substring(0,Math.Min(Math.Min(requested,document.WholeCap),payload.Length));
        }
    }
}
'@

# Stub only the native provider. It rejects a wrong query immediately, so a
# dynamic-scope regression cannot hide behind the retry timer.
$automation = [pscustomobject] @{
    Requested = [Collections.Generic.List[string]]::new()
    Named = @{}
    Scoped = @{}
    Buttons = @{}
    SearchMatches = @()
    Focus = [System.Windows.Automation.AutomationElement]::new('Workspace',[System.Windows.Automation.ControlType]::Hyperlink)
}
$automation | Add-Member -MemberType ScriptMethod -Name FindAll -Value {
    param($Scope,$Condition)
    if ($Scope.ToString() -cne 'Descendants') { throw 'An observation left the owned subtree.' }
    if ($Condition -is [System.Windows.Automation.PropertyCondition] -and $Condition.Property -ceq 'Name') {
        return ,([System.Windows.Automation.AutomationElement[]]@($this.Scoped[$Condition.Value] | Where-Object { $null -ne $_ }))
    }
    if ($Condition.Conditions.Count -ne 2) {
        throw 'The rail query must stay inside the descendant subtree.'
    }
    $byName,$byType = $Condition.Conditions
    if ([object]::ReferenceEquals($byType.Value,[System.Windows.Automation.ControlType]::Edit)) {
        if ($byName.Property -cne 'Name' -or $byName.Value -cne 'Search native components' -or $byType.Property -cne 'ControlType') {
            throw 'The catalog search was not qualified by exact owned name and Edit role.'
        }
        return ,([System.Windows.Automation.AutomationElement[]]@($this.SearchMatches | Where-Object {
            $_.ControlType -eq $byType.Value -and $_.Name -ceq $byName.Value
        }))
    }
    if ([object]::ReferenceEquals($byType.Value,[System.Windows.Automation.ControlType]::Button)) {
        if ($byName.Property -cne 'Name' -or $byType.Property -cne 'ControlType' -or
            $byName.Value -cnotin @('Measure frame timing','Start 8-second capture','Cancel frame capture','Read report in parts','Next report part','AMD ROCm SDK')) {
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
    if ($byName.Value -cnotin @('Checks','Workspace','Components')) {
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

foreach ($helperName in @('Wait-AppState','Assert-RailFocus','Find-RailLink','Read-ScopedNamedFocus','Find-AppControl',
    'Find-FrameButton','Read-FrameButtonFacts','Read-FramePreparationState','Find-ExactNamedScope',
    'Find-ExactDescendant','Find-OwnedRouteTitle','Find-OwnedRecipeRowButton',
    'Find-OwnedCatalogSearch','Read-OwnedCatalogSearchPattern')) {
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
$stubLabels = @{checks='Checks';overview='Workspace';components='Components'}
$labels = $railLabels = $stubLabels
$links = @{}
$railLinks = @{}
. ([scriptblock]::Create($railLoop[0].Extent.Text))
$cache = if ($railLinks.Count) { $railLinks } else { $links }
if (($automation.Requested -join ',') -cne 'Checks,Workspace,Components' -or $cache.Count -ne 3 -or
    $cache.checks.Name -cne 'Checks' -or $cache.overview.Name -cne 'Workspace' -or $cache.components.Name -cne 'Components') {
    throw 'Production did not cache all three exact rail hyperlinks in order.'
}

$focus = Read-ScopedNamedFocus
if ($focus.name -cne 'Workspace' -or $focus.controlType -cne 'ControlType.Hyperlink') { throw 'Expected the known focus label.' }
$automation.Focus = [System.Windows.Automation.AutomationElement]::new('private sample text',[System.Windows.Automation.ControlType]::Edit)
$focus = Read-ScopedNamedFocus
$payload = $focus | ConvertTo-Json -Compress
if ($null -ne $focus.name -or $payload -notmatch '"name":null' -or $payload -match 'private sample text') {
    throw 'Unknown focused control names must serialize as null and never expose the text.'
}
'Production Windows UIA cache queried Checks, Workspace, Components and preserved scoped null focus metadata.'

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
function New-Node($name,$type) { [System.Windows.Automation.AutomationElement]::new($name,$type) }
$text=[System.Windows.Automation.ControlType]::Text
$group=[System.Windows.Automation.ControlType]::Group
$link=[System.Windows.Automation.ControlType]::Hyperlink
$button=[System.Windows.Automation.ControlType]::Button
# A focused target link must succeed even when the same accessible name on a
# navigation landmark wins a name-only query; a focused wrong role must fail.
$window=[IntPtr]1
$landmark=New-Node 'Workspace' $group
$automation.Named['Workspace']=$landmark
$actualLink=New-Node 'Workspace' $link
$actualLink.HasKeyboardFocus=$true
Assert-RailFocus $actualLink 'Workspace'
$landmark.HasKeyboardFocus=$true
$rejected=$false
try { Assert-RailFocus $landmark 'Workspace' } catch {
    $rejected=$_.Exception.Message -eq 'The focus witness is not the expected navigation hyperlink.'
}
if (-not $rejected) { throw 'A focused landmark must never certify link focus.' }

$searchLabel='Search native components'
$caption=New-Node $searchLabel $text
$edit=New-Node $searchLabel ([System.Windows.Automation.ControlType]::Edit)
$edit.Document=[System.Windows.Automation.TestDocument]::new()
$edit.Document.Text=''
$edit.Document.ValueReadOnly=$false
$automation.Named[$searchLabel]=$caption
$automation.SearchMatches=@($caption)
if ($null -ne (Find-OwnedCatalogSearch)) { throw 'A same-named label alone was accepted as the catalog editor.' }
$automation.SearchMatches=@($caption,$edit)
if (-not $edit.Equals((Find-OwnedCatalogSearch))) { throw 'The same-named accessible label masked the real Edit.' }
if ((Read-OwnedCatalogSearchPattern $edit).Current.Value -cne '') { throw 'Expected the real writable, empty ValuePattern.' }
$automation.SearchMatches+=New-Node $searchLabel ([System.Windows.Automation.ControlType]::Edit)
$rejected=$false
try { $null=Find-OwnedCatalogSearch } catch { $rejected=$_.Exception.Message -ceq 'Native search qualification: ambiguous owned Edit.' }
if (-not $rejected) { throw 'Duplicate exact owned catalog edits were not rejected.' }
$automation.SearchMatches=@($caption,$edit)
foreach ($invalid in @(
    @{state=$edit;property='IsPassword';value=$true;reason='disabled, not focusable, or a password field'},
    @{state=$edit;property='IsEnabled';value=$false;reason='disabled, not focusable, or a password field'},
    @{state=$edit;property='IsKeyboardFocusable';value=$false;reason='disabled, not focusable, or a password field'},
    @{state=$edit.Document;property='SupportsValue';value=$false;reason='no ValuePattern'},
    @{state=$edit.Document;property='ValueReadOnly';value=$true;reason='readonly'}
)) {
    $prior=$invalid.state.($invalid.property)
    $invalid.state.($invalid.property)=$invalid.value
    $rejected=$false
    try { $null=Read-OwnedCatalogSearchPattern $edit } catch {
        $rejected=$_.Exception.Message.Contains($invalid.reason)
    } finally { $invalid.state.($invalid.property)=$prior }
    if (-not $rejected) { throw 'An unqualified owned catalog edit could be used for real input.' }
}
'Production native catalog search rejects same-name labels, duplicates, disabled/unfocusable/password edits, and missing/readonly ValuePattern.'
$navGuide=New-Node 'Guided setup' $link
$guideTitle=New-Node 'Guided setup' $text
$guideMain=New-Node 'Guided setup' $group
$continue=New-Node 'Continue' $button
$guideMain.Children=@($guideTitle,$continue)
$guideTitle.Parent=$guideMain
$continue.Parent=$guideMain
$automation.Named['Guided setup']=$navGuide
if ($null -ne (Find-OwnedRouteTitle 'Guided setup')) { throw 'A chrome link alone was accepted as a rendered route.' }
$automation.Named['Continue']=$continue
if (-not $guideMain.Equals((Find-OwnedRouteTitle 'Guided setup'))) { throw 'Did not attest the actual guide route behind its identically named chrome link.' }

# The installed Models flow invokes this same shared helper (not its own
# title matcher). Both former unsupported names must work with the actual
# named Main + distinct persistent route controls emitted by model-catalog.
foreach ($modelRoute in @(
    @{title='Model library';marker='Browse marketplace';role=$link},
    @{title='Model marketplace';marker='Find models';role=$button})) {
    $nav=New-Node $modelRoute.title $link
    $main=New-Node $modelRoute.title $group
    $wrong=New-Node $modelRoute.marker $text
    $wrong.Parent=$main
    $actual=New-Node $modelRoute.marker $modelRoute.role
    $actual.Parent=$main
    $automation.Named[$modelRoute.title]=$nav
    $automation.Named.Remove($modelRoute.marker)
    if ($null -ne (Find-OwnedRouteTitle $modelRoute.title)) { throw 'A menu link alone was accepted as a model route.' }
    $automation.Named[$modelRoute.marker]=$wrong
    if ($null -ne (Find-OwnedRouteTitle $modelRoute.title)) { throw 'Inert route-marker text was accepted.' }
    $automation.Named[$modelRoute.marker]=$actual
    $actual.IsOffscreen=$true
    if ($null -ne (Find-OwnedRouteTitle $modelRoute.title)) { throw 'An offscreen marker was accepted.' }
    $actual.IsOffscreen=$false
    if (-not $main.Equals((Find-OwnedRouteTitle $modelRoute.title))) { throw 'Expected the visible named Main containing the real model route control.' }
}
'Production Model library and Model marketplace routing requires actual, visible route-specific controls in their named content.'
$recipe='AMD ROCm SDK'
$recipeRow=New-Node $recipe $button
$recipeTitle=New-Node $recipe $text
$recipeInspector=New-Node $recipe $group
$recipeInspector.Children=@($recipeTitle,(New-Node 'Install ROCm SDK' $button))
$recipeTitle.Parent=$recipeInspector
$automation.Buttons[$recipe]=$recipeRow
$automation.Scoped[$recipe]=@($recipeRow,$recipeTitle,$recipeInspector)
if (-not $recipeRow.Equals((Find-OwnedRecipeRowButton $recipe))) { throw 'Did not select the exact native recipe button.' }
if (-not $recipeInspector.Equals((Find-ExactNamedScope $recipe 'Install ROCm SDK'))) { throw 'A named row masked the action-bearing inspector.' }
$duplicate=New-Node $recipe $group
$duplicate.Children=@(New-Node 'Install ROCm SDK' $button)
$automation.Scoped[$recipe]=@($recipeRow,$recipeTitle,$recipeInspector,$duplicate)
$rejected=$false
try { $null=Find-ExactNamedScope $recipe 'Install ROCm SDK' } catch { $rejected=$_.Exception.Message -match 'ambiguous' }
if (-not $rejected) { throw 'Duplicate exact owned action scopes were not rejected.' }
$consentTitle='Review native install'
$confirmAction='Confirm install'
$observedConsent=@{lastScopeSample='not-observed'}
$automation.Scoped[$consentTitle]=@()
if ($null -ne (Find-ExactNamedScope $consentTitle $confirmAction -ScopeWitness $observedConsent) -or
    $observedConsent.lastScopeSample -cne 'exact-title-not-observed') { throw 'A missing consent title was not distinguished.' }
$consentCaption=New-Node $consentTitle $text
$automation.Scoped[$consentTitle]=@($consentCaption)
if ($null -ne (Find-ExactNamedScope $consentTitle $confirmAction -ScopeWitness $observedConsent) -or
    $observedConsent.lastScopeSample -cne 'title-without-owned-child') { throw 'A caption-only consent was treated as an owned scope.' }
$ownedConsent=New-Node $consentTitle $group
$ownedConsent.Children=@($consentCaption,(New-Node $confirmAction $button))
$consentCaption.Parent=$ownedConsent
$automation.Scoped[$consentTitle]=@($consentCaption,$ownedConsent)
if (-not $ownedConsent.Equals((Find-ExactNamedScope $consentTitle $confirmAction -ScopeWitness $observedConsent)) -or
    $observedConsent.lastScopeSample -cne 'exact-scope-with-child') { throw 'An exact owned consent was not distinguished.' }
$duplicateConsent=New-Node $consentTitle $group
$duplicateConsent.Children=@(New-Node $confirmAction $button)
$automation.Scoped[$consentTitle]=@($ownedConsent,$duplicateConsent)
$rejectedConsent=$false
try { $null=Find-ExactNamedScope $consentTitle $confirmAction -ScopeWitness $observedConsent }
catch { $rejectedConsent=$_.Exception.Message -match 'ambiguous' }
if (-not $rejectedConsent -or $observedConsent.lastScopeSample -cne 'ambiguous-exact-scope') {
    throw 'Recording observations must not allow duplicate owned consent scopes.'
}
$automation.Named['Frame diagnostics']=New-Node 'Frame diagnostics' $text
$checksScope=New-Node $titles.checks $group
$checksScope.Children=@($automation.Named['Frame diagnostics'])
$automation.Named['Frame diagnostics'].Parent=$checksScope
$automation.Scoped[$titles.checks]=@($checksScope)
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
foreach ($receiptHelperName in @('Throw-ReadonlyTransportFailure','Update-FrameReadWitness','Get-ReadonlyDocumentRange',
    'Get-FrameJsonStatus','Read-ReadonlyAutomationText')) {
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
$captureId = '0123456789abcdef01234567'
$openJson = '{"schemaVersion":1,"captureId":"' + $captureId + '","frameTimestampsMs":[17],"events":[],"note":"'
$closeJson = '","complete":true}'
$expected = $openJson + (('node-' + $unicode) * 1300) + $closeJson
$editor = [System.Windows.Automation.AutomationElement]::new('Frame timing JSON',[System.Windows.Automation.ControlType]::Edit)
$document = [System.Windows.Automation.TestDocument]::new()
$document.Text = $expected
$document.WholeCap = 300001
$editor.Document = $document
$mechanism = $null
$proof = @{}
$value = Read-ReadonlyAutomationText $editor ([ref]$mechanism) $proof
if ($value -cne $expected) {
    throw "Expected exact complete readonly JSON ($($expected.Length) UTF-16 units); got $($value.Length)."
}
if ($document.RangeReads -ne 2 -or $mechanism -cne 'textpattern-whole-document' -or $proof.captureId -cne $captureId -or
    -not (($value | ConvertFrom-Json).complete)) { throw 'Expected two whole document reads of a genuine complete readonly JSON object.' }

$wholeValue = [System.Windows.Automation.TestDocument]::new()
$wholeValue.Text = $expected
$wholeValue.ValueCap = 300001
$wholeValue.SupportsText = $false
$editor.Document = $wholeValue
$value = Read-ReadonlyAutomationText $editor ([ref]$mechanism)
if ($value -cne $expected -or $wholeValue.ValueReads -ne 2 -or $wholeValue.RangeReads -ne 0 -or
    $mechanism -cne 'valuepattern-whole-document') { throw 'An independently repeated complete readonly ValuePattern needs no alternate transport.' }

$clipped = [System.Windows.Automation.TestDocument]::new()
$clipped.Text = $expected
$editor.Document = $clipped
$clippedProof = @{}
$clippedFailure = $null
try { $null = Read-ReadonlyAutomationText $editor ([ref]$mechanism) $clippedProof } catch { $clippedFailure = $_.Exception }
if ($clippedFailure.Data['rusty.qa.readonly.transport'] -ne $true -or $clipped.RangeReads -ne 2 -or
    $clippedProof.captureId -cne $captureId -or $clippedProof.prefix -cne $expected.Substring(0,10000)) {
    throw 'Clipped whole reads are not a complete receipt, but must retain a scoped same-editor prefix for the visible fallback.'
}

function Assert-ReceiptRejected {
    param ([scriptblock] $ArrangeFault,[string] $ExpectedMessage,[bool] $ExpectedTransport = $false)
    $badDocument = [System.Windows.Automation.TestDocument]::new()
    $badDocument.Text = $expected
    & $ArrangeFault $badDocument
    $editor.Document = $badDocument
    $failureMessage = $null
    $transport = $false
    try { $null = Read-ReadonlyAutomationText $editor }
    catch {
        $failureMessage = $_.Exception.Message
        $transport = $_.Exception.Data['rusty.qa.readonly.transport'] -eq $true
    }
    if ($failureMessage -notmatch $ExpectedMessage -or $transport -ne $ExpectedTransport) {
        throw "Expected readonly rejection '$ExpectedMessage' (transport=$ExpectedTransport); got '$failureMessage' (transport=$transport)."
    }
}
Assert-ReceiptRejected { param($fault) $fault.SupportsText = $false } 'complete readonly frame timing text range' $true
Assert-ReceiptRejected { param($fault) $fault.ValueReadOnly = $false } 'not exposed as readonly'
Assert-ReceiptRejected { param($fault) $fault.RangeReadOnly = $false } 'lacked a readonly'
Assert-ReceiptRejected { param($fault) $fault.Text = 'z' * 300001; $fault.WholeCap = 300001 } 'size bound'
Assert-ReceiptRejected {
    param($fault)
    $fault.ChangedText = $expected.Replace('true}','false}')
    $fault.WholeCap = 300001
} 'changed or was inconsistent'
Assert-ReceiptRejected {
    param($fault)
    $fault.OverrideValueText = $expected.Replace('node-','code-')
    $fault.WholeCap = 300001
} 'conflicting text'
Assert-ReceiptRejected { param($fault) $fault.Text = '{"schemaVersion":1,"captureId":"0123456789abcdef01234567"}' } 'corrupt or unrelated'
Assert-ReceiptRejected {
    param($fault)
    $fault.Text = $openJson + ('z' * 12000) + [string][char]0xD800 + $closeJson
    $fault.WholeCap = 300001
} '(Unable to translate|fallback|surrogate)'
$bounded = [System.Windows.Automation.TestDocument]::new()
$bounded.Text = $openJson + ('z' * (300000-$openJson.Length-$closeJson.Length)) + $closeJson
$bounded.WholeCap = 300001
$bounded.SupportsValue = $false
$editor.Document = $bounded
if ((Read-ReadonlyAutomationText $editor).Length -ne 300000) { throw 'The exact total bound should be accepted without ValuePattern.' }
'Production repeated whole Value/Text reads require exact complete readonly JSON and mark genuine clipping without accepting a partial report.'


foreach ($pagedHelperName in @('Wait-WhileForeground','Reveal-OwnedNamedControl','Read-OwnedFramePartMetadata',
    'Read-BoundedFrameField','Read-OwnedFramePartText','Assert-SameFramePartMetadata','Read-VerifiedFrameReportParts')) {
    $pagedHelper = @($ast.FindAll({
        param($item)
        $item -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $item.Name -ceq $pagedHelperName
    },$true))
    if ($pagedHelper.Count -ne 1) { throw "Missing production paged helper $pagedHelperName." }
    . ([scriptblock]::Create($pagedHelper[0].Extent.Text))
}

$window = [IntPtr]123
$encoding = [Text.UTF8Encoding]::new($false,$true)
$testParts = [Collections.Generic.List[string]]::new()
$partBuilder = [Text.StringBuilder]::new()
$partBytes = 0
$characters = [Globalization.StringInfo]::GetTextElementEnumerator($expected)
while ($characters.MoveNext()) {
    $glyph = $characters.GetTextElement()
    $glyphSize = $encoding.GetByteCount($glyph)
    if ($partBytes+$glyphSize -gt 4096) {
        $testParts.Add($partBuilder.ToString())
        $null = $partBuilder.Clear()
        $partBytes = 0
    }
    $null = $partBuilder.Append($glyph)
    $partBytes += $glyphSize
}
$testParts.Add($partBuilder.ToString())
$bytes = $encoding.GetBytes($expected)
$digest = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($bytes)).ToLowerInvariant()
$partUi = @{index=0; captureId=$captureId; bytes=$bytes.Length; digest=$digest; tamperedPart=$null; inconsistentMetadata=$false; newline="`n"}
$receipt=@{}
$startParts = [System.Windows.Automation.AutomationElement]::new('Read report in parts',[System.Windows.Automation.ControlType]::Button)
$nextPart = [System.Windows.Automation.AutomationElement]::new('Next report part',[System.Windows.Automation.ControlType]::Button)
$metadataEditor = [System.Windows.Automation.AutomationElement]::new('Frame timing JSON part metadata',[System.Windows.Automation.ControlType]::Edit)
$metadataEditor.Document = [System.Windows.Automation.TestDocument]::new()
$pageEditor = [System.Windows.Automation.AutomationElement]::new('Frame timing JSON part',[System.Windows.Automation.ControlType]::Edit)
$pageEditor.Document = [System.Windows.Automation.TestDocument]::new()
$automation.Buttons[$startParts.Name] = $startParts
$automation.Buttons[$nextPart.Name] = $nextPart
$automation.Named[$metadataEditor.Name] = $metadataEditor
$automation.Named[$pageEditor.Name] = $pageEditor
$automation.Named['Frame timing JSON parts'] = [System.Windows.Automation.AutomationElement]::new('Frame timing JSON parts',[System.Windows.Automation.ControlType]::Text)

# Mock only the OS input action. The production reader still uses its real
# names, scope, index/navigation, byte budget, prefix, and SHA checks.
function Focus-AndPressEnter {
    param($Control,[string]$Label)
    if ($Control.Name -cne $Label -or -not $Control.IsEnabled) { throw 'Fixture received an unrelated or disabled action.' }
    if ($Label -ceq 'Read report in parts') { $partUi.index = 1 }
    elseif ($Label -ceq 'Next report part') { $partUi.index++ }
    else { throw 'Fixture received an unrelated action.' }
    $shownDigest = if ($partUi.inconsistentMetadata -and $partUi.index -gt 1) { '0' * 64 } else { $partUi.digest }
    $finalLine = if ($partUi.digestState) { $partUi.digestState } else { "SHA-256: $shownDigest" }
    $metadataEditor.Document.Text = (@(
        "Capture ID: $($partUi.captureId)", "UTF-8 bytes: $($partUi.bytes)",
        "Part $($partUi.index) of $($testParts.Count)", $finalLine
    ) -join $partUi.newline)
    if ($partUi.extraLine) { $metadataEditor.Document.Text += $partUi.newline + $partUi.extraLine }
    $pageEditor.Document.Text = $testParts[$partUi.index-1]
    if ($partUi.index -eq $partUi.tamperedPart) { $pageEditor.Document.Text = $pageEditor.Document.Text.Replace('node-','code-') }
    $nextPart.IsEnabled = $partUi.index -lt $testParts.Count
}

$assembled = Read-VerifiedFrameReportParts @{captureId=$captureId;prefix=$expected.Substring(0,10000)}
if ($assembled.value -cne $expected -or $assembled.attestation.sha256 -cne $digest -or
    $assembled.attestation.bytes -ne $bytes.Length -or $assembled.attestation.partCount -ne $testParts.Count -or
    $partUi.index -ne $testParts.Count) { throw 'Production multipart receipt did not reconstruct exact UTF-8 or certify its true visible parts.' }

function Assert-PagedReceiptRejected {
    param([scriptblock]$Fault,[string]$ExpectedFailure)
    $partUi.captureId=$captureId; $partUi.bytes=$bytes.Length; $partUi.digest=$digest; $partUi.tamperedPart=$null; $partUi.inconsistentMetadata=$false
    $partUi.digestState=$null; $partUi.extraLine=$null; $metadataEditor.Document.ValueReadOnly=$true
    & $Fault
    $failureMessage=$null
    try { $null = Read-VerifiedFrameReportParts @{captureId=$captureId;prefix=$expected.Substring(0,10000)} }
    catch { $failureMessage=$_.Exception.Message }
    if ($failureMessage -notmatch $ExpectedFailure) { throw "Expected paged receipt rejection '$ExpectedFailure', got '$failureMessage'." }
}
Assert-PagedReceiptRejected { $partUi.captureId='ffffffffffffffffffffffff' } 'not the same bounded'
Assert-PagedReceiptRejected { $partUi.bytes++ } 'byte length'
Assert-PagedReceiptRejected { $partUi.inconsistentMetadata=$true } 'changed identity'
Assert-PagedReceiptRejected { $partUi.digest='0' * 64 } 'did not match the visible SHA-256'
Assert-PagedReceiptRejected { $partUi.tamperedPart=$testParts.Count } 'SHA-256'
Assert-PagedReceiptRejected { $partUi.extraLine='Capture ID: ' + $captureId } 'exact capture ID'
Assert-PagedReceiptRejected { $metadataEditor.Document.ValueReadOnly=$false } 'not readonly'
Assert-PagedReceiptRejected { $partUi.digestState='SHA-256 unavailable' } 'could not calculate'
Assert-PagedReceiptRejected { $partUi.digestState='Computing SHA-256' + [char]0x2026 } 'complete report part metadata'
if ($receipt.partMetadataState -cne 'digest-pending') { throw 'A pending digest was not distinguished from an unavailable metadata view.' }
$partUi.digestState=$null
$partUi.newline="`r`n"
$metadataEditor.Document.SupportsValue=$false
$testAlternate = Read-VerifiedFrameReportParts @{captureId=$captureId;prefix=$expected.Substring(0,10000)}
if ($testAlternate.value -cne $expected -or $testAlternate.attestation.sha256 -cne $digest) {
    throw 'A genuine completed CRLF TextPattern metadata transport changed the raw JSON or digest.'
}
$metadataEditor.Document.SupportsValue=$true
$partUi.newline="`n"
'Production verifies same-identity ordered readonly visible parts with strict UTF-8 bytes, raw JSON and SHA-256; corrupt parts stay rejected.'

# Execute the production success tail after a stubbed ordinary acquisition.
# This specifically tests the call-site ordering, not just the parts helper.
$confirmHelper = @($ast.FindAll({
    param($item)
    $item -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $item.Name -ceq 'Confirm-FramePartsAccessibility'
},$true))
if ($confirmHelper.Count -eq 1) { . ([scriptblock]::Create($confirmHelper[0].Extent.Text)) }
$successBlock = @($ast.FindAll({
    param($item)
    $item -is [System.Management.Automation.Language.StatementBlockAst] -and
        @($item.Statements | Where-Object { $_.Extent.Text.Trim() -ceq '$receipt.foregroundVerified = $true' }).Count -eq 1
},$true))
if ($successBlock.Count -ne 1) { throw 'Expected one production successful acquisition block.' }
$tailLines = [Collections.Generic.List[string]]::new()
foreach ($statement in $successBlock[0].Statements) {
    $nativeText = $statement.Extent.Text.Trim()
    if ($nativeText -ceq 'Read-FrameReceipt' -or $tailLines.Count -gt 0) { $tailLines.Add($nativeText) }
}
if ($tailLines.Count -lt 2) { throw 'Expected the ordinary receipt read and its recorded foreground outcome.' }
$successTail = [scriptblock]::Create(($tailLines -join [Environment]::NewLine))

$fixtureRead = @{calls=0;value=$expected;transport='textpattern-whole-document';mainReadAt=8420.5}
function Read-FrameReceipt {
    $fixtureRead.calls++
    $receipt.captureJson = $fixtureRead.value
    $receipt.readMechanism = $fixtureRead.transport
    $receipt.readAtMs = $fixtureRead.mainReadAt
}

$partUi.captureId=$captureId; $partUi.bytes=$bytes.Length; $partUi.digest=$digest; $partUi.tamperedPart=$null
$partUi.inconsistentMetadata=$false; $partUi.index=0
$receipt = @{failure=$null;arm=@{pressedMs=2}}
. $successTail
if ($null -eq $receipt.partsAccessibility) { throw 'No separate report-parts accessibility receipt followed the original read.' }
if ($receipt.partsAccessibility.status -cne 'verified' -or -not $receipt.partsAccessibility.exercisedSeparately -or
    $receipt.partsAccessibility.measuredTransport -cne 'textpattern-whole-document' -or
    $receipt.partsAccessibility.attestation.partCount -ne $testParts.Count -or $partUi.index -ne $testParts.Count -or
    $receipt.readAtMs -ne $fixtureRead.mainReadAt -or $receipt.captureJson -cne $expected -or
    $receipt.arm.pressedMs -ne 2 -or -not $receipt.foregroundVerified -or $fixtureRead.calls -ne 1) {
    throw 'The visible UX was not verified after one immutable ordinary timing acquisition.'
}

$automation.Buttons.Remove($startParts.Name)
$receipt = @{failure=$null;arm=@{pressedMs=2}}
. $successTail
if ($receipt.partsAccessibility.status -cne 'failed' -or $receipt.partsAccessibility.reason -notmatch 'visible report parts control' -or
    $receipt.readAtMs -ne $fixtureRead.mainReadAt -or $receipt.captureJson -cne $expected -or
    -not $receipt.foregroundVerified -or $null -ne $receipt.failure -or $fixtureRead.calls -ne 2) {
    throw 'Missing visible parts must fail the UX check without discarding or extending timing evidence.'
}

$fixtureRead.value=$openJson+$closeJson
$partUi.index=0
$receipt=@{failure=$null}
. $successTail
if ($receipt.partsAccessibility.status -cne 'not-required' -or $partUi.index -ne 0) {
    throw 'A truly single-part raw report did not correctly skip the alternate UX.'
}

$fixtureRead.value=$expected
$fixtureRead.transport='visible-readonly-parts-sha256'
$receipt=@{failure=$null;partReceipt=$assembled.attestation}
. $successTail
if ($receipt.partsAccessibility.status -cne 'verified' -or $receipt.partsAccessibility.exercisedSeparately -or
    $receipt.partsAccessibility.measuredTransport -cne $fixtureRead.transport -or $partUi.index -ne 0) {
    throw 'An actual multipart timing transport was misreported or read a second time.'
}
'Production native orchestration verifies visible parts after the original timestamp, preserves independent timing on UX failure, and never records twice.'

# Exercise the production native-store absence primitive without opening any
# Windows registry or user folders. Fixtures never reuse the managed path.
$win32Source = Join-Path $PSScriptRoot 'windows-native-win32.ps1'
$win32Errors = $null
$win32Tokens = $null
$win32Ast = [System.Management.Automation.Language.Parser]::ParseFile($win32Source,[ref]$win32Tokens,[ref]$win32Errors)
if ($win32Errors.Count) { throw 'Production Win32 script did not parse.' }
$presenceHelper = @($win32Ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -ceq 'Get-ExactDirectoryPresence'
},$true))
if ($presenceHelper.Count -ne 1) { throw 'Missing the production managed-directory presence helper.' }
. ([scriptblock]::Create($presenceHelper[0].Extent.Text))
$exactRoot = Join-Path ([IO.Path]::GetTempPath()) ('rusty-store-test-' + [Guid]::NewGuid().ToString('N'))
$null = [IO.Directory]::CreateDirectory($exactRoot)
try {
    $missing = Join-Path $exactRoot 'missing'
    if (-not (Get-ExactDirectoryPresence $exactRoot) -or (Get-ExactDirectoryPresence $missing) -or
        [IO.Directory]::Exists($missing)) { throw 'The installed evidence helper did not remain read-only.' }
    $notDirectory = Join-Path $exactRoot 'file'
    [IO.File]::WriteAllText($notDirectory,'Fixture only')
    $failure = $null
    try { $null = Get-ExactDirectoryPresence $notDirectory } catch { $failure = $_.Exception.Message }
    if ($failure -notmatch 'not a directory') { throw 'A file must not be mistaken for an absent or valid managed store.' }
} finally { [IO.Directory]::Delete($exactRoot,$true) }
'Production native managed-store presence probe is read-only and refuses invalid path types.'


# Exercise the installed Models helpers themselves; stub only the provider's
# AX tree, TextPattern and the already-verified owned foreground window.
& {
    . (Join-Path $PSScriptRoot 'windows-native-model-library.ps1')
    function Set-ModelTestChildren($parent,[object[]]$children) {
        $parent.Children=[System.Windows.Automation.AutomationElement[]]$children
        foreach($child in $children){$child.Parent=$parent}
    }
    function ModelTestText($control,[string]$value) {
        $control.Document=[System.Windows.Automation.TestDocument]::new()
        $control.Document.Text=$value
    }
    $custom=[System.Windows.Automation.ControlType]::Custom
    $documentRole=[System.Windows.Automation.ControlType]::Document
    $automation=New-Node 'Rusty Stack' $group
    $library=New-Node 'Model library' $group
    $navigation=New-Node 'Browse marketplace' $link
    $tabs=New-Node 'Library views' $group
    $noteText='Model files belong to this Windows app, not to a WSL distribution.'
    $note=New-Node '' $custom
    ModelTestText $note $noteText.Replace('not to a',("not"+[char]13+[char]10+"to a"))
    $installed=New-Node 'Installed models' $group
    $heading=New-Node 'Installed models' $text
    $heading.AutomationId='model-library-title'
    $status=New-Node '' $group
    $status.AutomationId='model-store-status'
    $separator=[char]0x00b7
    $zero="Page 1 $separator 0 models shown $separator 0 B in listed files"
    ModelTestText $status $zero
    $header=New-Node '' $group
    Set-ModelTestChildren $header @($heading,$status)
    $emptyText='No managed model files are recorded here. Start by finding a model in the marketplace.'
    $empty=New-Node '' $text
    ModelTestText $empty $emptyText
    $refresh=New-Node 'Refresh library' $button
    $actions=New-Node '' $group
    Set-ModelTestChildren $actions @($refresh)
    $results=New-Node '' $group
    Set-ModelTestChildren $results @($empty,$actions)
    Set-ModelTestChildren $installed @($header,$results)
    Set-ModelTestChildren $tabs @($navigation)
    Set-ModelTestChildren $library @($note,$tabs,$installed)
    # Identically worded but unrelated chrome and editable/ambient content.
    $other=New-Node 'Other view' $documentRole
    ModelTestText $other $zero
    $outside=New-Node $emptyText $text
    Set-ModelTestChildren $other @($outside)
    Set-ModelTestChildren $automation @($library,$other)
    $proof=@{emptyWitness=@{}}
    if($null -ne (Find-ModelNamed $installed @($zero) @('ControlType.Text','ControlType.StatusBar'))){
        throw 'Expected the original exact-Name-only matcher to miss the real unnamed status.'
    }
    Assert-ModelEmpty $proof 'initial'
    $first=$proof.emptyWitness.initial
    $installed.Name=''
    $installed.ClassName='model-index'
    if(-not (Read-ModelEmptyWitness $proof 'return') -or $proof.emptyWitness.return.indexMethod -cne 'source-class-title'){
        throw 'An unnamed real index with its source class and exact accessible title must still qualify.'
    }
    $heading.AutomationId='unrelated-heading'
    if((Read-ModelEmptyWitness $proof 'return') -or $proof.stage -cne 'return-installed-index'){
        throw 'Source class or visible words alone cannot qualify an unnamed region.'
    }
    $heading.AutomationId='model-library-title'
    $installed.ClassName='other-panel'
    if((Read-ModelEmptyWitness $proof 'return') -or $proof.stage -cne 'return-installed-index'){
        throw 'An exact title in an unrelated unnamed container cannot qualify as the index.'
    }
    $installed.ClassName='model-index'
    $heading.IsOffscreen=$true
    if(Read-ModelEmptyWitness $proof 'return'){throw 'A hidden index title cannot qualify the unnamed panel.'}
    $heading.IsOffscreen=$false
    $installed.Name='Wrong panel name'
    if(Read-ModelEmptyWitness $proof 'return'){throw 'Source identity cannot override a conflicting accessible scope name.'}
    $installed.Name='Installed models'
    $refresh.IsOffscreen=$true
    if((Read-ModelEmptyWitness $proof 'initial') -or $proof.stage -cne 'initial-refresh-action' -or $proof.emptyWitness.initial.refresh -cne 'offscreen'){
        throw 'Offscreen Refresh must remain unqualified, with a specific reason.'
    }
    $refresh.IsOffscreen=$false
    $refresh.IsEnabled=$false
    if((Read-ModelEmptyWitness $proof 'initial') -or $proof.stage -cne 'initial-refresh-action' -or $proof.emptyWitness.initial.refresh -cne 'disabled'){
        throw 'Disabled Refresh must remain unqualified, with a specific reason.'
    }
    $refresh.IsEnabled=$true
    $refresh.Name='Retry local library'
    # An error message without a matching current Retry control cannot become
    # paired ready evidence, and Retry alone does not prove a storage rejection.
    if((Read-ModelEmptyWitness $proof 'initial') -or $proof.stage -cne 'initial-unpaired-retry' -or $proof.emptyWitness.initial.refresh -cne 'missing'){
        throw 'An unpaired Retry cannot classify the current store result.'
    }
    $empty.Document.Text='The local model library could not be read.'
    if((Read-ModelEmptyWitness $proof 'initial') -or $proof.stage -cne 'initial-store-read-error' -or $proof.emptyWitness.initial.paired){
        throw 'A real owned native read error must not be classified as an accessibility miss or pass.'
    }
    $empty.Name='Checking your local model library'+[char]0x2026
    Set-ModelTestChildren $results @($empty)
    if((Read-ModelEmptyWitness $proof 'initial') -or $proof.stage -cne 'initial-store-loading' -or $proof.emptyWitness.initial.paired){
        throw 'A real owned loading view may not qualify as empty or error.'
    }
    Set-ModelTestChildren $results @($empty,$actions)
    $refresh.Name='Refresh library'
    $empty.Name=''
    $empty.Document.Text=$emptyText
    if($first.storage -cne 'readonly-text' -or $first.empty -cne 'readonly-text' -or
        $first.zero -cne 'readonly-text' -or -not $first.paired -or $status.Document.LastTextLimit -ne 192){
        throw 'The real empty/zero pair was not independently proved through the bounded owned text surfaces.'
    }
    $status.AutomationId=''
    if(-not (Read-ModelEmptyWitness $proof 'return')){
        throw 'The exactly owned live-status neighbor should work without an exposed DOM ID.'
    }
    $status.AutomationId='model-store-status'
    $note.Name=$noteText; $empty.Name=$emptyText; $status.Name=$zero
    if(-not (Read-ModelEmptyWitness $proof 'retry') -or $proof.emptyWitness.retry.zero -cne 'exact-name'){
        throw 'Plain exact UIA names remain valid under the same owned scopes.'
    }
    $note.Name=''; $empty.Name=''; $status.Name=''
    $status.Document.Text=$zero.Replace('0 models','1 models')
    if((Read-ModelEmptyWitness $proof 'retry') -or $proof.stage -cne 'retry-zero-status' -or
          $proof.emptyWitness.retry.empty -ne 'readonly-text' -or $proof.emptyWitness.retry.paired){
        throw 'A real empty message was wrongly paired with a nonzero status.'
    }
    $status.Document.Text=$zero
    $empty.Document.Text='Checking your local model library...'
    if((Read-ModelEmptyWitness $proof 'retry') -or $proof.stage -cne 'retry-empty-copy' -or
         $proof.emptyWitness.retry.zero -ne 'readonly-text' -or $proof.emptyWitness.retry.paired){
        throw 'Two partial states from different polls were incorrectly paired.'
    }
    $empty.Document.Text=$emptyText
    $status.Document.RangeReadOnly=$false
    if(Read-ModelEmptyWitness $proof 'return'){throw 'Writable fallback text must never qualify.'}
    $status.Document.RangeReadOnly=$true
    $status.Document.Text=$zero+(' '*192)
    if(Read-ModelEmptyWitness $proof 'return'){throw 'A truncated TextPattern return cannot qualify.'}
    $status.Document.Text=$zero
    $status.IsOffscreen=$true
    if(Read-ModelEmptyWitness $proof 'return'){throw 'Hidden/stale text cannot qualify.'}
    $status.IsOffscreen=$false
    if((Test-ModelTextCandidate $other $library $zero) -or $other.Document.RangeReads -ne 0){
        throw 'An unowned page/document cannot be read or used as a fallback proof.'
    }
    $note.Document.Text='This library belongs to the Flatpak.'
    if((Read-ModelEmptyWitness $proof 'initial') -or $proof.stage -cne 'initial-native-storage'){
        throw 'A different target did not fail at its exact storage witness.'
    }
    $note.Document.Text=$noteText
    $duplicate=New-Node '' $group
    $duplicate.AutomationId='model-store-status'
    ModelTestText $duplicate $zero
    Set-ModelTestChildren $header @($heading,$status,$duplicate)
    $rejected=$false
    try {$null=Read-ModelEmptyWitness $proof 'return'}catch{$rejected=$_.Exception.Message -ceq 'The owned model status ID was ambiguous.'}
    if(-not $rejected){throw 'Ambiguous status IDs may not select a matching provider arbitrarily.'}
    Set-ModelTestChildren $header @($heading,$status)
    $otherLibrary=New-Node 'Model library' $group
    $routeReads=0
    function Find-OwnedRouteTitle($wantedTitle) {
        $script:modelWitnessTestRouteReads++
        if($wantedTitle -cne 'Model library'){return}
        if($script:modelWitnessTestRouteReads -eq 1){return $library}
        return $otherLibrary
    }
    $script:modelWitnessTestRouteReads=0
    if((Read-ModelEmptyWitness $proof 'return') -or $proof.stage -cne 'return-paired-empty'){
        throw 'An old matching view replaced during sampling must not prove current emptiness.'
    }
    Remove-Variable -Scope Script modelWitnessTestRouteReads
    'Installed Models witness rejects other routes, partial pairs, truncation, ambiguity and unowned/writable text; direct and readonly same-view evidence passed.'
}
