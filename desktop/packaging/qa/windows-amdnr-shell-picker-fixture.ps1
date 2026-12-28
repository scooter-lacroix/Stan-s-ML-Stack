# In-memory UIA-shaped objects only; no system UIA assembly, app, or native
# window. Imported by windows-amdnr-qualification.test.ps1 in a fresh pwsh.
Add-Type -CompilerOptions '/langversion:5' -TypeDefinition @'
using System.Collections.Generic;
namespace System.Windows.Automation {
    public enum TreeScope { Descendants }
    public class ControlType {
        public readonly string ProgrammaticName;
        ControlType(string type) { ProgrammaticName = "ControlType." + type; }
        public static readonly ControlType Edit = new ControlType("Edit"), ComboBox = new ControlType("ComboBox"),
            Pane = new ControlType("Pane"), Group = new ControlType("Group"), Text = new ControlType("Text"), Button = new ControlType("Button");
    }
    public class PropertyCondition {
        public readonly string Key;
        public readonly object Value;
        public PropertyCondition(string key, object value) { Key = key; Value = value; }
    }
    public class ValuePattern {
        public static readonly object Pattern = new object();
        public bool IsReadOnly { get; set; }
        public ValuePattern Current { get { return this; } }
    }
    public class InvokePattern {
        public static readonly object Pattern=new object();
        public int Invocations { get; private set; }
        public void Invoke() { ++Invocations; }
    }
    public class AutomationElement {
        public static readonly string AutomationIdProperty = "id", NameProperty = "name", ControlTypeProperty = "role";
        public readonly List<AutomationElement> Children = new List<AutomationElement>();
        public AutomationElement RawParent, ControlParent, LabeledBy;
        public string AutomationId, Name;
        public ControlType ControlType;
        public int ProcessId = 71;
        public bool IsOffscreen, IsPassword, IsEnabled = true;
        public ValuePattern Value;
        public int ValuePatternReads { get; private set; }
        public InvokePattern Action;
        public string RenameOnInvokePattern;
        public AutomationElement Current { get { return this; } }
        public AutomationElement(ControlType role, string id, string name) { ControlType=role; AutomationId=id; Name=name; }
        public void Add(AutomationElement child) { Children.Add(child); child.RawParent=this; child.ControlParent=this; }
        public AutomationElement[] FindAll(TreeScope scope, PropertyCondition query) {
            var matches = new List<AutomationElement>();
            Find(query, matches);
            return matches.ToArray();
        }
        void Find(PropertyCondition query, List<AutomationElement> matches) {
            foreach (var child in Children) {
                object field = query.Key=="id" ? (object)child.AutomationId : query.Key=="name" ? (object)child.Name : child.ControlType;
                if (object.Equals(query.Value, field)) matches.Add(child);
                child.Find(query, matches);
            }
        }
        public bool TryGetCurrentPattern(object pattern, out object value) {
            if (object.ReferenceEquals(pattern, ValuePattern.Pattern)) ++ValuePatternReads;
            value=object.ReferenceEquals(pattern, ValuePattern.Pattern) ? (object)Value :
                object.ReferenceEquals(pattern, InvokePattern.Pattern) ? (object)Action : null;
            if (object.ReferenceEquals(pattern, InvokePattern.Pattern) && !string.IsNullOrEmpty(RenameOnInvokePattern))
                Name=RenameOnInvokePattern;
            return value!=null;
        }
    }
    public class TreeWalker {
        readonly bool raw;
        TreeWalker(bool rawView) { raw=rawView; }
        public static readonly TreeWalker RawViewWalker=new TreeWalker(true), ControlViewWalker=new TreeWalker(false);
        public AutomationElement GetParent(AutomationElement child) { return raw ? child.RawParent : child.ControlParent; }
    }
}
'@

& {
    $definitions=Import-QualificationDefinitions 'windows-amdnr-shell-picker.ps1' @(
        'Resolve-QualificationShellFilename','Test-QualificationShellNode','Find-QualificationShellFilename',
        'Confirm-QualificationShellFilename','Find-QualificationShellControl',
        'Resolve-QualificationShellMatch','Invoke-QualificationShellControl','Read-QualificationShellEditOutline',
        'Get-QualificationShellIdBucket','Get-QualificationShellNameBucket','Get-QualificationShellRoleBucket',
        'Read-QualificationShellAncestorOutline','Read-QualificationShellNativeOutline','Read-QualificationShellCandidate',
        'ConvertTo-QualificationShellCandidateCode','Get-QualificationShellDiagnosticElapsed',
        'Test-QualificationShellDiagnosticBudget','Read-QualificationShellProviderOutline')
    $definitions+=Import-QualificationDefinitions 'windows-amdnr-qualification-uia.ps1' @('Test-QualificationWithinDialog')
    . ([scriptblock]::Create($definitions -join [Environment]::NewLine))
    function Assert-QualificationShellDialog($Dialog) {
        if ($Dialog.Handle -ne $script:fixtureForeground) { throw 'native-file-dialog-not-owned' }
    }
    function Assert-ClosedPicker([scriptblock] $Probe,[string] $Reason) {
        try { $null=& $Probe; throw 'An ambiguous or stale filename control was accepted.' }
        catch { Assert-QualificationCase (Get-QualificationFailureCode $_.Exception) $Reason }
    }
    function Assert-MissingPicker {
        Assert-QualificationCase ($null -eq (Find-QualificationShellFilename $dialog $false)) $true
    }

    $app=@{Id=71}
    $script:receipt=@{filePicker=@{}}
    $script:fixtureForeground=17
    $element=[System.Windows.Automation.AutomationElement]
    $types=[System.Windows.Automation.ControlType]
    $pattern=[System.Windows.Automation.ValuePattern]
    $root=$element::new($types::Pane,'root','Exact owned dialog')
    $dialog=@{Scope=$root;Handle=17}
    $combo=$element::new($types::ComboBox,'1148','')
    $tag=$element::new($types::Text,'1090','PFM filename:')
    $wrapper=$element::new($types::Pane,'wrapper','')
    $nested=$element::new($types::Edit,'42503','')
    $nested.Value=$pattern::new()
    $combo.LabeledBy=$tag
    $root.Add($tag); $root.Add($combo); $combo.Add($wrapper); $wrapper.Add($nested)
    $nested.ControlParent=$combo # raw wrapper is flattened only in Control View.
    $other=$element::new($types::ComboBox,'1149','File type:')
    $address=$element::new($types::Edit,'address','Address')
    $address.Value=$pattern::new()
    $root.Add($other); $other.Add($address)
    $root.Add($element::new($types::Pane,'1148','Unrelated projection'))
    $root.Add($element::new($types::Group,'1148','Unrelated projection'))
    $actual=Find-QualificationShellFilename $dialog $false
    Assert-QualificationCase ($actual.Node.Equals($nested) -and $actual.Anchor.Equals($combo)) $true
    $outline=$script:receipt.filePicker.filenameProvider
    Assert-QualificationCase ($outline.idMatches -eq 3 -and $outline.idEditRoles -eq 0 -and
        $outline.idComboRoles -eq 1 -and $outline.idOtherRoles -eq 2 -and
        $outline.exactVisibleLabels -eq 1 -and $outline.writableMatches -eq 1) $true
    Assert-QualificationCase (@($outline.Values | Where-Object {$_ -isnot [int]}).Count -eq 0) $true
    Assert-QualificationCase ((Confirm-QualificationShellFilename $dialog $actual $false).Equals($nested.Value)) $true

    $combo.LabeledBy=$null; $combo.Name='PFM filename:'
    Assert-QualificationCase ((Find-QualificationShellFilename $dialog $false).Node.Equals($nested)) $true
    $combo.LabeledBy=$tag; $combo.Name='Address'
    Assert-MissingPicker
    $combo.Name=''; $tag.ProcessId=72
    Assert-MissingPicker
    $tag.ProcessId=71; $tag.IsOffscreen=$true
    Assert-MissingPicker
    $tag.IsOffscreen=$false; $combo.AutomationId='1001'
    Assert-MissingPicker
    $combo.AutomationId='1148'; $nested.ControlParent=$other
    Assert-MissingPicker
    $nested.ControlParent=$combo; $nested.RawParent=$other
    Assert-MissingPicker
    $nested.RawParent=$wrapper
    foreach ($property in @('IsOffscreen','IsEnabled','IsPassword')) {
        $original=$nested.$property
        $nested.$property=-not $original
        Assert-MissingPicker
        $nested.$property=$original
    }
    $nested.ProcessId=72
    Assert-MissingPicker
    $nested.ProcessId=71; $nested.Value.IsReadOnly=$true
    Assert-MissingPicker
    Assert-QualificationCase ((Find-QualificationShellFilename $dialog $true).Node.Equals($nested)) $true
    $nested.Value.IsReadOnly=$false

    $clone=$element::new($types::Edit,'other-child','')
    $wrapper.Add($clone); $clone.ControlParent=$combo # even unwritable, its identity is ambiguous.
    Assert-ClosedPicker { Find-QualificationShellFilename $dialog $false } 'native-filename-field-not-unique'
    $wrapper.Children.Clear(); $wrapper.Add($clone); $clone.ControlParent=$combo; $clone.Value=$pattern::new()
    Assert-ClosedPicker { Confirm-QualificationShellFilename $dialog $actual $false } 'native-filename-field-unverified'
    $wrapper.Children.Clear(); $wrapper.Add($nested); $nested.ControlParent=$combo

    $clone=$element::new($types::ComboBox,'1148','')
    $root.Add($clone)
    Assert-ClosedPicker { Find-QualificationShellFilename $dialog $false } 'native-filename-field-not-unique'
    $clone.AutomationId='not-a-filename-identity'
    $duplicateLabel=$element::new($types::Text,'other-label','PFM filename:')
    $root.Add($duplicateLabel)
    Assert-ClosedPicker { Find-QualificationShellFilename $dialog $false } 'native-filename-field-not-unique'
    $duplicateLabel.Name='Not the filename label'

    $script:fixtureForeground=18
    Assert-ClosedPicker { Find-QualificationShellFilename $dialog $false } 'native-file-dialog-not-owned'
    $script:fixtureForeground=17; $combo.AutomationId='not-a-filename-identity'
    $direct=$element::new($types::Edit,'1148','PFM filename:')
    $direct.Value=$pattern::new(); $root.Add($direct)
    Assert-QualificationCase ((Find-QualificationShellFilename $dialog $false).Node.Equals($direct)) $true

    $button=$element::new($types::Button,'ok','Open selected PFM')
    $button.Action=[System.Windows.Automation.InvokePattern]::new()
    $root.Add($button)
    $expected='Open selected PFM'
    Invoke-QualificationShellControl $dialog $button $expected
    Assert-QualificationCase $button.Action.Invocations 1
    foreach ($change in @(
        @{Key='Name';Value='OPEN selected PFM'},
        @{Key='ControlType';Value=$types::Edit},
        @{Key='IsEnabled';Value=$false},
        @{Key='IsOffscreen';Value=$true},
        @{Key='ProcessId';Value=72},
        @{Key='RawParent';Value=$null}
    )) {
        $original=$button.($change.Key); $button.($change.Key)=$change.Value
        Assert-ClosedPicker { Invoke-QualificationShellControl $dialog $button $expected } 'native-shell-action-unverified'
        $button.($change.Key)=$original
    }
    $button.Name='Open unrelated action'
    Assert-ClosedPicker { Invoke-QualificationShellControl $dialog $button 'Open unrelated action' } 'native-shell-action-unverified'
    $button.Name=$expected; $button.RenameOnInvokePattern='New caption after the pattern was read'
    Assert-ClosedPicker { Invoke-QualificationShellControl $dialog $button $expected } 'native-shell-action-unverified'
    $button.Name=$expected; $button.RenameOnInvokePattern=$null
    $duplicate=$element::new($types::Button,'second-ok',$expected)
    $duplicate.Action=[System.Windows.Automation.InvokePattern]::new()
    $root.Add($duplicate)
    Assert-ClosedPicker { Invoke-QualificationShellControl $dialog $button $expected } 'native-shell-control-ambiguous'
    $null=$root.Children.Remove($button)
    Assert-ClosedPicker { Invoke-QualificationShellControl $dialog $button $expected } 'native-shell-action-unverified'
    $null=$root.Children.Remove($duplicate); $root.Add($button)
    $script:fixtureForeground=18
    Assert-ClosedPicker { Invoke-QualificationShellControl $dialog $button $expected } 'native-file-dialog-not-owned'
    $script:fixtureForeground=17
    Assert-QualificationCase $button.Action.Invocations 1
    Assert-QualificationCase $duplicate.Action.Invocations 0
    $button.Name='Save new PFM'
    Invoke-QualificationShellControl $dialog $button 'Save new PFM'
    Assert-QualificationCase $button.Action.Invocations 2

    # Reproduce the actual failed provider counts without inventing a usable
    # filename role. This new tree has 3 ID1148 non-editor anchors, 5 edits
    # (4 owned-visible, all other IDs), no exact PFM label, and one Open button.
    # Native shape below is an inert fixture, not observed Windows HWND proof.
    function Read-QualificationShellNativeOutline($Dialog,$State) {
        Assert-QualificationShellDialog $Dialog
        $script:fixtureNativeReads++
        if ($State.Equals($observedEdit)) {
            return @{status='owned-dialog-child';windowClass='edit';parentClass='combo';controlId='other';
                classicItem=$false;comboItem=$false;comboEditor=$true;comboParentItem=$false;
                comboExParentItem=$false;pairedLabel='no-anchor'}
        }
        return @{status='no-handle';windowClass='unread';parentClass='unread';controlId='unread';
            classicItem=$false;comboItem=$false;comboEditor=$false;comboParentItem=$false;
            comboExParentItem=$false;pairedLabel='unread'}
    }
    $script:fixtureNativeReads=0
    $script:fixtureElapsedReads=0; $script:fixtureExpireOn=$null
    function Get-QualificationShellDiagnosticElapsed($Watch) {
        $script:fixtureElapsedReads++
        if ($null -ne $script:fixtureExpireOn -and $script:fixtureElapsedReads -ge $script:fixtureExpireOn) { return 8000 }
        return 0
    }
    $observedRoot=$element::new($types::Pane,'root-private','Exact owned dialog')
    $observedDialog=@{Scope=$observedRoot;Handle=17}
    $projected=$element::new($types::Pane,'1148','Private projection')
    $projectedGroup=$element::new($types::Group,'1148','Private group')
    $projectedPane=$element::new($types::Pane,'1148','Private pane')
    $rawWrapper=$element::new($types::Pane,'private-wrapper-id','Private ancestor')
    $observedEdit=$element::new($types::Edit,'private-edit-id','C:\Users\private\unexpected.pfm')
    $observedEdit.Value=$pattern::new()
    $unrelatedLabel=$element::new($types::Text,'private-label-id','Private label with an unrelated path')
    $observedEdit.LabeledBy=$unrelatedLabel
    $observedRoot.Add($projected); $observedRoot.Add($projectedGroup); $observedRoot.Add($projectedPane)
    $observedRoot.Add($unrelatedLabel); $projected.Add($rawWrapper); $rawWrapper.Add($observedEdit)
    $observedEdit.ControlParent=$projected
    $readOnlyEdit=$element::new($types::Edit,'private-readonly-id','Search')
    $readOnlyEdit.Value=$pattern::new(); $readOnlyEdit.Value.IsReadOnly=$true
    $otherWritable=$element::new($types::Edit,'private-decoy-id','Address')
    $otherWritable.Value=$pattern::new()
    $noValue=$element::new($types::Edit,'another-private-id','')
    $foreignEdit=$element::new($types::Edit,'foreign-private-id','Private foreign text')
    $foreignEdit.ProcessId=72; $foreignEdit.Value=$pattern::new()
    foreach ($candidate in @($readOnlyEdit,$otherWritable,$noValue,$foreignEdit)) {
        $observedRoot.Add($candidate)
    }
    $observedAction=$element::new($types::Button,'private-open-id','Open selected PFM')
    $observedAction.Action=[System.Windows.Automation.InvokePattern]::new()
    $observedRoot.Add($observedAction)

    Assert-QualificationCase ($null -eq (Find-QualificationShellFilename $observedDialog $false)) $true
    $oldProvider=$script:receipt.filePicker.filenameProvider
    Assert-QualificationCase ($oldProvider.idMatches -eq 3 -and $oldProvider.idOtherRoles -eq 3 -and
        $oldProvider.idEditRoles -eq 0 -and $oldProvider.idComboRoles -eq 0 -and
        $oldProvider.exactVisibleLabels -eq 0 -and $oldProvider.linkedEdits -eq 0 -and
        $oldProvider.readableMatches -eq 0 -and $oldProvider.writableMatches -eq 0) $true
    $oldEdits=Read-QualificationShellEditOutline $observedDialog
    Assert-QualificationCase ($oldEdits.bounded -and $oldEdits.editRoles -eq 5 -and
        $oldEdits.ownedVisible -eq 4 -and $oldEdits.otherId -eq 4 -and $oldEdits.documentedId -eq 0 -and
        $oldEdits.classicId -eq 0 -and $oldEdits.genericId -eq 0 -and $oldEdits.emptyId -eq 0) $true

    $provider=Read-QualificationShellProviderOutline $observedDialog $false
    Assert-QualificationCase ($provider.bounded -and -not $provider.timedOut -and $provider.observed -eq 9 -and
        $provider.queryCounts.editRoles -eq 5 -and $provider.queryCounts.documentedId -eq 3 -and
        $provider.queryCounts.pfmColon -eq 0 -and $provider.queryCounts.pfmPlain -eq 0 -and
        $provider.namedActionMatches -eq 1 -and $provider.namedActionEligible -eq 1) $true
    # Exact packed witness for the nested Edit: raw has wrapper+projection,
    # control view flattens wrapper, label is owned but other, value writable,
    # and the mock native relation lacks the documented combo anchor.
    $nestedCode='OEXX3|OTXX1|DPXPC|DPC|7|OECX4N'
    Assert-QualificationCase (@($provider.candidates | Where-Object { $_ -ceq $nestedCode }).Count) 1
    Assert-QualificationCase (@($provider.candidates | Where-Object { $_ -ceq 'F---0|----0|-|-|0|-' }).Count) 1
    Assert-QualificationCase $foreignEdit.ValuePatternReads 0
    $editableRows=@($provider.candidates | Where-Object { $_.StartsWith('OE') })
    Assert-QualificationCase (@($editableRows | Where-Object { $_.Split('|')[4] -cin @('3','7') }).Count) 3
    Assert-QualificationCase (@($editableRows | Where-Object { $_.Split('|')[4] -ceq '7' }).Count) 2
    Assert-QualificationCase ($observedEdit.ValuePatternReads -eq 1 -and $readOnlyEdit.ValuePatternReads -eq 1 -and
        $otherWritable.ValuePatternReads -eq 1 -and $noValue.ValuePatternReads -eq 1) $true
    Assert-QualificationCase $observedAction.Action.Invocations 0
    Assert-QualificationCase $script:fixtureNativeReads 8
    # The production receipt uses depth 6, and encodes only compact strings.
    $json=@{filePicker=@{providerOutline=$provider}} | ConvertTo-Json -Depth 6 -Compress
    Assert-QualificationCase ($json -cmatch '(?i)(private|unexpected\.pfm|AutomationElement|System\.Collections)') $false
    $roundTrip=$json | ConvertFrom-Json -AsHashtable
    Assert-QualificationCase ($roundTrip.filePicker.providerOutline.candidates[0] -ceq $nestedCode) $true

    # Deterministic monotonic deadline controls: before any query, between
    # queries, after one candidate, and after all candidates but before
    # publication. No partial rows or action counts can escape on expiry.
    foreach ($edge in @( @{at=1;queries=0;native=0}, @{at=3;queries=2;native=0},
            @{at=9;queries=7;native=1}, @{at=17;queries=7;native=8},
            @{at=18;queries=7;native=8} )) {
        $script:fixtureElapsedReads=0
        $script:fixtureExpireOn=$edge.at
        $readsBeforeDeadline=$script:fixtureNativeReads
        $expired=Read-QualificationShellProviderOutline $observedDialog $false
        Assert-QualificationCase (-not $expired.bounded -and $expired.timedOut -and $expired.observed -eq 0 -and
            $expired.candidates.Count -eq 0 -and $expired.queryCounts.Count -eq $edge.queries -and
            $expired.namedActionMatches -eq 0 -and $expired.namedActionEligible -eq 0 -and
            ($script:fixtureNativeReads-$readsBeforeDeadline) -eq $edge.native) $true
        Assert-QualificationCase $observedAction.Action.Invocations 0
    }
    $script:fixtureExpireOn=$null

    $unrelatedLabel.ProcessId=72
    $changed=Read-QualificationShellProviderOutline $observedDialog $false
    Assert-QualificationCase (@($changed.candidates | Where-Object { $_ -ceq 'OEXX3|F---0|DPXPC|DPC|7|OECX4N' }).Count) 1
    $unrelatedLabel.ProcessId=71
    $observedEdit.IsPassword=$true
    $beforeReads=$observedEdit.ValuePatternReads
    $protected=Read-QualificationShellProviderOutline $observedDialog $false
    Assert-QualificationCase (@($protected.candidates | Where-Object { $_ -ceq 'OEX-7|----0|-|-|0|-' }).Count -eq 1 -and
        $observedEdit.ValuePatternReads -eq $beforeReads) $true
    $observedEdit.IsPassword=$false
    $observedEdit.ControlParent=$other
    $unlinked=Read-QualificationShellProviderOutline $observedDialog $false
    Assert-QualificationCase (@($unlinked.candidates | Where-Object { $_ -ceq 'OEXX3|OTXX1|DPXPC|U|7|OECX4N' }).Count) 1
    $observedEdit.ControlParent=$projected

    $maximalRow=@{ownership='owned';role='edit';id='other';name='other';visible=$true;enabled=$true;protected=$true;
        labelRelation='owned';labelRole='text';labelId='other';labelName='other';labelEligible=$true;
        rawScope='dialog';rawAncestors=@('pane:other')*15;controlScope='dialog';controlAncestors=@('pane:other')*15;
        valueObserved=$true;valueAvailable=$true;valueWritable=$true;
        native=@{status='owned-dialog-child';windowClass='edit';parentClass='combo';controlId='other';
            classicItem=$true;comboItem=$true;comboEditor=$true;comboParentItem=$true;comboExParentItem=$true;pairedLabel='ambiguous'}}
    $maximalCode=ConvertTo-QualificationShellCandidateCode $maximalRow
    $worst=@{format='picker-buckets-v1';bounded=$true;timedOut=$false;queryCounts=@{editRoles=32;documentedId=16;
        pfmColon=16;pfmPlain=16;stockColon=16;stockPlain=16;namedAction=32};
        observed=32;namedActionMatches=32;namedActionEligible=32;candidates=@($maximalCode)*32}
    Assert-QualificationCase ($maximalCode.Length -le 96 -and
        [Text.Encoding]::UTF8.GetByteCount(($worst | ConvertTo-Json -Depth 6 -Compress)) -lt 4096) $true
    $script:fixtureForeground=18
    Assert-ClosedPicker { Read-QualificationShellProviderOutline $observedDialog $false } 'native-file-dialog-not-owned'
    $script:fixtureForeground=17
    $observedRoot.Add($element::new($types::Text,'decoy-label-one','PFM filename:'))
    $observedRoot.Add($element::new($types::Text,'decoy-label-two','PFM filename'))
    $secondAction=$element::new($types::Button,'private-duplicate-open','Open selected PFM')
    $secondAction.Action=[System.Windows.Automation.InvokePattern]::new()
    $observedRoot.Add($secondAction)
    Assert-ClosedPicker { Find-QualificationShellFilename $observedDialog $false } 'native-filename-field-not-unique'
    $ambiguous=Read-QualificationShellProviderOutline $observedDialog $false
    Assert-QualificationCase ($ambiguous.bounded -and $ambiguous.namedActionMatches -eq 2 -and
        $ambiguous.namedActionEligible -eq 2 -and $observedAction.Action.Invocations -eq 0 -and
        $secondAction.Action.Invocations -eq 0) $true
    # Individual query limits and the aggregate unique candidate bound apply
    # before property/pattern/native observation, not just before JSON output.
    $beforeNative=$script:fixtureNativeReads
    for ($i=0; $i -lt 23; $i++) { $observedRoot.Add($element::new($types::Edit,'private-decoy-extra','')) }
    $unbounded=Read-QualificationShellProviderOutline $observedDialog $false
    Assert-QualificationCase (-not $unbounded.bounded -and -not $unbounded.timedOut -and $unbounded.queryCounts.editRoles -eq 28 -and
        $unbounded.observed -eq 0 -and $unbounded.candidates.Count -eq 0 -and
        $script:fixtureNativeReads -eq $beforeNative) $true
    for ($i=0; $i -lt 5; $i++) { $observedRoot.Add($element::new($types::Edit,'private-decoy-extra','')) }
    $unbounded=Read-QualificationShellProviderOutline $observedDialog $false
    Assert-QualificationCase (-not $unbounded.bounded -and -not $unbounded.timedOut -and $unbounded.queryCounts.editRoles -eq 32 -and
        $unbounded.observed -eq 0 -and $unbounded.candidates.Count -eq 0 -and
        $script:fixtureNativeReads -eq $beforeNative) $true
    Assert-QualificationCase $observedAction.Action.Invocations 0
    Assert-QualificationCase $secondAction.Action.Invocations 0
}
