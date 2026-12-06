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
        'Resolve-QualificationShellMatch','Invoke-QualificationShellControl')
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
}
