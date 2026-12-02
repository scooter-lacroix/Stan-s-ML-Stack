# Sourced only by the dedicated QA process. Sends native keyboard events to
# the one witnessed installed app or one of its three exact owned dialogs.
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName WindowsBase
Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
public static class RustyAmdNrQaNative {
    [StructLayout(LayoutKind.Sequential)] struct Key { public ushort vk, scan; public uint flags, time; public UIntPtr extra; }
    [StructLayout(LayoutKind.Sequential)] struct Mouse { public int dx, dy; public uint data, flags, time; public UIntPtr extra; }
    [StructLayout(LayoutKind.Explicit)] struct Parts { [FieldOffset(0)] public Key key; [FieldOffset(0)] public Mouse mouse; }
    [StructLayout(LayoutKind.Sequential)] struct Input { public uint type; public Parts value; }
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern bool IsWindow(IntPtr hwnd);
    [DllImport("user32.dll")] static extern bool IsChild(IntPtr parent, IntPtr child);
    [DllImport("user32.dll")] static extern IntPtr GetDlgItem(IntPtr dialog, int id);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr hwnd);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
    [DllImport("user32.dll")] static extern IntPtr GetAncestor(IntPtr hwnd, uint flags);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] static extern int GetClassName(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll", SetLastError=true)] static extern uint SendInput(uint n, Input[] i, int size);

    public static bool Owned(IntPtr hwnd, uint pid) {
        uint current;
        return hwnd!=IntPtr.Zero && IsWindowVisible(hwnd) && GetWindowThreadProcessId(hwnd,out current)!=0 && current==pid;
    }
    public static bool TryFocus(IntPtr hwnd, uint pid) {
        if (!Owned(hwnd,pid)) throw new InvalidOperationException("uia-not-owned");
        if (GetForegroundWindow()!=hwnd) SetForegroundWindow(hwnd);
        return Owned(hwnd,pid) && GetForegroundWindow()==hwnd;
    }
    public static void Require(IntPtr hwnd, uint pid) {
        if (!Owned(hwnd,pid) || GetForegroundWindow()!=hwnd) throw new InvalidOperationException("uia-lost-foreground");
    }
    // Callable by Windows PowerShell; the only handle this verdict receives
    // is the already-witnessed native file picker, never a replacement HWND.
    public static bool HasClosed(IntPtr opened) {
        return opened!=IntPtr.Zero && !IsWindow(opened);
    }
    public static IntPtr Dialog(IntPtr owner, uint pid, string title) {
        var hwnd=GetForegroundWindow();
        if (!Owned(hwnd,pid) || hwnd==owner || GetAncestor(hwnd,3)!=owner) return IntPtr.Zero;
        var name=new StringBuilder(256); var klass=new StringBuilder(32);
        GetWindowText(hwnd,name,name.Capacity); GetClassName(hwnd,klass,klass.Capacity);
        return name.ToString()==title && klass.ToString()=="#32770" ? hwnd : IntPtr.Zero;
    }
    public static bool IsFilenameDialogItem(IntPtr dialog, IntPtr child, uint pid, bool combo) {
        if (!Owned(dialog,pid) || !Owned(child,pid) || !IsChild(dialog,child)) return false;
        // WinSDK dlgs.h: cmb13 (0x047c) and edt1 (0x0480). IDs are
        // meaningful here only when resolved from this actual dialog.
        if (GetDlgItem(dialog,combo ? 0x047c : 0x0480)!=child) return false;
        var klass=new StringBuilder(32);
        GetClassName(child,klass,klass.Capacity);
        var name=klass.ToString();
        return combo ? name=="ComboBox" || name=="ComboBoxEx32" : name=="Edit";
    }
    static Input KeyEvent(ushort vk, ushort scan, uint flags) {
        return new Input {type=1,value=new Parts {key=new Key {vk=vk,scan=scan,flags=flags}}};
    }
    static void InputBatch(IntPtr hwnd, uint pid, Input[] events) {
        Require(hwnd,pid);
        if (SendInput((uint)events.Length,events,Marshal.SizeOf(typeof(Input)))!=events.Length)
            throw new Win32Exception("uia-key-not-delivered");
    }
    public static void Press(IntPtr hwnd, uint pid, ushort vk) {
        InputBatch(hwnd,pid,new [] {KeyEvent(vk,0,0),KeyEvent(vk,0,2)});
    }
    public static void SelectAll(IntPtr hwnd, uint pid) {
        InputBatch(hwnd,pid,new [] {KeyEvent(17,0,0),KeyEvent(65,0,0),KeyEvent(65,0,2),KeyEvent(17,0,2)});
    }
    public static void Type(IntPtr hwnd, uint pid, string value) {
        if (value.Length>240 || value.IndexOfAny(new [] {'\r','\n','\0'})>=0)
            throw new InvalidOperationException("uia-invalid-typed-value");
        foreach (char next in value) InputBatch(hwnd,pid,new [] {KeyEvent(0,next,4),KeyEvent(0,next,6)});
    }
}
'@

function Wait-QualificationState {
    param([scriptblock] $QualificationProbe, [string] $QualificationFailure, [int] $QualificationSeconds=25,
        [object[]] $QualificationProbeArgs=@())
    $watch=[Diagnostics.Stopwatch]::StartNew()
    do {
        if ($app.HasExited) { throw 'installed-app-exited' }
        try { $seen=& $QualificationProbe @QualificationProbeArgs }
        catch [System.Windows.Automation.ElementNotAvailableException] { $seen=$null }
        if ($seen) { return $seen }
        Start-Sleep -Milliseconds 100
    } while ($watch.Elapsed.TotalSeconds -lt $QualificationSeconds)
    throw $QualificationFailure
}

function Find-QualificationNamed {
    param([System.Windows.Automation.AutomationElement] $Root,[string] $Name,[System.Windows.Automation.ControlType] $Kind)
    if ($null -eq $Root) { return $null }
    $condition=[System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::NameProperty,$Name)
    if ($null -ne $Kind) {
        $type=[System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::ControlTypeProperty,$Kind)
        $condition=[System.Windows.Automation.AndCondition]::new([System.Windows.Automation.Condition[]]@($condition,$type))
    }
    $found=$Root.FindFirst([System.Windows.Automation.TreeScope]::Descendants,$condition)
    if ($null -ne $found -and $found.Current.Name -ceq $Name) { return $found }
    return $null
}

function Find-QualificationScope {
    param([string] $Name,[string] $Child)
    $property=[System.Windows.Automation.PropertyCondition]::new([System.Windows.Automation.AutomationElement]::NameProperty,$Name)
    $matches=$automation.FindAll([System.Windows.Automation.TreeScope]::Descendants,$property)
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    foreach ($item in $matches) {
        # Chromium may expose the named heading as well as its named semantic
        # group. Do not require the required control to be a child of a leaf,
        # and never widen the search outside the exact named app subtree.
        $scope=$item
        for ($depth=0;$depth -lt 8 -and $null -ne $scope -and -not $scope.Equals($automation);$depth++) {
            if ($scope.Current.Name -ceq $Name -and (Find-QualificationNamed $scope $Child)) { return $scope }
            $scope=$walker.GetParent($scope)
        }
    }
    return $null
}

function Confirm-QualificationText {
    param([System.Windows.Automation.AutomationElement] $Root,[string] $Regex)
    $textOnly=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Text)
    foreach ($child in $Root.FindAll([System.Windows.Automation.TreeScope]::Descendants,$textOnly)) {
        if ($child.Current.Name -cmatch $Regex) { return $true }
    }
    return $false
}

function Confirm-QualificationExactText {
    param([System.Windows.Automation.AutomationElement] $Root,[string] $Text)
    return Confirm-QualificationText $Root (Get-QualificationExactTextPattern $Text)
}

function Focus-QualificationControl {
    param([System.Windows.Automation.AutomationElement] $Control,[IntPtr] $Window)
    [RustyAmdNrQaNative]::Require($Window,$app.Id)
    if ($null -eq $Control -or -not $Control.Current.IsEnabled) { throw 'uia-control-not-enabled' }
    if ($Control.Current.IsOffscreen) {
        $scroll=$null
        if ($Control.TryGetCurrentPattern([System.Windows.Automation.ScrollItemPattern]::Pattern,[ref]$scroll)) {
            $scroll.ScrollIntoView()
            $null=Wait-QualificationState {
                param($viewControl,$ownerWindow)
                [RustyAmdNrQaNative]::Require($ownerWindow,$app.Id)
                -not $viewControl.Current.IsOffscreen
            } 'uia-reveal-not-witnessed' 5 -QualificationProbeArgs @($Control,$Window)
        }
    }
    $Control.SetFocus()
    $null=Wait-QualificationState {
        param($focusControl,$ownerWindow)
        [RustyAmdNrQaNative]::Require($ownerWindow,$app.Id)
        $focusControl.Current.HasKeyboardFocus -and -not $focusControl.Current.IsOffscreen
    } 'uia-focus-not-witnessed' 5 -QualificationProbeArgs @($Control,$Window)
}

function Enter-QualificationControl {
    param([System.Windows.Automation.AutomationElement] $Control,[string] $Name,[switch] $Hyperlink)
    $expectedRole=[System.Windows.Automation.ControlType]::Button
    if ($Hyperlink) { $expectedRole=[System.Windows.Automation.ControlType]::Hyperlink }
    if ($null -eq $Control -or $Control.Current.Name -cne $Name -or
        $Control.Current.ControlType -ne $expectedRole) { throw 'uia-wrong-control' }
    Focus-QualificationControl $Control $window
    [RustyAmdNrQaNative]::Press($window,$app.Id,13)
}

function Get-QualificationValue {
    param([System.Windows.Automation.AutomationElement] $Control)
    $pattern=$null
    if ($null -eq $Control -or
        -not $Control.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$pattern)) {
        throw 'uia-no-readable-value'
    }
    return $pattern.Current.Value
}

function Confirm-QualificationNativeTarget {
    $picker=Wait-QualificationState {
        Find-QualificationNamed $automation 'Execution target' ([System.Windows.Automation.ControlType]::ComboBox)
    } 'native-target-selector-unavailable'
    $selection=$null
    if ($picker.TryGetCurrentPattern([System.Windows.Automation.SelectionPattern]::Pattern,[ref]$selection)) {
        $options=$selection.Current.GetSelection()
        if ($options.Length -eq 1 -and $options[0].Current.Name -ceq 'Windows (this PC)') { return }
        if ($options.Length -gt 0) { throw 'native-target-not-selected' }
    }
    if ((Get-QualificationValue $picker) -cnotin @('native','Windows (this PC)')) {
        throw 'native-target-not-selected'
    }
}

function Find-QualificationCatalogSearch {
    $name=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::NameProperty,'Search native components')
    $type=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Edit)
    $condition=[System.Windows.Automation.AndCondition]::new([System.Windows.Automation.Condition[]]@($name,$type))
    $matches=$automation.FindAll([System.Windows.Automation.TreeScope]::Descendants,$condition)
    if ($matches.Count -gt 1) { throw 'native-search-not-unique' }
    if ($matches.Count -eq 1 -and $matches[0].Current.Name -ceq 'Search native components') { return $matches[0] }
}

function Type-QualificationRecipe {
    param([System.Windows.Automation.AutomationElement] $Search)
    $state=$Search.Current
    if (-not $state.IsEnabled -or -not $state.IsKeyboardFocusable -or $state.IsPassword) {
        throw 'native-search-not-fresh-editable'
    }
    $pattern=$null
    if (-not $Search.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$pattern) -or
        $pattern.Current.IsReadOnly -or $pattern.Current.Value -cne '') { throw 'native-search-not-fresh-editable' }
    Focus-QualificationControl $Search $window
    # The exact ASCII recipe is typed as natural physical keys, as in the
    # independently qualified normal Windows harness. Unicode input remains
    # confined to the exact owned COM filename editor.
    foreach ($vk in @(65,77,68,189,78,82,189,83,84,65,71,69)) {
        if (-not $Search.Current.HasKeyboardFocus) { throw 'uia-focus-not-witnessed' }
        [RustyAmdNrQaNative]::Press($window,$app.Id,$vk)
    }
    $null=Wait-QualificationState {
        param($ownedSearch,$ownedSearchValue)
        [RustyAmdNrQaNative]::Require($window,$app.Id)
        $ownedSearch.Current.HasKeyboardFocus -and -not $ownedSearchValue.Current.IsReadOnly -and
            $ownedSearchValue.Current.Value -ceq 'amd-nr-stage'
    } 'recipe-filter-not-typed' 8 -QualificationProbeArgs @($Search,$pattern)
}

function Resolve-QualificationFilenameRole {
    param([object[]] $Candidates)
    # Never promote a generic Edit by ID 1001 or position. A canonical
    # relationship must identify exactly one editable, visible control.
    $proved=@($Candidates | Where-Object {
        $_.Writable -and ($_.FilenameCombo -or $_.FilenameLabel -or $_.ClassicEdit)
    })
    if ($proved.Count -eq 0) { return @{status='not-proved';candidate=$null} }
    if ($proved.Count -ne 1) { return @{status='ambiguous';candidate=$null} }
    $selected=$proved[0]
    $basis=if ($selected.FilenameCombo) {'filename-combo-edit'}
        elseif ($selected.FilenameLabel) {'labeled-filename-edit'} else {'classic-filename-edit'}
    return @{status=$basis;candidate=$selected}
}

function Test-QualificationWithinDialog {
    param([System.Windows.Automation.AutomationElement] $Node,
        [System.Windows.Automation.AutomationElement] $Dialog,
        [System.Windows.Automation.TreeWalker] $Walker)
    for ($depth=0;$depth -lt 16 -and $null -ne $Node;$depth++) {
        if ($Node.Equals($Dialog)) { return $true }
        $Node=$Walker.GetParent($Node)
    }
    return $false
}

function Test-QualificationKnownFilenameLabel {
    param([System.Windows.Automation.AutomationElement] $Node,
        [System.Windows.Automation.AutomationElement] $Dialog,
        [System.Windows.Automation.TreeWalker] $Walker)
    $label=$Node.Current.LabeledBy
    return $null -ne $label -and $label.Current.ControlType -eq [System.Windows.Automation.ControlType]::Text -and
        $label.Current.Name -cin @('File name:','File name') -and
        (Test-QualificationWithinDialog $label $Dialog $Walker)
}

function Find-QualificationFilenameEditor {
    param([System.Windows.Automation.AutomationElement] $Dialog,[IntPtr] $DialogHwnd)
    [RustyAmdNrQaNative]::Require($DialogHwnd,$app.Id)
    $filter=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Edit)
    $edits=$Dialog.FindAll([System.Windows.Automation.TreeScope]::Descendants,$filter)
    $outline=[ordered]@{
        state='not-proved'; controlCount=[Math]::Min($edits.Count,64); genericId1001=0
        writableFilenameCombos=0; writableLabeledEdits=0; writableClassicEdits=0
        typed=$false; closed=$false
    }
    $script:receipt.filePicker=$outline
    if ($edits.Count -gt 64) { throw 'native-filename-scope-unbounded' }
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $candidates=@(
        foreach ($edit in $edits) {
            $current=$edit.Current
            if (-not $current.IsEnabled -or $current.IsOffscreen -or
                -not $current.IsKeyboardFocusable -or $current.IsPassword) { continue }
            if ($current.AutomationId -ceq '1001') { $outline.genericId1001++ }
            if (-not (Test-QualificationWithinDialog $edit $Dialog $walker)) { continue }
            $filenameLabel=Test-QualificationKnownFilenameLabel $edit $Dialog $walker
            $classicEdit=[RustyAmdNrQaNative]::IsFilenameDialogItem(
                $DialogHwnd,[IntPtr]$current.NativeWindowHandle,$app.Id,$false)
            $filenameCombo=$false
            $parent=$walker.GetParent($edit)
            for ($depth=0;$depth -lt 12 -and $null -ne $parent -and -not $parent.Equals($Dialog);$depth++) {
                if ($parent.Current.ControlType -eq [System.Windows.Automation.ControlType]::ComboBox) {
                    # Use only the nearest enclosing ComboBox. Other
                    # editable combos include address/search machinery.
                    $box=$parent.Current
                    if (-not $box.IsOffscreen -and $box.IsEnabled) {
                        $filenameCombo=$box.Name -cin @('File name:','File name') -or
                            (Test-QualificationKnownFilenameLabel $parent $Dialog $walker) -or
                            [RustyAmdNrQaNative]::IsFilenameDialogItem(
                                $DialogHwnd,[IntPtr]$box.NativeWindowHandle,$app.Id,$true)
                    }
                    break
                }
                $parent=$walker.GetParent($parent)
            }
            if (-not ($filenameCombo -or $filenameLabel -or $classicEdit)) { continue }
            $value=$null
            $writable=$edit.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value) -and
                -not $value.Current.IsReadOnly
            if ($writable) {
                if ($filenameCombo) { $outline.writableFilenameCombos++ }
                if ($filenameLabel) { $outline.writableLabeledEdits++ }
                if ($classicEdit) { $outline.writableClassicEdits++ }
            }
            @{Editor=$edit; ValuePattern=$value; Writable=$writable; FilenameCombo=$filenameCombo
                FilenameLabel=$filenameLabel; ClassicEdit=$classicEdit}
        }
    )
    $resolution=Resolve-QualificationFilenameRole $candidates
    $outline.state=$resolution.status
    [RustyAmdNrQaNative]::Require($DialogHwnd,$app.Id)
    return $resolution.candidate
}

function Get-QualificationFilenameLeaf([string] $DialogTitle,[object] $PickerContract) {
    if ($DialogTitle -ceq $PickerContract.reference) { return 'baseline.pfm' }
    if ($DialogTitle -ceq $PickerContract.denoised) { return 'denoised.pfm' }
    if ($DialogTitle -ceq $PickerContract.output) { return 'exclusive-output.pfm' }
    throw 'native-filename-fixture-outside-scope'
}

function Set-QualificationFilename {
    param([string] $Title,[string] $Path,[object] $PickerContract)
    $script:receipt.filePicker=$null
    $leaf=Get-QualificationFilenameLeaf $Title $PickerContract
    if ($Path -cne (Join-Path $scratch $leaf)) { throw 'native-filename-fixture-outside-scope' }
    Assert-QualificationPlain $scratch $true
    if ($leaf -cne 'exclusive-output.pfm' -or (Test-Path -LiteralPath $Path)) {
        Assert-QualificationPlain $Path $false
    }
    $dialog=Wait-QualificationState {
        $found=[RustyAmdNrQaNative]::Dialog($window,$app.Id,$Title)
        if ($found -ne [IntPtr]::Zero) { return $found }
    } 'native-file-dialog-not-witnessed'
    $scope=[System.Windows.Automation.AutomationElement]::FromHandle($dialog)
    if ($null -eq $scope -or $scope.Current.ProcessId -ne $app.Id -or $scope.Current.Name -cne $Title) {
        throw 'native-file-dialog-not-owned'
    }
    try {
        $resolved=Wait-QualificationState {
            param($ownedDialog,$ownedHandle,$exactTitle)
            if ([RustyAmdNrQaNative]::Dialog($window,$app.Id,$exactTitle) -ne $ownedHandle) {
                throw 'native-file-dialog-not-owned'
            }
            Find-QualificationFilenameEditor $ownedDialog $ownedHandle
        } 'native-filename-field-unverified' 8 -QualificationProbeArgs @($scope,$dialog,$Title)
    } catch {
        if ($_.Exception.Message -ceq 'native-filename-field-unverified' -and
            $null -ne $script:receipt.filePicker -and $script:receipt.filePicker.state -ceq 'ambiguous') {
            throw 'native-filename-field-not-unique'
        }
        throw
    }
    $editor=$resolved.Editor
    Focus-QualificationControl $editor $dialog
    if (-not $editor.Current.HasKeyboardFocus) { throw 'uia-focus-not-witnessed' }
    [RustyAmdNrQaNative]::SelectAll($dialog,$app.Id)
    if (-not $editor.Current.HasKeyboardFocus) { throw 'uia-focus-not-witnessed' }
    [RustyAmdNrQaNative]::Type($dialog,$app.Id,$Path)
    $null=Wait-QualificationState {
        param($ownedEditor,$ownedValue,$expectedPath,$ownedHandle)
        [RustyAmdNrQaNative]::Require($ownedHandle,$app.Id)
        $ownedEditor.Current.HasKeyboardFocus -and -not $ownedValue.Current.IsReadOnly -and
            ($ownedValue.Current.Value -ceq $expectedPath)
    } 'native-filename-not-typed' 8 -QualificationProbeArgs @($editor,$resolved.ValuePattern,$Path,$dialog)
    $script:receipt.filePicker.typed=$true
    if (-not $editor.Current.HasKeyboardFocus -or
        [RustyAmdNrQaNative]::Dialog($window,$app.Id,$Title) -ne $dialog) { throw 'native-file-dialog-not-owned' }
    [RustyAmdNrQaNative]::Press($dialog,$app.Id,13)
    # A different foreground HWND is not evidence of native acceptance:
    # overwrite prompts and external focus can both leave this picker alive.
    $null=Wait-QualificationState {
        param($oldOwnedDialog)
        [RustyAmdNrQaNative]::HasClosed($oldOwnedDialog)
    } 'native-file-dialog-did-not-accept' 12 -QualificationProbeArgs @($dialog)
    $script:receipt.filePicker.closed=$true
}
