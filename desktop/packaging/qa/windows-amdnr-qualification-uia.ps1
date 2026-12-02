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
    public static IntPtr Dialog(IntPtr owner, uint pid, string title) {
        var hwnd=GetForegroundWindow();
        if (!Owned(hwnd,pid) || hwnd==owner || GetAncestor(hwnd,3)!=owner) return IntPtr.Zero;
        var name=new StringBuilder(256); var klass=new StringBuilder(32);
        GetWindowText(hwnd,name,name.Capacity); GetClassName(hwnd,klass,klass.Capacity);
        return name.ToString()==title && klass.ToString()=="#32770" ? hwnd : IntPtr.Zero;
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

function Type-QualificationRecipe {
    param([System.Windows.Automation.AutomationElement] $Search)
    Focus-QualificationControl $Search $window
    $pattern=$null
    if (-not $Search.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$pattern) -or
        $pattern.Current.IsReadOnly -or $pattern.Current.Value -cne '') { throw 'native-search-not-fresh-editable' }
    # The exact ASCII recipe is typed as natural physical keys, as in the
    # independently qualified normal Windows harness. Unicode input remains
    # confined to the exact owned COM filename editor.
    foreach ($vk in @(65,77,68,189,78,82,189,83,84,65,71,69)) {
        if (-not $Search.Current.HasKeyboardFocus) { throw 'uia-focus-not-witnessed' }
        [RustyAmdNrQaNative]::Press($window,$app.Id,$vk)
    }
    $null=Wait-QualificationState {
        param($ownedSearchValue)
        [RustyAmdNrQaNative]::Require($window,$app.Id)
        $ownedSearchValue.Current.Value -ceq 'amd-nr-stage'
    } 'recipe-filter-not-typed' 8 -QualificationProbeArgs @($pattern)
}

function Set-QualificationFilename {
    param([string] $Title,[string] $Path)
    $dialog=Wait-QualificationState {
        $found=[RustyAmdNrQaNative]::Dialog($window,$app.Id,$Title)
        if ($found -ne [IntPtr]::Zero) { return $found }
    } 'native-file-dialog-not-witnessed'
    $scope=[System.Windows.Automation.AutomationElement]::FromHandle($dialog)
    if ($null -eq $scope -or $scope.Current.ProcessId -ne $app.Id -or $scope.Current.Name -cne $Title) {
        throw 'native-file-dialog-not-owned'
    }
    $condition=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Edit)
    $candidates=@(
        foreach ($candidate in $scope.FindAll([System.Windows.Automation.TreeScope]::Descendants,$condition)) {
            if (-not $candidate.Current.IsEnabled -or $candidate.Current.IsOffscreen) { continue }
            $proper=$candidate.Current.AutomationId -ceq '1001' -or $candidate.Current.Name -in @('File name:','File name')
            if (-not $proper) {
                $parent=[System.Windows.Automation.TreeWalker]::RawViewWalker.GetParent($candidate)
                $proper=$null -ne $parent -and $parent.Current.ControlType -eq [System.Windows.Automation.ControlType]::ComboBox -and
                    $parent.Current.Name -in @('File name:','File name')
            }
            if ($proper) { $candidate }
        }
    )
    if ($candidates.Count -ne 1) { throw 'native-filename-field-not-unique' }
    Focus-QualificationControl $candidates[0] $dialog
    [RustyAmdNrQaNative]::SelectAll($dialog,$app.Id)
    [RustyAmdNrQaNative]::Type($dialog,$app.Id,$Path)
    $null=Wait-QualificationState {
        [RustyAmdNrQaNative]::Require($dialog,$app.Id)
        (Get-QualificationValue $candidates[0]) -ceq $Path
    } 'native-filename-not-typed' 8
    [RustyAmdNrQaNative]::Press($dialog,$app.Id,13)
    $null=Wait-QualificationState {
        [RustyAmdNrQaNative]::Dialog($window,$app.Id,$Title) -eq [IntPtr]::Zero
    } 'native-file-dialog-did-not-accept' 12
}
