# Sourced only by the dedicated QA process. Sends native keyboard events to
# the one witnessed installed app or one of its three exact owned dialogs.
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -AssemblyName WindowsBase
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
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
    [StructLayout(LayoutKind.Sequential)] struct Rect { public int left, top, right, bottom; }
    [StructLayout(LayoutKind.Sequential)] struct ComboInfo {
        public uint size; public Rect item, button; public uint buttonState;
        public IntPtr combo, edit, list;
    }
    [DllImport("user32.dll")] static extern bool IsChild(IntPtr parent, IntPtr child);
    [DllImport("user32.dll")] static extern bool GetComboBoxInfo(IntPtr combo, ref ComboInfo info);
    [DllImport("user32.dll")] static extern IntPtr GetDlgItem(IntPtr dialog, int id);
    [DllImport("user32.dll")] static extern int GetDlgCtrlID(IntPtr child);
    [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr hwnd);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
    [DllImport("user32.dll")] static extern IntPtr GetAncestor(IntPtr hwnd, uint flags);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] static extern int GetClassName(IntPtr h, StringBuilder s, int n);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)]
    static extern IntPtr SendMessageTimeout(IntPtr hwnd, uint message, UIntPtr wParam, StringBuilder text,
        uint flags, uint timeoutMs, out UIntPtr result);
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
    // No unrelated window names, PID values, class names or handles escape.
    public static string ForegroundScope(IntPtr hwnd, uint pid) {
        if (!Owned(hwnd,pid)) return "owned-main-unavailable";
        var foreground=GetForegroundWindow();
        if (foreground==hwnd) return "owned-main";
        if (foreground==IntPtr.Zero) return "no-foreground";
        uint current;
        if (GetWindowThreadProcessId(foreground,out current)==0) return "unknown";
        return current==pid ? "another-owned-window" : "different-process";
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
    static bool InDialogThread(IntPtr dialog, IntPtr child, uint pid) {
        if (!Owned(dialog,pid) || !Owned(child,pid) || !IsChild(dialog,child)) return false;
        uint dialogPid, childPid;
        var thread=GetWindowThreadProcessId(dialog,out dialogPid);
        return thread!=0 && thread==GetWindowThreadProcessId(child,out childPid) &&
            dialogPid==pid && childPid==pid;
    }
    static string ClassOf(IntPtr hwnd) {
        var name=new StringBuilder(32);
        GetClassName(hwnd,name,name.Capacity);
        return name.ToString();
    }
    public static bool IsFilenameDialogItem(IntPtr dialog, IntPtr child, uint pid, bool combo) {
        if (child==IntPtr.Zero || !InDialogThread(dialog,child,pid)) return false;
        // Legacy WinSDK dlgs.h roles. GetDlgItem requires the actual parent
        // of the control; a modern Common Item Dialog can nest containers.
        var parent=GetAncestor(child,1); // GA_PARENT, not the owner of a popup
        if (parent!=dialog && !InDialogThread(dialog,parent,pid)) return false;
        if (GetDlgItem(parent,combo ? 0x047c : 0x0480)!=child) return false;
        if (parent!=dialog) {
            // Child IDs are local to their parent, not global to the dialog.
            // Require the SDK pairing with stc3 in a nested container too.
            var label=GetDlgItem(parent,0x0442);
            if (!InDialogThread(dialog,label,pid) || ClassOf(label)!="Static") return false;
            var labelText=new StringBuilder(32);
            uint WmGetText=0x000d, responseFlags=0x23; // BLOCK | ABORTIFHUNG | ERRORONEXIT
            UIntPtr chars;
            // GetWindowText only reads captions across processes. Query
            // this exact owned static label with a bounded WM_GETTEXT.
            if (SendMessageTimeout(label,WmGetText,(UIntPtr)labelText.Capacity,labelText,responseFlags,100,out chars)==IntPtr.Zero ||
                chars.ToUInt64()==0 || chars.ToUInt64()>=(ulong)(labelText.Capacity-1)) return false;
            var known=labelText.ToString().Replace("&","");
            if (known!="File name" && known!="File name:") return false;
        }
        var name=ClassOf(child);
        return combo ? name=="ComboBox" || name=="ComboBoxEx32" : name=="Edit";
    }
    public static bool IsFilenameComboEdit(IntPtr dialog, IntPtr edit, uint pid) {
        if (edit==IntPtr.Zero || !InDialogThread(dialog,edit,pid) || ClassOf(edit)!="Edit") return false;
        // The edit inside cmb13 often has a generic ID. Accept it only when
        // GetComboBoxInfo identifies it as the actual item of that named role.
        var combo=GetAncestor(edit,1);
        if (!InDialogThread(dialog,combo,pid)) return false;
        var parent=GetAncestor(combo,1);
        if (!IsFilenameDialogItem(dialog,combo,pid,true) &&
            !(IsFilenameDialogItem(dialog,parent,pid,true) && ClassOf(parent)=="ComboBoxEx32")) {
            return false;
        }
        if (ClassOf(combo)!="ComboBox" && ClassOf(combo)!="ComboBoxEx32") return false;
        var info=new ComboInfo {size=(uint)Marshal.SizeOf(typeof(ComboInfo))};
        return GetComboBoxInfo(combo,ref info) && info.edit==edit;
    }

    // Failure-only observation: fixed buckets never expose a HWND, raw class,
    // control ID, caption, process/thread ID, or an editor's value.
    static string PickerClass(IntPtr hwnd) {
        switch (ClassOf(hwnd)) {
            case "Edit": return "edit";
            case "ComboBox": return "combo";
            case "ComboBoxEx32": return "combo-ex";
            case "Static": return "static";
            case "Button": return "button";
            case "#32770": return "dialog";
            default: return "other";
        }
    }
    static string PickerControlId(int id) {
        switch (id) {
            case 0x047c: return "filename-combo";
            case 0x0480: return "classic-edit";
            case 1001: return "generic-edit";
            case 0x0442: return "filename-label";
            case 0x047d: return "filetype-combo";
            case 1: return "ok";
            case 2: return "cancel";
            case 0: return "zero";
            default: return "other";
        }
    }
    static bool PickerOwnedParent(IntPtr dialog, IntPtr parent, uint pid) {
        return parent==dialog || InDialogThread(dialog,parent,pid);
    }
    static bool PickerExactItem(IntPtr dialog, IntPtr parent, IntPtr item, uint pid, int id) {
        return InDialogThread(dialog,item,pid) && PickerOwnedParent(dialog,parent,pid) &&
            GetDlgItem(parent,id)==item;
    }
    static string PickerPairedLabel(IntPtr dialog, IntPtr parent, uint pid) {
        if (GetForegroundWindow()!=dialog || !PickerOwnedParent(dialog,parent,pid)) return "unverified";
        var label=GetDlgItem(parent,0x0442);
        if (label==IntPtr.Zero) return "absent";
        if (!InDialogThread(dialog,label,pid) || ClassOf(label)!="Static") return "unverified";
        var labelText=new StringBuilder(32);
        UIntPtr chars;
        // Read only this exact owned SDK static label, never any edit value.
        if (SendMessageTimeout(label,0x000d,(UIntPtr)labelText.Capacity,labelText,0x23,100,out chars)==IntPtr.Zero ||
            chars.ToUInt64()==0 || chars.ToUInt64()>=(ulong)(labelText.Capacity-1)) return "unavailable";
        var name=labelText.ToString().Replace("&","");
        if (name=="PFM filename" || name=="PFM filename:") return "pfm";
        if (name=="File name" || name=="File name:") return "stock";
        return "other";
    }
    static Dictionary<string,object> PickerNativeOutline(string status) {
        return new Dictionary<string,object> {
            {"status",status},{"windowClass","unread"},{"parentClass","unread"},{"controlId","unread"},
            {"classicItem",false},{"comboItem",false},{"comboEditor",false},
            {"comboParentItem",false},{"comboExParentItem",false},{"pairedLabel","unread"}
        };
    }
    public static Dictionary<string,object> ObserveFilenameControl(IntPtr dialog, IntPtr child, uint pid) {
        if (child==IntPtr.Zero) return PickerNativeOutline("no-handle");
        if (GetForegroundWindow()!=dialog || !InDialogThread(dialog,child,pid))
            return PickerNativeOutline("not-current-owned-child");
        var result=PickerNativeOutline("owned-dialog-child");
        var parent=GetAncestor(child,1);
        if (!PickerOwnedParent(dialog,parent,pid)) return PickerNativeOutline("unverified-parent");
        var childClass=PickerClass(child);
        var parentClass=PickerClass(parent);
        result["windowClass"]=childClass;
        result["parentClass"]=parentClass;
        result["controlId"]=PickerControlId(GetDlgCtrlID(child));
        var classic=childClass=="edit" && PickerExactItem(dialog,parent,child,pid,0x0480);
        var combo=(childClass=="combo" || childClass=="combo-ex") &&
            PickerExactItem(dialog,parent,child,pid,0x047c);
        var comboEditor=false;
        var comboParent=false;
        var comboExParent=false;
        IntPtr grandparent=IntPtr.Zero, greatGrandparent=IntPtr.Zero;
        if (childClass=="edit" && InDialogThread(dialog,parent,pid) &&
            (parentClass=="combo" || parentClass=="combo-ex")) {
            var info=new ComboInfo {size=(uint)Marshal.SizeOf(typeof(ComboInfo))};
            comboEditor=GetComboBoxInfo(parent,ref info) && info.edit==child;
            if (comboEditor) {
                grandparent=GetAncestor(parent,1);
                comboParent=PickerExactItem(dialog,grandparent,parent,pid,0x047c);
                if (InDialogThread(dialog,grandparent,pid) && PickerClass(grandparent)=="combo-ex") {
                    greatGrandparent=GetAncestor(grandparent,1);
                    comboExParent=PickerExactItem(dialog,greatGrandparent,grandparent,pid,0x047c);
                }
            }
        }
        result["classicItem"]=classic;
        result["comboItem"]=combo;
        result["comboEditor"]=comboEditor;
        result["comboParentItem"]=comboParent;
        result["comboExParentItem"]=comboExParent;
        var anchors=(classic?1:0)+(combo?1:0)+(comboParent?1:0)+(comboExParent?1:0);
        if (anchors==1) result["pairedLabel"]=PickerPairedLabel(dialog,
            classic||combo ? parent : comboParent ? grandparent : greatGrandparent,pid);
        else result["pairedLabel"]=anchors==0 ? "no-anchor" : "ambiguous";
        if (GetForegroundWindow()!=dialog || !InDialogThread(dialog,child,pid))
            return PickerNativeOutline("not-current-owned-child");
        return result;
    }

    // QA-only alternative for the observed Common Item Dialog provider that
    // publishes its native controls as generic UIA Panes. The documented
    // ComboBoxEx messages identify the real child controls, not a UIA guess.
    [DllImport("user32.dll")] static extern IntPtr GetWindow(IntPtr hwnd, uint command);
    [DllImport("user32.dll")] static extern bool IsWindowEnabled(IntPtr hwnd);
    [DllImport("user32.dll", EntryPoint="GetWindowLongW")] static extern int PickerStyle(IntPtr hwnd, int index);
    [DllImport("user32.dll", CharSet=CharSet.Unicode, EntryPoint="SendMessageTimeoutW")]
    static extern IntPtr PickerMessage(IntPtr hwnd, uint message, UIntPtr wParam, IntPtr lParam,
        uint flags, uint timeoutMs, out UIntPtr result);
    [DllImport("user32.dll", CharSet=CharSet.Unicode, EntryPoint="SendMessageTimeoutW")]
    static extern IntPtr PickerSetText(IntPtr hwnd, uint message, UIntPtr wParam, string text,
        uint flags, uint timeoutMs, out UIntPtr result);

    static bool PickerCurrent(IntPtr owner, IntPtr dialog, uint pid, string title) {
        if (owner==IntPtr.Zero || dialog==IntPtr.Zero || pid==0) return false;
        uint ownerPid, dialogPid;
        // The product creates the COM picker on a blocking STA worker, not
        // necessarily the main window's thread. Both threads must belong to
        // the exact same app PID; the child controls match the dialog thread.
        return GetWindowThreadProcessId(owner,out ownerPid)!=0 &&
            GetWindowThreadProcessId(dialog,out dialogPid)!=0 &&
            ownerPid==pid && dialogPid==pid && Owned(owner,pid) &&
            Dialog(owner,pid,title)==dialog;
    }
    static bool PickerDirect(IntPtr dialog, IntPtr parent, IntPtr child, uint pid, string name) {
        return child!=IntPtr.Zero && InDialogThread(dialog,child,pid) &&
            GetAncestor(child,1)==parent && IsWindowEnabled(child) && ClassOf(child)==name;
    }
    // Enumerate actual siblings, not all descendant HWNDs. GetDlgItem alone
    // is insufficient when a parent has duplicate child IDs.
    static IntPtr PickerUniqueItem(IntPtr dialog, uint pid, int id, string name) {
        IntPtr found=IntPtr.Zero;
        int count=0;
        for (var child=GetWindow(dialog,5); child!=IntPtr.Zero; child=GetWindow(child,2)) {
            if (++count>64 || GetAncestor(child,1)!=dialog) return IntPtr.Zero;
            if (GetDlgCtrlID(child)!=id) continue;
            if (found!=IntPtr.Zero || !PickerDirect(dialog,dialog,child,pid,name)) return IntPtr.Zero;
            found=child;
        }
        return found!=IntPtr.Zero && GetDlgItem(dialog,id)==found ? found : IntPtr.Zero;
    }
    static string PickerReadText(IntPtr child, int capacity) {
        var value=new StringBuilder(capacity);
        UIntPtr length;
        if (SendMessageTimeout(child,0x000d,(UIntPtr)capacity,value,0x23,100,out length)==IntPtr.Zero ||
            length.ToUInt64()>=(ulong)(capacity-1) || (ulong)value.Length!=length.ToUInt64()) return null;
        return value.ToString();
    }
    static IntPtr PickerReturnedControl(IntPtr comboEx, uint message) {
        UIntPtr result;
        if (PickerMessage(comboEx,message,UIntPtr.Zero,IntPtr.Zero,0x23,100,out result)==IntPtr.Zero) return IntPtr.Zero;
        // LRESULT is pointer-sized; preserve its bits on both architectures.
        return IntPtr.Size==8 ? new IntPtr(unchecked((long)result.ToUInt64())) :
            new IntPtr(unchecked((int)result.ToUInt32()));
    }
    public static bool PickerSameProof(IntPtr[] current, IntPtr[] previous) {
        if (current==null || previous==null || current.Length!=7 || previous.Length!=7) return false;
        for (int i=0; i<7; ++i) {
            if (current[i]==IntPtr.Zero || current[i]!=previous[i]) return false;
            for (int j=0; j<i; ++j) if (i<5 && current[i]==current[j]) return false;
        }
        return true;
    }
    public static bool PickerEditStyleAllowed(int style, bool save) {
        // WS_CHILD must be present, ES_PASSWORD never; Open must be writable.
        return (style & 0x40000000)!=0 && (style & 0x20)==0 && (save || (style & 0x800)==0);
    }
    public static IntPtr[] ResolveCanonicalPicker(IntPtr owner, IntPtr dialog, uint pid, string title, bool save) {
        if (!PickerCurrent(owner,dialog,pid,title)) return null;
        var outer=PickerUniqueItem(dialog,pid,0x047c,"ComboBoxEx32");
        var label=PickerUniqueItem(dialog,pid,0x0442,"Static");
        var button=PickerUniqueItem(dialog,pid,1,"Button");
        if (outer==IntPtr.Zero || label==IntPtr.Zero || button==IntPtr.Zero) return null;
        var caption=PickerReadText(label,32);
        var action=PickerReadText(button,32);
        if (caption==null || action==null) return null;
        caption=caption.Replace("&","");
        if ((caption!="PFM filename:" && caption!="PFM filename") ||
            action!=(save ? "Save new PFM" : "Open selected PFM")) return null;
        // CBEM_GETCOMBOCONTROL / CBEM_GETEDITCONTROL (WinSDK CommCtrl.h).
        // Both messages are read-only with zero parameters and a bounded wait.
        var combo=PickerReturnedControl(outer,0x0406);
        var edit=PickerReturnedControl(outer,0x0407);
        if (!PickerDirect(dialog,outer,combo,pid,"ComboBox") ||
            !PickerDirect(dialog,combo,edit,pid,"Edit") ||
            !PickerEditStyleAllowed(PickerStyle(edit,-16),save) ||
            !PickerCurrent(owner,dialog,pid,title)) return null;
        uint actualPid, ownerPid;
        uint thread=GetWindowThreadProcessId(dialog,out actualPid);
        uint ownerThread=GetWindowThreadProcessId(owner,out ownerPid);
        if (thread==0 || ownerThread==0 || actualPid!=pid || ownerPid!=pid ||
            !PickerCurrent(owner,dialog,pid,title)) return null;
        var proof=new [] {outer,label,button,combo,edit,new IntPtr((long)thread),new IntPtr((long)ownerThread)};
        return PickerSameProof(proof,proof) ? proof : null;
    }
    static bool PickerStillCanonical(IntPtr owner, IntPtr dialog, uint pid, string title, bool save, IntPtr[] proof) {
        return PickerSameProof(ResolveCanonicalPicker(owner,dialog,pid,title,save),proof);
    }
    public static string ReadCanonicalPicker(IntPtr owner, IntPtr dialog, uint pid, string title, bool save, IntPtr[] proof) {
        if (!PickerStillCanonical(owner,dialog,pid,title,save,proof)) return null;
        var value=PickerReadText(proof[4],232);
        return value!=null && PickerStillCanonical(owner,dialog,pid,title,save,proof) ? value : null;
    }
    public static bool SetCanonicalPicker(IntPtr owner, IntPtr dialog, uint pid, string title, IntPtr[] proof, string path) {
        // Caller already admitted the exact hashed synthetic fixture. This
        // alternate path never edits Save, and cannot target arbitrary HWNDs.
        if (String.IsNullOrEmpty(path) || path.Length>230 || path.IndexOfAny(new [] {'\r','\n','\0'})>=0 ||
            !PickerStillCanonical(owner,dialog,pid,title,false,proof)) return false;
        UIntPtr result;
        return PickerSetText(proof[4],0x000c,UIntPtr.Zero,path,0x23,100,out result)!=IntPtr.Zero &&
            result.ToUInt64()!=0 && ReadCanonicalPicker(owner,dialog,pid,title,false,proof)==path;
    }
    public static int InvokeCanonicalPicker(IntPtr owner, IntPtr dialog, uint pid, string title, bool save,
        IntPtr[] proof, string expectedPath, string expectedLeaf) {
        var value=ReadCanonicalPicker(owner,dialog,pid,title,save,proof);
        if (value==null || (value!=expectedPath && (!save || value!=expectedLeaf)) ||
            !PickerStillCanonical(owner,dialog,pid,title,save,proof)) return 0;
        UIntPtr ignored;
        // BM_CLICK only on the unique, freshly re-proved exact named IDOK.
        // No focus/activation recovery, keyboard input, or clipboard fallback.
        // A successful click can destroy the receiving HWND, making
        // ERRORONEXIT report zero. A timeout may also leave delivery
        // uncertain. Never resend. Caller requires the exact old HWND to
        // disappear AND the expected owned transition before proceeding.
        return PickerMessage(proof[2],0x00f5,UIntPtr.Zero,IntPtr.Zero,0x23,100,out ignored)!=IntPtr.Zero ? 1 : 2;
    }

    public static bool PickerTransitionAccepted(int disposition, bool oldClosed, bool sameOwner, bool expectedNext) {
        return (disposition==1 || disposition==2) && oldClosed && sameOwner && expectedNext;
    }
    public static bool ObserveCanonicalPickerTransition(IntPtr owner, IntPtr opened, uint pid,
        IntPtr[] proof, string nextTitle, int disposition) {
        if (disposition!=1 && disposition!=2 || !PickerSameProof(proof,proof) ||
            owner==IntPtr.Zero || opened==IntPtr.Zero || !Owned(owner,pid) || !HasClosed(opened)) return false;
        uint ownerPid;
        var ownerThread=GetWindowThreadProcessId(owner,out ownerPid);
        bool sameOwner=ownerPid==pid && ownerThread!=0 && new IntPtr((long)ownerThread)==proof[6];
        if (!sameOwner) return false;
        if (String.IsNullOrEmpty(nextTitle))
            return PickerTransitionAccepted(disposition,HasClosed(opened),sameOwner,GetForegroundWindow()==owner);
        var next=Dialog(owner,pid,nextTitle);
        if (next==IntPtr.Zero || next==opened) return false;
        uint nextPid;
        var nextThread=GetWindowThreadProcessId(next,out nextPid);
        bool expected=nextPid==pid && nextThread!=0 && new IntPtr((long)nextThread)==proof[5] &&
            Dialog(owner,pid,nextTitle)==next;
        return PickerTransitionAccepted(disposition,HasClosed(opened),sameOwner,expected);
    }

    // Save alone needs the displayed filename, not a writable editor. The
    // observed Save provider exposes a labeled UIA Pane with a real native
    // ComboBox (ID zero), rather than the Open dialog's SDK ComboBoxEx.
    // WM_GETTEXT on ComboBox is documented to read its edit/static portion.
    const string NamedSaveTitle="Save as a new RGB PFM (no overwrite)";
    static bool NamedSaveCombo(IntPtr dialog, IntPtr combo, uint pid) {
        if (!InDialogThread(dialog,combo,pid) || !IsWindowEnabled(combo) ||
            ClassOf(combo)!="ComboBox" || GetDlgCtrlID(combo)!=0 ||
            (PickerStyle(combo,-16)&0x40000000)==0) return false;
        var parent=GetAncestor(combo,1);
        // The observed native ComboBox is nested, not a direct IDOK sibling.
        if (parent==dialog) return false;
        for (int depth=0; depth<15 && parent!=IntPtr.Zero; ++depth) {
            if (parent==dialog) return true;
            if (!InDialogThread(dialog,parent,pid)) return false;
            var next=GetAncestor(parent,1);
            if (next==parent) return false;
            parent=next;
        }
        return false;
    }
    public static bool PickerSameNamedSaveProof(IntPtr[] current, IntPtr[] previous) {
        if (current==null || previous==null || current.Length!=4 || previous.Length!=4 ||
            current[0]==current[1]) return false;
        for (int i=0; i<4; ++i)
            if (current[i]==IntPtr.Zero || current[i]!=previous[i]) return false;
        return true;
    }
    public static IntPtr[] ResolveNamedSavePicker(IntPtr owner, IntPtr dialog, uint pid,
        string title, IntPtr combo) {
        if (title!=NamedSaveTitle || combo==IntPtr.Zero || !PickerCurrent(owner,dialog,pid,title) ||
            !NamedSaveCombo(dialog,combo,pid)) return null;
        var button=PickerUniqueItem(dialog,pid,1,"Button");
        if (button==IntPtr.Zero || PickerReadText(button,32)!="Save new PFM" ||
            !PickerCurrent(owner,dialog,pid,title) || !NamedSaveCombo(dialog,combo,pid)) return null;
        uint actualPid, ownerPid;
        uint thread=GetWindowThreadProcessId(dialog,out actualPid);
        uint ownerThread=GetWindowThreadProcessId(owner,out ownerPid);
        if (thread==0 || ownerThread==0 || actualPid!=pid || ownerPid!=pid ||
            !PickerCurrent(owner,dialog,pid,title)) return null;
        var proof=new [] {combo,button,new IntPtr((long)thread),new IntPtr((long)ownerThread)};
        return PickerSameNamedSaveProof(proof,proof) ? proof : null;
    }
    static bool StillNamedSave(IntPtr owner, IntPtr dialog, uint pid, string title, IntPtr[] proof) {
        return PickerSameNamedSaveProof(proof,proof) &&
            PickerSameNamedSaveProof(ResolveNamedSavePicker(owner,dialog,pid,title,proof[0]),proof);
    }
    public static bool NamedSaveValueEquals(string value, string expectedLeaf, string expectedPath) {
        return !String.IsNullOrEmpty(value) && !String.IsNullOrEmpty(expectedLeaf) &&
            !String.IsNullOrEmpty(expectedPath) && (value==expectedLeaf || value==expectedPath);
    }
    // The combo itself and its SDK-identified editor are different native
    // controls. Never use a generic descendant or conflicting combo text.
    static IntPtr NamedSaveEdit(IntPtr dialog, IntPtr combo, uint pid) {
        if (!NamedSaveCombo(dialog,combo,pid)) return IntPtr.Zero;
        var info=new ComboInfo {size=(uint)Marshal.SizeOf(typeof(ComboInfo))};
        if (!GetComboBoxInfo(combo,ref info) || info.combo!=combo ||
            !PickerDirect(dialog,combo,info.edit,pid,"Edit") ||
            !PickerEditStyleAllowed(PickerStyle(info.edit,-16),true)) return IntPtr.Zero;
        return info.edit;
    }
    static string NamedSaveRead(IntPtr hwnd, string leaf, string path) {
        var value=new StringBuilder(232);
        UIntPtr length;
        if (SendMessageTimeout(hwnd,0x000d,(UIntPtr)232,value,0x23,100,out length)==IntPtr.Zero)
            return "unavailable";
        if (length.ToUInt64()>=231 || (ulong)value.Length!=length.ToUInt64()) return "invalid";
        if (value.Length==0) return "empty";
        var actual=value.ToString();
        return NamedSaveValueEquals(actual,leaf,path) ? "match" : NamedSaveConflictDisposition(actual,leaf,path);
    }
    // A bounded diagnostic only. None of these values admits a Save, and no
    // provider text, filename, path, or hash of provider text is retained.
    public static string NamedSaveConflictDisposition(string actual, string leaf, string path) {
        if (String.IsNullOrEmpty(actual) || String.IsNullOrEmpty(leaf) || String.IsNullOrEmpty(path))
            return "conflict";
        if (leaf.EndsWith(".pfm",StringComparison.Ordinal) && path.EndsWith(".pfm",StringComparison.Ordinal)) {
            if (actual==leaf.Substring(0,leaf.Length-4)) return "conflict-leaf-stem";
            if (actual==path.Substring(0,path.Length-4)) return "conflict-path-stem";
            if (actual==leaf+".pfm" || actual==path+".pfm") return "conflict-duplicate-extension";
        }
        if (actual=="PFM filename:" || actual=="PFM filename") return "conflict-label";
        if (actual!=leaf && actual!=path &&
            (String.Equals(actual,leaf,StringComparison.OrdinalIgnoreCase) ||
             String.Equals(actual,path,StringComparison.OrdinalIgnoreCase))) return "conflict-case";
        if (actual=="\""+leaf+"\"" || actual=="\""+path+"\"") return "conflict-quoted";
        return "conflict";
    }
    public static bool IsNamedSaveConflict(string read) {
        return read!=null && (read=="conflict" || read.StartsWith("conflict-",StringComparison.Ordinal));
    }
    public static bool IsNamedSaveReadMatch(string disposition) {
        return disposition=="combo-match" || disposition=="edit-match";
    }
    public static bool CanReadNamedSaveEdit(string comboRead) {
        return comboRead=="empty" || comboRead=="unavailable";
    }
    public static string NamedSaveDefaultDisposition(IntPtr owner, IntPtr dialog, uint pid, string title,
        IntPtr[] proof, string expectedLeaf, string expectedPath) {
        if (!StillNamedSave(owner,dialog,pid,title,proof)) return "ownership-unverified";
        var read=NamedSaveRead(proof[0],expectedLeaf,expectedPath);
        if (!StillNamedSave(owner,dialog,pid,title,proof)) return "ownership-unverified";
        if (!CanReadNamedSaveEdit(read)) return "combo-"+read;
        var edit=NamedSaveEdit(dialog,proof[0],pid);
        if (edit==IntPtr.Zero) return "combo-"+read+"-edit-unverified";
        if (!StillNamedSave(owner,dialog,pid,title,proof) ||
            NamedSaveEdit(dialog,proof[0],pid)!=edit) return "ownership-unverified";
        var editRead=NamedSaveRead(edit,expectedLeaf,expectedPath);
        if (!StillNamedSave(owner,dialog,pid,title,proof) ||
            NamedSaveEdit(dialog,proof[0],pid)!=edit ||
            !StillNamedSave(owner,dialog,pid,title,proof)) return "ownership-unverified";
        // A fresh nonempty conflicting or malformed combo value vetoes the
        // editor read even if the edit independently matches.
        var recheck=NamedSaveRead(proof[0],expectedLeaf,expectedPath);
        if (!StillNamedSave(owner,dialog,pid,title,proof) ||
            NamedSaveEdit(dialog,proof[0],pid)!=edit ||
            !StillNamedSave(owner,dialog,pid,title,proof)) return "ownership-unverified";
        if (IsNamedSaveConflict(recheck) || recheck=="invalid") return "combo-"+recheck;
        if (editRead!="match") return "edit-"+editRead;
        var finalRead=NamedSaveRead(edit,expectedLeaf,expectedPath);
        if (!StillNamedSave(owner,dialog,pid,title,proof) ||
            NamedSaveEdit(dialog,proof[0],pid)!=edit ||
            !StillNamedSave(owner,dialog,pid,title,proof)) return "ownership-unverified";
        return "edit-"+finalRead;
    }
    public static bool NamedSaveDefaultMatches(IntPtr owner, IntPtr dialog, uint pid, string title,
        IntPtr[] proof, string expectedLeaf, string expectedPath) {
        return IsNamedSaveReadMatch(NamedSaveDefaultDisposition(owner,dialog,pid,title,proof,expectedLeaf,expectedPath));
    }
    const string NamedSavePfmTypeText="RGB Portable Float Map (*.pfm)";
    const string NamedSaveStemWithPfmType="combo-stem-pfm-type-match";
    public static bool NamedSavePfmTypeSelectionMatches(ulong count, ulong selection, string text) {
        return count==1 && selection==0 && text==NamedSavePfmTypeText;
    }
    // The reason is always a bounded diagnostic, never provider text, HWNDs,
    // styles, message results, or raw selection contents.
    static bool NamedSaveTypeMember(IntPtr dialog, IntPtr kind, uint pid, IntPtr[] proof, out string reason) {
        reason="member-proof-unverified";
        if (!PickerSameNamedSaveProof(proof,proof) || kind==proof[0] || kind==proof[1]) return false;
        reason="member-thread-unverified";
        if (!InDialogThread(dialog,kind,pid)) return false;
        reason="member-disabled";
        if (!IsWindowEnabled(kind)) return false;
        reason="member-class-unverified";
        if (ClassOf(kind)!="ComboBox") return false;
        var style=PickerStyle(kind,-16);
        // Only a child drop-down list: an arbitrary editable type label is not a selection.
        reason="member-style-unverified";
        return (style&0x40000000)!=0 && (style&3)==3;
    }
    static bool ReadNamedSavePfmType(IntPtr owner, IntPtr dialog, uint pid, string title, IntPtr[] proof, IntPtr kind,
        out string reason) {
        reason="dialog-unverified";
        if (!StillNamedSave(owner,dialog,pid,title,proof) || !NamedSaveTypeMember(dialog,kind,pid,proof,out reason)) return false;
        UIntPtr count, selection, freshCount, freshSelection;
        // CB_GETCOUNT / CB_GETCURSEL are read-only, bounded, and pointer-free.
        reason="count-query-unavailable";
        if (PickerMessage(kind,0x0146,UIntPtr.Zero,IntPtr.Zero,0x23,100,out count)==IntPtr.Zero) return false;
        reason="selection-query-unavailable";
        if (PickerMessage(kind,0x0147,UIntPtr.Zero,IntPtr.Zero,0x23,100,out selection)==IntPtr.Zero) return false;
        reason="count-not-singleton";
        if (count.ToUInt64()!=1) return false;
        reason="selection-not-first";
        if (selection.ToUInt64()!=0) return false;
        var value=PickerReadText(kind,96);
        reason="fresh-count-query-unavailable";
        if (PickerMessage(kind,0x0146,UIntPtr.Zero,IntPtr.Zero,0x23,100,out freshCount)==IntPtr.Zero) return false;
        reason="fresh-selection-query-unavailable";
        if (PickerMessage(kind,0x0147,UIntPtr.Zero,IntPtr.Zero,0x23,100,out freshSelection)==IntPtr.Zero) return false;
        if (!NamedSavePfmTypeSelectionMatches(freshCount.ToUInt64(),freshSelection.ToUInt64(),value)) {
            reason=freshCount.ToUInt64()!=1 ? "fresh-count-not-singleton" :
                freshSelection.ToUInt64()!=0 ? "fresh-selection-not-first" :
                value==null ? "display-unavailable" : "display-mismatch";
            return false;
        }
        reason="fresh-dialog-unverified";
        if (!StillNamedSave(owner,dialog,pid,title,proof) || !NamedSaveTypeMember(dialog,kind,pid,proof,out reason)) return false;
        reason="exact-pfm-selection";
        return true;
    }
    public static bool IsNamedSaveQualifiedMatch(string disposition, IntPtr typeCombo) {
        return typeCombo==IntPtr.Zero ? IsNamedSaveReadMatch(disposition) : disposition==NamedSaveStemWithPfmType;
    }
    public static string NamedSaveQualifiedDisposition(IntPtr owner, IntPtr dialog, uint pid, string title,
        IntPtr[] proof, string expectedLeaf, string expectedPath, IntPtr typeCombo) {
        string unusedReason;
        return NamedSaveQualifiedDisposition(owner,dialog,pid,title,proof,expectedLeaf,expectedPath,typeCombo,out unusedReason);
    }
    public static string NamedSaveQualifiedDisposition(IntPtr owner, IntPtr dialog, uint pid, string title,
        IntPtr[] proof, string expectedLeaf, string expectedPath, IntPtr typeCombo, out string reason) {
        var shown=NamedSaveDefaultDisposition(owner,dialog,pid,title,proof,expectedLeaf,expectedPath);
        reason="type-not-requested";
        if (typeCombo==IntPtr.Zero) return shown;
        reason="native-filename-stem-unverified";
        if (shown!="combo-conflict-leaf-stem") return shown;
        // Only this exact synthetic Mix fixture may use the observed stock stem
        // presentation, and only with separately observed singleton PFM selection.
        // Product config uses the matching .pfm filter and default extension.
        reason="fixture-leaf-unverified";
        if (expectedLeaf!="rusty-mix-output.pfm") return "combo-stem-pfm-type-unverified";
        if (!ReadNamedSavePfmType(owner,dialog,pid,title,proof,typeCombo,out reason)) {
            reason="first-"+reason;
            return "combo-stem-pfm-type-unverified";
        }
        var fresh=NamedSaveRead(proof[0],expectedLeaf,expectedPath);
        reason="fresh-filename-stem-unverified";
        if (fresh!="conflict-leaf-stem") return "combo-stem-pfm-type-unverified";
        if (!ReadNamedSavePfmType(owner,dialog,pid,title,proof,typeCombo,out reason)) {
            reason="second-"+reason;
            return "combo-stem-pfm-type-unverified";
        }
        return NamedSaveStemWithPfmType;
    }
    public static int InvokeNamedSavePicker(IntPtr owner, IntPtr dialog, uint pid, string title,
        IntPtr[] proof, string expectedLeaf, string expectedPath) {
        return InvokeNamedSavePicker(owner,dialog,pid,title,proof,expectedLeaf,expectedPath,IntPtr.Zero);
    }
    public static int InvokeNamedSavePicker(IntPtr owner, IntPtr dialog, uint pid, string title,
        IntPtr[] proof, string expectedLeaf, string expectedPath, IntPtr typeCombo) {
        if (!IsNamedSaveQualifiedMatch(NamedSaveQualifiedDisposition(owner,dialog,pid,title,proof,expectedLeaf,expectedPath,typeCombo),typeCombo) ||
            !StillNamedSave(owner,dialog,pid,title,proof)) return 0;
        UIntPtr ignored;
        // One exact IDOK request. No filename write, focus change or retry.
        // The same failure/uncertainty rules as the Open alternate apply.
        return PickerMessage(proof[1],0x00f5,UIntPtr.Zero,IntPtr.Zero,0x23,100,out ignored)!=IntPtr.Zero ? 1 : 2;
    }
    public static bool ObserveNamedSavePickerTransition(IntPtr owner, IntPtr opened, uint pid,
        IntPtr[] proof, int disposition) {
        if ((disposition!=1 && disposition!=2) || !PickerSameNamedSaveProof(proof,proof) ||
            owner==IntPtr.Zero || opened==IntPtr.Zero || !Owned(owner,pid) || !HasClosed(opened)) return false;
        uint ownerPid;
        var ownerThread=GetWindowThreadProcessId(owner,out ownerPid);
        bool sameOwner=ownerPid==pid && ownerThread!=0 && new IntPtr((long)ownerThread)==proof[3];
        return PickerTransitionAccepted(disposition,HasClosed(opened),sameOwner,GetForegroundWindow()==owner);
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
    public static void FilenameAccessKey(IntPtr hwnd, uint pid) {
        // Microsoft MSAA Edit reference: File name on the standard dialog
        // has Alt+N. Send the entire sequence only to the witnessed picker.
        InputBatch(hwnd,pid,new [] {KeyEvent(18,0,0),KeyEvent(78,0,0),KeyEvent(78,0,2),KeyEvent(18,0,2)});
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
        $_.Writable -and ($_.FilenameName -or $_.FilenameCombo -or $_.FilenameLabel -or $_.ClassicEdit)
    })
    if ($proved.Count -eq 0) { return @{status='not-proved';candidate=$null} }
    if ($proved.Count -ne 1) { return @{status='ambiguous';candidate=$null} }
    $selected=$proved[0]
    $basis=if ($selected.FilenameName) {'named-filename-edit'}
        elseif ($selected.FilenameCombo) {'filename-combo-edit'}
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

function Test-QualificationFilenameName([string] $Name) {
    return $Name -cin @('File name:','File name')
}

function Test-QualificationKnownFilenameLabel {
    param([System.Windows.Automation.AutomationElement] $Node,
        [System.Windows.Automation.AutomationElement] $Dialog,
        [System.Windows.Automation.TreeWalker] $Walker)
    $label=$Node.Current.LabeledBy
    return $null -ne $label -and $label.Current.ProcessId -eq $app.Id -and
        $label.Current.ControlType -eq [System.Windows.Automation.ControlType]::Text -and
        (Test-QualificationFilenameName $label.Current.Name) -and
        (Test-QualificationWithinDialog $label $Dialog $Walker)
}

function Resolve-QualificationFilenameMnemonic {
    param([object[]] $Observations)
    # A generic/unique writable field, an initially focused edit, or an Alt
    # accelerator on Search/Address is never enough to release fixture input.
    $known=@($Observations | Where-Object {
        $_.Owned -and $_.OnScreen -and $_.Enabled -and -not $_.Password -and
        $_.AccessKey -ieq 'Alt+N' -and $_.Role -cin @('Edit','ComboBox','Text') -and
        ((Test-QualificationFilenameName $_.Name) -or ($_.Role -ceq 'Edit' -and $_.Name -ceq ''))
    })
    return @{matches=$known.Count; anchor=$(if ($known.Count -eq 1) { $known[0] } else { $null })}
}

function Find-QualificationFilenameMnemonic {
    param([System.Windows.Automation.AutomationElement] $Dialog,[IntPtr] $DialogHwnd)
    [RustyAmdNrQaNative]::Require($DialogHwnd,$app.Id)
    $keyCondition=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::AccessKeyProperty,'Alt+N',
        [System.Windows.Automation.PropertyConditionFlags]::IgnoreCase)
    $options=$Dialog.FindAll([System.Windows.Automation.TreeScope]::Descendants,$keyCondition)
    if ($options.Count -gt 32) { throw 'native-filename-scope-unbounded' }
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $seen=@(foreach ($node in $options) {
        $current=$node.Current
        if ($current.ProcessId -ne $app.Id -or -not (Test-QualificationWithinDialog $node $Dialog $walker)) { continue }
        $role=switch ($current.ControlType) {
            ([System.Windows.Automation.ControlType]::Edit) { 'Edit'; break }
            ([System.Windows.Automation.ControlType]::ComboBox) { 'ComboBox'; break }
            ([System.Windows.Automation.ControlType]::Text) { 'Text'; break }
            default { '' }
        }
        @{Element=$node;Owned=$true;OnScreen=(-not $current.IsOffscreen);Enabled=$current.IsEnabled
          Password=$current.IsPassword;AccessKey=$current.AccessKey;Role=$role;Name=$current.Name}
    })
    $resolved=Resolve-QualificationFilenameMnemonic $seen
    $script:receipt.filePicker.mnemonicCandidates=$resolved.matches
    [RustyAmdNrQaNative]::Require($DialogHwnd,$app.Id)
    return $resolved.anchor
}

function Test-QualificationFocusedFilenameMnemonic {
    param([object] $Anchor,[object] $Observation)
    # Shortcut delivery is not proof of focus. A virtual Edit may now be
    # focused, but it must be inside the same owned picker and writable. When
    # UIA identifies an actual control (not a label), bind its identity too.
    return $Observation.Owned -and $Observation.OnScreen -and $Observation.Enabled -and
        $Observation.Focused -and $Observation.Focusable -and -not $Observation.Password -and
        $Observation.Writable -and
        (($Observation.Role -ceq 'Edit' -and (($Anchor.Role -ceq 'Text' -and $Observation.FocusMoved) -or $Observation.WithinAnchor)) -or
         ($Observation.Role -ceq 'ComboBox' -and $Anchor.Role -ceq 'ComboBox' -and $Observation.WithinAnchor)) -and
        ($Observation.Name -ceq '' -or (Test-QualificationFilenameName $Observation.Name))
}

function Get-QualificationFocusedFilenameMnemonic {
    param([object] $Anchor,[System.Windows.Automation.AutomationElement] $Dialog,[IntPtr] $DialogHwnd,
        [System.Windows.Automation.AutomationElement] $Before)
    [RustyAmdNrQaNative]::Require($DialogHwnd,$app.Id)
    $editor=[System.Windows.Automation.AutomationElement]::FocusedElement
    if ($null -eq $editor -or $editor.Current.ProcessId -ne $app.Id) { return $null }
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    if (-not (Test-QualificationWithinDialog $editor $Dialog $walker)) { return $null }
    $now=$editor.Current
    $role=if ($now.ControlType -eq [System.Windows.Automation.ControlType]::Edit) {'Edit'}
        elseif ($now.ControlType -eq [System.Windows.Automation.ControlType]::ComboBox) {'ComboBox'} else {''}
    if ($role -ceq '') { return $null }
    $value=$null
    $writable=$editor.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value) -and -not $value.Current.IsReadOnly
    $read=@{Owned=$true;OnScreen=(-not $now.IsOffscreen);Enabled=$now.IsEnabled;Focused=$now.HasKeyboardFocus
        Focusable=$now.IsKeyboardFocusable;Password=$now.IsPassword;Writable=$writable;Role=$role;Name=$now.Name
        WithinAnchor=(Test-QualificationWithinDialog $editor $Anchor.Element $walker)
        FocusMoved=($null -ne $Before -and -not $editor.Equals($Before))}
    if (-not (Test-QualificationFocusedFilenameMnemonic $Anchor $read)) { return $null }
    [RustyAmdNrQaNative]::Require($DialogHwnd,$app.Id)
    return @{Editor=$editor;ValuePattern=$value}
}

function New-QualificationFilenameOutline([int] $Count) {
    # Do not retain labels, generic IDs, class names, handles, coordinates,
    # keyboard text or paths. All counters describe fixed role predicates.
    return [ordered]@{
        state='not-proved'; controlCount=[Math]::Min($Count,64)
        ownedTree=0; enabledOnScreen=0; keyboardFocusable=0; qualified=0
        qualifiedNativeHandle=0; genericId1001=0; writableUnrelated=0
        exactFilenameName=0; exactFilenameLabel=0; filenameCombo=0; classicFilenameEdit=0
        knownRoleMissingValue=0; knownRoleReadonly=0
        writableFilenameNames=0; writableFilenameCombos=0; writableLabeledEdits=0; writableClassicEdits=0
        mnemonicCandidates=0; nativeMnemonicSent=$false; nativeMnemonicFocusProved=$false
        typed=$false; closed=$false
    }
}

function Find-QualificationFilenameEditor {
    param([System.Windows.Automation.AutomationElement] $Dialog,[IntPtr] $DialogHwnd)
    [RustyAmdNrQaNative]::Require($DialogHwnd,$app.Id)
    $filter=[System.Windows.Automation.PropertyCondition]::new(
        [System.Windows.Automation.AutomationElement]::ControlTypeProperty,[System.Windows.Automation.ControlType]::Edit)
    $edits=$Dialog.FindAll([System.Windows.Automation.TreeScope]::Descendants,$filter)
    $outline=New-QualificationFilenameOutline $edits.Count
    $script:receipt.filePicker=$outline
    if ($edits.Count -gt 64) { throw 'native-filename-scope-unbounded' }
    $walker=[System.Windows.Automation.TreeWalker]::RawViewWalker
    $candidates=@(
        foreach ($edit in $edits) {
            $current=$edit.Current
            if ($current.ProcessId -ne $app.Id -or -not (Test-QualificationWithinDialog $edit $Dialog $walker)) { continue }
            $outline.ownedTree++
            if ($current.AutomationId -ceq '1001') { $outline.genericId1001++ }
            if ($current.IsEnabled -and -not $current.IsOffscreen) { $outline.enabledOnScreen++ }
            if ($current.IsKeyboardFocusable) { $outline.keyboardFocusable++ }
            if (-not $current.IsEnabled -or $current.IsOffscreen -or
                -not $current.IsKeyboardFocusable -or $current.IsPassword) { continue }
            $outline.qualified++
            $native=[IntPtr]$current.NativeWindowHandle
            if ($native -ne [IntPtr]::Zero) { $outline.qualifiedNativeHandle++ }

            # Native UIA Edit names can carry the label directly; subcontrols
            # of compound controls are not required to provide LabeledBy.
            $filenameName=Test-QualificationFilenameName $current.Name
            $filenameLabel=Test-QualificationKnownFilenameLabel $edit $Dialog $walker
            $classicEdit=[RustyAmdNrQaNative]::IsFilenameDialogItem($DialogHwnd,$native,$app.Id,$false)
            $filenameCombo=[RustyAmdNrQaNative]::IsFilenameComboEdit($DialogHwnd,$native,$app.Id)
            if (-not $filenameCombo) {
                $parent=$walker.GetParent($edit)
                for ($depth=0;$depth -lt 12 -and $null -ne $parent -and -not $parent.Equals($Dialog);$depth++) {
                    $box=$parent.Current
                    if ($box.ControlType -eq [System.Windows.Automation.ControlType]::ComboBox) {
                        # Only the nearest combo can qualify. This excludes a
                        # generic edit in another nested address/search combo.
                        if ($box.ProcessId -eq $app.Id -and -not $box.IsOffscreen -and $box.IsEnabled) {
                            $filenameCombo=(Test-QualificationFilenameName $box.Name) -or
                                (Test-QualificationKnownFilenameLabel $parent $Dialog $walker) -or
                                [RustyAmdNrQaNative]::IsFilenameDialogItem(
                                    $DialogHwnd,[IntPtr]$box.NativeWindowHandle,$app.Id,$true)
                        }
                        break
                    }
                    $parent=$walker.GetParent($parent)
                }
            }
            if ($filenameName) { $outline.exactFilenameName++ }
            if ($filenameLabel) { $outline.exactFilenameLabel++ }
            if ($filenameCombo) { $outline.filenameCombo++ }
            if ($classicEdit) { $outline.classicFilenameEdit++ }
            $value=$null
            $hasValue=$edit.TryGetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern,[ref]$value)
            $writable=$hasValue -and -not $value.Current.IsReadOnly
            if (-not ($filenameName -or $filenameLabel -or $filenameCombo -or $classicEdit)) {
                if ($writable) { $outline.writableUnrelated++ }
                continue
            }
            if (-not $hasValue) { $outline.knownRoleMissingValue++ }
            elseif (-not $writable) { $outline.knownRoleReadonly++ }
            if ($writable) {
                if ($filenameName) { $outline.writableFilenameNames++ }
                if ($filenameCombo) { $outline.writableFilenameCombos++ }
                if ($filenameLabel) { $outline.writableLabeledEdits++ }
                if ($classicEdit) { $outline.writableClassicEdits++ }
            }
            @{Editor=$edit; ValuePattern=$value; Writable=$writable; FilenameName=$filenameName
                FilenameCombo=$filenameCombo; FilenameLabel=$filenameLabel; ClassicEdit=$classicEdit}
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
    $usedMnemonic=$false
    try {
        $resolved=Wait-QualificationState {
            param($ownedDialog,$ownedHandle,$exactTitle)
            if ([RustyAmdNrQaNative]::Dialog($window,$app.Id,$exactTitle) -ne $ownedHandle) {
                throw 'native-file-dialog-not-owned'
            }
            Find-QualificationFilenameEditor $ownedDialog $ownedHandle
        } 'native-filename-field-unverified' 8 -QualificationProbeArgs @($scope,$dialog,$Title)
    } catch {
        if ($_.Exception.Message -cne 'native-filename-field-unverified' -or $null -eq $script:receipt.filePicker) { throw }
        if ($script:receipt.filePicker.state -ceq 'ambiguous') { throw 'native-filename-field-not-unique' }
        $mnemonic=Find-QualificationFilenameMnemonic $scope $dialog
        if ($script:receipt.filePicker.mnemonicCandidates -gt 1) { throw 'native-filename-field-not-unique' }
        if ($null -eq $mnemonic) { throw }
        if ([RustyAmdNrQaNative]::Dialog($window,$app.Id,$Title) -ne $dialog) { throw 'native-file-dialog-not-owned' }
        $before=[System.Windows.Automation.AutomationElement]::FocusedElement
        if ($null -eq $before -or $before.Current.ProcessId -ne $app.Id -or
            -not (Test-QualificationWithinDialog $before $scope ([System.Windows.Automation.TreeWalker]::RawViewWalker))) {
            throw 'uia-focus-not-witnessed'
        }
        [RustyAmdNrQaNative]::FilenameAccessKey($dialog,$app.Id)
        $script:receipt.filePicker.nativeMnemonicSent=$true
        $resolved=Wait-QualificationState {
            param($pairedMnemonic,$pairedScope,$pairedDialog,$pairedTitle,$priorEditor)
            if ([RustyAmdNrQaNative]::Dialog($window,$app.Id,$pairedTitle) -ne $pairedDialog) {
                throw 'native-file-dialog-not-owned'
            }
            Get-QualificationFocusedFilenameMnemonic $pairedMnemonic $pairedScope $pairedDialog $priorEditor
        } 'uia-focus-not-witnessed' 5 -QualificationProbeArgs @($mnemonic,$scope,$dialog,$Title,$before)
        $usedMnemonic=$true
        $script:receipt.filePicker.state='native-filename-access-key'
        $script:receipt.filePicker.nativeMnemonicFocusProved=$true
    }
    $editor=$resolved.Editor
    if (-not $usedMnemonic) { Focus-QualificationControl $editor $dialog }
    if ([RustyAmdNrQaNative]::Dialog($window,$app.Id,$Title) -ne $dialog) { throw 'native-file-dialog-not-owned' }
    if (-not $editor.Current.HasKeyboardFocus -or $resolved.ValuePattern.Current.IsReadOnly) { throw 'uia-focus-not-witnessed' }
    [RustyAmdNrQaNative]::SelectAll($dialog,$app.Id)
    if (-not $editor.Current.HasKeyboardFocus -or $resolved.ValuePattern.Current.IsReadOnly) { throw 'uia-focus-not-witnessed' }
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
