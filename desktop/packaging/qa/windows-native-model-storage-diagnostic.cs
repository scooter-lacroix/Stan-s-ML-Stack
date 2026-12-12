// Passive diagnosis for one owned, ordinary installed Windows CI application.
// No product IPC, token mutation, paths from callers, or descriptor output.
using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Principal;
using Microsoft.Win32.SafeHandles;

public static class RustyQaModelStorage
{
    const int ProcessQueryLimitedInformation = 0x1000, TokenQuery = 0x0008, TokenElevation = 20;
    const uint ReadControl = 0x00020000, FileReadAttributes = 0x0080, OpenExisting = 3;
    const uint ShareReadWrite = 3, BackupSemantics = 0x02000000, OpenReparsePoint = 0x00200000;
    const uint OwnerAndDacl = 5, FileAllAccess = 0x001f01ff, ModelFileRights = 0xf11f01ff;
    const string Identifier = "io.github.scooterlacroix.RustyStack";

    [StructLayout(LayoutKind.Sequential)]
    struct FileInformation {
        public FileAttributes Attributes;
        public System.Runtime.InteropServices.ComTypes.FILETIME Creation, Access, Write;
        public uint VolumeSerial, SizeHigh, SizeLow, LinkCount, IndexHigh, IndexLow;
    }

    [DllImport("user32.dll")]
    static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")]
    static extern uint GetWindowThreadProcessId(IntPtr window, out uint pid);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern SafeFileHandle OpenProcess(int rights, bool inherit, uint pid);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool OpenProcessToken(SafeFileHandle process, int rights, out SafeFileHandle token);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool GetTokenInformation(SafeFileHandle token, int kind, out int value, int size, out int needed);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, ExactSpelling=true, SetLastError=true)]
    static extern SafeFileHandle CreateFileW(string path, uint access, uint share, IntPtr security,
        uint mode, uint flags, IntPtr template);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool GetFileInformationByHandle(SafeFileHandle handle, out FileInformation info);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool GetKernelObjectSecurity(SafeFileHandle handle, uint requested,
        [Out] byte[] descriptor, uint limit, out uint needed);

    static bool IsOwnedForeground(IntPtr window, uint pid) {
        uint owner;
        return window != IntPtr.Zero && window == GetForegroundWindow() &&
            GetWindowThreadProcessId(window, out owner) != 0 && owner == pid;
    }

    static string ScopeClass(SecurityIdentifier sid, SecurityIdentifier user) {
        if (sid == null) return "unavailable";
        if (sid.Equals(user)) return "current-account";
        if (sid.IsWellKnown(WellKnownSidType.BuiltinAdministratorsSid)) return "administrators";
        if (sid.IsWellKnown(WellKnownSidType.LocalSystemSid)) return "system";
        return "other";
    }

    static string Shape(FileAttributes flags) {
        if ((flags & FileAttributes.ReparsePoint) != 0) return "redirected";
        return (flags & FileAttributes.Directory) != 0 ? "plain-directory" : "wrong-type";
    }

    static string ShapeAt(string path) {
        try { return Shape(File.GetAttributes(path)); }
        catch (FileNotFoundException) { return "missing"; }
        catch (DirectoryNotFoundException) { return "missing"; }
        catch (UnauthorizedAccessException) { return "access-denied"; }
        catch (IOException) { return "unavailable"; }
    }

    static string GrantClass(RawSecurityDescriptor descriptor, SecurityIdentifier user) {
        var acl = descriptor.DiscretionaryAcl;
        var required = ControlFlags.DiscretionaryAclPresent | ControlFlags.SelfRelative;
        if ((descriptor.ControlFlags & required) != required || acl == null ||
            acl.Count < 1 || acl.Count > 16) return "unsupported";
        bool grant = false;
        foreach (GenericAce known in acl) {
            var ace = known as CommonAce;
            if (ace == null || ace.IsCallback || ((int)ace.AceFlags & ~0x1f) != 0 ||
                ((uint)ace.AccessMask & ~ModelFileRights) != 0 ||
                (ace.AceType != AceType.AccessAllowed && ace.AceType != AceType.AccessDenied))
                return "unsupported";
            if (ace.AceType == AceType.AccessDenied) continue;
            string trustee = ScopeClass(ace.SecurityIdentifier, user);
            if (trustee == "unavailable") return "unsupported";
            if (trustee == "other") return "outside-grant";
            grant |= ace.AccessMask != 0;
        }
        return grant ? "trusted-grants-only" : "no-grant";
    }

    // A valid inherited legacy DACL is not the atomic descriptor that this
    // fresh-profile qualification is meant to prove. Keep the verdicts separate.
    static string FreshShellAcl(bool ownerMatches, bool protection, int aceCount, bool plainAllow,
        bool beneficiaryMatches, uint flags, uint access) {
        if (!ownerMatches) return "different-owner";
        if (!protection) return "unprotected";
        return aceCount == 1 && plainAllow && beneficiaryMatches && flags == 3 && access == FileAllAccess
            ? "protected-explicit-owner-grant" : "wrong-explicit-grant";
    }

    static string ClassifyFreshShellAcl(RawSecurityDescriptor descriptor, SecurityIdentifier user) {
        var acl = descriptor.DiscretionaryAcl;
        int count = acl == null ? 0 : acl.Count;
        var ace = count == 1 ? acl[0] as CommonAce : null;
        bool protection = (descriptor.ControlFlags & ControlFlags.DiscretionaryAclProtected) != 0;
        return FreshShellAcl(user.Equals(descriptor.Owner), protection, count,
            ace != null && !ace.IsCallback && ace.AceType == AceType.AccessAllowed,
            ace != null && user.Equals(ace.SecurityIdentifier),
            ace == null ? 0 : (uint)ace.AceFlags, ace == null ? 0 : unchecked((uint)ace.AccessMask));
    }

    static bool HostedScope() {
        return Environment.OSVersion.Platform == PlatformID.Win32NT &&
            Environment.GetEnvironmentVariable("GITHUB_ACTIONS") == "true" &&
            Environment.GetEnvironmentVariable("RUNNER_ENVIRONMENT") == "github-hosted" &&
            Environment.GetEnvironmentVariable("RUNNER_OS") == "Windows" &&
            String.Equals(Environment.GetEnvironmentVariable("GITHUB_REPOSITORY"), "scooter-lacroix/Stan-s-ML-Stack",
                StringComparison.OrdinalIgnoreCase) &&
            Environment.GetEnvironmentVariable("GITHUB_JOB") == "windows-native-ui" &&
            Environment.GetEnvironmentVariable("RUSTY_QA_MODEL_LIBRARY") == "1" &&
            Directory.Exists(Environment.GetEnvironmentVariable("RUNNER_TEMP"));
    }

    static void ReadAppDescriptor(string path, SecurityIdentifier user, Dictionary<string,string> result) {
        // This matches the native mode: no traversal of a leaf reparse point,
        // no delete share, and no SACL, write access or backing data read.
        using (var directory = CreateFileW(path, ReadControl | FileReadAttributes, ShareReadWrite,
            IntPtr.Zero, OpenExisting, BackupSemantics | OpenReparsePoint, IntPtr.Zero)) {
            if (directory.IsInvalid) {
                result["descriptor"] = Marshal.GetLastWin32Error() == 5 ? "open-denied" : "open-unavailable";
                return;
            }
            FileInformation info;
            if (!GetFileInformationByHandle(directory, out info) || Shape(info.Attributes) != "plain-directory") {
                result["descriptor"] = "unverified-directory";
                return;
            }
            var bytes = new byte[4096];
            uint used;
            if (!GetKernelObjectSecurity(directory, OwnerAndDacl, bytes, (uint)bytes.Length, out used) ||
                used < 20 || used > (uint)bytes.Length) {
                result["descriptor"] = used > (uint)bytes.Length ? "over-bound" : "unreadable";
                return;
            }
            Array.Resize(ref bytes, (int)used);
            try {
                var converted = new RawSecurityDescriptor(bytes, 0);
                result["descriptor"] = "readable";
                result["appOwner"] = ScopeClass(converted.Owner, user);
                result["appGrants"] = GrantClass(converted, user);
                result["appFreshAcl"] = ClassifyFreshShellAcl(converted, user);
            } catch (ArgumentException) {
                result["descriptor"] = "unsupported-record";
            }
        }
    }

    static string KnownLocalFolder(out string known) {
        known = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData,
            Environment.SpecialFolderOption.DoNotVerify);
        if (known.Length < 3 || known[1] != ':' || known[2] != '\\' ||
            new DriveInfo(Path.GetPathRoot(known)).DriveType != DriveType.Fixed)
            return "unproved-local-disk";
        var chain = new Stack<string>();
        for (var ancestor = new DirectoryInfo(known); ancestor != null; ancestor = ancestor.Parent) {
            if (chain.Count >= 16) return "over-bound";
            chain.Push(ancestor.FullName);
        }
        foreach (string path in chain) {
            string state = ShapeAt(path);
            if (state != "plain-directory") return state;
        }
        return "plain-directory-chain";
    }

    public static string ProbeFreshHostedShell() {
        if (!HostedScope()) return "hosted-scope-unverified";
        string known;
        if (KnownLocalFolder(out known) != "plain-directory-chain") return "known-folder-unverified";
        return ShapeAt(Path.Combine(known, Identifier)) == "missing" ? "shell-root-absent" : "shell-root-not-proven-absent";
    }

    public static string ProbeFreshHostedShellAfterSmoke() {
        if (!HostedScope()) return "hosted-scope-unverified";
        string known;
        if (KnownLocalFolder(out known) != "plain-directory-chain") return "known-folder-unverified";
        var app = Path.Combine(known, Identifier);
        if (ShapeAt(app) != "plain-directory") return "shell-root-unverified";
        if (ShapeAt(Path.Combine(app, "models-v1")) != "missing") return "model-root-not-proven-absent";
        using (var observer = WindowsIdentity.GetCurrent(TokenAccessLevels.Query)) {
            if (observer.User == null) return "shell-acl-unverified";
            var result = new Dictionary<string,string>();
            ReadAppDescriptor(app, observer.User, result);
            string grants, fresh;
            if (!result.TryGetValue("appFreshAcl",out fresh) || !result.TryGetValue("appGrants",out grants))
                return "shell-acl-unverified";
            return grants == "trusted-grants-only" && fresh == "protected-explicit-owner-grant"
                ? "shell-root-prepared" : fresh;
        }
    }

    public static Dictionary<string,string> ProbeOwnedModelShell(IntPtr ownedWindow, uint appPid) {
        var result = new Dictionary<string,string>() {{"status","unavailable"}};
        if (!HostedScope() || !IsOwnedForeground(ownedWindow, appPid)) return result;
        using (var process = OpenProcess(ProcessQueryLimitedInformation, false, appPid)) {
            SafeFileHandle token;
            if (process.IsInvalid || !OpenProcessToken(process, TokenQuery, out token))
                return result;
            using (token)
            using (var observer = WindowsIdentity.GetCurrent(TokenAccessLevels.Query))
            using (var product = new WindowsIdentity(token.DangerousGetHandle())) {
                if (product.User == null || !product.User.Equals(observer.User) ||
                    !IsOwnedForeground(ownedWindow, appPid)) return result;
                int elevation, size;
                result["productElevation"] = GetTokenInformation(token, TokenElevation, out elevation, 4, out size) && size == 4
                    ? (elevation == 0 ? "not-elevated" : "elevated") : "unavailable";
                result["productDefaultOwner"] = ScopeClass(product.Owner, product.User);
                string known;
                result["knownAncestors"] = KnownLocalFolder(out known);
                if (result["knownAncestors"] != "plain-directory-chain") return result;
                var app = Path.Combine(known, Identifier);
                result["appDirectory"] = ShapeAt(app);
                result["status"] = "observed";
                if (result["appDirectory"] != "plain-directory") return result;
                result["modelDirectory"] = ShapeAt(Path.Combine(app, "models-v1"));
                // Only the shared shell root of the fresh namespace may be
                // inspected. An actual model store gets no ACL or data probe.
                if (result["modelDirectory"] == "missing") ReadAppDescriptor(app, product.User, result);
                if (!IsOwnedForeground(ownedWindow, appPid))
                    return new Dictionary<string,string>() {{"status","owned-foreground-lost"}};
            }
        }
        return result;
    }
}
