"""Read-only distribution context; not an AppArmor or renderer acceptance test."""
from pathlib import Path
import os
import re
import stat
import subprocess

PACKAGES = ("apparmor", "bubblewrap", "flatpak", "xdg-dbus-proxy")
PROFILES = {
    "bwrapActiveDirectory": "/etc/apparmor.d/bwrap-userns-restrict",
    "bwrapOptionalDirectory": "/usr/share/apparmor/extra-profiles/bwrap-userns-restrict",
    "flatpakActiveDirectory": "/etc/apparmor.d/flatpak",
}
HELPERS = {
    "systemBwrap": "/usr/bin/bwrap", "flatpakBwrap": "/usr/libexec/flatpak-bwrap",
    "dbusProxy": "/usr/bin/xdg-dbus-proxy",
}
SAFE_NAMES = {"unconfined", "bwrap", "bwrap-userns-restrict", "flatpak", "xdg-dbus-proxy"}
SAFE_MODES = {"enforce", "complain", "kill", "unconfined"}


def fixed_file(path):
    try:
        return stat.S_ISREG(Path(path).stat().st_mode)
    except FileNotFoundError:
        return False
    except OSError:
        return None


def read_small(path, size=512):
    with Path(path).open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) > size:
        raise ValueError("observation over bound")
    return data.decode("ascii").strip().rstrip("\0")


def exact_flag(path, allowed):
    try:
        result = read_small(path, 12)
    except (OSError, UnicodeError, ValueError):
        return None
    return result if result in allowed else None


def package_versions():
    rows = dict.fromkeys(PACKAGES)
    try:
        result = subprocess.run(
            ["/usr/bin/dpkg-query", "-W", "-f", '${Package}\t${db:Status-Status}\t${Version}\n', *PACKAGES],
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}, timeout=3,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
        if len(result.stdout) > 1024:
            return rows
        for row in result.stdout.decode("ascii").splitlines():
            parts = row.split("\t")
            if (len(parts) == 3 and parts[0] in rows and parts[1] == "installed" and
                    re.fullmatch(r"[0-9][0-9a-zA-Z.+:~_-]{0,86}", parts[2])):
                rows[parts[0]] = parts[2]
    except (OSError, UnicodeError, subprocess.SubprocessError):
        pass
    return rows


def label_only(proc):
    """Never return raw unknown labels, paths or nested profile names."""
    for name in ("attr/apparmor/current", "attr/current"):
        try:
            label = read_small(proc / name)
        except (OSError, UnicodeError, ValueError):
            continue
        match = re.fullmatch(r"([^()\s]+)(?: \(([^()\s]+)\))?", label)
        if match and match[1] in SAFE_NAMES and (match[2] is None or match[2] in SAFE_MODES):
            return {"profile": match[1], "mode": match[2]}
        return {"profile": "other", "mode": None}
    return None


class OwnedPolicyEvidence:
    """Ancillary observations only; missing data may never make a gate pass."""
    def __init__(self):
        self.executable_ids = {}
        for role, name in HELPERS.items():
            try:
                meta = os.stat(name)
                if stat.S_ISREG(meta.st_mode):
                    self.executable_ids[role] = (meta.st_dev, meta.st_ino)
            except OSError:
                pass
        self.seen = {}
        self.report = {
            "packages": package_versions(),
            "profileFilePresent": {role: fixed_file(path) for role, path in PROFILES.items()},
            "kernelAppArmorEnabled": exact_flag("/sys/module/apparmor/parameters/enabled", {"Y", "N"}),
            "restrictUnprivilegedUserns": exact_flag("/proc/sys/kernel/apparmor_restrict_unprivileged_userns", {"0", "1"}),
            "observedLabels": self.seen,
            "scope": "Known profile file presence does not establish activation; labels are only for stable owned executable identities. An unobserved short-lived helper is not an absent profile.",
        }

    def observe(self, proc, role, expected_inode, read_inode, generation):
        if role in self.seen or not expected_inode or read_inode(proc / "exe") != expected_inode:
            return
        try:
            before = generation(proc)
            label = label_only(proc)
            if label is not None and generation(proc) == before and read_inode(proc / "exe") == expected_inode:
                self.seen[role] = label
        except (OSError, ValueError, RuntimeError):
            pass
