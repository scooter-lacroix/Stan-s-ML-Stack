#!/usr/bin/env python3
"""Observe actual Rusty Stack web renderers; never enable or relax a sandbox."""
import argparse
import configparser
import ctypes
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

from confinement_host_policy import OwnedPolicyEvidence

APP_ID = "io.github.scooterlacroix.RustyStack"
APP_EXE = "rusty-stack-desktop"
WEB_EXE = "WebKitWebProcess"
WEB_COMM = WEB_EXE[:15]  # Linux TASK_COMM_LEN includes a terminating NUL.
HEX_SHA = re.compile(r"[0-9a-f]{64}")
SANDBOX_OVERRIDES = (
    "WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS", "WEBKIT_FORCE_SANDBOX",
    "WEBKIT_EXEC_PATH", "WEBKIT_WEB_PROCESS_CMD_PREFIX",
    "WEBKIT_INSPECTOR_SERVER", "WEBKIT_INSPECTOR_HTTP_SERVER",
)
PROC = Path("/proc")


class Unverified(RuntimeError):
    """An observation did not establish the exact positive receipt."""


def checked_archive(bundle):
    saved = Path(str(bundle) + ".sha256").read_text().split()
    if len(saved) != 2 or not HEX_SHA.fullmatch(saved[0]) or saved[1] != bundle.name:
        raise Unverified("Missing or malformed exact archive SHA-256 sidecar.")
    digest = hashlib.sha256()
    with bundle.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    actual = digest.hexdigest()
    if actual != saved[0]:
        raise Unverified("Package SHA-256 mismatches its sidecar.")
    return actual


def bounded(path, limit=32768):
    with path.open("r", encoding="utf-8") as stream:
        value = stream.read(limit + 1)
    if len(value) > limit:
        raise Unverified("A process metadata observation exceeded its bound.")
    return value


def fields(text):
    return dict(line.split(":", 1) for line in text.splitlines() if ":" in line)


def generation(proc):
    # /proc/PID/stat field 22; comm is parenthesized and can contain spaces.
    tail = bounded(proc / "stat", 8192).rsplit(")", 1)[-1].split()
    if len(tail) <= 19 or tail[0] in {"Z", "X"} or not tail[19].isdigit():
        raise Unverified("A process exited or its start identity was unavailable.")
    return tail[19]


def inode(path):
    info = path.stat()
    return info.st_dev, info.st_ino


def optional_inode(path):
    try:
        return inode(path)
    except OSError:
        return None


def stable_executable(proc, expected):
    return optional_inode(proc / "exe") == expected


@dataclass(frozen=True)
class ProcFacts:
    pid: int
    startTicks: str
    mountNamespace: int
    pidNamespace: int
    nspid: tuple
    seccompMode: int
    seccompFilters: int
    noNewPrivs: bool
    effectiveCapabilitiesZero: bool


def proc_facts(proc):
    start = generation(proc)
    record = fields(bounded(proc / "status"))
    nspid = tuple(map(int, record["NSpid"].split()))
    if not nspid or any(pid <= 0 for pid in nspid):
        raise Unverified("The kernel did not provide a valid PID namespace mapping.")
    facts = ProcFacts(int(proc.name), start, (proc / "ns/mnt").stat().st_ino,
                      (proc / "ns/pid").stat().st_ino, nspid, int(record["Seccomp"]),
                      int(record["Seccomp_filters"]), record["NoNewPrivs"].strip() == "1",
                      int(record["CapEff"].strip(), 16) == 0)
    if generation(proc) != start:
        raise Unverified("An observed PID changed process identity.")
    return facts


def children(proc):
    """Follow kernel child lists only; do not enumerate unrelated host PIDs."""
    descendants = set()
    try:
        tids = list((proc / "task").iterdir())
    except (FileNotFoundError, ProcessLookupError):
        return descendants
    if len(tids) > 256:
        raise Unverified("Owned process thread count exceeded the observer bound.")
    for tid in tids:
        try:
            raw = bounded(tid / "children", 8192)
            descendants.update(int(value) for value in raw.split() if value.isdigit() and int(value) > 0)
        except (FileNotFoundError, ProcessLookupError):
            pass  # The owned task may have exited while reading its list.
    return descendants


def process_tree(root):
    seen, pending = set(), [(root, None)]
    while pending:
        pid, parent = pending.pop()
        if pid in seen:
            continue
        if len(seen) >= 256:
            raise Unverified("Owned descendant count exceeded the observer bound.")
        proc = PROC / str(pid)
        if parent is not None:
            try:
                if int(fields(bounded(proc / "status"))["PPid"]) != parent:
                    continue  # Exited/reused PID, not an owned descendant.
            except (FileNotFoundError, ProcessLookupError):
                continue
        seen.add(pid)
        yield proc
        pending.extend((child, pid) for child in children(proc) - seen)


def has_webkit_role(proc):
    try:
        return bounded(proc / "comm", 128).strip() == WEB_COMM
    except (FileNotFoundError, ProcessLookupError):
        return False


def host_launch(mode, bundle, directory):
    if mode == "appimage":
        subprocess.run([bundle, "--appimage-extract"], cwd=directory, check=True, timeout=30,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        appdir = directory / "squashfs-root"
        app = appdir / "usr/bin" / APP_EXE
        web = appdir / "webkit-processes" / WEB_EXE
        for file in (app, web, appdir / "AppRun"):
            if not file.resolve(strict=True).is_relative_to(appdir):
                raise Unverified("An AppImage executable escapes the verified archive extraction.")
        env = dict(os.environ)
        for key, name in (("HOME", "home"), ("XDG_RUNTIME_DIR", "runtime"),
                          ("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                          ("XDG_CACHE_HOME", "cache")):
            target = directory / name
            target.mkdir(mode=0o700)
            env[key] = str(target)
        return [appdir / "AppRun"], env, inode(app), inode(web), None
    archive_ref, archive_commit = flatpak_archive_identity(bundle)
    commit = flatpak_info("--show-commit", APP_ID)
    if commit != archive_commit or flatpak_info("--show-ref", APP_ID) != archive_ref:
        raise Unverified("The installed Flatpak ref and commit do not match the exact archive.")
    runtime = flatpak_info("--show-runtime", APP_ID)
    runtime_commit = flatpak_info("--show-commit", runtime)
    if not HEX_SHA.fullmatch(commit) or not HEX_SHA.fullmatch(runtime_commit):
        raise Unverified("Installed Flatpak app or runtime commit was not identified.")
    app_base = Path(flatpak_info("--show-location", APP_ID)).resolve(strict=True) / "files"
    runtime_base = Path(flatpak_info("--show-location", runtime)).resolve(strict=True) / "files"
    web_paths = [
        runtime_base / location / "webkit2gtk-4.1" / WEB_EXE
        for location in ("libexec", "lib", "lib64", "lib/x86_64-linux-gnu")
    ]
    helpers = {(file.resolve(strict=True), inode(file)) for file in web_paths if file.is_file()}
    if len(helpers) != 1 or not next(iter(helpers))[0].is_relative_to(runtime_base):
        raise Unverified("Could not identify one exact WebKitGTK 4.1 helper in the installed GNOME deployment.")
    app = (app_base / "bin" / APP_EXE).resolve(strict=True)
    if not app.is_relative_to(app_base):
        raise Unverified("Flatpak executable escapes the installed package.")
    return ["flatpak", "run", "--user", APP_ID], None, inode(app), next(iter(helpers))[1], (commit, runtime_commit)


def flatpak_archive_identity(bundle):
    """Use libflatpak's public read-only FlatpakBundleRef API, not archive heuristics."""
    flatpak, gio, gobject, glib = (ctypes.CDLL(name) for name in
                                  ("libflatpak.so.0", "libgio-2.0.so.0", "libgobject-2.0.so.0",
                                   "libglib-2.0.so.0"))
    pointer, string = ctypes.c_void_p, ctypes.c_char_p

    def bind(lib, name, arg_types, result):
        method = getattr(lib, name)
        method.argtypes, method.restype = arg_types, result
        return method

    g_file = bind(gio, "g_file_new_for_path", [string], pointer)
    unref = bind(gobject, "g_object_unref", [pointer], None)
    free = bind(glib, "g_free", [pointer], None)
    open_bundle = bind(flatpak, "flatpak_bundle_ref_new", [pointer, pointer], pointer)
    formatted_ref = bind(flatpak, "flatpak_ref_format_ref", [pointer], pointer)
    ref_commit = bind(flatpak, "flatpak_ref_get_commit", [pointer], string)
    source = g_file(os.fsencode(bundle))
    if not source:
        raise Unverified("Could not open the exact Flatpak bundle.")
    try:
        ref = open_bundle(source, None)
        if not ref:
            raise Unverified("libflatpak could not read the archive's ref.")
        try:
            label = formatted_ref(ref)
            try:
                name = ctypes.string_at(label).decode("ascii") if label else ""
                commit = ref_commit(ref)
                if not re.fullmatch(r"app/" + re.escape(APP_ID) + r"/x86_64/[A-Za-z0-9_.-]+", name) or (
                        not commit or not HEX_SHA.fullmatch(commit.decode("ascii"))):
                    raise Unverified("The Flatpak archive did not identify the expected application ref and commit.")
                return name, commit.decode("ascii")
            finally:
                free(label)
        finally:
            unref(ref)
    finally:
        unref(source)


def flatpak_info(field, ref):
    return subprocess.run(["flatpak", "info", "--user", field, ref], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True, check=True, timeout=10).stdout.strip()


@contextmanager
def ordinary_process(command, env):
    process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        yield process
    finally:
        try:
            os.killpg(process.pid, signal.SIGTERM)  # This session was created by this call only.
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)


def flatpak_metadata(proc):
    config = configparser.ConfigParser(interpolation=None)
    config.read_string(bounded(proc / "root/.flatpak-info"))
    return config


def validate_flatpak(config, commits, *, sub_sandbox):
    if (config.get("Application", "name", fallback=None) != APP_ID or
            config.get("Instance", "app-commit", fallback=None) != commits[0] or
            config.get("Instance", "runtime-commit", fallback=None) != commits[1] or
            config.getboolean("Instance", "build", fallback=False)):
        raise Unverified("Live Flatpak metadata did not match the installed app and runtime.")
    instance = config.get("Instance", "instance-id", fallback="")
    if not instance.isdigit():
        raise Unverified("Live Flatpak instance metadata was unavailable.")
    if config.getboolean("Instance", "sandbox", fallback=False) != sub_sandbox:
        raise Unverified("The WebKit renderer lacks the expected separate Flatpak sub-sandbox.")
    permissions = set(config.get("Context", "shared", fallback="").split(";"))
    if "network" in permissions or config.get("Context", "filesystems", fallback="").strip(";"):
        raise Unverified("The observed Flatpak unexpectedly shares host network or filesystem permissions.")
    return instance


def verify_facts(owner, renderer, mode):
    if int(renderer.startTicks) < int(owner.startTicks):
        raise Unverified("The observed renderer predates the running native app.")
    if (owner.mountNamespace == renderer.mountNamespace or owner.pidNamespace == renderer.pidNamespace or
            len(renderer.nspid) < (2 if mode == "flatpak" else len(owner.nspid) + 1)):
        raise Unverified("Only an inherited or no renderer namespace was observed.")
    if (renderer.nspid[0] != renderer.pid or renderer.seccompMode != 2 or renderer.seccompFilters < 1 or
            not renderer.noNewPrivs or not renderer.effectiveCapabilitiesZero):
        raise Unverified("Renderer seccomp, no-new-privileges, or effective capabilities could not be verified.")
    if mode == "appimage" and renderer.seccompFilters <= owner.seccompFilters:
        raise Unverified("The AppImage renderer does not prove an additional seccomp filter.")


def observe(mode, process, app_inode, web_inode, commits, policy):
    owned = list(process_tree(process.pid))
    for proc in owned:
        for role, expected in policy.executable_ids.items():
            policy.observe(proc, role, expected, optional_inode, generation)
    owners = [proc for proc in owned if stable_executable(proc, app_inode)]
    if len(owners) != 1:
        raise Unverified("Could not identify one native executable descended from the owned launch.")
    app = owners[0]
    owner = proc_facts(app)
    policy.observe(app, "application", app_inode, optional_inode, generation)
    app_instance = None
    if mode == "flatpak":
        app_instance = validate_flatpak(flatpak_metadata(app), commits, sub_sandbox=False)
        scoped_proc = app / "root/proc"
        # The portal may parent the WebProcess outside the launcher's host
        # tree. Flatpak exposes nested PID namespaces in its own procfs.
        # Validate this is that view, never a mounted copy of host procfs.
        scoped_app = scoped_proc / str(owner.nspid[-1])
        scoped_owner = proc_facts(scoped_app)
        if (owner.pidNamespace == (PROC / "self/ns/pid").stat().st_ino or
                not stable_executable(scoped_app, app_inode) or scoped_owner.startTicks != owner.startTicks or
                scoped_owner.pidNamespace != owner.pidNamespace or
                scoped_owner.nspid != (owner.nspid[-1],)):
            raise Unverified("Could not establish the app-owned Flatpak PID view.")
        possible = [p for p in scoped_proc.iterdir() if p.name.isdigit()]
        if len(possible) > 256:
            raise Unverified("App-owned Flatpak PID view exceeded the observer bound.")
    else:
        possible = list(process_tree(int(app.name)))
    roles = [p for p in possible if has_webkit_role(p)]
    if not roles:
        raise Unverified("No owned WebKitWebProcess role was observable.")
    if len(roles) > 16:
        raise Unverified("Unexpected number of renderer roles.")
    found = []
    for role in roles:
        start = generation(role)
        if not stable_executable(role, web_inode):
            raise Unverified("Could not verify the renderer executable against the exact package or deployed runtime.")
        facts = proc_facts(role)
        if facts.startTicks != start:
            raise Unverified("Renderer identity changed while sampling.")
        verify_facts(owner, facts, mode)
        policy.observe(role, "renderer", web_inode, optional_inode, generation)
        result = {"role": WEB_EXE, **asdict(facts)}
        if mode == "flatpak":
            instance = validate_flatpak(flatpak_metadata(role), commits, sub_sandbox=True)
            if instance == app_instance:
                raise Unverified("Renderer is using the app's own Flatpak instance instead of a sub-sandbox.")
            result["instance"] = instance
        found.append(result)
    if owner.startTicks != generation(app):
        raise Unverified("The native app changed process identity while sampling.")
    return {"owner": asdict(owner), "renderers": sorted(found, key=lambda r: r["pid"]),
            **({"flatpakCommit": commits[0], "runtimeCommit": commits[1], "ownerInstance": app_instance} if commits else {})}


def audit(mode, bundle, report):
    if os.geteuid() == 0 or any(key in os.environ for key in SANDBOX_OVERRIDES):
        raise Unverified("Use an ordinary user and no WebKit sandbox, helper or inspector overrides.")
    report["artifactSha256"] = checked_archive(bundle)
    policy = OwnedPolicyEvidence()
    report["hostPolicyContext"] = policy.report
    with tempfile.TemporaryDirectory(prefix="rusty-confinement-") as temp:
        command, env, app, web, commits = host_launch(mode, bundle, Path(temp))
        with ordinary_process(command, env) as process:
            report["launcherPid"] = process.pid
            earlier, reason = None, "No stable process evidence before the deadline."
            deadline = time.monotonic() + 20
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    witness = observe(mode, process, app, web, commits, policy)
                    if witness == earlier:
                        report.update(witness)
                        return
                    earlier = witness
                except Unverified as error:
                    reason, earlier = str(error), None
                except (FileNotFoundError, ProcessLookupError):
                    reason, earlier = "A process changed before an attributable snapshot.", None
                except (PermissionError, KeyError):
                    reason, earlier = "The runner could not read required scoped process or namespace metadata.", None
                time.sleep(0.25)
            if process.poll() is not None:
                reason = "The ordinary native launch stopped before a receipt was verified."
            raise Unverified(reason)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("appimage", "flatpak"))
    cli.add_argument("bundle", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    report = {"schemaVersion": 1, "package": args.mode, "status": "unverified",
              "launch": "exact-extracted-AppImage" if args.mode == "appimage" else "installed-Flatpak",
              "rendererPidDomain": "host" if args.mode == "appimage" else "owned-Flatpak-pid-namespace",
              "limits": "Kernel confinement and exact executable/role only; not all policy or CLI behavior."}
    try:
        audit(args.mode, args.bundle.resolve(strict=True), report)
        report["status"] = "verified"
    except Unverified as error:
        report["reason"] = str(error)
    except (OSError, ValueError, configparser.Error, subprocess.SubprocessError) as error:
        report["reason"] = "Required native evidence unavailable: " + type(error).__name__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.mode} ordinary renderer confinement: {report['status']}", flush=True)
    if report["status"] != "verified":
        print(report["reason"], flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
