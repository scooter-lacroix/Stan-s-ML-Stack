#!/usr/bin/env python3
"""Qualify typed host actions through a real consumed Linux package and native input."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
APP_ID = "io.github.scooterlacroix.RustyStack"
ENV_NAME = "Lab_QA-1"
# Independent assertions for both the visible string and genuine CLI receipt.
MANUAL_COMMAND = f"rusty-stack install --env {ENV_NAME}"
ADVANCED_COMMAND = (f"{MANUAL_COMMAND} --reviewed-target --onnx-method migraphx --onnx-version 1.27.1 "
                    "--vllm-version-lag 0 --vllm-min-age-days 30")
DISPLAY_SIZE = (1600, 1000)
XDO_TOOL = "/usr/bin/xdotool"
A11Y_PROXY = Path("/usr/bin/xdg-dbus-proxy")
X_ID = re.compile(r"[1-9][0-9]{0,9}")
OPERATIONS = (
    ("core", "Check depth", 0, "Run verification", "Core checks"),
    ("enhanced", "Check depth", 1, "Run verification", "Enhanced runtime checks"),
    ("build", "Check depth", 2, "Run verification", "Build readiness"),
    ("benchmark", "Benchmark", 0, "Run benchmark", "GPU capability"),
)


class Unverified(RuntimeError):
    """A finite reason describing where native qualification was blocked."""


def require(value, reason):
    if not value:
        raise Unverified(reason)
    return value


def run(argv, *, env=None, timeout=8):
    return subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=timeout, check=True, text=True).stdout.strip()


def wait_for(probe, reason, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result:
            return result
        time.sleep(.15)
    raise Unverified(reason)


def exception_reason(error, glib_error=()):
    # Never include exception messages, paths, D-Bus names, exit strings,
    # window titles or arbitrary structured data in the persisted receipt.
    for kind, reason in (
        (glib_error, "atspi-dbus-call-failed"),
        (subprocess.TimeoutExpired, "native-helper-timeout"),
        (subprocess.CalledProcessError, "native-helper-nonzero"),
        (FileNotFoundError, "native-resource-unavailable"),
        (PermissionError, "native-resource-denied"),
        (ProcessLookupError, "owned-process-disappeared"),
        (OSError, "native-os-error"),
        (UnicodeError, "native-response-encoding"),
        (AttributeError, "native-binding-api-unavailable"),
        (KeyError, "native-fields-missing"),
        (ValueError, "native-response-invalid"),
        (TypeError, "native-binding-type-error"),
    ):
        if isinstance(error, kind):
            return reason
    return "native-stage-internal-error"


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exact_package_support():
    # Share the existing checksum, deployed Flatpak API and owned /proc audit.
    spec = importlib.util.spec_from_file_location("host_confinement", HERE / "confinement-linux.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def set_up_fixture(root, cli, mode="same-sha"):
    home = root / "home"
    home.mkdir(exist_ok=True, mode=0o700)
    cargo_bin = root / "cargo/bin"
    cargo_bin.mkdir(parents=True, mode=0o700)
    bootstrap_bin = root / "bootstrap-bin"
    bootstrap_bin.mkdir(mode=0o700)
    (home / ".mlstack_env").write_text("# Enhanced ML Stack Environment Setup Script\n", encoding="ascii")
    bootstrap = bootstrap_bin / "python3"
    bootstrap.write_text(
        '#!/bin/sh\n'
        'test "$#" -eq 4 && test "$1/$2/$3" = -m/venv/--without-pip && '
        'test "$4" = "$QA_VENV_TARGET" || exit 78\n'
        'printf "%s\\n" "$@" > "$QA_VENV_RECEIPT"\nexit 77\n', encoding="ascii")
    bootstrap.chmod(0o700)
    wrapper = cargo_bin / "rusty-stack"
    arguments = ("/usr/bin/python3", "-I", "-B", HERE / "host-installed-operations-cli.py", root, cli, mode)
    wrapper.write_text("#!/bin/sh\nexec " + shlex.join(map(str, arguments)) + ' "$@"\n', encoding="utf-8")
    wrapper.chmod(0o700)
    return {"HOME": str(home), "CARGO_HOME": str(cargo_bin.parent)}


def safe_permissions(flatpak):
    permissions = run([flatpak, "info", "--user", "--show-permissions", APP_ID])
    return (not re.search(r"^filesystems=[^\s]+|^shared=(?:[^;]*;)*network;", permissions, re.M)
            and "org.freedesktop.Flatpak=talk" in permissions)


def fixture_environment(stage):
    return {"HOME": str(stage / "home"), "CARGO_HOME": str(stage / "cargo")}


def flatpak_bridge(flatpak, command, requested):
    # Same cwd and original host session as the product bridge, which does
    # not forward a sandbox --env into flatpak-session-helper's HostCommand.
    args = [flatpak, "run", "--user", "--command=/usr/bin/flatpak-spawn", APP_ID,
            "--host", "--directory=/", "/usr/bin/printenv", *requested]
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=stdout,
                                    stderr=stderr, timeout=10, check=False)
        except subprocess.TimeoutExpired:
            raise Unverified("flatpak-host-bridge-timeout") from None
        except OSError:
            raise Unverified("flatpak-host-bridge-executable-unavailable") from None
        require(stdout.tell() <= 4096 and stderr.tell() <= 4096, "flatpak-host-bridge-output-bound")
        stdout.seek(0)
        actual = stdout.read()
        expected = b"".join(os.fsencode(value) + b"\n" for value in requested.values())
        require(result.returncode == 0, "flatpak-host-bridge-exit")
        require(actual == expected, "flatpak-private-environment-mismatch")
    # No --env, --filesystem, policy override, or debug mode in this launch.
    return command


def launch_package(confinement, mode, bundle, stage, checkpoint):
    requested = fixture_environment(stage)
    require(all(os.environ.get(key) == value and Path(value).is_dir()
                for key, value in requested.items()), "fixture-session-environment-mismatch")
    directory = stage / "application"
    directory.mkdir(mode=0o700)
    checkpoint("verified-package-deployment")
    try:
        command, env, app_inode, _, commits = confinement.host_launch(mode, bundle, directory)
    except confinement.Unverified:
        raise Unverified("exact-package-or-deployment-unverified") from None
    if mode == "appimage":
        env.update(requested)
        return command, env, app_inode, None
    flatpak = "/usr/bin/flatpak"
    checkpoint("flatpak-permissions")
    require(safe_permissions(flatpak), "flatpak-host-permissions")
    checkpoint("flatpak-host-bridge")
    return flatpak_bridge(flatpak, command, requested), env, app_inode, commits


class NativeWindow:
    def __init__(self, atspi, confinement, process, app_inode, checkpoint, *, package, commits, evidence):
        self.atspi, self.confinement, self.process, self.app_inode = atspi, confinement, process, app_inode
        self.package, self.commits, self.evidence = package, commits, evidence
        self.a11y_proxy = None
        checkpoint("owned-native-process")
        self.owner = wait_for(self.find_owned_process, "exact-native-process")
        self.ticks = confinement.generation(self.owner)
        status = confinement.fields(confinement.bounded(self.owner / "status"))
        self.pid_domain = tuple(dict.fromkeys(status["NSpid"].split()))
        require(self.pid_domain and self.pid_domain[0] == self.owner.name
                and len(self.pid_domain) <= 32 and all(X_ID.fullmatch(pid) for pid in self.pid_domain),
                "owned-native-pid-namespace")
        checkpoint("owned-x-window")
        self.id = wait_for(self.find_window, "owned-visible-window")
        checkpoint("owned-x-geometry")
        self.assert_window_owner()
        self.x("windowmove", self.id, "16", "16")
        self.assert_window_owner()
        self.x("windowsize", self.id, *map(str, DISPLAY_SIZE))
        self.assert_window_owner()
        self.x("windowfocus", self.id)
        wait_for(self.geometry, "workbench-viewport")
        checkpoint("owned-x-focus")
        wait_for(self.focused, "workbench-focus")
        checkpoint("owned-atspi-registration")
        self.application = wait_for(self.find_application, "owned-atspi-application", timeout=20)

    def x(self, *args):
        try:
            result = subprocess.run([XDO_TOOL, *args], stdin=subprocess.DEVNULL, capture_output=True,
                                    timeout=4, check=False)
        except subprocess.TimeoutExpired:
            raise Unverified("private-x-command-timeout") from None
        except OSError:
            raise Unverified("private-x-command-unavailable") from None
        require(len(result.stdout) <= 4096 and len(result.stderr) <= 4096, "private-x-output-bound")
        # xdotool search returns 1 with completely empty output for no
        # matches. A dead display and other command errors emit diagnostics;
        # no racy per-XID request is eligible for polling.
        if args[0] == "search" and result.returncode == 1 and not (result.stdout or result.stderr):
            return ""
        require(result.returncode == 0, "private-x-" + ("search" if args[0] == "search" else "command") + "-failed")
        return result.stdout.decode("ascii").strip()

    def find_owned_process(self):
        require(self.process.poll() is None, "native-app-exited")
        matches = [owned for owned in self.confinement.process_tree(self.process.pid)
                   if self.confinement.stable_executable(owned, self.app_inode)]
        require(len(matches) <= 1, "ambiguous-native-process")
        return matches[0] if matches else None

    def assert_process(self):
        try:
            current = (self.process.poll() is None and self.confinement.generation(self.owner) == self.ticks
                       and self.confinement.stable_executable(self.owner, self.app_inode))
        except (self.confinement.Unverified, OSError):
            current = False
        require(current, "owned-native-process-identity")

    def flatpak_owned_windows(self):
        # GTK suppresses _NET_WM_PID inside Flatpak. An exact private
        # title is only a candidate, not authority. XRes LocalClientPid
        # comes from the X server's Unix peer, in the host PID domain.
        from private_x11_owner import MAX_CANDIDATES
        proposed = self.x("search", "--all", "--onlyvisible", "--limit", str(MAX_CANDIDATES + 1),
                          "--name", "^Rusty Stack$").splitlines()
        require(len(proposed) <= MAX_CANDIDATES and len(set(proposed)) == len(proposed)
                and all(X_ID.fullmatch(win) for win in proposed), "unexpected-private-window")
        proof = self.evidence["flatpakX11"] = {"matchingTitleCount": len(proposed), "ownedCount": 0}
        if not proposed:
            return []
        result = subprocess.run([sys.executable, "-I", "-B", HERE / "private_x11_owner.py",
                                 self.owner.name, *proposed], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, timeout=4, check=False)
        reason = {2: "xres-private-query-refused", 3: "xres-private-display-unavailable",
                  4: "xres-local-client-pid-unavailable", 5: "xres-library-unavailable"}
        require(result.returncode == 0, reason.get(result.returncode, "xres-private-query-failed"))
        bits = result.stdout[:-1] if result.stdout.endswith(b"\n") else b""
        require(len(bits) == len(proposed) and all(byte in b"01" for byte in bits),
                "xres-private-reply-invalid")
        verified = [win for win, bit in zip(proposed, bits) if bit == ord("1")]
        proof["ownedCount"] = len(verified)
        require(len(verified) <= 1, "ambiguous-owned-x-window")
        return verified

    def find_window(self):
        self.assert_process()
        if self.package == "flatpak":
            owned = self.flatpak_owned_windows()
            self.assert_process()
            return owned[0] if owned else None
        candidates = set()
        # Query title, visibility and the verified process's PID together on
        # this private display. A mapped window whose PID property is not yet
        # ready, or has just disappeared, is not an owned match.
        for pid in self.pid_domain:
            windows = self.x("search", "--all", "--onlyvisible", "--limit", "2",
                             "--pid", pid, "--name", "^Rusty Stack$").splitlines()
            require(len(windows) <= 2 and all(X_ID.fullmatch(win) for win in windows), "unexpected-private-window")
            candidates.update(windows)
            require(len(candidates) <= 1, "ambiguous-owned-x-window")
        return next(iter(candidates), None)

    def assert_window_owner(self):
        self.assert_process()
        if self.package == "flatpak":
            require(self.flatpak_owned_windows() == [self.id], "owned-window-xres-changed")
            self.assert_process()
        else:
            require(self.x("getwindowpid", self.id) in self.pid_domain, "owned-window-pid-changed")

    def geometry(self):
        lines = self.x("getwindowgeometry", "--shell", self.id).splitlines()
        fields = dict(line.split("=", 1) for line in lines if "=" in line)
        require(fields.get("WINDOW") == self.id, "owned-window-identity")
        left, top, width, height = (int(fields[key]) for key in ("X", "Y", "WIDTH", "HEIGHT"))
        return (left, top, width, height) if (width, height) == DISPLAY_SIZE and left >= 0 and top >= 0 else None

    def focused(self):
        return self.x("getwindowfocus", "-f") == self.id

    def a11y_endpoint(self):
        return self.owner / "root/run/flatpak/at-spi-bus"

    @staticmethod
    def a11y_socket_identity(address):
        info = address.lstat()
        require(stat.S_ISSOCK(info.st_mode), "owned-atspi-proxy-not-socket")
        return info.st_dev, info.st_ino

    def flatpak_a11y_peer(self):
        """Match the real mounted socket and Flatpak launch metadata, not PPid."""
        facts = self.evidence["flatpakProxy"] = {
            "matchedUid": False, "matchedExecutable": False,
            "matchedLaunchInstance": False, "stableSocket": False,
        }
        try:
            app = self.confinement.flatpak_metadata(self.owner)
            instance = self.confinement.validate_flatpak(app, self.commits, sub_sandbox=False)
        except (OSError, self.confinement.Unverified):
            raise Unverified("owned-atspi-flatpak-metadata") from None
        address = self.a11y_endpoint()
        try:
            endpoint = self.a11y_socket_identity(address)
            format_ = struct.Struct("iII")  # Linux struct ucred: pid_t, uid_t, gid_t.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(1)
                client.connect(os.fsencode(address))
                pid, uid, _ = format_.unpack(client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, format_.size))
                facts["matchedUid"] = pid > 1 and uid == os.geteuid()
                require(facts["matchedUid"], "owned-atspi-proxy-peer")
                process = self.owner.parent / str(pid)
                expected = self.confinement.optional_inode(A11Y_PROXY)
                ticks = self.confinement.generation(process)
                facts["matchedExecutable"] = bool(expected) and self.confinement.stable_executable(process, expected)
                require(facts["matchedExecutable"], "owned-atspi-proxy-executable")
                try:
                    # Flatpak 1.16.6's proxy launcher deliberately omits
                    # G_SPAWN_DO_NOT_REAP_CHILD and puts the same app info into
                    # the proxy's bwrap root. A detached PPid is legitimate.
                    proxy = self.confinement.flatpak_metadata(process)
                    peer_instance = self.confinement.validate_flatpak(proxy, self.commits, sub_sandbox=False)
                except (OSError, self.confinement.Unverified):
                    raise Unverified("owned-atspi-proxy-metadata") from None
                facts["matchedLaunchInstance"] = bool(instance and peer_instance == instance)
                require(facts["matchedLaunchInstance"], "owned-atspi-proxy-instance-mismatch")
                self.assert_process()
                facts["stableSocket"] = (self.a11y_socket_identity(address) == endpoint
                                         and self.confinement.generation(process) == ticks
                                         and self.confinement.stable_executable(process, expected))
                require(facts["stableSocket"], "owned-atspi-proxy-changed")
                return process, expected, ticks, endpoint
        except FileNotFoundError:
            return None
        except (PermissionError, ConnectionRefusedError, TimeoutError):
            raise Unverified("owned-atspi-proxy-not-connectable") from None

    def assert_a11y_proxy(self):
        if self.a11y_proxy is None:
            return
        process, expected, ticks, endpoint = self.a11y_proxy
        try:
            same = (self.confinement.stable_executable(process, expected)
                    and self.confinement.generation(process) == ticks
                    and self.a11y_socket_identity(self.a11y_endpoint()) == endpoint)
        except (self.confinement.Unverified, OSError):
            same = False
        require(same, "owned-atspi-proxy-changed")

    def frame_matches_window(self, app):
        position = self.geometry()
        if not position:
            return False
        count = app.get_child_count()
        require(0 <= count <= 12, "owned-atspi-toplevel-bound")
        matching = 0
        for i in range(count):
            frame = app.get_child_at_index(i)
            if (frame is not None and frame.get_role() == self.atspi.Role.FRAME
                    and self.visible_text(frame) == "Rusty Stack"
                    and frame.get_state_set().contains(self.atspi.StateType.SHOWING)):
                component = frame.get_component_iface()
                if component:
                    box = component.get_extents(self.atspi.CoordType.SCREEN)
                    matching += (box.x, box.y, box.width, box.height) == position
        require(matching <= 1, "ambiguous-owned-atspi-toplevel")
        return matching == 1

    def find_application(self):
        self.assert_process()
        registry = self.atspi.get_desktop(0)
        if registry is None:
            return None
        count = registry.get_child_count()
        require(0 <= count <= 12, "private-atspi-registry-bound")
        registrations = []
        for i in range(count):
            app = registry.get_child_at_index(i)
            if app is not None:
                registrations.append((app.get_process_id(), app))
        owner = int(self.owner.name)
        matching = [app for pid, app in registrations if pid == owner]
        if self.package == "flatpak":
            facts = self.evidence["flatpakAtspi"] = {
                "registrationCount": count, "directMatchCount": len(matching),
                "proxyMatchCount": 0, "verifiedFrame": False
            }
            # Trust the direct kernel-backed owner when it is visible.
            # The regular filtered a11y bus otherwise reports the identity
            # of this exact application's proxy, never an inner PID alias.
            if not matching and registrations:
                if self.a11y_proxy is None:
                    self.a11y_proxy = self.flatpak_a11y_peer()
                self.assert_a11y_proxy()
                if self.a11y_proxy is not None:
                    proxy = int(self.a11y_proxy[0].name)
                    matching = [app for pid, app in registrations if pid == proxy]
                    facts["proxyMatchCount"] = len(matching)
            require(len(matching) <= 1, "ambiguous-owned-atspi-application")
            if matching:
                self.assert_target()
                facts["verifiedFrame"] = self.frame_matches_window(matching[0])
                return matching[0] if facts["verifiedFrame"] else None
        require(len(matching) <= 1, "ambiguous-owned-atspi-application")
        return matching[0] if matching else None

    def text_projection(self, node, *, status=False):
        # Text/markup/diagnostics are never emitted. Bound text reads to fixed
        # witnesses, not arbitrary node contents. Status is opt-in because some
        # WebKit versions also expose the same live text as a child.
        label = node.get_name() or ""
        if label:
            return (" ".join(label.split()), "name") if len(label) <= 180 else ("", "none")
        source = "none"
        role = self.atspi.Role
        ordinary = (role.TEXT, role.STATIC, role.LABEL, role.PARAGRAPH)
        is_status = status and node.get_role() == getattr(role, "STATUS_BAR", None)
        if node.get_role() in ordinary or is_status:
            text = node.get_text_iface()
            if text:
                count = text.get_character_count()
                if 0 < count <= 180:
                    # Accessible.get_text() is the legacy interface getter.
                    label = self.atspi.Text.get_text(text, 0, count) or ""
                    source = "statusText" if is_status else "text"
        if not label and is_status:
            count = node.get_child_count()
            if 0 < count <= 8:
                nodes = [node.get_child_at_index(i) for i in range(count)]
                if all(child is not None and child.get_role() in ordinary for child in nodes):
                    parts = [self.text_projection(child)[0] for child in nodes]
                    if all(parts):
                        label, source = " ".join(parts), "statusChildren"
        return (" ".join(label.split()), source) if 0 < len(label) <= 180 else ("", "none")

    def visible_text(self, node):
        return self.text_projection(node)[0]

    def owned_nodes(self, subtree=None):
        queue, seen = [self.application if subtree is None else subtree], 0
        while queue:
            node = queue.pop()
            if node is None:
                continue
            seen += 1
            require(seen <= 1400, "owned-atspi-tree-bound")
            yield node
            child_count = node.get_child_count()
            require(0 <= child_count <= 300, "owned-atspi-child-bound")
            queue.extend(node.get_child_at_index(index) for index in reversed(range(child_count)))

    def find_control(self, text, roles, *, predicate=None):
        matches = [node for node in self.owned_nodes() if (
            predicate(node) if predicate is not None
            else node.get_role() in roles and self.visible_text(node) == text)]
        require(len(matches) <= 1, "ambiguous-owned-control")
        return matches[0] if matches else None

    def fixed_text_witnesses(self, expected, *, subtree=None):
        """Allowlisted facts for known fixed text, under the already-owned AT-SPI app."""
        self.assert_target()
        matches = {key: [] for key in expected}
        role = self.atspi.Role
        status_role = getattr(role, "STATUS_BAR", None)
        allowed = {kind for _, roles, _ in expected.values() for kind in roles}
        allow_status = status_role is not None and status_role in allowed
        nodes = self.owned_nodes() if subtree is None else self.owned_nodes(subtree)
        for node in nodes:
            kind = node.get_role()
            if kind not in allowed:
                continue
            actual, via = self.text_projection(node, status=allow_status)
            if not actual:
                continue
            for key, (label, roles, prefer_status) in expected.items():
                if kind in roles and actual == label and (via not in ("statusText", "statusChildren") or prefer_status):
                    matches[key].append((node, via, kind == status_role))

        viewport = self.geometry()
        evidence = {}
        state = self.atspi.StateType.SHOWING
        for key, candidates in matches.items():
            # WebKit can expose both a live status container and its text
            # child. When both express the exact same fixed status, verify
            # their parent/child relationship before treating them as one.
            statuses = [(node, via) for node, via, is_status in candidates if is_status]
            if expected[key][2] and len(statuses) == 1 and len(candidates) > 1:
                status_node = statuses[0][0]
                if all(node.get_parent() == status_node for node, _, is_status in candidates if not is_status):
                    candidates = [(status_node, statuses[0][1], True)]
            require(len(candidates) <= 1, "ambiguous-owned-text-witness")
            fact = {"projection": "none", "showing": False, "inViewport": False}
            if candidates:
                node, source, _ = candidates[0]
                fact["projection"] = source
                fact["showing"] = bool(node.get_state_set().contains(state))
                component = node.get_component_iface()
                if fact["showing"] and viewport and component:
                    box = component.get_extents(self.atspi.CoordType.SCREEN)
                    left, top, width, height = viewport
                    fact["inViewport"] = (box.width > 0 and box.height > 0 and box.x < left + width
                        and box.y < top + height and box.x + box.width > left and box.y + box.height > top)
            evidence[key] = fact
        return evidence

    def control(self, text, *roles, timeout=15):
        return wait_for(lambda: self.find_control(text, roles), "expected-owned-control", timeout)

    def disclosure(self, label, *, timeout=15):
        # For WebKitGTK >= 2.54 the active HTML summary can be AT-SPI
        # UNKNOWN, not a button. Never generalize UNKNOWN to other controls.
        from models_installed import role_set
        role, state = self.atspi.Role, self.atspi.StateType
        ordinary = role_set(role, "PUSH_BUTTON", "TOGGLE_BUTTON", "DISCLOSURE_TRIANGLE",
                            "TREE_ITEM", "CHECK_BOX")
        names = (label, "Inference⌄", "Inference ⌄") if label == "Inference" else (label,)

        def lookup():
            facts = {"namedRole": False, "summaryTag": False, "summaryLabel": False, "showingFocusable": False}
            self.evidence["lastDisclosure"] = facts

            def match(node):
                kind = node.get_role()
                if kind in ordinary:
                    if self.visible_text(node) not in names:
                        return False
                    facts["namedRole"] = True
                elif kind == role.UNKNOWN:
                    attrs = node.get_attributes()
                    if attrs.get("toolkit") != "WebKitGTK" or attrs.get("tag") != "summary":
                        return False
                    facts["summaryTag"] = True
                    title = self.visible_text(node)
                    if not title:
                        # A port may expose the Summary label as one direct
                        # static child rather than as accessible name.
                        count = node.get_child_count()
                        require(0 <= count <= 8, "owned-summary-children-bound")
                        children = [node.get_child_at_index(i) for i in range(count)]
                        text = role_set(role, "TEXT", "STATIC", "LABEL", "PARAGRAPH")
                        parts = [self.visible_text(child) for child in children if child and child.get_role() in text]
                        title = " ".join(part for part in parts if part)
                    if title not in names:
                        return False
                    facts["summaryLabel"] = True
                else:
                    return False
                states = node.get_state_set()
                ready = all(states.contains(flag) for flag in (state.SHOWING, state.FOCUSABLE, state.ENABLED))
                facts["showingFocusable"] |= ready
                return ready

            return self.find_control(label, (), predicate=match)

        return wait_for(lookup, "expected-owned-disclosure", timeout)

    def assert_target(self):
        self.assert_window_owner()
        self.assert_a11y_proxy()
        require(self.focused(), "owned-window-input-boundary")

    def click(self, text, *roles):
        self.click_node(self.control(text, *roles))

    def click_node(self, node, *, recheck=None):
        self.assert_target()
        component = require(node.get_component_iface(), "accessible-control-position-unavailable")
        # Standard accessibility scroll brings the real control onscreen; it
        # cannot activate the action. Genuine XTest delivers every business click.
        component.scroll_to(self.atspi.ScrollType.ANYWHERE)
        self.assert_target()
        rect = component.get_extents(self.atspi.CoordType.SCREEN)
        x, y = rect.x + rect.width // 2, rect.y + rect.height // 2
        left, top, width, height = require(self.geometry(), "workbench-viewport-lost")
        require(rect.width > 0 and rect.height > 0 and left < x < left + width and top < y < top + height,
                "accessible-control-not-in-owned-window")
        if recheck is not None:
            recheck((rect.x, rect.y, rect.width, rect.height))
        self.x("mousemove", str(x), str(y), "click", "1")

    def keys(self, *keys):
        self.assert_target()
        self.x("key", "--clearmodifiers", *keys)

    def select(self, label, index):
        field = self.control(label, self.atspi.Role.COMBO_BOX)
        self.assert_target()
        component = require(field.get_component_iface(), "accessible-picker-position-unavailable")
        component.scroll_to(self.atspi.ScrollType.ANYWHERE)
        require(component.grab_focus(), "accessible-picker-focus-unavailable")
        # Pick in the closed, focused control with real hardware-equivalent
        # key events; do not direct input to an unowned GTK popup XID.
        self.keys("Home", *(["Down"] * index))


def read_receipt(stage, operation):
    path = stage / f"{operation}.json"
    if not path.is_file():
        return None
    try:
        require(path.stat().st_size <= 4096, "companion-receipt-bound")
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    require(value.get("kind") == operation, "wrong-genuine-companion-receipt")
    return value


def require_schema(stage, schema, phase, supported):
    kind = f"schema-{schema}-{phase}"
    witness = wait_for(lambda: read_receipt(stage, kind), "genuine-cli-options-schema-unverified", 12)
    expected = {"kind": kind, "supported": supported, "exitCode": 0 if supported else 2, "readOnly": True}
    require(witness == expected, "wrong-genuine-options-schema-receipt")


def no_install(stage):
    require(not (stage / "named.started").exists() and not (stage / "bootstrap").exists(),
            "installer-started-before-confirmation")
    require(not (stage / "unexpected-invocation.json").exists(), "unexpected-companion-invocation")


def check_receipt(operation, raw, companion_mode):
    """Retain only the closed, already independently checked CLI facts."""
    require(isinstance(raw, dict) and raw.get("kind") == operation, "host-check-companion-kind")
    if operation == "benchmark":
        succeed, elapsed = raw.get("success"), raw.get("durationMs")
        require(type(succeed) is bool and type(elapsed) is int and 0 <= elapsed < 2**53
                and raw.get("name") == "gpu-capability" and type(raw.get("exitCode")) is int
                and raw["exitCode"] == (0 if succeed else 1), "host-check-companion-benchmark-shape")
        return {key: raw[key] for key in ("kind", "name", "success", "exitCode", "durationMs")}
    expected = {
        "core": ("full", 6),
        "enhanced": ("enhanced", 24 if companion_mode == "combined" else 23),
        "build": ("build", 9),
    }
    mode, items = expected[operation]
    detected, missing, code = (raw.get(key) for key in ("detected", "missing", "exitCode"))
    require(raw.get("mode") == mode and type(raw.get("items")) is int and raw["items"] == items
            and type(detected) is int and type(missing) is int
            and 0 <= detected <= items and 0 <= missing <= items and detected + missing == items
            and type(code) is int and code == (1 if missing else 0), "host-check-companion-verify-shape")
    return {key: raw[key] for key in ("kind", "mode", "items", "detected", "missing", "exitCode")}


def verify_visible_result(window, heading, operation, result, checkpoint):
    from models_installed import role_set

    roles = window.atspi.Role
    text = role_set(roles, "TEXT", "STATIC", "LABEL", "PARAGRAPH", "STATUS_BAR")
    heading_roles = role_set(roles, "HEADING")
    section_roles = role_set(roles, "LANDMARK", "SECTION")
    buttons = role_set(roles, "PUSH_BUTTON")
    step = "host-check-" + operation + "-visible-"
    report = window.evidence.setdefault("hostCheckVisibility", {})[operation] = {
        "companion": result, "heading": False, "resultSection": False, "observedResult": False,
    }
    checkpoint(step + "heading")

    def owned_heading():
        return window.find_control(heading, heading_roles)

    wait_for(owned_heading, "host-check-result-heading-missing")
    report["heading"] = True
    checkpoint(step + "section")

    def owned_result_section():
        parent = owned_heading()
        for _ in range(6):
            if parent is None:
                return None
            if (parent.get_role() in section_roles and window.visible_text(parent) == heading):
                return parent
            parent = parent.get_parent()
        return None

    wait_for(owned_result_section, "host-check-result-section-missing")
    report["resultSection"] = True
    if operation == "benchmark":
        outcome = "Command finished" if result["success"] else "Benchmark did not complete"
        count = f"CLI-reported duration: {result['durationMs']} ms."
    else:
        outcome = "Components not detected" if result["missing"] else "Command finished"
        count = f"{result['detected']} detected · {result['missing']} not detected"
    expected = {
        "settled": ("Run this check again", buttons, False),
        "heading": (heading, heading_roles, False),
        "outcome": (outcome, text, True),
        "counts" if operation != "benchmark" else "duration": (count, text, True),
        "exit": (f"This operation did not install or update software. Exit code: {result['exitCode']}.", text, True),
        "genericFailure": ("Check failed", text, True),
        "unknownTarget": ("The execution target could not be identified. Refresh the connection.", text, True),
    }
    required = [key for key in expected if key not in ("genericFailure", "unknownTarget")]
    checkpoint(step + "settled")
    scrolled = False

    def settled():
        nonlocal scrolled
        current = owned_result_section()
        if current is None:
            checkpoint(step + "section")
            return False
        # The same named section may be repainted by the running → settled
        # transition. Scope each fresh sample; never search another region.
        facts = window.fixed_text_witnesses(expected, subtree=current)
        report["facts"] = facts
        # The Retry button can be physically below a long component list.
        # It anchors the settled result but does not have to fit on screen.
        if facts["settled"]["projection"] == "none":
            checkpoint(step + "settled")
            return False
        if not scrolled:
            title = owned_heading()
            if title is None:
                checkpoint(step + "heading")
                return False
            window.assert_target()
            component = require(title.get_component_iface(), "host-check-result-no-owned-component")
            component.scroll_to(window.atspi.ScrollType.TOP_EDGE)
            scrolled = True
            return False
        require(not facts["genericFailure"]["showing"] and not facts["unknownTarget"]["showing"],
                "host-check-result-conflicting-terminal-state")
        for key in required[1:]:
            fact = facts[key]
            if not fact["showing"] or not fact["inViewport"]:
                checkpoint(step + key)
                return False
        return True

    wait_for(settled, "host-check-required-visible-fact-not-proved")
    report["observedResult"] = True


MANUAL_ADVANCED_NOTE = "Your advanced choices remain in Desktop. The manual command does not pass them."


def webkit_element(node, tag, *, element_id=None):
    attrs = node.get_attributes()
    return (attrs.get("toolkit") == "WebKitGTK" and attrs.get("tag") == tag
            and (element_id is None or attrs.get("id") == element_id))


def named_review_dialog(window):
    window.assert_target()
    return window.find_control("", (), predicate=lambda node: (
        node.get_role() == window.atspi.Role.DIALOG and webkit_element(node, "dialog")
        and node.get_state_set().contains(window.atspi.StateType.SHOWING)
        and window.visible_text(node) == "Review installation"
    ))


def named_review_control(window, text, roles, *, dialog=None):
    if dialog is None:
        dialog = named_review_dialog(window)
    if dialog is None:
        return None
    matches = [node for node in window.owned_nodes(dialog)
               if node.get_role() in roles and window.visible_text(node) == text]
    require(len(matches) <= 1, "ambiguous-owned-review-control")
    return matches[0] if matches else None


def read_review_command(window, dialog, expected):
    """Read only the exact, single source-bound code node in the owned list."""
    roles = window.atspi.Role
    lists = [node for node in window.owned_nodes(dialog) if node.get_role() == roles.LIST
             and webkit_element(node, "ol", element_id="host-op-command-list")
             and window.visible_text(node) == "Exact command"]
    require(len(lists) <= 1, "ambiguous-owned-review-command-list")
    if not lists:
        return None
    ordered = lists[0]
    children = ordered.get_child_count()
    if children == 0:  # The engine can register a newly rendered list before its contents.
        return None
    require(children == 1, "expected-single-owned-review-command")
    item = ordered.get_child_at_index(0)
    if item is None:
        return None
    require(item.get_role() == roles.LIST_ITEM and webkit_element(item, "li")
            and item.get_parent() == ordered, "expected-owned-review-command-item")
    # WebKitGTK's Code semantic maps to Section, not a generic text role.
    # Only that role with actual HTML <code> and the exact list ancestry is
    # given a bounded Text read. No Section elsewhere is treated as a command.
    nodes = [node for node in window.owned_nodes(item) if webkit_element(node, "code")]
    require(len(nodes) <= 1, "ambiguous-owned-review-command")
    if not nodes:
        return None
    code = nodes[0]
    require(code.get_role() == roles.SECTION and code.get_parent() == item,
            "expected-owned-review-code")
    text_node = code
    text = text_node.get_text_iface()
    if not text:
        # A renderer can project a single text child rather than Text on Code.
        child = code.get_child_at_index(0) if code.get_child_count() == 1 else None
        if (child and child.get_parent() == code
                and child.get_role() in (roles.STATIC, roles.TEXT)):
            text_node = child
            text = text_node.get_text_iface()
    if not text:
        return None
    count = text.get_character_count()
    require(0 < count <= 180, "owned-review-command-bound")
    line = window.atspi.Text.get_text(text, 0, count) or ""
    require(line == expected, "wrong-owned-review-command")
    return code, text_node, text, count


def require_same_review(window, dialog):
    require(named_review_dialog(window) == dialog, "owned-install-review-changed")


def review_rect(window, node):
    component = node.get_component_iface()
    if component is None:
        return None
    box = component.get_extents(window.atspi.CoordType.SCREEN)
    return box.x, box.y, box.width, box.height


def inside_review(window, dialog, box):
    if box is None:
        return False
    x, y, width, height = box
    viewport = require(window.geometry(), "workbench-viewport-lost")
    clip = review_rect(window, dialog)
    # This specific source-bound dialog is itself the scrolling container.
    # Filter the range against both its reported bounds and the owned window.
    return width > 0 and height > 0 and clip is not None and all(
        left <= x and top <= y and x + width <= left + w and y + height <= top + h
        for left, top, w, h in (viewport, clip)
    )


def exact_review_command(window, expected, *, dialog=None):
    """Report exact accessible text with native text-range bounds, not glyph pixels."""
    if dialog is None:
        dialog = named_review_dialog(window)
        if dialog is None:
            return None
    else:
        require_same_review(window, dialog)
    command = read_review_command(window, dialog, expected)
    if command is None:
        return None
    code, text_node, text, count = command
    api = window.atspi
    component = require(code.get_component_iface(), "owned-review-command-position-unavailable")

    def visible():
        require_same_review(window, dialog)
        states = text_node.get_state_set()
        if not states.contains(api.StateType.VISIBLE) or not states.contains(api.StateType.SHOWING):
            return False
        # A range can span wrapped lines. Do not infer visible characters
        # from the component box or aria name, and do not assume one line.
        box = api.Text.get_range_extents(text, 0, count, api.CoordType.SCREEN)
        return box is not None and inside_review(window, dialog, (box.x, box.y, box.width, box.height))

    if not visible():
        component.scroll_to(api.ScrollType.ANYWHERE)
        if not visible():
            return None
    return code


def review_action(window, dialog, label, *, showing=False):
    require_same_review(window, dialog)
    node = named_review_control(window, label, (window.atspi.Role.PUSH_BUTTON,), dialog=dialog)
    if node is None or not webkit_element(node, "button"):
        return None
    state = node.get_state_set()
    flags = window.atspi.StateType
    return node if (all(state.contains(flag) for flag in (flags.VISIBLE, flags.ENABLED, flags.SENSITIVE))
                    and (not showing or state.contains(flags.SHOWING))) else None


def use_review_action(window, review, label, *, before_click=None):
    dialog, expected, code = review
    node = wait_for(lambda: review_action(window, dialog, label), "owned-review-action-not-ready")

    def recheck(click_box):
        # Initial review saw the command range; scrolling to the action can
        # clip that range. Re-read the same Code identity and literal now,
        # without scrolling away from the button or trusting another modal.
        require_same_review(window, dialog)
        command = read_review_command(window, dialog, expected)
        require(command is not None and command[0] == code, "owned-install-review-command-changed")
        require(review_action(window, dialog, label, showing=True) == node and review_rect(window, node) == click_box
                and inside_review(window, dialog, click_box), "owned-review-action-moved-or-unavailable")
        if before_click is not None:
            before_click()

    window.click_node(node, recheck=recheck)


def operate(win, stage, companion_mode, checkpoint):
    roles = win.atspi.Role
    text_roles = (roles.TEXT, roles.STATIC, roles.LABEL, roles.PARAGRAPH, roles.STATUS_BAR)
    checkpoint("checks-navigation")
    win.click("Checks", roles.LINK)
    win.control("System checks", roles.HEADING)
    results = {}
    for operation, picker, index, launch, heading in OPERATIONS:
        step = "host-check-" + operation
        checkpoint(step + "-picker")
        win.select(picker, index)
        checkpoint(step + "-invoke")
        win.click(launch, roles.PUSH_BUTTON)
        checkpoint(step + "-receipt")
        raw = wait_for(lambda: read_receipt(stage, operation), "genuine-companion-unverified", 95)
        result = check_receipt(operation, raw, companion_mode)
        verify_visible_result(win, heading, operation, result, checkpoint)
        results[operation] = {**result, "observedResult": True}
    checkpoint("named-environment-input")
    win.select("Installer environment", 1)
    win.click("Environment name", roles.ENTRY, roles.TEXT)
    win.assert_target()
    win.x("type", "--clearmodifiers", ENV_NAME)

    def select_advanced():
        checkpoint("advanced-options-input")
        win.click_node(win.disclosure("Advanced installer settings"))
        win.select("ONNX installation method", 1)  # explicit MIGraphX
        win.select("MIGraphX wheel version", 2)     # 1.27.1, not the default marker
        win.select("vLLM version lag", 1)          # explicit 0, not inherit
        win.select("vLLM minimum release age", 4)  # 30 days
        win.control("4 advanced choices to check in this review.", *text_roles)

    supported = companion_mode == "combined"

    def preview(index):
        step = f"named-review-{index}-"
        facts = win.evidence.setdefault("namedReviewVisibility", {})[str(index)] = {}
        checkpoint(step + "trigger")
        trigger = win.control("Review install plan", roles.PUSH_BUTTON)
        (stage / f"preview-{index}-expected").touch(exist_ok=False)
        checkpoint(step + "activate")
        win.click_node(trigger)
        checkpoint(step + "dialog")
        dialog = wait_for(lambda: named_review_dialog(win), "expected-owned-install-review")
        wait_for(lambda: named_review_control(win, "Review installation", (roles.HEADING,), dialog=dialog),
                 "expected-owned-install-review-heading")
        facts["dialog"] = True
        checkpoint(step + "target-schema")
        require_schema(stage, "target", f"preview-{index}", supported)
        facts["targetSchemaSupported"] = supported
        if supported:
            checkpoint(step + "options-schema")
            require_schema(stage, "options", f"preview-{index}", True)
            facts["optionsSchemaSupported"] = True
        else:
            checkpoint(step + "manual-guidance")
            wait_for(lambda: named_review_control(win, "Manual install with this CLI", (roles.HEADING,)),
                     "owned-manual-install-guidance-missing")
            facts["manualGuidance"] = True
            leaves_options = named_review_control(win, MANUAL_ADVANCED_NOTE, text_roles)
            if index == 2 and not leaves_options:
                leaves_options = wait_for(lambda: named_review_control(win, MANUAL_ADVANCED_NOTE, text_roles),
                                          "owned-advanced-manual-warning-missing")
            require(bool(leaves_options) == (index == 2), "wrong-owned-manual-advanced-state")
            facts["advancedOptionsNotApplied"] = bool(leaves_options)
        checkpoint(step + "command")
        expected = ADVANCED_COMMAND if supported else MANUAL_COMMAND
        code = wait_for(lambda: exact_review_command(win, expected, dialog=dialog),
                        "expected-owned-visible-exact-install-command")
        facts["exactCommand"] = True
        facts["commandWitness"] = "exact-atspi-text-range-within-dialog"
        checkpoint(step + "actions")
        if not supported:
            require(not named_review_control(win, "Open terminal", (roles.PUSH_BUTTON,), dialog=dialog),
                    "unattested-plan-exposed-terminal")
            facts["terminalOffered"] = False
        no_install(stage)
        return dialog, expected, code

    def close(review, button, index):
        checkpoint(f"named-review-{index}-close")
        use_review_action(win, review, button)
        wait_for(lambda: not named_review_dialog(win), "review-did-not-close")
        no_install(stage)

    if not supported:
        # Check both ordinary omission and real advanced choices against the
        # same locked CLI. Manual plans are useful but never terminal authority.
        close(preview(1), "Close", 1)
        select_advanced()
        close(preview(2), "Close", 2)
        require(not list(stage.glob("schema-options-*.json"))
                and not list(stage.glob("schema-*-terminal.json")), "unexpected-unattested-install-probe")
        return {"checks": results, "named": {"kind": "named", "mode": "manualOnly",
                "ordinaryManualPlanObserved": True, "advancedManualPlanObserved": True,
                "targetSchemaSupported": False, "targetProbes": 2, "optionsProbes": 0,
                "terminalHandoff": False, "createdEnvironment": False, "settingsWritten": False}}

    select_advanced()
    close(preview(1), "Cancel", 1)
    review = preview(2)
    checkpoint("approved-terminal")
    use_review_action(win, review, "Open terminal",
                      before_click=lambda: (stage / "confirm-input-expected").touch(exist_ok=False))
    require_schema(stage, "target", "launch-gate", True)
    require_schema(stage, "options", "launch-gate", True)
    require_schema(stage, "target", "terminal", True)
    require_schema(stage, "options", "terminal", True)
    named = wait_for(lambda: read_receipt(stage, "named"), "real-terminal-bootstrap-unverified", 30)
    require(named == {"kind": "named", "exitCode": 1, "interactive": True, "exactNamedTarget": True,
                      "advancedArgvMatched": True, "createdEnvironment": False, "settingsWritten": False}
            and not (stage / "named-before-test-confirm.json").exists()
            and not (stage / "unexpected-invocation.json").exists(), "wrong-genuine-install-receipt")
    return {"checks": results, "named": {**named, "mode": "combined", "cancelledPlanWasInert": True,
             "observedExactCommand": True, "targetSchemaSupported": True, "targetProbes": 4,
             "optionsProbes": 4, "terminalRecheckedSchemas": True}}


def receipt(options):
    return {"schemaVersion": 3, "package": options.package, "status": "unverified",
            "mode": options.mode, "packageSource": options.package_source, "companionSource": options.companion_source}


def app_leader_reaped(process):
    # Only the exact private_app Popen object can report its reaped leader.
    # Its descendants may legitimately still await the outer subreaper.
    return process is not None and type(process.returncode) is int


def attest_application_closed(report, session_closed):
    # Only called by an outer controller after native_child's subreaper has
    # exited. A child cannot grant itself a whole-application receipt.
    report.pop("ownedApplicationClosed", None)
    if session_closed is True and report.get("ownedApplicationLeaderReaped") is True:
        report["ownedApplicationClosed"] = True
        return True
    return False


def require_private_display(workspace):
    # This child gets a new private Xvfb and session bus, never a user DISPLAY.
    display = require(re.fullmatch(r":(\d+)(?:\.0)?", os.environ.get("DISPLAY", "")), "private-display")
    auth = Path(os.environ.get("XAUTHORITY", "/nonexistent")).resolve()
    require((Path("/tmp/.X11-unix") / ("X" + display[1])).is_socket()
            and re.match(r"^unix:path=", os.environ.get("DBUS_SESSION_BUS_ADDRESS", ""))
            and auth.is_relative_to(workspace) and auth.is_file(), "private-display-or-bus")


def private_atspi(checkpoint):
    checkpoint("atspi-binding")
    try:
        import gi
        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi, GLib
    except (ImportError, ValueError):
        raise Unverified("private-atspi-unavailable") from None
    checkpoint("atspi-private-bus")
    require(Atspi.init() == 0, "private-atspi-init")
    Atspi.set_timeout(2000, 8000)
    return Atspi, GLib.Error


def write_report(output, report):
    # Exclusive output: cannot replace another result or follow a symlink.
    with output.open("x", encoding="ascii") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def durable_host_report(stream, output, report):
    json.dump(report, stream, indent=2)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
    directory = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def probe(options, workspace):
    from native_session_supervisor import private_app

    report = receipt(options)
    glib_error = ()
    process = None

    def checkpoint(stage):
        report["stage"] = stage

    try:
        checkpoint("private-session")
        stage = workspace / "package"
        require(stage.is_dir(), "private-package-stage-missing")
        confinement = exact_package_support()
        require_private_display(workspace)
        checkpoint("package-and-companion-checksum")
        try:
            report["artifactSha256"] = confinement.checked_archive(options.bundle)
        except (confinement.Unverified, OSError):
            raise Unverified("artifact-checksum") from None
        report["cliSha256"] = sha256(options.cli)
        require(report["cliSha256"] == options.cli_sha256, "wrong-source-built-companion")
        command, env, owned_app, commits = launch_package(confinement, options.package, options.bundle, stage, checkpoint)
        if commits:
            report["flatpakCommit"], report["runtimeCommit"] = commits
        Atspi, glib_error = private_atspi(checkpoint)
        checkpoint("native-app-launch")
        with private_app(command, env) as process:
            window = NativeWindow(Atspi, confinement, process, owned_app, checkpoint,
                                  package=options.package, commits=commits, evidence=report)
            if options.qualify_models:
                from models_installed import operate as qualify_models
                report["modelLibrary"] = qualify_models(
                    window, workspace, stage, options.package, env, checkpoint, require, wait_for,
                )
            if options.qualify_inference_at is not None:
                from inference_installed import operate as qualify_inference
                report["inference"] = qualify_inference(
                    window, workspace, stage, options.package, env, checkpoint, require, wait_for,
                )
            report.update(operate(window, stage, options.mode, checkpoint))
        checkpoint("complete")
        report.update(status="verified", inputMethod="private-native-x11-xtest",
                      displayProof="owned window and accessible visible result",
                      installedComponents=False, privilegeChanges=False)
    except Unverified as error:
        report["reason"] = str(error)  # This local class is raised only with fixed reason codes.
    except Exception as error:
        report["reason"] = exception_reason(error, glib_error)
    if process is not None:
        report["ownedApplicationLeaderReaped"] = app_leader_reaped(process)
    if report["status"] == "verified" and report.get("ownedApplicationLeaderReaped") is not True:
        report.update(status="unverified", reason="private-native-app-leader-reap-unproved")
    write_report(options.output, report)
    return 0 if report["status"] == "verified" else 1


def session_environment(options, workspace, *, market=False):
    stage = workspace / "package"
    stage.mkdir(mode=0o700)
    if market:
        fixture = fixture_environment(stage)
        for path in fixture.values():
            Path(path).mkdir(mode=0o700)
    else:
        fixture = set_up_fixture(stage, options.cli, options.mode)
    private_dirs = {key: workspace / leaf for key, leaf in (
        ("XDG_RUNTIME_DIR", "runtime"), ("XDG_CONFIG_HOME", "config"),
        ("XDG_CACHE_HOME", "cache"), ("TMPDIR", "tmp")
    )}
    if options.package == "appimage":
        private_dirs["XDG_DATA_HOME"] = workspace / "data"
    for folder in private_dirs.values():
        folder.mkdir(mode=0o700)
    env = {"LANG": "C.UTF-8", "PATH": "/usr/bin:/bin", "RUSTY_QA_PRIVATE_DESKTOP": str(workspace),
           **{key: str(value) for key, value in private_dirs.items()}, **fixture}
    if options.package == "flatpak":
        env["XDG_DATA_HOME"] = str(options.flatpak_data_home)
    return env


def private_flatpak_data(path):
    info = path.lstat()
    actual_user_data = (Path(os.environ.get("XDG_DATA_HOME") or
                             str(Path(os.environ["HOME"]) / ".local/share"))).resolve()
    require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
            and info.st_uid == os.geteuid() and path.resolve() != actual_user_data,
            "flatpak-deployment-must-be-private")
    return path.resolve(strict=True)


def supervisor_fallback(options):
    return {**receipt(options), "stage": "private-supervisor",
            "reason": "private-native-display-did-not-produce-receipt"}


def native_child(options, workspace, output, *, binding=None):
    market = binding is not None
    env = session_environment(options, workspace, market=market)
    # The distinct session starts X first so its D-Bus activation
    # environment also uses the actual private display and Xauthority.
    args = ["/usr/bin/xvfb-run", "-a", "-s", "-screen 0 1920x1080x24 -nolisten tcp",
            "/usr/bin/dbus-run-session", "--", sys.executable, "-B", __file__,
            options.package, str(options.bundle), str(options.cli), options.cli_sha256,
            str(output), "--package-source", options.package_source, "--mode", options.mode,
            "--private-workspace", str(workspace)]
    if market:
        args.extend(("--private-marketplace", "--qualify-marketplace-at", options.qualify_marketplace_at))
    else:
        if options.mode != "same-sha":
            args.extend(("--companion-source", options.companion_source))
        if options.qualify_models:
            args.append("--qualify-models")
        if options.qualify_inference_at is not None:
            args.extend(("--qualify-inference-at", options.qualify_inference_at))
    from native_session_supervisor import signal_handle

    supervisor = [sys.executable, "-B", HERE / "native_session_supervisor.py", str(os.getpid()),
                  "180" if market else "540", *args]
    try:
        with subprocess.Popen(supervisor, env=env, stdin=subprocess.PIPE if market else subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True) as process:
            handle = os.pidfd_open(process.pid)
            try:
                try:
                    data, _ = process.communicate(json.dumps(binding).encode("ascii") if market else None)
                except KeyboardInterrupt:
                    signal_handle(handle, signal.SIGTERM)
                    process.communicate()
                    raise
            finally:
                os.close(handle)
            facts = json.loads(data) if len(data) <= 256 else None
            require(process.returncode == 0 and isinstance(facts, dict)
                    and type(facts.get("closed")) is bool and type(facts.get("exitCode")) is int,
                    "private-native-session-receipt")
            return facts["exitCode"], facts["closed"]
    except (OSError, ValueError, Unverified):
        return 1, False


def child_receipt(path, capacity):
    with path.open("rb") as stream:
        raw = stream.read(capacity + 1)
    require(len(raw) <= capacity, "private-receipt-size-unproved")
    report = json.loads(raw)
    require(isinstance(report, dict), "private-receipt-type-unproved")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", choices=("appimage", "flatpak"))
    parser.add_argument("bundle", type=Path)
    parser.add_argument("cli", type=Path)
    parser.add_argument("cli_sha256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--package-source", required=True, help="exact package source commit")
    parser.add_argument("--mode", choices=("same-sha", "combined"), default="same-sha")
    parser.add_argument("--companion-source", help="required only for locally owner-approved combined qualification")
    parser.add_argument("--flatpak-data-home", type=Path, help="private 0700 XDG deployment for the exact Flatpak")
    parser.add_argument("--qualify-models", action="store_true",
                        help="also check the installed Models UI and prove its real private store scope")
    parser.add_argument("--qualify-inference-at", metavar="EXACT_PACKAGE_SHA",
                        help="also check the installed read-only inference routes for this exact package source")
    parser.add_argument("--qualify-marketplace-at", metavar="EXACT_PACKAGE_SHA",
                        help="one non-gating live public Hub metadata check in this exact Ubuntu 26 AppImage")
    parser.add_argument("--private-workspace", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--private-marketplace", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if (not sys.platform.startswith("linux") or os.geteuid() == 0
            or not re.fullmatch(r"[0-9a-f]{64}", options.cli_sha256)):
        parser.error("requires an ordinary Linux user and the source build receipt SHA-256")
    same = options.mode == "same-sha"
    if not re.fullmatch(r"[0-9a-f]{40}", options.package_source):
        parser.error("provide the exact package source commit")
    if options.qualify_inference_at is not None:
        from inference_installed import selected_source
        if not selected_source(options.qualify_inference_at, options.package_source):
            parser.error("installed inference qualification requires the exact package source")
    if options.qualify_marketplace_at is not None:
        from marketplace_installed import selected_source
        if not selected_source(options.qualify_marketplace_at, options.package_source,
                               options.package, options.mode):
            parser.error("live Marketplace qualification requires the exact same-source AppImage")
    if same and options.companion_source is not None:
        parser.error("same-sha mode builds its companion from the package source")
    if not same and (not re.fullmatch(r"[0-9a-f]{40}", options.companion_source or "")
                     or options.companion_source == options.package_source):
        parser.error("combined mode requires a distinct approved companion source commit")
    if same:
        options.companion_source = options.package_source
    options.bundle = options.bundle.resolve(strict=True)
    options.cli = options.cli.resolve(strict=True)
    options.output = Path(os.path.abspath(options.output))
    if options.private_marketplace and (not options.private_workspace or options.qualify_marketplace_at is None):
        parser.error("the optional Marketplace child requires the approved private supervisor")
    if options.private_workspace:
        workspace = options.private_workspace.resolve(strict=True)
        if os.environ.get("RUSTY_QA_PRIVATE_DESKTOP") != str(workspace):
            parser.error("use the outer runner to allocate a private display")
        if options.private_marketplace:
            from marketplace_qualification import child
            return child(sys.modules[__name__], options, workspace, sys.stdin.buffer)
        return probe(options, workspace)
    if options.output.exists() or options.output.is_symlink():
        parser.error("a new evidence path is required")
    if (options.package == "flatpak") != (options.flatpak_data_home is not None):
        parser.error("Flatpak requires its explicit private deployment; AppImage does not use one")
    if options.flatpak_data_home:
        try:
            options.flatpak_data_home = private_flatpak_data(options.flatpak_data_home)
        except (OSError, Unverified):
            parser.error("supply the private, owned 0700 Flatpak deployment, not the regular user data directory")
    with options.output.open("x", encoding="ascii") as output:
        closed = False
        try:
            with tempfile.TemporaryDirectory(prefix="rusty-installed-host-") as temp:
                workspace = Path(temp)
                result = workspace / "host.json"
                exit_code, closed = native_child(options, workspace, result)
                report = child_receipt(result, 65536) if result.is_file() else supervisor_fallback(options)
        except (OSError, ValueError, Unverified):
            report, exit_code, closed = supervisor_fallback(options), 1, False
        application_closed = attest_application_closed(report, closed)
        if not closed:
            report["status"], exit_code = "unverified", 1
            report.setdefault("reason", "private-display-cleanup-unproved")
        elif report.get("status") == "verified" and not application_closed:
            report.update(status="unverified", reason="private-native-app-leader-reap-unproved")
            exit_code = 1
        elif exit_code and report.get("status") == "verified":
            report.update(status="unverified", reason="private-supervisor-nonzero")
        if options.qualify_marketplace_at is not None:
            from marketplace_qualification import pending_receipt
            report["externalMarketplace"] = pending_receipt()
        durable_host_report(output, options.output, report)
        info = os.fstat(output.fileno())
        identity = info.st_dev, info.st_ino
    if options.qualify_marketplace_at is not None:
        from marketplace_qualification import publish
        publish(sys.modules[__name__], options, report, closed, identity)
    return exit_code if report.get("status") == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
