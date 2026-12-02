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
    (root / "empty-path").mkdir(mode=0o700)
    (home / ".mlstack_env").write_text("# Enhanced ML Stack Environment Setup Script\n", encoding="ascii")
    bootstrap = root / "fail-python"
    bootstrap.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$QA_VENV_RECEIPT"\nexit 77\n', encoding="ascii")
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


def launch_package(confinement, mode, bundle, stage, cli, companion_mode):
    try:
        command, env, app_inode, _, commits = confinement.host_launch(mode, bundle, stage)
    except (confinement.Unverified, OSError, subprocess.SubprocessError):
        raise Unverified("exact-package-or-deployment") from None
    requested = set_up_fixture(stage, cli, companion_mode)
    if mode == "appimage":
        env.update(requested)
        return command, env, app_inode, None
    flatpak = "/usr/bin/flatpak"
    require(safe_permissions(flatpak), "flatpak-host-permissions")
    options = [f"--env={key}={value}" for key, value in requested.items()]
    # Verify the unmodified installed Flatpak bridge uses only the private
    # contract values before opening a workbench which could reach the CLI.
    try:
        bridge = run([flatpak, "run", "--user", *options, "--command=/usr/bin/flatpak-spawn", APP_ID,
                      "--host", "/usr/bin/printenv", "HOME", "CARGO_HOME"])
    except (OSError, subprocess.SubprocessError):
        raise Unverified("flatpak-private-home-unavailable") from None
    require(bridge.splitlines() == list(requested.values()), "flatpak-private-home-mismatch")
    return [flatpak, "run", "--user", *options, APP_ID], None, app_inode, commits


class NativeWindow:
    def __init__(self, atspi, confinement, process, app_inode):
        self.atspi, self.confinement, self.process, self.app_inode = atspi, confinement, process, app_inode
        self.owner = wait_for(self.find_owned_process, "exact-native-process")
        self.ticks = confinement.generation(self.owner)
        status = confinement.fields(confinement.bounded(self.owner / "status"))
        self.pid_domain = set(status["NSpid"].split())
        self.id = wait_for(self.find_window, "owned-visible-window")
        self.x("windowmove", self.id, "16", "16")
        self.x("windowsize", self.id, *map(str, DISPLAY_SIZE))
        self.x("windowfocus", self.id)
        wait_for(self.geometry, "workbench-viewport")
        wait_for(self.focused, "workbench-focus")
        self.application = wait_for(self.find_application, "owned-atspi-application", timeout=20)

    def x(self, *args):
        try:
            returned = run(["/usr/bin/xdotool", *args], timeout=4)
        except (OSError, subprocess.SubprocessError):
            raise Unverified("private-x-command") from None
        require(len(returned) <= 4096, "private-x-output-bound")
        return returned

    def find_owned_process(self):
        require(self.process.poll() is None, "native-app-exited")
        matches = [owned for owned in self.confinement.process_tree(self.process.pid)
                   if self.confinement.stable_executable(owned, self.app_inode)]
        require(len(matches) <= 1, "ambiguous-native-process")
        return matches[0] if matches else None

    def find_window(self):
        try:
            windows = run(["/usr/bin/xdotool", "search", "--onlyvisible", "--name", "^Rusty Stack$"]).splitlines()
        except subprocess.CalledProcessError as error:
            if error.returncode == 1:
                return None
            raise
        require(len(windows) <= 2 and all(re.fullmatch(r"[1-9]\d{0,9}", win) for win in windows), "unexpected-private-window")
        candidates = [win for win in windows if self.x("getwindowpid", win) in self.pid_domain]
        require(len(candidates) <= 1, "ambiguous-owned-x-window")
        return candidates[0] if candidates else None

    def geometry(self):
        lines = self.x("getwindowgeometry", "--shell", self.id).splitlines()
        fields = dict(line.split("=", 1) for line in lines if "=" in line)
        require(fields.get("WINDOW") == self.id, "owned-window-identity")
        left, top, width, height = (int(fields[key]) for key in ("X", "Y", "WIDTH", "HEIGHT"))
        return (left, top, width, height) if (width, height) == DISPLAY_SIZE and left >= 0 and top >= 0 else None

    def focused(self):
        return self.x("getwindowfocus", "-f") == self.id

    def find_application(self):
        registry = self.atspi.get_desktop(0)
        if registry is None:
            return None
        count = registry.get_child_count()
        require(0 <= count <= 12, "private-atspi-registry-bound")
        matching = []
        for i in range(count):
            app = registry.get_child_at_index(i)
            if app is not None and app.get_process_id() == int(self.owner.name):
                matching.append(app)
        require(len(matching) <= 1, "ambiguous-owned-atspi-application")
        return matching[0] if matching else None

    def visible_text(self, node):
        # Text/markup/diagnostics are never emitted. Avoid reading a large
        # text control when all witnesses are short fixed UI labels.
        label = node.get_name() or ""
        if not label and node.get_role() in (self.atspi.Role.TEXT, self.atspi.Role.STATIC,
                                              self.atspi.Role.LABEL, self.atspi.Role.PARAGRAPH):
            text = node.get_text_iface()
            if text:
                count = text.get_character_count()
                if 0 < count <= 180:
                    label = text.get_text(0, count)
        return " ".join(label.split()) if len(label) <= 180 else ""

    def find_control(self, text, roles):
        queue, seen, matches = [self.application], 0, []
        while queue:
            node = queue.pop()
            if node is None:
                continue
            seen += 1
            require(seen <= 1400, "owned-atspi-tree-bound")
            if node.get_role() in roles and self.visible_text(node) == text:
                matches.append(node)
            child_count = node.get_child_count()
            require(0 <= child_count <= 300, "owned-atspi-child-bound")
            queue.extend(node.get_child_at_index(index) for index in reversed(range(child_count)))
        require(len(matches) <= 1, "ambiguous-owned-control")
        return matches[0] if matches else None

    def control(self, text, *roles, timeout=15):
        return wait_for(lambda: self.find_control(text, roles), "expected-owned-control", timeout)

    def assert_target(self):
        require(self.confinement.generation(self.owner) == self.ticks
                and self.confinement.stable_executable(self.owner, self.app_inode)
                and self.x("getwindowpid", self.id) in self.pid_domain and self.focused(), "owned-window-input-boundary")

    def click(self, text, *roles):
        node = self.control(text, *roles)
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


def operate(win, stage, companion_mode):
    roles = win.atspi.Role
    text_roles = (roles.TEXT, roles.STATIC, roles.LABEL, roles.PARAGRAPH, roles.STATUS_BAR)
    win.click("Checks", roles.LINK)
    win.control("System checks", roles.HEADING)
    results = {}
    for operation, picker, index, launch, heading in OPERATIONS:
        win.select(picker, index)
        win.click(launch, roles.PUSH_BUTTON)
        result = wait_for(lambda: read_receipt(stage, operation), "genuine-companion-unverified", 95)
        win.control(heading, roles.HEADING)
        summary = ("Command finished" if result["success"] else "Check failed") if operation == "benchmark" else (
            "Components not detected" if result["missing"] else "Command finished")
        win.control(summary, *text_roles)
        if operation == "benchmark":
            win.control(f"CLI-reported duration: {result['durationMs']} ms.", *text_roles)
        else:
            win.control(f"{result['detected']} detected · {result['missing']} not detected", *text_roles)
        win.control(f"This operation did not install or update software. Exit code: {result['exitCode']}.", *text_roles)
        results[operation] = {**result, "observedResult": True}
    win.select("Installer environment", 1)
    win.click("Environment name", roles.ENTRY, roles.TEXT)
    win.assert_target()
    win.x("type", "--clearmodifiers", ENV_NAME)

    def select_advanced():
        win.click("Advanced installer settings", roles.TOGGLE_BUTTON, roles.PUSH_BUTTON)
        win.select("ONNX installation method", 1)  # explicit MIGraphX
        win.select("MIGraphX wheel version", 2)     # 1.27.1, not the default marker
        win.select("vLLM version lag", 1)          # explicit 0, not inherit
        win.select("vLLM minimum release age", 4)  # 30 days
        win.control("4 advanced choices to check in this review.", *text_roles)

    supported = companion_mode == "combined"

    def preview(index):
        win.control("Review install plan", roles.PUSH_BUTTON)
        (stage / f"preview-{index}-expected").touch(exist_ok=False)
        win.click("Review install plan", roles.PUSH_BUTTON)
        win.control("Review installation", roles.HEADING)
        require_schema(stage, "target", f"preview-{index}", supported)
        if supported:
            require_schema(stage, "options", f"preview-{index}", True)
            win.control(ADVANCED_COMMAND, *text_roles)
        else:
            win.control("Manual install with this CLI", roles.HEADING)
            win.control(MANUAL_COMMAND, *text_roles)
            win.control("Close", roles.PUSH_BUTTON)
            require(not win.find_control("Open terminal", (roles.PUSH_BUTTON,)),
                    "unattested-plan-exposed-terminal")
            require(not win.find_control(ADVANCED_COMMAND, text_roles), "unattested-plan-exposed-advanced-command")
        no_install(stage)

    def close(button):
        win.click(button, roles.PUSH_BUTTON)
        wait_for(lambda: not win.find_control("Review installation", (roles.HEADING,)), "review-did-not-close")
        no_install(stage)

    if not supported:
        # Check both ordinary omission and real advanced choices against the
        # same locked CLI. Manual plans are useful but never terminal authority.
        preview(1)
        close("Close")
        select_advanced()
        preview(2)
        close("Close")
        require(not list(stage.glob("schema-options-*.json"))
                and not list(stage.glob("schema-*-terminal.json")), "unexpected-unattested-install-probe")
        return {"checks": results, "named": {"kind": "named", "mode": "manualOnly",
                "ordinaryManualPlanObserved": True, "advancedManualPlanObserved": True,
                "targetSchemaSupported": False, "targetProbes": 2, "optionsProbes": 0,
                "terminalHandoff": False, "createdEnvironment": False, "settingsWritten": False}}

    select_advanced()
    preview(1)
    close("Cancel")
    preview(2)
    win.control("Open terminal", roles.PUSH_BUTTON)
    (stage / "confirm-input-expected").touch(exist_ok=False)
    win.click("Open terminal", roles.PUSH_BUTTON)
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


def probe(options, workspace):
    report = {"schemaVersion": 3, "package": options.package, "status": "unverified",
              "mode": options.mode, "packageSource": options.package_source, "companionSource": options.companion_source}
    try:
        stage = workspace / "package"
        stage.mkdir(mode=0o700)
        confinement = exact_package_support()
        # This child gets a freshly created private Xvfb and session bus, never
        # a user DISPLAY. Avoid debugger, renderer/Flatpak or accessibility policy changes.
        display = require(re.fullmatch(r":(\d+)(?:\.0)?", os.environ.get("DISPLAY", "")), "private-display")
        auth = Path(os.environ.get("XAUTHORITY", "/nonexistent")).resolve()
        require((Path("/tmp/.X11-unix") / ("X"+display[1])).is_socket()
                and re.match(r"^unix:path=", os.environ.get("DBUS_SESSION_BUS_ADDRESS", ""))
                and auth.is_relative_to(workspace) and auth.is_file(), "private-display-or-bus")
        try:
            report["artifactSha256"] = confinement.checked_archive(options.bundle)
        except (confinement.Unverified, OSError):
            raise Unverified("artifact-checksum") from None
        report["cliSha256"] = sha256(options.cli)
        require(report["cliSha256"] == options.cli_sha256, "wrong-source-built-companion")
        command, env, owned_app, commits = launch_package(confinement, options.package, options.bundle, stage, options.cli, options.mode)
        if commits:
            report["flatpakCommit"], report["runtimeCommit"] = commits
        try:
            import gi
            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi
            require(Atspi.init() == 0, "private-atspi-init")
            Atspi.set_timeout(2000, 8000)
        except (ImportError, ValueError):
            raise Unverified("private-atspi-unavailable") from None
        with confinement.ordinary_process(command, env) as process:
            window = NativeWindow(Atspi, confinement, process, owned_app)
            report.update(operate(window, stage, options.mode))
        report.update(status="verified", inputMethod="private-native-x11-xtest",
                      displayProof="owned window and accessible visible result",
                      installedComponents=False, privilegeChanges=False)
    except Unverified as error:
        report["reason"] = str(error)  # All custom messages above are static categories.
    except Exception:
        # Never publish raw accessibility labels, paths, kernel output or stderr.
        report["reason"] = "owned-native-qualification-unavailable"
    # Exclusive output: cannot replace another result or follow an output symlink.
    with options.output.open("x", encoding="ascii") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    return 0 if report["status"] == "verified" else 1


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
    parser.add_argument("--private-workspace", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if (not sys.platform.startswith("linux") or os.geteuid() == 0
            or not re.fullmatch(r"[0-9a-f]{64}", options.cli_sha256)):
        parser.error("requires an ordinary Linux user and the source build receipt SHA-256")
    same = options.mode == "same-sha"
    if not re.fullmatch(r"[0-9a-f]{40}", options.package_source):
        parser.error("provide the exact package source commit")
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
    if options.private_workspace:
        workspace = options.private_workspace.resolve(strict=True)
        if os.environ.get("RUSTY_QA_PRIVATE_DESKTOP") != str(workspace):
            parser.error("use the outer runner to allocate a private display")
        return probe(options, workspace)
    if options.output.exists() or options.output.is_symlink():
        parser.error("a new evidence path is required")
    with tempfile.TemporaryDirectory(prefix="rusty-installed-host-") as temp:
        workspace = Path(temp)
        runtime = workspace / "runtime"
        runtime.mkdir(mode=0o700)
        private_dirs = {key: workspace / leaf for key, leaf in (
            ("HOME", "observer-home"), ("XDG_CONFIG_HOME", "config"),
            ("XDG_CACHE_HOME", "cache"), ("TMPDIR", "tmp")
        )}
        for folder in private_dirs.values():
            folder.mkdir(mode=0o700)
        env = {"LANG": "C.UTF-8", "PATH": "/usr/bin:/bin", "XDG_RUNTIME_DIR": str(runtime),
               "RUSTY_QA_PRIVATE_DESKTOP": str(workspace), **{key:str(value) for key, value in private_dirs.items()}}
        if options.package == "flatpak":
            # Read the preinstalled user's exact deployment; keep the run's
            # HOME, config/cache, session bus and X cookie private.
            env["XDG_DATA_HOME"] = os.environ.get("XDG_DATA_HOME") or str(Path(os.environ["HOME"]) / ".local/share")
        else:
            data = workspace / "data"
            data.mkdir(mode=0o700)
            env["XDG_DATA_HOME"] = str(data)
        args = ["/usr/bin/dbus-run-session", "--", "/usr/bin/xvfb-run", "-a", "-s",
                "-screen 0 1920x1080x24 -nolisten tcp", sys.executable, "-B", __file__,
                options.package, str(options.bundle), str(options.cli), options.cli_sha256,
                str(options.output), "--package-source", options.package_source, "--mode", options.mode]
        if not same:
            args.extend(("--companion-source", options.companion_source))
        args.extend(("--private-workspace", str(workspace)))
        try:
            with subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, start_new_session=True) as process:
                try:
                    exit_code = process.wait(timeout=540)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)  # exact private X/DBus session only
                    process.wait(timeout=5)
                    exit_code = 1
        except OSError:
            exit_code = 1
        if not options.output.is_file():
            with options.output.open("x", encoding="ascii") as output:
                json.dump({"schemaVersion": 3, "package": options.package, "status": "unverified",
                           "reason": "private-native-display-did-not-produce-receipt"}, output)
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
