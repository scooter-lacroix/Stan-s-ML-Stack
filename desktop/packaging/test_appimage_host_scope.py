"""Exercise the existing host QA command order using only disposable test executables."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("verify-appimage-host.sh")
SCOPE = "appimage-qa-scope.json"
DISPATCH = """
import hashlib, json, os, sys
from pathlib import Path

command = Path(sys.argv[0]).name
args = sys.argv[1:]
if command == "fixture.AppImage":
    assert args == ["--appimage-extract"]
    Path("squashfs-root").mkdir()
elif command == "dbus-run-session":
    mode = "mapped" if "appimage_live.py" in args[5] else ("eager" if "LD_BIND_NOW=1" in args else "ordinary")
    assert args[:4] == ["--", "xvfb-run", "-a", "python3" if mode == "mapped" else "env"]
    if mode == "mapped":
        assert args[4] == "-B"
    else:
        assert args[4] == "APPIMAGE_EXTRACT_AND_RUN=1" and args[-1] == "--smoke-test"
    with open(os.environ["FIXTURE_ORDER"], "a") as order:
        order.write(mode + "\\n")
    if mode == os.environ["FIXTURE_STOP"]:
        sys.exit(7)
    if mode == "mapped":
        digest = hashlib.sha256(Path(args[6]).read_bytes()).hexdigest()
        Path(args[-1]).write_text(json.dumps({"appimage_sha256": digest}))
elif command == "python3":
    if args[:2] == ["-B", "-"]:
        os.execv(sys.executable, [sys.executable, *args])
    assert args[1].endswith("appimage_linkage.py")
elif command in {"cat", "uname", "getconf", "dpkg-query", "lscpu"}:
    pass  # Never read or print actual host diagnostics here.
else:
    raise AssertionError(command)
"""


class ScopeTests(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "geteuid") and os.geteuid() != 0, "QA requires ordinary user")
    def test_full_script_attaches_scope_only_on_pipeline_success(self):
        for stop in ("", "ordinary", "eager", "mapped"):
            with self.subTest(stop=stop), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                output = root / "output"
                output.mkdir()
                (output / SCOPE).write_text("stale positive note")
                bundle = root / "fixture.AppImage"
                bundle.write_text(f"#!{sys.executable}\n{DISPATCH}")
                bundle.chmod(0o700)
                commands = root / "bin"
                commands.mkdir()
                for name in ("dbus-run-session", "python3", "cat", "uname", "getconf", "dpkg-query", "lscpu"):
                    (commands / name).symlink_to(bundle)
                order = root / "order"
                manifest = root / "abi.json"
                manifest.touch()
                env = {
                    "PATH": f"{commands}:/usr/bin:/bin",
                    "FIXTURE_STOP": stop,
                    "FIXTURE_ORDER": str(order),
                }
                result = subprocess.run(
                    ["/bin/bash", str(SCRIPT.resolve()), str(bundle), str(manifest), str(output)],
                    env=env, timeout=10, capture_output=True, text=True,
                )
                steps = ["ordinary", "eager", "mapped"]
                self.assertEqual(order.read_text().splitlines(), steps[: steps.index(stop) + 1] if stop else steps)
                if stop:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((output / SCOPE).exists())
                    continue
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                receipt = json.loads((output / SCOPE).read_text())
                self.assertEqual(receipt["appimage_sha256"], hashlib.sha256(bundle.read_bytes()).hexdigest())
                self.assertEqual(receipt["launch_mode"], "extract-and-run")
                self.assertEqual(receipt["fuse_mount"], "not tested")
                self.assertIn("separate QA gate", receipt["renderer_confinement"])
                self.assertIn("separate QA gate", receipt["native_frame_pacing"])

    def test_host_identity_is_scoped_and_incomplete_does_not_erase_launch(self):
        snippet = SCRIPT.read_text().split("<<'APPIMAGE_QA_SCOPE'\n", 1)[1].removesuffix("APPIMAGE_QA_SCOPE\n")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mapped, target = root / "mapped.json", root / SCOPE
            args = ["-", str(mapped), str(target)]
            for release, arch, observed in [
                ({"ID": "ubuntu", "VERSION_ID": "26.04", "PRETTY_NAME": "do not export"}, "x86_64", ("ubuntu", "26.04", "x86_64")),
                ({"ID": "private-username", "VERSION_ID": "host.example"}, "unknown-host", (None, None, None)),
                (OSError("unavailable"), "x86_64", (None, None, "x86_64")),
            ]:
                with self.subTest(arch=arch), contextlib.ExitStack() as stack:
                    mapped.write_text(json.dumps({"appimage_sha256": "a" * 64}))
                    stack.enter_context(patch.object(sys, "argv", args))
                    options = {"side_effect": release} if isinstance(release, OSError) else {"return_value": release}
                    stack.enter_context(patch("platform.freedesktop_os_release", **options))
                    stack.enter_context(patch("platform.machine", return_value=arch))
                    exec(compile(snippet, str(SCRIPT), "exec"), {})
                    report = json.loads(target.read_text())
                    self.assertEqual(report["host"], dict(zip(("id", "version_id", "architecture"), observed)))
                    self.assertIs(report["host_identity_complete"], all(observed))
                    self.assertEqual(report["ordinary_launch"], "verified")
            target.unlink()
            mapped.write_text('{"appimage_sha256": "unbound"}')
            with patch.object(sys, "argv", args), self.assertRaisesRegex(SystemExit, "exact AppImage SHA-256"):
                exec(compile(snippet, str(SCRIPT), "exec"), {})
            self.assertFalse(target.exists())
            mapped.write_text(json.dumps({"appimage_sha256": "a" * 64}))
            with (
                patch.object(sys, "argv", args),
                patch.object(Path, "replace", side_effect=OSError("refused")),
                self.assertRaisesRegex(SystemExit, "QA scope could not be written"),
            ):
                exec(compile(snippet, str(SCRIPT), "exec"), {})
            self.assertEqual(list(root.iterdir()), [mapped])
