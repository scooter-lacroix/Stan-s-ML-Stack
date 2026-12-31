"""Regression coverage for archived Python installer entry points."""

from pathlib import Path
import subprocess
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_INSTALLERS = (
    ("archive/python/install_ml_stack_curses.py", "cli_main"),
    ("archive/python/install_ml_stack_ui.py", "main"),
    ("archive/legacy-ml-stack/stans_ml_stack/cli/install.py", "main"),
)

# If a legacy implementation is restored accidentally, fail the test before it
# can launch an installer, open a socket, or write outside the test process.
GUARDED_RUN = """
import os
import runpy
import sys


def require_inert_module(event, args):
    writes = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    if event == "open" and isinstance(args[2], int) and args[2] & writes:
        raise RuntimeError("archived module attempted a write")
    if event.startswith("socket.") or event in {
        "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork",
        "os.mkdir", "os.remove", "os.rename", "os.chmod", "os.rmdir",
    }:
        raise RuntimeError(f"archived module attempted a side effect: {event}")


sys.addaudithook(require_inert_module)
action, path, entrypoint = sys.argv[1:]
if action == "script":
    runpy.run_path(path, run_name="__main__")
else:
    archived = runpy.run_path(path)
    if action == "entrypoint":
        raise SystemExit(archived[entrypoint]())
"""


class ArchivedInstallerTests(unittest.TestCase):
    def run_archived(self, action, relative_path, entrypoint):
        return subprocess.run(
            [
                sys.executable, "-I", "-S", "-B", "-c", GUARDED_RUN,
                action, str(REPOSITORY_ROOT / relative_path), entrypoint,
            ],
            cwd=REPOSITORY_ROOT,
            input="",
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )

    def test_archived_installers_are_inert_when_imported(self):
        for relative_path, entrypoint in ARCHIVED_INSTALLERS:
            with self.subTest(installer=relative_path):
                result = self.run_archived("import", relative_path, entrypoint)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertEqual(result.stderr, "")

    def test_archived_installers_fail_closed(self):
        for relative_path, entrypoint in ARCHIVED_INSTALLERS:
            for action in ("script", "entrypoint"):
                with self.subTest(installer=relative_path, action=action):
                    result = self.run_archived(action, relative_path, entrypoint)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("archived Python installer is disabled", result.stderr)
                    self.assertIn("rusty-stack", result.stderr)
                    self.assertEqual(len(result.stderr.splitlines()), 1, result.stderr)


if __name__ == "__main__":
    unittest.main()
