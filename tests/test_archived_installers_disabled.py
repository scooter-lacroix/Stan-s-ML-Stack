"""Regression coverage for archived Python installer entry points."""

from pathlib import Path
import subprocess
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_INSTALLERS = (
    Path("archive/python/install_ml_stack_curses.py"),
    Path("archive/python/install_ml_stack_ui.py"),
    Path("archive/legacy-ml-stack/stans_ml_stack/cli/install.py"),
)


class ArchivedInstallerTests(unittest.TestCase):
    def test_archived_installers_fail_closed(self) -> None:
        for relative_path in ARCHIVED_INSTALLERS:
            with self.subTest(installer=str(relative_path)):
                result = subprocess.run(
                    [sys.executable, str(REPOSITORY_ROOT / relative_path)],
                    cwd=REPOSITORY_ROOT,
                    input="",
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=5,
                )

                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertIn("archived Python installer is disabled", result.stderr)
                self.assertIn("rusty-stack", result.stderr)


if __name__ == "__main__":
    unittest.main()
