"""Unit proofs of receipt interpretation and safety; not installed UI evidence."""
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = load("fixture_cli", "host-installed-operations-cli.py")
host = load("fixture_host", "host-installed-operations.py")


class ReceiptTests(unittest.TestCase):
    def test_benchmark_reports_genuine_missing_gpu_without_claiming_success(self):
        good = {"name": "gpu-capability", "success": False, "results": {},
                "errors": ["No ROCm adapter detected"], "execution_time_ms": 9}
        receipt = cli.interpret("benchmark", 1, json.dumps(good))
        self.assertEqual(receipt, {"name": "gpu-capability", "success": False, "exitCode": 1, "durationMs": 9})
        for changed, status in [(good, 0), ({**good, "name": "llama-cpp"}, 1),
                                ({**good, "errors": ["Failed to invoke owned Python"]}, 1)]:
            with self.assertRaises(ValueError):
                cli.interpret("benchmark", status, json.dumps(changed))

    def test_verified_mode_inventory_matches_exit_and_controlled_home(self):
        items = [{"component_id": "basic-env", "installed": True},
                 {"component_id": "enhanced-env", "installed": True},
                 *({"component_id": f"fixture-{i}", "installed": False} for i in range(21))]
        good = {"items": items, "total": 23, "passed": 2, "failed": 21, "all_passed": False,
                "mode": "enhanced"}
        self.assertEqual(cli.interpret("enhanced", 1, json.dumps(good))["missing"], 21)
        for bad in [{**good, "mode": "full"}, {**good, "total": 6},
                    {**good, "items": [items[0]] * 23}, {**good, "passed": 4}]:
            with self.assertRaises(ValueError):
                cli.interpret("enhanced", 1, json.dumps(bad))
        items[1] = {"component_id": "enhanced-env", "installed": False}
        with self.assertRaises(ValueError):
            cli.interpret("enhanced", 1, json.dumps({**good, "passed": 1, "failed": 22}))

    def test_no_unapproved_mode_or_install_target_ever_reaches_companion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "must-not-start"
            binary.write_text('#!/bin/sh\ntouch "$HOME/should-not-exist"\nexit 9\n')
            binary.chmod(0o700)
            env = host.set_up_fixture(root, binary)
            wrapper, home = root / "cargo/bin/rusty-stack", root / "home"
            for args in [
                ["install", "--global"], ["install", "--env", "../bad"], ["uninstall", "--keep-rocm"],
                list(cli.NAMED[:3]), list(cli.NAMED[:-1]), [*cli.NAMED, "--yes"],
                [*cli.SCHEMAS["target"][0], "--global"],
                ["bench", "llama-cpp", "--json"], ["verify", "--enhanced", "--yes"], ["update", "--all-safe"],
            ]:
                result = subprocess.run([wrapper, *args], cwd=home, env=env, check=False)
                self.assertEqual(result.returncode, 64)
                self.assertFalse((home / "should-not-exist").exists())
            result = subprocess.run([wrapper, "verify", "--enhanced", "--json"], cwd=root,
                                    env=env, check=False)
            self.assertEqual(result.returncode, 64)
            self.assertFalse((root / "enhanced.started").exists())
            result = subprocess.run([wrapper, *cli.NAMED], cwd=home, env=env, check=False)
            self.assertEqual(result.returncode, 64)
            self.assertTrue((root / "named-before-test-confirm.json").is_file())
            self.assertFalse((home / "should-not-exist").exists())

    def test_combined_schema_order_and_pty_stage_are_distinct_from_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "constrained-companion"
            binary.write_text(
                '#!/bin/sh\n'
                'case "$*" in\n'
                '  "install --target-schema") printf "RUSTY_INSTALL_TARGET/1\\n"; exit 0;;\n'
                '  "install --options-schema") printf "RUSTY_INSTALL_OPTIONS/1\\n"; exit 0;;\n'
                'esac\ntouch "$HOME/should-not-exist"\nexit 9\n')
            binary.chmod(0o700)
            env = host.set_up_fixture(root, binary, "combined")
            wrapper, home = root / "cargo/bin/rusty-stack", root / "home"
            self.assertEqual(tuple(host.ADVANCED_COMMAND.split()[1:]), cli.NAMED)
            for phase in cli.SCHEMA_PHASES:
                if phase.startswith("preview"):
                    (root / f"{phase}-expected").touch()
                elif phase == "launch-gate":
                    (root / "confirm-input-expected").touch()
                for schema, (args, marker) in cli.SCHEMAS.items():
                    argv = [wrapper, *args]
                    if phase == "terminal":
                        argv = ["/usr/bin/script", "-q", "-e", "-c", shlex.join(map(str, argv)) + " </dev/null", "/dev/null"]
                    completed = subprocess.run(argv, cwd=home, env=env, input=b"", capture_output=True, check=False)
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    self.assertEqual(completed.stdout.replace(b"\r\n", b"\n"), marker)
                    host.require_schema(root, schema, phase, True)
                host.no_install(root)
                self.assertFalse((home / "should-not-exist").exists())
            duplicate = subprocess.run([wrapper, *cli.SCHEMAS["target"][0]], cwd=home, env=env,
                                       input=b"", capture_output=True, check=False)
            self.assertEqual(duplicate.returncode, 64)
            self.assertTrue((root / "unexpected-invocation.json").is_file())

    def test_standalone_records_real_rejection_without_options_or_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "constrained-companion"
            binary.write_text(
                '#!/bin/sh\n'
                'if [ "$*" = "install --target-schema" ]; then\n'
                "  printf \"error: unexpected argument '--target-schema' found\\\\n\" >&2; exit 2\n"
                'fi\ntouch "$HOME/should-not-exist"\nexit 9\n')
            binary.chmod(0o700)
            env = host.set_up_fixture(root, binary)
            wrapper, home = root / "cargo/bin/rusty-stack", root / "home"
            for phase in cli.SCHEMA_PHASES[:2]:
                (root / f"{phase}-expected").touch()
                completed = subprocess.run([wrapper, *cli.SCHEMAS["target"][0]], cwd=home, env=env,
                                           capture_output=True, check=False)
                self.assertEqual((completed.returncode, completed.stdout), (2, b""))
                host.require_schema(root, "target", phase, False)
                host.no_install(root)
            unallowed = subprocess.run([wrapper, *cli.SCHEMAS["options"][0]],
                                       cwd=home, env=env, capture_output=True, check=False)
            self.assertEqual(unallowed.returncode, 64)
            self.assertFalse((home / "should-not-exist").exists())
            self.assertTrue((root / "unexpected-invocation.json").is_file())
            with self.assertRaises(host.Unverified):
                host.no_install(root)

    def test_malformed_or_mutating_companion_never_yields_marker_receipt(self):
        for command in [
            "echo legacy; exit 2",
            'touch "$HOME/unwanted"; printf "RUSTY_INSTALL_TARGET/1\\n"',
            'printf "RUSTY_INSTALL_TARGET/1\\n\\n"',
        ]:
            for mode in ("same-sha", "combined"):
                with self.subTest(command=command, mode=mode), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    binary = root / "constrained-companion"
                    binary.write_text(f"#!/bin/sh\n{command}\n")
                    binary.chmod(0o700)
                    env = host.set_up_fixture(root, binary, mode)
                    (root / "preview-1-expected").touch()
                    result = subprocess.run([root / "cargo/bin/rusty-stack", *cli.SCHEMAS["target"][0]],
                                            cwd=root / "home", env=env, capture_output=True, check=False)
                    self.assertEqual(result.returncode, 65)
                    for phase in cli.SCHEMA_PHASES:
                        self.assertIsNone(host.read_receipt(root, "schema-target-" + phase))
                    host.no_install(root)

    def test_partial_wrong_or_stale_receipts_never_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "enhanced.json"
            path.write_text("{")
            self.assertIsNone(host.read_receipt(root, "enhanced"))
            path.write_text('{"kind":"core"}')
            with self.assertRaises(host.Unverified):
                host.read_receipt(root, "enhanced")
            with self.assertRaises(FileExistsError):
                cli.record(path, {"kind": "enhanced"})
            self.assertEqual(path.read_text(), '{"kind":"core"}')


if __name__ == "__main__":
    unittest.main()
