#!/usr/bin/env python3
"""Host-independent lock and isolation tests. No Windows or GPU claims."""
import ast
import hashlib
import json
import os
import runpy
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import urlsplit

SRC = Path(__file__).resolve().parents[2] / "engine" / "src"
MOD = SRC / "windows_python"


class WheelLocks(unittest.TestCase):
    def test_exact_registry_source_architecture_and_transfer(self):
        expected = {
            "mpi4py": ("4.1.2", 1, 1703612),
            "onnxruntime-directml": ("1.24.4", 7, 45144382),
            "wandb": ("0.30.0", 26, 29409891),
        }
        self.assertEqual({p.stem for p in MOD.glob("*.lock")}, expected.keys())
        for package, (version, count, total) in expected.items():
            with self.subTest(package=package):
                rows = [line.split("\t") for line in (MOD / (package + ".lock")).read_text().splitlines()]
                self.assertEqual(len(rows), count)
                self.assertEqual(sum(int(row[3]) for row in rows), total)
                self.assertEqual({row[1] for row in rows if row[0] == package}, {version})
                self.assertEqual(len({row[0] for row in rows}), len(rows))
                for _, _, filename, size, digest, url in rows:
                    self.assertTrue(filename.endswith(("-win_amd64.whl", "-none-any.whl")))
                    if "cp313t" in filename:
                        self.fail(f"Unexpected free-threaded wheel {filename}")
                    self.assertGreater(int(size), 0)
                    self.assertRegex(digest, r"^[a-f0-9]{64}$")
                    origin = urlsplit(url)
                    self.assertEqual((origin.scheme, origin.netloc, origin.path.rsplit("/", 1)[1],
                                      origin.query, origin.fragment),
                                     ("https", "files.pythonhosted.org", filename, "", ""))

    def test_windows_launch_never_executes_pth_or_unowned_pythonpath(self):
        with tempfile.TemporaryDirectory(prefix="rusty scope ") as tmp:
            root = Path(tmp)
            site = root / "Lib" / "site-packages"
            site.mkdir(parents=True)
            # If automatic site initialization were allowed it could execute the
            # .pth line. The product also declines such entries on disk.
            (site / "startup.pth").write_text("import sys; sys.exit(77)\n")
            (site / "expected_module.py").write_text("VALUE = 42\n")
            attacker = root / "user-python"
            attacker.mkdir()
            (attacker / "expected_module.py").write_text("raise RuntimeError('user PYTHONPATH ran')\n")
            script = root / "test_only.py"
            script.write_text("import sys, expected_module\n"
                              "assert sys.flags.isolated and sys.flags.no_site\n"
                              "assert expected_module.VALUE == 42\n"
                              "print('only the app-managed package was used')\n")
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", (MOD / "bootstrap.py").read_text(),
                 str(root), str(site), "smoke", str(script)],
                env={**os.environ, "PYTHONPATH": str(attacker)}, cwd=attacker,
                capture_output=True, text=True, timeout=15, check=True,
            )
            self.assertEqual(result.stdout.strip(), "only the app-managed package was used")
            self.assertEqual(result.stderr, "")
            self.assertFalse((site / "__pycache__").exists())

    def test_directml_uses_first_amd_hardware_adapter_in_unfiltered_dxgi_order(self):
        select = runpy.run_path(MOD / "dxgi.py")["first_amd_ordinal"]
        software_amd = (0x1002, 0x03)  # Software is a bit, not the entire flags field.
        amd = (0x1002, 0)
        intel = (0x8086, 0)
        nvidia = (0x10DE, 0)
        microsoft = (0x1414, 0x02)
        for adapters, expected in [
            ([amd, amd], 0),
            ([intel, software_amd, nvidia, amd, amd, microsoft], 3),
            ([microsoft, nvidia, amd, intel, amd], 2),
            ([intel, amd], 1),
        ]:
            with self.subTest(adapters=adapters):
                self.assertEqual(select(iter(adapters)), expected)
        for adapters in ([], [software_amd, intel, nvidia, microsoft]):
            with self.subTest(adapters=adapters):
                with self.assertRaisesRegex(RuntimeError, "did not list an AMD hardware adapter"):
                    select(iter(adapters))

        def first_match():
            yield intel
            yield amd
            self.fail("The first match should not inspect subsequent adapters")

        self.assertEqual(select(first_match()), 1)

    def test_directml_ordinal_is_refused_before_during_and_after_topology_drift(self):
        guard = runpy.run_path(MOD / "dxgi.py")["ordinal_with_unchanged_topology"]
        for states, reached_workload in [
            ([False], False),
            ([True, False], False),
            ([True, True, False], True),
        ]:
            recent = iter(states)
            ran = []
            with self.assertRaisesRegex(RuntimeError, "adapter list changed"):
                with guard(lambda: 2, lambda: next(recent)) as ordinal:
                    ran.append(ordinal)
            self.assertEqual(bool(ran), reached_workload)
        with guard(lambda: 2, lambda: True) as ordinal:
            self.assertEqual(ordinal, 2)

    def test_directml_rejects_cpu_fallback_and_an_explicit_adapter_mismatch(self):
        smoke = runpy.run_path(MOD / "smoke.py")["exercise_directml"]

        class SessionOptionsFixture:
            def add_session_config_entry(self, key, value):
                self.config = (key, value)

        class Ort:
            SessionOptions = SessionOptionsFixture

            class ExecutionMode:
                ORT_SEQUENTIAL = 1

        class NumPy:
            float32 = "fixture type, not NumPy"
            array = staticmethod(lambda value, dtype: value)
            array_equal = staticmethod(lambda left, right: left == right)

        test = self
        for provider, reported, kernel, ran, error in [
            (None, None, None, False, "simulated session initialization failure"),
            ("CPUExecutionProvider", None, None, False, "did not select DirectML"),
            ("DmlExecutionProvider", "0", None, False, "different adapter"),
            ("DmlExecutionProvider", "2", "CPUExecutionProvider", True, "expected kernel"),
            ("DmlExecutionProvider", None, "DmlExecutionProvider", True, None),
            ("DmlExecutionProvider", "2", "DmlExecutionProvider", True, None),
        ]:
            with self.subTest(provider=provider, reported=reported, kernel=kernel), \
                    tempfile.TemporaryDirectory() as tmp:
                trace = Path(tmp) / "fixture.json"
                trace.write_text(json.dumps([{"cat": "Node", "name": "add_kernel_time",
                                             "args": {"provider": kernel}}]), encoding="utf-8")
                events = []

                class Session:
                    def __init__(self, model, options, providers, *, enable_fallback):
                        events.append("create")
                        test.assertIs(enable_fallback, False)
                        test.assertEqual(options.config, ("session.disable_cpu_ep_fallback", "1"))
                        test.assertEqual(providers, [("DmlExecutionProvider", {"device_id": "2"})])
                        if provider is None:
                            raise RuntimeError("simulated session initialization failure")

                    def get_providers(self):
                        return [provider]

                    def get_provider_options(self):
                        return {provider: {} if reported is None else {"device_id": reported}}

                    def run(self, outputs, inputs):
                        test.assertEqual(events, ["create"])
                        events.append("run")
                        test.assertEqual(outputs, ["Z"])
                        test.assertEqual(inputs, {"X": [2, 7], "Y": [3, 8]})
                        return ([5, 15],)

                    def end_profiling(self):
                        return trace

                Ort.InferenceSession = Session
                if error is None:
                    smoke(2, NumPy, Ort)
                else:
                    with self.assertRaisesRegex(RuntimeError, error):
                        smoke(2, NumPy, Ort)
                self.assertEqual(events, ["create"] + (["run"] if ran else []))

    def test_small_onnx_fixture_uses_the_expected_model_artifact(self):
        # Exact embedded two-input graph: this digest catches replacement with
        # scalar folding, a hardcoded constant, or a different model. Decode the
        # wire message boundaries independently to catch malformed lengths.
        source = ast.parse((MOD / "smoke.py").read_text())
        model = next(bytes.fromhex(n.args[0].value) for n in ast.walk(source)
                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                     and n.func.attr == "fromhex")
        self.assertEqual(hashlib.sha256(model).hexdigest(),
                         "eb62983273049e532b646e636ef39f47378bb2c47fb42b22d99e4883b22705f1")
        self.assertEqual(model[:2], bytes((8, 8)))  # ir_version, integer 8
        self.assertEqual(model[2:4], bytes((58, 74)))  # ModelProto.graph (field 7)
        graph = model[4:78]
        self.assertEqual(model[78:], bytes((66, 2, 16, 13)))  # opset 13
        self.assertEqual(graph[:16], bytes.fromhex("0a0e0a01580a015912015a2203416464"))
        for offset, key, label in ((23, 90, b"X"), (40, 90, b"Y"), (57, 98, b"Z")):
            self.assertEqual(graph[offset:offset+5], bytes((key, 15, 10, 1)) + label)
            self.assertEqual(graph[offset+5:offset+17], bytes.fromhex("120a0a08080112040a020802"))


if __name__ == "__main__":
    unittest.main()
