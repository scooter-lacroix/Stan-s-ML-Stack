"""Exercise both source staging modes without invoking Cargo or Flatpak."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

PACKAGING = Path(__file__).resolve().parent
CANONICAL = (
    "desktop/engine/build.rs",
    "desktop/engine/build_support/attestation.rs",
    "desktop/engine/build_support/eval_provenance.rs",
    "rusty-stack/src/platform/distro_classification.rs",
)
BUNDLE = "rusty-stack-desktop-linux-x86_64.flatpak"
STUB = """
import json, os, sys
from pathlib import Path

command = Path(sys.argv[0]).name
args = sys.argv[1:]
if command == "cargo":
    assert args == ["vendor", "--locked", "vendor"]
    assert Path("engine/Cargo.toml").is_file()
    Path("vendor").mkdir()
    print('[source.vendored-sources]\\ndirectory = "vendor"')
elif command == "flatpak-builder":
    assert "--disable-download" in args and "--disable-updates" in args
    manifest = Path(args[-1])
    source = manifest.parent / "offline-source"
    assert (source / "desktop/.cargo/config.toml").stat().st_size > 0
    paths = [str(p.relative_to(source)) for p in source.rglob("*") if p.is_file()]
    Path(os.environ["STAGED"]).write_text(json.dumps({
        name: (source / name).read_bytes().hex()
        for name in paths if name.startswith("desktop/engine/") or name == "rusty-stack/src/platform/distro_classification.rs"
    }))
elif command == "flatpak":
    assert args[0] == "build-bundle"
    Path(args[-2]).write_bytes(b"inert staging fixture")
else:
    raise AssertionError(command)
"""


class FlatpakBuildSources(unittest.TestCase):
    def test_both_staging_modes_preserve_exact_canonical_build_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory)
            checkout = fixture / "checkout"
            commands = fixture / "bin"
            commands.mkdir()
            runner = fixture / "stub"
            runner.write_text(f"#!{sys.executable}\n{STUB}")
            runner.chmod(0o700)
            for name in ("cargo", "flatpak-builder", "flatpak"):
                (commands / name).symlink_to(runner)
            manifest_file = "rusty-stack/src/core/fixtures/baseline_manifest.json"
            inputs = {
                "LICENSE": b"inert license",
                "desktop/Cargo.toml": b"inert workspace",
                "desktop/Cargo.lock": b"inert lock",
                "desktop/src-tauri/src/main.rs": b"inert Tauri stub",
                "desktop/ui/index.html": b"inert renderer stub",
                "desktop/engine/Cargo.toml": b"inert engine manifest",
                "desktop/engine/src/lib.rs": b"inert engine source",
                "desktop/packaging/flatpak.yaml": b"inert Flatpak manifest",
                manifest_file: b"{}",
                **{name: (PACKAGING.parent.parent / name).read_bytes() for name in CANONICAL},
            }
            for name, data in inputs.items():
                path = checkout / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            script = checkout / "desktop/packaging/build-flatpak.sh"
            shutil.copyfile(PACKAGING / script.name, script)
            # Hold the actual archive and working-tree code paths to the same source contract.
            git = [
                "git", "-c", "user.email=fixture@example.invalid", "-c", "user.name=Flatpak fixture",
                "-c", "commit.gpgsign=false", "-C", str(checkout),
            ]
            env = {"PATH": f"{commands}:/usr/bin:/bin", "HOME": str(fixture), "GIT_CONFIG_NOSYSTEM": "1"}
            for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "inert source fixture"]):
                subprocess.run([*git, *args], env=env, check=True, timeout=10)
            for mode in ([], ["--working-tree"]):
                with self.subTest(mode=mode):
                    staged = fixture / "staged.json"
                    output = fixture / "output"
                    result = subprocess.run(
                        ["/bin/bash", str(script), *mode, str(output)],
                        env={**env, "STAGED": str(staged)}, capture_output=True, text=True, timeout=10,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    staged_inputs = json.loads(staged.read_text())
                    for name in CANONICAL:
                        self.assertEqual(staged_inputs.get(name), inputs[name].hex(), name)
                    digest = hashlib.sha256((output / BUNDLE).read_bytes()).hexdigest()
                    self.assertEqual((output / (BUNDLE + ".sha256")).read_text(), f"{digest}  {BUNDLE}\n")


if __name__ == "__main__":
    unittest.main()
