#!/usr/bin/env python3
"""Run the shipped Linux/WSL dispatch against an exact genuine Linux CLI.

No network or install is needed. The named install reaches the real CLI
parser and venv selection, then a deterministic, non-installing bootstrap
program stops it before any Python environment or component is created.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


HOST = Path(__file__).resolve().parents[2] / "engine/src/host.sh"


def command(home, cli, *, allow_host_path):
    bin_dir = home / "bin"
    bin_dir.mkdir()
    (bin_dir / "rusty-stack").symlink_to(cli)
    return {
        "HOME": str(home),
        "CARGO_HOME": str(home),
        "PATH": str(bin_dir) + (":/usr/bin:/bin" if allow_host_path else ""),
        "LANG": "C",
        "SHELL": "/bin/sh",
        "TMPDIR": str(home),
        "XDG_CACHE_HOME": str(home / "cache"),
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_DATA_HOME": str(home / "data"),
        "PYTHONNOUSERSITE": "1",
    }


def run_checked_host(args, env):
    # Keeping stdin open preserves the desktop lease; EOF is cancellation.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen(("/bin/sh", str(HOST), *args), env=env,
                                stdin=subprocess.PIPE, stdout=stdout, stderr=stderr)
        try:
            status = proc.wait(timeout=150)
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                proc.wait(timeout=8)
        stdout.seek(0)
        stderr.seek(0)
        return status, stdout.read(131072).decode("utf-8"), stderr.read(131072).decode("utf-8")


def verify_check_modes(cli, root):
    env = command(root, cli, allow_host_path=True)
    env["MLSTACK_BENCHMARK_PYTHON"] = sys.executable
    # Changing the workbench's synthetic HOME changes real enhanced checks.
    # This marker is inspected as data by the CLI and is not sourced.
    (root / ".mlstack_env").write_text("# Enhanced ML Stack Environment Setup Script\n", encoding="ascii")
    reports = []
    for operation, mode, total in [
        ("verify", "full", 6),
        ("verify-enhanced", "enhanced", 23),
        ("verify-build", "build", 9),
    ]:
        status, stdout, stderr = run_checked_host([operation], env)
        report = json.loads(stdout)
        assert report["mode"] == mode and report["total"] == total, (report, stderr)
        assert report["passed"] + report["failed"] == total
        assert status == (0 if report["all_passed"] else 1)
        if mode == "enhanced":
            by_id = {item["component_id"]: item["installed"] for item in report["items"]}
            assert by_id["basic-env"] is by_id["enhanced-env"] is True
        reports.append({"mode": mode, "items": total, "exitCode": status})
    status, stdout, stderr = run_checked_host(["run-benchmark", "gpu-capability"], env)
    report = json.loads(stdout)
    assert report["name"] == "gpu-capability" and isinstance(report["results"], dict), (report, stderr)
    assert status == (0 if report["success"] else 1)
    assert not any("Failed to invoke" in error or "failed to write helper" in error for error in report["errors"])
    assert list(root.rglob("rusty_bench.py")), "real benchmark helper did not run in the isolated home"
    return reports, {"name": report["name"], "exitCode": status, "success": report["success"]}


def named_bootstrap_boundary(cli, root, unrelated):
    env = command(root, cli, allow_host_path=False)
    bootstrap = root / "bin/fail-python"
    bootstrap.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$HOME/bootstrap-argv"\nexit 77\n',
                         encoding="ascii")
    bootstrap.chmod(0o700)
    env.update({
        "MLSTACK_PYTHON_BIN": str(bootstrap),
        "MLSTACK_USER_HOME": str(unrelated),
        "MLSTACK_ENV_NAME": "stale",
        "QA_HOST_SCRIPT": str(HOST),
    })
    # The same hold command the WSL branch uses, with a genuine local
    # pseudo-terminal. Does not claim Windows/WSL package execution.
    result = subprocess.run(
        ("/usr/bin/script", "-q", "-e", "-c",
         '/bin/sh "$QA_HOST_SCRIPT" launch windows install-env Lab_QA-1', "/dev/null"),
        env=env, input="\n", text=True, capture_output=True, timeout=30, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "failed to create named env 'Lab_QA-1'" in result.stdout, result.stdout
    assert "Rusty Stack command exited with status 1." in result.stdout, result.stdout
    selected = root / ".mlstack/envs/Lab_QA-1"
    assert (root / "bootstrap-argv").read_text().splitlines() == ["-m", "venv", str(selected)]
    assert not selected.exists(), "deterministic bootstrap must not create an environment"
    assert not list(unrelated.iterdir()), "the inherited unrelated HOME must stay untouched"
    return {"cliExitCode": 1, "requestedNamedTarget": True, "createdEnvironment": False}


def advanced_bootstrap_boundary(cli, root, mode):
    env = command(root, cli, allow_host_path=True)
    initial = list(root.iterdir())
    status, stdout, _ = run_checked_host(["install-options-schema"], env)
    assert list(root.iterdir()) == initial, "capability probe changed the private home"
    if mode == "new":
        assert status == 0 and stdout == "RUSTY_INSTALL_OPTIONS/1\n", (status, stdout)
    else:
        assert status != 0 or stdout != "RUSTY_INSTALL_OPTIONS/1\n"
    bootstrap = root / "bin/fail-python"
    bootstrap.write_text('#!/bin/sh\nprintf "%s\n" "$@" > "$HOME/bootstrap-argv"\nexit 77\n',
                         encoding="ascii")
    bootstrap.chmod(0o700)
    env.update({"MLSTACK_PYTHON_BIN": str(bootstrap), "QA_HOST_SCRIPT": str(HOST)})
    # No uv fallback or unknown external commands in this launch sandbox.
    env["PATH"] = str(root / "bin")
    result = subprocess.run(
        ("/usr/bin/script", "-q", "-e", "-c",
         '/bin/sh "$QA_HOST_SCRIPT" launch windows install-env Advanced-QA '
         '--onnx-method migraphx --onnx-version 1.27.1 --vllm-version-lag 0 --vllm-min-age-days 90',
         "/dev/null"), env=env, input="\n", text=True, capture_output=True, timeout=30, check=False)
    bootstrap_argv = root / "bootstrap-argv"
    if mode == "new":
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert "failed to create named env 'Advanced-QA'" in result.stdout, result.stdout
        selected = root / ".mlstack/envs/Advanced-QA"
        assert bootstrap_argv.read_text().splitlines() == ["-m", "venv", str(selected)]
        assert not selected.exists()
    else:
        assert result.returncode == 126, (result.stdout, result.stderr)
        assert "the CLI no longer supports the reviewed options" in result.stdout
        assert not bootstrap_argv.exists(), "legacy companion must stop before bootstrap"
    assert not (root / ".mlstack/config/config.json").exists(), "capability or stopped bootstrap wrote settings"
    return {"mode": mode, "capabilityResolved": True, "venvCreated": False,
            "bootstrapReached": bootstrap_argv.exists()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path, help="native Linux Rusty Stack CLI built from the reviewed checkout")
    parser.add_argument("--install-options-mode", choices=["new", "legacy"],
                        help="also prove advanced installer capability from this exact binary")
    option = parser.parse_args()
    cli = option.cli.resolve(strict=True)
    if not sys.platform.startswith("linux") or os.geteuid() == 0 or not os.access(cli, os.X_OK):
        parser.error("a genuine native Linux CLI and an ordinary user are required")
    with cli.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with tempfile.TemporaryDirectory(prefix="rusty-host-workbench-") as directory:
        root = Path(directory)
        named, checks, unrelated, advanced = [root / leaf for leaf in [
            "named ' fixture", "checks", "unrelated", "advanced"
        ]]
        for folder in [named, checks, unrelated, advanced]:
            folder.mkdir()
        version = subprocess.run([cli, "--version"], env={"HOME": str(root), "PATH": "/usr/bin:/bin"},
                                 capture_output=True, text=True, check=True, timeout=10).stdout.strip()
        named_receipt = named_bootstrap_boundary(cli, named, unrelated)
        verify_receipts, benchmark = verify_check_modes(cli, checks)
        advanced_receipt = advanced_bootstrap_boundary(cli, advanced, option.install_options_mode) \
            if option.install_options_mode else None
    print(json.dumps({"schemaVersion": 1, "cli": version, "sha256": digest,
                      "named": named_receipt, "verify": verify_receipts, "benchmark": benchmark, "advanced": advanced_receipt,
                      "nativeWslOrFlatpakValidated": False, "systemMutation": False}))


if __name__ == "__main__":
    main()
