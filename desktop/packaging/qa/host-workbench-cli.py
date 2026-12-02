#!/usr/bin/env python3
"""Run the shipped Linux/WSL dispatch against an exact genuine Linux CLI.

No network or install is needed. A same-source desktop companion is
probed and refused before bootstrapping when it lacks target v1. The
separate owner-approved combined mode reaches the exact named venv
bootstrap, then deliberately stops without creating the environment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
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


def verify_check_modes(cli, root, *, combined=False):
    env = command(root, cli, allow_host_path=True)
    env["MLSTACK_BENCHMARK_PYTHON"] = sys.executable
    # Changing the workbench's synthetic HOME changes real enhanced checks.
    # This marker is inspected as data by the CLI and is not sourced.
    (root / ".mlstack_env").write_text("# Enhanced ML Stack Environment Setup Script\n", encoding="ascii")
    reports = []
    for operation, mode, total in [
        ("verify", "full", 6),
        ("verify-enhanced", "enhanced", 24 if combined else 23),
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
            assert ("freetoken" in by_id) is combined
        reports.append({"mode": mode, "items": total, "exitCode": status})
    status, stdout, stderr = run_checked_host(["run-benchmark", "gpu-capability"], env)
    report = json.loads(stdout)
    assert report["name"] == "gpu-capability" and isinstance(report["results"], dict), (report, stderr)
    assert status == (0 if report["success"] else 1)
    assert not any("Failed to invoke" in error or "failed to write helper" in error for error in report["errors"])
    assert list(root.rglob("rusty_bench.py")), "real benchmark helper did not run in the isolated home"
    return reports, {"name": report["name"], "exitCode": status, "success": report["success"]}


TARGET_MARKER = "RUSTY_INSTALL_TARGET/1\n"
OPTIONS_MARKER = "RUSTY_INSTALL_OPTIONS/1\n"


def prepare_bootstrap(root, env, name):
    bootstrap = root / "bin/python3"
    bootstrap.write_text(
        '#!/bin/sh\n'
        'test "$#" -eq 4 && test "$1/$2/$3" = -m/venv/--without-pip && '
        'test "$4" = "$QA_VENV_TARGET" || exit 78\n'
        'printf "%s\\n" "$@" > "$HOME/bootstrap-argv"\nexit 77\n', encoding="ascii")
    bootstrap.chmod(0o700)
    env["QA_VENV_TARGET"] = str(root / ".mlstack/envs" / name)
    # No uv fallback or unknown external commands in this launch sandbox.
    env["PATH"] = str(root / "bin")


def run_pty_install(name, env, *options):
    # Same guard as the WSL bridge, against a genuine local private PTY.
    # This alone does not qualify Windows/WSL or either Linux package.
    shell = shlex.join(["/bin/sh", str(HOST), "launch", "windows", "install-env", name,
                        "--reviewed-target", *options])
    return subprocess.run(("/usr/bin/script", "-q", "-e", "-c", shell, "/dev/null"),
                          env=env, input="\n", text=True, capture_output=True, timeout=30, check=False)


def assert_bootstrap(root, name, result, blocked):
    target = root / ".mlstack/envs" / name
    bootstrap = root / "bootstrap-argv"
    assert not target.exists(), "the deterministic bootstrap must not create an environment"
    assert not (root / ".mlstack/config/config.json").exists(), "schema or stopped bootstrap wrote settings"
    if blocked:
        assert result.returncode == 126, (result.stdout, result.stderr)
        assert blocked in result.stdout, result.stdout
        assert not bootstrap.exists(), "unsupported reviewed installation reached bootstrap"
    else:
        assert result.returncode == 0, (result.stdout, result.stderr)
        assert f"Reviewed install failed: failed to create venv at {target}" in result.stdout
        assert "Rusty Stack command exited with status 1." in result.stdout, result.stdout
        assert bootstrap.read_text().splitlines() == ["-m", "venv", "--without-pip", str(target)]
    return {"bootstrapReached": bootstrap.exists(), "venvCreated": False}


def check_target_schema(env, root, supported):
    initial = set(root.iterdir())
    status, stdout, stderr = run_checked_host(["install-target-schema"], env)
    assert set(root.iterdir()) == initial, "target capability probe changed the private home"
    if supported:
        assert (status, stdout, stderr) == (0, TARGET_MARKER, ""), (status, stdout, stderr)
    else:
        assert status == 2 and not stdout and "unexpected argument '--target-schema' found" in stderr
    return status


def named_bootstrap_boundary(cli, root, unrelated, supported):
    env = command(root, cli, allow_host_path=True)
    status = check_target_schema(env, root, supported)
    name = "Lab_QA-1"
    prepare_bootstrap(root, env, name)
    env.update({"MLSTACK_USER_HOME": str(unrelated), "MLSTACK_ENV_NAME": "stale"})
    result = run_pty_install(name, env)
    boundary = assert_bootstrap(root, name, result,
                               None if supported else "the CLI could not confirm the reviewed target")
    assert not list(unrelated.iterdir()), "the inherited unrelated HOME must stay untouched"
    return {"targetSchemaExitCode": status, "targetSchemaSupported": supported, **boundary}


def advanced_bootstrap_boundary(cli, root, mode, target_supported):
    env = command(root, cli, allow_host_path=True)
    initial = set(root.iterdir())
    status, stdout, _ = run_checked_host(["install-options-schema"], env)
    assert set(root.iterdir()) == initial, "options capability probe changed the private home"
    options_supported = mode == "new"
    if options_supported:
        assert status == 0 and stdout == OPTIONS_MARKER, (status, stdout)
    else:
        assert status != 0 or stdout != OPTIONS_MARKER
    name = "Advanced-QA"
    prepare_bootstrap(root, env, name)
    result = run_pty_install(name, env, "--onnx-method", "migraphx", "--onnx-version", "1.27.1",
                             "--vllm-version-lag", "0", "--vllm-min-age-days", "90")
    # Test the actual short circuit: options support alone cannot authorize
    # an unattested target, regardless of how recent the companion is.
    blocked = ("the CLI could not confirm the reviewed target" if not target_supported else
               None if options_supported else "the CLI no longer supports the reviewed options")
    return {"mode": mode, "optionsSchemaSupported": options_supported, "optionsSchemaExitCode": status,
            "targetSchemaSupported": target_supported, **assert_bootstrap(root, name, result, blocked)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path, help="native Linux Rusty Stack CLI built from the reviewed checkout")
    parser.add_argument("--install-options-mode", choices=["new", "legacy"],
                        help="also prove advanced installer capability from this exact binary")
    parser.add_argument("--target-mode", choices=["same-sha", "combined"], default="same-sha",
                        help="combined requires a locally approved, prebuilt target-v1 companion")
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
        target_supported = option.target_mode == "combined"
        named_receipt = named_bootstrap_boundary(cli, named, unrelated, target_supported)
        verify_receipts, benchmark = verify_check_modes(cli, checks, combined=target_supported)
        advanced_receipt = advanced_bootstrap_boundary(cli, advanced, option.install_options_mode, target_supported) \
            if option.install_options_mode else None
    print(json.dumps({"schemaVersion": 2, "cli": version, "sha256": digest, "targetMode": option.target_mode,
                      "named": named_receipt, "verify": verify_receipts, "benchmark": benchmark, "advanced": advanced_receipt,
                      "nativeWslOrFlatpakValidated": False, "systemMutation": False}))


if __name__ == "__main__":
    main()
