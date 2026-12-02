#!/usr/bin/env python3
"""Private installed-workbench test companion. This is not shipped."""
import json
import os
from pathlib import Path
import subprocess
import sys


ENV_NAME = "Lab_QA-1"
NAMED = ("install", "--env", ENV_NAME, "--onnx-method", "migraphx", "--onnx-version", "1.27.1",
         "--vllm-version-lag", "0", "--vllm-min-age-days", "30")
SCHEMA_ARGS = ("install", "--options-schema")
SCHEMA_MARKER = b"RUSTY_INSTALL_OPTIONS/1\n"
SCHEMA_PHASES = ("schema-preview-1", "schema-preview-2", "schema-terminal")
VERIFY = {"core": ("--full", "full", 6), "enhanced": ("--enhanced", "enhanced", 23),
          "build": ("--build", "build", 9)}
COMMANDS = {
    NAMED: "named",
    SCHEMA_ARGS: "schema",
    ("bench", "gpu-capability", "--json"): "benchmark",
    **{("verify", flag, "--json"): mode for mode, (flag, _, _) in VERIFY.items()},
}
MAX_STREAM = 128 * 1024


def interpret(operation, code, raw):
    value = json.loads(raw)
    if operation == "benchmark":
        if (value.get("name") != "gpu-capability" or type(value.get("success")) is not bool
                or not isinstance(value.get("results"), dict) or not isinstance(value.get("errors"), list)
                or type(value.get("execution_time_ms")) is not int or value["execution_time_ms"] < 0
                or code != (0 if value["success"] else 1)):
            raise ValueError("wrong genuine benchmark result")
        if any(not isinstance(s, str) or "Failed to invoke" in s or "failed to write helper" in s
               or "Unknown benchmark" in s for s in value["errors"]):
            raise ValueError("real benchmark helper unavailable")
        return {"name": "gpu-capability", "success": value["success"], "exitCode": code,
                "durationMs": value["execution_time_ms"]}
    _, mode, total = VERIFY[operation]
    rows = value.get("items")
    if (value.get("mode") != mode or value.get("total") != total or not isinstance(rows, list)
            or len(rows) != total or any(type(row.get("installed")) is not bool for row in rows)):
        raise ValueError("wrong genuine verification result")
    seen = {row["component_id"]: row["installed"] for row in rows}
    passed = sum(seen.values())
    if (len(seen) != total or value.get("passed") != passed or value.get("failed") != total - passed
            or value.get("all_passed") is not (passed == total) or code != (0 if passed == total else 1)):
        raise ValueError("verification result contradicts exit or item inventory")
    if operation == "enhanced" and not (seen.get("enhanced-env") is seen.get("basic-env") is True):
        raise ValueError("enhanced verification did not inspect the controlled HOME fixture")
    return {"mode": mode, "items": total, "detected": passed, "missing": total - passed, "exitCode": code}


def record(path, value):
    # Private single-writer receipt, never overwrite an earlier invocation.
    with path.open("x", encoding="ascii") as file:
        json.dump(value, file)
        file.write("\n")


def schema_phase(fixture):
    confirmed = (fixture / "confirm-input-expected").is_file()
    first, second, terminal = SCHEMA_PHASES
    if confirmed:
        return terminal if (fixture / (second + ".json")).is_file() else None
    return second if (fixture / (first + ".json")).is_file() else first


def run_schema(fixture, cli, home, env):
    phase = schema_phase(fixture)
    if not phase or (fixture / "named.started").exists():
        return 64
    # Permit only this inert real CLI command on preview. No install helper is
    # supplied and both the command and its returned marker are independently fixed.
    target = home / ".mlstack/envs" / ENV_NAME
    settings = home / ".mlstack/config/config.json"
    inventory = sorted(path.name for path in home.iterdir())
    result = subprocess.run([cli, *SCHEMA_ARGS], cwd=home, env=env, stdin=subprocess.DEVNULL,
                            timeout=3, capture_output=True, check=False)
    if (result.returncode != 0 or result.stdout != SCHEMA_MARKER or result.stderr
            or target.exists() or settings.exists()
            or sorted(path.name for path in home.iterdir()) != inventory):
        return 65
    record(fixture / f"{phase}.json", {"kind": phase, "optionsSchema": 1, "readOnly": True})
    sys.stdout.buffer.write(result.stdout)  # pass through the actual marker
    return 0


def main():
    # Passed by the fixed fixture launcher, not the installed renderer.
    fixture = Path(sys.argv[1]).resolve(strict=True)
    cli = Path(sys.argv[2]).resolve(strict=True)
    incoming = tuple(sys.argv[3:])
    operation = COMMANDS.get(incoming)
    home = fixture / "home"
    if (operation is None or os.environ.get("HOME") != str(home)
            or Path.cwd() != home or os.geteuid() == 0):
        return 64  # No real CLI can be launched for unreviewed selectors or HOME.
    env = os.environ.copy()
    env["MLSTACK_USER_HOME"] = str(home)
    for variable, leaf in (("XDG_CONFIG_HOME", "config"), ("XDG_CACHE_HOME", "cache"),
                           ("XDG_DATA_HOME", "data"), ("TMPDIR", "tmp")):
        path = home / leaf
        path.mkdir(exist_ok=True, mode=0o700)
        env[variable] = str(path)
    env["PYTHONNOUSERSITE"] = "1"
    if operation == "schema":
        return run_schema(fixture, cli, home, env)
    mark = fixture / f"{operation}.started"
    record(mark, {"kind": operation})
    if operation == "named":
        # Negative preview/cancel tests can never run the real install entry.
        # The private fixture authorizes it only immediately before its final click.
        if not (fixture / "confirm-input-expected").is_file():
            record(fixture / "named-before-test-confirm.json", {"kind": "premature"})
            return 64
        if (not sys.stdin.isatty() or not sys.stdout.isatty()
                or not all((fixture / f"{phase}.json").is_file() for phase in SCHEMA_PHASES)):
            return 64
        # An exact named request goes to the real CLI. Its private bootstrap
        # exits before the venv exists; no uv, curl, sudo or package tool is on PATH.
        env["PATH"] = str(fixture / "empty-path")
        env["MLSTACK_PYTHON_BIN"] = str(fixture / "fail-python")
        env["QA_VENV_RECEIPT"] = str(fixture / "bootstrap")
        result = subprocess.run([cli, *incoming], env=env, timeout=12, check=False)
        target = home / ".mlstack/envs" / ENV_NAME
        observed = (fixture / "bootstrap").read_text().splitlines()
        settings = home / ".mlstack/config/config.json"
        if (result.returncode != 1 or observed != ["-m", "venv", str(target)]
                or target.exists() or settings.exists()):
            return 65
        evidence = {"exitCode": result.returncode, "interactive": True, "exactNamedTarget": True,
                    "advancedArgvMatched": True, "createdEnvironment": False, "settingsWritten": False}
    else:
        env["MLSTACK_BENCHMARK_PYTHON"] = sys.executable
        result = subprocess.run([cli, *incoming], env=env, timeout=90, capture_output=True, check=False)
        if len(result.stdout) > MAX_STREAM or len(result.stderr) > MAX_STREAM:
            return 65
        evidence = interpret(operation, result.returncode, result.stdout)
        if operation == "benchmark" and not (home / ".rusty-stack/tmp/rusty_bench.py").is_file():
            return 65
        # Retain the genuine CLI's original response and status for the actual WebView.
        sys.stdout.buffer.write(result.stdout)
        sys.stderr.buffer.write(result.stderr)
    record(fixture / f"{operation}.json", {"kind": operation, **evidence})
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
