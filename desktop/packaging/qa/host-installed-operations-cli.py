#!/usr/bin/env python3
"""Private installed-workbench test companion. This is not shipped."""
import json
import os
from pathlib import Path
import subprocess
import sys


ENV_NAME = "Lab_QA-1"
NAMED = ("install", "--env", ENV_NAME, "--reviewed-target", "--onnx-method", "migraphx", "--onnx-version", "1.27.1",
         "--vllm-version-lag", "0", "--vllm-min-age-days", "30")
SCHEMAS = {
    "target": (("install", "--target-schema"), b"RUSTY_INSTALL_TARGET/1\n"),
    "options": (("install", "--options-schema"), b"RUSTY_INSTALL_OPTIONS/1\n"),
}
SCHEMA_PHASES = ("preview-1", "preview-2", "launch-gate", "terminal")
VERIFY = {"core": ("--full", "full", 6), "enhanced": ("--enhanced", "enhanced", 23),
          "build": ("--build", "build", 9)}
COMMANDS = {
    NAMED: "named",
    **{args: schema for schema, (args, _) in SCHEMAS.items()},
    ("bench", "gpu-capability", "--json"): "benchmark",
    **{("verify", flag, "--json"): mode for mode, (flag, _, _) in VERIFY.items()},
}
MAX_STREAM = 128 * 1024


def interpret(operation, code, raw, companion_mode="same-sha"):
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
    combined_enhanced = companion_mode == "combined" and operation == "enhanced"
    total += int(combined_enhanced)  # the independently reviewed CLI adds FreeToken
    rows = value.get("items")
    if (value.get("mode") != mode or value.get("total") != total or not isinstance(rows, list)
            or len(rows) != total or any(type(row.get("installed")) is not bool for row in rows)):
        raise ValueError("wrong genuine verification result")
    seen = {row["component_id"]: row["installed"] for row in rows}
    passed = sum(seen.values())
    if (len(seen) != total or value.get("passed") != passed or value.get("failed") != total - passed
            or value.get("all_passed") is not (passed == total) or code != (0 if passed == total else 1)):
        raise ValueError("verification result contradicts exit or item inventory")
    if operation == "enhanced" and (
            not (seen.get("enhanced-env") is seen.get("basic-env") is True)
            or ("freetoken" in seen) != combined_enhanced):
        raise ValueError("enhanced verification did not inspect the expected companion inventory and controlled HOME")
    return {"mode": mode, "items": total, "detected": passed, "missing": total - passed, "exitCode": code}


def record(path, value):
    # Private single-writer receipt, never overwrite an earlier invocation.
    with path.open("x", encoding="ascii") as file:
        json.dump(value, file)
        file.write("\n")


def unexpected(fixture):
    try:
        record(fixture / "unexpected-invocation.json", {"kind": "unexpected-invocation"})
    except FileExistsError:
        pass
    return 64


def has_controlling_terminal():
    # The real terminal redirects capability stdin to /dev/null so it cannot
    # consume user input. Inspect only this process's own controlling TTY;
    # no terminal data is read and no unrelated process is examined.
    try:
        fd = os.open("/dev/tty", os.O_RDONLY | os.O_NOCTTY)
    except OSError:
        return False
    try:
        return os.isatty(fd)
    finally:
        os.close(fd)


def schema_phase(fixture):
    if (fixture / "confirm-input-expected").is_file():
        return "terminal" if has_controlling_terminal() else "launch-gate"
    for index in (2, 1):
        if (fixture / f"preview-{index}-expected").is_file():
            return f"preview-{index}"
    return None


def run_schema(fixture, cli, home, env, schema, mode):
    phase = schema_phase(fixture)
    if not phase or (fixture / "named.started").exists() or (
            mode == "same-sha" and (schema != "target" or phase not in SCHEMA_PHASES[:2])):
        return unexpected(fixture)
    kind = f"schema-{schema}-{phase}"
    path = fixture / f"{kind}.json"
    if path.exists() or (schema == "options" and not (fixture / f"schema-target-{phase}.json").is_file()):
        return unexpected(fixture)
    if phase == "terminal" and not (fixture / "schema-options-launch-gate.json").is_file():
        return unexpected(fixture)
    args, marker = SCHEMAS[schema]
    target = home / ".mlstack/envs" / ENV_NAME
    settings = home / ".mlstack/config/config.json"
    inventory = sorted(path.name for path in home.iterdir())
    result = subprocess.run([cli, *args], cwd=home, env=env, stdin=subprocess.DEVNULL,
                            timeout=3, capture_output=True, check=False)
    supported = result.returncode == 0 and result.stdout == marker and not result.stderr
    expected = schema == "options" or mode == "combined"
    # A legitimate standalone rejection, not any crash, truncation, fake
    # success/marker, or unrelated CLI error, proves the no-handoff lane.
    rejected = (result.returncode == 2 and not result.stdout
                and b"unexpected argument '--target-schema' found" in result.stderr
                and len(result.stderr) < 4096)
    if ((expected and not supported) or (not expected and not rejected)
            or target.exists() or settings.exists()
            or sorted(path.name for path in home.iterdir()) != inventory):
        return 65
    record(path, {"kind": kind, "supported": supported, "exitCode": result.returncode, "readOnly": True})
    sys.stdout.buffer.write(result.stdout)
    sys.stderr.buffer.write(result.stderr)
    return result.returncode


def main():
    # Passed by the fixed fixture launcher, not the installed renderer.
    fixture = Path(sys.argv[1]).resolve(strict=True)
    cli = Path(sys.argv[2]).resolve(strict=True)
    mode = sys.argv[3]
    incoming = tuple(sys.argv[4:])
    operation = COMMANDS.get(incoming)
    home = fixture / "home"
    if (os.environ.get("HOME") != str(home) or Path.cwd() != home or os.geteuid() == 0):
        return 64  # Unrelated working directories cannot even write fixture receipts.
    if mode not in ("same-sha", "combined") or operation is None:
        return unexpected(fixture)
    env = os.environ.copy()
    env["MLSTACK_USER_HOME"] = str(home)
    for variable, leaf in (("XDG_CONFIG_HOME", "config"), ("XDG_CACHE_HOME", "cache"),
                           ("XDG_DATA_HOME", "data"), ("TMPDIR", "tmp")):
        path = home / leaf
        path.mkdir(exist_ok=True, mode=0o700)
        env[variable] = str(path)
    env["PYTHONNOUSERSITE"] = "1"
    if operation in SCHEMAS:
        return run_schema(fixture, cli, home, env, operation, mode)
    mark = fixture / f"{operation}.started"
    record(mark, {"kind": operation})
    if operation == "named":
        # Negative preview/cancel tests can never run the real install entry.
        # The private fixture authorizes it only immediately before its final click.
        if mode != "combined" or not (fixture / "confirm-input-expected").is_file():
            record(fixture / "named-before-test-confirm.json", {"kind": "premature"})
            return 64
        if (not sys.stdin.isatty() or not sys.stdout.isatty()
                or not all((fixture / f"schema-{schema}-{phase}.json").is_file()
                           for schema in SCHEMAS for phase in SCHEMA_PHASES)):
            return 64
        # An exact named request goes to the real CLI. Its private bootstrap
        # exits before the venv exists; no uv, curl, sudo or package tool is on PATH.
        env["PATH"] = str(fixture / "bootstrap-bin")
        target = home / ".mlstack/envs" / ENV_NAME
        env["QA_VENV_TARGET"] = str(target)
        env["QA_VENV_RECEIPT"] = str(fixture / "bootstrap")
        result = subprocess.run([cli, *incoming], env=env, timeout=12, check=False)
        observed = (fixture / "bootstrap").read_text().splitlines()
        settings = home / ".mlstack/config/config.json"
        if (result.returncode != 1 or observed != ["-m", "venv", "--without-pip", str(target)]
                or target.exists() or settings.exists()):
            return 65
        evidence = {"exitCode": result.returncode, "interactive": True, "exactNamedTarget": True,
                    "advancedArgvMatched": True, "createdEnvironment": False, "settingsWritten": False}
    else:
        env["MLSTACK_BENCHMARK_PYTHON"] = sys.executable
        result = subprocess.run([cli, *incoming], env=env, timeout=90, capture_output=True, check=False)
        if len(result.stdout) > MAX_STREAM or len(result.stderr) > MAX_STREAM:
            return 65
        evidence = interpret(operation, result.returncode, result.stdout, mode)
        if operation == "benchmark" and not (home / ".rusty-stack/tmp/rusty_bench.py").is_file():
            return 65
        # Retain the genuine CLI's original response and status for the actual WebView.
        sys.stdout.buffer.write(result.stdout)
        sys.stderr.buffer.write(result.stderr)
    record(fixture / f"{operation}.json", {"kind": operation, **evidence})
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
