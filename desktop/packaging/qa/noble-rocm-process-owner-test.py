#!/usr/bin/env python3
"""Actual bounded rootless child/grandchild lifecycle controls; never network."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import select
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import time

from noble_rocm_process_owner import OwnedNativeProcess, _subreaper

QA = Path(__file__).resolve().parent
ENV = {"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"}

FAKE = r'''#!/usr/bin/python3
import os, signal, sys, time
mode = sys.argv[1] if len(sys.argv) > 1 else "false-pass"
if mode == "normal":
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0
    os._exit(0)
if mode == "refusal":
    os._exit(17)
pid = os.fork()
if pid == 0:
    if mode in ("escaped", "timeout", "abandon", "crash"):
        os.setsid()
    with open("descendant", "x") as out:
        out.write(str(os.getpid()))
    time.sleep(8)
    os._exit(0)
end = time.monotonic() + 3
while not os.path.exists("descendant"):
    assert time.monotonic() < end
    time.sleep(.01)
if mode in ("changed-record", "false-pass"):
    print("RUSTY_NOBLE_ACQUISITION signedRecordRejected", flush=True)
    os._exit(0)
if mode == "abandon":
    time.sleep(8)
    os._exit(0)
while not os.path.exists("release"):
    if mode == "timeout":
        time.sleep(8)
        os._exit(0)
    assert time.monotonic() < end
    time.sleep(.01)
if mode == "crash":
    os.kill(os.getpid(), signal.SIGKILL)
if mode == "stop":
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
os._exit(0)
'''


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def make(root, name):
    case = root / name
    case.mkdir(mode=0o700)
    (case / "home").mkdir(mode=0o700)
    binary = case / "inert-worker"
    binary.write_text(FAKE)
    binary.chmod(0o700)
    return case, binary


def wait_file(path, timeout=3):
    end = time.monotonic() + timeout
    while not path.exists() or path.stat().st_size == 0:
        check(time.monotonic() < end, "owned test marker missing")
        time.sleep(.005)
    return path.read_text()


def validate(result, termination, code, leak=False, descendants=False):
    check(result["termination"] == termination, f"termination {result}")
    check(result["nativeExit"] == code, f"exit {result}")
    check(result["cleanupVerified"] is True, f"cleanup {result}")
    check(result["descendantLeakDetected"] is leak, f"leak {result}")
    if descendants:
        check(result["descendantsReaped"] >= 1, f"descendant not reaped {result}")


def direct_case(root, mode):
    case, binary = make(root, mode)
    owner = OwnedNativeProcess([str(binary), mode], case,
                               dict(ENV, HOME=str(case / "home")), timeout=1.0 if mode == "timeout" else 4)
    fd = None
    try:
        if mode in ("escaped", "timeout", "crash", "stop"):
            pid = int(wait_file(case / "descendant"))
            fd = os.pidfd_open(pid)
            if mode != "timeout":
                (case / "release").write_bytes(b"go")
        result = owner.wait(timeout=6)
    finally:
        final = owner.finish()
        if fd is not None:
            readable = bool(select.select([fd], [], [], 0)[0])
            os.close(fd)
            check(readable, "original descendant task still running")
    check(result == final, "guardian stable receipt")
    if mode == "normal":
        validate(result, "leaderExited", 0)
    elif mode == "refusal":
        validate(result, "leaderExited", 17)
    elif mode == "escaped":
        validate(result, "leaderExited", 0, leak=True, descendants=True)
        check(result["descendantsSignaled"] == 1, "escaped-session child not killed")
    elif mode == "timeout":
        validate(result, "deadline", -signal.SIGKILL, descendants=True)
    elif mode == "crash":
        validate(result, "leaderExited", -signal.SIGKILL, leak=True, descendants=True)
    elif mode == "stop":
        validate(result, "leaderExited", 0)
    return {"case": mode, **result}


def native_case_false_pass(root):
    # The exact integration entry: a primary writes its expected success
    # stage, forks a live descendant, and exits0. A lock-only receipt used
    # to accept this. It must now fail even after successful cleanup.
    spec = importlib.util.spec_from_file_location("qualifier", QA / "noble-rocm-acquisition.py")
    qualifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qualifier)
    case, binary = make(root, "false-pass")
    (case / "cache/archives").mkdir(parents=True)
    for path in qualifier.LOCKS:
        (case / path).write_bytes(b"")
    result = qualifier.native_case(binary, case, "changed-record")
    check(result["passed"] is False and result["exit"] == 0 and result["locksReleased"],
          "native stage falsely passed despite leaked owned child")
    validate(result["processOwner"], "leaderExited", 0, leak=True, descendants=True)
    return {"case": "actualNativeCaseFalsePass", **result["processOwner"], "nativeCasePassed": False}


def abandon_launcher(case):
    binary = case / "inert-worker"
    owner = OwnedNativeProcess([str(binary), "abandon"], case,
                               dict(ENV, HOME=str(case / "home")), timeout=5)
    (case / "guardian-pid").write_text(str(owner.pid))
    wait_file(case / "descendant")
    wait_file(case / "abort-parent")
    # Actual abrupt outer process death: no finally, no explicit stop.
    os.kill(os.getpid(), signal.SIGKILL)


def parent_abandon(root):
    case, _ = make(root, "abandoned-parent")
    # Adopt the guardian only in this isolated test parent so it can be
    # reaped after the launcher dies. The guardian remains its own session
    # and reaps all its native descendants independently.
    _subreaper()
    launcher = subprocess.Popen([sys.executable, "-B", __file__, "--abandon-launcher", case],
                                env=dict(ENV, HOME=str(case / "home")), close_fds=True)
    fd = None
    guardian = None
    try:
        pid = int(wait_file(case / "descendant"))
        # Handshake before killing the launcher: retain the original
        # descendant pidfd while it is still live, never a recycled PID.
        fd = os.pidfd_open(pid)
        guardian = int(wait_file(case / "guardian-pid"))
        (case / "abort-parent").write_bytes(b"abort")
        check(launcher.wait(timeout=5) == -signal.SIGKILL, "launcher did not abruptly die")
        result = json.loads(wait_file(case / "native-owner.json", timeout=7))
        validate(result, "parentAbandoned", -signal.SIGKILL, descendants=True)
        end = time.monotonic() + 3
        while True:
            got, status = os.waitpid(guardian, os.WNOHANG)
            if got:
                check(os.waitstatus_to_exitcode(status) == 0, "guardian did not exit cleanly")
                guardian = None
                break
            check(time.monotonic() < end, "guardian did not exit")
            time.sleep(.005)
        if fd is not None:
            check(bool(select.select([fd], [], [], 0)[0]), "abandoned descendant still alive")
        return {"case": "actualAbruptOuterParentDeath", **result}
    finally:
        if fd is not None:
            os.close(fd)
        if launcher.poll() is None:
            launcher.kill()
            launcher.wait(timeout=5)
        # No unrelated PID/group signals, even on test failure. The guardian's
        # control EOF independently requests bounded cleanup on launcher exit.
        if guardian is not None:
            end = time.monotonic() + 8
            while time.monotonic() < end:
                try:
                    got, _ = os.waitpid(guardian, os.WNOHANG)
                except ChildProcessError:
                    break
                if got:
                    break
                time.sleep(.01)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--head")
    parser.add_argument("--abandon-launcher", type=Path)
    args = parser.parse_args()
    if args.abandon_launcher:
        abandon_launcher(args.abandon_launcher)
        return 1
    check(args.receipt and args.receipt.is_absolute() and not args.receipt.exists() and os.getuid() != 0,
          "fresh rootless receipt")
    receipt = {"schema": 1, "head": args.head, "status": "failed", "cases": [],
               "scope": "actual owned local process lifecycle controls; no package or network operations",
               "ownerSourceSha256": hashlib.sha256((QA / "noble_rocm_process_owner.py").read_bytes()).hexdigest(),
               "testSourceSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    code = 1
    try:
        if args.head is not None:
            check(re.fullmatch(r"[0-9a-f]{40}", args.head) is not None, "exact full head required")
            observed = subprocess.run(["/usr/bin/git", "-C", str(QA.parents[2]), "rev-parse", "HEAD"],
                                      env=dict(ENV, HOME=str(args.receipt.parent)), capture_output=True,
                                      check=True, timeout=5).stdout.decode("ascii").strip()
            check(observed == args.head, "owner test checkout head mismatch")
        root = Path(tempfile.mkdtemp(prefix="rusty-owner-tests-", dir=args.receipt.parent))
        for mode in ("normal", "refusal", "stop", "escaped", "crash", "timeout"):
            receipt["cases"].append(direct_case(root, mode))
        receipt["cases"].append(native_case_false_pass(root))
        receipt["cases"].append(parent_abandon(root))
        shutil.rmtree(root)
        receipt["status"] = "passed"
        code = 0
    except (AssertionError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        receipt["failure"] = str(exc) if isinstance(exc, AssertionError) else type(exc).__name__
    finally:
        args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(f"Owned native lifecycle: {receipt['status']} ({len(receipt['cases'])} cases)")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
