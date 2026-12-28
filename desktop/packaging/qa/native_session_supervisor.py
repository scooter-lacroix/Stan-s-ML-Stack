"""Own one private QA session, including independently sessioned descendants."""
import ctypes
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PROC = Path("/proc")
MAX_CHILDREN = 256


def prctl(option, value):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(option, value, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "private supervisor prctl")


def direct_child_ids():
    # This dedicated single-threaded supervisor launches only the nominated
    # fixture. Do not enumerate system PIDs or infer ownership from a name.
    with (PROC / f"self/task/{os.getpid()}/children").open("rb") as stream:
        children = stream.read(4097)
    fields = children.split()
    if len(children) > 4096 or len(fields) > MAX_CHILDREN or not all(
            field.isdigit() and 1 < int(field) for field in fields):
        raise RuntimeError("private session child bound")
    return tuple(int(field) for field in fields)


def direct_identity(pid):
    with (PROC / str(pid) / "stat").open("rb") as stream:
        raw = stream.read(4097)
    parts = raw.rsplit(b")", 1)[-1].split()
    if len(raw) > 4096 or len(parts) < 20 or int(parts[1]) != os.getpid():
        return None
    return parts[19] if parts[0] != b"Z" else None


def signal_owned_child(pid, how, sent=None):
    try:
        first = direct_identity(pid)
        if first is None or sent is not None and (pid, first) in sent:
            return
        handle = os.pidfd_open(pid)
    except (FileNotFoundError, ProcessLookupError):
        return
    try:
        if direct_identity(pid) == first:
            signal.pidfd_send_signal(handle, how)
            if sent is not None:
                sent.add((pid, first))
    except (FileNotFoundError, ProcessLookupError):
        pass
    finally:
        os.close(handle)


def signal_handle(handle, how):
    try:
        signal.pidfd_send_signal(handle, how)
    except ProcessLookupError:
        pass


@contextmanager
def private_app(command, env):
    # Direct app reaping also uses a pidfd; the dedicated ancestor reaps
    # anything adopted from the app's independent session after leader exit.
    with subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, start_new_session=True) as process:
        handle = os.pidfd_open(process.pid)  # before any observer can poll/reap
        try:
            yield process
        finally:
            try:
                signal_handle(handle, signal.SIGTERM)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    signal_handle(handle, signal.SIGKILL)
                    process.wait(timeout=3)
            finally:
                os.close(handle)


def reap_adopted(process):
    # Never consume Popen's exit status behind its back.
    if process.poll() is None:
        return
    for _ in range(MAX_CHILDREN):
        try:
            if os.waitpid(-1, os.WNOHANG)[0] == 0:
                return
        except ChildProcessError:
            return
    raise RuntimeError("private session reap bound")


def drain(process, how, seconds):
    until = time.monotonic() + seconds
    sent = set()
    while True:
        reap_adopted(process)
        children = direct_child_ids()
        if not children and process.poll() is not None:
            reap_adopted(process)
            # PID lines can change during child adoption. Confirm kernel
            # wait semantics agree no direct or adopted child still exists.
            # The Popen leader is already reaped, so do not steal its status.
            try:
                os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return True
        if time.monotonic() >= until:
            return False
        for pid in children:
            signal_owned_child(pid, how, sent)
        time.sleep(0.04)


def supervise(command, payload, seconds, expected_parent):
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("private pidfds unavailable")
    canceled = False

    def cancel(_signal, _frame):
        nonlocal canceled
        canceled = True

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    prctl(36, 1)  # PR_SET_CHILD_SUBREAPER
    prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    if os.getppid() != expected_parent or canceled or direct_child_ids():
        raise RuntimeError("private parent binding")
    process = subprocess.Popen(command, stdin=subprocess.PIPE if payload else subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    expired = True
    try:
        if process.stdin:
            try:
                process.stdin.write(payload)
                process.stdin.close()
            except BrokenPipeError:
                pass  # The private child may already have refused the setup.
        deadline = time.monotonic() + seconds
        while not canceled and time.monotonic() < deadline:
            if process.poll() is not None:
                expired = False
                break
            time.sleep(0.04)
    finally:
        closed = drain(process, signal.SIGTERM, 6) or drain(process, signal.SIGKILL, 5)
    return {"exitCode": 1 if expired or canceled or not closed else (process.returncode or 0),
            "closed": closed and not expired and not canceled}


def main():
    # Invoked only by the private QA launcher. Fixture stdio is isolated;
    # stdout is a closed, bounded receipt, not a child log.
    try:
        parent, seconds, *command = sys.argv[1:]
        payload = sys.stdin.buffer.read(513)
        if len(payload) > 512 or not 0 < float(seconds) <= 540 or not command:
            raise RuntimeError("private supervisor input bound")
        outcome = supervise(command, payload, float(seconds), int(parent))
    except (OSError, RuntimeError, ValueError, TypeError):
        outcome = {"exitCode": 1, "closed": False}
    print(json.dumps(outcome))


if __name__ == "__main__":
    main()
