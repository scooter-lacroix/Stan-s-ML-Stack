"""Linux rootless owner for the Noble test fixture, never a privileged helper.

A dedicated session guardian owns the native process and any adopted orphans.
The outer owner's pipe closing (even on SIGKILL) requests bounded cleanup.
The guardian never reaps the original session leader until its group is no
longer needed. It signals only that reserved group and exact owned child
pidfds, never a discovered ambient process. A failed guardian or unreapable
child is unqualified, not a successful cleanup.
"""
import ctypes
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import time


WAIT = os.WEXITED | os.WNOHANG | os.WNOWAIT
CLEANUP_SECONDS = 5.0


def _subreaper():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "set child subreaper")
    value = ctypes.c_int()
    if libc.prctl(37, ctypes.byref(value), 0, 0, 0) != 0 or value.value != 1:  # PR_GET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "verify child subreaper")


def _children(deadline=None):
    # Guardian is single-threaded, freshly forked and starts exactly one
    # native child. Linux reparents its orphaned descendants here.
    path = Path(f"/proc/self/task/{os.getpid()}/children")
    try:
        return {int(p) for p in path.read_text().split()}
    except FileNotFoundError:
        # Some Linux kernels omit the optional per-task children file.
        # Inspect only numeric proc directory names and let *waitid* prove
        # each direct-child relationship. No unrelated process contents or
        # command lines are opened, and no PID is presumed owned from proc.
        found = set()
        bound = time.monotonic() + 1.0 if deadline is None else deadline
        with os.scandir("/proc") as entries:
            for index, entry in enumerate(entries):
                if index >= 131072 or time.monotonic() >= bound:
                    raise RuntimeError("process enumeration bound")
                if not entry.name.isascii() or not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                if pid <= 0:
                    continue
                try:
                    os.waitid(os.P_PID, pid, WAIT)
                except (ChildProcessError, ProcessLookupError):
                    continue
                found.add(pid)
        return found


def _status(pid):
    return os.waitid(os.P_PID, pid, WAIT)


def _exit_code(status):
    return status.si_status if status.si_code == os.CLD_EXITED else -status.si_status


def _kill_owned(pid):
    # waitid proves direct-child ownership. No separate thread can reap this
    # child, so its PID cannot be recycled between proof and pidfd_open.
    try:
        status = _status(pid)
    except ChildProcessError:
        return False
    if status is not None:
        return False
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        # pidfd refers to that immutable task, even if it exits immediately.
        try:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        except ProcessLookupError:
            return False
        return True
    finally:
        os.close(fd)


def _kill_primary_group(pid):
    # The native child was created with setsid; while it remains an
    # unreaped direct child its session/group number belongs to this run.
    # Never use killpg against a recycled numeric ID.
    try:
        status = _status(pid)
    except ChildProcessError:
        return False
    if status is not None:
        return False
    if os.getpgid(pid) != pid or os.getsid(pid) != pid:
        return False
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        # The reserved leader may have just exited but cannot have been
        # reaped/reused by another thread (there is none).
        pass
    return True


def _no_children(deadline=None):
    if _children(deadline):
        return False
    try:
        os.waitid(os.P_ALL, 0, WAIT)
    except ChildProcessError:
        return True
    # A live/unreaped child raced the proc snapshot. Never infer no-child
    # state from a zero nonblocking wait result.
    return False


def _cleanup(leader, termination):
    """Always run, even when the primary already exited or was signaled."""
    receipt = {"cleanupVerified": False, "nativeExit": None,
               "descendantLeakDetected": False, "descendantsSignaled": 0,
               "descendantsReaped": 0, "primaryGroupTerminationRequested": False}
    end = time.monotonic() + CLEANUP_SECONDS
    pid = leader.pid if leader is not None else None
    terminated = set()
    if pid is not None:
        # WNOWAIT reserves the ID until all process-group handling is done.
        initial = _status(pid)
        if initial is None:
            receipt["primaryGroupTerminationRequested"] = _kill_primary_group(pid)
            if not receipt["primaryGroupTerminationRequested"]:
                _kill_owned(pid)
        else:
            receipt["nativeExit"] = _exit_code(initial)

    while time.monotonic() < end:
        primary_done = pid is None or _status(pid) is not None
        # Kill/reap *every* adopted child, including descendants that made
        # their own process group/session. Reparenting occurs as parents exit;
        # repeat until the kernel proves the guardian has no children.
        for descendant in _children(end) - ({pid} if pid is not None else set()):
            try:
                status = _status(descendant)
            except ChildProcessError:
                continue
            if status is None:
                if termination == "leaderExited":
                    receipt["descendantLeakDetected"] = True
                if descendant not in terminated and _kill_owned(descendant):
                    terminated.add(descendant)
                    receipt["descendantsSignaled"] += 1
            else:
                os.waitpid(descendant, 0)
                receipt["descendantsReaped"] += 1
                # This child was reaped; a later adopted PID may legitimately
                # reuse the numeric ID. Do not suppress a future pidfd signal.
                terminated.discard(descendant)
        if primary_done and pid is not None:
            status = _status(pid)
            if status is not None:
                receipt["nativeExit"] = _exit_code(status)
                os.waitpid(pid, 0)
                leader.returncode = receipt["nativeExit"]
                pid = None  # never signal the old numeric group again
        if pid is None and _no_children(end):
            receipt["cleanupVerified"] = True
            return receipt
        time.sleep(0.01)
    return receipt



def _emergency_cleanup(leader):
    # An enumeration/inspection failure must not mean an immediate exit.
    # Terminate the still-reserved owned group if possible; afterward use
    # only kernel direct-child waitid to reap known exits. Never signal
    # guessed PIDs. If live children persist, retain explicit uncertainty.
    result = {"cleanupVerified": False, "nativeExit": None,
              "descendantLeakDetected": False, "descendantsSignaled": 0,
              "descendantsReaped": 0, "primaryGroupTerminationRequested": False}
    if leader is not None and leader.returncode is None:
        try:
            result["primaryGroupTerminationRequested"] = _kill_primary_group(leader.pid)
            if not result["primaryGroupTerminationRequested"]:
                _kill_owned(leader.pid)
        except OSError:
            pass
    end = time.monotonic() + CLEANUP_SECONDS
    while time.monotonic() < end:
        try:
            status = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG)
        except ChildProcessError:
            result["cleanupVerified"] = True
            if leader is not None and leader.returncode is not None:
                result["nativeExit"] = leader.returncode
            return result
        if status is not None:
            if leader is not None and status.si_pid == leader.pid and leader.returncode is None:
                leader.returncode = _exit_code(status)
                result["nativeExit"] = leader.returncode
            else:
                result["descendantsReaped"] += 1
        else:
            time.sleep(0.01)
    return result

def _write_receipt(path, result):
    # The private owned fixture must not accept an existing/symlink receipt.
    raw = (json.dumps(result, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as out:
            out.write(raw)
            out.flush()
            os.fsync(fd)
    finally:
        os.close(fd)


def _guardian(control, argv, cwd, env, timeout):
    leader = None
    termination = "supervisorError"
    cleanup = {"cleanupVerified": False, "nativeExit": None, "descendantLeakDetected": False,
               "descendantsSignaled": 0, "descendantsReaped": 0, "primaryGroupTerminationRequested": False}
    try:
        os.setsid()  # stay alive when the outer parent's process group exits
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        interrupted = [False]
        def on_interrupt(_number, _frame):
            interrupted[0] = True
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(number, on_interrupt)
        _subreaper()
        if _children() or os.getuid() == 0 or os.getuid() != os.geteuid():
            raise RuntimeError("not a fresh rootless owner")
        if select.select([control], [], [], 0)[0]:
            # The outer owner abandoned this run before launch.
            termination = "parentAbandoned"
        else:
            with (cwd / "native.stdout").open("xb") as out, (cwd / "native.stderr").open("xb") as err:
                leader = subprocess.Popen(argv, cwd=cwd, env=env, stdout=out, stderr=err,
                                          close_fds=True, start_new_session=True)
            if os.getpgid(leader.pid) != leader.pid or os.getsid(leader.pid) != leader.pid:
                raise RuntimeError("native session identity")
            end = time.monotonic() + timeout
            while True:
                if _status(leader.pid) is not None:
                    termination = "leaderExited"
                    break
                if interrupted[0]:
                    termination = "supervisorInterrupted"
                    break
                left = end - time.monotonic()
                if left <= 0:
                    termination = "deadline"
                    break
                if select.select([control], [], [], min(0.025, left))[0]:
                    # No command can grant authority; any byte or EOF
                    # relinquishes this owned run and requests cleanup.
                    termination = "parentAbandoned"
                    break
    except (OSError, RuntimeError, ValueError):
        termination = "supervisorError"
    finally:
        # Best effort must never transform into a successful receipt.
        try:
            cleanup = _cleanup(leader, termination)
        except (OSError, RuntimeError, ValueError):
            termination = "supervisorError"
            try:
                cleanup = _emergency_cleanup(leader)
            except (OSError, RuntimeError, ValueError):
                pass
        os.close(control)
        result = {"termination": termination, **cleanup}
        _write_receipt(cwd / "native-owner.json", result)


class OwnedNativeProcess:
    """Outer-side owner; guardian exit, not primary polling, is completion."""
    def __init__(self, argv, cwd, env, timeout):
        self.cwd = Path(cwd)
        self.reaped = False
        self.control = None
        self.result = None
        read_end, write_end = os.pipe2(os.O_CLOEXEC)
        try:
            self.pid = os.fork()
        except BaseException:
            os.close(read_end)
            os.close(write_end)
            raise
        if self.pid == 0:
            os.close(write_end)
            try:
                _guardian(read_end, argv, self.cwd, env, timeout)
                os._exit(0)
            except BaseException:
                os._exit(98)
        os.close(read_end)
        self.control = write_end

    def poll(self):
        if self.reaped:
            return self.guardian_exit
        status = _status(self.pid)  # WNOWAIT, never reaps the guardian here
        return None if status is None else _exit_code(status)

    def _close(self):
        if self.control is not None:
            os.close(self.control)
            self.control = None

    def finish(self, timeout=8.0):
        """Wait for guardian cleanup even if the primary is already dead.

        Closing the control pipe is a fail-closed cancellation/abandonment
        signal. The guardian continues even if the outer process is killed.
        A missing/failed receipt remains cleanupUncertain. Never kill the
        guardian merely to make a timeout appear clean.
        """
        if self.result is not None:
            return self.result
        self._close()
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            code = self.poll()
            if code is not None:
                _pid, status = os.waitpid(self.pid, 0)
                self.reaped = True
                self.guardian_exit = os.waitstatus_to_exitcode(status)
                if self.guardian_exit == 0:
                    try:
                        path = self.cwd / "native-owner.json"
                        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
                        try:
                            raw = os.read(fd, 4097)
                        finally:
                            os.close(fd)
                        if len(raw) <= 4096:
                            result = json.loads(raw)
                            if isinstance(result, dict):
                                self.result = result
                                return result
                    except (OSError, ValueError):
                        pass
                break
            time.sleep(0.01)
        self.result = {"termination": "supervisorUncertain", "cleanupVerified": False,
                       "nativeExit": None, "descendantLeakDetected": False,
                       "descendantsSignaled": 0, "descendantsReaped": 0,
                       "primaryGroupTerminationRequested": False}
        return self.result

    def wait(self, timeout):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            if self.poll() is not None:
                return self.finish()
            time.sleep(0.01)
        raise subprocess.TimeoutExpired("owned native guardian", timeout)
