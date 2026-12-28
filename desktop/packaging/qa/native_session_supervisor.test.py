"""Harmless real Linux process ownership fixtures; no network or app package."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
FIXTURE = """
import os
from pathlib import Path
import signal
import sys
import time
home, mode = Path(sys.argv[1]), sys.argv[2]
(home / "leader").write_text(str(os.getpid()))
if os.fork() == 0:
    # Stay alive in the original app leader's session and process group.
    if mode != "clean":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (home / "samegroup").write_text(str(os.getpid()))
    time.sleep(25)
    os._exit(0)
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        os.setsid()
        for signum in (signal.SIGTERM, signal.SIGINT):
            if mode != "clean":
                signal.signal(signum, signal.SIG_IGN)
        (home / "grandchild").write_text(str(os.getpid()))
        time.sleep(30)
        os._exit(0)
    (home / "child").write_text(str(os.getpid()))
    time.sleep(20)
    os._exit(0)
if mode == "clean":
    while not (home / "allow-leader-exit").is_file():
        time.sleep(.01)
    os._exit(0)
time.sleep(20)
"""


# When a constrained cloud kernel does not expose proc children, enumerate
# only this fixture's explicit owned PIDs. Keep real subreaper, pidfd,
# direct ownership check, adoption, shutdown and reap. This adapter exists
# only in these tests; the shipping QA launcher has no fallback.
RECORDED_FIXTURE_IDS = """
import json
import os
from pathlib import Path
import sys
import native_session_supervisor as subject
fixture, folder, mode, seconds, parent = sys.argv[1:]
home = Path(folder)
launch = subject.subprocess.Popen
roots = []
def start(*args, **kwargs):
    child = launch(*args, **kwargs)
    roots.append(child.pid)
    return child
def recorded():
    candidates = list(roots)
    for name in ("child", "grandchild", "samegroup"):
        path = home / name
        if path.is_file() and (pid := path.read_text()).isdigit():
            candidates.append(int(pid))
    out = []
    for pid in candidates:
        try:
            if subject.direct_identity(pid) is not None:
                out.append(pid)
        except (FileNotFoundError, ProcessLookupError):
            pass
    return out
subject.subprocess.Popen = start
subject.direct_child_ids = recorded
print(json.dumps(subject.supervise([sys.executable, "-B", "-c", fixture, folder, mode],
                                   b"", float(seconds), int(parent))))
"""


class NativeSupervisorTest(unittest.TestCase):
    def test_missing_child_provider_fails_closed_before_launch(self):
        if Path("/proc/thread-self/children").is_file():
            self.skipTest("kernel has the required process ownership provider")
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "not-launched"
            run = subprocess.run([sys.executable, "-B", HERE / "native_session_supervisor.py", str(os.getpid()),
                                  "1", sys.executable, "-B", "-c",
                                  "from pathlib import Path; import sys; Path(sys.argv[1]).touch()", marker],
                                 stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=5)
            self.assertEqual(json.loads(run.stdout), {"exitCode": 1, "closed": False})
            self.assertFalse(marker.exists())

    def test_timeout_force_cleans_adopted_separate_sessions_and_leaves_own_sibling(self):
        self.exercise("timeout")

    def test_normal_exit_also_drains_adopted_session(self):
        self.exercise("clean")

    def test_interruption_drains_separate_session(self):
        self.exercise("interrupt")

    def exercise(self, mode):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            # Exact, separate test-owned sibling must not be touched by the
            # supervisor; no ambient process discovery or name-based kills.
            with subprocess.Popen([sys.executable, "-B", "-c", "import time; time.sleep(18)"]) as sibling:
                try:
                    self.check_session(mode, folder, sibling)
                finally:
                    sibling.terminate()

    def check_session(self, mode, folder, sibling):
        seconds = "2.0" if mode == "timeout" else "12"
        if Path("/proc/thread-self/children").is_file():
            args = [sys.executable, "-B", HERE / "native_session_supervisor.py", str(os.getpid()),
                    seconds, sys.executable, "-B", "-c", FIXTURE, folder, mode]
        else:
            args = [sys.executable, "-B", "-c", RECORDED_FIXTURE_IDS, FIXTURE, folder, mode, seconds, str(os.getpid())]
        with subprocess.Popen(args, cwd=HERE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              start_new_session=True) as runner:
            supervisor_handle = os.pidfd_open(runner.pid)
            handles = []
            try:
                deadline = time.monotonic() + 2
                for name in ("child", "grandchild", "samegroup"):
                    file = folder / name
                    while time.monotonic() < deadline:
                        if file.is_file() and file.read_text().isdigit():
                            break
                        time.sleep(.01)
                    pid = int(file.read_text())
                    if name == "samegroup":
                        self.assertEqual(os.getpgid(pid), int((folder / "leader").read_text()))
                    else:
                        self.assertEqual(os.getsid(pid), pid)
                    fd = os.pidfd_open(pid)  # observation only
                    poll = select.poll()
                    poll.register(fd, select.POLLIN)
                    self.assertFalse(poll.poll(0), "fixture did not start a live owned child")
                    handles.append(fd)
                if mode == "clean":
                    (folder / "allow-leader-exit").touch()
                if mode == "interrupt":
                    import signal
                    signal.pidfd_send_signal(supervisor_handle, signal.SIGTERM)
                output, errors = runner.communicate(timeout=14)
                self.assertEqual(runner.returncode, 0, errors)
                self.assertEqual(json.loads(output),
                                 {"exitCode": 0 if mode == "clean" else 1, "closed": mode == "clean"})
                for fd in handles:
                    poll = select.poll()
                    poll.register(fd, select.POLLIN)
                    self.assertTrue(poll.poll(0), "exact owned same-group or separate-session child is still alive")
                self.assertIsNone(sibling.poll())
            finally:
                os.close(supervisor_handle)
                for fd in handles:
                    os.close(fd)


if __name__ == "__main__":
    unittest.main()
