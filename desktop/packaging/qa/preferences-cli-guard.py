#!/usr/bin/python3 -I
"""QA-only exact companion guard; never execute or persist arbitrary argv."""
import os
from pathlib import Path
import selectors
import stat
import subprocess
import sys

# Complete diagnostic of the exact same-source CLI, invoked under this
# private basename. Missing trailer, added bytes and partial reads fail.
LEGACY_DIAGNOSTIC = (
    b"error: unexpected argument '--target-schema' found\n\n"
    b"Usage: rusty-stack-real install [OPTIONS]\n\n"
    b"For more information, try '--help'.\n"
)


def relay_detection(argv):
    """Forward both real streams, retaining only enough to prove equality."""
    stderr = bytearray()
    have_stdout = False
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as cli, selectors.DefaultSelector() as selector:
        selector.register(cli.stdout, selectors.EVENT_READ, (True, sys.stdout.buffer))
        selector.register(cli.stderr, selectors.EVENT_READ, (False, sys.stderr.buffer))
        while selector.get_map():
            for key, _ in selector.select():
                chunk = os.read(key.fd, 4096)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                is_stdout, sink = key.data
                if is_stdout:
                    have_stdout = True
                elif len(stderr) <= len(LEGACY_DIAGNOSTIC):
                    stderr.extend(chunk[:len(LEGACY_DIAGNOSTIC) + 1 - len(stderr)])
                sink.write(chunk)
                sink.flush()
        code = cli.wait()
    exact_legacy_rejection = code == 2 and not have_stdout and stderr == LEGACY_DIAGNOSTIC
    return code if code >= 0 else 128 - code, exact_legacy_rejection


def append_receipt(fd, receipt):
    try:
        # A fault must not make a forbidden command executable or turn an
        # allowed CLI result into a fabricated status. A missing successful
        # probe will fail the outer count; absence is not omniscient auditing.
        os.write(fd, receipt)
    except OSError:
        pass


def main():
    bin_dir = Path(sys.argv[0]).absolute().parent
    argv = tuple(sys.argv[1:])
    target_probe = argv == ("install", "--target-schema")
    version = argv == ("--version",)
    cli = bin_dir / "rusty-stack-real"
    try:
        fd = os.open(bin_dir / "cli-audit", os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return 193 if target_probe or version else 192
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > 1024):
            return 193 if target_probe or version else 192
        if version:
            os.execv(cli, (str(cli), "--version"))
        if not target_probe:
            append_receipt(fd, b"denied\n")
            return 192
        status, recognized = relay_detection((str(cli), "install", "--target-schema"))
        append_receipt(fd, b"legacy-target-schema-rejected\n" if recognized else b"unverified\n")
        return status
    finally:
        os.close(fd)


if __name__ == "__main__":
    raise SystemExit(main())
