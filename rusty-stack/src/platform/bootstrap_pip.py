"""Seed only pip from the selected interpreter's local ensurepip wheel."""

from contextlib import contextmanager
from importlib import resources
import os
from pathlib import Path
import subprocess
import sys
import sysconfig


def validate_private_venv():
    cfg = Path(sys.prefix) / "pyvenv.cfg"
    if sys.prefix == sys.base_prefix or not cfg.is_file():
        raise SystemExit("Refusing to bootstrap pip outside a private virtualenv")
    for line in cfg.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip().lower() == "include-system-site-packages" and value.strip().lower() == "true":
            raise SystemExit("Refusing to bootstrap pip in a venv inheriting system packages")


@contextmanager
def local_pip_wheel(ensurepip, distro_directory):
    # Fedora/Debian-family builds may unbundle wheels into WHEEL_PKG_DIR.
    # Use only a pip wheel; older ensurepip selects both pip and setuptools.
    if distro_directory:
        distro_wheels = sorted(
            path for path in Path(distro_directory).glob("pip-*-none-any.whl") if path.is_file()
        )
        if len(distro_wheels) == 1:
            yield distro_wheels[0]
            return
        if distro_wheels:
            expected = ensurepip.version() if ensurepip is not None else ""
            matching = [path for path in distro_wheels if path.name.split("-")[1] == expected]
            if len(matching) == 1:
                yield matching[0]
                return
            raise SystemExit("Multiple local pip bootstrap wheels are present with no unique interpreter-selected version")

    # CPython 3.10+ exposes the bundled pip version via ensurepip.version().
    # Do not call bootstrap(), which seeds setuptools too on 3.10 and 3.11.
    if ensurepip is not None:
        bundled = resources.files(ensurepip) / "_bundled" / f"pip-{ensurepip.version()}-py3-none-any.whl"
        if bundled.is_file():
            with resources.as_file(bundled) as path:
                yield path
                return
    raise SystemExit("No local pip bootstrap wheel was found; install your distribution's Python venv/pip-wheel package or use uv")


def bootstrap_pip():
    validate_private_venv()
    try:
        import ensurepip
    except ModuleNotFoundError as error:
        if error.name != "ensurepip":
            raise
        ensurepip = None
    distro = getattr(ensurepip, "_WHEEL_PKG_DIR", None) or sysconfig.get_config_var("WHEEL_PKG_DIR")
    with local_pip_wheel(ensurepip, distro) as wheel:
        # Isolate pip from shell/site configuration. Never allow resolution,
        # network, or --upgrade; use the exact local pip archive directly.
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("PIP_") and key != "ENSUREPIP_OPTIONS"}
        env["PIP_CONFIG_FILE"] = os.devnull
        run_pip = """
import importlib.metadata as md
import importlib.util
import runpy
import sys

try:
    md.distribution('pip')
except md.PackageNotFoundError:
    pass
else:
    raise SystemExit('Existing pip metadata is present but pip is unusable; repair it explicitly')
if importlib.util.find_spec('pip') is not None:
    raise SystemExit('Untracked pip import is present; refusing to replace it')
wheel = sys.argv[1]
sys.path.insert(0, wheel)
sys.argv[1:] = ['--isolated', 'install', '--no-input', '--disable-pip-version-check',
                '--no-cache-dir', '--no-index', '--no-deps', wheel]
runpy.run_module('pip', run_name='__main__', alter_sys=True)
"""
        subprocess.run([sys.executable, "-I", "-c", run_pip, str(wheel.resolve())],
                       env=env, check=True)


if __name__ == "__main__":
    bootstrap_pip()
