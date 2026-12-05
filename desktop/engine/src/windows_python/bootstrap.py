"""Attach the fixed application-managed site without importing Python 'site'.

CPython <3.14 uses site initialization to set venv prefixes. Setting the prefixes
in this built-in entry point allows -S to remain in force even when running pip.
"""
import os
import pathlib
import runpy
import sys

venv, site, mode, *fixed_args = sys.argv[1:]
root = pathlib.Path(venv)
managed_site = pathlib.Path(site)
if root / "Lib" / "site-packages" != managed_site or not managed_site.is_dir():
    raise RuntimeError("Unexpected managed Python prefix")
sys.prefix = sys.exec_prefix = str(root)
sys.executable = str(root / "Scripts" / "python.exe")

if mode == "pip":
    # Use only the copy of pip the verified base distribution ships. Do not
    # install pip in the environment or resolve it from a registry.
    import ensurepip
    import sysconfig
    wheel = pathlib.Path(ensurepip.__file__).parent / "_bundled" / ("pip-" + ensurepip.version() + "-py3-none-any.whl")
    if not wheel.is_file() or pathlib.Path(sysconfig.get_path("purelib")) != managed_site:
        raise RuntimeError("The registered CPython does not supply the expected bundled pip installation layout")
    os.environ["PIP_CONFIG_FILE"] = os.devnull
    sys.path.insert(0, str(wheel))
    sys.path.append(str(managed_site))
    sys.argv = ["pip", "--isolated", "--disable-pip-version-check", "--no-input", "--require-virtualenv", *fixed_args]
    runpy.run_module("pip", run_name="__main__")
elif mode == "smoke":
    script, *argv = fixed_args
    sys.path.append(str(managed_site))
    sys.argv = [script, *argv]
    runpy.run_path(script, run_name="__main__")
else:
    raise RuntimeError("Unknown built-in Python action")
