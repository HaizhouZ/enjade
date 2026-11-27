# ruff: noqa: E402
"""Execute an existing end-to-end check with compiler imports/processes forbidden."""

import importlib.abc
import importlib.machinery
import importlib.util
import os
import runpy
import subprocess
import sys
from pathlib import Path

library, script = sys.argv[1:3]
os.environ["VERTEX_KERNEL_LIBRARY"] = str(Path(library).resolve())
sys.path.insert(0, "src")


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch":
            # Keep optional framework imports unavailable.
            raise ImportError("Torch is unavailable")
        if fullname.split(".")[0] in ("tilelang", "tvm", "tvm_ffi"):
            raise AssertionError("Runtime imported compiler: " + fullname)


def no_process(*args, **kwargs):
    raise AssertionError("Runtime started a subprocess")


# Availability probes are not imports. Bypass the import guard only for this
# top-level lookup; actual imports still pass through NoCompiler.
_find_spec = importlib.util.find_spec


def find_spec_without_import(name, package=None):
    if name == "tilelang" and package is None:
        return importlib.machinery.PathFinder.find_spec(name)
    return _find_spec(name, package)


importlib.util.find_spec = find_spec_without_import
sys.meta_path.insert(0, NoCompiler())
try:
    __import__("tilelang")
except AssertionError:
    pass
else:
    raise AssertionError("Compiler import guard did not reject TileLang")
from vertex_lab.common import runtime as gpu

gpu.device_properties()
subprocess.Popen = no_process
sys.argv = sys.argv[2:]
runpy.run_path(script, run_name="__main__")
assert not any(n.split(".")[0] in ("torch", "tilelang", "tvm", "tvm_ffi") for n in sys.modules)
print("PASS: compiler imports=0, subprocesses=0")
