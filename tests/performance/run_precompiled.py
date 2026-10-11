"""Execute an existing end-to-end check with compiler imports/processes forbidden."""
import importlib.abc
import os
from pathlib import Path
import runpy
import subprocess
import sys
import torch

library, script = sys.argv[1:3]
os.environ["VERTEX_KERNEL_LIBRARY"] = str(Path(library).resolve())
os.environ.pop("VERTEX_KERNEL_MODE", None)
sys.path.insert(0, "src")
torch.cuda.init()


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("tilelang", "tvm"):
            raise AssertionError("Runtime imported compiler: " + fullname)


def no_process(*args, **kwargs):
    raise AssertionError("Runtime started a subprocess")


sys.meta_path.insert(0, NoCompiler())
subprocess.Popen = no_process
sys.argv = sys.argv[2:]
runpy.run_path(script, run_name="__main__")
assert not any(n.split(".")[0] in ("tilelang", "tvm") for n in sys.modules)
print("PASS: compiler imports=0, subprocesses=0")
