"""Full scene preparation, graph capture and steps without a compiler/toolchain."""

# ruff: noqa: E402
import argparse
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path[:0] = ["src", "examples"]
import numpy as np

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("library", type=Path)
parser.add_argument("--grids", type=int, nargs="+", default=[43, 45])
parser.add_argument("--worlds", type=int, default=1)
args = parser.parse_args()
os.environ["VERTEX_KERNEL_LIBRARY"] = str(args.library.resolve())
# Resolve native CUDA dependencies before forbidding subprocesses.


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "tvm_ffi":
            raise ModuleNotFoundError("Optional TVM FFI unavailable", name=fullname)
        if fullname.split(".")[0] == "torch":
            # Keep optional framework imports unavailable.
            raise ImportError("Torch is unavailable")
        if fullname.split(".")[0] in ("tilelang", "tvm"):
            raise AssertionError("Simulation imported compiler: " + fullname)


def no_process(*args, **kwargs):
    raise AssertionError("Simulation started a compiler/subprocess")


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
from franka_cloth import build

from vertex_lab.aot.dispatch import runtime_library
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation

checks = []
for grid in args.grids:
    model, _ = build(grid=grid)
    sim = Simulation(
        [model.clone() for _ in range(args.worlds)],
        dt=1 / 120,
        sweeps=20,
        cache_capacity=262144,
        solver_options=SolverSettings(inner=5, residual_forwarding=True),
    )
    sim.step()
    sim.enable_graph()
    for _ in range(3):
        sim.step()
    for world in sim.worlds:
        assert np.isfinite(world.positions()).all(), "Non-finite positions"
    checks.append(dict(grid=grid, worlds=args.worlds, vertices=sim.worlds[0].n))
    del sim
assert not any(
    name.split(".")[0] in ("torch", "tilelang", "tvm", "tvm_ffi") for name in sys.modules
)
print(
    json.dumps(
        dict(
            checks=checks,
            artifacts=len(runtime_library().kernels),
            compiler_imports=0,
            subprocesses=0,
        )
    )
)
