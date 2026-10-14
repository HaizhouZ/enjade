"""Full scene preparation, graph capture and steps without a compiler/toolchain."""

# ruff: noqa: E402
import argparse
import importlib.abc
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path[:0] = ["src", "examples"]
import numpy as np

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("library", type=Path)
parser.add_argument("--grids", type=int, nargs="+", default=[43, 45])
parser.add_argument("--worlds", type=int, default=1)
parser.add_argument("--group-size", type=int, default=1)
args = parser.parse_args()
os.environ["VERTEX_KERNEL_LIBRARY"] = str(args.library.resolve())
# Load the CUDA driver before forbidding subprocesses: its platform loader
# may query ldconfig for libdl.
from cuda.bindings import runtime as cu

assert int(cu.cudaFree(0)[0]) == 0


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch":
            # TVM FFI probes for an optional framework; model its absence.
            raise ImportError("Torch is unavailable")
        if fullname.split(".")[0] in ("tilelang", "tvm"):
            raise AssertionError("Simulation imported compiler: " + fullname)


def no_process(*args, **kwargs):
    raise AssertionError("Simulation started a compiler/subprocess")


sys.meta_path.insert(0, NoCompiler())
subprocess.Popen = no_process
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from franka_cloth import build
from vertex_lab.aot.dispatch import runtime_library

checks = []
for grid in args.grids:
    model, _ = build(grid=grid)
    sim = Simulation(
        [model.clone() for _ in range(args.worlds)],
        dt=1 / 120,
        sweeps=20,
        group_size=args.group_size,
        cache_capacity=262144,
    )
    install_dual_state_local_pcg(sim, 5, residual_forwarding=True)
    sim.step()
    sim.enable_graph()
    for _ in range(3):
        sim.step()
    for world in sim.worlds:
        assert np.isfinite(world.positions()).all(), "Non-finite positions"
    checks.append(dict(grid=grid, worlds=args.worlds, vertices=sim.worlds[0].n))
    del sim
assert not any(
    name.split(".")[0] in ("torch", "tilelang", "tvm") for name in sys.modules
)
print(
    json.dumps(
        dict(
            checks=checks,
            artifacts=len(runtime_library().functions),
            compiler_imports=0,
            subprocesses=0,
        )
    )
)
