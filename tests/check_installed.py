"""Exercise an installed wheel without source imports, compiler or local assets."""

# ruff: noqa: E402
import importlib.abc
import json
import os
from pathlib import Path
import subprocess
import sys

for name in ("PYTHONPATH", "VERTEX_NATIVE_DIR", "VERTEX_KERNEL_LIBRARY"):
    if os.environ.get(name):
        raise RuntimeError(f"Unset {name} before installed-package validation")


class RuntimeOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "tilelang", "tvm", "tvm_ffi"):
            raise ModuleNotFoundError("Build dependency unavailable: " + fullname, name=fullname)


sys.meta_path.insert(0, RuntimeOnly())
import numpy as np
import vertex_lab
from cutlass import cute


def no_compilation(*args, **kwargs):
    raise AssertionError("Installed runtime attempted compilation or a subprocess")


cute.compile = no_compilation
subprocess.Popen = no_compilation
from vertex_lab.aot.dispatch import runtime_library
from vertex_lab.model.scene import cloth
from vertex_lab.solver.runtime import Simulation, SolverSettings

package = Path(vertex_lab.__file__).resolve()
assert package.is_relative_to(Path(sys.prefix).resolve()), package
assert "site-packages" in package.parts, package


def run_case(worlds, linesearch):
    model = cloth(9, height=0.05)
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=1 / 120,
        sweeps=20,
        solver_options=SolverSettings(inner=5, dat_max_passes=8, linesearch=linesearch),
    )
    run = sim.capture_run()
    run.launch(10)
    status = run.result()
    assert status["error"] == 0 and status["completed"] == 10, status
    positions = [world.positions() for world in sim.worlds]
    assert all(np.isfinite(q).all() for q in positions)
    sim.reset()
    try:
        run.launch(1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Reset did not invalidate the old device run")
    replay = sim.capture_run()
    replay.launch(10)
    assert replay.result()["error"] == 0
    for world, expected in zip(sim.worlds, positions):
        np.testing.assert_allclose(world.positions(), expected, atol=2e-6, rtol=0)
    return dict(worlds=worlds, linesearch=linesearch, frames=10, reset_replay=True)


checks = [run_case(1, True), run_case(2, False)]
assert not {"torch", "tilelang", "tvm", "tvm_ffi"}.intersection(sys.modules)
print(
    json.dumps(
        dict(
            package=str(package),
            kernels=len(runtime_library().kernels),
            checks=checks,
        ),
        indent=2,
    )
)
