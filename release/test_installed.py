"""Exercise an installed wheel without source imports, compiler or local assets."""

# ruff: noqa: E402
import importlib.abc
import json
import os
from pathlib import Path
import subprocess
import sys

class RuntimeOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "tilelang", "tvm", "tvm_ffi"):
            raise ModuleNotFoundError("Build dependency unavailable: " + fullname, name=fullname)


def test_installed_wheel(monkeypatch):
    for name in ("PYTHONPATH", "VERTEX_NATIVE_DIR", "VERTEX_KERNEL_LIBRARY"):
        if os.environ.get(name):
            raise RuntimeError(f"Unset {name} before installed-package validation")


    monkeypatch.setattr(sys, "meta_path", [RuntimeOnly(), *sys.meta_path])
    import numpy as np
    import enjade
    from cutlass import cute


    def no_compilation(*args, **kwargs):
        raise AssertionError("Installed runtime attempted compilation or a subprocess")


    monkeypatch.setattr(cute, "compile", no_compilation)
    monkeypatch.setattr(subprocess, "Popen", no_compilation)
    from enjade.backend.aot.dispatch import runtime_library
    from enjade import ClothCfg, PlaneCfg, SceneCfg, ShellMaterial, Simulation, SimulationCfg

    package = Path(enjade.__file__).resolve()
    assert package.is_relative_to(Path(sys.prefix).resolve()), package
    assert "site-packages" in package.parts, package


    def run_case(worlds, linesearch):
        scene = SceneCfg(
            planes={"floor": PlaneCfg()},
            cloth={"sheet": ClothCfg(
                material=ShellMaterial(young=1e5), position=(0, 0, 0.05)
            )},
        )
        cfg = SimulationCfg(dt=1 / 120, sweeps=20)
        cfg.solver.dat_max_passes = 8
        cfg.solver.linesearch = linesearch
        sim = Simulation(scene, cfg=cfg, num_envs=worlds)
        run = sim.capture_run()
        run.launch(10)
        status = run.result()
        assert status["error"] == 0 and status["completed"] == 10, status
        positions = sim.positions("sheet")
        assert positions.shape == (worlds, 121, 3)
        assert np.isfinite(positions).all()
        np.testing.assert_array_equal(sim.positions("sheet", device="cuda").numpy(), positions)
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
        np.testing.assert_allclose(sim.positions("sheet"), positions, atol=2e-6, rtol=0)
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
